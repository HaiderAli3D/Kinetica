"""Supply, bus and regen clamp.

The circuit, all voltages measured from the common negative rail:

    supply --- node S --- R_trunk [+ blocking] --- node B (bars) --- R_branch --- node M1
    V_set,     C_out                               C_clamp, idle,                 C_drive, motor 1
    R_out                                          clamp resistor    R_branch --- node M2 ...

  S   supply output node. The supply is a voltage source behind R_out, current
      limited to i_peak, and it cannot absorb current.
  B   the bus bars. The clamp's capacitance, the idle load and the
      clamp resistor (when conducting) sit here.
  Mk  one node per motor at the end of its branch, with the drive's capacitance.
      The motor is a constant-power load (or source when it regenerates).

clamp.type "tracking" (wired in line between S and B): it compares the bar
voltage with its input, the voltage at node S. It conducts when the bars are
more than clamp.v_on_offset above node S and stops below clamp.v_off_offset. For
the bars to rise above node S at all the clamp has to block current flowing back
to the supply, so with clamp.reverse_block on the trunk carries current from S
to B only (an ideal diode with no forward drop, assumed).

clamp.type "threshold" (wired across the bars): fixed thresholds clamp.v_on and
clamp.v_off on the bar voltage. No blocking, so the supply's output capacitor
charges with the bus.

Numerics: the network is stiff (branch R x C_drive is some microseconds), so each step
is backward Euler on the node voltages. The constant-power loads are
linearised about the last voltages and corrected with one Newton pass. The
motor nodes are eliminated by hand, which leaves a 2 x 2 system for S and B.
The supply (normal, current limit, off) and the blocking element (conducting,
blocking) are piecewise linear: the solve is repeated until their states agree
with the voltages it returns.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .params import JOINTS, Params

# Numerical, not physical: below this voltage a load stops being constant power
# (the division by the voltage is floored here) and draws a current proportional
# to voltage instead, so an empty bus cannot go negative.
V_LOAD_FLOOR = 1.0
# Reporting only: a chopping clamp switches every few steps. One clamp_on event
# is raised per burst, and clamp_off once it has stayed off this long. The same
# gap groups repeated entries into current limit.
EVENT_GAP = 0.005
# The rolling average and duty trackers keep this many slices of their window.
TRACKER_SLICES = 200
# Numerical: when the clamp switches faster than the step, the resistor's share of the step
# is found to this many volts of the middle of its band, in at most this many tries.
CHOP_TOLERANCE = 0.005
CHOP_ITERATIONS = 12


@dataclass
class PowerState:
    v_supply: float            # V at the supply output node
    i_supply: float            # A out of the supply, never negative unless ideal
    p_supply: float            # W out of the supply at its output node
    v_bus: float               # V at the bars
    v_motor: np.ndarray        # V at each motor
    i_branch: np.ndarray       # A in each branch, positive towards the motor
    clamp_on: bool
    i_clamp: float
    p_clamp: float
    e_caps: float              # J in all capacitors
    supply_state: str          # "ok", "current_limit", "latched_off"
    overload_timer: float      # s above rated current
    p_avg: float               # W, rolling average of supply power
    duty: float                # share of the window spent above rated current
    events: list[str] = field(default_factory=list)   # events raised this step

    p_wire: float = 0.0        # W lost in the trunk and branches
    p_idle: float = 0.0        # W taken by the idle load at the bars
    p_delivered: np.ndarray | None = None   # W each motor actually took (equals the request unless the bus has collapsed)
    v_clamp_ref: float = 0.0   # V the clamp compares the bars with (0 with no clamp)


class _Rolling:
    """Rolling sums over a time window, in slices, so any step size works."""

    def __init__(self, window: float):
        self.window = window
        self.slice = window / TRACKER_SLICES
        self.clear()

    def clear(self) -> None:
        self.done: deque[tuple[float, float, float]] = deque()
        self.t = self.energy = self.above = 0.0        # the slice being filled
        self.sum_t = self.sum_e = self.sum_a = 0.0     # finished slices

    def add(self, dt: float, power: float, above: bool) -> None:
        self.t += dt
        self.energy += power * dt
        if above:
            self.above += dt
        if self.t >= self.slice:
            self.done.append((self.t, self.energy, self.above))
            self.sum_t += self.t
            self.sum_e += self.energy
            self.sum_a += self.above
            self.t = self.energy = self.above = 0.0
            while self.done and self.sum_t - self.done[0][0] >= self.window - 1e-12:
                t, e, a = self.done.popleft()
                self.sum_t -= t
                self.sum_e -= e
                self.sum_a -= a
            if not self.done:
                self.sum_t = self.sum_e = self.sum_a = 0.0

    def average(self) -> float:
        # divided by the whole window: time before the start counts as zero load
        return (self.sum_e + self.energy) / max(self.window, self.sum_t + self.t)

    def share(self) -> float:
        above = self.sum_a + self.above
        if above < 1e-9 * self.window:   # rounding left over in the running sum
            return 0.0
        return above / max(self.window, self.sum_t + self.t)


class PowerSystem:
    def __init__(self, p: Params, n_motors: int = 4):
        self.p = p
        self.n = int(n_motors)
        if self.n < 1:
            raise ValueError("n_motors must be at least 1")
        joints = [JOINTS[k % len(JOINTS)] for k in range(self.n)]

        self.v_set = float(p["supply.v_set"])
        self.r_out = float(p["supply.r_out"])
        self.i_peak = float(p["supply.i_peak"])
        self.i_rated = float(p["supply.i_rated"])
        self.t_overload = float(p["supply.t_overload"])
        self.p_avg_limit = float(p["supply.p_avg_limit"])
        self.duty_limit = float(p["supply.duty_limit"])
        self.idle_w = float(p["supply.idle_w"])
        self.ideal = bool(p["supply.ideal"])
        self.arrays = True                 # False: PowerState with lists in place of arrays, for the live engine

        self.c_s = float(p["supply.c_out"])
        self.c_b = float(p["clamp.c"])
        self.c_m = [float(p[f"motor.{j}.c_drive"]) for j in joints]
        self.r_trunk = 2.0 * float(p["wiring.trunk_length"]) * float(p["wiring.trunk_r_per_m"])
        self.r_branch = 2.0 * float(p["wiring.branch_length"]) * float(p["wiring.branch_r_per_m"])

        self.clamp_type = str(p["clamp.type"])
        self.r_clamp = float(p["clamp.r"])
        self.v_on_offset = float(p["clamp.v_on_offset"])
        self.v_off_offset = float(p["clamp.v_off_offset"])
        self.v_on = float(p["clamp.v_on"])
        self.v_off = float(p["clamp.v_off"])
        self.v_warn = float(p["clamp.v_warn"])
        # only the tracking clamp sits in the trunk and can block
        self.blocking = self.clamp_type == "tracking" and bool(p["clamp.reverse_block"])

        checks = {
            "supply.v_set": self.v_set, "supply.r_out": self.r_out, "supply.i_peak": self.i_peak,
            "supply.c_out": self.c_s, "clamp.c": self.c_b, "clamp.r": self.r_clamp,
            "wiring.trunk_length x wiring.trunk_r_per_m": self.r_trunk,
            "wiring.branch_length x wiring.branch_r_per_m": self.r_branch,
            "supply.avg_window": float(p["supply.avg_window"]),
        }
        checks.update({f"motor.{j}.c_drive": c for j, c in zip(joints, self.c_m)})
        for name, value in checks.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} = {value:g} must be above zero")
        if self.clamp_type not in ("tracking", "threshold", "none"):
            raise ValueError(f"clamp.type = {self.clamp_type} is not one of tracking, threshold, none")

        self._rolling = _Rolling(float(p["supply.avg_window"]))
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Back to the start: bus at its no-load steady state, timers and latches cleared."""
        v_s = v_b = self.v_set
        for _ in range(20):   # steady state with only the idle load
            i = self._load_current(self.idle_w, v_b)
            v_s = self.v_set - i * self.r_out
            v_b = v_s - i * self.r_trunk
        self.v_s = v_s
        self.v_b = v_b
        self.v_m = [v_b] * self.n
        self.t = 0.0
        self.clamp_on = False
        self.latched = False
        self.overload_timer = 0.0
        self._mode = "normal"          # supply: normal, limit, off
        self._conducting = True        # the trunk's blocking element
        self._rolling.clear()
        self._avg_over = False
        self._duty_over = False
        self._bus_over = False
        self._burst = False            # a clamp burst is in progress
        self._t_clamp = -1e9           # last time the clamp conducted
        self._t_limit = -1e9           # last time the supply was in current limit

    def cycle_mains(self) -> None:
        """Mains off and on again: clears the overload latch and its timer."""
        self.latched = False
        self.overload_timer = 0.0

    def set_voltages(self, v_supply: float, v_bus: float, v_motor) -> None:
        """Set the node voltages directly (tests and restarts)."""
        v_motor = [float(v) for v in v_motor]
        if len(v_motor) != self.n:
            raise ValueError(f"expected {self.n} motor voltages, got {len(v_motor)}")
        self.v_s, self.v_b, self.v_m = float(v_supply), float(v_bus), v_motor

    def e_caps(self) -> float:
        e = self.c_s * self.v_s**2 + self.c_b * self.v_b**2
        for c, v in zip(self.c_m, self.v_m):
            e += c * v * v
        return 0.5 * e

    # ------------------------------------------------------------------ loads
    @staticmethod
    def _load_current(power: float, v: float) -> float:
        """Current a constant-power load takes at voltage v."""
        if v >= V_LOAD_FLOOR:
            return power / v
        if power > 0.0:
            return power * max(v, 0.0) / (V_LOAD_FLOOR * V_LOAD_FLOOR)
        return power / V_LOAD_FLOOR

    @staticmethod
    def _linear(power: float, v: float, secant: bool) -> tuple[float, float]:
        """Load current about v as i0 + g x voltage. Returns (i0, g)."""
        if power == 0.0:
            return 0.0, 0.0
        if v < V_LOAD_FLOOR:
            if power > 0.0:
                return 0.0, power / (V_LOAD_FLOOR * V_LOAD_FLOOR)
            return power / V_LOAD_FLOOR, 0.0
        if secant and power > 0.0:
            # a resistor through the present operating point: never negative, converges slower
            return 0.0, power / (v * v)
        return 2.0 * power / v, -power / (v * v)

    # ------------------------------------------------------------------ solve
    def _solve(self, loads: list[float], dt: float, g_clamp: float, secant: bool, passes: int):
        """One backward Euler step. Returns (v_s, v_b, v_m, ok)."""
        n = self.n
        g_t, g_br = 1.0 / self.r_trunk, 1.0 / self.r_branch
        cs, cb = self.c_s / dt, self.c_b / dt
        cm = [c / dt for c in self.c_m]
        vs0, vb0, vm0 = self.v_s, self.v_b, self.v_m
        ls, lb, lm = vs0, vb0, list(vm0)   # linearisation point
        mode = "off" if self.latched else self._mode
        conducting = self._conducting if self.blocking else True
        ok = True
        v_s, v_b, v_m = vs0, vb0, list(vm0)
        quick = not secant                 # the plain case written out: this runs on every step of the live engine
        for _ in range(passes):
            if quick and lb >= V_LOAD_FLOOR:
                i0_idle, g_idle = 2.0 * self.idle_w / lb, -self.idle_w / (lb * lb)
            else:
                i0_idle, g_idle = self._linear(self.idle_w, lb, secant)
            a_bb = cb + g_clamp + g_idle
            rhs_b = cb * vb0 - i0_idle
            num = [0.0] * n
            den = [0.0] * n
            for k in range(n):
                v = lm[k]
                if quick and v >= V_LOAD_FLOOR:
                    i0, g = 2.0 * loads[k] / v, -loads[k] / (v * v)
                else:
                    i0, g = self._linear(loads[k], v, secant)
                d = cm[k] + g_br + g
                if d < 0.25 * (cm[k] + g_br):
                    ok = False           # the load's negative slope swamps the node
                    d = 0.25 * (cm[k] + g_br)
                a = cm[k] * vm0[k] - i0
                num[k], den[k] = a, d
                a_bb += g_br - g_br * g_br / d
                rhs_b += g_br * a / d
            # most steps end in the state they began in: try that first
            g_sup, j_sup = (1.0 / self.r_out, self.v_set / self.r_out) if mode == "normal" else (0.0, self.i_peak if mode == "limit" else 0.0)
            g = g_t if conducting else 0.0
            a11, a22, b1 = cs + g_sup + g, a_bb + g, cs * vs0 + j_sup
            det = a11 * a22 - g * g
            if det > 0.0:
                v_s, v_b = (b1 * a22 + g * rhs_b) / det, (a11 * rhs_b + g * b1) / det
                i_free = (self.v_set - v_s) / self.r_out
                same = self.latched or (i_free > self.i_peak if mode == "limit" else i_free < 0.0 if mode == "off" else 0.0 <= i_free <= self.i_peak)
                if same and conducting == (v_s > v_b or not self.blocking):
                    v_m = [(num[k] + g_br * v_b) / den[k] for k in range(n)]
                    ls, lb, lm = v_s, v_b, v_m
                    continue

            def solve2(mode, conducting):
                if mode == "normal":
                    g_sup, j_sup = 1.0 / self.r_out, self.v_set / self.r_out
                elif mode == "limit":
                    g_sup, j_sup = 0.0, self.i_peak
                else:
                    g_sup, j_sup = 0.0, 0.0
                g = g_t if conducting else 0.0
                a11 = cs + g_sup + g
                a22 = a_bb + g
                b1 = cs * vs0 + j_sup
                det = a11 * a22 - g * g
                if not det > 0.0:
                    return None
                return (b1 * a22 + g * rhs_b) / det, (a11 * rhs_b + g * b1) / det

            def wanted(mode, v_s, v_b):
                """The supply mode and trunk state these voltages call for, one mode away at most.

                The supply is normal between no current and its limit, so limit and off are
                never swapped directly: that jump can cycle for ever and skip the answer.
                """
                if self.latched:
                    want = "off"
                else:
                    i_free = (self.v_set - v_s) / self.r_out
                    if mode == "limit":
                        want = "limit" if i_free > self.i_peak else "normal"
                    elif mode == "off":
                        want = "off" if i_free < 0.0 else "normal"
                    else:
                        want = "limit" if i_free > self.i_peak else "off" if i_free < 0.0 else "normal"
                return want, ((v_s > v_b) if self.blocking else True)

            agreed = False
            for _ in range(8):
                sol = solve2(mode, conducting)
                if sol is None:
                    ok = False
                    break
                v_s, v_b = sol
                want, want_c = wanted(mode, v_s, v_b)
                if want == mode and want_c == conducting:
                    agreed = True
                    break
                mode, conducting = want, want_c
            if not agreed and ok:
                # No agreement by stepping: try every combination and keep the one whose
                # voltages agree with its own states (or miss by the least).
                best = None
                for m_try in (("off",) if self.latched else ("normal", "limit", "off")):
                    for c_try in ((True, False) if self.blocking else (True,)):
                        sol = solve2(m_try, c_try)
                        if sol is None:
                            continue
                        i_free = (self.v_set - sol[0]) / self.r_out
                        if self.latched:
                            miss = 0.0
                        elif m_try == "normal":
                            miss = max(i_free - self.i_peak, -i_free, 0.0) * self.r_out
                        elif m_try == "limit":
                            miss = max(self.i_peak - i_free, 0.0) * self.r_out
                        else:
                            miss = max(i_free, 0.0) * self.r_out
                        if self.blocking:
                            miss += max(sol[1] - sol[0], 0.0) if c_try else max(sol[0] - sol[1], 0.0)
                        if best is None or miss < best[0]:
                            best = (miss, m_try, c_try, sol)
                if best is None:
                    ok = False
                else:
                    _, mode, conducting, (v_s, v_b) = best
            v_m = [(num[k] + g_br * v_b) / den[k] for k in range(n)]
            ls, lb, lm = v_s, v_b, v_m
        vals = [v_s, v_b, *v_m]
        if not all(math.isfinite(v) for v in vals) or min(vals) < 0.0:
            ok = False
        elif any(loads[k] > 0.0 and v_m[k] < V_LOAD_FLOOR for k in range(n)):
            ok = False
        self._try = (mode, conducting)
        return v_s, v_b, v_m, ok

    def _solve_robust(self, loads: list[float], dt: float, g_clamp: float):
        """One step with the clamp at a given conductance. Returns (v_s, v_b, v_m, (mode, conducting))."""
        v_s, v_b, v_m, ok = self._solve(loads, dt, g_clamp, secant=False, passes=2)
        if not ok:
            # collapsed or badly conditioned: the slower form that cannot go negative
            v_s, v_b, v_m, ok = self._solve(loads, dt, g_clamp, secant=True, passes=4)
        return v_s, v_b, v_m, self._try

    def _clamp_wants(self, on: bool, v_s: float, v_b: float) -> bool:
        """The clamp state its thresholds give at these voltages, with hysteresis."""
        if self.clamp_type == "tracking":
            if not on:
                return v_b > v_s + self.v_on_offset
            return not v_b < v_s + self.v_off_offset
        if self.clamp_type == "threshold":
            if not on:
                return v_b > self.v_on
            return not v_b < self.v_off
        return False

    def _clamp_mid(self, v_s: float) -> float:
        """Middle of the clamp's switching band, V at the bars."""
        if self.clamp_type == "tracking":
            return v_s + 0.5 * (self.v_on_offset + self.v_off_offset)
        return 0.5 * (self.v_on + self.v_off)

    # ------------------------------------------------------------------ step
    def step(self, p_motor: np.ndarray, dt: float) -> PowerState:
        """Advance by dt with each motor taking p_motor[k] W at its terminals (negative: regenerating)."""
        if not (dt > 0.0 and math.isfinite(dt)):
            raise ValueError(f"dt = {dt} must be above zero")
        loads = p_motor if type(p_motor) is list else [float(x) for x in np.asarray(p_motor, dtype=float).ravel()]
        if len(loads) != self.n:
            raise ValueError(f"expected {self.n} motor powers, got {len(loads)}")
        if not math.isfinite(sum(loads)) and not all(math.isfinite(x) for x in loads):
            raise ValueError(f"motor power is not finite: {loads}")
        self.t += dt
        if self.ideal:
            return self._ideal_step(loads, dt)
        events: list[str] = []

        # Clamp. Its state follows from the voltages at the end of the last step. If this
        # step's own voltages then call for the other state, the step is solved again in that
        # state, so the clamp acts within the step in which a threshold is crossed. If neither
        # state agrees with its own result (off ends above the turn-on voltage, on ends below
        # the turn-off voltage), the clamp is switching faster than the step: the resistor is
        # then given the share of the step that holds the bars in the middle of the band.
        ref = self.v_s if self.clamp_type == "tracking" else 0.0
        self.clamp_on = self._clamp_wants(self.clamp_on, self.v_s, self.v_b)
        g_full = 1.0 / self.r_clamp
        g_clamp = g_full if self.clamp_on else 0.0
        v_s, v_b, v_m, tried = self._solve_robust(loads, dt, g_clamp)
        if self.clamp_type != "none" and self._clamp_wants(self.clamp_on, v_s, v_b) != self.clamp_on:
            other = not self.clamp_on
            g_other = g_full if other else 0.0
            sol = self._solve_robust(loads, dt, g_other)
            if self._clamp_wants(other, sol[0], sol[1]) == other:
                self.clamp_on, g_clamp = other, g_other
                v_s, v_b, v_m, tried = sol
            else:
                # the bar voltage falls as the conductance rises: false position between off and on
                off, on = ((v_s, v_b), sol) if other else (sol, (v_s, v_b))
                lo, f_lo = 0.0, off[1] - self._clamp_mid(off[0])
                hi, f_hi = g_full, on[1] - self._clamp_mid(on[0])
                for _ in range(CHOP_ITERATIONS):
                    g_clamp = lo + (hi - lo) * f_lo / (f_lo - f_hi) if f_lo > f_hi else 0.5 * (lo + hi)
                    v_s, v_b, v_m, tried = self._solve_robust(loads, dt, g_clamp)
                    f = v_b - self._clamp_mid(v_s)
                    if abs(f) < CHOP_TOLERANCE:
                        break
                    if f > 0.0:
                        if lo > 0.0 or f_lo == f:      # the same end moved twice: halve the other's weight
                            f_hi *= 0.5
                        lo, f_lo = g_clamp, f
                    else:
                        if hi < g_full or f_hi == f:
                            f_lo *= 0.5
                        hi, f_hi = g_clamp, f
                self.clamp_on = True
        self._try = tried
        v_s = max(v_s, 0.0) if math.isfinite(v_s) else 0.0
        v_b = max(v_b, 0.0) if math.isfinite(v_b) else 0.0
        v_m = [max(v, 0.0) if math.isfinite(v) else 0.0 for v in v_m]
        mode, conducting = self._try
        self._mode, self._conducting = mode, conducting
        self.v_s, self.v_b, self.v_m = v_s, v_b, v_m

        # currents and powers at the new voltages
        if mode == "normal":
            i_sup = min(max((self.v_set - v_s) / self.r_out, 0.0), self.i_peak)
        elif mode == "limit":
            i_sup = self.i_peak
        else:
            i_sup = 0.0
        i_trunk = (v_s - v_b) / self.r_trunk if conducting else 0.0
        i_branch = [(v_b - v) / self.r_branch for v in v_m]
        p_wire = i_trunk * i_trunk * self.r_trunk + sum(i * i for i in i_branch) * self.r_branch
        p_delivered = [self._load_current(loads[k], v_m[k]) * v_m[k] for k in range(self.n)]
        p_idle = self._load_current(self.idle_w, v_b) * v_b
        i_clamp = v_b * g_clamp           # the mean over the step when the clamp is chopping inside it
        p_clamp = v_b * i_clamp
        p_sup = v_s * i_sup

        # supply: overload timer and latch
        above = i_sup > self.i_rated
        if self.latched:
            state = "latched_off"
        else:
            self.overload_timer = self.overload_timer + dt if above else 0.0
            if self.overload_timer >= self.t_overload - 1e-12:
                self.latched = True
                events.append("supply_latched_off")
            state = "current_limit" if mode == "limit" else "ok"
            if mode == "limit":
                if self.t - self._t_limit > EVENT_GAP + dt:
                    events.append("supply_current_limit")
                self._t_limit = self.t

        # supply: rolling average power and duty
        self._rolling.add(dt, p_sup, above)
        p_avg, duty = self._rolling.average(), self._rolling.share()
        if p_avg > self.p_avg_limit:
            if not self._avg_over:
                events.append("supply_average_exceeded")
            self._avg_over = True
        else:
            self._avg_over = False
        if duty > self.duty_limit:
            if not self._duty_over:
                events.append("supply_duty_exceeded")
            self._duty_over = True
        else:
            self._duty_over = False

        # clamp bursts
        if self.clamp_on:
            if not self._burst:
                events.append("clamp_on")
                self._burst = True
            self._t_clamp = self.t
        elif self._burst and self.t - self._t_clamp > EVENT_GAP:
            events.append("clamp_off")
            self._burst = False

        if v_b > self.v_warn:
            if not self._bus_over:
                events.append("bus_high")
            self._bus_over = True
        elif v_b < self.v_warn - 0.5:
            self._bus_over = False

        array = np.array if self.arrays else list
        return PowerState(
            v_supply=v_s, i_supply=i_sup, p_supply=p_sup,
            v_bus=v_b, v_motor=array(v_m), i_branch=array(i_branch),
            clamp_on=self.clamp_on, i_clamp=i_clamp, p_clamp=p_clamp,
            e_caps=self.e_caps(), supply_state=state,
            overload_timer=self.overload_timer, p_avg=p_avg, duty=duty, events=events,
            p_wire=p_wire, p_idle=p_idle, p_delivered=array(p_delivered), v_clamp_ref=ref,
        )

    def _ideal_step(self, loads: list[float], dt: float) -> PowerState:
        """Stiff bus at the set voltage. It absorbs returned power, has no limit and raises no events."""
        v = self.v_set
        self.v_s = self.v_b = v
        self.v_m = [v] * self.n
        self.clamp_on = False
        total = sum(loads) + self.idle_w
        i_sup = total / v
        self._rolling.add(dt, total, i_sup > self.i_rated)
        return PowerState(
            v_supply=v, i_supply=i_sup, p_supply=total,
            v_bus=v, v_motor=np.full(self.n, v), i_branch=np.array(loads) / v,
            clamp_on=False, i_clamp=0.0, p_clamp=0.0,
            e_caps=self.e_caps(), supply_state="ok",
            overload_timer=0.0, p_avg=self._rolling.average(), duty=self._rolling.share(), events=[],
            p_wire=0.0, p_idle=self.idle_w, p_delivered=np.array(loads), v_clamp_ref=0.0,
        )
