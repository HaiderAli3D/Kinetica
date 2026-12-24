"""What holds the arm back, as data the engine reads on every step.

Three modes. Unlimited (default): a stiff bus at the set voltage, the motors' own torque and speed
curve and nothing else. Real supply: that of the parameters (supply.*) with sag, current limit and
overload, the heat cutoff, and a firmware power budget. Custom: any mix. Changing one field makes the
mode Custom.

Drive is the four motors in one call: Motor.step of physics/motor.py written out for speed
(a test holds the two equal), and it says which limit cut each torque.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

from ..physics.motor import T_REF, Motor
from ..physics.params import JOINTS, Params

NJ = 4
LIMITERS = ("none", "torque", "speed", "supply", "heat", "range")
NONE, TORQUE, SPEED, SUPPLY, HEAT, RANGE = range(6)
HOT = 0.5                  # N.m, less than this lost to a warm winding is not worth a word
MODES = ("unlimited", "real", "custom")


@dataclass(frozen=True)
class Limits:
    mode: str = "unlimited"
    max_power: float | None = None       # W from the supply, None: no limit
    max_current: float | None = None     # A from the supply, None: no limit (with sag on: the supply's own limit)
    sag: bool = False                    # the real supply, wiring, capacitors and clamp
    overload: bool = False               # the supply latches off after its overload time
    heat_cutoff: bool = False            # torque eased off from control.t_hold, fault at motor t_fault
    budget: float | None = None          # W, firmware power budget, None: off
    torque: float = 100.0                # % of each joint's torque limit

    RANGES = {"max_power": (50.0, 20000.0), "max_current": (1.0, 500.0), "budget": (50.0, 20000.0), "torque": (1.0, 100.0)}

    def to_json(self) -> dict:
        return asdict(self)

    def changed(self, fields: dict) -> "Limits":
        """These limits with some fields changed, as Custom. Raises ValueError naming a bad field."""
        new = {}
        for k, v in fields.items():
            if k in ("sag", "overload", "heat_cutoff"):
                if not isinstance(v, bool):
                    raise ValueError(f"{k} is on or off, got {v!r}")
                new[k] = v
            elif k in self.RANGES:
                lo, hi = self.RANGES[k]
                if v is None and k != "torque":
                    new[k] = None
                    continue
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"{k} must be a number, got {v!r}")
                new[k] = min(max(float(v), lo), hi)
            else:
                raise ValueError(f"unknown limit {k!r}")
        return replace(self, mode="custom", **new)


def preset(mode: str, p: Params, last_custom: Limits | None = None) -> Limits:
    if mode == "unlimited":
        return Limits()
    if mode == "real":
        return Limits("real", None, float(p["supply.i_peak"]), True, True, True, float(p["power.budget_real"]), 100.0)
    if mode == "custom":
        return replace(last_custom or Limits(), mode="custom")            # from Real supply the engine starts from those instead
    raise ValueError(f"power mode is one of {', '.join(MODES)}, got {mode!r}")


class Drive:
    """Four motors with their gearboxes. Torques at the output, N.m; speeds rad/s."""

    def __init__(self, p: Params):
        self.motors = [Motor(p, j) for j in JOINTS]
        self.limit = [min(m.torque_peak, float(p[f"limits.{j}.torque"])) for m, j in zip(self.motors, JOINTS)]
        self.fixed_w = sum(m.drive_loss for m in self.motors)
        self.v_nom = self.motors[0].v_nominal
        self.band = float(p["power.brake_band"])
        self.heat = True                          # False (no heat limit on): a hot winding costs no torque
        self.t_top = [float(p[f"motor.{j}.t_fault"]) for j in JOINTS]
        self.c = [(m.kt, m._sat_slope, m.torque_rated, m.r_phase, m.r_temp_coeff, m.eta_drive, m.back_gain, m.friction_coulomb,
                   m.friction_viscous, m.friction_smooth_w, m.drive_loss) for m in self.motors]

    def step(self, demand, w, v, tw, top, why, cap_w: float):
        """demand: torque asked for. top: the torque limit in force per joint and why (TORQUE or HEAT).
        cap_w: W the four motors may draw while driving, inf for no cap. The strike rollouts share it out the same way
        (roll.c, Planner._cap_scale).
        Returns tau_em, tau_joint, slope (-d tau_joint / dw), current, p_elec, p_cu, p_gear, limiter, avail."""
        em, code, avail, cu = [0.0] * NJ, [0] * NJ, [0.0] * NJ, [0.0] * NJ
        cur, brake = [0.0] * NJ, [0.0] * NJ                  # brake: 0 a joint that drives, 1 one that brakes
        shaft = drive_cu = other_cu = 0.0
        hot = []                                             # ohm, phase resistance now
        forced = [False] * NJ                                # turned faster than the bus can hold off: braking by itself
        for k in range(NJ):
            m = self.motors[k]
            u, wk = demand[k], w[k]
            a = u if u >= 0.0 else -u
            t = top[k]
            c = NONE
            if a >= t * 0.999999:
                a, c = t, why[k]
            driving = u * wk > 0.0
            speed = (wk if wk >= 0.0 else -wk) if driving else -(wk if wk >= 0.0 else -wk)
            t_w = tw[k] if self.heat else T_REF
            av = m.available_torque(speed, v[k], t_w)
            if a > av:
                c = SPEED
                if v[k] < self.v_nom - 0.5 and m.available_torque(speed, self.v_nom, t_w) > av + 0.05:
                    c = SUPPLY
                elif t_w > T_REF:
                    cold = m.available_torque(speed, v[k], T_REF)
                    if cold - av > max(a - cold, HOT):
                        c = HEAT                             # the hot winding's resistance takes more than the speed does
                a = av
            avail[k] = av if av < t else t
            kt, sat, rated, r, rt = self.c[k][:5]
            if kt * speed > 3.0 * m.v_share * v[k] or -kt * speed > 3.0 * m.v_share * v[k]:
                b = m.forced(wk, v[k], t_w)
                if driving or a < b:                         # Motor.step: whatever is asked, and past the limit if need be
                    a, u, forced[k], speed = b, (-b if wk > 0.0 else b), True, -abs(wk)
                    c = SUPPLY if v[k] < self.v_nom - 0.5 and not m.forced(wk, self.v_nom, t_w) else SPEED
            i = a / kt
            if a > rated:
                i *= 1.0 + sat * (a - rated)
            # with no heat limit the loss stops growing at the fault temperature: past it there would be no motor left
            r_hot = r * (1.0 + rt * ((tw[k] if self.heat or tw[k] < self.t_top[k] else self.t_top[k]) - T_REF))
            hot.append(r_hot)
            loss = 3.0 * r_hot * i * i
            em[k], code[k], cu[k], cur[k] = (a if u >= 0.0 else -a), c, loss, i
            took = -a * speed / self.band
            brake[k] = f = 0.0 if took <= 0.0 else 1.0 if took >= 1.0 else took
            if took < 0.0:
                shaft += a * speed
            if forced[k]:                                    # that current comes from the motion, not from the supply
                continue
            drive_cu += (1.0 - f) * loss
            other_cu += f * loss
        if shaft + drive_cu + other_cu > cap_w:
            # braking and holding torques come first, but their copper loss has to fit too
            hold = math.sqrt(cap_w / other_cu) if other_cu > cap_w else 1.0
            room = max(cap_w - other_cu, 0.0)
            push = 2.0 * room / (shaft + math.sqrt(max(shaft * shaft + 4.0 * drive_cu * room, 0.0)) + 1e-9)
            for k in range(NJ):
                if forced[k]:
                    continue
                s = push + brake[k] * (hold - push)
                if s < 1.0 and em[k] != 0.0:
                    if abs(em[k]) * (1.0 - s) > 0.1:         # N.m taken away: less is not worth a word
                        code[k] = SUPPLY
                    em[k] *= s
                    kt, sat, rated, r, rt = self.c[k][:5]
                    a = abs(em[k])
                    i = a / kt
                    if a > rated:
                        i *= 1.0 + sat * (a - rated)
                    cu[k], cur[k] = 3.0 * hot[k] * i * i, i
        joint, slope, pe, pg = [0.0] * NJ, [0.0] * NJ, [0.0] * NJ, [0.0] * NJ
        for k in range(NJ):
            eta, back, fc, fv, ws, loss = self.c[k][5:]
            e, wk = em[k], w[k]
            s = math.tanh(wk / ws)
            d = s if e >= 0.0 else -s
            if d >= 0.0:
                gain, dg = 1.0 + (eta - 1.0) * d, 1.0 - eta
            else:
                gain, dg = 1.0 - (back - 1.0) * d, back - 1.0
            tj = gain * e - fc * s - fv * wk
            joint[k] = tj
            slope[k] = (1.0 - s * s) / ws * (fc + dg * (e if e >= 0.0 else -e)) + fv
            pe[k] = e * wk + cu[k] + loss
            pg[k] = (e - tj) * wk
        return em, joint, slope, cur, pe, cu, pg, code, avail


def heat_share(t: float, t_hold: float, t_fault: float, floor: float) -> float:
    """Share of the torque limit left at a winding temperature with the heat cutoff on."""
    if t <= t_hold:
        return 1.0
    return max(floor, 1.0 - (1.0 - floor) * (t - t_hold) / max(t_fault - t_hold, 1e-6))
