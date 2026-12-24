"""One geared motor with its drive: command to torque, current, losses and bus power.

    m = Motor(p, "pitch")
    out = m.step(MotorCommand(q_des=1.0, kp=60.0), q, w, v_bus, t_winding, dt)
    out.tau_joint      # N.m to apply to the joint
    out.p_elec         # W drawn from the bus at the motor's terminals, negative when regenerating

All quantities are at the output shaft (after the gearbox ratio): rad, rad/s, N.m.
Currents are A rms per phase. Parameters are read once, when the Motor is made, from
motor.<joint>.* and gearbox.<joint>.*: make a new Motor after changing them.

Order of the limits on the torque:
  1. demand = kp * (q_des - q) + kd * (w_des - w) + tau_ff, clamped to the peak torque
  2. voltage: when the torque drives the motion, the torque-speed curve at this bus voltage.
     In every quadrant, the current the drive's phase voltage can push through the winding
     resistance: (phase_voltage_share x v_bus - back-EMF) / r_phase, where the back-EMF per
     phase is kt x speed / 3 (from power balance) and helps when braking. At the rated voltage
     a motor as a rule has more than its torque needs, and this does not bind. It binds when the
     bus sags: a low voltage does not drive the current of the peak torque even at standstill.
  3. current: the peak phase current
  4. back-EMF past the bus: turned faster than the bus voltage can hold off, the winding feeds back
     through the bridge's diodes and brakes, whatever is asked and past the peak torque if need be
     (forced())
Phase inductance is left out. It would hold that last current down, so the braking is an upper bound.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .params import CONFIG_DIR, JOINTS, Params

# The maker's curve, for motor.<joint>.curve = "published": the most torque at each speed at the voltage v_nominal, joined by
# straight lines. Flat up to the first point, nothing from the last one on.
_CURVE = json.loads((CONFIG_DIR / "motor_curve.json").read_text(encoding="utf-8"))
CURVE_W, CURVE_T = tuple(_CURVE["speed_rad_s"]), tuple(_CURVE["torque_nm"])     # rad/s, N.m

T_REF = 25.0   # degC, the temperature r_phase is given at


@dataclass(slots=True)
class MotorCommand:
    q_des: float = 0
    w_des: float = 0
    kp: float = 0
    kd: float = 0
    tau_ff: float = 0
    enabled: bool = True


@dataclass(slots=True)
class MotorOutput:
    tau_joint: float      # torque applied to the joint, after gearbox efficiency and friction
    tau_em: float         # electromagnetic torque referred to the output
    tau_demand: float     # after the torque limit, before voltage and current limits
    i_rms: float          # phase current, A rms
    p_elec: float         # signed W drawn from the bus at the motor terminals
    p_cu: float           # copper loss, W, heats the winding
    p_gear: float         # gearbox loss, W (efficiency and friction), heats the case
    p_drive: float        # fixed drive loss, W, heats the case
    limited_by: str       # "", "torque", "current", "voltage", "fault"
    fault: str            # "", "overvoltage", "undervoltage", "overtemp"


class Motor:
    def __init__(self, p: Params, joint: str):
        if joint not in JOINTS:
            raise ValueError(f"unknown joint {joint!r}, expected one of {JOINTS}")
        self.joint = joint
        m = lambda name: p[f"motor.{joint}.{name}"]
        g = lambda name: p[f"gearbox.{joint}.{name}"]

        self.torque_peak = m("torque_peak")
        self.torque_rated = m("torque_rated")
        self.kt = m("kt")
        self.i_max = m("i_peak_at_peak") / math.sqrt(2.0)     # A rms
        self.r_phase = m("r_phase")
        self.r_temp_coeff = m("r_temp_coeff")
        self.curve = m("curve")
        self.w_noload = m("w_noload")
        self.v_nominal = m("v_nominal")
        self.v_share = m("phase_voltage_share")
        self.drive_loss = m("drive_loss")
        self.fault_action = m("fault_action")
        self.v_over = m("v_over")
        self.v_under = m("v_under")
        self.t_fault = m("t_fault") if p["control.heat_cutoff"] else math.inf

        # Saturation: above rated torque the current rises faster than the torque,
        #   i = (tau / kt) * (1 + k * (tau - torque_rated) / (torque_peak - torque_rated))
        # with k set so that the peak torque takes the peak current of the data sheet.
        span = self.torque_peak - self.torque_rated
        k = self.i_max * self.kt / self.torque_peak - 1.0
        self._sat_slope = k / span if (m("saturation") and span > 0.0 and k > 0.0) else 0.0

        self.eta_drive = g("eta_drive")
        self.back_gain = 1.0 / g("eta_back")
        self.friction_coulomb = g("friction_coulomb")
        self.friction_viscous = g("friction_viscous")
        self.friction_smooth_w = g("friction_smooth_w")

        # The most torque the peak current can make. Equal to the peak torque as long as i_peak_at_peak is its current.
        # The small margin keeps rounding from reporting a current limit at exactly the peak torque.
        tau_i_max = self.torque_for_current(self.i_max)
        self._current_binds = tau_i_max < self.torque_peak * (1.0 - 1e-9)
        self._tau_cap = tau_i_max if self._current_binds else self.torque_peak
        self._curve_scale = self.torque_peak / CURVE_T[0]
        # The controller's per-joint torque limit (limits.<joint>.torque), written to the motor
        # as its torque limit setting. The runner lowers it; the demand is clamped to it.
        self.torque_limit = self.torque_peak
        self.fault = ""

    # ------------------------------------------------------------------ torque and current
    def current_for_torque(self, tau: float) -> float:
        """Phase current, A rms, for an electromagnetic torque at the output."""
        a = abs(tau)
        i = a / self.kt
        if self._sat_slope and a > self.torque_rated:
            i *= 1.0 + self._sat_slope * (a - self.torque_rated)
        return i

    def torque_for_current(self, i_rms: float) -> float:
        """Size of the torque a phase current makes. Inverse of current_for_torque."""
        a = abs(i_rms) * self.kt
        s = self._sat_slope
        if not s or a <= self.torque_rated:
            return a
        # s * tau^2 + (1 - s * rated) * tau - a = 0
        b = 1.0 - s * self.torque_rated
        return (-b + math.sqrt(b * b + 4.0 * s * a)) / (2.0 * s)

    def resistance(self, t_winding: float) -> float:
        """Phase resistance, ohm, at a winding temperature."""
        return self.r_phase * (1.0 + self.r_temp_coeff * (t_winding - T_REF))

    def copper_loss(self, tau: float, t_winding: float = T_REF) -> float:
        """Copper loss, W, when making a torque."""
        i = self.current_for_torque(tau)
        return 3.0 * self.resistance(t_winding) * i * i

    def available_torque(self, w: float, v_bus: float, t_winding: float = T_REF) -> float:
        """Most torque, N.m, the motor can make in the direction of w (rad/s, positive = with the torque).

        The curve is given at v_nominal. At another bus voltage its speed axis is scaled by
        v_bus / v_nominal, because the back-EMF is proportional to speed. For w <= 0
        (braking) the curve does not apply. In both cases the torque is also held to what
        the phase voltage left after the back-EMF can drive through the winding resistance.
        """
        cap = self._tau_cap
        if v_bus <= 0.0:
            if w > 0.0:
                return 0.0
            v_bus = 0.0
        # resistive drop: the current the drive can push at this bus voltage and speed
        i_fit = (self.v_share * v_bus - self.kt * w / 3.0) / self.resistance(t_winding)
        if i_fit < self.i_max:
            t_fit = self.torque_for_current(i_fit) if i_fit > 0.0 else 0.0
            if t_fit < cap:
                cap = t_fit
        if w <= 0.0:
            return cap
        ws = w * self.v_nominal / v_bus       # the speed at v_nominal with the same voltage margin
        if self.curve == "linear":
            t = 2.0 * self.torque_peak * (1.0 - ws / self.w_noload)
            if t > self.torque_peak:
                t = self.torque_peak
            elif t < 0.0:
                t = 0.0
        else:
            W, T = CURVE_W, CURVE_T
            if ws <= W[0]:
                t = T[0]
            elif ws >= W[-1]:
                t = 0.0
            else:
                i = 0
                while ws > W[i + 1]:
                    i += 1
                t = T[i] + (T[i + 1] - T[i]) * (ws - W[i]) / (W[i + 1] - W[i])
            t *= self._curve_scale
        return t if t < cap else cap

    def forced(self, w: float, v_bus: float, t_winding: float = T_REF) -> float:
        """Least braking torque, N.m, at this speed: 0 until the back-EMF passes what the bus can hold off."""
        emf = self.kt * abs(w) / 3.0 - self.v_share * max(v_bus, 0.0)
        return self.torque_for_current(emf / self.resistance(t_winding)) if emf > 0.0 else 0.0

    # ------------------------------------------------------------------ gearbox
    def _gearbox(self, tau_em: float, w: float) -> float:
        """Joint torque for a motor torque and a joint speed.

        Driving (torque with the motion) the joint gets eta_drive * tau_em. Backdriven
        (torque against the motion) it gets tau_em / eta_back. Both are a friction that
        grows with the load, so the change between them is blended over the same small
        speed as the Coulomb friction (tanh). At rest there is no loss and
        tau_joint = tau_em. Without the blend the torque on a held joint would jump
        each time its speed changed sign.
        """
        s = math.tanh(w / self.friction_smooth_w)
        d = s if tau_em >= 0.0 else -s        # +1 driving, -1 backdriven
        if d >= 0.0:
            gain = 1.0 + (self.eta_drive - 1.0) * d
        else:
            gain = 1.0 - (self.back_gain - 1.0) * d
        return gain * tau_em - self.friction_coulomb * s - self.friction_viscous * w

    # ------------------------------------------------------------------ step
    def step(self, cmd: MotorCommand, q: float, w: float, v_bus: float, t_winding: float, dt: float,
             scale: float = 1.0) -> MotorOutput:
        """One step. v_bus is the voltage at this motor's terminals. dt is unused (no internal state but the fault).

        scale (0 to 1) multiplies the torque after every other limit. The runner uses it for
        the legacy power cap; the output then says limited = "power".
        """
        if not self.fault:
            if v_bus > self.v_over:
                self.fault = "overvoltage"
            elif v_bus < self.v_under:
                self.fault = "undervoltage"
            elif t_winding >= self.t_fault:
                self.fault = "overtemp"

        if self.fault:
            return self._faulted(w, t_winding)

        least = self.forced(w, v_bus, t_winding)
        if not cmd.enabled and not least:
            # Drive powered, bridge off: no torque, only the gearbox friction and the fixed loss.
            tau_joint = self._gearbox(0.0, w)
            return MotorOutput(tau_joint, 0.0, 0.0, 0.0, self.drive_loss, 0.0, -tau_joint * w, self.drive_loss, "", "")

        limited = ""
        tau = 0.0 if not cmd.enabled else cmd.kp * (cmd.q_des - q) + cmd.kd * (cmd.w_des - w) + cmd.tau_ff
        peak = self.torque_limit if self.torque_limit < self.torque_peak else self.torque_peak
        if tau > peak:
            tau, limited = peak, "torque"
        elif tau < -peak:
            tau, limited = -peak, "torque"
        tau_demand = tau

        a = abs(tau)
        avail = self.available_torque(abs(w) if tau * w > 0.0 else -abs(w), v_bus, t_winding)
        if a > avail:
            # Name the limit that set the value: the peak current if the curve allows that much.
            limited = "current" if (self._current_binds and avail >= self._tau_cap) else "voltage"
            a = avail
        if scale < 1.0:
            a *= scale if scale > 0.0 else 0.0
            limited = "power"
        tau_em = a if tau >= 0.0 else -a
        if least and tau_em * w > -least * abs(w):
            tau_em, limited = (-least if w > 0.0 else least), "voltage"

        i = self.current_for_torque(tau_em)
        p_cu = 3.0 * self.resistance(t_winding) * i * i
        tau_joint = self._gearbox(tau_em, w)
        return MotorOutput(
            tau_joint, tau_em, tau_demand, i,
            tau_em * w + p_cu + self.drive_loss,
            p_cu, (tau_em - tau_joint) * w, self.drive_loss, limited, "",
        )

    def _faulted(self, w: float, t_winding: float) -> MotorOutput:
        """A faulted motor takes nothing from the bus and returns nothing to it.

        "coast": no torque, the joint feels only the gearbox friction (what the bridge's diodes would brake past the
        bus voltage is left out here).
        "short": the phases are shorted. The back-EMF (kt * w / 3 per phase, from power
        balance) drives a current through the winding resistance, which brakes the joint
        and heats the winding. Inductance is left out, so this is an upper bound at speed.
        """
        if self.fault_action == "short" and w != 0.0:
            i = self.kt * abs(w) / (3.0 * self.resistance(t_winding))
            a = self.torque_for_current(i)
            tau_em = -a if w > 0.0 else a
            p_cu = a * abs(w)
        else:
            i = tau_em = p_cu = 0.0
        tau_joint = self._gearbox(tau_em, w)
        return MotorOutput(tau_joint, tau_em, 0.0, i, 0.0, p_cu, (tau_em - tau_joint) * w, 0.0, "fault", self.fault)

    def reset(self) -> None:
        """Clear a latched fault."""
        self.fault = ""
