"""The simulated controller: runs a punch program and sends one command per motor.

It stands for the loop of the controller board. On each of its cycles (control.board_rate) it reads
the joint angles and speeds as they were control.can_delay ago, starts any phase whose
condition is met, and updates the four motor commands. Between cycles the motors keep the
last command and close their own loop on it every simulation step. The fist's contact
signal reaches the controller control.contact_delay late. With control.ideal on there are
no cycles and no delays: everything is evaluated every step.

What a joint does in each mode
  hold    position loop at the angle it had when the phase started. With control.hold_feedforward on, its gains are
          control.punch_hold_kp and _kd, which a motor will take, and the torque it needs is worked out and fed forward.
          Off: the program's own gains, stiffer than a motor stands, and nothing fed forward: for comparing with an
          older planar model that holds its joints like that
  pos     position loop at the given angle (a target outside the joint's range is moved to
          the range end)
  torque  feed-forward torque. Clamped to limits.<joint>.torque, cut to zero when it would
          drive the joint faster than control.speed_limit, and ramped down to zero over the
          last control.limit_ramp before a range end (reversed beyond it) when
          control.range_guard is on
  brake   zero-speed command with control.brake_kd, so the motor's own loop gives full
          torque against the motion. Once the controller sees the joint slower than
          control.brake_stop_speed it holds it there
  limp    no torque

Limits that act here: the per-joint torque limit, the speed limit, the range guard and the
temperature thresholds (a warning event at control.t_warn, and at control.t_hold every joint
drops to Hold with the gains control.hold_kp and hold_kd). A joint that holds the angle it
has (hold, a stopped brake, temperature Hold) holds it even past its range end: pulled back
into range, a braked miss would swing back at full torque. The host computer
(control.host_rate) plays no part in a scripted punch.

Optional power budget (control.power_budget_w, 0 = off, which is the default). Without it
nothing shares the supply's power between the motors. On each cycle the controller estimates
what every motor draws: shaft power when it is positive (commanded torque x the delayed speed
feedback) plus copper loss from the motor's own current formula at the reported winding
temperature. The commanded torque of a joint under a position loop or a brake is worked
out from its gains and the delayed feedback, clamped to its torque limit. If the total
passes control.power_budget_w x (1 - control.power_budget_margin), every feed-forward
torque that drives its joint (torque with the motion, or at rest) is multiplied by one
factor, found by bisection, so the estimate fits. Position loops and brakes run inside
the motors and are not scaled. The estimate leaves out the fixed drive losses, the wiring
and whatever the speed gains before the next cycle: the margin is there for those.

Events are (time, name) pairs: first_motion, phase:<name>, brake_start, stopped,
temp_warn:<joint>, temp_hold:<joint>, range_passed:<joint>, power_budget (the first time
the budget cuts a torque).
"""
from __future__ import annotations

import math
from collections import deque
from typing import Sequence

import numpy as np

from .motor import Motor, MotorCommand
from .params import JOINTS, Params
from .program import JointAction, PunchProgram

_EPS = 1e-9
_N = len(JOINTS)


class Controller:
    def __init__(self, p: Params, program: PunchProgram, loads=None):
        """loads(q, w): the arm's mass matrix and bias torque, for the feed-forward of held joints. None: no feed-forward."""
        c = p.group("control")
        self.loads = loads
        self.own_holds = bool(c["hold_feedforward"])
        self.program = program
        self.ideal = bool(c["ideal"])
        self.period = 1.0 / c["board_rate"]
        self.can_delay = c["can_delay"]
        self.contact_delay = c["contact_delay"]
        self.range_guard = bool(c["range_guard"])
        self.limit_ramp = c["limit_ramp"]
        self.speed_limit = c["speed_limit"]
        self.t_warn = c["t_warn"]
        self.t_hold = c["t_hold"] if c["heat_cutoff"] else math.inf
        self.hold_kp, self.hold_kd = c["hold_kp"], c["hold_kd"]
        plain = JointAction()                        # the gains a program has by itself
        self.punch_kp, self.punch_kd = (c["punch_hold_kp"], c["punch_hold_kd"]) if self.own_holds else (plain.kp, plain.kd)
        self.brake_kd = c["brake_kd"]
        self.v_stop = c["brake_stop_speed"]
        self.return_speed = c["return_speed"]
        self.range_margin = c["range_event_margin"]
        self.q_min = [p[f"limits.{j}.q_min"] for j in JOINTS]
        self.q_max = [p[f"limits.{j}.q_max"] for j in JOINTS]
        self.torque_limits = [p[f"limits.{j}.torque"] for j in JOINTS]
        # optional power budget (off at 0)
        self.budget_w = float(c["power_budget_w"])
        self.budget_target = self.budget_w * (1.0 - float(c["power_budget_margin"]))
        self.budget_active = self.budget_w > 0.0
        self.budget_scale = 1.0                      # the factor applied on the last cycle
        self.budget_limited = [False] * _N           # joints whose torque the budget cut on the last cycle
        self.budget_estimate = 0.0                   # W, the estimate after scaling on the last cycle
        self._budget_noted = False
        # only used for the motor's formulas and torque limit, never stepped
        self._motors = [Motor(p, j) for j in JOINTS]

        self.phase = "start"                         # name of the phase that started last
        self.events: list[tuple[float, str]] = []
        self.t_first_motion: float | None = None
        self.t_brake: float | None = None
        self.t_stopped: float | None = None
        self.t_move_done: float | None = None
        self.hold_mode = False                       # dropped to Hold on temperature

        q0 = [float(v) for v in program.start_pose]
        self._act = [JointAction(mode="hold", kp=self.punch_kp, kd=self.punch_kd) for _ in JOINTS]
        self._q_hold = list(q0)
        self._braked = [False] * _N                  # a braking joint has been seen stopped
        self.cmds = [MotorCommand(q_des=q0[k], kp=self.punch_kp, kd=self.punch_kd) for k in range(_N)]
        self._pending = list(program.phases)
        self._started: dict[str, float] = {}
        self._dynamic: list[int] = []                # joints whose command depends on the feedback
        self._brake_joints: list[int] = []
        self._hist: deque = deque()
        self._next_tick = 0.0
        self._t_contact: float | None = None
        self._warned = [False] * _N
        self._passed = [False] * _N
        self._move: dict | None = None

    # ------------------------------------------------------------------ every step
    def step(self, t: float, q: Sequence[float], w: Sequence[float], temps: Sequence[float],
             contact: bool) -> list[MotorCommand]:
        """Called every simulation step with the true state. Returns the four commands in force.

        The same list of MotorCommand objects is returned each time and changed in place.
        """
        if contact and self._t_contact is None:
            self._t_contact = t
        if self.ideal:
            self._update(t, q, w, temps, self._t_contact is not None)
            return self.cmds
        hist = self._hist
        hist.append((t, tuple(q), tuple(w)))
        if t + _EPS < self._next_tick:
            return self.cmds
        while self._next_tick <= t + _EPS:
            self._next_tick += self.period
        t_seen = t - self.can_delay + _EPS
        while len(hist) > 1 and hist[1][0] <= t_seen:
            hist.popleft()
        _, qm, wm = hist[0]
        seen = self._t_contact is not None and t >= self._t_contact + self.contact_delay - _EPS
        self._update(t, qm, wm, temps, seen)
        return self.cmds

    @property
    def moving(self) -> bool:
        """True while the arm is being moved to a pose by go_to."""
        return self._move is not None and self.t_move_done is None

    def go_to(self, pose: Sequence[float], t: float) -> None:
        """Move every joint to pose at control.return_speed, then hold it there. Ends the program."""
        start = [c.q_des if (c.kp > 0.0 and c.enabled) else None for c in self.cmds]
        self._move = {"target": [min(max(float(v), lo), hi) for v, lo, hi in zip(pose, self.q_min, self.q_max)],
                      "q_des": start, "t": t}
        self._pending = []
        self._dynamic = []
        self.t_move_done = None

    # ------------------------------------------------------------------ one controller cycle
    def _update(self, t, q, w, temps, contact_seen) -> None:
        for k in range(_N):
            temp = temps[k]
            if temp >= self.t_warn and not self._warned[k]:
                self._warned[k] = True
                self.events.append((t, f"temp_warn:{JOINTS[k]}"))
            if temp >= self.t_hold and not self.hold_mode:
                self._enter_hold(t, q, JOINTS[k])
            qk = q[k]
            if not self._passed[k] and (qk < self.q_min[k] - self.range_margin or qk > self.q_max[k] + self.range_margin):
                self._passed[k] = True
                self.events.append((t, f"range_passed:{JOINTS[k]}"))
        if self.hold_mode:
            if self.budget_active:
                self._clear_budget()
            return
        if self._move is not None:
            self._update_move(t, q)
            if self.budget_active:
                self._clear_budget()
            return

        if self._pending:
            again = True
            while again:
                again = False
                for ph in self._pending:
                    if self._met(ph.start, t, q, contact_seen):
                        self._pending.remove(ph)
                        self._start_phase(ph, t, q)
                        again = True
                        break

        for k in self._dynamic:
            a = self._act[k]
            c = self.cmds[k]
            if a.mode == "torque":
                c.tau_ff = self._guarded_torque(k, a.value, q[k], w[k])
            elif not self._braked[k] and abs(w[k]) < self.v_stop:      # brake: seen stopped, hold here
                self._braked[k] = True
                self._q_hold[k] = q[k]
                c.q_des, c.w_des, c.kp, c.kd, c.tau_ff = q[k], 0.0, a.kp, a.kd, 0.0

        if self.budget_active:
            self._apply_budget(t, q, w, temps)
        if self.own_holds:
            self._feed_holds(q, w)

        if self.t_brake is not None and self.t_stopped is None:
            if all(self._braked[k] for k in self._brake_joints) and all(abs(v) < self.v_stop for v in w):
                self.t_stopped = t
                self.events.append((t, "stopped"))
                if self.program.end_pose is not None:
                    self.go_to(self.program.end_pose, t)

    def _guarded_torque(self, k: int, tau: float, q: float, w: float) -> float:
        limit = self.torque_limits[k]
        if tau > limit:
            tau = limit
        elif tau < -limit:
            tau = -limit
        if tau * w > 0.0 and abs(w) > self.speed_limit:
            return 0.0
        if self.range_guard and tau != 0.0:
            room = (self.q_max[k] - q) if tau > 0.0 else (q - self.q_min[k])
            s = room / self.limit_ramp
            if s < 1.0:
                tau *= s if s > -1.0 else -1.0
        return tau

    def _feed_holds(self, q, w) -> None:
        """Joints that hold: gains a motor will take (control.punch_hold_kp and _kd), with the torque that gravity and the driven
        joints put on them fed forward."""
        held = [k for k in range(_N) if self._act[k].mode == "hold"]
        driven = [k for k in range(_N) if self._act[k].mode in ("torque", "brake") and not self._braked[k]]
        for k in held:
            self.cmds[k].kp, self.cmds[k].kd = self.punch_kp, self.punch_kd
        if self.loads is None or not held:
            return
        M, h = self.loads(q, w)
        acc = []
        if driven:
            tau = []
            for k in driven:
                m, c = self._motors[k], self.cmds[k]
                u = c.tau_ff if self._act[k].mode == "torque" else c.kd * (c.w_des - w[k])
                most = min(self.torque_limits[k], m.available_torque(abs(w[k]) if u * w[k] > 0.0 else -abs(w[k]), m.v_nominal))
                tau.append(m._gearbox(min(max(u, -most), most), w[k]) - h[k])
            acc = np.linalg.solve(M[np.ix_(driven, driven)], tau)
        for k in held:
            u = float(h[k] + sum(M[k][j] * a for j, a in zip(driven, acc)))
            self.cmds[k].tau_ff = min(max(u, -self.torque_limits[k]), self.torque_limits[k])

    def _clear_budget(self) -> None:
        self.budget_scale = 1.0
        for k in range(_N):
            self.budget_limited[k] = False

    def _apply_budget(self, t: float, q, w, temps) -> None:
        """Scale the driving feed-forward torques so the estimated draw fits the power budget."""
        fixed = 0.0
        drive = []                                   # (joint index, torque, speed) of what can be scaled
        for k in range(_N):
            self.budget_limited[k] = False
            c = self.cmds[k]
            if not c.enabled:
                continue
            mot = self._motors[k]
            wk = w[k]
            if self._act[k].mode == "torque" and c.kp == 0.0 and c.kd == 0.0:
                tau = c.tau_ff
                if tau != 0.0 and tau * wk >= 0.0:
                    drive.append((k, tau, wk))
                    continue
            else:
                tau = c.kp * (c.q_des - q[k]) + c.kd * (c.w_des - wk) + c.tau_ff
            peak = min(self.torque_limits[k], mot.torque_peak)
            tau = min(max(tau, -peak), peak)
            shaft = tau * wk
            fixed += (shaft if shaft > 0.0 else 0.0) + mot.copper_loss(tau, temps[k])

        def total(s: float) -> float:
            p = fixed
            for k, tau, wk in drive:
                p += s * tau * wk + self._motors[k].copper_loss(s * tau, temps[k])
            return p

        full = total(1.0)
        if not drive or full <= self.budget_target:
            self.budget_scale = 1.0
            self.budget_estimate = full
            return
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            if total(mid) > self.budget_target:
                hi = mid
            else:
                lo = mid
        self.budget_scale = lo
        self.budget_estimate = total(lo)
        for k, tau, _ in drive:
            self.cmds[k].tau_ff = tau * lo
            self.budget_limited[k] = True
        if not self._budget_noted:
            self._budget_noted = True
            self.events.append((t, "power_budget"))

    def _in_range(self, k: int, q: float) -> float:
        return min(max(q, self.q_min[k]), self.q_max[k])

    def _met(self, s: dict, t: float, q, contact_seen: bool) -> bool:
        kind = s["type"]
        if kind == "time":
            return t >= s["t"] - _EPS
        if kind == "angle":
            d = s["dir"]
            return q[JOINTS.index(s["joint"])] * d >= s["value"] * d
        if kind == "contact":
            return contact_seen
        if kind == "after":
            t0 = self._started.get(s["phase"])
            return t0 is not None and t >= t0 + s["delay"] - _EPS
        if kind == "any":
            return any(self._met(sub, t, q, contact_seen) for sub in s["of"])
        raise ValueError(f"unknown phase start type {kind!r}")

    def _start_phase(self, ph, t: float, q) -> None:
        self._started[ph.name] = t
        self.phase = ph.name
        self.events.append((t, f"phase:{ph.name}"))
        for joint, a in ph.actions.items():
            k = JOINTS.index(joint)
            self._act[k] = a
            c = self.cmds[k]
            c.enabled = True
            c.w_des = 0.0
            c.tau_ff = 0.0
            self._braked[k] = False
            if a.mode == "hold":
                self._q_hold[k] = q[k]
                c.q_des, c.kp, c.kd = q[k], a.kp, a.kd
            elif a.mode == "pos":
                c.q_des, c.kp, c.kd = self._in_range(k, a.value), a.kp, a.kd
            elif a.mode == "torque":
                c.kp = c.kd = 0.0
            elif a.mode == "brake":
                c.kp, c.kd = 0.0, self.brake_kd
            elif a.mode == "limp":
                c.kp = c.kd = 0.0
            else:
                raise ValueError(f"phase '{ph.name}', {joint}: unknown mode {a.mode!r}")
            if a.mode in ("pos", "torque", "brake") and self.t_first_motion is None:
                self.t_first_motion = t
                self.events.append((t, "first_motion"))
            if a.mode == "brake" and self.t_brake is None:
                self.t_brake = t
                self.events.append((t, "brake_start"))
        self._dynamic = [k for k in range(_N) if self._act[k].mode in ("torque", "brake")]
        self._brake_joints = [k for k in range(_N) if self._act[k].mode == "brake"]

    def _enter_hold(self, t: float, q, joint: str) -> None:
        self.hold_mode = True
        self.events.append((t, f"temp_hold:{joint}"))
        self._pending = []
        self._dynamic = []
        for k in range(_N):
            c = self.cmds[k]
            c.q_des, c.w_des, c.kp, c.kd, c.tau_ff, c.enabled = q[k], 0.0, self.hold_kp, self.hold_kd, 0.0, True

    def _update_move(self, t: float, q) -> None:
        mv = self._move
        step = self.return_speed * (t - mv["t"])
        mv["t"] = t
        done = True
        h = self.loads(q, [0.0] * _N)[1] if self.own_holds and self.loads else [0.0] * _N
        for k in range(_N):
            goal = mv["target"][k]
            cur = mv["q_des"][k]
            if cur is None:
                cur = q[k]
            gap = goal - cur
            c = self.cmds[k]
            if abs(gap) <= step:
                cur, c.w_des = goal, 0.0
            else:
                cur += step if gap > 0.0 else -step
                c.w_des = self.return_speed if gap > 0.0 else -self.return_speed
                done = False
            mv["q_des"][k] = cur
            c.q_des, c.kp, c.kd, c.tau_ff, c.enabled = cur, self.punch_kp, self.punch_kd, float(h[k]), True
        if done and self.t_move_done is None:
            self.t_move_done = t
            self.events.append((t, "pose_reached"))
