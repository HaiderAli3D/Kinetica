"""The controller board's loop: what a small controller can do over a CAN bus with motors that take an angle, a speed, two gains and a
torque in every command. It stands for firmware and has never run on a board.

One cycle (engine.control_every):

  - Each motor has its own moment on the bus, one after another (control.can_delay shared out). A new command reaches it then, and
    its answer carries the angle and speed it has at that moment, through sensor.*.
  - The board works the next commands out from the answers of the cycle before. It carries a picture of the arm along (q, w):
    the arm's own masses, moved by the torque it has asked for, put right by every reported angle (board.observer_rate), with
    what it cannot explain kept as an unknown load. A joint far from its picture has hit something: the picture starts again.
  - While following, a planned arm runs ahead of the picture under engine/follow.py's law, with every motor's limits in it. It
    never waits for a measurement, so it can be quick. The real arm is held to it by gains a drive with some give in it
    stands (board.speed_time, board.position_time), and the motors' own small loops, with the Hold gains (control.hold_kp and
    hold_kd), do the rest.
  - A command is held until the next one. In between, each motor closes Kp and Kd on its own encoder.

    t = Board(p, drive, dt, every)
    t.observe(); t.follow(...) or t.throw(...) or t.track(...) or t.off()      once per cycle
    ask = t.motors(i, q, w, top)                                               every step, i the step within the cycle

Torques at the output, N.m; angles rad. Everything is simulated.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from ..physics.model import believed, build_model
from ..physics.params import JOINTS, Params
from .batch import factor, solve
from .follow import NJ, follow
from .limits import RANGE, SPEED, SUPPLY, TORQUE

NOISE = 8192               # steps of noise drawn beforehand, used round and round
WARY = 0.75                # share of a power budget used while the arm is held or has just hit something: speeds are not what they should be
SLACK, LETS_GO = 2.0, 0.8  # N.m, a load worth letting go of, and what is left of it a cycle later
STILL = 1.0                # rad/s
BRISK = 2.0                # rad/s, below this the arm hardly changes within a cycle
SHARES = 3                 # goes at sharing out what a motor at its limit leaves undone
WILD = 3e4                 # rad/s^2, no joint speeds up faster by its own motor


def _ramp(u: float, to: float, t: float, rate: float):
    """A torque on its way from u to `to` for a time t: its integral, the integral of that, and where it gets to."""
    x, most = to - u, rate * t
    x = most if x > most else -most if x < -most else x
    r = abs(x) / rate
    return u * t + x * (t - 0.5 * r), 0.5 * u * t * t + x * (0.5 * t * t - 0.5 * t * r + r * r / 6.0), u + x


def _lower(M):
    return M[0][0], M[1][0], M[1][1], M[2][0], M[2][1], M[2][2], M[3][0], M[3][1], M[3][2], M[3][3]


class Board:
    def __init__(self, p: Params, drive, dt: float, every: int, like: "Board | None" = None):
        """like: another of the same arm. This one then only looks ahead (after) and never speaks to a motor."""
        self.dt, self.T = dt, dt * every
        self.locks: dict = {}                                # {joint number: rad}: joints that do not turn. They are no part of the arm's sums
        bus = min(float(p["control.can_delay"]), self.T)
        self.slot = [bus * (k + 0.5) / NJ for k in range(NJ)]            # s into the cycle: when each motor is spoken to
        self.lead = self.slot[0]                                         # the first of them: the state the commands are worked out for
        self._at = [min(int(s / dt + 1e-9), every - 1) for s in self.slot]
        self._part = [min(s / dt - i, 1.0) for s, i in zip(self.slot, self._at)]
        t, s, f = p.group("board"), p.group("sensor"), p.group("follow")
        self.slow, self.fast = ((3.0 * wo * self.T, 3.0 * wo * wo * self.T, wo ** 3 * self.T) for wo in (t["observer_rate"], t["observer_fast"]))
        self.alert_for = int(round(t["observer_fast_time"] / self.T))
        self.load_max, self.restart, self.restart_soon = t["disturbance_max"], t["restart_error"], max(t["restart_error"], t["restart_error_soon"])
        self.soon_for = int(round(t["restart_soon"] / self.T))
        self.most_u, self.most_w = float(p["control.can_torque"]), float(p["control.can_speed"])        # what fits a command, and an answer
        self.tc, self.tp = t["speed_time"], t["position_time"]
        self.guard_lead = t["guard_lead"]
        self.guard_kd = [t["guard_kd_rotation"] if j == "rotation" else t["guard_kd"] for j in JOINTS]
        self.kp, self.kd = float(p["control.hold_kp"]), float(p["control.hold_kd"])
        self.ref_tc, self.ref_tp, self.share = f["speed_time"], f["position_time"], f["accel_share"]
        k = p.group("strike")
        self.zone, self.soft, self.damp = k["guard_zone"], k["switch_width"], k["idle_damping"]
        self.lo, self.hi = [float(p[f"limits.{j}.q_min"]) for j in JOINTS], [float(p[f"limits.{j}.q_max"]) for j in JOINTS]
        self.motorset, self.v = drive.motors, float(p["supply.v_set"])
        self.past = [3.0 * m.v_share * self.v / m.kt for m in drive.motors]                 # rad/s, faster than the bus can hold off
        self.gears = [(m.eta_drive, m.back_gain, m.friction_coulomb, m.friction_viscous, m.friction_smooth_w) for m in drive.motors]
        self.rate = [float(p[f"motor.{j}.torque_rate"]) for j in JOINTS]
        self.rub = None                                      # (friction, m/s) of the pad's face, for an arm that only looks ahead
        self.cap = 0.0                                       # W the supply cannot pass, where that is known: the picture allows for it
        self.notices = int(round(float(p["control.contact_delay"]) / self.T)) + 2               # cycles from a fist that has stopped to the way back
        self.fixed_w, self.band = drive.fixed_w + float(p["supply.idle_w"]), drive.band
        # what the motors report
        self.lsb, self.lag = s["encoder_step"], s["speed_filter"]
        self._a = 1.0 - math.exp(-dt / self.lag)
        r = math.exp(-dt / self.lag)
        x, z = np.zeros(NJ), np.random.default_rng(int(s["seed"])).normal(0.0, 1.0, (0 if like else NOISE + 200, NJ))
        out = np.empty_like(z)
        for i in range(len(z)):
            x = r * x + math.sqrt(1.0 - r * r) * z[i]
            out[i] = x
        self._noise, self._i = (s["speed_noise"] * out[200:]).tolist(), 0
        # what the board takes the arm to be
        if like:
            self.m, self.site = like.m, like.site
        else:
            arm = build_model(believed(p))
            self.m, self.site = arm.mj, arm.fist_site
            self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
        self.d = mujoco.MjData(self.m)
        self._full, self._jac = np.zeros((NJ, NJ)), np.zeros((3, NJ))
        self.reset([0.0] * NJ, [0.0] * NJ)

    def reset(self, q, w, given=None) -> None:
        """The arm is here and moves like this, the motors giving `given` (None: what holds it still)."""
        self.q, self.w = [float(v) for v in q], [float(v) for v in w]
        self.lq, self.lw = list(self.q), list(self.w)
        self.M, self.h, self.J = self.dyn(self.q, self.w)
        self.load, self.dq, self.dw = [0.0] * NJ, [0.0] * NJ, [0.0] * NJ
        u = [float(v) for v in given] if given else [max(-m.torque_peak, min(m.torque_peak, b)) for b, m in zip(self.h, self.motorset)]
        self.u, self.told, self.lu = u, list(u), list(u)       # torque now, torque asked for, torque when the first command lands
        self.a1 = [0.0] * NJ
        self.cmd = [(0.0, 0.0, 0.0, 0.0, v) for v in u]
        self.next = list(self.cmd)
        self.sq, self.sw, self.was = list(self.q), list(self.w), list(self.w)
        self.seen_q, self.seen_w = list(self.q), list(self.w)
        self.turn = [0.0] * NJ                               # rad/s^2, how fast the reported speeds change
        self.top = [m.torque_peak for m in self.motorset]
        self.wf = list(self.w)
        self.code = [0] * NJ                                 # what held a joint back in this cycle, apart from the motor itself
        self.sure, self.lost = True, False
        self.alert = self.soon = 0                           # cycles left of looking harder, and of putting up with more
        self.pushes = False                                  # the arm is told to press on something: whatever it feels is that
        self.along = None
        self.restarts = 0

    # ------------------------------------------------------------------ what the arm is taken to be
    def dyn(self, q, w):
        """Mass matrix, bias torque and fist Jacobian, as lists."""
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:] = q, w
        mujoco.mj_step1(m, d)
        mujoco.mj_fullM(m, d, self._full)
        mujoco.mj_jacSite(m, d, self._jac, None, self.site)
        M, h, J = self._full.tolist(), d.qfrc_bias.tolist(), self._jac.tolist()
        for k in self.locks:                                 # the others move as if this were no joint: nothing is asked of its motor
            for r in M:
                r[k] = 0.0
            M[k] = [1.0 if i == k else 0.0 for i in range(NJ)]
            h[k] = 0.0
            for r in J:
                r[k] = 0.0
        return M, h, J

    def cut(self, u: float, w: float, k: int, top: float) -> float:
        """What motor k makes of a torque asked for at speed w: its limit, its curve, and its own braking past the bus voltage."""
        m = self.motorset[k]
        a = min(abs(u), top)
        fast = abs(w)
        if a > 0.0 and fast > 1.0:
            a = min(a, m.available_torque(fast if u * w > 0.0 else -fast, self.v))
        if fast > self.past[k]:
            b = m.forced(w, self.v)
            if u * w > 0.0 or a < b:
                return -b if w > 0.0 else b
        return a if u >= 0.0 else -a

    def _gear(self, u, w, slopes: bool = False):
        out, slope = [], []
        for (eta, back, fc, fv, ws), a, v in zip(self.gears, u, w):
            s = math.tanh(v / ws)
            d = s if a >= 0.0 else -s
            g, dg = (1.0 + (eta - 1.0) * d, 1.0 - eta) if d >= 0.0 else (1.0 - (back - 1.0) * d, back - 1.0)
            out.append(g * a - fc * s - fv * v)
            slope.append((1.0 - s * s) / ws * (fc + dg * abs(a)) + fv)
        return (out, slope) if slopes else out

    # ------------------------------------------------------------------ the cycle
    def observe(self) -> None:
        """First thing in a cycle: the arm as it is now, from the last answers, and as it will be when the first command lands."""
        T, q, w = self.T, self.q, self.w
        if self.sure:
            self.sure = False
        else:
            q0, w0, a0 = self.q0, self.w0, self.a0
            self.seen_q = [a + b * s + 0.5 * c * s * (s + self.dt) for a, b, c, s in zip(q0, w0, a0, self.slot)]     # what was to be seen
            self.seen_w = [b + c * (s - self.lag) for b, c, s in zip(w0, a0, self.slot)]
            off = [m - a for m, a in zip(self.sq, self.seen_q)]
            # just after a restart the speeds are guesses, and a drive that gives swings on for a while: no new start for each swing
            soon, self.soon = self.soon, max(self.soon - 1, 0)
            self.turn = [max(-WILD, min(WILD, (a - b) / T)) for a, b in zip(self.sw, self.was)]
            if self.lost or not max(map(abs, off)) < (self.restart_soon if soon else self.restart):
                self._start_again()
            else:
                # soon after it has hit something the unknown load is looked for faster
                M, still = self.M, max(map(abs, self.sw)) < STILL            # as reported: the picture may run away from an arm that is held
                if still and max(map(abs, off)) > 0.4 * self.restart:
                    self.alert = self.alert_for
                fix_q, fix_w, fix_load = self.fast if self.alert else self.slow
                self.alert = max(self.alert - 1, 0)
                for k, x in enumerate(off):
                    q[k] += fix_q * x
                    w[k] += fix_w * x
                    self.dq[k] -= fix_q * x                  # the planned arm stays where it is
                    self.dw[k] -= fix_w * x
                    # a push at the motors' limit is all they have and the joint's weight besides: cut off there, joint by joint, the rest would turn sideways
                    most = 2.0 * self.top[k] if self.pushes else self.top[k] if still or self.alert else max(self.load_max, abs(self.load[k]))
                    self.load[k] = max(-most, min(most, self.load[k] + fix_load * M[k][k] * x))
                    if abs(self.load[k]) > SLACK and self.load[k] * self.dq[k] > 0.0 and abs(self.dq[k]) > 0.5 * self.restart and not self.pushes:
                        self.load[k] *= LETS_GO              # what pushes the arm the way it is meant to go cannot hold it: off the pad at once
        self.was = list(self.sw)
        self._ahead()

    def _start_again(self) -> None:
        """The picture made from the answers alone, carried on as fast as the speeds have been changing."""
        for k in range(NJ):
            t, a = self.T - self.slot[k], self.turn[k]
            self.q[k] = self.sq[k] + self.sw[k] * t + a * (self.lag + 0.5 * t) * t
            self.w[k] = self.sw[k] + a * (t + self.lag)
        self.load, self.dq, self.dw = [0.0] * NJ, [0.0] * NJ, [0.0] * NJ
        self.lost = False
        self.restarts += 1
        self.alert, self.soon = self.alert_for, self.soon_for

    def fresh(self) -> None:
        """Something has pushed the arm about in a way the picture knows nothing of, and that is over: forget the picture, now."""
        self._start_again()
        self._ahead()

    def _ahead(self) -> None:
        """From the picture as of now to the moment the first command of this cycle lands."""
        for k, v in self.locks.items():
            self.q[k] = self.sq[k] = v
            self.w[k] = self.sw[k] = self.a1[k] = self.load[k] = self.dq[k] = self.dw[k] = 0.0
        q, w = self.q, self.w
        L, a = self.lead, self.a1
        self.lq = [x + v * L + 0.5 * c * L * L for x, v, c in zip(q, w, a)]
        self.lw = [v + c * L for v, c in zip(w, a)]
        self.lu = [_ramp(u, g, L, r)[2] for u, g, r in zip(self.u, self.told, self.rate)]
        self.M, self.h, self.J = self.dyn(self.lq, self.lw)
        self.code = [0] * NJ

    def _advance(self, u, top, plan=None, held=None):
        """The motors are told to give u, at the speeds there will be when the commands land; held: per joint None or (speed, damping)
        closed in the motor from then on. Carries the picture on to the next cycle. plan: what moves the planned arm, if there is one.
        Returns the mean acceleration, for the angles and for the speeds."""
        T, w = self.T, self.w
        self.top = top
        fast = self.lw                                       # the speeds the motors' curves are read at
        a = self.a1
        for go in (0, 1):
            if go:
                if max(map(abs, w)) < BRISK and max(map(abs, a)) * T < BRISK:
                    break
                # a second look, half way through the cycle: speeds, and with them the motors' curves and the arm's own dynamics, change in it
                t = 0.5 * T
                wm = [v + c * t for v, c in zip(w, a)]
                M, h, _ = self.dyn([x + 0.5 * (v + b) * t for x, v, b in zip(self.q, w, wm)], wm)
                fast = [v + c * 0.5 * (T + s) for v, c, s in zip(w, a, self.slot)]
                if held:
                    u = [x if g is None else x - g[1] * (v - b) for x, g, v, b in zip(u, held, fast, self.lw)]
            else:
                M, h = self.M, self.h
            one, two, end, told = [], [], [], []
            can = self.fit(u, fast, top, self.cap, False) if self.cap else None
            for k in range(NJ):
                s, r = self.slot[k], self.rate[k]
                new = can[k] if can else self.cut(u[k], fast[k], k, top[k])
                a0, a1, e = _ramp(self.u[k], self.told[k], s, r)
                b0, b1, e = _ramp(e, new, T - s, r)
                one.append((a0 + b0) / T + self.load[k])
                two.append(2.0 * (a1 + a0 * (T - s) + b1) / (T * T) + self.load[k])
                end.append(e)
                told.append(new)
            tj, slope = self._gear(one, w, True)             # friction is stiff near standstill: its slope is taken implicitly
            m = _lower(M)
            F = factor((m[0] + T * slope[0], m[1], m[2] + T * slope[1], m[3], m[4], m[5] + T * slope[2], m[6], m[7], m[8], m[9] + T * slope[3]))
            a = solve(F, [x - b for x, b in zip(tj, h)])
        self.told = told
        a_ = solve(F, [x - b for x, b in zip(self._gear(two, w), h)])
        if plan is not None:
            diff = [x - y - z for x, y, z in zip(plan, u, self.load)]
            if max(map(abs, diff)) > 1e-12 or any(self.dw) or any(self.dq):
                c, most = solve(F, diff), self.restart
                for k in range(NJ):
                    x = self.dq[k] + T * self.dw[k] + 0.5 * T * T * c[k]
                    v = self.dw[k] + T * c[k]
                    if abs(x) > most:                        # held by something: the plan waits for the arm
                        x, v = math.copysign(most, x), 0.0 if x * v > 0.0 else v
                    self.dq[k], self.dw[k] = x, v
        self.q0, self.w0, self.a0 = list(self.q), list(w), self.a1
        # the simulation moves an angle by the speed at the end of each of its steps: half a step's change of speed ahead of the arm
        self.q = [x + v * T + 0.5 * c * T * T + 0.5 * self.dt * T * b for x, v, c, b in zip(self.q, w, a_, a)]
        self.w = [v + c * T for v, c in zip(w, a)]
        self.a1 = list(solve(F, [x - b for x, b in zip(self._gear([x + z for x, z in zip(end, self.load)], self.w), h)]))
        self.u = end
        return a_, a

    def _held_to(self, ff, path) -> None:
        """Commands with the motors' own loops about the way the picture goes, half way through the time each command is in force."""
        a_, a = path
        most = self.most_u
        for k in range(NJ):
            t = self.slot[k] + 0.5 * self.T
            # the speed a motor goes by trails the true one by the filter's time
            wd = self.w0[k] + a[k] * (t - self.lag)
            self.next[k] = (self.q0[k] + self.w0[k] * t + 0.5 * a_[k] * t * t, max(-self.most_w, min(self.most_w, wd)), self.kp, self.kd, max(-most, min(most, ff[k])))

    def brake(self, u, q, w, top, tc: float, tp: float, lead: float = 0.0):
        """Near a joint limit no joint goes faster than it can still stop from. A band about that speed, as in follow(), not a
        switch: a switch holds the joint on the line by throwing full torque to and fro. Changes u. Returns per joint None or
        that speed and the damping that holds the joint to it."""
        M, h, zone, out = self.M, self.h, self.zone, [None] * NJ
        for k in range(NJ):
            x = q[k] + lead * w[k]
            up, down = self.hi[k] - x, x - self.lo[k]
            if up >= zone and down >= zone:
                continue
            m = M[k][k]
            for side, room in ((1.0, up), (-1.0, down)):
                if room < zone:
                    far = abs(room)
                    most = math.copysign(min(math.sqrt(2.0 * self.share * top[k] / m * far), far / tp), room)
                    least = side * h[k] + m * (most - side * w[k]) / tc         # the most torque towards this end
                    if side * u[k] > least:
                        if side * u[k] > least + 0.05:       # N.m, less is not worth a word
                            self.code[k] = RANGE
                        u[k] = side * max(least, -top[k])
                        out[k] = side * most, m / tc
        return out

    def fit(self, u, w, top, budget: float, tell: bool = True):
        """What each motor is asked for when the four may draw no more than budget W: what it can give at this speed and no more, or
        a joint that something stops would draw far more a moment later, and of that what fits: shaft power and copper loss. Joints
        that brake are spared. The same sum as in roll.c."""
        cut = [self.cut(x, v, k, t) for k, (x, v, t) in enumerate(zip(u, w, top))]
        shaft = drive = other = 0.0
        brake = []
        for k, (x, v) in enumerate(zip(cut, w)):
            m = self.motorset[k]
            own = abs(v) > self.past[k] and u[k] * v > 0.0 or abs(x) > abs(u[k]) + 1e-9       # that current comes from the motion
            i = 0.0 if own else m.current_for_torque(x)
            cu = 3.0 * m.r_phase * i * i
            f = min(max(-x * v / self.band, 0.0), 1.0)
            brake.append(None if own else f)
            shaft += max(x * v, 0.0)
            drive += (1.0 - f) * cu
            other += f * cu
        net = max(budget - self.fixed_w, 0.0)
        room = max(net - other, 0.0)
        hold = min(math.sqrt(net / max(other, 1e-9)), 1.0)
        push = 1.0 if shaft + drive <= room else 2.0 * room / (shaft + math.sqrt(shaft * shaft + 4.0 * drive * room) + 1e-9)
        out = []
        for k, (f, x) in enumerate(zip(brake, cut)):
            s = 1.0 if f is None else push + f * (hold - push)
            if tell and abs(x) * (1.0 - s) > 0.1:            # N.m, less is not worth a word
                self.code[k] = SUPPLY
            elif tell and abs(x) < abs(u[k]) - 0.1 and not self.code[k]:
                self.code[k] = SPEED
            out.append(x if f is None and not tell else u[k] if f is None else x * s)
        return out

    # ------------------------------------------------------------------ the three ways to move
    def follow(self, target, goal_w, top, straight: bool, most: float, budget: float = 0.0, full=None, ease: float | None = None, press=None) -> None:
        """The planned arm heads for target with torques up to top, and the real one is held to it with up to full (None: top).
        ease: share of full about the gravity torque, for an arm that has pushed at something for long enough.
        press: (n, N), push with so much force against a face whose normal is n. Along n the arm then has a force and no place to be."""
        full = full or top
        L, M, h = self.lead, self.M, self.h
        dq = [a + b * L for a, b in zip(self.dq, self.dw)]
        q, w = [a + b for a, b in zip(self.lq, dq)], [a + b for a, b in zip(self.lw, self.dw)]
        self.along = self._facing(press[0]) if press else None
        self.pushes = self.along is not None
        e = [a - b for a, b in zip(target, q)]
        if self.pushes:                                      # how deep the goal lies is what the force is for
            e = self._level(e)
        plan = follow(e, w, goal_w, M, h, top, self.ref_tc, self.ref_tp, self.share, straight, most)
        self.brake(plan, q, w, top, self.ref_tc, self.ref_tp)
        if self.pushes:
            plan = self._aside(plan)
        plan = [max(-t, min(t, a)) for a, t in zip(plan, top)]
        if ease is not None:
            plan = [max(b - ease * t, min(b + ease * t, a)) for a, b, t in zip(plan, h, full)]
        c = [(a / self.tp + b) / self.tc for a, b in zip(dq, self.dw)]
        u = [a + r[0] * c[0] + r[1] * c[1] + r[2] * c[2] + r[3] * c[3] - z for a, r, z in zip(plan, M, self.load)]
        if self.pushes:
            u, f = self._pressing(self._aside(u), press[1], full, budget)
            # the face pushes back with as much. The estimate would come late, and take the arm to be deep in the pad
            j, z, _ = self.along
            x = f - sum(a * b for a, b in zip(z, self.load))
            self.load = [a + x * b for a, b in zip(self.load, j)]
        self._give(u, full, ease)
        got = self._within(u, full, budget) if budget else u
        if got is not u:                                     # the planned arm has no more than the real one
            plan = [a + min(abs(x) - abs(y), 0.0) * math.copysign(1.0, a) if a * x > 0.0 else a for a, x, y in zip(plan, got, u)]
        path = self._advance(got, full, plan)
        if self.pushes:                                      # into the face the plan is where the arm is
            self.dq, self.dw = self._level(self.dq), self._level(self.dw)
        self._held_to(got, path)

    def _within(self, u, top, budget: float) -> list:
        """u cut to the budget, W. What the motors' own loops add to it counts too."""
        x = [self.kp * (a - b) + self.kd * (c - v) for a, b, c, v in zip(self.seen_q, self.sq, self.seen_w, self.sw)]
        both = [max(-t, min(t, a + b)) for a, b, t in zip(u, x, top)]
        return [a - (b - c) for a, b, c in zip(u, both, self.fit(both, self.lw, top, budget * WARY if self.alert else budget))]

    def _facing(self, n):
        """What the joints have to do with a face whose normal is n: the fist's Jacobian along it j (4), the joint motion z that takes the
        fist along n by 1 m and nowhere else with the least effort, and the mass the arm has there. None: no joint moves it that way."""
        J, F = self.J, factor(_lower(self.M))
        Y = [solve(F, J[i]) for i in range(3)]               # M^-1 J^T
        A = [[sum(J[i][k] * Y[c][k] for k in range(NJ)) for c in range(3)] for i in range(3)]
        x = sum(n[i] * A[i][c] * n[c] for i in range(3) for c in range(3))
        if x < 1e-2:                                         # 1/kg
            return None
        soft = 1e-3 * (A[0][0] + A[1][1] + A[2][2])          # an arm stretched out has a way it cannot go: it is not asked to
        a, b, c, d, e, f = A[0][0] + soft, A[0][1], A[0][2], A[1][1] + soft, A[1][2], A[2][2] + soft
        g = (d * f - e * e, c * e - b * f, b * e - c * d, a * f - c * c, b * c - a * e, a * d - b * b)
        det = a * g[0] + b * g[1] + c * g[2]
        v = [(g[0] * n[0] + g[1] * n[1] + g[2] * n[2]) / det, (g[1] * n[0] + g[3] * n[1] + g[4] * n[2]) / det, (g[2] * n[0] + g[4] * n[1] + g[5] * n[2]) / det]
        j = [n[0] * J[0][k] + n[1] * J[1][k] + n[2] * J[2][k] for k in range(NJ)]
        z = [Y[0][k] * v[0] + Y[1][k] * v[1] + Y[2][k] * v[2] for k in range(NJ)]
        k = sum(p * q for p, q in zip(j, z))
        return j, [q / k for q in z], 1.0 / x

    def _level(self, d) -> list:
        """A joint motion without what takes the fist into or off the face."""
        j, z, _ = self.along
        x = j[0] * d[0] + j[1] * d[1] + j[2] * d[2] + j[3] * d[3]
        return [a - x * b for a, b in zip(d, z)]

    def _aside(self, u) -> list:
        """Joint torques without the part that pushes the fist along the normal."""
        j, z, _ = self.along
        f = sum(b * (a - h) for b, a, h in zip(z, u, self.h))
        return [a - f * b for a, b in zip(u, j)]

    def _pressing(self, rest, force: float, top, budget: float) -> tuple:
        """The torques that press with this force (N) and hold the fist where it is on the face (rest), and the force that comes of it. Where a motor has not enough for
        both, or the budget (W) not, the push gets less: cut joint by joint it would turn, and the fist climb up the face."""
        j, _, m = self.along
        into = -sum(a * b for a, b in zip(j, self.lw))       # m/s
        f = force - m / self.tp * into
        for k in range(NJ):                                  # the motors give rest - f j
            if abs(j[k]) > 1e-6:
                room = (top[k] + rest[k]) / j[k] if j[k] > 0.0 else (rest[k] - top[k]) / j[k]
                if f > max(room, 0.0):
                    f = max(room, 0.0)
                    self.code = [TORQUE if i == k else 0 if c == TORQUE else c for i, c in enumerate(self.code)]
        u = [a - f * b for a, b in zip(rest, j)]
        if budget and f > 0.0 and self.fit(u, self.lw, top, budget, False) != u:
            low, high = 0.0, f
            for _ in range(6):
                f = 0.5 * (low + high)
                u = [a - f * b for a, b in zip(rest, j)]
                if self.fit(u, self.lw, top, budget, False) == u:
                    low = f
                else:
                    high = f
            f = low
            u = [a - f * b for a, b in zip(rest, j)]
            self.code[max(range(NJ), key=lambda i: abs(u[i]))] = SUPPLY
        return u, f

    def _give(self, u, top, ease=None) -> None:
        for k, t in enumerate(top):
            if not -t < u[k] < t:
                u[k] = t if u[k] > 0.0 else -t
                self.code[k] = self.code[k] or TORQUE
            if ease is not None:
                u[k] = max(self.h[k] - ease * t, min(self.h[k] + ease * t, u[k]))

    def throw(self, mu, go: float, n, a1, a2, top, budget: float = 0.0) -> None:
        """A strike in flight: the law of engine/strike.py for the state the arm will be in when the commands land, held for a cycle."""
        M, h, J, q, w = self.M, self.h, self.J, self.lq, self.lw
        m1, m2 = mu[0] * go, mu[1] * go
        d = [m1 * a1[i] + m2 * a2[i] - n[i] for i in range(3)]
        c = solve(factor(_lower(M)), [J[0][k] * d[0] + J[1][k] * d[1] + J[2][k] * d[2] for k in range(NJ)])
        cm = self.soft * (max(map(abs, c)) + 1e-9)
        u = []
        for k in range(NJ):
            s = max(-1.0, min(1.0, c[k] / cm))
            u.append(top[k] * s + (1.0 - abs(s)) * (h[k] - self.damp * M[k][k] * w[k]))
        self._throw(u, top, budget)

    def _throw(self, u, top, budget) -> None:
        """Torques for the driven joints: feed-forward alone, but for the damping that keeps a joint inside its range."""
        w = self.lw
        held = [g and (g[0], min(g[1], d)) for g, d in zip(self.brake(u, self.lq, w, top, self.tc, self.tp, self.guard_lead), self.guard_kd)]
        self._give(u, top)
        u = self.fit(u, w, top, budget) if budget else u
        self.dq, self.dw, self.pushes = [0.0] * NJ, [0.0] * NJ, False
        a = self._advance(u, top, None, held)[1]
        for k in range(NJ):
            self.next[k] = self._damped(k, u[k], held[k], a[k])

    def _damped(self, k: int, u: float, held, a: float) -> tuple:
        """The command that gives torque u when it lands and from then on is held to a speed by the motor's own damping. The speed the
        motor goes by trails the true one by the filter's time, which is allowed for. Both numbers fit their fields in the CAN frame:
        a torque too large for one is made with a nearer speed. The same in roll.c and Planner._roll_numpy."""
        if not held:
            return 0.0, 0.0, 0.0, 0.0, max(-self.most_u, min(self.most_u, u))
        wd, kd = held
        w = self.lw[k] - a * self.lag
        ff = u - kd * (wd - w)
        if not -self.most_u <= ff <= self.most_u:            # neither field of the command holds more: the same torque at the landing by a nearer speed
            ff = math.copysign(self.most_u, ff)
            wd = w + (u - ff) / kd
        if not -self.most_w <= wd <= self.most_w:
            wd = math.copysign(self.most_w, wd)
            ff = max(-self.most_u, min(self.most_u, u - kd * (wd - w)))
        return 0.0, wd, 0.0, kd, ff

    def track(self, q, w, a, top, budget: float = 0.0, touch=None) -> None:
        """A path with a timing (engine/punch.py): the angles, speeds and accelerations of the moment the commands land, held for a cycle.
        The torque is what the arm's own masses, gears and friction need for it, and more where the arm is off it. touch: (face, n, pad) of
        a pad the fist may be in, as in drive_on: its push is no unknown load."""
        M, h, wl = self.M, self.h, self.lw
        if touch:
            self._pushed(*touch)
        # a joint far off its way is not asked to come back faster than its own motor could bring it: through the masses the others would pay for it
        c = [x + max(-t / r[k], min(t / r[k], ((g - p) / self.tp + v - n) / self.tc)) for k, (x, g, p, v, n, t, r) in enumerate(zip(a, q, self.lq, w, wl, top, M))]
        ask = lambda c: [x - z for x, z in zip(self._ungear([r[0] * c[0] + r[1] * c[1] + r[2] * c[2] + r[3] * c[3] + b for r, b in zip(M, h)], w), self.load)]
        fits = lambda u: all(-m <= x <= m for x, m in zip(u, top))
        put = c
        for _ in range(SHARES):
            u = ask(c)
            if fits(u):
                break
            # a motor that has not enough does not turn the others off their way with what it cannot do
            t = [r[0] * c[0] + r[1] * c[1] + r[2] * c[2] + r[3] * c[3] + b for r, b in zip(M, h)]
            can = self._gear([max(-m, min(m, x)) + z for x, m, z in zip(u, top, self.load)], w)
            c = [a + (b - x) / M[k][k] if abs(u[k]) > top[k] else a for k, (a, b, x) in enumerate(zip(c, can, t))]
        else:
            if not fits(ask(c)):                             # too far off on several joints for that to come to an end: less of the whole correction
                low, high = 0.0, 1.0
                for _ in range(6):
                    s = 0.5 * (low + high)
                    low, high = (s, high) if fits(ask([p + s * (q - p) for p, q in zip(a, put)])) else (low, s)
                u = ask([p + low * (q - p) for p, q in zip(a, put)])
        self._give(u, top)
        u = self._within(u, top, budget) if budget else u
        self.dq, self.dw, self.pushes = [0.0] * NJ, [0.0] * NJ, False
        self._held_to(u, self._advance(u, top))

    def drive_on(self, on, face, n, pad, top, budget: float = 0.0) -> None:
        """The fist is in the pad: on along the way it came (on, engine/punch.py), at the pace the pad leaves it, with all the motors have for
        that way and in the punch's form. face: where the fist's centre is when it just touches. The pad's push is taken as
        its spec has it: without that the picture of the arm would run on into it. No further than the end of that way: it brakes when the pad and the motors together could only just stop it there."""
        M, h, w = self.M, self.h, self.lw
        deep, pace = self._depth(face, n)
        q, d = on.at(deep)
        c = [((g - p) / self.tp + pace * a - v) / self.tc for g, p, a, v in zip(q, self.lq, d, w)]
        row = lambda v: [r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + r[3] * v[3] for r in M]
        hold, push = [a + b for a, b in zip(row(c), h)], row(d)
        most = min((top[k] - math.copysign(1.0, push[k]) * hold[k]) / abs(push[k]) for k in range(NJ) if abs(push[k]) > 1e-3)
        stop = min((top[k] + math.copysign(1.0, push[k]) * hold[k]) / abs(push[k]) for k in range(NJ) if abs(push[k]) > 1e-3)
        most, stop = max(most, 0.0), max(stop, 1.0)
        k, power = pad.k, pad.n_exp
        room, m = max(on.end - deep, 0.0), max(sum(a * b for a, b in zip(push, d)), 1e-3)          # m, and kg along that way
        soak = k / (power + 1.0) * max(on.end ** (power + 1.0) - max(deep, 0.0) ** (power + 1.0), 0.0)             # J the pad's spring still takes
        go = min(most, max((math.sqrt(2.0 * (self.share * stop * room + soak / m)) - pace) / self.tc, -stop))
        u = self._ungear([a + go * b for a, b in zip(hold, push)], w)
        self.brake(u, self.lq, w, top, self.tc, self.tp, self.guard_lead)
        self._give(u, top)
        u = self.fit(u, w, top, budget) if budget else u
        self.dq, self.dw, self.pushes = [0.0] * NJ, [0.0] * NJ, False
        self._pushed(face, n, pad)
        self._advance(u, top)
        self.next = [self._damped(k, x, None, 0.0) for k, x in enumerate(u)]            # torque alone: the pad holds the arm off any angle it would be held to

    def after(self, x, face, n, top, budget: float = 0.0) -> tuple:
        """How the arm will stand and move (q, w) when the controller has noticed that the pad has stopped punch x (engine/punch.py, Throw):
        the picture alone, carried on from the moment the fist lands by what drive_on will ask for. Some 15 cycles, about 2 ms of work."""
        T = x.timed.seconds
        q, w, _ = x.timed.at(T)
        a = [(p - o) / self.T for p, o in zip(w, x.timed.at(T - self.T)[1])]
        self.reset(q, w)
        u = self._ungear([r[0] * a[0] + r[1] * a[1] + r[2] * a[2] + r[3] * a[3] + b for r, b in zip(self.M, self.h)], w)
        self.reset(q, w, [max(-t, min(t, v)) for v, t in zip(u, top)])
        left = self.notices
        for _ in range(50):
            self.drive_on(x.on, face, n, x.pad, top, budget)
            self._ahead()
            if self._depth(face, n)[1] <= 0.0:
                left -= 1
                if left <= 0:
                    break
        return list(self.lq), list(self.lw)

    def _depth(self, face, n) -> tuple:
        """m the fist is in the pad when the commands land, and m/s it goes on in. face: where the fist's centre is when it just touches."""
        x, w = self.d.site_xpos[self.site].tolist(), self.lw
        return sum((f - v) * c for f, v, c in zip(face, x, n)), -sum(n[i] * sum(self.J[i][k] * w[k] for k in range(NJ)) for i in range(3))

    def _pushed(self, face, n, pad) -> None:
        """The unknown load is known while the fist is in the pad: the pad's push, as its spec has it."""
        deep, pace = self._depth(face, n)
        if deep > 0.0:
            back = pad.k * deep ** pad.n_exp * max(1.0 + pad.damping * pace, 0.0)          # N
            push = [back * c for c in n]
            if self.rub:                                     # looking ahead (after): what slides along the face is held back, as in physics/contact.py
                J, w = self.J, self.lw
                v = [sum(J[i][k] * w[k] for k in range(NJ)) + pace * n[i] for i in range(3)]
                s = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
                if s > 1e-6:
                    t = [sum(v[i] / s * J[i][k] for i in range(3)) for k in range(NJ)]
                    m = 1.0 / max(sum(a * b for a, b in zip(t, solve(factor(_lower(self.M)), t))), 1e-9)
                    hold = min(self.rub[0] * back / math.sqrt(s * s + self.rub[1] ** 2), 0.7 * m / self.T)
                    push = [a - hold * b for a, b in zip(push, v)]
            self.load = [sum(push[i] * self.J[i][j] for i in range(3)) for j in range(NJ)]

    def _ungear(self, t, w) -> list:
        """What the motors have to give for these torques at the joints, at speeds w: _gear the other way round."""
        out = []
        for (eta, back, fc, fv, ws), x, v in zip(self.gears, t, w):
            s = math.tanh(v / ws)
            x += fc * s + fv * v
            out.append(x / (1.0 + (eta - 1.0) * abs(s)) if x * s >= 0.0 else x / (1.0 + (back - 1.0) * abs(s)))
        return out

    def off(self) -> None:
        """The motors are off: the arm coasts, and the picture is made again from what they report."""
        self.next = [(0.0, 0.0, 0.0, 0.0, 0.0)] * NJ
        self.cmd = list(self.next)
        self.told, self.u, self.pushes = [0.0] * NJ, [0.0] * NJ, False
        self._advance([0.0] * NJ, [0.0] * NJ)
        self.lost = True

    # ------------------------------------------------------------------ between the cycles
    def motors(self, i: int, q, w, top) -> list:
        """The torque each motor asks of itself in step i of the cycle, and its answer when its turn on the bus comes."""
        noise = self._noise[self._i]
        self._i = (self._i + 1) % NOISE
        a, wf, cmd, out = self._a, self.wf, self.cmd, [0.0] * NJ
        for k in range(NJ):
            f = wf[k] = wf[k] + (w[k] - wf[k]) * a
            f += noise[k]
            qd, wd, kp, kd, ff = cmd[k]
            u = ff
            if kd:
                u += kd * (wd - f)
            if kp:
                u += kp * (qd - q[k])
            if i == self._at[k]:
                qd, wd, kp, kd, ff = cmd[k] = self.next[k]
                part = self._part[k]
                x = q[k] + w[k] * part * self.dt
                self.sq[k] = round(x / self.lsb) * self.lsb if self.lsb else x
                self.sw[k] = max(-self.most_w, min(self.most_w, f))
                u = part * u + (1.0 - part) * (ff + kd * (wd - f) + kp * (qd - q[k]))
            t = top[k]
            out[k] = t if u > t else -t if u < -t else u
        return out

    # ------------------------------------------------------------------ looking ahead
    def preview(self, cycles: int, target, pace, top, straight: bool = False, most: float = math.inf):
        """Where the arm will be some cycles on (q, w and the motors' torque), its goal moving on at pace (rad/s) meanwhile."""
        T, q, w, u = self.T, list(self.lq), list(self.lw), list(self.lu)
        for i in range(cycles):
            M, h, _ = self.dyn(q, w) if i else (self.M, self.h, None)
            ask = follow([g + v * T * i - x for g, v, x in zip(target, pace, q)], w, [0.0] * NJ, M, h, top, self.ref_tc, self.ref_tp, self.share, straight, most)
            one = []
            for k in range(NJ):
                a, _, u[k] = _ramp(u[k], self.cut(ask[k], w[k], k, top[k]), T, self.rate[k])
                one.append(a / T)
            a = solve(factor(_lower(M)), [x - b for x, b in zip(self._gear(one, w), h)])
            q = [x + v * T + 0.5 * c * T * T for x, v, c in zip(q, w, a)]
            w = [v + c * T for v, c in zip(w, a)]
        return q, w, u
