"""The strike planner: a full strike on any point of the pad, from where the arm is or from a drawn-back pose.

The law. Every motor gives all it has, and the only question at each instant is which way.
With t_go the share of the strike still to come (1 at the start, 0 at contact), the arm pushes
the fist along

    d = -n + t_go (mu1 a1 + mu2 a2)        n the pad's normal, a1 and a2 its face axes

and joint k takes the sign of c_k = (M^-1 J^T d)_k, the fist acceleration along d that a unit of
its torque makes. This is the shape of the time-optimal answer for a point mass (a costate that
is linear in time), so the pitch-first, elbow-later timing of a straight punch comes out of it
by itself. Two numbers, mu1 and mu2, decide where on the face the fist lands.

Which way is never a bare sign. A sign makes a joint that sits on the line between the two throw full
torque one way and the other on every update, which no motor does. So the torque fades through zero
over a band (switch_width), a joint near its range end is held to the speed it can still stop from
(guard_zone), and the motors' torque changes no faster than motor.<joint>.torque_rate. The law is
worked out once in each cycle of the controller board and held, here as in engine/board.py.

    here()     the hardest strike on a point from the arm's present state, moving or not
    windup()   the best pose to draw back to first, and the strike from it
    strike()   whichever of the two is worth more, the time to draw back counted against it
    onward()   here(), or else windup() from the same place, for an arm that is on its way already
    quick()    a strike that is known already, fitted to another spot or a moving arm
    aim()      mu again from the state in flight, so what the plan left out is put right

All of them run the law for hundreds or thousands of choices at once. roll.c does that in a few
milliseconds; without a compiler the same sums run in numpy (engine/batch.py), about 20 times
slower, on a smaller search. The engine lets each take its time before it uses the answer
(strike.plan_time, quick_time and aim_time). The law stands for firmware and has never run on a real arm.

A power limit is given as W, or as (W, W): what the supply can never pass, and a budget the
controller keeps, worked out once per cycle and held with the torques.

Everything here is simulated.
"""
from __future__ import annotations

import copy
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from ..physics.contact import STICK, friction_of
from ..physics.model import believed, build_model, forearm_spots
from ..physics.motor import Motor
from ..physics.params import JOINTS, Params
from ..physics.target import TargetSpec, _face_axes, load_targets
from . import kernel
from .batch import BatchArm, factor, solve

NJ = 4
_DIAG = (0, 2, 5, 9)
_TAB = 512                 # points in the torque against speed table
PAD = 19                   # numbers of roll.c's Par that say where the pad is and what it is like
DETOUR = 0.15              # s, about what going round the pad or the post adds to a draw back
WINDOW = 0.02              # s after contact that a rollout looks at: the peak has been by then
LAND_OK = 0.002            # m, a landing this near the point is on it
KEEPS = 0.97               # a correction in flight that costs more of the force than this is weighed against others and against none
SLAM = 1500.0              # N, the most that counts for: where every strike does it, the force and the landing choose among them
FAR_OFF = 0.03             # m, a correction in flight that lands this far off is worse than one that runs the arm into itself
STEP_MU = 0.02             # share of 1 + |mu|, the step for the landing's slope
SPLIT = 96                 # arms in one piece of work: small, because the processor's cores are not equally fast
# how the search is sized: with roll.c, and without it
FAST = {"sample": 6000, "keep": 32, "best": 8, "spread": 40, "rounds": 3, "grid": 23, "quick": 9, "quick_keep": 12}
SLOW = {"sample": 900, "keep": 8, "best": 4, "spread": 24, "rounds": 1, "grid": 13, "quick": 0, "quick_keep": 0}
TABLE = 24000              # poses to draw starts from
# What the expected force depends on and nobody has measured, each group of parameters varied together over its low and high value
UNSURE = (("gearbox.*.eta_drive", "gearbox.*.eta_back"), ("gearbox.*.friction_coulomb",), ("motor.*.rotor_inertia",), ("motor.*.torque_rate",), ("pad.friction",),
          ("control.model_error",))


@dataclass
class Solution:
    """One planned strike."""
    mu: tuple               # mu1, mu2
    T: float                # s, the time over which t_go runs from 1 to 0
    land: tuple             # m, where on the face it should land (along a1, a2, from the face centre)
    force: float            # N, the peak force expected
    speed: float            # m/s along the normal at contact
    t_contact: float        # s from the start
    error: float = 0.0      # m, between land and the point asked for
    side: float = 0.0       # m/s along the face at contact
    value: float = 0.0      # N, the force less what counts against this strike
    start: tuple | None = None   # rad, the pose to throw from, None: from where the arm is
    depth: float = 0.0      # m, about how deep it goes: the stopping distance
    low: float = 0.0        # N, how little and how much it may be, by what is not known of the arm (Planner.spread). 0: not worked out
    high: float = 0.0
    own: "Solution | None" = None        # when this one draws back first: the strike without, which is what a moving fist can be thrown on by


class Planner:
    """Rollouts and the search. Make a new one after a parameter change."""

    def __init__(self, p: Params):
        self.p = p = believed(p)                             # the arm as the controller takes it to be
        model = build_model(p)
        self.arm = BatchArm(model)
        s = self.s = p.group("strike")
        self.dt, self.dt_fine, self.t_max = s["plan_dt"], s["plan_dt_fine"], s["t_max"]
        self.soft, self.damp, self.mu_max = s["switch_width"], s["idle_damping"], s["search_range"]
        self.horizons = (s["horizon_short"], s["horizon_mid"], s["horizon_long"])
        self.guard_share, self.guard_zone = p["follow.accel_share"], s["guard_zone"]
        self.guard_tc, self.guard_tp = p["board.speed_time"], p["board.position_time"]
        self.guard_lead = p["board.guard_lead"]
        self.guard_kd = np.array([p["board.guard_kd_rotation" if j == "rotation" else "board.guard_kd"] for j in JOINTS])[:, None]
        self.most_u, self.most_w = p["control.can_torque"], p["control.can_speed"]
        self.hold, self.step = p["engine.control_every"], p["engine.dt"]
        bus = min(p["control.can_delay"], self.hold)         # each motor's turn on the bus, s after the first one's: as Board.slot
        self.late = [bus * k / NJ for k in range(NJ)]
        self.rate = min(p[f"motor.{j}.torque_rate"] for j in JOINTS)
        self.fist_r = p["geometry.fist_collision_radius"]
        self.q_min = np.array([p[f"limits.{j}.q_min"] for j in JOINTS])[:, None]
        self.q_max = np.array([p[f"limits.{j}.q_max"] for j in JOINTS])[:, None]
        ends = p.group("contact")                             # where the arm's own parts meet. A joint that has none there turns all the way round
        self.stop_min, self.stop_max = (np.array([ends.get(f"{j}_{e}", far) for j in JOINTS])[:, None] for e, far in (("min", -99.0), ("max", 99.0)))
        self.spare_min = np.clip(self.q_min - self.stop_min, 0.0, s["stop_spare"])      # no more than there is past the range's end
        self.spare_max = np.clip(self.stop_max - self.q_max, 0.0, s["stop_spare"])
        self.motors = [Motor(p, j) for j in JOINTS]
        self.peak = np.array([min(m.torque_peak, p[f"limits.{j}.torque"]) for m, j in zip(self.motors, JOINTS)])
        self.eta = np.array([m.eta_drive for m in self.motors])[:, None]
        self.back = np.array([m.back_gain for m in self.motors])[:, None]
        self.fc = np.array([m.friction_coulomb for m in self.motors])[:, None]
        self.fv = np.array([m.friction_viscous for m in self.motors])[:, None]
        self.ws = np.array([m.friction_smooth_w for m in self.motors])[:, None]
        self.w_top = 60.0                                    # rad/s, how far the table goes: past what any of the motors reaches by itself
        grid, v = np.linspace(0.0, self.w_top, _TAB), p["supply.v_set"]
        self.table = np.array([[m.available_torque(w, v) for w in grid] for m in self.motors])
        self.fixed_w = sum(m.drive_loss for m in self.motors) + p["supply.idle_w"]
        self.band = p["power.brake_band"]
        self._k_cu = [3.0 * m.r_phase / m.kt ** 2 for m in self.motors]
        self.holds = np.array([m.v_share * v for m in self.motors])[:, None]      # V rms per phase the bus can hold off, wire left out
        M = self.arm.dynamics([np.array([v]) for v in (1.0, 0.0, 0.0, 1.0)], [np.zeros(1)] * NJ)[0]
        self.brakes = self.guard_share * self.peak[:, None] / np.array([[float(np.ravel(M[k])[0])] for k in _DIAG])      # rad/s^2, about what each joint can be stopped with
        self.fixed = Fixed(p)
        self.slow = p["pad.slide_speed"]
        self.firm_k = load_targets()["firm_bag_5cm"].k
        self.lib = kernel.load()
        self.size = FAST if self.lib else SLOW
        self.workers = int(os.environ.get("KINETICA_THREADS") or max(1, min(8, (os.cpu_count() or 2) // 2)))
        self._pool = None
        self._par0 = self._par_fixed() if self.lib else None
        self._starts = None
        self._others = None

    # ------------------------------------------------------------------ rollouts
    def roll(self, q0, w0, target: TargetSpec, mu, T, dt: float, torque=None, cap_w=0.0, t0: float = 0.0,
             t_max: float | None = None, window: float = WINDOW, u0=None) -> dict:
        """Run the law for N choices of mu (2, N) and T (N) at once, t0 into the strike. q0 and w0: one state
        (4) or one each (4, N). u0: N.m, the motors' torque at that moment, None: what holds the arm still there. Per arm: t of contact (inf: none), land (2), speed into the face, side (speed along
        it), force (peak), slip (m along the face while touching), over (rad past a joint range before contact), gap (m to the post and base) and near (m from forearm
        or elbow to the pad), both before contact, meet (rad past the place where the arm's own parts meet, below 0 short of it, the blow
        included), q, w and the motors' torque u at the end. A control cycle begins at t0."""
        mu, T = np.asarray(mu, dtype=float), np.asarray(T, dtype=float)
        N = mu.shape[1]
        q0, w0 = (np.ascontiguousarray(np.broadcast_to(np.asarray(a, dtype=float).reshape(NJ, -1), (NJ, N))) for a in (q0, w0))
        u0 = np.full((NJ, N), np.nan) if u0 is None else np.ascontiguousarray(np.broadcast_to(np.asarray(u0, dtype=float).reshape(NJ, -1), (NJ, N)))
        lim = self.peak if torque is None else np.asarray(torque, dtype=float)
        f = self._roll_c if self.lib else self._roll_numpy
        cap, budget = cap_w if isinstance(cap_w, (tuple, list)) else (cap_w, 0.0)
        return f(q0, w0, u0, target, mu, T, dt, lim, (float(cap), float(budget)), t0, self.t_max if t_max is None else t_max, window)

    def _par_fixed(self) -> np.ndarray:
        a, col = self.arm, lambda v: np.asarray(v, dtype=float).ravel().tolist()
        x = [a.l1, a.l2, a.g, *a.rotor, *col(a.body)]
        self._at_lim = len(x)                                # where roll.c's Par has what each call fills in: 4 torque limits,
        x += [*[0.0] * 4, *col(self.q_min), *col(self.q_max), *col(self.stop_min), *col(self.stop_max), *col(self.eta), *col(self.back), *col(self.fc), *col(self.fv), *col(self.ws),
              *self._k_cu, *[m._sat_slope for m in self.motors], *[m.torque_rated for m in self.motors],
              *[m.kt for m in self.motors], *[m.r_phase for m in self.motors], *col(self.holds),
              self.soft, self.damp, self.guard_share, self.guard_zone, self.guard_tc, self.guard_tp, self.guard_lead, *col(self.guard_kd), *self.late, self.hold, self.step, self.rate, self.band,
              self.w_top, self.fixed_w, self.slow, self.most_u, self.most_w]
        self._at_cap = len(x)                                # the two power limits, and the pad right after them
        x += [0.0] * (2 + PAD)
        fore = self.fixed.pad_spots[1:]
        x += [self.fist_r, *[s for s, _ in fore], *[r for _, r in fore], float(len(self.fixed.boxes)),
              *self.fixed.boxes.ravel().tolist()]
        assert len(x) == self.lib.par_size()
        return np.array(x)

    def _roll_c(self, q0, w0, u0, target, mu, T, dt, lim, cap_w, t0, t_max, window) -> dict:
        N = mu.shape[1]
        n = np.asarray(target.normal, dtype=float)
        a1, a2 = _face_axes(n)
        par = self._par0.copy()
        par[self._at_lim:self._at_lim + 4] = lim
        par[self._at_cap:self._at_cap + 2 + PAD] = [*cap_w, *n, *a1, *a2, *(np.asarray(target.pos) + self.fist_r * n), target.half_size, target.k,
                                                    target.n_exp, target.damping, 0.0 if target.kind == "none" else 1.0, target.thickness, friction_of(target, self.p)]
        mu, T = np.ascontiguousarray(mu), np.ascontiguousarray(T)
        tc, vn, vs, pk, over, gap, slip, near, meet = (np.empty(N) for _ in range(9))
        land, q, w, u = np.empty((2, N)), np.empty((NJ, N)), np.empty((NJ, N)), np.empty((NJ, N))

        at = kernel.at
        ins, outs = [at(x) for x in (q0, w0, u0, mu, T)], [at(x) for x in (tc, land, vn, vs, pk, over, gap, slip, near, meet, q, w, u)]
        par_, table = at(par), at(self.table)

        def part(a, b):
            self.lib.roll(N, a, b, par_, table, _TAB, *ins, t0, t_max, dt, window, *outs)
        k = min(4 * self.workers, N // SPLIT)
        if k < 2:
            part(0, N)
        else:                                                # ctypes lets the other threads run
            self._pool = self._pool or ThreadPoolExecutor(self.workers, thread_name_prefix="kinetica-roll")
            cut = [4 * round(N * i / k / 4) for i in range(k)] + [N]
            for job in [self._pool.submit(part, a, b) for a, b in zip(cut, cut[1:])]:
                job.result()
        return {"t": tc, "land": land, "speed": vn, "side": vs, "force": pk, "over": over, "gap": gap, "slip": slip, "near": near, "meet": meet, "q": q, "w": w, "u": u}

    def _roll_numpy(self, q0, w0, u0, target, mu, T, dt, lim, cap_w, t0, t_max, window) -> dict:
        """The same as roll.c. Change the two together."""
        n = np.asarray(target.normal, dtype=float)
        a1, a2 = _face_axes(n)
        aim = np.asarray(target.pos) + self.fist_r * n
        N = mu.shape[1]
        lim = lim[:, None]
        ramp = self.rate * dt
        q, w, was = q0.copy(), w0.copy(), u0
        tc = np.full(N, np.inf)
        la, vn, vs, pk = np.full((2, N), 9.0), np.zeros(N), np.zeros(N), np.zeros(N)
        over, gap, slip, near, meet = np.zeros(N), np.full(N, 9.0), np.zeros(N), np.full(N, 9.0), np.full(N, -9.0)
        cap_w, budget = cap_w
        hold = max(int(round(self.hold / dt)), 1)            # the law is worked out once per control cycle and held
        mu_pad, half, r_ = friction_of(target, self.p), target.half_size, self.fist_r
        off = np.zeros(N, dtype=bool)
        row = np.arange(NJ)[:, None]
        n0, n1, n2 = (float(v) for v in n)
        for i in range(int(round(t_max / dt))):
            t = i * dt
            M, h, x, J = self.arm.dynamics(q, w)
            F = factor(M)
            jn = np.array([np.broadcast_to(j[0] * n0 + j[1] * n1 + j[2] * n2, N) for j in J])
            rate = -(jn * w).sum(0)
            r0, r1, r2 = x[0] - aim[0], x[1] - aim[1], x[2] - aim[2]
            depth = -(r0 * n0 + r1 * n1 + r2 * n2)
            new = (depth > 0.0) & np.isinf(tc)
            if new.any():
                back = np.where(rate > 0.1, depth / np.maximum(rate, 0.1), 0.0)      # when, inside the step
                tc[new], vn[new] = (t - back)[new], rate[new]
                v = [sum(j[k] * w[m] for m, j in enumerate(J)) for k in range(3)]
                along = [v[0] * a[0] + v[1] * a[1] + v[2] * a[2] for a in (a1, a2)]
                vs[new] = np.hypot(*along)[new]
                for s, a in enumerate((a1, a2)):
                    la[s][new] = (r0 * a[0] + r1 * a[1] + r2 * a[2] - back * along[s])[new]
            if (tc + window <= t).all():
                break
            before = np.isinf(tc)
            over = np.maximum(over, np.where(before, np.maximum(q - self.q_max, self.q_min - q).max(0), 0.0))
            meet = np.maximum(meet, np.maximum(q - self.stop_max, self.stop_min - q).max(0))
            if i % 4 == 0:
                gap = np.where(before, np.minimum(gap, self.fixed.gap(q)), gap)
            H = np.array(h)
            if i == 0:
                was = np.where(np.isnan(was), np.clip(H, -lim, lim), was)
                ff, kd, wd = was, np.zeros_like(q), np.zeros_like(q)
            if i % hold == 0:
                before_ = ff, kd, wd                         # the bus speaks to one motor after another: the command before goes on till then
                go = np.maximum(1.0 - (t + t0 + 0.5 * self.hold) / T, 0.0)
                m1, m2 = mu[0] * go, mu[1] * go
                d0, d1, d2 = m1 * a1[0] + m2 * a2[0] - n0, m1 * a1[1] + m2 * a2[1] - n1, m1 * a1[2] + m2 * a2[2] - n2
                c = np.array(solve(F, [j[0] * d0 + j[1] * d1 + j[2] * d2 for j in J]))
                Md = np.array([np.broadcast_to(M[k], N) for k in _DIAG])
                s = np.clip(c / (self.soft * (np.abs(c).max(0) + 1e-9)), -1.0, 1.0)
                ff = lim * s + (1.0 - np.abs(s)) * (H - self.damp * Md * w)
                # near a joint limit: no faster than the joint can still stop from, in a band tc wide. Past it: back at that speed.
                # Board.brake: the damping that does it is closed in the motor, as far as guard_kd goes
                at = q + self.guard_lead * w
                hi, lo, a2_, by = self.q_max - at, at - self.q_min, 2.0 * self.guard_share * lim / Md, Md / self.guard_tc
                fast_hi, fast_lo = (np.copysign(np.minimum(np.sqrt(a2_ * np.abs(r)), np.abs(r) / self.guard_tp), r) for r in (hi, lo))
                to_hi, to_lo = H + by * (fast_hi - w), H - by * (fast_lo + w)
                at_hi = (hi < self.guard_zone) & (ff > to_hi)
                ff = np.where(at_hi, np.maximum(to_hi, -lim), ff)
                at_lo = (lo < self.guard_zone) & (ff < to_lo)
                ff = np.clip(np.where(at_lo, np.minimum(to_lo, lim), ff), -lim, lim)
                kd, wd = np.where(at_hi | at_lo, np.minimum(by, self.guard_kd), 0.0), np.where(at_lo, -fast_lo, fast_hi)
                if budget > 0.0:
                    can, own = self._own_brake(np.clip(ff, *self._curve(ff, w, lim)), w)
                    left = np.where(own, 1.0, self._cap_scale(can, w, budget, own))
                    ff = np.where(own, ff, can * left)
                # as Board._damped: the command that gives this torque now, inside the fields of a CAN frame
                ask, on = ff, kd > 0.0
                ff = ask - kd * (wd - w)
                cut = on & (np.abs(ff) > self.most_u)
                ff = np.clip(ff, -self.most_u, self.most_u)
                wd = np.where(cut, w + (ask - ff) / np.maximum(kd, 1e-9), wd)
                far = on & (np.abs(wd) > self.most_w)
                wd = np.where(far, np.copysign(self.most_w, wd), wd)
                ff = np.where(far, np.clip(ask - kd * (wd - w), -self.most_u, self.most_u), ff)
            u = np.clip(ff + kd * (wd - w), -lim, lim)
            old = np.clip((np.array(self.late)[:, None] - (i % hold) * dt) / dt, 0.0, 1.0)
            if old.any():
                u = old * np.clip(before_[0] + before_[1] * (before_[2] - w), -lim, lim) + (1.0 - old) * u
            # the motor gets there at torque_rate: the mean over the step acts, the end is where the next one starts
            go_ = np.clip(u - was, -ramp, ramp)
            end = was + go_
            u = was + go_ * (1.0 - 0.5 * np.abs(go_) / ramp)
            low, top = self._curve(u, w, lim)
            u, was = np.clip(u, low, top), np.clip(end, low, top)
            u, forced = self._own_brake(u, w)
            if cap_w > 0.0:
                u = u * np.where(forced, 1.0, self._cap_scale(u, w, cap_w, forced))
            th = np.tanh(w / self.ws)
            dr = th * np.sign(u)
            g = np.where(dr >= 0.0, 1.0 + (self.eta - 1.0) * dr, 1.0 - (self.back - 1.0) * dr)
            tau = g * u - self.fc * th - self.fv * w - H
            if target.kind != "none":
                s1, s2 = (r0 * a[0] + r1 * a[1] + r2 * a[2] for a in (a1, a2))
                share = _over(half + r_ - np.abs(s1), r_) * _over(half + r_ - np.abs(s2), r_)
                off |= ~before & ~(share > 0.0)              # slid off the edge: that contact is over
                dd = np.maximum(depth, 0.0) * (~before & ~off)
                f = np.maximum(target.k * dd ** target.n_exp * (1.0 + target.damping * rate) * share, 0.0)
                pk = np.maximum(pk, np.where(t < tc + window, f, 0.0))
                slip = np.where((dd > 0.0) & (t < tc + window), np.hypot(s1 - la[0], s2 - la[1]), slip)
                tau = tau + f * jn
                if mu_pad > 0.0 and (f > 0.0).any():
                    tau = tau - self._rub(q, w, J, F, n, f, dd, mu_pad, dt)
                near, more = self._forearm(q, w, J, np.array([s1, s2, r_ - depth]), target, (a1, a2, n), before, near)
                tau = tau + more
            a = np.array(solve(F, tau))
            q = q + dt * w + 0.5 * dt * (dt + self.step) * a         # as the engine's own steps add up
            w = w + dt * a
        return {"t": tc, "land": la, "speed": vn, "side": vs, "force": pk, "over": over, "gap": gap, "slip": slip, "near": near, "meet": meet, "q": q, "w": w, "u": was}

    def _curve(self, u, w, lim):
        """The least and the most torque each motor can give at these speeds, for torques asked for as u."""
        av = np.minimum(self.table[np.arange(NJ)[:, None], np.minimum(np.abs(w) * ((_TAB - 1) / self.w_top), _TAB - 1).astype(np.intp)], lim)
        top = np.where(u * w > 0.0, av, lim)
        return -top, top

    def _own_brake(self, u, w):
        """u, or what the motor brakes with by itself: faster than the bus voltage can hold off, the winding feeds back through the
        bridge, as Motor.forced. And where that is so."""
        b, way = self._forced(w), np.where(w > 0.0, 1.0, -1.0)
        forced = (b > 0.0) & (u * way > -b)
        return np.where(forced, -way * b, u), forced

    @staticmethod
    def _outward(q, v):
        """A vector of the upper arm's frame in the world's."""
        (sp, sa, sr, _), (cp, ca, cr, _) = np.sin(q), np.cos(q)
        b0, b1 = cr * v[0] - sr * v[1], sr * v[0] + cr * v[1]
        c2 = sa * b0 + ca * v[2]
        return np.array([ca * b0 - sa * v[2], cp * b1 - sp * c2, sp * b1 + cp * c2])

    def _rub(self, q, w, J, F, n, N, pen, mu, dt):
        """Joint torques the fist's rubbing on the face takes, as PadContact._rub and rub() in roll.c."""
        o = [(-self.fist_r + 0.5 * pen) * v for v in n]
        one, zero = np.ones_like(N), np.zeros_like(N)
        ax = [(one, zero, zero), (zero, -np.cos(q[0]), -np.sin(q[0])), self._outward(q, (zero, zero, one)), self._outward(q, (one, zero, zero))]
        Jp = np.array([[j[0] + a[1] * o[2] - a[2] * o[1], j[1] + a[2] * o[0] - a[0] * o[2], j[2] + a[0] * o[1] - a[1] * o[0]] for j, a in zip(J, ax)])
        v = (Jp * w[:, None]).sum(0)
        v = v - (v * n[:, None]).sum(0) * n[:, None]
        s2 = (v ** 2).sum(0)
        s = np.sqrt(s2) + 1e-12
        j = (Jp * v).sum(1) / s
        y = np.array(solve(F, list(j)))
        return np.where(N > 0.0, s * np.minimum(mu * N / np.sqrt(s2 + self.slow ** 2), STICK / dt / ((j * y).sum(0) + 1e-12)), 0.0) * j

    def _forearm(self, q, w, J, x, target, axes, before, near):
        """near brought up to date, and what the pad does to the forearm and elbow as joint torques: as PadContact._forearm and
        forearm() in roll.c. x: the fist in the pad's frame."""
        l1, half, thick, k_ = self.arm.l1, target.half_size, target.thickness, target.k
        zero = np.zeros_like(w[0])
        rel = self._outward(q, (zero, zero, zero - l1)) - np.asarray(target.pos)[:, None]
        e = np.array([(rel * a[:, None]).sum(0) for a in axes])
        tau = np.zeros_like(w)
        low = np.minimum(e[2], x[2]) < max(self.fist_r, *(r for _, r in self.fixed.pad_spots)) + 0.02
        if not low.any():
            return near, tau
        sr, cr, ca = np.sin(q[2]), np.cos(q[2]), np.cos(q[1])
        Je = [self._outward(q, (l1 * ca * sr, l1 * ca * cr, zero)), self._outward(q, (l1 * cr, -l1 * sr, zero)), np.zeros((3, len(zero))), np.zeros((3, len(zero)))]
        J = [np.array([np.broadcast_to(c, len(zero)) for c in j]) for j in J]
        for share_, r in self.fixed.pad_spots[1:]:
            a, b, s = e + share_ * (x - e)
            d, pa, pb, back = r - s, half + r - np.abs(a), half + r - np.abs(b), s + thick + r
            g = np.array([np.abs(a) - half, np.abs(b) - half, np.abs(s + 0.5 * thick) - 0.5 * thick])
            near = np.where(before & low, np.minimum(near, np.sqrt((np.maximum(g, 0.0) ** 2).sum(0)) + np.minimum(g.max(0), 0.0) - r), near)
            on = low & (d > 0.0) & (back > 0.0) & (pa > 0.0) & (pb > 0.0)
            if not on.any():
                continue
            over, sa, sb = np.maximum(np.abs(a), np.abs(b)) <= half, _over(pa, r), _over(pb, r)
            face, first = (s > 0.0) | over & (s > -0.5 * thick), pa < pb
            pen = np.where(face, d, np.where(over, back, np.where(first, pa, pb)))
            share = np.where(face | over, sa * sb, _over(d, r) * _over(back, r) * np.where(first, sb, sa))
            side = ~(face | over)
            way = (np.where(side & first, np.copysign(1.0, a), 0.0) * axes[0][:, None] + np.where(side & ~first, np.copysign(1.0, b), 0.0) * axes[1][:, None]
                   + np.where(face, 1.0, np.where(over, -1.0, 0.0)) * axes[2][:, None])
            j = np.array([(way * (o + share_ * (c - o))).sum(0) for o, c in zip(Je, J)])
            N = np.maximum(k_ * np.where(on, np.maximum(pen, 0.0), 0.0) ** target.n_exp * (1.0 - target.damping * (j * w).sum(0)) * share, 0.0)
            tau += N * j
        return near, tau

    def _forced(self, w) -> np.ndarray:
        """N.m each motor brakes with at the least at these speeds, at the set voltage. As Motor.forced."""
        out = np.empty_like(w)
        for k, m in enumerate(self.motors):
            a = m.kt / m.r_phase * np.maximum(m.kt / 3.0 * np.abs(w[k]) - self.holds[k], 0.0)
            if m._sat_slope:
                c = 1.0 - m._sat_slope * m.torque_rated
                a = np.where(a > m.torque_rated, (np.sqrt(c * c + 4.0 * m._sat_slope * a) - c) / (2.0 * m._sat_slope), a)
            out[k] = a
        return out

    def _cap_scale(self, u, w, cap_w, forced):
        """What is left of each torque so that shaft power plus copper loss fits cap_w: the joints that drive are cut
        and those that brake spared, as in Drive.step. forced: those whose current comes from the motion, not the supply."""
        brake = np.clip(-u * w / self.band, 0.0, 1.0)
        shaft = np.maximum(u * w, 0.0).sum(0)
        a = np.abs(u)
        cu = np.stack([self._k_cu[k] * (a[k] * (1.0 + m._sat_slope * np.maximum(a[k] - m.torque_rated, 0.0))) ** 2
                       for k, m in enumerate(self.motors)]) * ~forced
        drive, other = ((1.0 - brake) * cu).sum(0), (brake * cu).sum(0)
        net = max(cap_w - self.fixed_w, 0.0)
        room = np.maximum(net - other, 0.0)
        push = np.where(shaft + drive <= room, 1.0, 2.0 * room / (shaft + np.sqrt(shaft * shaft + 4.0 * drive * room) + 1e-9))
        return push + brake * (np.minimum(np.sqrt(net / np.maximum(other, 1e-9)), 1.0) - push)

    # ------------------------------------------------------------------ search
    def _worth(self, R, target) -> np.ndarray:
        """N: the force of each strike, less what counts against it apart from where it lands. In newtons of the firm
        pad, so a softer one is judged alike: the peak goes with k^(1 / (n + 1)) at the same energy."""
        s = self.s
        soft = (self.firm_k / target.k) ** (1.0 / (target.n_exp + 1.0)) if target.k > 0.0 else 1.0
        return (soft * R["force"] - s["side_cost"] * R["side"] - s["slip_cost"] * R["slip"] - s["over_cost"] * R["over"]
                - s["post_cost"] * np.maximum(s["post_gap"] - R["gap"], 0.0) - s["pad_cost"] * np.maximum(s["pad_room"] - R["near"], 0.0)
                - self._slam(R) - np.where(np.isfinite(R["t"]), 0.0, 1e9))

    def _slam(self, R, on: float | None = None) -> np.ndarray:
        """N: what a strike costs that runs the arm into itself, on the way, in the blow, or right after it, on: s that every joint goes on
        after the end of the rollout, with the speed it has there or as far as its motor needs to stop it. A joint that meets its hard end at speed loads the whole arm more than
        the pad does."""
        w = R["w"]
        q = R["q"] + np.sign(w) * np.minimum((self.s["stop_after"] - WINDOW if on is None else on) * np.abs(w), w * w / (2.0 * self.brakes))
        past = np.maximum(R["meet"] + self.s["stop_room"], np.maximum(q - self.stop_max + self.spare_max, self.stop_min + self.spare_min - q).max(0))
        return np.minimum(self.s["stop_cost"] * np.maximum(past, 0.0), SLAM)

    def _slams(self, q0, w0, target, R, torque, cap_w, u0=None) -> np.ndarray:
        """N: the same with the blow thrown to its end, for a few strikes that are favourites, as far as it is more than _worth has counted."""
        whole = self.roll(q0, w0, target, R["mu"], R["T"], self.dt, torque, cap_w, u0=u0, window=self.s["stop_after"])
        return np.maximum(self._slam(whole, 0.0) - self._slam(R), 0.0)

    def _land(self, q0, w0, target, pt, mu, T, torque, cap_w, rounds: int, t0: float = 0.0, dt: float | None = None, u0=None, first: list | None = None) -> dict:
        """Bring K strikes, each with its own state, mu (2, K) and T, onto the point: Newton steps on mu. first: a list that gets them as
        they were before the first step."""
        K = mu.shape[1]
        dt = dt or self.dt_fine
        best = None
        cur, slope = mu.copy(), np.zeros((2, 2, K))
        pt = np.asarray(pt, dtype=float)[:, None]
        q3, w3, T3 = np.tile(q0, 3), np.tile(w0, 3), np.tile(T, 3)
        u3 = np.tile(u0, 3) if np.ndim(u0) == 2 and np.shape(u0)[1] == K else u0
        for r in range(rounds + 1):
            last = r == rounds
            h = STEP_MU * (1.0 + np.hypot(*cur))
            if last:
                R = self.roll(q0, w0, target, cur, T, dt, torque, cap_w, t0, u0=u0)
            else:
                m3 = np.hstack([cur, cur + np.vstack([h, 0 * h]), cur + np.vstack([0 * h, h])])
                R3 = self.roll(q3, w3, target, m3, T3, dt, torque, cap_w, t0, u0=u3)
                R = {k: v[..., :K] for k, v in R3.items()}
                la = R3["land"]
                slope = np.stack([(la[:, K:2 * K] - la[:, :K]) / h, (la[:, 2 * K:] - la[:, :K]) / h], axis=1)      # d land / d mu
            err = np.where(np.isfinite(R["t"]), np.hypot(*(R["land"] - pt)), 9.0)
            if best is None:
                best = {k: v.copy() for k, v in R.items()}
                best.update(mu=cur.copy(), err=err.copy(), T=T)
                if first is not None:
                    first.append({k: v.copy() for k, v in best.items()})
            else:
                b = err < best["err"]
                for k in R:
                    best[k][..., b] = R[k][..., b]
                best["mu"][:, b], best["err"][b] = cur[:, b], err[b]
            if last or best["err"].max() < 0.3 * LAND_OK:
                break
            # a damped step from the best so far; a try that went wrong is halved back
            e = pt - R["land"]
            a, b_, c, d = slope[0, 0], slope[0, 1], slope[1, 0], slope[1, 1]
            A, B, D = a * a + c * c, a * b_ + c * d, b_ * b_ + d * d
            lam = 1e-3 * (A + D) + 1e-12
            det = (A + lam) * (D + lam) - B * B
            g0, g1 = a * e[0] + c * e[1], b_ * e[0] + d * e[1]
            step = np.vstack([((D + lam) * g0 - B * g1) / det, ((A + lam) * g1 - B * g0) / det])
            size = np.hypot(*step)
            step *= np.minimum(1.0, 0.6 * (1.0 + np.hypot(*cur)) / np.maximum(size, 1e-12))
            cur = np.where(err <= best["err"], cur + step, 0.5 * (cur + best["mu"]))
        return best

    def quick(self, q, w, target: TargetSpec, point, known, torque=None, cap_w=0.0, u0=None, hurry: float = 1.0,
              moving: bool = False) -> Solution | None:
        """Strikes that are known already for this pad, fitted to this point from the state (q, w): the best of them, each thrown
        from its own start pose if it has one, unless the arm is on its way (moving).
        A few hundred rollouts, where a new plan takes ten thousand. None: none of them gets there."""
        if moving:
            known = [s.own or s for s in known]
        tries = [(k, m) for m in (1.0, 0.7, 1.35) for k in (1.0, 0.85, 0.7, 0.55)] if moving else [(1.0, 1.0), (0.9, 1.0)]
        pool = [(s, k, m) for k, m in tries for s in known][:12]
        if not pool:
            return None
        self._set_out(q, torque, hurry)
        q0 = np.array([q if s.start is None or moving else s.start for s, *_ in pool], dtype=float).T
        w0 = np.array([w if s.start is None or moving else (0.0,) * NJ for s, *_ in pool], dtype=float).T
        u = np.array([(np.nan,) * NJ if u0 is None or s.start is not None and not moving else u0 for s, *_ in pool], dtype=float).T
        mu, T = np.array([(m * s.mu[0], m * s.mu[1]) for s, _, m in pool]).T, np.array([s.T * k for s, k, _ in pool])
        if moving and self.lib:                              # an arm on its way is thrown on in ways that nobody at rest thought of
            c = self._coarse(q, w, target, point, torque, cap_w, u0, self.size["quick"], self.size["quick_keep"])
            if c is not None:
                k = c[1].shape[0]
                mu, T = np.hstack([mu, c[0]]), np.concatenate([T, c[1]])
                q0, w0, u = (np.hstack([x, np.repeat(np.asarray(y, dtype=float)[:, None], k, 1)]) for x, y in ((q0, q), (w0, w), (u, (np.nan,) * NJ if u0 is None else u0)))
                pool = pool + [(pool[0][0], 1.0, 1.0)] * k
        R = self._land(q0, w0, target, point, mu, T, torque, cap_w, 3, dt=self.dt, u0=u)
        v = self._worth(R, target) - self.s["miss_cost"] * np.maximum(R["err"] - LAND_OK, 0.0)
        v = v - np.where([s.start is None or moving for s, *_ in pool], 0.0, self._draw_cost(q0)) - self._slams(q0, w0, target, R, torque, cap_w, u)
        i = int(np.argmax(v))
        if not np.isfinite(R["t"][i]):
            return None
        s = self._pick(R, i, v[i], None if moving else pool[i][0].start)
        return self._deep(s, target)

    def onward(self, q, w, u0, target: TargetSpec, point, torque=None, cap_w=0.0) -> Solution | None:
        """The fist is on its way to the pad: thrown on from there if that makes a strike, or else as from a standstill."""
        s = self.here(q, w, target, point, torque, cap_w, u0)
        if s and s.error < 2 * LAND_OK and s.value > self.s["own_share"] * self.s["full_force"]:
            return self._deep(s, target)
        s = self.windup(q, target, point, torque, cap_w)
        if not (s and s.error < self.s["reach_from"]):
            s = self.strike(q, target, point, torque, cap_w)
        return s and self._deep(replace(s, start=s.start or tuple(float(v) for v in q)), target)

    def _deep(self, s: Solution, target: TargetSpec) -> Solution:
        """The same with how deep it goes."""
        over = [float(_over(target.half_size + self.fist_r - abs(v), self.fist_r)) for v in s.land]
        return replace(s, depth=target.stop_depth(s.force, s.speed, over[0] * over[1]))

    def _pick(self, R, i: int, value: float, start=None) -> Solution:
        return Solution((float(R["mu"][0, i]), float(R["mu"][1, i])), float(R["T"][i]), (float(R["land"][0, i]), float(R["land"][1, i])),
                        float(R["force"][i]), float(R["speed"][i]), float(R["t"][i]), float(R["err"][i]), float(R["side"][i]), float(value), start)

    def here(self, q, w, target: TargetSpec, point, torque=None, cap_w=0.0, u0=None) -> Solution | None:
        """The best strike on a point (m along a1, a2) from the state (q, w), the motors giving u0. None: nothing gets there."""
        c = self._coarse(q, w, target, point, torque, cap_w, u0, self.size["grid"], self.size["keep"])
        if c is None:
            return None
        n = len(c[1])
        q0, w0 = (np.repeat(np.asarray(a, dtype=float)[:, None], n, 1) for a in (q, w))
        return self._finish(q0, w0, target, point, *c, torque, cap_w, np.zeros(n), u0=u0)

    def _coarse(self, q, w, target, point, torque, cap_w, u0, grid: int, keep: int):
        """Throws all over the range of mu from one state, and of them (mu, T) of those worth a closer look. None: none gets there."""
        s = np.linspace(-1.0, 1.0, grid)
        s = np.sign(s) * np.abs(s) ** 1.7 * self.mu_max
        A, B, C = np.meshgrid(s, s, np.array(self.horizons), indexing="ij")
        mu, T = np.vstack([A.ravel(), B.ravel()]), C.ravel()
        R = self.roll(q, w, target, mu, T, self.dt, torque, cap_w, u0=u0)
        worth = self._worth(R, target)
        miss = np.hypot(R["land"][0] - point[0], R["land"][1] - point[1])
        # the hardest within reach of a short step, and the nearest in case none is
        far = np.argsort(np.where(miss < 0.06, 4000.0 * miss - worth, 1e8 + miss))[:keep]
        near = np.argsort(np.where(np.isfinite(R["t"]), miss, 9e9))[:max(keep // 4, 2)]
        i = np.unique(np.concatenate([far, near]))
        i = i[np.isfinite(R["t"][i])]
        return (mu[:, i], T[i]) if len(i) else None

    def _finish(self, q0, w0, target, point, mu, T, torque, cap_w, cost, starts: bool = False, u0=None) -> Solution | None:
        """Land these on the point, look round the best of them for a better one, and give the best."""
        z, s = self.size, self.s
        R = self._land(q0, w0, target, point, mu, T, torque, cap_w, 3, dt=self.dt, u0=u0)
        score = lambda R, cost: self._worth(R, target) - cost - s["miss_cost"] * np.maximum(R["err"] - LAND_OK, 0.0)
        v = score(R, cost)
        rng = np.random.default_rng(1)
        lo, hi = self.q_min + s["start_margin"], self.q_max - s["start_margin"]
        for r in range(z["rounds"]):
            top = np.argsort(-v)[:z["best"]]
            size = 0.5 ** r
            k = np.repeat(top, z["spread"] // 2 if not starts else z["spread"])
            T2 = R["T"][k] * np.exp(rng.normal(0.0, 0.15 * size, len(k)))
            mu2 = R["mu"][:, k] * np.exp(rng.normal(0.0, 0.05 * size, (2, len(k))))
            q2, c2 = q0[:, k], cost[k]
            if starts:
                q2 = np.clip(q2 + rng.normal(0.0, 0.15 * size, q2.shape), lo, hi)
                fist, elbow = self.fixed.points(q2)
                ok = self._start_ok(target, point, fist, elbow, self.fixed.gap_of(fist, elbow))
                q2 = np.where(ok, q2, q0[:, k])
                c2 = self._draw_cost(q2)
            R2 = self._land(q2, w0[:, k], target, point, mu2, T2, torque, cap_w, 2, dt=self.dt, u0=u0)
            v2 = score(R2, c2)
            R = {n: np.concatenate([R[n][..., top], R2[n]], axis=-1) for n in R}
            q0, w0, v, cost = np.hstack([q0[:, top], q2]), np.hstack([w0[:, top], w0[:, k]]), np.concatenate([v[top], v2]), np.concatenate([cost[top], c2])
        # the favourites again from starts that are a little off: one that falls apart is no plan
        top = np.argsort(-v)[:z["best"] * 2]
        top = top[np.isfinite(R["t"][top])]
        if not len(top):
            return None
        # their last landing with the fine step
        q0, w0, cost = q0[:, top], w0[:, top], cost[top]
        R = self._land(q0, w0, target, point, R["mu"][:, top], R["T"][top], torque, cap_w, 2, u0=u0)
        v = score(R, cost) - self._slams(q0, w0, target, R, torque, cap_w, u0)
        top = np.flatnonzero(np.isfinite(R["t"]))
        if not len(top):
            return None
        m = 6
        k = np.repeat(top, m)
        dq = np.where(rng.random((NJ, len(k))) < 0.5, -1.0, 1.0) * s["ready_error"]
        R2 = self.roll(q0[:, k] + dq, w0[:, k], target, R["mu"][:, k], R["T"][k], self.dt, torque, cap_w, u0=u0)
        shift = np.where(np.isfinite(R2["t"]), np.hypot(*(R2["land"] - R["land"][:, k])), 1.0).reshape(len(top), m)
        v[top] -= s["touchy_cost"] * np.minimum(shift, 0.3).mean(1)
        i = int(top[np.argmax(v[top])])
        return self._pick(R, i, v[i], tuple(float(x) for x in q0[:, i]) if starts else None)

    # ------------------------------------------------------------------ where to draw back to
    def _start_ok(self, target, point, fist, elbow, gap) -> np.ndarray:
        """Poses to throw from: the fist stands off the point inside a cone about the normal, clear of post, base and pad."""
        s = self.s
        n = np.asarray(target.normal, dtype=float)
        a = _face_axes(n)
        c = np.asarray(target.pos)[:, None]
        rel = fist - (c + self.fist_r * n[:, None] + point[0] * a[0][:, None] + point[1] * a[1][:, None])
        along = n @ rel
        aside = np.linalg.norm(rel - along * n[:, None], axis=0)
        er = elbow - c
        elbow_in = (n @ er < 0.05) & (np.abs(a @ er).max(0) < target.half_size + 0.05)     # the elbow would be in the pad
        return (along > s["draw_min"]) & (along < s["draw_max"]) & (aside < s["draw_cone"] * along) & ~elbow_in & (gap > s["post_gap"])

    def _way_clear(self, Q, target) -> np.ndarray:
        """Whether a straight move of the joints from self._from to these poses keeps off the pad and the post."""
        s = np.array([0.1, 0.25, 0.4, 0.55, 0.7, 0.85])
        fist, elbow = self.fixed.points(self._from[:, None, None] + (Q - self._from[:, None])[:, :, None] * s)
        return (self.fixed.pad_gap(target, fist, elbow).min(1) > 0.0) & (self.fixed.gap_of(fist, elbow).min(1) > 0.0)

    def _set_out(self, q, torque, hurry: float = 1.0) -> None:
        """Where a draw back would begin, and what the motors have for it."""
        self._hurry = hurry
        self._from = np.asarray(q, dtype=float)
        self._top = self.peak if torque is None else np.asarray(torque, dtype=float)
        M = self.arm.dynamics([np.array([v]) for v in self._from], [np.zeros(1)] * 4)[0]
        self._inertia = np.array([float(np.ravel(M[k])[0]) for k in _DIAG])

    def _draw_cost(self, q) -> np.ndarray:
        """N: what the time to get to these poses from self._from is worth."""
        dq = np.abs(q - self._from[:, None])
        t = (2.0 * np.sqrt(dq * self._inertia[:, None] / (self.guard_share * self._top[:, None]))).max(0)
        return self.s["draw_cost"] * self._hurry * t

    def windup(self, q, target: TargetSpec, point, torque=None, cap_w=0.0, hurry: float = 1.0,
               detours: bool = True, seed: int = 3) -> Solution | None:
        """The best pose to draw back to from q, and the strike from it. hurry: how many times over that time counts.
        detours: False: only poses a straight move of the joints gets to."""
        z = self.size
        if self._starts is None:
            lo, hi = self.q_min + self.s["start_margin"], self.q_max - self.s["start_margin"]
            lo[0], hi[0] = max(lo[0], -math.pi), min(hi[0], math.pi)         # a shoulder that goes round: one turn has them all
            Q = lo + (hi - lo) * np.random.default_rng(7).random((NJ, TABLE))
            fist, elbow = self.fixed.points(Q)
            self._starts = (Q, fist, elbow, self.fixed.gap_of(fist, elbow))
        Q = self._starts[0][:, self._start_ok(target, point, *self._starts[1:])]
        if not Q.shape[1]:
            return None
        self._set_out(q, torque, hurry)
        rng = np.random.default_rng(seed)
        clear = self._way_clear(Q, target)
        if not detours and clear.any():
            Q, clear = Q[:, clear], clear[clear]
        cost = self._draw_cost(Q) + np.where(clear, 0.0, DETOUR * self.s["draw_cost"] * hurry)
        order = np.argsort(cost)[:max(z["sample"] // 4, 1)]          # the nearer ones, four throws or more from each
        i = order[rng.integers(0, len(order), z["sample"])]
        mu = rng.uniform(-1.0, 1.0, (2, len(i)))
        mu = np.sign(mu) * np.abs(mu) ** 1.7 * 0.5 * self.mu_max
        T = rng.uniform(self.horizons[0], self.horizons[2], len(i))
        q0, w0 = Q[:, i], np.zeros((NJ, len(i)))
        R = self.roll(q0, w0, target, mu, T, self.dt, torque, cap_w)
        miss = np.hypot(R["land"][0] - point[0], R["land"][1] - point[1])
        best = np.argsort(np.where(miss < 0.08, 4000.0 * miss + cost[i] - self._worth(R, target), 1e8 + miss))[:z["keep"]]
        best = best[np.isfinite(R["t"][best])]
        if not len(best):
            return None
        return self._finish(q0[:, best], w0[:, best], target, point, mu[:, best], T[best], torque, cap_w, cost[i][best], starts=True)

    def strike(self, q, target: TargetSpec, point, torque=None, cap_w=0.0, hurry: float = 1.0,
               detours: bool = True) -> Solution | None:
        """_strike, with how deep it goes."""
        s = self._strike(q, target, point, torque, cap_w, hurry, detours)
        return s and self._deep(s, target)

    def _strike(self, q, target: TargetSpec, point, torque=None, cap_w=0.0, hurry: float = 1.0,
                detours: bool = True) -> Solution | None:
        """The strike on a point for an arm at rest at q. Its start is None when it is thrown from q itself."""
        s = self.s
        full = s["full_force"]
        own = self.here(q, (0.0,) * 4, target, point, torque, cap_w) if self.room(q, target) > s["min_runup"] else None
        if own and (own.error > s["reach_from"] or float(self.fixed.gap(np.asarray(q, dtype=float)[:, None])[0]) < 0.0):
            own = None
        if own and own.error < LAND_OK and own.value > full:
            return own                                       # nothing to gain by drawing back
        drawn = self.windup(q, target, point, torque, cap_w, hurry, detours)
        lands = lambda x: x.error < 2.5 * LAND_OK
        for seed in (5, 7):                                  # a spot that is hard to land on, or hard to hit with any force: another draw of starts
            if not self.lib or any(x and lands(x) and x.value > s["own_share"] * full for x in (drawn, own)):
                break
            drawn = max((x for x in (drawn, self.windup(q, target, point, torque, cap_w, hurry, detours, seed)) if x),
                        key=lambda x: (lands(x), x.value if lands(x) else -x.error), default=None)
        if drawn and drawn.error > s["reach_from"]:
            drawn = None
        best = max((x for x in (own, drawn) if x), key=lambda x: x.value, default=None)
        return replace(best, own=own) if best and best is drawn and own else best

    # ------------------------------------------------------------------ how sure a forecast is
    def _unsure(self) -> list:
        """This planner with one thing about the arm at its low and at its high value: [(low, high)] in the order of UNSURE. A value
        that has been changed from its default is taken as known."""
        out = []
        for keys in UNSURE:
            each = [[k.replace("*", j) for j in JOINTS] if "*" in k else [k] for k in keys]
            flat = [k for ks in each for k in ks]
            if any(self.p.span(k) is None for k in flat) or any(k in self.p.changed() for k in flat):
                continue
            pair = []
            for end in (0, 1):
                v, x = copy.copy(self), lambda ks: np.array([self.p.span(k)[end] for k in ks])
                name = keys[0].rsplit(".", 1)[1]
                if name == "eta_drive":
                    v.eta, v.back = x(each[0])[:, None], np.array([[1.0 / a] for a in x(each[1])])
                elif name == "friction_coulomb":
                    v.fc = x(each[0])[:, None]
                elif name == "torque_rate":
                    v.rate = float(min(x(each[0])))
                elif name == "friction":
                    v.p = self.p.copy()
                    v.p.set(keys[0], self.p.span(keys[0])[end])
                else:
                    v.arm = copy.copy(self.arm)
                    if name == "rotor_inertia":
                        v.arm.rotor = x(each[0]).tolist()
                    else:
                        v.arm.body = [[a * (1.0 + float(x(each[0])[0])) for a in b] for b in self.arm.body]
                v._par0 = v._par_fixed() if self.lib else None
                pair.append(v)
            out.append(pair)
        return out

    def spread(self, q, s: Solution, target: TargetSpec, point, torque=None, cap_w=0.0) -> Solution:
        """s with the range its force may lie in: the same strike by an arm that has more or less of each thing in UNSURE and aims
        for that. What each of them does is taken to be independent of the others, with the forecast's own error among them.
        Some 80 rollouts: the engine asks for it by itself, once the strike is there. Not without roll.c: strike.forecast_low and
        forecast_high stand in."""
        own = self.s["forecast_error"]
        if not self.lib:
            return s
        self._others = self._others or self._unsure()
        q0, w0, mu, T = np.array(s.start or q, dtype=float)[:, None], np.zeros((NJ, 1)), np.array(s.mu)[:, None], np.array([s.T])
        base = float(self.roll(q0, w0, target, mu, T, self.dt, torque, cap_w)["force"][0])
        down = up = own * own
        for pair in self._others:
            x = []
            for v in pair:
                R = v._land(q0, w0, target, point, mu, T, torque, cap_w, 2, dt=self.dt)
                if R["err"][0] < self.s["reach_from"] and base > 0.0:
                    x.append(float(R["force"][0]) / base - 1.0)
            down, up = down + min(0.0, *x) ** 2 if x else down, up + max(0.0, *x) ** 2 if x else up
        return replace(s, low=s.force * max(1.0 - math.sqrt(down), 0.0), high=s.force * (1.0 + math.sqrt(up)))

    def room(self, q, target) -> float:
        """m between the fist at q and touching the plane of the face."""
        fist, _ = self.fixed.points(np.asarray(q, dtype=float)[:, None])
        return float(np.asarray(target.normal) @ (fist[:, 0] - np.asarray(target.pos))) - self.fist_r

    def aim(self, q, w, target: TargetSpec, point, mu, T: float, t0: float, torque=None, cap_w=0.0, rounds: int = 2, u0=None, wide: bool = False) -> Solution | None:
        """mu again for a strike that is at (q, w) t0 after its start, the motors giving u0. None: it will not land."""
        q0, w0 = (np.asarray(a, dtype=float)[:, None] for a in (q, w))
        mu = np.array(mu, dtype=float)[:, None]
        was = []                                             # going on as before
        R = self._land(q0, w0, target, point, mu, np.array([float(T)]), torque, cap_w, rounds, t0, u0=u0, first=was)
        i = 0
        if wide and self.lib and not (R["err"][0] < LAND_OK and R["force"][0] > KEEPS * was[0]["force"][0] and not self._slam(R)[0]):
            # with most joints at full torque a small step of mu may change nothing: larger ones, and other times, all at once
            step = 0.35 * (1.0 + float(np.hypot(*mu[:, 0])))
            D = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0], [0, 0], [0, 0], [0, 0]], dtype=float).T * step
            k = np.array([1, 1, 1, 1, 0.75, 0.87, 1.15, 1.35])
            T2 = np.maximum(t0 + (T - t0) * k if T > t0 else (t0 + 0.02) * k, 0.02)
            R2 = self._land(np.repeat(q0, 8, 1), np.repeat(w0, 8, 1), target, point, R["mu"] + D, T2, torque, cap_w, rounds, t0, u0=u0)
            R = {n: np.concatenate([R[n], R2[n], was[0][n]], axis=-1) for n in R}
            size = np.hypot(*R["mu"])                        # a large mu turns the whole arm round at the last moment: it lands anywhere
            i = int(np.argmin(self.s["miss_cost"] * np.maximum(R["err"] - 0.5 * LAND_OK, 0.0) - R["force"] + self._slam(R) + 1e5 * (R["err"] > FAR_OFF)
                              + 1e6 * (size > max(self.mu_max, float(size[0])))))
        if not math.isfinite(R["t"][i]):
            return None
        s = self._pick(R, i, float(R["force"][i]))
        return replace(s, t_contact=s.t_contact + t0)


def _over(p, r):
    """How much of a ball r wide is over a side whose edge it is p inside of (p = half + r - |x|)."""
    return np.clip(p / (2.0 * r), 0.0, 1.0)


class Fixed:
    """Where the arm is against what does not move: the post and the base. (4, N) joint angles in, m out."""

    def __init__(self, p: Params):
        g = p.group("geometry")
        self.l1, self.l2, self.fist_r = g["upper_arm_length"], g["forearm_length"], g["fist_collision_radius"]
        ps, zb, zt = g["post_section"], g["post_bottom_z"], g["post_top_z"]
        bs, bt = g["base_size"], g["base_thickness"]
        # centre and half size, as physics/model.py draws them
        self.boxes = np.array([[g["post_x"], g["post_y"], (zt + zb) / 2, ps / 2, ps / 2, (zt - zb) / 2],
                               [g["post_x"], g["post_y"], zb - bt / 2, bs / 2, bs / 2, bt / 2]])
        self._boxes = self.boxes.tolist()
        # points looked at, as shares of the way from elbow to fist, and the radius about each: the fist, then the forearm's
        # outline. The elbow with its motor only where the pad is concerned: with the joints in their ranges it cannot get to the post
        self.spots = [(1.0, self.fist_r), *forearm_spots(p)]
        self.pad_spots = [*self.spots, (0.0, p["pad.elbow_radius"])]

    def points(self, q):
        """Fist and elbow (3, N)."""
        p, a, r, e = q
        cp, sp, ca, sa, cr, sr, ce, se = np.cos(p), np.sin(p), np.cos(a), np.sin(a), np.cos(r), np.sin(r), np.cos(e), np.sin(e)

        def world(y, z):                                     # (0, y, z) in the upper arm's frame
            b0, b1 = -sr * y, cr * y
            c0, c2 = ca * b0 - sa * z, sa * b0 + ca * z
            return np.array([c0, cp * b1 - sp * c2, sp * b1 + cp * c2])
        return world(self.l2 * se, -self.l1 - self.l2 * ce), world(0.0 * p, -self.l1 + 0.0 * p)

    def gap(self, q) -> np.ndarray:
        """m between fist or forearm and the nearest of post and base, below 0 inside."""
        fist, elbow = self.points(np.asarray(q, dtype=float))
        return self.gap_of(fist, elbow)

    def gap_one(self, q) -> float:
        """gap() for one pose of 4 floats, in plain Python: about 10 times quicker."""
        p, a, r, e = q
        sp, cp, sa, ca, sr, cr, se, ce = (f(v) for v in (p, a, r, e) for f in (math.sin, math.cos))
        z = -self.l1
        ex, ey, ez = -sa * z, -sp * ca * z, cp * ca * z
        y, z = self.l2 * se, -self.l1 - self.l2 * ce
        b0, b1 = -sr * y, cr * y
        c2 = sa * b0 + ca * z
        fx, fy, fz = ca * b0 - sa * z - ex, cp * b1 - sp * c2 - ey, sp * b1 + cp * c2 - ez
        out = 9.0
        for x0, y0, z0, hx, hy, hz in self._boxes:
            for s, r in self.spots:
                dx, dy, dz = abs(ex + s * fx - x0) - hx, abs(ey + s * fy - y0) - hy, abs(ez + s * fz - z0) - hz
                m = dx if dx > dy else dy
                m = m if m > dz else dz
                if m - r >= out:                             # no nearer than one already found
                    continue
                if m > 0.0:
                    m = math.sqrt((dx * dx if dx > 0.0 else 0.0) + (dy * dy if dy > 0.0 else 0.0) + (dz * dz if dz > 0.0 else 0.0))
                if m - r < out:
                    out = m - r
        return out

    def pad_gap_one(self, frame, q) -> float:
        """pad_gap() for one pose, in plain Python. frame: PadContact.frame, place done, and the middle of the face: (f, c, half, thick)."""
        f, c, half, thick = frame
        p, a, r, e = q
        sp, cp, sa, ca, sr, cr, se, ce = (g(v) for v in (p, a, r, e) for g in (math.sin, math.cos))
        z = -self.l1
        el = -sa * z, -sp * ca * z, cp * ca * z
        y, z = self.l2 * se, -self.l1 - self.l2 * ce
        b0, b1 = -sr * y, cr * y
        c2 = sa * b0 + ca * z
        a0, b0_, s0 = f(el, c)
        a1, b1_, s1 = f((ca * b0 - sa * z, cp * b1 - sp * c2, sp * b1 + cp * c2), c)
        out = 9.0
        for s, r in self.pad_spots:
            dx, dy, dz = abs(a0 + s * (a1 - a0)) - half, abs(b0_ + s * (b1_ - b0_)) - half, abs(s0 + s * (s1 - s0) + 0.5 * thick) - 0.5 * thick
            m = max(dx, dy, dz)
            if m > 0.0 and m - r < out:
                m = math.sqrt(max(dx, 0.0) ** 2 + max(dy, 0.0) ** 2 + max(dz, 0.0) ** 2)
            if m - r < out:
                out = m - r
        return out

    def ball_gap(self, pad, fist) -> float:
        """m between the fist alone, at fist (3, 1), and the pad."""
        n, rel = np.asarray(pad.normal), fist[:, 0] - np.asarray(pad.pos)
        d = np.array([*(abs(float(a @ rel)) - pad.half_size for a in _face_axes(n)), abs(float(n @ rel) + 0.5 * pad.thickness) - 0.5 * pad.thickness])
        return float(np.sqrt((np.maximum(d, 0.0) ** 2).sum()) + min(d.max(), 0.0)) - self.fist_r

    def pad_gap(self, pad, fist, elbow) -> np.ndarray:
        """m between fist, forearm or elbow and the pad, taken as a box behind its face."""
        n = np.asarray(pad.normal)
        more = [1] * (fist.ndim - 1)
        X, c = np.array([*_face_axes(n), n]), np.asarray(pad.pos)
        P = X @ np.concatenate([fist.reshape(3, -1), elbow.reshape(3, -1)], axis=1) - (X @ c)[:, None]
        k = P.shape[1] // 2
        at = np.array([0.0, 0.0, 0.5 * pad.thickness])[:, None]
        return self._least(P[:, :k] + at, P[:, k:] + at, np.array([pad.half_size, pad.half_size, 0.5 * pad.thickness]), self.pad_spots).reshape(fist.shape[1:] if more else ())

    def gap_of(self, fist, elbow) -> np.ndarray:
        f, e = fist.reshape(3, -1), elbow.reshape(3, -1)
        g = [self._least(f - b[:3, None], e - b[:3, None], b[3:], self.spots) for b in self.boxes]
        return np.minimum(*g).reshape(fist.shape[1:])

    @staticmethod
    def _least(fist, elbow, half, spots) -> np.ndarray:
        """m from the balls on the lines from elbows to fists (3, n) to a box about the origin with these half sides."""
        if fist.shape[1] > 1000:                             # one ball after another: the whole block would no longer fit the processor's cache
            out = None
            for s, r in spots:
                d = [np.abs(e + s * (f - e)) - h for f, e, h in zip(fist, elbow, half)]
                o = [np.maximum(x, 0.0) for x in d]
                g = np.sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]) + np.minimum(np.maximum(np.maximum(d[0], d[1]), d[2]), 0.0) - r
                out = g if out is None else np.minimum(out, g, out=out)
            return out
        share, r = (np.array([s[i] for s in spots]) for i in (0, 1))
        d = np.abs(elbow[None] + share[:, None, None] * (fist - elbow)[None]) - half[None, :, None]           # (balls, 3, n)
        o = np.maximum(d, 0.0)
        return (np.sqrt(np.einsum("sin,sin->sn", o, o)) + np.minimum(d.max(1), 0.0) - r[:, None]).min(0)
