"""Following a goal with everything the motors have.

FastIK turns a fist goal into joint angles in bounded time, whatever the goal. follow() turns
joint goals into torques: the wanted joint speed is the time-optimal one, the fastest from which
the arm can still stop at the goal, and the torque is the arm's own dynamics for reaching that
speed. This is a computed-torque controller, an assumption about the firmware of such an arm.
"""
from __future__ import annotations

import math

import numpy as np

from ..physics.ik import ArmIK
from ..physics.params import Params

NJ = 4
SWEEP = np.radians(np.concatenate([[0.0], np.arange(1, 91) * 2.0, -np.arange(1, 91) * 2.0]))   # swivels tried
FINE = np.linspace(0.0, 1.0, 21)
DLS_STEPS = 3              # least-squares steps per control cycle while a goal cannot be reached exactly
HOP = 0.02                 # m, how much nearer another pose must be before the arm changes to it
BRAKING = 1.0              # rad/s, a joint slower than this that is asked to slow down is not counted as braking


class FastIK(ArmIK):
    """ArmIK with a bounded cost per call: about 0.2 ms, never the 150 ms its full search can take."""

    def __init__(self, p: Params, router=None, locks: dict | None = None):
        """locks: {joint number: rad}, joints that do not turn. The others get the fist to its goal as if those were no joints at all."""
        super().__init__(p)
        self.locks = dict(locks or {})
        for k, v in self.locks.items():
            self.lo[k] = self.hi[k] = v
        if 3 in self.locks:                                  # the fist stays as far from the shoulder as this elbow has it
            self.r_max = self.r_min = math.sqrt(self.l1 ** 2 + self.l2 ** 2 + 2 * self.l1 * self.l2 * math.cos(self.locks[3]))
        self.rest = [k for k in range(NJ) if k not in self.locks]
        self.few = bool(set(self.locks) - {3})               # with only the elbow locked the shoulder still has all its ways to stand
        self.router = router              # engine/route.py: poses that touch the post or base are passed over
        self.eps = 1e-9
        self._lo, self._hi = self.lo.tolist(), self.hi.tolist()
        self.settled = True

    # ------------------------------------------------------------------ one pose, in plain floats: numpy is slow at three numbers
    def points(self, q):
        """Fist and elbow, as lists."""
        p, a, r, e = q
        sp, cp, sa, ca, sr, cr, se, ce = (math.sin(p), math.cos(p), math.sin(a), math.cos(a), math.sin(r), math.cos(r),
                                          math.sin(e), math.cos(e))
        l1 = self.l1
        y, z = self.l2 * se, -l1 - self.l2 * ce
        b0, b1 = -sr * y, cr * y
        c2 = sa * b0 + ca * z
        return [ca * b0 - sa * z, cp * b1 - sp * c2, sp * b1 + cp * c2], [sa * l1, sp * ca * l1, -cp * ca * l1]

    def fist(self, q) -> np.ndarray:
        return np.array(self.points([float(v) for v in q])[0])

    def swivel(self, q) -> float:
        """As ArmIK.swivel."""
        (x, y, z), (ex, ey, ez) = self.points([float(v) for v in q])
        r = math.sqrt(x * x + y * y + z * z)
        if r < 1e-9:
            return 0.0
        ux, uy, uz = x / r, y / r, z / r
        rx, ry, rz = uz * ux, uz * uy, uz * uz - 1.0
        nr = math.sqrt(rx * rx + ry * ry + rz * rz)
        k = ex * ux + ey * uy + ez * uz
        px, py, pz = ex - k * ux, ey - k * uy, ez - k * uz
        if nr < 1e-9 or math.sqrt(px * px + py * py + pz * pz) < 1e-9:
            return 0.0
        sx, sy, sz = ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux
        return math.atan2(px * sx + py * sy + pz * sz, px * rx + py * ry + pz * rz)

    def _kept(self, t, seed) -> float:
        """The swivel at t that keeps the elbow where the seed has it. Swivel is measured from straight down, which means
        nothing with the fist right under the shoulder, so the number itself cannot be carried across that place."""
        ex, ey, ez = self.points([float(v) for v in seed])[1]
        r = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
        if r < 1e-9:
            return 0.0
        ux, uy, uz = t[0] / r, t[1] / r, t[2] / r
        rx, ry, rz = uz * ux, uz * uy, uz * uz - 1.0
        if rx * rx + ry * ry + rz * rz < 1e-18:
            rx, ry, rz = 1.0 - ux * ux, -ux * uy, -ux * uz
        sx, sy, sz = ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux
        a, b = ex * sx + ey * sy + ez * sz, ex * rx + ey * ry + ez * rz
        return math.atan2(a, b) if abs(a) + abs(b) > 1e-12 else 0.0

    def _one(self, t, swivel: float, seed):
        """The in-range pose with the fist at t (3 floats) and this swivel, nearest the seed, or None. As _circle."""
        l1, l2, lo, hi = self.l1, self.l2, self._lo, self._hi
        r = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
        if r < 1e-9:
            return None
        e = math.acos(max(-1.0, min(1.0, (r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2))))
        if not lo[3] - 1e-6 <= e <= hi[3] + 1e-6:
            return None
        b = math.acos(max(-1.0, min(1.0, (l1 * l1 + r * r - l2 * l2) / (2 * l1 * r))))
        ux, uy, uz = t[0] / r, t[1] / r, t[2] / r
        rx, ry, rz = uz * ux, uz * uy, uz * uz - 1.0
        nr = math.sqrt(rx * rx + ry * ry + rz * rz)
        if nr < 1e-9:
            rx, ry, rz = 1.0 - ux * ux, -ux * uy, -ux * uz
            nr = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / nr, ry / nr, rz / nr
        sx, sy, sz = ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux
        al, ac = l1 * math.cos(b), l1 * math.sin(b)
        c, s = math.cos(swivel) * ac, math.sin(swivel) * ac
        ex, ey, ez = al * ux + c * rx + s * sx, al * uy + c * ry + s * sy, al * uz + c * rz + s * sz
        a1 = math.asin(max(-1.0, min(1.0, ex / l1)))
        fx, fy, fz = (t[0] - ex) / l2, (t[1] - ey) / l2, (t[2] - ez) / l2
        best, two = None, 2 * math.pi
        for p, a in ((math.atan2(ey, -ez), a1), (math.atan2(-ey, ez), math.pi - a1)):
            p += two * round((seed[0] - p) / two)            # the turn the shoulder is on
            p = p + two if p < lo[0] - self.eps else p - two if p > hi[0] + self.eps else p
            if not (lo[0] - 1e-7 <= p <= hi[0] + 1e-7 and lo[1] - 1e-7 <= a <= hi[1] + 1e-7):
                continue
            cp, sp, ca, sa = math.cos(p), math.sin(p), math.cos(a), math.sin(a)
            g = cp * fz - sp * fy
            rot = math.atan2(-(ca * fx + sa * g), cp * fy + sp * fz) if math.sin(e) > 1e-4 else min(max(seed[2], lo[2]), hi[2])
            if not lo[2] - 1e-7 <= rot <= hi[2] + 1e-7:
                continue
            q = (p, a, rot, e)
            far = max(abs(x - y) for x, y in zip(q, seed))
            if best is None or far < best[0]:
                best = (far, q)
        return None if best is None else np.array([min(max(v, l), h) for v, l, h in zip(best[1], lo, hi)])

    # ------------------------------------------------------------------ with joints locked
    def held(self, target, seed) -> tuple:
        """The pose with the fist at the target, or as near to it as it gets, that only the joints that are not locked have turned for: from
        the seed, or from a pose of the router's table where that ends up much nearer. (q, m off)."""
        q, off = self._descend(np.clip(np.asarray(seed, dtype=float), self.lo, self.hi), target)
        if off > HOP and self.router is not None:
            i = int(np.argmin(((self.router.table_fist - np.asarray(target)[:, None]) ** 2).sum(0)))
            if float(np.linalg.norm(self.router.table_fist[:, i] - target)) < off - HOP:
                other, less = self._descend(self.router.table[:, i].copy(), target)
                if less < off - HOP:
                    return other, less
        return q, off

    def _descend(self, q, target, steps: int = 12) -> tuple:
        """Damped least squares over the free joints, inside their ranges."""
        q, damp = q.copy(), 1e-6
        x, J, _ = self.jacobian(q)
        d = target - x
        off = float(d @ d)
        for _ in range(steps):
            if off < 1e-12:
                break
            use = self.rest
            while use:                                       # a joint at its end that would go on past it has no part in this step
                A = J[:, use]
                step = np.linalg.solve(A.T @ A + damp * np.eye(len(use)), A.T @ d)
                stuck = [k for k, v in zip(use, step) if v < 0.0 and q[k] <= self.lo[k] + 1e-9 or v > 0.0 and q[k] >= self.hi[k] - 1e-9]
                if not stuck:
                    break
                use = [k for k in use if k not in stuck]
            if not use:
                break
            step *= min(1.0, 0.5 / max(float(np.abs(step).max()), 1e-12))
            new = q.copy()
            new[use] += step
            new = np.clip(new, self.lo, self.hi)
            x, J2, _ = self.jacobian(new)
            d2 = target - x
            less = float(d2 @ d2)
            if less < off:
                done = off - less < 1e-13
                q, J, d, off, damp = new, J2, d2, less, max(damp * 0.2, 1e-9)
                if done:
                    break
            else:
                damp = max(damp * 20.0, 1e-5)
                if damp > 1e3:
                    break
        return q, math.sqrt(off)

    # ------------------------------------------------------------------ many swivels at once
    def _circle(self, target, swivels, seed):
        """In-range poses for many swivels at once: (2, n, 4) angles and (2, n) valid."""
        l1, l2 = self.l1, self.l2
        r = float(math.sqrt(target[0] ** 2 + target[1] ** 2 + target[2] ** 2))
        if r < 1e-9:
            return None
        e = math.acos(max(-1.0, min(1.0, (r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2))))
        if not self.lo[3] - 1e-6 <= e <= self.hi[3] + 1e-6:
            return None
        b = math.acos(max(-1.0, min(1.0, (l1 * l1 + r * r - l2 * l2) / (2 * l1 * r))))
        ux, uy, uz = target[0] / r, target[1] / r, target[2] / r
        rx, ry, rz = uz * ux, uz * uy, uz * uz - 1.0          # straight down, made square to u
        nr = math.sqrt(rx * rx + ry * ry + rz * rz)
        if nr < 1e-9:
            rx, ry, rz = 1.0 - ux * ux, -ux * uy, -ux * uz
            nr = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / nr, ry / nr, rz / nr
        sx, sy, sz = ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux
        al, ac = l1 * math.cos(b), l1 * math.sin(b)
        c, s = np.cos(swivels) * ac, np.sin(swivels) * ac
        ex, ey, ez = al * ux + c * rx + s * sx, al * uy + c * ry + s * sy, al * uz + c * rz + s * sz
        a1 = np.arcsin(np.clip(ex / l1, -1.0, 1.0))
        q = np.empty((2, len(swivels), NJ))
        q[0, :, 0], q[0, :, 1] = np.arctan2(ey, -ez), a1
        q[1, :, 0], q[1, :, 1] = np.arctan2(-ey, ez), math.pi - a1
        p_ = q[:, :, 0]
        lo, hi, two = self.lo, self.hi, 2 * math.pi
        p_ += two * np.round((seed[0] - p_) / two)
        p_[p_ < lo[0] - self.eps] += two
        p_[p_ > hi[0] + self.eps] -= two
        fx, fy, fz = (target[0] - ex) / l2, (target[1] - ey) / l2, (target[2] - ez) / l2
        cp, sp, ca, sa = np.cos(p_), np.sin(p_), np.cos(q[:, :, 1]), np.sin(q[:, :, 1])
        g = cp * fz - sp * fy                                 # forearm direction, pitch undone
        v0, v1 = ca * fx + sa * g, cp * fy + sp * fz          # and abduction undone
        if math.sin(e) > 1e-4:
            q[:, :, 2] = np.arctan2(-v0, v1)
        else:
            q[:, :, 2] = min(max(seed[2], lo[2]), hi[2])
        q[:, :, 3] = e
        ok = np.all((q[:, :, :3] >= lo[:3] - 1e-7) & (q[:, :, :3] <= hi[:3] + 1e-7), axis=2)
        return q, ok

    def _clear(self, q) -> bool:
        return self.router is None or self.router.free(q) > 0.0

    def step(self, goal, seed, swivel: float | None = None):
        """Joint goal for a fist goal (3 floats, m), from the last joint goal. Returns (q, exact).
        swivel: wanted, None to leave the elbow as near where it is as the ranges allow."""
        target, _ = self.clamp_goal(goal)
        if self.few:
            q, off = self.held(target, seed)
            self.settled = off < 1e-4 or float(np.abs(q - np.asarray(seed)).max()) < 1e-4
            return q, off < 1e-4
        want = self._kept(target.tolist(), seed) if swivel is None else swivel
        q = self._one(target.tolist(), want, seed)
        if q is not None and self._clear(q):
            self.settled = True
            return q, True
        got = self._circle(target, want + SWEEP, seed)
        if got is not None:
            q, ok = got
            if self.router is not None and ok.any():
                # another swivel may keep the forearm off the post
                clear = self.router.fixed.gap(q.reshape(-1, NJ).T).reshape(ok.shape) > self.router.room
                ok = ok & clear if (ok & clear).any() else ok
            any_ = ok[0] | ok[1]
            if any_.any():
                size = np.where(any_, np.abs(SWEEP), 9.0)
                best = float(size.min())
                if best > 1e-9:
                    # the range end is inside the last 2 degrees: close in on it, from the side nearer the seed
                    idx = np.flatnonzero(size < best + 1e-9)
                    j = min(idx, key=lambda n: float(min(np.abs(q[b, n] - seed).max() for b in (0, 1) if ok[b, n])))
                    s1 = SWEEP[j]
                    s0 = s1 - math.copysign(math.radians(2.0), s1)
                    q, ok = self._circle(target, want + s0 + (s1 - s0) * FINE, seed)
                    any_ = ok[0] | ok[1]
                    j = int(np.argmax(any_)) if any_.any() else -1
                else:
                    j = 0
                if j >= 0:
                    cand = [q[b, j] for b in (0, 1) if ok[b, j]]
                    out = min(cand, key=lambda v: float(np.abs(v - seed).max()))
                    self.settled = True
                    return np.clip(out, self.lo, self.hi), True
        if self.locks:
            q, off = self.held(target, seed)
            self.settled = off < 1e-4 or float(np.abs(q - np.asarray(seed)).max()) < 1e-4
            return q, off < 1e-4
        # the ranges cut the goal off: a few steps towards it per cycle, never a long search
        start = np.clip(np.asarray(seed, dtype=float), self.lo, self.hi)
        here = float(np.linalg.norm(self.fist(start) - target))
        d2 = ((self._table_fist - target) ** 2).sum(1)
        n = int(np.argmin(d2))
        if math.sqrt(float(d2[n])) < here - HOP:
            start = self._table_q[n].copy()
        q, _ = self._iterate(start, target, None, DLS_STEPS)
        if float(np.linalg.norm(self.fist(q) - target)) > here:
            q = np.clip(np.asarray(seed, dtype=float), self.lo, self.hi)
            self.settled = True
        else:
            self.settled = float(np.abs(q - np.asarray(seed)).max()) < 1e-4
        return q, False


def follow(e, w, wg, M, h, top, tc: float, tp: float, share: float, straight: bool = False, most: float = math.inf):
    """Torques (4) for joint errors e, speeds w and goal speeds wg. M: 4 rows, h: bias torque.
    straight: the joints keep in step, so the move is a straight line in joint angles and takes as long as its slowest
    joint needs. most: rad/s, no joint is asked for more."""
    if straight:
        # one speed for the whole move: at rate x e, stopping evenly at the goal takes the torques M e rate^2 / 2, and every
        # motor has to have that much, the ones that hold others back included
        e0, e1, e2, e3 = e
        A = math.inf
        for r, b, t in zip(M, h, top):
            u = abs(r[0] * e0 + r[1] * e1 + r[2] * e2 + r[3] * e3)
            if u > 1e-9:
                A = min(A, share * max(t - abs(b), 0.2 * t) / u)
        far = max(abs(e0), abs(e1), abs(e2), abs(e3), 1e-9)
        rate = min(1.0 / tp, math.sqrt(2.0 * A), most / far)     # 1/s, the wanted speed over the error
        want = [rate * v for v in e]
    else:
        want = [math.copysign(min(abs(v) / tp, math.sqrt(2.0 * share * t / r[k] * abs(v)), most), v) for k, (v, r, t) in enumerate(zip(e, M, top))]
    acc = [(g + s - v) / tc for g, s, v in zip(wg, want, w)]
    a0, a1, a2, a3 = acc
    push = [r[0] * a0 + r[1] * a1 + r[2] * a2 + r[3] * a3 for r in M]
    if straight:
        # one factor for all that speed up, so a motor at its limit bends the way of none of the others. A joint that brakes
        # keeps all its torque: cut down with the rest it would run past its goal
        brakes = [a * v < 0.0 and abs(v) > BRAKING for a, v in zip(acc, w)]
        part = 1.0
        for u, b, t, own in zip(push, h, top, brakes):
            room = t - b if u > 0.0 else t + b
            if not own and abs(u) * part > room:
                part = max(room, 0.1 * t) / abs(u)
        push = [u if own else part * u for u, own in zip(push, brakes)]
    return [u + b for u, b in zip(push, h)]
