"""How the pad meets the arm: the fist on its face, the fist against its sides, and the forearm lying on it.

The pad is a box behind its face, 2 x half_size square and thickness deep. The fist is a ball; the forearm and the elbow are
a few smaller ones on the line from elbow to fist, as wide as the arm's outline there. Each ball that sinks in by d is pushed out
along the side it came in by with

    N = k d^n (1 + damping x d') x share          share: how much of the ball is over that side, 1 to 0

so nothing jumps when a fist slides over an edge. The fist also rubs: at the point it touches,

    T = -min(friction x N x s / sqrt(s^2 + slide_speed^2), 0.7 m s / dt)

for a sliding speed s and the mass m the arm has in that direction. The second term only keeps one step of the simulation from
turning the slide round. Friction on the forearm is left out.

The live engine and the reference runner use this class. roll.c and Planner._roll_numpy have the same sums for many arms at once:
a test holds them together.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .model import forearm_spots
from .params import Params
from .target import TargetSpec, _face_axes

COVERED = 0.02             # m, a ball of the forearm deeper than this in a pad that has just been put down does not count until it is out
STICK = 0.7                # share of what would stop the slide within one step


def friction_of(t: TargetSpec, p: Params) -> float:
    """The target's own friction, or the pad's. The legacy spring has none."""
    return float(t.friction) if t.friction is not None else 0.0 if t.kind in ("none", "legacy_spring") else float(p["pad.friction"])


class PadContact:
    """on: None (clear), "face", "side", or "inside" (the pad was put down over the fist: it counts once the fist is clear)."""

    def __init__(self, p: Params, nv: int = 4):
        self.p = p
        self.r = float(p["geometry.fist_collision_radius"])
        self.spots = [(0.0, float(p["pad.elbow_radius"])), *forearm_spots(p)]
        self.wide = max(self.r, *(r for _, r in self.spots))
        self.slow = float(p["pad.slide_speed"])
        self._j, self._mj = np.zeros((3, nv)), np.zeros((1, nv))
        self.on = None
        self.hid: set = set()                               # balls of the forearm the pad was put down over
        self._way = (0, 1.0)
        self.clear()

    def place(self, t: TargetSpec) -> None:
        """Another pad, or this one somewhere else."""
        n = np.asarray(t.normal, dtype=float)
        ax = _face_axes(n)
        self.n, self.a, self.b = n.tolist(), ax[0].tolist(), ax[1].tolist()
        self.half, self.thick = float(t.half_size), float(t.thickness)
        self.k, self.e, self.c = float(t.k), float(t.n_exp), float(t.damping)
        self.mu = friction_of(t, self.p)
        self.endless = t.kind == "legacy_spring"           # a plane without edges, for a ball only

    def clear(self) -> None:
        """No force this step."""
        self.fist = self.fore = self.rub = 0.0              # N: the fist and the forearm along the side they push at, and the fist's friction
        self.fx = self.fy = self.fz = self.mx = self.my = self.mz = 0.0      # on the forearm: force, and moment about the world's origin

    def frame(self, x, c):
        """Where a point is from the middle of the face: along its two axes, and off it."""
        rx, ry, rz = x[0] - c[0], x[1] - c[1], x[2] - c[2]
        n, a, b = self.n, self.a, self.b
        return a[0] * rx + a[1] * ry + a[2] * rz, b[0] * rx + b[1] * ry + b[2] * rz, n[0] * rx + n[1] * ry + n[2] * rz

    def overlaps(self, x, c) -> bool:
        a, b, s = self.frame(x, c)
        return -self.thick - self.r < s < self.r and max(abs(a), abs(b)) < self.half + self.r

    def cover(self, x, e, c) -> None:
        """The pad has been put where it is now, fist at x and elbow at e. What of the forearm is well inside it does not count until it
        is out, or it would be thrown out. What only just touches is pushed, so a pad can be moved against the arm."""
        self.hid = set()
        p, q = self.frame(e, c), self.frame(x, c)
        for i, (s, r) in enumerate(self.spots):
            a, b, z = (u + s * (v - u) for u, v in zip(p, q))
            if min(r - z, self.half + r - abs(a), self.half + r - abs(b), z + self.thick + r) > COVERED:
                self.hid.add(i)

    def look(self, x, c) -> bool:
        """Where the fist is: self.depth past the face (-inf beside it) and self.on. True while something may touch."""
        u, v, s = self.at = self.frame(x, c)
        r, wide = self.r, self.half + self.r
        d = r - s
        pa, pb, back = wide - abs(u), wide - abs(v), s + self.thick + r
        if self.endless:
            self.depth, self.share = d, 1.0
            self.on = None if d <= 0.0 else self.on or "face"
            return d > 0.0
        self.share = (1.0 if pa >= 2 * r else max(pa, 0.0) / (2 * r)) * (1.0 if pb >= 2 * r else max(pb, 0.0) / (2 * r))
        self.depth = d if self.share > 0.0 and back > 0.0 else -math.inf
        if self.depth <= 0.0:
            self.on = None
        elif self.on is None:
            least = min(d, pa, pb, back)
            self.on = "face" if least == d else "side"
            self._way = (1, math.copysign(1.0, u)) if least == pa else (2, math.copysign(1.0, v)) if least == pb else (3, -1.0)
        return self.depth > 0.0

    def push(self, m, d, body: int, dt: float, x, v, e, ve, c, vc=(0.0, 0.0, 0.0)) -> bool:
        """The pad's push for fist x, v and elbow e, ve, after look(). True if there is any. Needs mj_step1 done."""
        self.clear()
        r, n = self.r, self.n
        v = (v[0] - vc[0], v[1] - vc[1], v[2] - vc[2])
        if self.on in ("face", "side"):
            way, side = self._way if self.on == "side" else (0, 1.0)
            u, w, s = self.at
            if way == 0:
                g, pen, share = n, self.depth, self.share
            else:
                g = [side * q for q in (self.a, self.b, n)[way - 1]]
                pen = (self.half + r - abs(u), self.half + r - abs(w), s + self.thick + r)[way - 1]
                share = self.share if way == 3 else (min(self.depth / (2 * r), 1.0) * min((s + self.thick + r) / (2 * r), 1.0)
                                                     * min(max(self.half + r - abs((w, u)[way - 1]), 0.0) / (2 * r), 1.0))
            rate = -(v[0] * g[0] + v[1] * g[1] + v[2] * g[2])
            N = self.k * pen ** self.e * (1.0 + self.c * rate) * share if pen > 0.0 else 0.0
            if N > 0.0:
                self.fist = N
                at = [a - b * (r - 0.5 * pen) for a, b in zip(x, g)]
                self._add(at, [N * q for q in g])
                if self.mu > 0.0:
                    self._rub(m, d, body, dt, at, g, N, vc)
        if not self.endless:
            self._forearm(x, v, e, (ve[0] - vc[0], ve[1] - vc[1], ve[2] - vc[2]), c)
        return self.fist > 0.0 or self.fore > 0.0

    def _add(self, x, f) -> None:
        self.fx += f[0]
        self.fy += f[1]
        self.fz += f[2]
        self.mx += x[1] * f[2] - x[2] * f[1]
        self.my += x[2] * f[0] - x[0] * f[2]
        self.mz += x[0] * f[1] - x[1] * f[0]

    def _rub(self, m, d, body, dt, at, g, N, vc) -> None:
        J = self._j
        mujoco.mj_jac(m, d, J, None, np.array(at), body)
        vp = (J @ d.qvel).tolist()
        vp = [a - b for a, b in zip(vp, vc)]
        along = vp[0] * g[0] + vp[1] * g[1] + vp[2] * g[2]
        vt = [a - along * b for a, b in zip(vp, g)]
        s = math.sqrt(vt[0] ** 2 + vt[1] ** 2 + vt[2] ** 2)
        if s > 1e-9:
            j = (np.array(vt) / s @ J)[None]
            mujoco.mj_solveM(m, d, self._mj, j)
            T = min(self.mu * N / math.sqrt(s * s + self.slow ** 2), STICK / (float(self._mj[0] @ j[0]) * dt))
            self.rub = T * s
            self._add(at, [-T * q for q in vt])

    def _forearm(self, x, v, e, ve, c) -> None:
        a1, b1, s1 = self.at
        a0, b0, s0 = self.frame(e, c)
        if min(s0, s1) >= self.wide:
            self.hid.clear()
            return
        half, thick, n = self.half, self.thick, self.n
        for i, (q, r) in enumerate(self.spots):
            s = s0 + q * (s1 - s0)
            d = r - s
            if d <= 0.0:
                self.hid.discard(i)
                continue
            a, b = a0 + q * (a1 - a0), b0 + q * (b1 - b0)
            pa, pb, back = half + r - abs(a), half + r - abs(b), s + thick + r
            if pa <= 0.0 or pb <= 0.0 or back <= 0.0:
                self.hid.discard(i)
                continue
            if i in self.hid:
                continue
            over = max(abs(a), abs(b)) <= half
            sa, sb = min(pa / (2 * r), 1.0), min(pb / (2 * r), 1.0)
            if s > 0.0 or over and s > -0.5 * thick:
                g, pen, share = n, d, sa * sb
            elif over:
                g, pen, share = [-w for w in n], back, sa * sb
            else:
                first = pa < pb
                sign = math.copysign(1.0, a if first else b)
                g = [sign * w for w in (self.a if first else self.b)]
                pen, share = (pa, sb) if first else (pb, sa)
                share *= min(d / (2 * r), 1.0) * min(back / (2 * r), 1.0)
            rate = -sum((ve[k] + q * (v[k] - ve[k])) * g[k] for k in range(3))
            N = self.k * pen ** self.e * (1.0 + self.c * rate) * share
            if N > 0.0:
                self.fore += N
                self._add([e[k] + q * (x[k] - e[k]) for k in range(3)], [N * w for w in g])
