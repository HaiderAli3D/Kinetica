"""Inverse kinematics for the fist, with joint ranges and an elbow swivel.

    from kinetica.physics.ik import ArmIK
    ik = ArmIK(p)                                   # lengths and joint ranges from the parameters
    r = ik.solve([0.0, 0.45, -0.1], seed=q_now)     # fist centre goal, m, simulation frame
    r.q, r.reachable, r.error, r.goal_clamped

The arm is a spherical shoulder (pitch, abduction, rotation, all about the shoulder centre)
and an elbow at upper_arm_length below it, so the fist position (3 numbers) leaves one
freedom: the swivel of the elbow about the line from the shoulder to the fist.

Swivel: 0 with the elbow straight below the shoulder-to-fist line, positive turning the elbow
out and up (to +x for a forward reach), in rad. It has no meaning with the elbow straight or
the fist straight above or below the shoulder.

Method. A goal outside the reach shell (from the elbow's range) is first moved onto it and
the result says so. With the fist on the goal the elbow angle is fixed and the elbow lies on
a circle: the solver takes the pose on that circle whose swivel is nearest the wanted one
(default: the seed's) and keeps every joint in range, choosing between the two shoulder
branches the one nearest the seed. This is exact. When no pose on the circle is in range
(the ranges cut the goal off), damped least squares from the seed gets the fist as close as
the ranges allow: dq = J+ e (J the 3 x 4 fist Jacobian, damping fading as the fist closes
in) plus the swivel step in the null space of J, joints clamped to their ranges and a joint
held at a range end taken out of J for the next iteration. Seeded from the last solution,
neighbouring goals give neighbouring poses. Frame and joint order as everywhere: x right,
y forward, z up, origin at the shoulder centre; pitch, abduction, rotation, elbow. Every
result is simulated.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .params import CONFIG_DIR, JOINTS, Params

NJ = len(JOINTS)
TOL = 2e-5                # m, the fist is at the goal when this close
SWIVEL_TOL = 1e-3         # rad
SWIVEL_STEP = 0.1         # rad, largest swivel correction asked for in one iteration
SWIVEL_SEARCH_STEP = math.radians(2.0)   # rad, the swivel circle is searched in these steps
SWIVEL_SEARCH = 90        # steps each way, so the whole circle
MAX_ITER = 80
MAX_STEP = 0.25           # rad, largest change of one joint in one iteration
LAMBDA = 0.02             # m, damping of the least squares step
REACH_MARGIN = 1e-5       # m, the goal is kept this far inside the reach sphere
DEFAULT_SEED = tuple(round(math.radians(v), 2) for v in json.loads((CONFIG_DIR / "poses.json").read_text(encoding="utf-8"))["guard"])     # rad, about the guard pose, when no seed is given
TABLE_SIZE = 3000         # in-range poses kept to restart from
TABLE_SEEDS = 4           # how many of them are tried for a goal outside the ranges


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class IKResult:
    q: np.ndarray             # rad, 4 joint angles
    fist: np.ndarray          # m, fist centre the pose gives
    goal: np.ndarray          # m, the goal as asked
    target: np.ndarray        # m, the goal after moving it onto the reach sphere
    goal_clamped: bool        # the goal was outside the reach sphere
    reachable: bool           # the fist is within 1 mm of the goal as asked
    error: float              # m, distance from the fist to the goal as asked
    swivel: float             # rad, swivel of the pose
    iterations: int

    def to_json(self) -> dict:
        return {"q": [float(v) for v in self.q], "fist": [float(v) for v in self.fist],
                "goal": [float(v) for v in self.goal], "target": [float(v) for v in self.target],
                "goal_clamped": bool(self.goal_clamped), "reachable": bool(self.reachable),
                "error": float(self.error), "swivel": float(self.swivel), "iterations": int(self.iterations)}


class ArmIK:
    def __init__(self, p: Params):
        self.l1 = float(p["geometry.upper_arm_length"])
        self.l2 = float(p["geometry.forearm_length"])
        self.lo = np.array([p[f"limits.{j}.q_min"] for j in JOINTS], dtype=float)
        self.hi = np.array([p[f"limits.{j}.q_max"] for j in JOINTS], dtype=float)
        e_lo, e_hi = max(self.lo[3], 0.0), min(self.hi[3], math.pi)
        self.r_max = math.sqrt(self.l1 ** 2 + self.l2 ** 2 + 2 * self.l1 * self.l2 * math.cos(e_lo))
        self.r_min = math.sqrt(max(self.l1 ** 2 + self.l2 ** 2 + 2 * self.l1 * self.l2 * math.cos(e_hi), 0.0))
        # in-range poses and their fists, to restart from when a goal lies outside the ranges
        grid = np.random.default_rng(12345).uniform(self.lo, self.hi, size=(TABLE_SIZE, NJ))
        self._table_q = grid
        self._table_fist = self._fists(grid)

    # ------------------------------------------------------------------ forward
    def frames(self, q: Sequence[float]):
        """Fist and elbow positions and the four joint axes in world terms."""
        p, a, r, e = (float(v) for v in q)
        R1 = _rx(p)
        R2 = R1 @ _ry(-a)
        R3 = R2 @ _rz(r)
        R4 = R3 @ _rx(e)
        elbow = R3 @ np.array([0.0, 0.0, -self.l1])
        fist = elbow + R4 @ np.array([0.0, 0.0, -self.l2])
        axes = np.array([[1.0, 0.0, 0.0], R1 @ np.array([0.0, -1.0, 0.0]), R2 @ np.array([0.0, 0.0, 1.0]),
                         R3 @ np.array([1.0, 0.0, 0.0])])
        return fist, elbow, axes

    def fist(self, q: Sequence[float]) -> np.ndarray:
        return self.frames(q)[0]

    def _fists(self, Q: np.ndarray) -> np.ndarray:
        """fist() for many poses (n, 4) at once."""
        p, a, r, e = np.asarray(Q, dtype=float).T
        y, z = self.l2 * np.sin(e), -self.l1 - self.l2 * np.cos(e)
        b0, b1 = -np.sin(r) * y, np.cos(r) * y
        c2 = np.sin(a) * b0 + np.cos(a) * z
        return np.column_stack([np.cos(a) * b0 - np.sin(a) * z, np.cos(p) * b1 - np.sin(p) * c2, np.sin(p) * b1 + np.cos(p) * c2])

    def jacobian(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fist position, the 3 x 4 fist Jacobian (m/rad) and the elbow position."""
        fist, elbow, axes = self.frames(q)
        origins = (np.zeros(3), np.zeros(3), np.zeros(3), elbow)
        J = np.column_stack([np.cross(axes[k], fist - origins[k]) for k in range(NJ)])
        return fist, J, elbow

    # ------------------------------------------------------------------ swivel
    @staticmethod
    def _swivel(fist: np.ndarray, elbow: np.ndarray) -> tuple[float, float]:
        """Swivel angle (rad) and how well it is defined (0 to 1)."""
        r = float(np.linalg.norm(fist))
        if r < 1e-9:
            return 0.0, 0.0
        u = fist / r
        down = np.array([0.0, 0.0, -1.0])
        ref = down - (down @ u) * u
        n_ref = float(np.linalg.norm(ref))
        perp = elbow - (elbow @ u) * u
        n_perp = float(np.linalg.norm(perp))
        if n_ref < 1e-9 or n_perp < 1e-9:
            return 0.0, 0.0
        ref /= n_ref
        side = np.cross(ref, u)
        angle = math.atan2(float(perp @ side), float(perp @ ref))
        quality = min(n_ref / 0.3, 1.0) * min(n_perp / 0.03, 1.0)
        return angle, quality

    def swivel(self, q: Sequence[float]) -> float:
        fist, elbow, _ = self.frames(q)
        return self._swivel(fist, elbow)[0]

    # ------------------------------------------------------------------ reach
    def clamp_goal(self, goal: Sequence[float]) -> tuple[np.ndarray, bool]:
        """The goal moved onto the reach sphere (shell between r_min and r_max) if outside it."""
        g = np.asarray(goal, dtype=float)
        r = float(np.linalg.norm(g))
        hi, lo = self.r_max - REACH_MARGIN, self.r_min + REACH_MARGIN
        if r > hi:
            return g * (hi / r), True
        if r < lo:
            if r < 1e-9:
                return np.array([0.0, lo, 0.0]), True
            return g * (lo / r), True
        return g, False

    # ------------------------------------------------------------------ solve
    def solve(self, goal: Sequence[float], seed: Sequence[float] | None = None, swivel: float | None = None,
              max_iter: int = MAX_ITER) -> IKResult:
        """Joint angles that put the fist centre at goal (m). seed: the pose to start from (rad),
        normally the last solution. swivel: wanted elbow swivel (rad), None to keep the seed's."""
        goal = np.asarray(goal, dtype=float)
        if goal.shape != (3,) or not np.all(np.isfinite(goal)):
            raise ValueError("an IK goal is 3 finite numbers, m")
        target, clamped = self.clamp_goal(goal)
        q0 = np.clip(np.asarray(seed if seed is not None else DEFAULT_SEED, dtype=float), self.lo, self.hi)
        if q0.shape != (NJ,) or not np.all(np.isfinite(q0)):
            raise ValueError("an IK seed is 4 finite joint angles, rad")
        want = self.swivel(q0) if swivel is None else float(swivel)
        if not math.isfinite(want):
            raise ValueError("the swivel must be a finite angle, rad")
        # The fist on the goal leaves the elbow free to turn on a circle. Take the pose on that
        # circle nearest the wanted swivel that keeps every joint in range (exact).
        q = self._on_circle(target, want, q0)
        if q is not None:
            fist, elbow, _ = self.frames(q)
            error = float(np.linalg.norm(fist - goal))
            return IKResult(q=q, fist=fist, goal=goal, target=target, goal_clamped=clamped,
                            reachable=bool(not clamped and error <= 1e-3), error=error,
                            swivel=self._swivel(fist, elbow)[0], iterations=0)
        # No pose on the circle is in range: damped least squares from the seed gets the fist as
        # close as the ranges allow. 1. fist and swivel together; 2. the fist alone from there and
        # from the seed; 3. the fist alone from the standard seeds.
        q, it = self._iterate(q0, target, want, max_iter)
        best, best_err = (q, it), float(np.linalg.norm(self.fist(q) - target))
        if best_err > TOL * 5:
            for start in (q, q0):
                qs, its = self._iterate(start, target, None, max_iter)
                err = float(np.linalg.norm(self.fist(qs) - target))
                if err < best_err - 1e-6:
                    best, best_err = (qs, it + its), err
                if best_err <= TOL * 5:
                    break
        if best_err > 1e-3:
            # stuck against a range end or a singular pose: start again from the in-range poses
            # whose fists are nearest the goal, keep the closest (by more than 5 mm, so a drag
            # along the edge of the ranges does not hop between corners)
            near = np.argsort(np.linalg.norm(self._table_fist - target, axis=1))[:TABLE_SEEDS]
            for s in self._table_q[near]:
                qs, its = self._iterate(np.array(s, dtype=float), target, None, max_iter)
                err = float(np.linalg.norm(self.fist(qs) - target))
                if err < best_err - 5e-3:
                    best, best_err = (qs, best[1] + its), err
        q, it = best
        fist, elbow, _ = self.frames(q)
        error = float(np.linalg.norm(fist - goal))
        return IKResult(q=q, fist=fist, goal=goal, target=target, goal_clamped=clamped,
                        reachable=bool(not clamped and error <= 1e-3), error=error,
                        swivel=self._swivel(fist, elbow)[0], iterations=it)

    def _on_circle(self, target: np.ndarray, want: float, seed: np.ndarray) -> np.ndarray | None:
        """The in-range pose with the fist at target whose swivel is nearest want, or None."""
        l1, l2 = self.l1, self.l2
        r = float(np.linalg.norm(target))
        if r < 1e-9:
            return None
        u = target / r
        cos_e = (r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        e = math.acos(max(-1.0, min(1.0, cos_e)))
        if not (self.lo[3] - 1e-9 <= e <= self.hi[3] + 1e-9):
            return None
        cos_b = (l1 * l1 + r * r - l2 * l2) / (2 * l1 * r)
        b = math.acos(max(-1.0, min(1.0, cos_b)))
        down = np.array([0.0, 0.0, -1.0])
        ref = down - (down @ u) * u
        if np.linalg.norm(ref) < 1e-9:
            ref = np.array([1.0, 0.0, 0.0]) - u[0] * u
        ref /= np.linalg.norm(ref)
        side = np.cross(ref, u)
        along, across = l1 * math.cos(b) * u, l1 * math.sin(b)
        def poses(s: float) -> list[np.ndarray]:
            elbow = along + across * (math.cos(s) * ref + math.sin(s) * side)
            return self._poses_for(elbow, target, e, seed)

        def nearest(found: list[np.ndarray]) -> np.ndarray:
            return min(found, key=lambda q: float(np.max(np.abs(q - seed))))

        found = poses(want)
        if found:
            return nearest(found)
        if across < 1e-9:                  # elbow straight: the circle is one point
            return None
        for k in range(1, SWIVEL_SEARCH + 1):
            for sign in (1, -1):
                hit = poses(want + sign * k * SWIVEL_SEARCH_STEP)
                if not hit:
                    continue
                # the range end lies between the last step and this one: close in on it
                out_s, in_s = want + sign * (k - 1) * SWIVEL_SEARCH_STEP, want + sign * k * SWIVEL_SEARCH_STEP
                for _ in range(10):
                    mid = 0.5 * (out_s + in_s)
                    m = poses(mid)
                    if m:
                        in_s, hit = mid, m
                    else:
                        out_s = mid
                return nearest(hit)
        return None

    def _poses_for(self, elbow: np.ndarray, target: np.ndarray, e: float, seed: np.ndarray) -> list[np.ndarray]:
        """The in-range joint angles that put the elbow and the fist where given (both shoulder branches)."""
        d = elbow / self.l1                     # = (sin a, cos a sin p, -cos a cos p)
        a1 = math.asin(max(-1.0, min(1.0, float(d[0]))))
        if abs(math.cos(a1)) < 1e-9:
            branches = [(float(seed[0]), a1)]
        else:
            branches = [(math.atan2(float(d[1]), float(-d[2])), a1),
                        (math.atan2(float(-d[1]), float(d[2])), math.pi - a1)]
        out = []
        for p, a in branches:
            if not self.lo[1] - 1e-9 <= a <= self.hi[1] + 1e-9:
                continue
            p = self._into_range(p, 0)
            if p is None:
                continue
            R2 = _rx(p) @ _ry(-a)
            v = R2.T @ ((target - elbow) / self.l2)     # = (-sin r sin e, cos r sin e, -cos e)
            if math.sin(e) > 1e-6:
                rot = self._into_range(math.atan2(float(-v[0]), float(v[1])), 2)
            else:
                rot = float(np.clip(seed[2], self.lo[2], self.hi[2]))
            if rot is None:
                continue
            q = np.array([p, a, rot, e])
            out.append(np.clip(q, self.lo, self.hi))
        return out

    def _into_range(self, angle: float, k: int) -> float | None:
        for v in (angle, angle - 2 * math.pi, angle + 2 * math.pi):
            if self.lo[k] - 1e-9 <= v <= self.hi[k] + 1e-9:
                return v
        return None

    def _iterate(self, q: np.ndarray, target: np.ndarray, want: float | None, max_iter: int) -> tuple[np.ndarray, int]:
        q = q.copy()
        lam2 = LAMBDA * LAMBDA
        eye3 = np.eye(3)
        for it in range(1, max_iter + 1):
            fist, J, elbow = self.jacobian(q)
            e = target - fist
            if want is None:
                s, quality, ds = 0.0, 0.0, 0.0
            else:
                s, quality = self._swivel(fist, elbow)
                ds = math.remainder(want - s, 2 * math.pi) if quality > 0 else 0.0
                ds = max(min(ds, SWIVEL_STEP), -SWIVEL_STEP)
            if float(np.linalg.norm(e)) < TOL and (quality < 1e-3 or abs(ds) < SWIVEL_TOL):
                return q, it
            free = np.ones(NJ, dtype=bool)
            dq = np.zeros(NJ)
            for _ in range(3):
                Jf = J * free
                # damping fades as the fist closes in, so the last millimetres converge fast
                lam = min(lam2, float(e @ e)) + 1e-12
                A = Jf @ Jf.T + lam * eye3
                Jp = Jf.T @ np.linalg.solve(A, eye3)
                dq = Jp @ e
                if quality > 1e-3:
                    g = self._swivel_grad(q, s) * free
                    N = np.diag(free.astype(float)) - Jp @ Jf
                    gn = N @ g
                    denom = float(g @ gn)
                    if denom > 1e-9:
                        dq += gn * (quality * ds / denom)
                at_lo = (q <= self.lo + 1e-9) & (dq < 0)
                at_hi = (q >= self.hi - 1e-9) & (dq > 0)
                blocked = (at_lo | at_hi) & free
                if not blocked.any():
                    break
                free &= ~blocked
            big = float(np.max(np.abs(dq)))
            if big > MAX_STEP:
                dq *= MAX_STEP / big
            q = np.clip(q + dq, self.lo, self.hi)
        return q, max_iter

    def _swivel_grad(self, q: np.ndarray, s0: float, h: float = 1e-6) -> np.ndarray:
        g = np.zeros(NJ)
        for k in range(NJ):
            qk = q.copy()
            qk[k] += h
            fist, elbow, _ = self.frames(qk)
            g[k] = math.remainder(self._swivel(fist, elbow)[0] - s0, 2 * math.pi) / h
        return g

    # ------------------------------------------------------------------ paths
    def line(self, start: Sequence[float], end: Sequence[float], seed: Sequence[float], swivel: float | None = None,
             step: float = 0.01) -> tuple[np.ndarray, np.ndarray, list[IKResult]]:
        """Poses along the straight line from start to end (m), one every step metres or less.

        Returns the path parameter of each point (m from start), the poses (n x 4) and the
        IK results. Each point is seeded from the last, so the poses change smoothly.
        """
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        length = float(np.linalg.norm(b - a))
        n = max(int(math.ceil(length / step)), 1)
        s = np.linspace(0.0, length, n + 1)
        out, q = [], np.asarray(seed, dtype=float)
        for k in range(n + 1):
            r = self.solve(a + (b - a) * (k / n), seed=q, swivel=swivel)
            out.append(r)
            q = r.q
        return s, np.array([r.q for r in out]), out
