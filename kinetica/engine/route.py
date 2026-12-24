"""Ways round the post, the base and the pad, in joint angles.

Joints moved straight to a goal can carry the fist or forearm into the post, where the arm then hangs.
Router knows a few hundred free poses and which of them can be joined by a straight joint move, and
finds the shortest chain from one pose to another:

    r = Router(p)
    r.free(q)                 # m to the nearest obstacle, less the room to keep. Below 0: in the way
    r.direct(a, b, pad)       # a straight joint move from a to b touches nothing
    r.route(a, b, pad)        # poses to pass on the way, [] when direct, None when there is no way
    r.nearest(goal, q)        # the free pose whose fist is nearest a goal that cannot be reached freely

pad is an obstacle only for moves the arm makes by itself; a drag may push the fist into it.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from ..physics.params import JOINTS, Params
from .follow import SWEEP
from .strike import Fixed

NODES, LINKS, SAMPLES = 500, 10, 9      # size of the map of free poses
STEP = 0.09                            # rad between checks along a move
NEAR = 14                              # poses tried to join a start or goal to the map
LOCAL = 400                            # poses tried round a hemmed-in start or goal
TABLE = 12000                          # free poses to look through for nearest()
STIRS = 200                            # poses tried round the last one for beside_pad()
BESIDE = 0.003                         # m, room to the pad where a hand has the arm stand beside it
HOP = 0.03                             # m, how much nearer a pose further off must be before the arm goes there


def one_turn(lo, hi) -> tuple:
    """The joint ranges to look for poses in: of a shoulder that goes round and round, one turn."""
    lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
    lo[0], hi[0] = max(lo[0], -math.pi), min(hi[0], math.pi)
    return lo, hi


class Router:
    def __init__(self, p: Params, poses=(), locks: dict | None = None):
        """locks: {joint number: rad}, joints that do not turn: no pose or way of this map turns them."""
        self.fixed = Fixed(p)
        self.room = float(p["route.room"])
        self.way_room = float(p["route.way_room"]) - self.room
        self.leave = float(p["route.leave"])
        self.lo = np.array([p[f"limits.{j}.q_min"] for j in JOINTS])
        self.hi = np.array([p[f"limits.{j}.q_max"] for j in JOINTS])
        for k, v in (locks or {}).items():
            self.lo[k] = self.hi[k] = v
        rng = np.random.default_rng(11)
        lo, hi = one_turn(self.lo, self.hi)
        Q = lo[:, None] + (hi - lo)[:, None] * rng.random((4, TABLE))
        fist, elbow = self.fixed.points(Q)
        ok = self.fixed.gap_of(fist, elbow) > self.room
        self.table, self.table_fist = Q[:, ok], fist[:, ok]
        roomy = self.fixed.gap_of(fist, elbow) > self.room + self.way_room
        own = [q for q in poses if self.free(q) > 0.0]
        N = self.nodes = np.hstack([np.array(own).T.reshape(4, -1), Q[:, roomy][:, :NODES]])
        n = N.shape[1]
        D = np.sqrt(((N[:, :, None] - N[:, None, :]) ** 2).sum(0))
        np.fill_diagonal(D, 9e9)
        a = np.repeat(np.arange(n), LINKS)
        b = np.argsort(D, axis=1)[:, :LINKS].ravel()
        a, b = np.unique(np.sort(np.vstack([a, b]), axis=0), axis=1)
        s = np.linspace(0.0, 1.0, SAMPLES)
        P = N[:, a, None] + (N[:, b] - N[:, a])[:, :, None] * s
        F, E = self.fixed.points(P)
        ok = self.fixed.gap_of(F, E).min(1) > self.room + self.way_room
        self.a, self.b, self.length = a[ok], b[ok], D[a[ok], b[ok]]
        self._fist, self._elbow = F[:, ok], E[:, ok]
        self._links: dict = {}
        self._beside: tuple = (None, None)                   # which poses of the table are clear of the pad, for the last pad asked about
        self._stirs = rng.normal(0.0, 1.0, (4, STIRS)) * rng.choice((0.02, 0.06, 0.15), STIRS)

    # ------------------------------------------------------------------ is it clear
    def free(self, q) -> float:
        return self.fixed.gap_one([float(v) for v in q]) - self.room

    def _pad_gap(self, pad, fist, elbow):
        return self.fixed.pad_gap(pad, fist, elbow)

    def _gaps(self, Q, pad):
        fist, elbow = self.fixed.points(Q)
        g = self.fixed.gap_of(fist, elbow) - self.room
        if pad is not None and pad.kind != "none":
            g = np.minimum(g, self._pad_gap(pad, fist, elbow) - self.room)
        return g

    def direct(self, a, b, pad=None) -> bool:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        return bool(self._direct(a[:, None], b[:, None], pad)[0])

    def _direct(self, A, B, pad, loose: bool = False):
        """For many moves at once: (4, n) to (4, n). loose: no nearer than at the start is enough."""
        n = max(int(math.ceil(float(np.abs(B - A).max()) / STEP)), 1) + 1
        s = np.linspace(0.0, 1.0, n)
        g = self._gaps(A[:, :, None] + (B - A)[:, :, None] * s, pad)
        # near an obstacle at either end the way has to lead off it, or straight on to it: no skimming along
        far = np.abs(B - A).max(0)[:, None]
        need = np.minimum(self.way_room, np.minimum(g[:, :1] + self.leave * far * s, g[:, -1:] + self.leave * far * (1.0 - s)))
        if loose:
            need = np.minimum(0.0, g[:, :1] - 0.001)
        return ((g - need)[:, 1:-1] >= -1e-9).all(1)

    def off_pad(self, q, pad) -> float:
        """m between the arm at q and the pad, below 0 in it."""
        return float(self._pad_gap(pad, *self.fixed.points(np.asarray(q, dtype=float)[:, None]))[0])

    def crosses(self, a, b, pad) -> bool:
        """Whether a straight joint move from a to b runs into the pad, or deeper into it than it is at a."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        s = np.linspace(0.0, 1.0, max(int(math.ceil(float(np.abs(b - a).max()) / STEP)), 1) + 1)
        g = self._pad_gap(pad, *self.fixed.points(a[:, None] + (b - a)[:, None] * s))
        return bool((g[1:] < min(0.0, float(g[0]) - 0.001)).any())

    def clear(self, q, pad=None) -> bool:
        """Far enough off everything to turn for the goal."""
        return float(self._gaps(np.asarray(q, dtype=float)[:, None], pad)[0]) > 0.3 * self.way_room

    def step_off(self, q, pad=None) -> list | None:
        """From a pose touching or nearly touching something, the nearest pose with room to turn: up the slope of the
        clearance. None when there is room already. A joint that is past its range is let back in."""
        q = np.asarray(q, dtype=float)
        near = float(self._gaps(q[:, None], pad)[0])
        if near > 0.0:
            return None
        lo, hi = np.minimum(self.lo, q), np.maximum(self.hi, q)
        for _ in range(20):
            g = self._gaps(q[:, None] + np.hstack([np.zeros((4, 1)), 1e-3 * np.eye(4)]), pad)
            if g[0] > 0.8 * self.way_room:
                break
            slope = g[1:] - g[0]
            size = float(np.linalg.norm(slope))
            if size < 1e-9:
                break
            q = np.clip(q + 0.06 * slope / size, lo, hi)
        return np.clip(q, self.lo, self.hi).tolist()        # the range brake keeps the arm from any place outside

    def beside_pad(self, goal, seed, ik, swivel, pad) -> list:
        """The pose for a fist goal where the arm would stand in the pad: with the elbow swung as little as gets it clear, or else the
        clear pose whose fist is nearest the goal, near the seed unless another is nearer by more than HOP. While the goal itself is in
        the pad the fist stays on the side where it is."""
        target, _ = ik.clamp_goal(goal)
        seed = np.asarray(seed, dtype=float)
        got = ik._circle(target, (ik._kept(target.tolist(), seed) if swivel is None else swivel) + SWEEP, seed)
        if got is not None:
            q, ok = got
            g = self._gaps(q.reshape(-1, 4).T, None).reshape(ok.shape)
            g = np.minimum(g, self._pad_gap(pad, *self.fixed.points(q.reshape(-1, 4).T)).reshape(ok.shape) - BESIDE)
            ok = ok & (g > 0.0)
            if ok.any():
                return q[np.unravel_index(int(np.argmin(np.where(ok, np.abs(SWEEP), 9.0) + 1e-3 * np.abs(q - seed).max(2))), ok.shape)].tolist()
        goal = target[:, None]
        far = lambda f: np.sqrt(((f - goal) ** 2).sum(0))
        near = np.clip(np.hstack([seed[:, None], seed[:, None] + self._stirs]), self.lo[:, None], self.hi[:, None])
        f, e = self.fixed.points(near)
        d = np.where(np.minimum(self.fixed.gap_of(f, e) - self.room, self._pad_gap(pad, f, e) - BESIDE) > 0.0, far(f), 9.0)
        i = int(np.argmin(d))
        if d[i] == 9.0 or self.fixed.ball_gap(pad, goal) > 0.0:
            key = (pad.pos, pad.normal, pad.half_size, pad.thickness)
            if self._beside[0] != key:
                self._beside = key, self._pad_gap(pad, *self.fixed.points(self.table)) > BESIDE
            Q, F = self.table[:, self._beside[1]], self.table_fist[:, self._beside[1]]
            D = far(F) if Q.shape[1] else np.array([9.0])
            j = int(np.argmin(D))
            if D[j] < d[i] - HOP:
                close = np.flatnonzero(D < D[j] + 0.5 * HOP)
                return Q[:, close[int(np.argmin(np.abs(Q[:, close] - seed[:, None]).max(0)))]].tolist()
        return near[:, i].tolist() if d[i] < 9.0 else seed.tolist()

    # ------------------------------------------------------------------ the way
    def _map(self, pad) -> list:
        key = None if pad is None or pad.kind == "none" else (pad.pos, pad.normal, pad.half_size, pad.thickness)
        if key not in self._links:
            ok = np.ones(len(self.a), dtype=bool) if key is None else self._pad_gap(pad, self._fist, self._elbow).min(1) > self.room + self.way_room
            links = [[] for _ in range(self.nodes.shape[1])]
            for i, j, d in zip(self.a[ok].tolist(), self.b[ok].tolist(), self.length[ok].tolist()):
                links[i].append((j, d))
                links[j].append((i, d))
            if len(self._links) > 8:
                self._links.pop(next(k for k in self._links if k is not None), None)
            self._links[key] = links
        return self._links[key]

    def beside(self, q, pad) -> list:
        """q, or when the pad stands there the pose nearest it that keeps clear of the pad."""
        q = np.asarray(q, dtype=float)
        if pad is None or pad.kind == "none" or float(self._gaps(q[:, None], pad)[0]) > 0.0:
            return q.tolist()
        i = np.argsort(np.abs(self.table - q[:, None]).max(0))
        ok = self._gaps(self.table[:, i], pad) > 0.004
        if not ok.any():
            return q.tolist()
        a = self.table[:, i[int(np.argmax(ok))]]
        s = np.linspace(0.0, 1.0, 40)                        # from there as far back towards q as it stays clear
        clear = self._gaps(a[:, None] + (q - a)[:, None] * s, pad) > 0.004
        n = len(s) if clear.all() else int(np.argmin(clear))
        return (a + (q - a) * s[max(n - 1, 0)]).tolist()

    def _ends(self, q, pad) -> dict:
        """Map poses that can be joined to q: {pose: (length, a pose to pass between, or None)}."""
        d = np.sqrt(((self.nodes - q[:, None]) ** 2).sum(0))
        i = np.argsort(d)[:NEAR]
        ok = self._direct(np.repeat(q[:, None], len(i), 1), self.nodes[:, i], pad)
        if ok.any():
            return {int(k): (float(d[k]), None) for k in i[ok]}
        # hemmed in: look closely round q for a pose from which the map can be reached
        rng = np.random.default_rng(5)
        L = q[:, None] + rng.normal(0.0, 1.0, (4, LOCAL)) * rng.choice((0.15, 0.4, 0.8), LOCAL)
        L = np.clip(L, self.lo[:, None], self.hi[:, None])   # q itself may be past a range: nothing else on the way may, the range brake would hold the arm off it
        L = L[:, self._gaps(L, pad) > min(self.way_room, 0.012)]
        L = L[:, self._direct(np.repeat(q[:, None], L.shape[1], 1), L, pad, loose=True)] if L.shape[1] else L
        out: dict = {}
        if not L.shape[1]:
            return out
        near = np.argsort(np.sqrt(((self.nodes[:, None, :] - L[:, :, None]) ** 2).sum(0)), axis=1)[:, :4]
        a, b = np.repeat(np.arange(L.shape[1]), 4), near.ravel()
        ok = self._direct(L[:, a], self.nodes[:, b], pad)
        for k, n in zip(a[ok].tolist(), b[ok].tolist()):
            far = float(np.linalg.norm(L[:, k] - q) + np.linalg.norm(self.nodes[:, n] - L[:, k]))
            if n not in out or far < out[n][0]:
                out[n] = (far, L[:, k])
        return out

    def route(self, a, b, pad=None) -> list | None:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if self.direct(a, b, pad):
            return []
        start, goal = self._ends(a, pad), self._ends(b, pad)
        if not start or not goal:
            return None
        links = self._map(pad)
        dist = {k: d for k, (d, _) in start.items()}
        back, heap = {k: -1 for k in start}, [(d, k) for k, d in dist.items()]
        heapq.heapify(heap)
        end, best = -1, math.inf
        while heap:
            d, k = heapq.heappop(heap)
            if d > dist[k]:
                continue
            if d >= best:
                break
            if k in goal and d + goal[k][0] < best:
                best, end = d + goal[k][0], k
            for j, s in links[k]:
                if d + s < dist.get(j, math.inf):
                    dist[j], back[j] = d + s, k
                    heapq.heappush(heap, (d + s, j))
        if end < 0:
            return None
        last = goal[end][1]
        way = []
        while end >= 0:
            first = start[end][1] if back[end] < 0 else None
            way.append(self.nodes[:, end])
            end = back[end]
        if first is not None:
            way.append(first)
        way = [a, *way[::-1], *([last] if last is not None else []), b]
        out, i = [], 0                                       # leave out every pose that can be cut past
        while i < len(way) - 1:
            j = len(way) - 1
            while j > i + 1 and not self.direct(way[i], way[j], pad):
                j -= 1
            if j < len(way) - 1:
                out.append(way[j].tolist())
            i = j
        return out

    def nearest(self, goal, q, near: float = 0.02) -> list:
        """The free pose with its fist nearest goal: q itself unless another is nearer by more than near (m)."""
        goal = np.asarray(goal, dtype=float)[:, None]
        q = np.asarray(q, dtype=float)
        d = np.sqrt(((self.table_fist - goal) ** 2).sum(0))
        here = float(np.linalg.norm(self.fixed.points(q[:, None])[0] - goal)) if self.free(q) > -0.002 else 9.0
        # among the near ones the one that asks for the least turning
        close = np.flatnonzero(d < d.min() + 0.5 * near)
        i = close[int(np.argmin(np.abs(self.table[:, close] - q[:, None]).max(0)))]
        return q.tolist() if here <= d[i] + near else self.table[:, i].tolist()
