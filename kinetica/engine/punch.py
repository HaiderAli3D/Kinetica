"""The named punches: movements in the shape a boxer gives them, as fast as the motors allow.

A strike of engine/strike.py asks only for the hardest blow. A punch has a form: where the arm draws back to, the way the fist goes, the
pose it lands in. config/strikes.json holds that form for each of them. Here it becomes a path in joint angles from wherever the arm is
and however it moves: into the pull-back, round without a stop, along the throw, to the pad. Then engine/timing.py finds the fastest
timing the four motors can give it, and the controller board (engine/board.py, track) holds the arm to it with angle, speed and torque. So
a weaker supply makes a punch slower and leaves its form alone.

    b = Boxer(p, planner, router, ik, styles, guard)
    b.place("jab")                                   # where it lands: the fist's centre at first touch, and the pad's normal
    b.throw("jab", q, w, pad, (0, 0), top, cap)      # a Throw, or why there is none, as a word
    b.reach(q, w, pad, (0, 0), top, cap)             # Strike: no form at all, straight at the spot from where the arm is
    b.home(t, q, w, guard, pad, top, top, cap)       # the way back of a Throw, from how the pad leaves the arm: straight back to guard

The throw is one of two kinds. "line": the fist goes in a straight line and the joints do what that takes (even: the share by which they
rather keep in step). "arc": the joints go evenly from the pull-back to the impact pose, so the fist swings round the shoulder. At a pad
that was moved the impact pose is worked out anew, with the elbow on the side and at the height the style has it, and the pull-back moves
along with it. Past the face the punch goes on the way it came (On), with every motor, until the pad has stopped it: engine/board.py,
drive_on. Everything is simulated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..physics.ik import ArmIK
from ..physics.params import JOINTS, Params
from ..physics.target import _face_axes
from .timing import Fastest, Timed, Warm

NJ = 4
SMOOTH = 3                 # running means one after another: the path then has no kink in its curvature
TURNS = (0.5, 0.8, 1.3, 2.1, 3.5)     # how many times the least way an arm that is moving goes on before it turns: tried one after another
SLANTS = (1.0, 0.6, 0.25)             # shares of punch.slant, tried where the forearm would meet the pad first
JOLT = 0.35                # rad, a joint that turns further than this from one pose of a throw to the next has changed to another way to stand
FAR, REACH, WEAK, WAY = "Too fast to turn", "Out of reach", "Not enough torque", "Pad in the way"
FACING, STRETCH = "Pad faces the wrong way", "Too far for a full punch"
LOCKED = "Motors locked"


@dataclass
class Throw:
    name: str
    timed: Timed
    apex: int               # row of the path where the pull-back ends, 0: none
    speed: float            # m/s, the fist's at contact
    on: "On" = field(repr=False)             # the way on into the pad
    pad: object = field(repr=False, default=None)      # that pad, where it will be by then
    air: str = ""           # why it does not land: it is thrown all the same, and comes to rest at the end of its path

    @property
    def t_contact(self) -> float:
        return self.timed.seconds


class On:
    """The way on into the pad: the poses of the throw carried on past the face, by how deep the fist is in it."""

    def __init__(self, Q, step: float):
        self.Q, self.step = Q, step
        self.D = np.gradient(Q, step, axis=0)
        self.end = step * (len(Q) - 1)       # m, no deeper: the elbow would be straight
        self.further = None                  # the same way with the elbow opening as far as any punch may

    def at(self, deep: float) -> tuple:
        """The pose at this depth (m), and how the joints turn there per m."""
        x = min(max(deep / self.step, 0.0), len(self.Q) - 1.0)
        i = min(int(x), len(self.Q) - 2)
        f = x - i
        return (self.Q[i] + f * (self.Q[i + 1] - self.Q[i])).tolist(), (self.D[i] + f * (self.D[i + 1] - self.D[i])).tolist()


def quintic(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def ranges(p: Params) -> tuple:
    """The least and the most of every joint a punch uses."""
    room = p["punch.range_room"]
    return np.array([p[f"limits.{j}.q_min"] for j in JOINTS]) + room, np.array([p[f"limits.{j}.q_max"] for j in JOINTS]) - room


def landing(p: Params, y: dict, ik=None) -> tuple:
    """Where a style of config/strikes.json lands when its pad follows it: the fist's centre at first touch (m) and the pad's normal."""
    lo, hi = ranges(p)
    n = np.array(y["normal"], dtype=float)
    return np.array((ik or ArmIK(p)).fist(np.minimum(np.maximum(np.radians(y["hit"]), lo), hi))), n / np.linalg.norm(n)


class Boxer:
    def __init__(self, p: Params, planner, router, ik, styles: dict, guard):
        self.s = p.group("punch")
        self.pl, self.router, self.ik = planner, router, ik
        self.fixed = planner.fixed
        self.fast = Fastest(planner)
        self.fast.locks = tuple(ik.locks)
        self.r = float(p["geometry.fist_collision_radius"])
        self.guard = np.array(guard, dtype=float)
        self.lo, self.hi = ranges(p)
        for k, v in ik.locks.items():                        # a form keeps every joint that is locked where it is
            self.lo[k] = self.hi[k] = v
        self.size = np.array([self.s[f"weight_{j}"] for j in JOINTS])       # what a radian of each joint counts for along a path
        self.styles = {name: self._style(y) for name, y in styles.items()}

    def _style(self, y: dict) -> dict:
        hit = self._in(np.radians(y["hit"]))
        fist, n = landing(self.pl.p, y, self.ik)
        fist = np.asarray(self.ik.fist(hit))
        return {"path": y["path"], "even": float(y.get("even", 0.0)), "follow": np.array(y.get("follow", [0.0] * NJ), dtype=float),
                "left": math.radians(y["left"]) if "left" in y else self.s["bend_left"], "hit": hit, "back": None if y.get("back") is None else self._in(np.radians(y["back"])),
                "into": [self._in(np.radians(v)) for v in y.get("into", [])], "via": [self._in(np.radians(v)) for v in y.get("via", [])], "bend": np.radians(y["bend"]),
                "swivel": self.ik.swivel(hit), "normal": n, "fist": fist}

    def _in(self, q):
        return np.minimum(np.maximum(np.asarray(q, dtype=float), self.lo), self.hi)

    def place(self, name: str) -> tuple:
        """Where this punch lands when nothing is in its way: the fist's centre (m) and the pad's normal."""
        y = self.styles[name]
        return y["fist"], y["normal"]

    # ------------------------------------------------------------------ poses
    def _spot(self, pad, uv):
        """Where the fist's centre is when it touches the face there."""
        ax = _face_axes(np.asarray(pad.normal, dtype=float))
        return np.asarray(pad.pos) + self.r * np.asarray(pad.normal) + uv[0] * ax[0] + uv[1] * ax[1]

    def poses(self, F, swivel, near):
        """The pose for every fist centre F (3, n) and swivel (n): of the arm's two ways to stand there, the one nearer to the pose
        `near` all along. (n, 4), out of range where the arm cannot stand like that. As FastIK._one."""
        if self.ik.few:                                      # joints are locked: one after another, from the end that is known
            out, q = [], np.asarray(near, dtype=float)
            here = np.asarray(self.ik.fist(q))
            way = -1 if np.linalg.norm(F[:, -1] - here) < np.linalg.norm(F[:, 0] - here) else 1
            for f in F.T[::way]:
                q, _ = self.ik.held(f, q)
                out.append(q)
            return np.array(out[::way])
        l1, l2 = self.ik.l1, self.ik.l2
        r = np.maximum(np.sqrt((F * F).sum(0)), 1e-9)
        e = np.arccos(np.clip((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1.0, 1.0))
        b = np.arccos(np.clip((l1 * l1 + r * r - l2 * l2) / (2 * l1 * r), -1.0, 1.0))
        u = F / r
        d = np.array([u[2] * u[0], u[2] * u[1], u[2] * u[2] - 1.0])
        d = d / np.maximum(np.sqrt((d * d).sum(0)), 1e-9)
        s = np.array([d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]])
        E = l1 * (np.cos(b) * u + np.sin(b) * (np.cos(swivel) * d + np.sin(swivel) * s))
        f = (F - E) / l2
        a1 = np.arcsin(np.clip(E[0] / l1, -1.0, 1.0))
        out = []
        for p, a in ((np.arctan2(E[1], -E[2]), a1), (np.arctan2(-E[1], E[2]), math.pi - a1)):
            p = p + 2 * math.pi * np.round((near[0] - p) / (2 * math.pi))
            cp, sp, ca, sa = np.cos(p), np.sin(p), np.cos(a), np.sin(a)
            g = cp * f[2] - sp * f[1]
            out.append(np.array([p, a, np.arctan2(-(ca * f[0] + sa * g), cp * f[1] + sp * f[2]), e]).T)
        return min(out, key=lambda q: float(np.abs(q - near).max(1).mean()))

    def impact(self, name: str, pad, uv):
        """The pose the punch lands in at a spot of the pad, or its own."""
        q = self._impact(self.styles[name], self._spot(pad, uv))
        return self.styles[name]["hit"] if q is None else q

    def _impact(self, y: dict, F) -> np.ndarray | None:
        """The pose this style meets the point F in: the elbow where the style has it, or as near to that as the ranges and the post let it."""
        if float(np.linalg.norm(F - y["fist"])) < 1e-4:
            return y["hit"]
        if self.ik.few:
            q, off = self.ik.held(F, y["hit"])
            return q if off < self.s["near"] and float(self.fixed.gap(q[:, None])[0]) > 0.0 else None
        turn = np.arange(0.0, self.s["swivel_most"], math.radians(3.0))
        turn = np.concatenate([turn, -turn[1:]])
        got = self.ik._circle(F, y["swivel"] + turn, y["hit"])
        if got is None:
            return None
        q, ok = got
        ok = ok & np.all((q > self.lo - 1e-3) & (q < self.hi + 1e-3), axis=2) & (self.fixed.gap(q.reshape(-1, NJ).T).reshape(ok.shape) > 0.0)
        if not ok.any():
            return None
        cost = np.where(ok, np.abs(turn) + 0.2 * np.abs(q - y["hit"]).max(2), 99.0)
        return q[np.unravel_index(int(np.argmin(cost)), cost.shape)].copy()

    def _gap(self, Q, pad) -> np.ndarray:
        """m between the arm in these poses (n, 4) and the nearest of post, base and pad."""
        f, e = self.fixed.points(np.asarray(Q, dtype=float).T)
        g = self.fixed.gap_of(f, e)
        return g if pad.kind == "none" else np.minimum(g, self.fixed.pad_gap(pad, f, e))

    def _between(self, a, b, pad) -> list | None:
        """Poses to pass on the way from a to b, [] where the straight way is clear, None where there is none."""
        x = np.linspace(0.0, 1.0, 21)[1:, None]
        return [] if self._gap(a + (b - a) * x, pad).min() > self.s["room"] else self.router.route(a, b, pad)

    # ------------------------------------------------------------------ a path from poses
    def _even(self, P, step: float):
        """The way through the poses P with a row every `step` or so, the step it came to, and how far along it every pose of P is."""
        s = np.concatenate([[0.0], np.cumsum(np.sqrt((((P[1:] - P[:-1]) * self.size) ** 2).sum(1)))])
        s = s + 1e-9 * np.arange(len(s))                     # two poses in one place
        n = max(int(round(s[-1] / step)), 6)
        x = np.linspace(0.0, s[-1], n + 1)
        return np.array([np.interp(x, s, P[:, k]) for k in range(NJ)]).T, float(s[-1]) / n, s

    @staticmethod
    def _round(X, step: float, reach: float):
        """X with its corners rounded over `reach` to either side."""
        w = max(int(round(2.0 * reach / step / SMOOTH)) | 1, 1)
        m = SMOOTH * (w // 2)
        X = np.vstack([X[0] + (X[1] - X[0]) * np.arange(-m, 0)[:, None], X, X[-1] + (X[-1] - X[-2]) * np.arange(1, m + 1)[:, None]])
        for _ in range(SMOOTH):
            c = np.cumsum(np.vstack([np.zeros((1, NJ)), X]), axis=0)
            X = (c[w:] - c[:-w]) / w
        return X

    def _path(self, P, corners, apex: int = 0):
        """A smooth path through the poses P, from the first to the last exactly. corners: rows of P at which it turns, rounded wide. apex: the
        row of P where a throw begins: what smoothing has moved its end by is spread over the rows after that. Gives the path, its step and
        where the apex came to lie."""
        s, P = self.s, np.asarray(P, dtype=float)
        X, h, at = self._even(P, s["step"])
        x, wide = np.arange(len(X)) * h, s["turn"]
        Q = self._round(X, h, s["smooth"])
        if corners:
            A = self._round(X, h, wide)
            for c in corners:
                Q = Q + (1.0 - quintic((np.abs(x - at[c]) - wide) / wide))[:, None] * (A - Q)
        Q = Q + (1.0 - quintic(x / wide))[:, None] * (P[0] - Q[0])
        Q = Q + quintic((x - at[apex]) / max(x[-1] - at[apex], h))[:, None] * (P[-1] - Q[-1])
        return Q, h, at[apex] / h

    def _set_off(self, q, w, k: float) -> tuple:
        """The arm goes on the way it moves for a while before it turns: the poses of that, and its pace. k: how many times the length it should need."""
        q, w = np.asarray(q, dtype=float), np.asarray(w, dtype=float)
        v = float(np.sqrt(((w * self.size) ** 2).sum()))
        if v < self.s["still"]:
            return [q], 0.0
        end = self._in(q + w / v * k * (v * v / (2.0 * self.s["brake"]) + 0.35 * self.s["turn"]))
        return [q, 0.5 * (q + end), end], v

    # ------------------------------------------------------------------ the punch
    def throw(self, name: str, q, w, pad, uv, top, cap: float = 0.0, volts: float = 1.0, warm: Warm | None = None, soft: bool = False,
              turn: float | None = None) -> Throw | str:
        """The punch from (q, w) at a spot of the pad (m along its face axes). warm: motors that heat costs torque (engine/timing.py). soft: at a
        pad that is too far off for a full one it lands as fast as that pad can stop it. turn: rad, how far a swing may be turned in, if not punch.swing_turn.
        A word instead of a Throw says why there is none."""
        y, ik = self.styles[name], self.ik
        F, n = self._spot(pad, uv), np.asarray(pad.normal, dtype=float)
        far = float(np.linalg.norm(F))
        bend = math.acos(max(-1.0, min(1.0, (far * far - ik.l1 ** 2 - ik.l2 ** 2) / (2 * ik.l1 * ik.l2))))
        qi = self._impact(y, F) if y["bend"][0] <= bend <= y["bend"][1] and far < ik.l1 + ik.l2 - 1e-3 else None
        if qi is None:
            return REACH
        why = REACH
        for slant in SLANTS:
            for k in TURNS:
                start, v0 = self._set_off(q, w, k)
                made = self._shape(y, start, qi, F, n, pad, slant * self.s["slant"], turn=turn)
                if isinstance(made, str):
                    why = why if made == FACING and slant < SLANTS[0] else made       # turned in further it was only to keep the forearm off
                    break
                got = self._timed(name, *made, v0, F, n, pad, top, cap, volts, warm, soft)
                if got or not v0:
                    return got or WEAK
                why = FAR
            if why in (FACING, FAR):
                break
        return why

    # ------------------------------------------------------------------ a punch that does not land
    def _ahead(self, y: dict, F):
        """Where a style may be thrown at when it cannot land at F: (the end of its way, the way a face would look there), towards F first and
        then ever nearer to its own place, and last to the sides of that: there may be room where the pad is not. A line goes as far out as the
        arm does with the elbow still bent, a swing keeps its own distance."""
        own, far = y["fist"], float(np.linalg.norm(F))
        size = float(np.linalg.norm(own))
        a, b = own / size, F / max(far, 1e-9)
        l1, l2 = self.ik.l1, self.ik.l2
        out = math.sqrt(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(self.s["air_bend"]))
        aims = [(1.0 - x) * a + x * b for x in (1.0, 0.7, 0.4, 0.0)]
        for yaw, up in ((0.45, 0.0), (0.0, 0.45), (-0.45, 0.0), (0.0, -0.45), (0.9, 0.0), (0.45, 0.45), (0.9, 0.45), (0.0, 0.9)):       # rad, to its right and up
            c, s = math.cos(yaw), math.sin(yaw)
            d = np.array([c * a[0] + s * a[1], c * a[1] - s * a[0], a[2]])
            aims.append(math.cos(up) * d + math.sin(up) * np.array([0.0, 0.0, 1.0]))
        for i, d in enumerate(aims):
            if float(np.linalg.norm(d)) < 0.2:
                continue
            d = d / float(np.linalg.norm(d))
            v, c = np.cross(a, d), float(a @ d)              # the turn that takes its own direction there
            n = y["normal"] + np.cross(v, y["normal"]) + np.cross(v, np.cross(v, y["normal"])) / max(1.0 + c, 1e-6)
            for long in ([min(max(far, size), out)] if y["path"] == "line" else [size, 0.85 * size]) if i < 3 else [out if y["path"] == "line" else size]:
                yield long * d, n

    def air(self, name: str, q, w, pad, uv, top, why: str, cap: float = 0.0, volts: float = 1.0, warm: Warm | None = None) -> Throw | str:
        """The punch in its form though it will not land: towards the pad, and to rest at the end of its way. One that keeps clear of the pad
        if there is one, else one that runs no deeper into it than punch.air_deep: behind it the arm would be caught. Never one that comes near
        the post or the base."""
        y, none, weak = self.styles[name], replace(pad, kind="none"), False
        seen = []
        for free, draw in ((True, 1.0), (True, 0.5), (True, 0.2), (False, 1.0), (False, 0.3)):
            if draw < 1.0 and y["back"] is None:
                continue
            for F, n, qi in seen or ((F, n, self._impact(y, F)) for F, n in self._ahead(y, self._spot(pad, uv))):
                if draw == 1.0 and free:
                    seen = [*seen, (F, n, qi)]
                if qi is None:
                    continue
                for k in TURNS:
                    start, v0 = self._set_off(q, w, k)
                    made = self._shape(y, start, qi, F, n, pad if free else none, self.s["slant"], air=True, draw=draw)
                    if isinstance(made, str) or not free and self.fixed.pad_gap(pad, *self.fixed.points(made[0].T))[1:].min() < -self.s["air_deep"]:
                        break
                    got = self._timed(name, *made, v0, F, n, pad, top, cap, volts, warm, air=why)
                    if got:
                        return got
                    weak = not v0
                    if not v0:
                        break
        return WEAK if weak else WAY

    def out(self, q, w, pad, uv, top, why: str, cap: float = 0.0, volts: float = 1.0, warm: Warm | None = None) -> Throw | str:
        """Strike at a spot it cannot get to: the fist straight towards it from where it is, as far as the arm goes."""
        F, l1, l2 = self._spot(pad, uv), self.ik.l1, self.ik.l2
        far = float(np.linalg.norm(F))
        most = math.sqrt(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(self.s["air_bend"]))
        end = F * min(1.0, most / max(far, 1e-9))
        return self.reach(q, w, replace(pad, kind="none").placed((end + self.r * end / max(float(np.linalg.norm(end)), 1e-9)).tolist(), (-end / max(float(np.linalg.norm(end)), 1e-9)).tolist()), (0.0, 0.0),
                          top, cap, volts, warm, why)

    def sides(self, name: str, pad) -> list:
        """The heavy bag is round: the same bag with its face where a punch comes to it, from the side this one likes best to the side that
        looks at the shoulder. Turned about its own rope, so it hangs where it hung."""
        n, own = np.asarray(pad.normal, dtype=float), self.styles[name]["normal"]
        if abs(n[2]) > 0.3:                                  # it does not hang upright: there is a face, and that is all
            return [pad]
        axis = np.asarray(pad.pos) - pad.half_size * n
        to = math.atan2(-axis[1], -axis[0])
        off = 0.0 if math.hypot(own[0], own[1]) < 0.3 else math.remainder(math.atan2(own[1], own[0]) - to, 2.0 * math.pi)
        out = []
        for a in np.linspace(off, 0.0, max(int(abs(off) / math.radians(8.0)), 0) + 1):
            m = np.array([math.cos(to + a), math.sin(to + a), 0.0])
            out.append(pad.placed((axis + pad.half_size * m).tolist(), m.tolist()))
        return out

    def side(self, name: str, pad) -> tuple:
        """Where this punch lands on the heavy bag from guard: (the bag turned to it, the spot, how far a swing may be turned in). A line goes for
        the middle, a swing where on the bag's height it can. (The bag as it is, its middle, None) where it cannot at all."""
        y, edge, sides = self.styles[name], max(pad.half_size - self.r, 0.0), self.sides(name, pad)
        up = math.copysign(edge, y["fist"][2] - pad.pos[2])
        at = []
        for x in sides:
            for v in (0.0,) if y["path"] == "line" else (0.0, up, -up):
                F = self._spot(x, (0.0, v))
                far = float(np.linalg.norm(F))
                bend = math.acos(max(-1.0, min(1.0, (far * far - self.ik.l1 ** 2 - self.ik.l2 ** 2) / (2 * self.ik.l1 * self.ik.l2))))
                qi = self._impact(y, F) if y["bend"][0] <= bend <= y["bend"][1] else None
                if qi is not None:
                    at.append((x, v, F, qi))
        for turn in (self.s["swing_turn"], self.s["bag_turn"]):
            for x, v, F, qi in at:
                if any(not isinstance(self._shape(y, [self.guard], qi, F, np.asarray(x.normal), x, s * self.s["slant"], turn=turn), str) for s in SLANTS):
                    return x, [0.0, v], turn
        return pad, [0.0, 0.0], None

    # ------------------------------------------------------------------ Strike
    def reach(self, q, w, pad, uv, top, cap: float = 0.0, volts: float = 1.0, warm: Warm | None = None, air: str = "") -> Throw | str:
        """Strike: the fist straight at the spot from where it is, the elbow staying about where it is. Where that is no way for the arm,
        the joints go straight, and where the pad or the post stands in the way, round it."""
        F, n = self._spot(pad, uv), np.asarray(pad.normal, dtype=float)
        qi = self._stand(F, q)
        if qi is None:
            return REACH
        why = WAY
        for k in TURNS:
            start, v0 = self._set_off(q, w, k)
            here = start[-1]
            x = np.linspace(0.0, 1.0, int(self.s["knots"]) + 1)[1:, None]
            f0, s0, s1 = self.ik.fist(here), self.ik.swivel(here), self.ik.swivel(qi)
            line = self.poses(self._line(f0, F, n, x[:, 0], self.s["slant"]), s0 + math.remainder(s1 - s0, 2.0 * math.pi) * x[:, 0], qi)
            line[-1] = qi
            for L, corners in ((line, []), (here + (qi - here) * x, []), (None, None)):
                P = list(start)
                if L is None:                                # round what is in the way, to a place before the face
                    f = F + self.s["before"] * n
                    front = self._stand(f, qi)
                    between = None if front is None else self._between(here, front, pad)
                    if between is None:
                        continue
                    P += [np.asarray(b, dtype=float) for b in between] + [front]
                    corners = list(range(len(start) - 1 if len(start) > 1 else 1, len(P)))
                    s0 = self.ik.swivel(front)
                    L = self.poses(f[:, None] + (F - f)[:, None] * x[:, 0], s0 + math.remainder(s1 - s0, 2.0 * math.pi) * x[:, 0], qi)
                    L[-1] = qi
                elif len(P) > 1:
                    corners = [len(P) - 1]
                if np.any(L < self.ik.lo - 1e-3) or np.any(L > self.ik.hi + 1e-3) or float(np.abs(np.diff(np.vstack([P[-1], L]), axis=0)).max()) > JOLT:
                    continue
                v = self.ik.jacobian(qi)[1] @ (L[-1] - L[-2])
                if -float(v @ n) < math.cos(1.3 * self.s["slant"]) * float(np.linalg.norm(v)):       # it would only brush the face
                    continue
                if self.ik.locks and float(np.ptp(np.vstack([P, L]), axis=0).max()) < 0.02:
                    continue
                apex = len(P) - 1
                Q, h, since = self._path(P + list(L), corners, apex)
                if self._blocked(Q, F, pad):
                    continue
                got = self._timed("reach", Q, h, since, self._on("line", qi, F, L[-1] - L[-2], n, self.s["bend_left"]), v0, F, n, pad, top, cap, volts, warm, air=air)
                if got:
                    return got
                why = FAR if v0 else WEAK                    # another way may ask for less
            if not v0:
                break
        return why

    def _stand(self, F, near) -> np.ndarray | None:
        """The pose with the fist at F, from the pose `near`, anywhere in the joint ranges, or None."""
        settled, q = self.ik.settled, np.asarray(near, dtype=float)
        for _ in range(12):
            q, exact = self.ik.step(F.tolist(), q)
            if exact or self.ik.settled:
                break
        self.ik.settled = settled
        return q if float(np.linalg.norm(self.ik.fist(q) - F)) < self.s["near"] else None

    def _timed(self, name, Q, h, apex, on, v0, F, n, pad, top, cap, volts, warm, soft: bool = False, air: str = "") -> Throw | str | None:
        """The path with its timing. None: that start is too fast for it, or the torque too little. air: it ends at rest, for this reason."""
        ways = [on, *([on.further] if on.further else [])]
        stops, used, far = [self._last(Q, h, x, n, pad) for x in ways], [], []

        def last(full: float) -> float | None:
            """No faster than the pad can stop. Is it a little too far off for that, the elbow opens further than it does at home."""
            least = self.s["full_share"] * full
            i = 0 if stops[0] >= min(least, full) or len(ways) == 1 else 1
            used.append(i)
            if stops[i] < self.s["stretch_share"] * full:
                if soft:
                    return max(stops[i], 1e-3)
                far.append(i)
                return None
            return max(stops[i], least)

        T = self.fast.time(Q, h, v0, np.asarray(top) * self.s["torque_share"], cap, volts, 0.0 if air else math.inf if name == "reach" else last,      # Strike has no form to keep: it hits with all there is
                           warm and replace(warm, full=[self.s["torque_share"] * t for t in warm.full]))
        if T is None:
            return STRETCH if far else None
        on = ways[used[-1]] if used else on
        J = self.ik.jacobian(Q[-1])[1]
        return Throw(name, T, int(round(apex)), float(np.linalg.norm(J @ T.D[-1]) * T.v[-1]), on, pad, air)

    def _last(self, Q, h, on, n, pad) -> float:
        """The most pace at contact: what the pad can stop before the elbow is straight."""
        d = (Q[-1] - Q[-2]) / h
        into = -float(n @ self.ik.jacobian(Q[-1])[1] @ d)    # m per unit of the path
        if into <= 0.0 or on.end >= self.s["through"] - 1e-6:
            return math.inf
        M = self.pl.arm.dynamics([np.array([v]) for v in Q[-1]], [np.zeros(1)] * NJ)[0]
        e = sum((1.0 if i == j else 2.0) * float(np.ravel(M[i * (i + 1) // 2 + j])[0]) * d[i] * d[j] for i in range(NJ) for j in range(i + 1))
        soak = pad.k * on.end ** (pad.n_exp + 1.0) / (pad.n_exp + 1.0)       # J, in the pad's spring alone
        v = math.sqrt(2.0 * soak / e)
        for _ in range(3):                                   # and in its damping, at about half that speed
            v = math.sqrt(2.0 * soak * (1.0 + 0.5 * pad.damping * v * into) / e)
        return v

    def _blocked(self, Q, F, pad, air: bool = False) -> bool:
        """Whether the arm meets the pad on this path before the fist has landed, or comes near the post or the base anywhere on it. air: it is
        not to land at all."""
        f, e = self.fixed.points(Q.T)
        g = self.fixed.gap_of(f, e)
        if (g[1:] < min(self.s["room"], float(g[0]) - 1e-3)).any():
            return True
        if pad.kind == "none":
            return False
        off = np.sqrt(((f - F[:, None]) ** 2).sum(0))
        last = len(Q) if air else max(len(Q) - int(np.argmax(off[::-1] > self.s["landing"])), 1)         # from here on the fist is about to touch
        g = self.fixed.pad_gap(pad, f[:, :last], e[:, :last])
        return bool((g[1:] < min(0.0, float(g[0]) - 1e-3)).any())

    def _shape(self, y, start, qi, F, n, pad, slant: float, air: bool = False, turn: float | None = None, draw: float = 1.0):
        """The path of a punch from the poses `start`: (path, its step, the row where the pull-back ends, the way on into the pad), or why not."""
        s, P, here = self.s, list(start), start[-1]
        if y["back"] is None:                                # from where the arm is, if that is no worse than guard
            f0, g = self.ik.fist(here), self.ik.fist(self.guard)
            way, own = F - f0, F - g
            on = float(way @ own) / (np.linalg.norm(way) * np.linalg.norm(own) + 1e-9)
            near = here[3] - qi[3] > s["room_to_open"] and on > math.cos(s["off_line"]) and float(np.linalg.norm(way)) < 1.3 * float(np.linalg.norm(own))
            qb = here if near else self.guard
        else:
            qb = self._in(y["back"] + y["follow"] * (qi - y["hit"]))
            qb = self.guard + draw * (qb - self.guard)       # draw: how much of the pull-back there is room for
        corners = [len(P) - 1] if len(P) > 1 else []
        if qb is not here:
            between = self._between(here, qb, pad)
            if between is None:
                return WAY
            into = [] if between else self._on_the_way(here, y["into"], qb, pad)
            for b in [*between, *into, qb]:
                P.append(np.asarray(b, dtype=float))
                corners.append(len(P) - 1)
        apex = len(P) - 1
        x = np.linspace(0.0, 1.0, int(s["knots"]) + 1)[1:]
        if y["path"] == "line":
            s0 = self.ik.swivel(qb)
            L = self.poses(self._line(self.ik.fist(qb), F, n, x, slant), s0 + math.remainder(self.ik.swivel(qi) - s0, 2.0 * math.pi) * x, qi)
            L = L + y["even"] * (qb + (qi - qb) * x[:, None] - L)
        else:
            L = self._arc(np.array([qb, *[v + y["follow"] * (qi - y["hit"]) for v in y["via"]], qi]), x, n, slant, turn)
            if L is None:
                return FACING
        inside = self._in(L)
        if float(np.abs(L - inside).max()) > s["over_range"]:
            return REACH
        L = inside
        if self.ik.locks and float(np.ptp(np.vstack([P, L]), axis=0).max()) < 0.1:
            return LOCKED                                    # what is left of the arm has no part in this punch
        Q, h, since = self._path(P + list(L), corners, apex)
        if self._blocked(Q, F, pad, air):
            return WAY
        return Q, h, since, self._on(y["path"], qi, F, L[-1] - L[-2], n, y["left"])

    def _on_the_way(self, a, poses, b, pad) -> list:
        """The poses a style passes on its way into the pull-back, where they are hardly a way round for an arm that comes from a."""
        P = [a, *poses, b]
        far = lambda u, v: float(np.linalg.norm((v - u) * self.size))
        if not poses or sum(map(far, P, P[1:])) > self.s["detour"] * far(a, b):
            return []
        x = np.linspace(0.0, 1.0, 21)[1:, None]
        return poses if all(self._gap(u + (v - u) * x, pad).min() > self.s["room"] for u, v in zip(P, P[1:])) else []

    @staticmethod
    def _heading(d, n, slant: float):
        """The way d the fist would come in, turned towards the face as far as it takes to be within slant of its normal."""
        c, most = -float(d @ n), math.cos(slant)
        if c >= most:
            return d
        side = d + c * n
        return most * -n + math.sin(slant) * side / max(float(np.linalg.norm(side)), 1e-9)

    def _line(self, a, F, n, x, slant: float):
        """The fist's way from a to F, straight: at a pad that faces another way it bends in at the end, or it would only brush the face."""
        far = float(np.linalg.norm(F - a))
        d = (F - a) / max(far, 1e-9)
        b, c = a + far / 3.0 * d, F - far / 3.0 * self._heading(d, n, slant)
        u = 1.0 - x
        return u ** 3 * a[:, None] + 3.0 * u * u * x * b[:, None] + 3.0 * u * x * x * c[:, None] + x ** 3 * F[:, None]

    def _arc(self, K, x, n, slant: float, turn: float | None = None):
        """Joint angles that run evenly through the knots K. At the end the fist is turned in so far that it comes to the face no flatter
        than slant off its normal. None: that would be further than punch.swing_turn, and no longer this swing."""
        m = len(K) - 1
        t = np.concatenate([[0.0], np.cumsum(np.sqrt((((K[1:] - K[:-1]) * self.size) ** 2).sum(1)))])
        if t[-1] < 1e-3:                                     # locked joints have left nothing of it
            return None
        t = t / t[-1]
        D = np.zeros_like(K)
        for i in range(1, m):
            D[i] = (K[i + 1] - K[i - 1]) / (t[i + 1] - t[i - 1])
        end = (K[m] - K[m - 1]) / (t[m] - t[m - 1])
        J = self.ik.jacobian(K[m])[1]
        v = J @ end
        pace = max(float(np.linalg.norm(v)), 1e-9)
        d = self._heading(v / pace, n, slant)
        if float(d @ v) < pace * math.cos(self.s["swing_turn"] if turn is None else turn):
            return None
        if float(d @ v) < pace * (1.0 - 1e-9):
            W = np.diag(1.0 / self.size ** 2)
            end = end + W @ J.T @ np.linalg.solve(J @ W @ J.T + 1e-6 * np.eye(3), pace * d - v)
        D[m] = end
        D[0] = 1.5 * (K[1] - K[0]) / (t[1] - t[0]) - 0.5 * D[1]
        i = np.clip(np.searchsorted(t, x, "left") - 1, 0, m - 1)
        w = (t[i + 1] - t[i])[:, None]
        u = ((x - t[i]) / (t[i + 1] - t[i]))[:, None]
        return (2 * u ** 3 - 3 * u ** 2 + 1) * K[i] + (u ** 3 - 2 * u ** 2 + u) * w * D[i] + (3 * u ** 2 - 2 * u ** 3) * K[i + 1] + (u ** 3 - u ** 2) * w * D[i + 1]

    def _on(self, path: str, qi, F, end, n, left: float) -> On:
        """The way on into the pad: along the line, or on round the arc, as far as punch.through and no further than the elbow is still bent by
        `left` (rad)."""
        s, m = self.s, 8
        v = self.ik.jacobian(qi)[1] @ end
        into = max(-float(v @ n), 0.2 * float(np.linalg.norm(v)), 1e-9)       # m of depth
        far = np.linspace(0.0, s["through"], 41)
        L = qi + end / into * far[:, None] if path == "arc" else self.poses(F[:, None] + v[:, None] / into * far, np.full(len(far), self.ik.swivel(qi)), qi)
        L[0] = qi
        L[:, :3] = np.clip(L[:, :3], np.minimum(self.lo, qi)[:3], np.maximum(self.hi, qi)[:3])       # a shoulder joint at its range end stays there
        bend = L[:, 3]                                       # past the arm's reach it is 0, and the rest of the pose means nothing
        ok = (bend >= min(left, qi[3]) - 1e-9) & (bend <= max(self.hi[3], qi[3]) + 1e-9)
        i = max(len(far) - 1 if ok.all() else int(np.argmin(ok)) - 1, 2)
        x = np.linspace(0.0, far[i], m + 1)
        out = On(np.array([np.interp(x, far[:i + 1], L[:i + 1, k]) for k in range(NJ)]).T, float(x[1]))
        if left > s["bend_left"]:
            out.further = self._on(path, qi, F, end, n, s["bend_left"])
        return out

    # ------------------------------------------------------------------ and home
    def stops(self, q, w) -> list:
        """The pose in which an arm that moves like this comes to rest."""
        return self._set_off(q, w, 1.0)[0][-1].tolist()

    def _straight_back(self, q, w, end, n):
        """The fist straight off the face and to where it is at `end`, in one bow, the elbow coming down evenly with it. None: no way to stand."""
        ik, J = self.ik, self.ik.jacobian(q)[1]
        f0, f1, s0 = ik.fist(q), ik.fist(end), ik.swivel(q)
        far, turn = float(np.linalg.norm(f1 - f0)), math.remainder(ik.swivel(end) - s0, 2.0 * math.pi)
        if far < 1e-3:
            return None
        v, slope = J @ w, 0.0
        if float(np.linalg.norm(w * self.size)) > self.s["still"] and float(np.linalg.norm(v)) > 0.1:      # on the way it goes
            k = self.s["home_bow"] * far / float(np.linalg.norm(v))
            a, slope = k * v, k * math.remainder(ik.swivel(q + 1e-4 * w) - s0, 2.0 * math.pi) / 1e-4
        else:
            a = n + self.s["home_turn"] * (f1 - f0) / far
            a = self.s["home_bow"] * far * a / float(np.linalg.norm(a))
        u = np.linspace(0.0, 1.0, int(self.s["knots"]) + 1)[1:]
        curve = lambda p, dp, e, de: (2 * u ** 3 - 3 * u ** 2 + 1) * p + (u ** 3 - 2 * u ** 2 + u) * dp + (3 * u ** 2 - 2 * u ** 3) * e + (u ** 3 - u ** 2) * de
        P = np.array([curve(f0[i], a[i], f1[i], f1[i] - f0[i]) for i in range(3)])
        # an arm that is nearly straight hardly has its elbow anywhere: what it is off its place then must not grow as the elbow bends
        wide = lambda f: np.sqrt(np.maximum(1.0 - ((ik.l1 ** 2 + (f * f).sum(0) - ik.l2 ** 2) / (2.0 * ik.l1 * np.maximum(np.sqrt((f * f).sum(0)), 1e-9))) ** 2, 1e-6))
        less = np.minimum(float(wide(f0[:, None])[0]) / wide(P), 1.0)
        L = self.poses(P, s0 + turn + (curve(s0, slope, s0 + turn, turn) - s0 - turn) * less, end)
        L[-1] = end
        lo, hi = np.minimum(ik.lo, q), np.maximum(ik.hi, q)
        inside = np.clip(L, lo, hi)
        if float(np.abs(L - inside).max()) > self.s["over_range"] or float(np.abs(np.diff(np.vstack([q, inside]), axis=0)).max()) > JOLT:
            return None
        return np.vstack([q, inside])

    def home(self, t: Throw | None, q, w, end, pad, top, full, cap: float = 0.0, volts: float = 1.0, warm: Warm | None = None) -> Timed | None:
        """From (q, w), in the pad or off it, to the pose `end` at rest: the fist straight back, or the joints straight, or the way the throw t
        came, or round what is in the way: the first of them that touches nothing. top: N.m it should do with, full: N.m it may have where that
        is not enough. None: neither is, or there is no way."""
        q, w, end, n = (np.asarray(v, dtype=float) for v in (q, w, end, pad.normal))
        v0 = float(np.sqrt(((w * self.size) ** 2).sum()))
        moving = v0 > self.s["still"]
        for how in range(4):
            corners = []
            if how == 0:
                P = self._straight_back(q, w, end, n)
            elif how == 1:
                x = np.linspace(0.0, 1.0, 21)[1:, None]
                P = None if moving else np.vstack([q, q + (end - q) * x])
            elif how == 2:
                X = np.empty((0, NJ)) if t is None or moving else t.timed.Q[::-1]
                i = int(np.argmin(np.sqrt((((X - q) * self.size) ** 2).sum(1)))) if len(X) else 0
                P = np.vstack([q, X[i + 4:-4:4], end]) if len(X) - i > 12 and float(np.abs(X[-1] - end).max()) < self.s["lost"] else None
            else:
                start, _ = self._set_off(q, w, TURNS[0])
                between = self._between(start[-1], end, pad)
                P = None if between is None else np.array([*start, *(np.asarray(b, dtype=float) for b in between), end])
                corners = [] if P is None else [c for c in range(len(start) - 1, len(P) - 1) if c > 0]
            if P is None:
                continue
            Q, h, _ = self._path(P, corners)
            g = self._gap(Q, pad)
            if (g[1:] < min(0.0, float(g[0]) - 1e-3)).any():
                continue
            for most in (top, full):
                T = self.fast.time(Q, h, v0 if moving else 0.0, np.asarray(most) * self.s["torque_share"], cap, volts, 0.0, warm)
                if T is not None:
                    return T
        return None

    def rest(self, T: Timed, t: float, top, cap: float, volts: float, warm: Warm | None, on: bool) -> tuple | None:
        """The rest of a way that is under way, at time t, with other limits: (its timing, the time in it, the rows left out). on: it ends as
        fast as it can, else at rest. None: too little of it is left, or it cannot be done from the pace the arm has."""
        x, v, _ = T.place(t)
        i = int(x)
        if i > len(T.Q) - 8:
            return None
        v0 = float(T.v[i])
        got = self.fast.time(T.Q[i:], T.step, v0, np.asarray(top) * self.s["torque_share"], cap, volts, max(float(T.v[-1]), 1e-3) if on else 0.0, warm)
        return got and (got, (x - i) * T.step / max(v, v0, 1e-3), i)
