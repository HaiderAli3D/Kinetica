"""The fastest way along a path: how quickly the four motors can take the arm through a given row of poses.

A path is a row of poses, evenly spaced. It fixes the shape of a movement and says nothing of its pace. Along it the arm has one
freedom, the place s on the path, and every motor's torque is linear in how that place speeds up:

    torque on joint k = a_k(s) x s'' + b_k(s) x s'^2 + g_k(s)

with a, b and g from the arm's own masses (engine/batch.py). So each motor's limit, with its gearbox, friction and torque against speed
curve, is a range for s'' at each place and pace, and the fastest timing is found in two sweeps: backwards, the fastest pace at each place
from which the arm can still do all that comes after it, and forwards, everything the motors have, never above that pace. At every moment
one motor is at its limit, or the power is. Weaker motors or less power make the same movement slower, and leave its shape alone. This is
time-optimal path parameterisation as in Bobrow, Dubowsky and Gibson (1985), on a grid of paces as in TOPP-RA (Pham and Pham 2018).

    f = Fastest(planner)
    tm = f.time(Q, step, v0, top, cap)     # Q (n, 4) rad; v0: pace at the start, rad/s along the path
    tm.at(t)                               # q, w, a at that time

None instead of a timing: that start is too fast for it, or the motors have not enough for the way. A place they cannot hold the arm at is
passed with a run, if at all: where even that is not enough, or it would take longer than punch.longest, there is no such movement.

Warm: motors. With the heat cutoff on, a winding that gets hot in the movement itself takes torque away before its end. Then the way is
timed twice: once with what the motors have at the start, and again with what each has left at every place after the heat of the first.

Everything is simulated, and that a controller follows such a path is assumed.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

from ..physics.motor import T_REF
from ..physics.params import JOINTS
from .limits import heat_share

NJ = 4
PACES, DENSE = 28, 1.6     # paces looked at, at each place, and how much closer together the slow ones lie
FLAT = 1e-7                # kg.m^2, a motor with less than this to do with s'' only bounds the pace
HARDEST = 1500.0           # rad/s^2, no joint speeds up faster: only how far the paces looked at reach
CUTS = 6                   # halvings to the most power
KEEPS = 0.25               # share of s'^2 that must be left a step on, whatever the motors have to do there
STANDS = 1e-6              # (rad/s)^2 along the path, no slower than this on the way
WARMER = 10.0              # degC, torque against speed is worked out for windings in steps of this, rounded up


@dataclass
class Warm:
    """Motors that lose torque with heat (engine/limits.py, heat_share). full: N.m per joint with cool windings. winding, case: degC now."""
    full: list
    winding: list
    case: list


@dataclass
class Timed:
    """A path with its timing. Rows of s: the poses, their first and second derivative by s, the time, the pace and its change."""
    Q: np.ndarray
    D: np.ndarray
    C: np.ndarray
    step: float
    t: np.ndarray
    v: np.ndarray
    a: np.ndarray           # s'' from each row to the next
    need: tuple = field(default=(), repr=False)      # what moving along takes of the joints: a, b and g of the lines above, (n, 4) each

    @property
    def seconds(self) -> float:
        return float(self.t[-1])

    def place(self, t: float) -> tuple:
        """s in rows, s' and s'' at time t. Past the end it goes on as it ended."""
        T = self.t
        if t >= T[-1]:
            return len(T) - 1 + float(self.v[-1]) * (t - float(T[-1])) / self.step, float(self.v[-1]), 0.0
        i = max(int(np.searchsorted(T, t, "right")) - 1, 0)
        x, v, a = max(t - float(T[i]), 0.0), float(self.v[i]), float(self.a[i])
        return i + min((v + 0.5 * a * x) * x / self.step, 1.0), v + a * x, a

    def at(self, t: float) -> tuple:
        """Joint angles, speeds and accelerations at time t, as lists."""
        x, v, a = self.place(t)
        n = len(self.Q) - 1
        if x >= n:
            q, d = self.Q[n], self.D[n]
            return (q + (x - n) * self.step * d).tolist(), (v * d).tolist(), [0.0] * NJ
        i = int(x)
        f = x - i
        d, c = self.D[i] + f * (self.D[i + 1] - self.D[i]), self.C[i] + f * (self.C[i + 1] - self.C[i])
        q = self.Q[i] + f * self.step * (self.D[i] + 0.5 * f * self.step * self.C[i])
        q = q + f * (self.Q[i + 1] - self.Q[i] - self.step * (self.D[i] + 0.5 * self.step * self.C[i]))
        return q.tolist(), (v * d).tolist(), (a * d + v * v * c).tolist()


class Fastest:
    def __init__(self, planner):
        self.locks: tuple = ()                               # joints that do not turn
        self.pl = planner
        self.arm = planner.arm
        self.sat = np.array([m._sat_slope for m in planner.motors])
        self.rated = np.array([m.torque_rated for m in planner.motors])
        self.k_cu = np.array(planner._k_cu)
        self.speeds = np.linspace(0.0, planner.w_top, planner.table.shape[1])
        self.w_free = float(self.speeds[int(np.argmax(planner.table.min(0) <= 0.0))])      # rad/s, where the first motor's torque ends
        p = planner.p
        self.longest = float(p["punch.longest"])
        self.t_hold, self.floor = float(p["control.t_hold"]), float(p["power.heat_floor"])
        self.t_fault = [float(p[f"motor.{j}.t_fault"]) for j in JOINTS]
        self.c_w, self.g_w = (np.array([float(p[f"thermal.{j}.{x}"]) for j in JOINTS]) for x in ("c_winding", "g_wc"))
        self.r_t = np.array([m.r_temp_coeff for m in planner.motors])
        self._curves: dict = {}

    def time(self, Q, step: float, v0: float = 0.0, top=None, cap: float = 0.0, volts: float = 1.0, last=math.inf, warm: Warm | None = None) -> Timed | None:
        """top: N.m per joint, cap: W from the supply, 0 none. volts: share of the set voltage the motors get. last: the most pace at the
        end, 0: it ends at rest; or a function that is told the pace it could end at and gives the one it may, None for no way at all.
        warm: the heat of the way counts."""
        top = np.asarray(self.pl.peak if top is None else top, dtype=float)
        way = self._way(Q, step)
        # first with no thought for the power, which only makes it slower: how hot do the motors get, and would it draw too much at all
        T = self._sweep(way, self._limits(way, step, top, 0.0, volts, self.pl.table if warm is None else self._table(warm.winding)), step, v0, last)
        table = self.pl.table
        if warm is not None and T is not None:
            hot, table = self.heat(T, warm), self._table(warm.winding)
            if hot.max() > self.t_hold:
                top = np.minimum(top, np.array([[f * heat_share(t, self.t_hold, m, self.floor) for f, t, m in zip(warm.full, row, self.t_fault)] for row in hot.tolist()]))
                table = self._table(hot.max(0))
                T = self._sweep(way, self._limits(way, step, top, 0.0, volts, table), step, v0, last)
        if T is None or cap <= 0.0 or self._draws(T) <= cap:
            return T
        return self._sweep(way, self._limits(way, step, top, cap, volts, table), step, v0, last)

    def _effort(self, T: Timed) -> tuple:
        """Along a timed path: what every motor gives, the way its joint goes (N.m), its speed (rad/s), and its copper loss at T_REF (W)."""
        pl, (A, B, g) = self.pl, T.need
        w = T.D * T.v[:, None]
        t = np.where(w >= 0.0, 1.0, -1.0) * (A * T.a[:, None] + B * (T.v ** 2)[:, None] + g)       # at the joints
        w = np.abs(w)
        s = np.tanh(w / pl.ws[:, 0])
        t = t + pl.fc[:, 0] * s + pl.fv[:, 0] * w
        u = t / np.where(t >= 0.0, 1.0 + (pl.eta[:, 0] - 1.0) * s, 1.0 + (pl.back[:, 0] - 1.0) * s)
        i = np.abs(u) * (1.0 + self.sat * np.maximum(np.abs(u) - self.rated, 0.0))
        return u, w, self.k_cu * i * i

    def _draws(self, T: Timed) -> float:
        """The most W it takes from the supply."""
        u, w, cu = self._effort(T)
        return float((np.maximum(u * w, 0.0) + cu).sum(1).max()) + self.pl.fixed_w

    def _table(self, t) -> np.ndarray:
        """Most torque against speed for windings at t degC: a hot one has more resistance, and the torque ends sooner."""
        rows = []
        for k, x in enumerate(t):
            x = WARMER * math.ceil(max(float(x) - T_REF, 0.0) / WARMER)
            if x == 0.0:
                rows.append(self.pl.table[k])
                continue
            if (k, x) not in self._curves:
                m = self.pl.motors[k]
                self._curves[k, x] = np.array([m.available_torque(w, m.v_nominal, T_REF + x) for w in self.speeds.tolist()])
            rows.append(self._curves[k, x])
        return np.array(rows)

    def heat(self, T: Timed, warm: Warm) -> np.ndarray:
        """degC of every winding at each row of the path (n, 4), if it is run like that."""
        w, _, cold = self._effort(T)
        dt = np.diff(T.t, append=T.t[-1])
        x, case, out = np.array(warm.winding, dtype=float), np.array(warm.case, dtype=float), np.empty_like(w)
        for r in range(len(w)):
            out[r] = x
            x = x + dt[r] * (cold[r] * (1.0 + self.r_t * (x - T_REF)) - self.g_w * (x - case)) / self.c_w
        return out

    def _way(self, Q, step: float) -> tuple:
        """The path with its first and second derivative, and what moving along it takes: a, b and g of the lines at the top."""
        n = len(Q)
        D = np.gradient(Q, step, axis=0, edge_order=2)
        C = np.empty_like(Q)
        C[1:-1] = (Q[2:] - 2.0 * Q[1:-1] + Q[:-2]) / step ** 2
        C[0], C[-1] = C[1], C[-2]
        q, d = Q.T, D.T
        zero = np.zeros_like(q)
        M, h, _, _ = self.arm.dynamics(q, d)
        g = np.array([np.broadcast_to(x, n) for x in self.arm.dynamics(q, zero)[1]]).T
        h = np.array([np.broadcast_to(x, n) for x in h]).T
        m = np.empty((n, NJ, NJ))
        for k, x in zip(((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3)), M):
            m[:, k[0], k[1]] = m[:, k[1], k[0]] = x
        A, B = np.einsum("nij,nj->ni", m, D), np.einsum("nij,nj->ni", m, C) + h - g
        for k in self.locks:                                 # what a locked joint carries is nothing its motor has to give
            A[:, k] = B[:, k] = g[:, k] = 0.0
        return Q, D, C, A, B, g

    def _limits(self, way, step: float, top, cap: float, volts: float, table) -> tuple:
        """The paces looked at, at each place (n, paces), and the most and the least s'' the motors can do there. top: N.m per joint, or per row
        of the path and joint."""
        pl, (_, D, C, A, B, g), n = self.pl, way, len(way[0])
        top = np.broadcast_to(top, (n, NJ))[:, None, :]
        # the paces: up to where the first joint is at the speed its torque ends at, or a turn asks for more than any motor has
        quick = self.w_free * volts
        vmax = np.minimum(quick / np.maximum(np.abs(D).max(1), 1e-3), np.sqrt(HARDEST / np.maximum(np.abs(C).max(1), 1e-3)))
        V = vmax[:, None] * np.linspace(0.0, 1.0, PACES) ** DENSE      # (n, paces)
        W = np.abs(D)[:, None, :] * V[:, :, None]            # (n, paces, 4), all as speeds the way the joint goes
        turn = np.where(D >= 0.0, 1.0, -1.0)[:, None, :]
        can = np.empty_like(W)
        for k in range(NJ):
            can[:, :, k] = np.minimum(np.interp(W[:, :, k] / volts, self.speeds, table[k]), top[:, :, k])
        th = np.tanh(W / pl.ws[:, 0])
        eta, back, fc, fv = pl.eta[:, 0], pl.back[:, 0], pl.fc[:, 0], pl.fv[:, 0]
        rub = fc * th + fv * W
        go = eta * can - fc - fv * W                         # most at the joint, the way it goes: from the first moment on with all that a gear takes
        no = (1.0 + (back - 1.0) * th) * top + rub           # and against it
        hi, lo = np.where(turn > 0.0, go, no), np.where(turn > 0.0, -no, -go)
        X = V * V
        rest = B[:, None, :] * X[:, :, None] + g[:, None, :]
        a = A[:, None, :]
        most, least = self._between(a, rest, lo, hi)
        # and the same s'' has to do at the next place as well, at the pace it leads to: where the path turns round, a changes sign in between
        b = B[1:, None, :]
        most_, least_ = self._between(a[1:] + 2.0 * step * b, b * X[:-1, :, None] + g[1:, None, :], lo[:-1], hi[:-1])
        most[:-1], least[:-1] = np.minimum(most[:-1], most_), np.maximum(least[:-1], least_)
        if cap > 0.0:
            most, least = self._powered(a, rest, np.abs(D)[:, None, :], X, turn, th, most, least, max(cap - pl.fixed_w, 1.0), 2.0 * step)
        return V, X, most, least

    def _sweep(self, way, limits, step: float, v0: float, last) -> Timed | None:
        """The two sweeps."""
        (Q, D, C, *need), (V, X, most, least) = way, limits
        free = last if not callable(last) else math.inf
        while True:
            K = self._back(X, most, least, step, free)
            if K is None or v0 * v0 > K[0] * 1.02 + 1e-9:
                return None
            T = self._forth(Q, D, C, step, V, most, K, min(v0 * v0, float(K[0])))
            if T is None or T.seconds > self.longest:
                return None
            if callable(last):
                free, last = last(float(T.v[-1])), None
                if free is None:
                    return None
                if free < T.v[-1]:
                    continue
            T.need = tuple(need)
            return T

    @staticmethod
    def _between(a, rest, lo, hi):
        """The range of s'' that keeps a s'' + rest between lo and hi on every joint. Nothing does: the least is more than the most."""
        flat = np.abs(a) < FLAT
        u = np.where(flat, 1.0, a)
        e1, e2 = (lo - rest) / u, (hi - rest) / u
        most, least = np.where(flat, 1e6, np.maximum(e1, e2)).min(2), np.where(flat, -1e6, np.minimum(e1, e2)).max(2)
        bad = (flat & ((rest > hi) | (rest < lo))).any(2)
        return most, np.where(bad, most + 1.0, least)

    def _powered(self, a, rest, d, X, way, th, most, least, net, two):
        """The range of s'' that also keeps the four motors' draw within net W, up to the next place, where they turn faster."""
        pl = self.pl
        eta, back, fc, fv = pl.eta[:, 0], pl.back[:, 0], pl.fc[:, 0], pl.fv[:, 0]
        full = np.broadcast_to(a, rest.shape), rest, np.broadcast_to(d, rest.shape), np.broadcast_to(X[:, :, None], rest.shape), np.broadcast_to(way, rest.shape), th

        def draw(x, part):
            a, rest, d, X, way, th = part
            W = d * np.sqrt(np.maximum(X + two * np.maximum(x[:, None], 0.0), 0.0))
            t = way * (a * x[:, None] + rest) + fv * W                        # at the joint, along the way it goes
            u = np.where(t + fc >= 0.0, (t + fc) / eta, (t + fc * th) / (1.0 + (back - 1.0) * th))
            b = np.abs(u)
            i = b * (1.0 + self.sat * np.maximum(b - self.rated, 0.0))
            return (np.maximum(u * W, 0.0) + self.k_cu * i * i).sum(1)
        pick = lambda at: [v.reshape(-1, NJ)[at] for v in full]
        hi, lo = most.ravel().copy(), least.ravel().copy()
        some = np.flatnonzero(hi >= lo)
        if some.size:
            all_ = pick(some)
            up, down = draw(hi[some], all_) > net, draw(lo[some], all_) > net
            over = up | down
            some, up, down = some[over], up[over], down[over]
        if some.size:                                        # from the easiest s'' of a few to where the power is, either way
            part, a_, b_ = pick(some), lo[some], hi[some]
            tries = np.array([a_ + s * (b_ - a_) for s in (0.2, 0.35, 0.5, 0.65, 0.8)])
            P = np.array([draw(x, part) for x in tries])
            best = tries[P.argmin(0), np.arange(some.size)]
            fast, slow, top, low = best, best, b_, a_
            for _ in range(CUTS):
                mid = 0.5 * (fast + top)
                fits = draw(mid, part) <= net
                fast, top = np.where(fits, mid, fast), np.where(fits, top, mid)
                mid = 0.5 * (slow + low)
                fits = draw(mid, part) <= net
                slow, low = np.where(fits, mid, slow), np.where(fits, low, mid)
            hi[some] = np.where(up, fast, b_)
            lo[some] = np.where(P.min(0) > net, hi[some] + 1.0, np.where(down, slow, a_))
        return hi.reshape(most.shape), lo.reshape(least.shape)

    @staticmethod
    def _back(X, most, least, step, last):
        """The most s'^2 at each place from which everything after it can still be done."""
        n, two = len(X), 2.0 * step
        F = X + two * least                                  # the least s'^2 a step on, and what is left of the choice of s''
        # a pace the arm would be thrown out of is none: where the path turns round, the motors that hold it to its curve can ask for that
        R = np.minimum(most - least, (1.0 - KEEPS) * X + two * most)
        off = R < 0.0
        off[-1] = most[-1] < least[-1]
        end = np.where(off.any(1), off.argmax(1), PACES).tolist()             # the first pace that cannot be
        if end[-1] == 0:
            return None
        K = [0.0] * n
        K[-1] = k = min(float(X[-1, end[-1] - 1]), last * last)
        F, R, X, up = F.tolist(), R.tolist(), X.tolist(), np.maximum.accumulate(F, axis=1).tolist()
        for i in range(n - 2, -1, -1):
            j = min(bisect_right(up[i], k), end[i])          # the first pace from which it could not slow down in time, or that cannot be
            if j == PACES:
                k = X[i][-1]
            elif j == 0:
                k = 0.0                                      # only from a standstill, if at all
            else:
                f, r, s = F[i], R[i], 1.0
                if f[j] > k:
                    s = (k - f[j - 1]) / (f[j] - f[j - 1])
                if r[j] < 0.0:
                    s = min(s, r[j - 1] / (r[j - 1] - r[j]))
                k = X[i][j - 1] + max(s, 0.0) * (X[i][j] - X[i][j - 1])
            if k <= STANDS and i:
                return None                                  # the arm would have to stand there, and could not
            K[i] = k
        return K

    @staticmethod
    def _forth(Q, D, C, step, V, most, K, x):
        n = len(K)
        xs, acc, t = [x] + [0.0] * (n - 1), [0.0] * n, [0.0] * n
        two, end, most, top = 2.0 * step, PACES - 1, most.tolist(), V[:, -1].tolist()
        for i in range(n - 1):
            v = math.sqrt(x)
            p = (v / top[i]) ** (1.0 / DENSE) * end
            j = min(int(p), end - 1)
            m = most[i]
            y = min(x + two * (m[j] + (p - j) * (m[j + 1] - m[j])), K[i + 1])
            if y <= STANDS and i < n - 2:
                return None                                  # not enough torque to get past here
            acc[i] = (y - x) / two
            t[i + 1] = t[i] + two / (v + math.sqrt(y))
            x = xs[i + 1] = y
        xs, acc, t = np.array(xs), np.array(acc), np.array(t)
        return Timed(Q, D, C, step, t, np.sqrt(xs), acc)
