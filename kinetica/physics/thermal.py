"""Heat in the motors and in the regen clamp resistor.

Motor: two nodes, winding and case, then the room.

    c_winding * dTw/dt = p_winding - g_wc * (Tw - Tc)
    c_case    * dTc/dt = p_case + g_wc * (Tw - Tc) - g_ca * (Tc - T_ambient)

The winding is heated by copper loss, the case by drive loss and gearbox loss. Power is held
constant over a step and the equations are then solved exactly (matrix exponential, by
eigenvalues), so any step length is stable: the short ones inside a punch and the long ones
of a rest.

All four constants are assumed. Makers give overload times and a rated torque rather than
thermal data, and these two are enough to fit them to:

  1. How long the peak torque may be held at standstill until the winding is at its limit.
     That is over before the case has warmed, so it gives c_winding. Work with the copper loss
     as it rises with temperature (physics/motor.py): taken as fixed the time comes out longer.
  2. Where the winding settles at the rated torque held for ever. The rise over the copper loss
     at that temperature is the resistance from winding to room, 1 / g_wc + 1 / g_ca. How it
     divides over the two neither of these says. About equal parts is a fair guess.

  c_case is the mass of the motor times the heat capacity of its metals, with some of what it is
  bolted to. It sets how fast the case warms (time constant c_case / g_ca). g_ca is that of the
  mount: a motor on plastic has a small part of what it has on a plate of metal.

What such a fit leaves out, for whoever has bench data:
  - Drive and gearbox loss into the case raise both temperatures, and with them the copper loss.
  - Two nodes cannot meet an overload time at standstill and a longer one for a turning motor.
    Fitted to the first, a turning joint heats faster here than it should.
  - c_winding fitted like that is less than all the copper of a motor holds. It stands for the
    hottest part of the winding at standstill.

Clamp resistor: one node, c_th * dT/dt = p - g_th * (T - T_ambient), solved exactly per step.
  g_th from the rise at the surface that a resistor run at its rating may have (200 K is usual
  for a metal-clad one), c_th from its weight. Both assumed.
  over_rating is true while the average power over the last clamp.avg_window seconds is above
  clamp.p_rating. The average divides by the whole window from the start, so a short burst
  right after a reset does not trip it.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .params import JOINTS, Params


def _check(dt: float, *powers: float) -> None:
    if not (dt >= 0.0 and math.isfinite(dt)):
        raise ValueError(f"thermal step: dt must be zero or more and finite, got {dt!r}")
    for x in powers:
        if not math.isfinite(x):
            raise ValueError(f"thermal step: power must be finite, got {x!r}")


class MotorThermal:
    """Winding and case temperature of one motor, degC."""

    def __init__(self, p: Params, joint: str):
        if joint not in JOINTS:
            raise ValueError(f"unknown joint {joint!r}, expected one of {JOINTS}")
        self.joint = joint
        self.c_winding = float(p[f"thermal.{joint}.c_winding"])
        self.c_case = float(p[f"thermal.{joint}.c_case"])
        self.g_wc = float(p[f"thermal.{joint}.g_wc"])
        self.g_ca = float(p[f"thermal.{joint}.g_ca"])
        self.t_ambient = float(p["environment.t_ambient"])
        for name in ("c_winding", "c_case", "g_wc", "g_ca"):
            v = getattr(self, name)
            if not (v > 0.0 and math.isfinite(v)):
                raise ValueError(f"thermal.{joint}.{name} must be above zero, got {v!r}")
        # State x = (Tw - Ta, Tc - Ta), input u = (p_winding, p_case): dx/dt = A x + B u
        self._a = np.array([
            [-self.g_wc / self.c_winding, self.g_wc / self.c_winding],
            [self.g_wc / self.c_case, -(self.g_wc + self.g_ca) / self.c_case],
        ])
        self._b = np.array([[1.0 / self.c_winding, 0.0], [0.0, 1.0 / self.c_case]])
        k, v = np.linalg.eig(self._a)
        self._eig = (k.real, v.real, np.linalg.inv(v.real))
        self._cache: dict[float, tuple] = {}
        self.t_winding = self.t_ambient
        self.t_case = self.t_ambient
        self.e_in = 0.0         # J put in since the last reset
        self.e_ambient = 0.0    # J given to the room since the last reset
        self._e_start = 0.0

    # -- exact step ------------------------------------------------------------------------
    def _coeffs(self, dt: float) -> tuple:
        """Coefficients for a step of dt: x1 = E x0 + F u, and the integral of (Tc - Ta) dt.

        A has two real negative eigenvalues k (it is a passive RC network), A = V diag(k) V^-1.
          E = exp(A dt)                      = I + V diag(expm1(k dt)) V^-1
          H = integral of exp(A s) ds        = V diag(expm1(k dt) / k) V^-1
          F = H B
          integral of x dt = H x0 + G u,  G  = V diag((expm1(k dt) / k - dt) / k) V^-1 B
        expm1 keeps this accurate for very short and very long steps alike. Cached per dt,
        since a run uses one or two step lengths.
        """
        c = self._cache.get(dt)
        if c is None:
            k, v, vi = self._eig
            d1 = np.expm1(k * dt)
            d2 = d1 / k
            d3 = (d2 - dt) / k
            e = np.eye(2) + (v * d1) @ vi
            h = (v * d2) @ vi
            f = h @ self._b
            g = (v * d3) @ vi @ self._b
            c = (float(e[0, 0]), float(e[0, 1]), float(e[1, 0]), float(e[1, 1]),
                 float(f[0, 0]), float(f[0, 1]), float(f[1, 0]), float(f[1, 1]),
                 float(h[1, 0]), float(h[1, 1]), float(g[1, 0]), float(g[1, 1]))
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[dt] = c
        return c

    def step(self, p_winding: float, p_case: float, dt: float) -> tuple[float, float]:
        """Advance by dt with these powers (W) held constant. Returns winding, case in degC."""
        _check(dt, p_winding, p_case)
        if dt == 0.0:
            return self.t_winding, self.t_case
        e00, e01, e10, e11, f00, f01, f10, f11, h10, h11, g10, g11 = self._coeffs(dt)
        xw = self.t_winding - self.t_ambient
        xc = self.t_case - self.t_ambient
        self.e_ambient += self.g_ca * (h10 * xw + h11 * xc + g10 * p_winding + g11 * p_case)
        self.e_in += (p_winding + p_case) * dt
        self.t_winding = self.t_ambient + e00 * xw + e01 * xc + f00 * p_winding + f01 * p_case
        self.t_case = self.t_ambient + e10 * xw + e11 * xc + f10 * p_winding + f11 * p_case
        return self.t_winding, self.t_case

    @property
    def e_stored(self) -> float:
        """J held in the motor above its state at the last reset."""
        return self._heat() - self._e_start

    def _heat(self) -> float:
        return (self.c_winding * (self.t_winding - self.t_ambient)
                + self.c_case * (self.t_case - self.t_ambient))

    def steady_state(self, p_winding: float, p_case: float = 0.0) -> tuple[float, float]:
        """Temperatures these constant powers would settle at: winding, case in degC."""
        t_case = self.t_ambient + (p_winding + p_case) / self.g_ca
        return t_case + p_winding / self.g_wc, t_case

    def reset(self, t: float | None = None) -> None:
        """Both nodes to t degC, or to ambient. Clears the energy counters."""
        t = self.t_ambient if t is None else float(t)
        if not math.isfinite(t):
            raise ValueError(f"thermal reset: temperature must be finite, got {t!r}")
        self.t_winding = t
        self.t_case = t
        self.e_in = 0.0
        self.e_ambient = 0.0
        self._e_start = self._heat()


class ResistorThermal:
    """The regen clamp resistor: one temperature and its average power against the rating."""

    _BINS = 2000    # the averaging window is kept as at most about this many pieces

    def __init__(self, p: Params):
        self.c_th = float(p["clamp.c_th"])
        self.g_th = float(p["clamp.g_th"])
        self.p_rating = float(p["clamp.p_rating"])
        self.window = float(p["clamp.avg_window"])
        self.t_ambient = float(p["environment.t_ambient"])
        for key, v in (("clamp.c_th", self.c_th), ("clamp.g_th", self.g_th),
                       ("clamp.avg_window", self.window)):
            if not (v > 0.0 and math.isfinite(v)):
                raise ValueError(f"{key} must be above zero, got {v!r}")
        self._decay: dict[float, float] = {}
        self._hist: deque[list[float]] = deque()   # [seconds, joules], oldest first
        self.reset()

    def step(self, p: float, dt: float) -> float:
        """Advance by dt with p watts in the resistor. Returns its temperature in degC."""
        _check(dt, p)
        if dt == 0.0:
            return self.t
        k = self._decay.get(dt)
        if k is None:
            if len(self._decay) > 64:
                self._decay.clear()
            k = self._decay[dt] = math.exp(-self.g_th * dt / self.c_th)
        x0 = self.t - self.t_ambient
        x_ss = p / self.g_th
        x1 = x_ss + (x0 - x_ss) * k
        # heat to the room over the step, exact: g * integral of x dt
        self.e_ambient += p * dt - self.c_th * (x1 - x0)
        self.e_in += p * dt
        self.t = self.t_ambient + x1
        self._average(p, dt)
        return self.t

    def _average(self, p: float, dt: float) -> None:
        hist = self._hist
        if hist and hist[-1][0] + dt <= self.window / self._BINS:
            hist[-1][0] += dt
            hist[-1][1] += p * dt
        else:
            hist.append([dt, p * dt])
        self._span += dt
        self._energy += p * dt
        while self._span > self.window and hist:
            extra = self._span - self.window
            first = hist[0]
            if first[0] <= extra:
                self._span -= first[0]
                self._energy -= first[1]
                hist.popleft()
            else:       # cut part of the oldest piece, taking its power as even
                cut = first[1] * extra / first[0]
                first[0] -= extra
                first[1] -= cut
                self._span -= extra
                self._energy -= cut
        if len(hist) == 1:      # shed rounding drift whenever the window is one piece
            self._span, self._energy = hist[0][0], hist[0][1]
        self.p_avg = self._energy / self.window
        self.over_rating = self.p_avg > self.p_rating

    @property
    def e_stored(self) -> float:
        """J held in the resistor above its state at the last reset."""
        return self.c_th * (self.t - self._t_start)

    def reset(self, t: float | None = None) -> None:
        """Temperature to t degC, or to ambient. Clears the average and the energy counters."""
        t = self.t_ambient if t is None else float(t)
        if not math.isfinite(t):
            raise ValueError(f"thermal reset: temperature must be finite, got {t!r}")
        self.t = t
        self._t_start = t
        self._hist.clear()
        self._span = 0.0
        self._energy = 0.0
        self.p_avg = 0.0
        self.over_rating = False
        self.e_in = 0.0
        self.e_ambient = 0.0
