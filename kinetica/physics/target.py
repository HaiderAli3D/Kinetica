"""Targets: what the fist hits.

A target is a flat padded face. Its position is the face centre and its normal
is a unit vector pointing from the face at the arm. Depth is how far the fist
has sunk past the face along the normal, in metres.

Kinds
  none           nothing to hit (shadow boxing and misses)
  pad            padded face on a rigid backing
  bag            the same face on a hanging body that can swing
  legacy_spring  a linear spring, for comparing with an older planar model only.
                 The runner solves k so the fist stops in stop_distance.

Everything here is SI: m, kg, N, s.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

KINDS = ("none", "pad", "bag", "legacy_spring")
TARGETS_FILE = Path(__file__).resolve().parent.parent / "config" / "targets.json"


@dataclass
class TargetSpec:
    kind: str = "none"
    pos: tuple[float, float, float] = (0.0, 0.5, 0.0)       # face centre, m
    normal: tuple[float, float, float] = (0.0, 0.0, -1.0)   # unit normal pointing at the arm
    half_size: float = 0.15            # square face half width, m (bag: its radius)
    k: float = 0.0                     # stiffness, N/m^n_exp
    n_exp: float = 1.5                 # force exponent on depth
    damping: float = 0.0               # s/m, F = k d^n (1 + damping * d_dot)
    thickness: float = 0.1             # m, face to back
    friction: float | None = None      # glove on pad, None: pad.friction of the parameters (none at all for a legacy spring)
    bag_mass: float = 30.0             # kg, kind "bag" only
    bag_length: float = 1.0            # m from the pivot to the bag, kind "bag" only
    stop_distance: float | None = None  # m, kind "legacy_spring" only
    name: str = ""
    notes: str = ""

    def __post_init__(self):
        self.pos = tuple(float(v) for v in self.pos)
        self.normal = tuple(float(v) for v in self.normal)

    # ------------------------------------------------------------ json
    def to_json(self) -> dict:
        d = asdict(self)
        d["pos"] = list(self.pos)
        d["normal"] = list(self.normal)
        return d

    @classmethod
    def from_json(cls, d: dict) -> "TargetSpec":
        if not isinstance(d, dict):
            raise ValueError("a target is a JSON object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown target field: {', '.join(unknown)}")
        t = cls(**d)
        problems = t.validate()
        if problems:
            raise ValueError("target " + (t.name or "(unnamed)") + ": " + "; ".join(problems))
        return t

    # ------------------------------------------------------------ sums
    def stop_depth(self, force: float, speed: float, share: float = 1.0) -> float:
        """m: about how deep a fist goes that arrives at speed (m/s, along the normal) and peaks at force (N), with
        nothing pushing it on. Near that of the full arm on a firm pad, short of it on a soft one.
        share: how much of the fist is over the face, less than 1 near its edge, where it sinks in deeper."""
        if not (share * self.k > 0.0 and force > 0.0 and speed > 0.0):
            return 0.0
        lo, hi, x = 0.05, 30.0, 0.0                          # kg, the mass that gives this peak at this speed
        for _ in range(18):
            m, x, v, top = math.sqrt(lo * hi), 0.0, speed, 0.0
            while v > 0.0 and x < 1.0:
                f = share * self.k * x ** self.n_exp * (1.0 + self.damping * v)
                top = max(top, f)
                v -= f / m * 5e-4
                x += max(v, 0.0) * 5e-4
            lo, hi = (m, hi) if top < force else (lo, m)
        return x

    # ------------------------------------------------------------ checks
    def validate(self) -> list[str]:
        """Problems with this target as plain sentences. Empty when it is usable."""
        out = []
        if self.kind not in KINDS:
            return [f"kind is '{self.kind}', it must be one of {', '.join(KINDS)}"]
        for label, v in (("pos", self.pos), ("normal", self.normal)):
            if len(v) != 3 or not all(math.isfinite(x) for x in v):
                out.append(f"{label} must be 3 finite numbers")
        if out:
            return out
        length = math.sqrt(sum(x * x for x in self.normal))
        if abs(length - 1.0) > 1e-3:
            out.append(f"normal must be a unit vector, its length is {length:.4f}")
        for label in ("half_size", "k", "n_exp", "damping", "bag_mass", "bag_length", "thickness", "friction"):
            v = getattr(self, label)
            if not (v is None and label == "friction") and not math.isfinite(v):
                out.append(f"{label} must be a finite number")
        if out or self.kind == "none":
            return out
        if self.half_size <= 0:
            out.append("half_size must be above 0 m")
        if self.k < 0:
            out.append("k must not be negative")
        if self.n_exp < 1:
            out.append("n_exp must be 1 or more")
        if self.damping < 0:
            out.append("damping must not be negative")
        if self.thickness <= 0:
            out.append("thickness must be above 0 m")
        if self.friction is not None and self.friction < 0:
            out.append("friction must not be negative")
        if self.kind == "pad" or self.kind == "bag":
            if self.k <= 0:
                out.append("k must be above 0 for a pad or bag")
        if self.kind == "bag":
            if self.bag_mass <= 0:
                out.append("bag_mass must be above 0 kg")
            if self.bag_length <= 0:
                out.append("bag_length must be above 0 m")
        if self.kind == "legacy_spring":
            if self.stop_distance is None or not math.isfinite(self.stop_distance) or self.stop_distance <= 0:
                out.append("stop_distance must be above 0 m for a legacy spring")
        return out

    # ------------------------------------------------------------ placement
    def placed(self, pos: Sequence[float], normal: Sequence[float]) -> "TargetSpec":
        """A copy of this target moved to a new face centre and facing direction.

        The normal is scaled to unit length.
        """
        n = np.asarray(normal, dtype=float)
        length = float(np.linalg.norm(n))
        if n.shape != (3,) or not math.isfinite(length) or length < 1e-9:
            raise ValueError("a target normal is 3 numbers and cannot be zero")
        return replace(self, pos=tuple(float(v) for v in pos), normal=tuple(float(v) for v in n / length))


def contact_force(t: TargetSpec, depth: float, depth_rate: float) -> float:
    """Force of the target on the fist along the target's normal, N. Never negative.

    F = k d^n (1 + damping * d_dot) for depth d above 0, and 0 otherwise.
    depth_rate is positive while the fist is sinking in.
    """
    if t.kind == "none" or depth <= 0.0 or t.k <= 0.0:
        return 0.0
    f = t.k * depth ** t.n_exp * (1.0 + t.damping * depth_rate)
    return f if f > 0.0 else 0.0


def fist_depth(t: TargetSpec, fist_pos: Sequence[float], fist_radius: float = 0.0,
               face_pos: Sequence[float] | None = None) -> float:
    """How far the fist has sunk past the target face, m. Negative while clear of it.

    The fist is a sphere of fist_radius about fist_pos (0 treats it as a point).
    face_pos overrides the face centre for a bag that has swung. A pad or bag
    only counts while some of the fist is over the face square and in front of
    its back; elsewhere the depth is reported as -inf (no contact). A legacy
    spring is an unbounded plane.
    """
    if t.kind == "none":
        return -math.inf
    n = np.asarray(t.normal, dtype=float)
    centre = np.asarray(t.pos if face_pos is None else face_pos, dtype=float)
    rel = np.asarray(fist_pos, dtype=float) - centre
    along = float(rel @ n)
    if t.kind != "legacy_spring":
        side = rel - along * n
        if float(np.max(np.abs(_face_axes(n) @ side))) >= t.half_size + fist_radius or along <= -t.thickness - fist_radius:
            return -math.inf
    return fist_radius - along


def _face_axes(n: np.ndarray) -> np.ndarray:
    """Two unit vectors spanning the face (rows), the first as level as it can be. Kept for the last few normals: aiming in flight
    asks for the same one some hundred times a second. Not to be written to."""
    return _axes_of(tuple(float(v) for v in n))


@lru_cache(maxsize=64)
def _axes_of(n: tuple) -> np.ndarray:
    n, up = np.array(n), np.array([0.0, 0.0, 1.0])
    a = np.cross(up, n)
    if np.linalg.norm(a) < 1e-6:                 # face is horizontal: use the robot's x
        a = np.array([1.0, 0.0, 0.0])
    a = a / np.linalg.norm(a)
    out = np.vstack([a, np.cross(n, a)])
    out.flags.writeable = False
    return out


def load_targets(path: str | Path | None = None) -> dict[str, TargetSpec]:
    """The named target presets from config/targets.json, in file order."""
    path = Path(path) if path is not None else TARGETS_FILE
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for name, d in raw.items():
        d = dict(d)
        d.setdefault("name", name)
        try:
            out[name] = TargetSpec.from_json(d)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{path.name}, target '{name}': {e}") from None
    return out
