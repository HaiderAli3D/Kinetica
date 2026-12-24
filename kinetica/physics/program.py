"""Punch programs: a start pose, then phases that say what each joint does.

Before the first phase starts, every joint holds its start pose angle with the
default hold gains. When a phase starts, the joints it names switch to its
actions and every other joint keeps the action it had.

Phase start conditions (the "start" dict)
  {"type": "time", "t": s}                              at time t from the start of the run
  {"type": "angle", "joint": j, "value": rad, "dir": d}  when joint j passes value moving in direction d (+1 or -1)
  {"type": "contact"}                                   when the fist touches the target
  {"type": "after", "phase": name, "delay": s}          delay seconds after the named phase started
  {"type": "any", "of": [start, ...]}                   when the first of the listed conditions is met

"any" is what lets one brake phase serve both a hit (contact) and a miss (a
joint passing an angle). Each phase starts once.

Angles are radians, torques N.m, times seconds.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Iterable, Sequence

from .params import JOINTS, Params
from .target import TargetSpec

MODES = ("hold", "pos", "torque", "brake", "limp")
START_TYPES = ("time", "angle", "contact", "after", "any")
PUNCH_DIR = Path(__file__).resolve().parent.parent / "config" / "punches"


_START_KEYS = {
    "time": {"type", "t"},
    "angle": {"type", "joint", "value", "dir"},
    "contact": {"type"},
    "after": {"type", "phase", "delay"},
    "any": {"type", "of"},
}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@dataclass
class JointAction:
    mode: str = "hold"      # "hold" (at the angle when the phase starts), "pos", "torque", "brake", "limp"
    value: float = 0.0      # rad for pos, N.m for torque (signed). Not used by hold, brake and limp
    kp: float = 3000.0      # N.m/rad
    kd: float = 30.0        # N.m.s/rad

    def to_json(self) -> dict:
        return {"mode": self.mode, "value": self.value, "kp": self.kp, "kd": self.kd}

    @classmethod
    def from_json(cls, d: dict) -> "JointAction":
        if not isinstance(d, dict):
            raise ValueError("a joint action is a JSON object")
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown joint action field: {', '.join(unknown)}")
        return cls(**d)


@dataclass
class Phase:
    name: str
    start: dict
    actions: dict[str, JointAction] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"name": self.name, "start": json.loads(json.dumps(self.start)),
                "actions": {j: a.to_json() for j, a in self.actions.items()}}

    @classmethod
    def from_json(cls, d: dict) -> "Phase":
        if not isinstance(d, dict):
            raise ValueError("a phase is a JSON object")
        unknown = sorted(set(d) - {"name", "start", "actions"})
        if unknown:
            raise ValueError(f"unknown phase field: {', '.join(unknown)}")
        if "name" not in d or "start" not in d:
            raise ValueError("a phase needs a name and a start condition")
        actions = d.get("actions") or {}
        if not isinstance(actions, dict):
            raise ValueError(f"phase '{d['name']}': actions must be an object keyed by joint name")
        return cls(name=d["name"], start=json.loads(json.dumps(d["start"])),
                   actions={j: JointAction.from_json(a) for j, a in actions.items()})


@dataclass
class PunchProgram:
    name: str
    start_pose: list[float]
    phases: list[Phase] = field(default_factory=list)
    end_pose: list[float] | None = None
    target: str | None = None         # name of the default target preset in targets.json
    t_max: float = 0.6
    notes: str = ""
    # Where this punch expects its target: "pos" is the fist centre at first
    # touch and "normal" the face normal pointing at the arm. None: use the
    # target's own position.
    target_pose: dict | None = None

    # ------------------------------------------------------------ json
    def to_json(self) -> dict:
        return {
            "name": self.name,
            "notes": self.notes,
            "start_pose": [float(v) for v in self.start_pose],
            "end_pose": None if self.end_pose is None else [float(v) for v in self.end_pose],
            "target": self.target,
            "target_pose": None if self.target_pose is None else {
                "pos": [float(v) for v in self.target_pose["pos"]],
                "normal": [float(v) for v in self.target_pose["normal"]],
            },
            "t_max": self.t_max,
            "phases": [ph.to_json() for ph in self.phases],
        }

    @classmethod
    def from_json(cls, d: dict) -> "PunchProgram":
        if not isinstance(d, dict):
            raise ValueError("a punch program is a JSON object")
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown punch program field: {', '.join(unknown)}")
        for key in ("name", "start_pose"):
            if key not in d:
                raise ValueError(f"a punch program needs '{key}'")
        phases = d.get("phases") or []
        if not isinstance(phases, list):
            raise ValueError("phases must be a list")
        tp = d.get("target_pose")
        if tp is not None:
            if not isinstance(tp, dict) or set(tp) != {"pos", "normal"}:
                raise ValueError("target_pose needs exactly 'pos' and 'normal'")
            tp = {"pos": list(tp["pos"]), "normal": list(tp["normal"])}
        end = d.get("end_pose")
        return cls(
            name=d["name"],
            start_pose=list(d["start_pose"]),
            phases=[Phase.from_json(ph) for ph in phases],
            end_pose=None if end is None else list(end),
            target=d.get("target"),
            t_max=d.get("t_max", 0.6),
            notes=d.get("notes", ""),
            target_pose=tp,
        )

    def copy(self) -> "PunchProgram":
        return PunchProgram.from_json(self.to_json())

    def save(self, folder: str | Path) -> Path:
        """Write this program as <folder>/<name>.json and return the path."""
        if not isinstance(self.name, str) or not self.name or any(c in self.name for c in '/\\:*?"<>|') or self.name.startswith("."):
            raise ValueError("a punch program name must be a plain file name")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.name}.json"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_json(), f, indent=2)
            f.write("\n")
        return path

    # ------------------------------------------------------------ helpers
    def phase(self, name: str) -> Phase:
        for ph in self.phases:
            if ph.name == name:
                return ph
        raise KeyError(name)

    def place(self, target: TargetSpec, fist_radius: float = 0.0) -> TargetSpec:
        """The target moved to where this punch expects it.

        target_pose gives the fist centre at first touch, so the face centre is
        set back from it by fist_radius. Use the same fist_radius here and in
        target.fist_depth and contact then starts at the same arm pose whatever
        the radius. With no target_pose the target is returned unchanged.
        """
        if self.target_pose is None or target.kind == "none":
            return target
        n = self.target_pose["normal"]
        length = math.sqrt(sum(float(v) ** 2 for v in n))
        pos = [float(c) - float(v) / length * fist_radius for c, v in zip(self.target_pose["pos"], n)]
        return target.placed(pos, n)

    # ------------------------------------------------------------ checks
    def validate(self, p: Params, targets: Iterable[str] | None = None) -> list[str]:
        """Problems with this program as plain sentences. Empty when it can run.

        p supplies the joint ranges (limits.<joint>.q_min and q_max) and the largest
        gains a motor takes (the bounds of control.hold_kp and hold_kd). Pass the
        known target names in targets to also check the target reference.
        """
        out: list[str] = []
        lo = {j: p[f"limits.{j}.q_min"] for j in JOINTS}
        hi = {j: p[f"limits.{j}.q_max"] for j in JOINTS}
        kp_max, kd_max = p.bounds("control.hold_kp")[1], p.bounds("control.hold_kd")[1]
        tol = 1e-9

        def in_range(j, v):
            return lo[j] - tol <= v <= hi[j] + tol

        def deg(v):
            return f"{math.degrees(v):.1f} deg"

        def check_pose(label, pose):
            if not isinstance(pose, (list, tuple)) or len(pose) != len(JOINTS) or not all(_num(v) for v in pose):
                out.append(f"{label} must be {len(JOINTS)} finite angles: {', '.join(JOINTS)}")
                return
            for j, v in zip(JOINTS, pose):
                if not in_range(j, v):
                    out.append(f"{label}: {j} at {deg(v)} is outside its range {deg(lo[j])} to {deg(hi[j])}")

        if not isinstance(self.name, str) or not self.name.strip():
            out.append("the program needs a name")
        check_pose("start pose", self.start_pose)
        if self.end_pose is not None:
            check_pose("end pose", self.end_pose)
        if not _num(self.t_max) or self.t_max <= 0:
            out.append("t_max must be above 0 s")
        if targets is not None and self.target is not None and self.target not in set(targets):
            out.append(f"target '{self.target}' is not a known target")
        if self.target_pose is not None:
            tp = self.target_pose
            ok = isinstance(tp, dict) and all(
                isinstance(tp.get(k), (list, tuple)) and len(tp[k]) == 3 and all(_num(v) for v in tp[k])
                for k in ("pos", "normal"))
            if not ok:
                out.append("target_pose needs 'pos' and 'normal', each 3 finite numbers")
            elif math.sqrt(sum(v * v for v in tp["normal"])) < 1e-9:
                out.append("target_pose normal cannot be zero")

        names = [ph.name for ph in self.phases]
        seen = set()
        for n in names:
            if not isinstance(n, str) or not n.strip():
                out.append("every phase needs a name")
            elif n in seen:
                out.append(f"phase name '{n}' is used more than once")
            seen.add(n)

        def check_start(where, s, own):
            if not isinstance(s, dict) or s.get("type") not in START_TYPES:
                kind = s.get("type") if isinstance(s, dict) else s
                out.append(f"{where}: start type '{kind}' is not one of {', '.join(START_TYPES)}")
                return
            kind = s["type"]
            extra = sorted(set(s) - _START_KEYS[kind])
            if extra:
                out.append(f"{where}: start has unknown field {', '.join(extra)}")
            if kind == "time":
                if not _num(s.get("t")) or s["t"] < 0:
                    out.append(f"{where}: start time must be 0 s or more")
            elif kind == "angle":
                j = s.get("joint")
                if j not in JOINTS:
                    out.append(f"{where}: start refers to unknown joint '{j}'")
                elif not _num(s.get("value")):
                    out.append(f"{where}: start angle must be a finite number")
                if s.get("dir") not in (1, -1):
                    out.append(f"{where}: start dir must be +1 or -1")
            elif kind == "after":
                ref = s.get("phase")
                if ref not in names:
                    out.append(f"{where}: start refers to missing phase '{ref}'")
                elif ref == own:
                    out.append(f"{where}: a phase cannot start after itself")
                if not _num(s.get("delay")) or s["delay"] < 0:
                    out.append(f"{where}: start delay must be 0 s or more")
            elif kind == "any":
                of = s.get("of")
                if not isinstance(of, list) or not of:
                    out.append(f"{where}: start 'any' needs a list 'of' with at least one condition")
                else:
                    for sub in of:
                        check_start(where, sub, own)

        for ph in self.phases:
            where = f"phase '{ph.name}'"
            check_start(where, ph.start, ph.name)
            for j, a in ph.actions.items():
                if j not in JOINTS:
                    out.append(f"{where}: unknown joint '{j}'")
                    continue
                if a.mode not in MODES:
                    out.append(f"{where}, {j}: mode '{a.mode}' is not one of {', '.join(MODES)}")
                    continue
                if not _num(a.value):
                    out.append(f"{where}, {j}: value must be a finite number")
                elif a.mode == "pos" and not in_range(j, a.value):
                    out.append(f"{where}, {j}: position {deg(a.value)} is outside its range {deg(lo[j])} to {deg(hi[j])}")
                if not _num(a.kp) or not 0 <= a.kp <= kp_max:
                    out.append(f"{where}, {j}: kp must be 0 to {kp_max:.0f} N.m/rad")
                if not _num(a.kd) or not 0 <= a.kd <= kd_max:
                    out.append(f"{where}, {j}: kd must be 0 to {kd_max:.0f} N.m.s/rad")

        # phases that wait on each other in a circle would never start
        after = {}
        for ph in self.phases:
            refs = set()

            def collect(s):
                if isinstance(s, dict):
                    if s.get("type") == "after" and s.get("phase") in names:
                        refs.add(s["phase"])
                    elif s.get("type") == "any" and isinstance(s.get("of"), list):
                        if all(isinstance(x, dict) and x.get("type") in ("after", "any") for x in s["of"]):
                            for x in s["of"]:
                                collect(x)
            collect(ph.start)
            after[ph.name] = refs
        for start in names:
            stack, visited = list(after.get(start, ())), set()
            while stack:
                n = stack.pop()
                if n == start:
                    out.append(f"phase '{start}': its start waits on itself through other phases")
                    break
                if n not in visited:
                    visited.add(n)
                    stack.extend(after.get(n, ()))
        return list(dict.fromkeys(out))


def list_programs(folder: str | Path | None = None) -> list[str]:
    """Names of the punch programs in a folder (default: the shipped presets), sorted."""
    folder = Path(folder) if folder is not None else PUNCH_DIR
    return sorted(f.stem for f in folder.glob("*.json"))


def load_program(name: str, folder: str | Path | None = None) -> PunchProgram:
    """Load one punch program by name from a folder (default: the shipped presets)."""
    folder = Path(folder) if folder is not None else PUNCH_DIR
    if not isinstance(name, str) or not name or any(c in name for c in '/\\:') or name.startswith("."):
        raise ValueError(f"'{name}' is not a punch program name")
    path = folder / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"no punch program named '{name}'")
    with open(path, encoding="utf-8") as f:
        try:
            return PunchProgram.from_json(json.load(f))
        except (TypeError, ValueError, KeyError) as e:
            raise ValueError(f"{path.name}: {e}") from None


def load_programs(folder: str | Path | None = None) -> dict[str, PunchProgram]:
    return {n: load_program(n, folder) for n in list_programs(folder)}
