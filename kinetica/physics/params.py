"""Parameters of the simulation: one file of physical inputs with units and source tags.

    p = Params.load()                 # kinetica/config/arm.toml
    p["motor.pitch.kt"]               # N.m/A
    p.set("fist_plain.mass", 0.4)     # checked, raises ValueError naming the key
    p.apply_preset("real_supply")     # kinetica/config/presets.toml

Keys are "<group>.<name>". Groups with a "default" table in the file (motor, gearbox,
thermal) are copied to the four joints, so their keys are "motor.<joint>.<name>".
All values are SI. Angles are rad. The app converts to degrees and mm for display.
"""

from __future__ import annotations

import copy
import math
import tomllib
from pathlib import Path

JOINTS = ("pitch", "abduction", "rotation", "elbow")
SOURCES = ("spec", "manual", "supplier", "cad", "assumed")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
DEFAULT_PATH = CONFIG_DIR / "arm.toml"
PRESETS_PATH = CONFIG_DIR / "presets.toml"

_ENTRY_FIELDS = {"v", "u", "s", "n", "l", "min", "max", "low", "high", "choices"}


def _is_entry(x) -> bool:
    return isinstance(x, dict) and "v" in x


def _label(name: str) -> str:
    text = name.replace("_", " ")
    return text[:1].upper() + text[1:]


def _make_entry(key: str, group: str, raw: dict) -> dict:
    extra = set(raw) - _ENTRY_FIELDS
    if extra:
        raise ValueError(f"{key}: unknown fields {sorted(extra)} in the parameter file")
    v = raw["v"]
    if isinstance(v, bool):
        kind = "bool"
    elif isinstance(v, str):
        kind = "choice"
        if not raw.get("choices"):
            raise ValueError(f"{key}: a text value needs a choices list")
    elif isinstance(v, (int, float)):
        kind = "number"
        v = float(v)
    else:
        raise ValueError(f"{key}: unsupported value {v!r}")
    if "u" not in raw or "s" not in raw:
        raise ValueError(f"{key}: every entry needs a unit (u) and a source (s)")
    if raw["s"] not in SOURCES:
        raise ValueError(f"{key}: source {raw['s']!r} is not one of {SOURCES}")
    lo, hi, low, high = raw.get("min"), raw.get("max"), raw.get("low"), raw.get("high")
    if (low is None) != (high is None) or low is not None and not (kind == "number" and low <= v <= high):
        raise ValueError(f"{key}: low and high go together and have the value between them")
    return {
        "key": key,
        "group": group,
        "label": raw.get("l") or _label(key.rsplit(".", 1)[1]),
        "value": v,
        "default": v,
        "unit": raw["u"],
        "source": raw["s"],
        "note": raw.get("n", ""),
        "min": None if lo is None else float(lo),
        "max": None if hi is None else float(hi),
        "low": None if low is None else float(low),
        "high": None if high is None else float(high),
        "choices": list(raw["choices"]) if kind == "choice" else None,
        "type": kind,
    }


def _problem(e: dict, value) -> str | None:
    """Why value is not acceptable for entry e, or None. Does not change anything."""
    key, kind = e["key"], e["type"]
    if kind == "bool":
        if not isinstance(value, bool):
            return f"{key} must be true or false, got {value!r}"
        return None
    if kind == "choice":
        if not isinstance(value, str) or value not in e["choices"]:
            return f"{key} must be one of {e['choices']}, got {value!r}"
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{key} must be a number, got {value!r}"
    if not math.isfinite(value):
        return f"{key} must be a finite number, got {value!r}"
    unit = f" {e['unit']}" if e["unit"] else ""
    if e["min"] is not None and value < e["min"]:
        return f"{key} = {value:g}{unit} is below its minimum {e['min']:g}{unit}"
    if e["max"] is not None and value > e["max"]:
        return f"{key} = {value:g}{unit} is above its maximum {e['max']:g}{unit}"
    return None


class Params:
    def __init__(self, entries: dict[str, dict], path: Path | None = None):
        self._entries = entries
        self.path = path

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str | None = None) -> "Params":
        src = Path(path) if path else DEFAULT_PATH
        with open(src, "rb") as f:
            data = tomllib.load(f)
        entries: dict[str, dict] = {}

        def add_table(group: str, table: dict) -> None:
            for name, raw in table.items():
                if not _is_entry(raw):
                    raise ValueError(f"{group}.{name}: expected an entry with a value (v)")
                key = f"{group}.{name}"
                entries[key] = _make_entry(key, group, raw)

        for top, table in data.items():
            if not isinstance(table, dict):
                raise ValueError(f"{top}: expected a table")
            subtables = {k: v for k, v in table.items() if isinstance(v, dict) and not _is_entry(v)}
            if not subtables:
                add_table(top, table)
                continue
            if len(subtables) != len(table):
                raise ValueError(f"{top}: mixes entries and tables")
            template = subtables.get("default")
            unknown = set(subtables) - set(JOINTS) - {"default"}
            if unknown:
                raise ValueError(f"{top}: unknown joints {sorted(unknown)}")
            for j in JOINTS:
                merged = dict(template or {})
                merged.update(subtables.get(j, {}))
                if not merged:
                    raise ValueError(f"{top}.{j}: no entries and no {top}.default table")
                add_table(f"{top}.{j}", merged)
        p = cls(entries, src)
        p.validate()
        return p

    @staticmethod
    def presets(path: str | None = None) -> dict[str, dict]:
        """Named presets: {name: {"label", "note", "set": {key: value}}} with joint wildcards expanded."""
        with open(Path(path) if path else PRESETS_PATH, "rb") as f:
            data = tomllib.load(f)
        out = {}
        for name, body in data.items():
            values: dict[str, object] = {}
            for key, value in body.get("set", {}).items():
                if "*" in key:
                    for j in JOINTS:
                        values[key.replace("*", j)] = value
                else:
                    values[key] = value
            out[name] = {"label": body.get("label", _label(name)), "note": body.get("note", ""), "set": values}
        return out

    # ------------------------------------------------------------------ reading
    def __getitem__(self, key: str):
        try:
            return self._entries[key]["value"]
        except KeyError:
            raise KeyError(f"unknown parameter {key!r}") from None

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def keys(self) -> list[str]:
        return list(self._entries)

    def span(self, key: str) -> tuple[float, float] | None:
        """How far off the default may plausibly be: (low, high) of an entry that says so, or None."""
        e = self._entries[key]
        return None if e["low"] is None else (e["low"], e["high"])

    def bounds(self, key: str) -> tuple[float | None, float | None]:
        """The least and the most this entry may be set to, None where the file names none."""
        e = self._entries[key]
        return e["min"], e["max"]

    def group(self, group: str) -> dict[str, object]:
        """Values of one group by short name: p.group("motor.pitch")["kt"]."""
        out = {k.rsplit(".", 1)[1]: e["value"] for k, e in self._entries.items() if e["group"] == group}
        if not out:
            raise KeyError(f"unknown parameter group {group!r}")
        return out

    def entries(self) -> list[dict]:
        return [dict(e) for e in self._entries.values()]

    def changed(self) -> dict[str, object]:
        return {k: e["value"] for k, e in self._entries.items() if e["value"] != e["default"]}

    def to_dict(self) -> dict[str, object]:
        return {k: e["value"] for k, e in self._entries.items()}

    def copy(self) -> "Params":
        return Params(copy.deepcopy(self._entries), self.path)

    # ------------------------------------------------------------------ writing
    def _checked(self, key: str, value):
        e = self._entries.get(key)
        if e is None:
            raise ValueError(f"unknown parameter {key}")
        why = _problem(e, value)
        if why:
            raise ValueError(why)
        return float(value) if e["type"] == "number" else value

    def set(self, key: str, value) -> None:
        self._entries[key]["value"] = self._checked(key, value)

    def apply(self, overrides: dict[str, object]) -> None:
        """Set several values. Nothing changes if any of them is refused."""
        checked = {k: self._checked(k, v) for k, v in overrides.items()}
        for k, v in checked.items():
            self._entries[k]["value"] = v

    def apply_preset(self, name: str) -> None:
        presets = self.presets()
        if name not in presets:
            raise ValueError(f"unknown preset {name}. Known: {', '.join(presets)}")
        self.apply(presets[name]["set"])

    def reset(self, key: str | None = None) -> None:
        """Back to the file's default: one key, or everything."""
        if key is None:
            for e in self._entries.values():
                e["value"] = e["default"]
            return
        if key not in self._entries:
            raise ValueError(f"unknown parameter {key}")
        self._entries[key]["value"] = self._entries[key]["default"]

    # ------------------------------------------------------------------ checking
    def validate(self) -> None:
        """Check every value and the relations between them. Raises ValueError listing every bad key."""
        bad = [why for e in self._entries.values() if (why := _problem(e, e["value"]))]
        ok = {k for k, e in self._entries.items() if not _problem(e, e["value"])}

        def below(a: str, b: str, strict: bool = True) -> None:
            if a in ok and b in ok:
                va, vb = self._entries[a]["value"], self._entries[b]["value"]
                if va > vb or (strict and va == vb):
                    bad.append(f"{a} = {va:g} must be {'below' if strict else 'no more than'} {b} = {vb:g}")

        below("sim.dt", "sim.t_max")
        below("clamp.v_off", "clamp.v_on")
        below("clamp.v_off_offset", "clamp.v_on_offset")
        below("supply.i_rated", "supply.i_peak", strict=False)
        below("control.t_warn", "control.t_hold", strict=False)
        for j in JOINTS:
            below(f"limits.{j}.q_min", f"limits.{j}.q_max")
            below(f"motor.{j}.v_under", f"motor.{j}.v_over")
            below(f"motor.{j}.torque_rated", f"motor.{j}.torque_peak", strict=False)
            below(f"motor.{j}.i_peak_at_rated", f"motor.{j}.i_peak_at_peak", strict=False)
            below(f"motor.{j}.t_warn", f"motor.{j}.t_fault", strict=False)
        if bad:
            raise ValueError("bad parameters: " + "; ".join(bad))
