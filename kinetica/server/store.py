"""What the app remembers between launches, under user/: params.json and session.json."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from ..physics.params import Params
from ..physics.recorder import _plain
from .errors import ApiError

FISTS = ("plain", "gauntlet")
UI_MAX = 64 * 1024        # bytes of window settings


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_plain(obj), f, indent=1, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def read_json(path: Path) -> tuple[dict, str | None]:
    """(contents, problem). A missing file is empty and no problem."""
    if not path.is_file():
        return {}, None
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict):
            return d, None
    except (OSError, ValueError):
        pass
    return {}, f"{path.name} could not be read and was ignored"


class ParamState:
    """The parameters in force: the file's defaults plus the user's changes."""

    def __init__(self, user: Path):
        self.file, self.lock = user / "params.json", threading.RLock()
        self.p, self.notices = Params.load(), []
        saved, why = read_json(self.file)
        if why:
            self.notices.append(why)
        for key, value in saved.items():
            if key not in self.p:                            # of an older or a newer Kinetica: there is nothing here that it would change
                continue
            trial = self.p.copy()
            try:
                trial.set(key, value)
                trial.validate()
                self.p = trial
            except (ValueError, TypeError):
                self.notices.append(f"{key} = {value!r} is no longer valid and was ignored")

    def payload(self) -> dict:
        entries, listed, fist = self.p.entries(), self.p["mass.source"] == "list", f"fist_{self.p['fist.fitted']}"
        for e in entries:                                # one of two tables gives the arm its masses, and one fist is on it
            g = e["group"]
            e["used"] = (not listed and (g == fist or g.startswith("body.")) if g.startswith(("body.", "fist_"))
                         else listed or e["key"] == "mass.source" if g == "mass" else True)
        return {"simulated": True, "entries": entries, "groups": list(dict.fromkeys(e["group"] for e in entries)),
                "changed": self.p.changed(), "presets": [{"name": n, "label": v["label"], "note": v["note"], "set": v["set"]}
                                                         for n, v in Params.presets().items()]}

    def trial(self, body: dict) -> Params:
        """The parameters after a change {reset, preset, set}, applied in that order. Raises ApiError naming the key."""
        unknown = sorted(set(body) - {"set", "preset", "reset"})
        if unknown:
            raise ApiError(400, f"unknown field: {', '.join(unknown)} (use set, preset, reset)")
        p = self.p.copy()
        reset, preset, values = body.get("reset"), body.get("preset"), body.get("set")
        if reset == "all":                               # the fist on the arm is what is fitted, not a setting to put right
            fist = p["fist.fitted"]
            p.reset()
            p.set("fist.fitted", fist)
        elif isinstance(reset, list):
            for k in reset:
                if not isinstance(k, str) or k not in p:
                    raise ApiError(400, f"unknown parameter {k}", key=k)
                p.reset(k)
        elif reset is not None:
            raise ApiError(400, 'reset is a list of parameter names or "all"')
        if preset is not None:
            try:
                p.apply_preset(preset)
            except (ValueError, TypeError) as e:
                raise ApiError(400, str(e)) from None
        if values is not None and not isinstance(values, dict):
            raise ApiError(400, "set is an object of parameter name to value")
        for k, v in (values or {}).items():
            if k not in p:
                raise ApiError(400, f"unknown parameter {k}", key=k)
            try:
                p.set(k, v)
            except (ValueError, TypeError) as e:
                raise ApiError(400, str(e), key=k) from None
        try:
            p.validate()
        except ValueError as e:
            key = max((k for k in p.keys() if k in str(e)), key=len, default=None)
            raise ApiError(400, str(e), key=key) from None
        return p

    def keep(self, p: Params) -> None:
        self.p = p
        write_json(self.file, p.changed())


class Session:
    """Pad, custom limits and the window's own settings. Written half a second after the last change."""

    def __init__(self, user: Path):
        self.file, self.lock, self.timer = user / "session.json", threading.RLock(), None
        d, why = read_json(self.file)
        self.notices = [why] if why else []
        self.d = {"pad": d.get("pad") if isinstance(d.get("pad"), dict) else None,
                  "custom": d.get("custom") if isinstance(d.get("custom"), dict) else None,
                  "ui": d.get("ui") if isinstance(d.get("ui"), dict) else {}}
        self.old_fist = d.get("fist") if d.get("fist") in FISTS else None      # files of an older version: now fist.fitted

    def __getitem__(self, k):
        return self.d[k]

    def set(self, k: str, v) -> None:
        with self.lock:
            if self.d[k] == v:
                return
            self.d[k] = v
            if self.timer:
                self.timer.cancel()
            self.timer = threading.Timer(0.5, self.flush)
            self.timer.daemon = True
            self.timer.start()

    def flush(self, always: bool = False) -> None:
        with self.lock:
            if self.timer or always:
                if self.timer:
                    self.timer.cancel()
                self.timer = None
                try:
                    write_json(self.file, self.d)
                except OSError:
                    pass
