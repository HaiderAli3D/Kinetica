"""A recorded run: time, every channel, body poses, events and the summary.

A run is saved as one folder, <root>/<UTC timestamp>-<program name>/, holding

    meta.json     parameters (all, and the changed ones), the punch program, the target, versions
    summary.json  the result summary
    events.json   the events list
    data.npz      "t" (float64) and one float32 array per channel
    poses.npy     n x n_bodies x 7 float32 (position, quaternion w x y z), body order as scene()

The folder is written under a temporary name and renamed when complete, so a half-written
run is never visible, and a run is never overwritten. Every value is simulated.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import uuid
import zipfile
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FILES = ("meta.json", "summary.json", "events.json", "data.npz", "poses.npy")
_BAD_NAME = '/\\:*?"<>|'


class _LazyChannels(dict):
    """Channels of a loaded run: each array is read from data.npz the first time it is asked for.

    The file is opened for each read and closed again, so a loaded run does not keep data.npz
    locked (on Windows an open file cannot be deleted).
    """

    def __init__(self, path: Path, names: list[str]):
        super().__init__()
        self._path = path
        self._names = list(names)

    def __missing__(self, name):
        if name not in self._names:
            raise KeyError(f"unknown channel {name!r}")
        with np.load(self._path) as npz:
            value = npz[name]
        self[name] = value
        return value

    def __contains__(self, name) -> bool:
        return name in self._names

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def keys(self):
        return list(self._names)

    def values(self):
        return [self[n] for n in self._names]

    def items(self):
        return [(n, self[n]) for n in self._names]

    def get(self, name, default=None):
        return self[name] if name in self._names else default


def _plain(x):
    """JSON-safe copy: numpy types to Python, non-finite numbers to None."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


@dataclass
class Run:
    id: str
    meta: dict                      # params (full dict and changed), program json, target json, versions, "simulated": True
    t: np.ndarray                   # s, one entry per recorded row
    channels: dict                  # name -> array, same length as t
    poses: np.ndarray               # n x n_bodies x 7 float32
    events: list = field(default_factory=list)      # {t, type, joint?, detail?}
    summary: dict = field(default_factory=dict)
    path: str | None = None         # folder this run was saved to or loaded from

    # ------------------------------------------------------------------ saving
    def save(self, root: str) -> str:
        """Write the run as a new folder under root and return the folder's path."""
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        name = str(self.meta.get("program", {}).get("name") or "run")
        name = "".join("_" if (c in _BAD_NAME or c.isspace()) else c for c in name).strip(".") or "run"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        tmp = root_path / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            base = f"{stamp}-{name}"
            arrays = {"t": np.asarray(self.t, dtype=np.float64)}
            for key in self.channels:
                arrays[key] = np.asarray(self.channels[key], dtype=np.float32)
            np.savez(tmp / "data.npz", **arrays)
            np.save(tmp / "poses.npy", np.asarray(self.poses, dtype=np.float32))
            final = None
            for n in range(1, 1000):
                run_id = base if n == 1 else f"{base}-{n}"
                target = root_path / run_id
                if target.exists():
                    continue
                meta = dict(self.meta)
                meta["id"] = run_id
                meta["simulated"] = True
                self._write_json(tmp / "meta.json", meta)
                self._write_json(tmp / "summary.json", self.summary)
                self._write_json(tmp / "events.json", self.events)
                try:
                    os.rename(tmp, target)
                except (FileExistsError, PermissionError, OSError):
                    if target.exists():
                        continue
                    raise
                final = target
                break
            if final is None:
                raise OSError(f"could not find a free run folder name under {root_path}")
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self.id = final.name
        self.meta = meta
        self.path = str(final)
        return self.path

    @staticmethod
    def _write_json(path: Path, obj) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(_plain(obj), f, indent=1, allow_nan=False)
            f.write("\n")

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str, mmap: bool = True) -> "Run":
        """Load a saved run. With mmap the poses are memory mapped and channels are read when first used.

        Raises ValueError naming what is missing if the folder is not a complete run.
        """
        folder = Path(path)
        if not folder.is_dir():
            raise ValueError(f"no run folder at {folder}")
        missing = [f for f in FILES if not (folder / f).is_file()]
        if missing:
            raise ValueError(f"run {folder.name} is damaged: missing {', '.join(missing)}")
        try:
            with open(folder / "meta.json", encoding="utf-8") as f:
                meta = json.load(f)
            with open(folder / "summary.json", encoding="utf-8") as f:
                summary = json.load(f)
            with open(folder / "events.json", encoding="utf-8") as f:
                events = json.load(f)
            with np.load(folder / "data.npz") as npz:
                names = [n for n in npz.files if n != "t"]
                t = npz["t"]
                if mmap:
                    channels = _LazyChannels(folder / "data.npz", names)
                else:
                    channels = {n: npz[n] for n in names}
            poses = np.load(folder / "poses.npy", mmap_mode="r" if mmap else None)
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as e:
            raise ValueError(f"run {folder.name} is damaged: {e}") from None
        if len(poses) != len(t):
            raise ValueError(f"run {folder.name} is damaged: {len(t)} time rows but {len(poses)} pose rows")
        return cls(id=folder.name, meta=meta, t=t, channels=channels, poses=poses, events=events, summary=summary,
                   path=str(folder))

    def close(self) -> None:
        """Let go of poses.npy when it was memory mapped (needed before deleting the folder on Windows)."""
        mm = getattr(self.poses, "_mmap", None)
        if mm is not None:
            self.poses = np.array(self.poses)
            mm.close()
