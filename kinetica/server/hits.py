"""Hits: the last ones of this session in memory, saved ones as folders under hits/.

A live hit has a whole number as id, a saved one its folder name. The engine sends the numbers of
a hit first and its raw rows when their capture is over; a helper process here turns the rows into
every channel. Hits live in the server, so they outlast an engine that is restarted. All simulated.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Iterator

import numpy as np

from .. import __version__
from ..engine.worker import Helper
from ..physics.channels import CHANNELS
from ..physics.recorder import Run, _plain
from .errors import ApiError
from .store import write_json

BANNER = f"SIMULATED, Kinetica {__version__}"
UNITS = {c["name"]: c["unit"] for c in CHANNELS}
OPEN_MAX = 6              # saved hits kept open
WAIT = 5.0                # s a request waits for a hit that is still being worked out
LABEL_MAX = 80
HAND = {"drag": 16}      # hits by hand that are kept, by what made them: they come by the dozen and must not push the punches out


class _Live:
    def __init__(self, info: dict):
        self.info, self.run, self.done = info, None, threading.Event()


class HitStore:
    def __init__(self, root: Path, params: dict, keep: int, publish):
        self.root, self.keep, self.publish = Path(root), keep, publish
        self.lock = threading.RLock()
        self.live: OrderedDict[int, _Live] = OrderedDict()
        self.open: OrderedDict[str, Run] = OrderedDict()
        self.newest = 0
        self._params, self._helper = params, None
        self._closed, self._work = False, threading.Event()
        if self.root.is_dir():
            for d in [*self.root.glob(".tmp-*"), *self.root.glob(".trash-*")]:
                shutil.rmtree(d, ignore_errors=True)
        threading.Thread(target=self._collect, daemon=True, name="kinetica-hits").start()

    def start(self) -> None:
        self._helper = Helper(self._params)

    # ------------------------------------------------------------------ from the engine
    def add(self, info: dict) -> None:
        with self.lock:
            info = dict(_plain(info), ready=False, saved=None)
            self.live[info["id"]] = _Live(info)
            self.newest = max(self.newest, info["id"])
            gone = self._too_many()
            for i in gone:
                del self.live[i]
        self.publish({"type": "hit", "hit": info, "gone": gone})

    def _too_many(self) -> list[int]:
        """The oldest of each kind past its number: thrown punches and pad hits, drags with pushes."""
        kinds: dict = {}
        for i, h in self.live.items():
            kinds.setdefault(h.info["source"] if h.info["source"] in HAND else "", []).append(i)
        return [i for kind, ids in kinds.items() for i in ids[:max(len(ids) - min(HAND.get(kind, self.keep), self.keep), 0)]]

    def capture(self, i: int, args: tuple) -> None:
        if i in self.live and self._helper:
            self.live[i].info.update(_plain(args[4]), ready=False, saved=self.live[i].info["saved"])      # as put right by the engine
            self._helper.ask("derive", args, i)
            self._work.set()

    def _collect(self) -> None:
        while not self._closed:
            self._work.wait()
            if self._closed or not self._helper:
                continue
            for _, i, ok, run in self._helper.poll():
                self._finish(i, run if ok else None)
            if self._helper.pending:
                threading.Event().wait(0.005)
            else:
                self._work.clear()
                if self._helper.pending:
                    self._work.set()

    def _finish(self, i: int, run: Run | None) -> None:
        h = self.live.get(i)
        if h is None or h.done.is_set():
            return
        if run is not None:
            for k, v in run.channels.items():
                run.channels[k] = np.asarray(v, dtype=np.float32)
            more = {k: _plain(run.summary[k]) for k in ("tau_gear_peak", "stress_peak", "mount_moment_peak") if k in run.summary}
            h.info.update(more, ready=True)
            run.summary = h.info
            h.run = run
        else:
            h.info["lost"] = True
        h.done.set()
        self.publish({"type": "hit_ready", "id": i, "ready": run is not None, "hit": h.info})

    def engine_gone(self) -> None:
        """Hits whose rows had not left the engine keep their numbers and lose their channels."""
        asked = {tag for _, tag in list(self._helper.pending.values())} if self._helper else set()
        for i, h in list(self.live.items()):
            if not h.done.is_set() and i not in asked:
                self._finish(i, None)

    # ------------------------------------------------------------------ finding
    def _folder(self, hid: str) -> Path:
        if not hid or hid.startswith(".") or any(c in hid for c in '/\\:*?"<>|') or not (self.root / hid).is_dir():
            raise ApiError(404, f"no hit {hid}")
        return self.root / hid

    def _live_of(self, hid: str) -> _Live | None:
        if not (hid.isascii() and hid.isdigit()):
            return None
        h = self.live.get(int(hid))
        if h is None:
            raise ApiError(404, f"no hit {hid}")
        return h

    def run(self, hid: str) -> Run:
        """The hit with every channel. Waits a little for one that has only just landed."""
        h = self._live_of(hid)
        if h is not None:
            h.done.wait(WAIT)
            if h.run is None:
                raise ApiError(409, f"hit {hid} has no channels" if h.done.is_set() else f"hit {hid} is not ready yet")
            return h.run
        folder = self._folder(hid)
        with self.lock:
            run = self.open.get(hid)
            if run is None:
                try:
                    run = Run.load(str(folder), mmap=True)
                except ValueError as e:
                    raise ApiError(409, str(e)) from None
                run.close()                              # nothing on disk stays open, so it can be deleted
                self.open[hid] = run
                while len(self.open) > OPEN_MAX:
                    self.open.popitem(last=False)
            self.open.move_to_end(hid)
            return run

    def info(self, hid: str) -> dict:
        h = self._live_of(hid)
        return h.info if h is not None else self._saved(self._folder(hid))

    def _saved(self, folder: Path) -> dict:
        try:
            with open(folder / "summary.json", encoding="utf-8") as f:
                s = json.load(f)
            with open(folder / "meta.json", encoding="utf-8") as f:
                m = json.load(f)
            return dict(s, id=folder.name, saved=folder.name, ready=True, label=m.get("label") or "", created=m.get("created"))
        except (OSError, ValueError, TypeError, AttributeError) as e:
            return {"id": folder.name, "saved": folder.name, "simulated": True, "damaged": True, "error": f"cannot be read: {e}"}

    def listing(self) -> dict:
        """Newest first."""
        saved = []
        if self.root.is_dir():
            saved = [self._saved(d) for d in sorted(self.root.iterdir(), reverse=True) if d.is_dir() and not d.name.startswith(".")]
        return {"simulated": True, "live": [h.info for h in reversed(list(self.live.values()))], "saved": saved}

    # ------------------------------------------------------------------ keeping
    @staticmethod
    def _label(label) -> str:
        if not isinstance(label, str) or len(label) > LABEL_MAX or any(ord(c) < 32 for c in label):
            raise ApiError(400, f"label is text of at most {LABEL_MAX} characters")
        return label.strip()

    def save(self, hid: str, label="") -> dict:
        label = self._label(label)
        h = self._live_of(hid)
        if h is None:
            raise ApiError(409, f"hit {hid} is saved already")
        run = self.run(hid)
        with self.lock:
            if h.info["saved"] and (self.root / h.info["saved"]).is_dir():
                return self.info(h.info["saved"])
            copy = Run(id=run.id, meta=dict(run.meta, label=label), t=run.t, channels=run.channels, poses=run.poses,
                       events=run.events, summary=dict(h.info))
            try:
                copy.save(str(self.root))
            except OSError as e:
                raise ApiError(500, f"the hit could not be saved: {e.strerror or e}") from None
            h.info["saved"] = copy.id
            if label:
                h.info["label"] = label
        self.publish({"type": "hits"})
        return self.info(copy.id)

    def rename(self, hid: str, label) -> dict:
        label, folder = self._label(label), self._folder(hid)
        try:
            with open(folder / "meta.json", encoding="utf-8") as f:
                meta = json.load(f)
            meta["label"] = label
            write_json(folder / "meta.json", meta)
        except (OSError, ValueError, TypeError) as e:
            raise ApiError(409, f"hit {hid} cannot be changed: {e}") from None
        self.open.pop(hid, None)
        for h in self.live.values():
            if h.info["saved"] == hid:
                h.info["label"] = label
        self.publish({"type": "hits"})
        return self.info(hid)

    def delete(self, hid: str) -> None:
        if self._live_of(hid) is not None:
            self.live.pop(int(hid), None)
        else:
            folder = self._folder(hid)
            with self.lock:
                self.open.pop(hid, None)
                trash = self.root / f".trash-{uuid.uuid4().hex[:12]}"
                try:
                    os.rename(folder, trash)             # all or nothing
                except OSError as e:
                    raise ApiError(409, f"hit {hid} is in use and was not deleted ({e.strerror or e})") from None
                shutil.rmtree(trash, ignore_errors=True)
                for h in self.live.values():
                    if h.info["saved"] == hid:
                        h.info["saved"] = None
        self.publish({"type": "hits"})

    def close(self) -> None:
        self._closed = True
        self._work.set()
        if self._helper:
            self._helper.close()

    # ------------------------------------------------------------------ reading out
    @staticmethod
    def _names(run: Run, names: str | None) -> list[str]:
        out = list(dict.fromkeys(s.strip() for s in (names or "").split(",") if s.strip()))
        bad = [s for s in out if s not in run.channels]
        if bad:
            raise ApiError(400, f"unknown channel: {', '.join(bad)}", unknown=bad)
        return out

    @staticmethod
    def rows(run: Run, rate) -> np.ndarray:
        """Row numbers: all of them, or those nearest to a grid of rate Hz. Nothing is interpolated."""
        t = np.asarray(run.t)
        if rate in (None, ""):
            return np.arange(len(t))
        try:
            hz = float(rate)
        except ValueError:
            hz = math.nan
        if not (math.isfinite(hz) and hz > 0.0):
            raise ApiError(400, "rate is a number of rows per second, more than 0")
        if len(t) < 2 or hz >= 1.0 / float(t[1] - t[0]):
            return np.arange(len(t))
        want = t[0] + np.arange(int((t[-1] - t[0]) * hz + 1e-9) + 1) / hz
        return np.unique(np.clip(np.rint((want - t[0]) / (t[1] - t[0])).astype(int), 0, len(t) - 1))

    @staticmethod
    def zero(run: Run) -> float:
        return float(run.summary.get("t") or 0.0)

    def detail(self, hid: str) -> dict:
        run, info = self.run(hid), self.info(hid)
        t, z, m = run.t, self.zero(run), run.meta
        return {"simulated": True, "hit": info, "rows": len(t), "dt": m.get("dt"), "t0": float(t[0]) - z, "t1": float(t[-1]) - z,
                "events": [dict(e, t=e["t"] - z) for e in run.events], "bodies": m.get("bodies"), "channels": list(run.channels.keys()),
                "target": m.get("target"), "params_changed": m.get("changed") or {}, "created": m.get("created"), "versions": m.get("versions")}

    def data(self, hid: str, names: str | None, poses: bool, rate) -> bytes:
        """u32 header length, header JSON padded to 4 bytes, then float32: t[rows], each channel[rows], poses[rows][bodies][7]."""
        run = self.run(hid)
        cols = list(run.channels.keys()) if names == "all" else self._names(run, names)
        idx = self.rows(run, rate)
        head = {"simulated": True, "hit": hid, "rows": len(idx), "channels": cols, "units": [UNITS.get(c, "") for c in cols],
                "bodies": run.meta.get("bodies") if poses else [], "t": "s from contact"}
        js = json.dumps(head, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        parts = [struct.pack("<I", len(js)), js, np.asarray(run.t[idx] - self.zero(run), dtype="<f4").tobytes()]
        parts += [np.asarray(run.channels[c], dtype="<f4")[idx].tobytes() for c in cols]
        if poses:
            parts.append(np.ascontiguousarray(run.poses[idx], dtype="<f4").tobytes())
        return b"".join(parts)

    @staticmethod
    def _title(info: dict) -> str:
        """What the window calls it: its label, or its name and number."""
        return info.get("label") or f"{info.get('name', 'Hit')} {info['id']}"

    def _file(self, infos: list[dict]) -> str:
        words = "-and-".join("".join(c if c.isalnum() else "-" for c in self._title(i)) for i in infos)
        return f"kinetica-{words}-SIMULATED"

    @staticmethod
    def _under(info: dict) -> str:
        """The conditions of a hit in a line."""
        lim, changed = info.get("limits") or {}, info.get("params_changed") or {}
        on = [f"{k} {v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else k for k, v in lim.items()
              if k != "mode" and v not in (None, False) and not (k == "torque" and v == 100.0)]
        return (f"{info['force']:.0f} N stopped in {1000 * info['depth']:.0f} mm, pad {info.get('pad_kind')}, power {lim.get('mode')}"
                + (f" ({'; '.join(on)})" if on else "") + (f", changed {'; '.join(f'{k} {v}' for k, v in changed.items())}" if changed else ""))

    def csv(self, hid: str, names: str | None, rate, second: str | None = None) -> tuple[str, Iterator[str]]:
        """One hit, or two under each other with the hit's name in the first column."""
        ids = [hid] + ([second] if second else [])
        both = [(self.run(i), self.info(i)) for i in ids]
        cols = self._names(both[0][0], names) or [c for c in both[0][0].channels if all(c in r.channels for r, _ in both)]
        rows = [self.rows(r, rate) for r, _ in both]

        def lines():
            yield (f"{BANNER}, " + " and ".join(f"{self._title(i)}: {self._under(i)}" for _, i in both).replace(",", ";")
                   + ", nothing here was measured\n")
            yield ",".join((["hit"] if second else []) + ["t from contact (s)"] + [f"{c} ({UNITS[c]})" if UNITS.get(c) else c for c in cols]) + "\n"
            for (run, info), idx in zip(both, rows):
                first = [self._title(info).replace(",", ";").replace('"', "'")] if second else []
                t, C = run.t[idx] - self.zero(run), [np.asarray(run.channels[c])[idx].tolist() for c in cols]
                for a in range(0, len(idx), 500):
                    yield "".join(",".join(first + [f"{x:.7g}"] + [f"{c[k]:.7g}" if math.isfinite(c[k]) else "" for c in C]) + "\n"
                                  for k, x in enumerate(t[a:a + 500].tolist(), a))
        return self._file([i for _, i in both]), lines()

    def export(self, hid: str, second: str | None = None) -> tuple[str, dict]:
        out = []
        for i in [hid] + ([second] if second else []):
            d = self.detail(i)
            d["note"] = f"{BANNER}. Nothing here was measured."
            d["params"] = self.run(i).meta.get("params")
            out.append(d)
        name = self._file([d["hit"] for d in out])
        return name, _plain(out[0] if len(out) == 1 else {"simulated": True, "note": out[0]["note"], "hits": out})
