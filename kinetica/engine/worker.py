"""The helper process: plans strikes, works out channels and rehearses strikes while the arm keeps moving.

    python -m kinetica.engine.worker          started by Helper, never by hand

Requests and answers are pickles with a length in front, over the process's own stdin and stdout.
It ends by itself when the engine's process ends. A plain child process is used, not
multiprocessing, so the engine may itself run inside a daemon process or a script with no main guard.
"""
from __future__ import annotations

import os
import pickle
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def handle(state: dict, kind: str, args: tuple):
    """One job. Also called directly by an engine with no helper process."""
    if kind == "setup":
        from ..physics.params import Params
        from .strike import Planner
        p = Params.load()
        p.apply(args[0])
        state["planner"] = Planner(p)
        state["params"], state["stage"] = args[0], None
        return None
    if kind == "derive":
        from .capture import derive
        return derive(*args)
    if kind in ("rehearse", "throws"):
        from .rehearse import Stage
        state["stage"] = state["stage"] or Stage(state["params"])
        return state["stage"].gives(*args) if kind == "rehearse" else state["stage"].throws(*args)
    return getattr(state["planner"], kind)(*args)


def _read(f):
    head = f.read(8)
    if len(head) < 8:
        return None
    n = struct.unpack("<Q", head)[0]
    data = f.read(n)
    return pickle.loads(data) if len(data) == n else None


def _write(f, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<Q", len(data)) + data)
    f.flush()


def main() -> None:
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    from .throttle import no_power_throttling
    no_power_throttling()
    state: dict = {}
    while True:
        msg = _read(inp)
        if msg is None:
            return
        job, kind, args = msg
        try:
            _write(out, (job, True, handle(state, kind, args)))
        except BrokenPipeError:
            return
        except Exception:                                    # the answer to a bad job is its error, never silence
            _write(out, (job, False, traceback.format_exc()))


FIRST = ("onward", "derive")  # an arm is on its way, or a hand waits for its results: these overtake what else waits


class Helper:
    """Runs jobs in one helper process, one at a time. ask() never blocks for long; poll() gives the answers."""

    def __init__(self, params: dict):
        self.params = params
        self.answers: deque = deque()
        self.pending: dict = {}
        self._job = 0
        self._proc = None
        self._lock = threading.Lock()
        self._out: deque = deque()
        self._wake = threading.Event()
        self._closed = False
        self._start()

    def _start(self) -> None:
        """Start the process, on a thread of its own: Windows can take half a second over it and the arm does not wait."""
        self._started = time.monotonic()
        self.ready = False                                   # it has answered at least once
        self._free = True                                    # it has nothing to do
        self._out = out = deque([(0, "setup", (self.params,))])       # its own queue, so a dying writer takes nothing of it
        self._starting = threading.Thread(target=self._spawn, args=(out,), daemon=True)
        self._starting.start()

    def _spawn(self, out) -> None:
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen([sys.executable, "-m", "kinetica.engine.worker"], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, creationflags=flags)
        with self._lock:
            if self._closed:                                 # closed before it was up
                proc.kill()
                return
            self._proc, self._started = proc, time.monotonic()
        threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
        threading.Thread(target=self._writer, args=(proc, out), daemon=True).start()
        self._wake.set()

    def _reader(self, proc) -> None:
        while True:
            try:
                got = _read(proc.stdout)
            except (OSError, ValueError, EOFError, pickle.UnpicklingError):
                got = None
            if got is None:
                return
            job, ok, value = got
            self.ready = self._free = True
            self._wake.set()
            if job:
                self.answers.append((job, ok, value))

    def _writer(self, proc, out) -> None:
        while proc is self._proc and not self._closed:
            self._wake.wait(0.5)
            self._wake.clear()
            while out and self._free:
                try:
                    self._free = False                       # until its answer is there: what comes meanwhile may be more urgent
                    _write(proc.stdin, out.popleft())
                except (OSError, ValueError, IndexError):
                    return

    @property
    def alive(self) -> bool:
        return self._starting.is_alive() or self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    def ask(self, kind: str, args: tuple, tag=None) -> int:
        self._job += 1
        self.pending[self._job] = (kind, tag)
        job = (self._job, kind, args)
        if kind in FIRST and self._out and not any(x[1] == "setup" for x in list(self._out)):
            self._out.appendleft(job)
        else:
            self._out.append(job)
        self._wake.set()
        return self._job

    def setup(self, params: dict) -> None:
        """Another arm from now on. Never waits: the process goes on, and what it was still doing is dropped."""
        self.params = params
        self.pending.clear()                                 # their answers find nobody waiting
        self._out.append((0, "setup", (params,)))
        self._wake.set()

    def poll(self) -> list:
        """[(kind, tag, ok, value)]. A dead helper is started again and its open jobs come back as failed."""
        if not self._closed and not self.alive and time.monotonic() - self._started > 1.0:
            lost = list(self.pending.values())
            self.pending.clear()
            self._start()
            return [(k, tag, False, "the helper process ended") for k, tag in lost]
        out = []
        while self.answers:
            job, ok, value = self.answers.popleft()
            kind, tag = self.pending.pop(job, (None, None))
            if kind:
                out.append((kind, tag, ok, value))
        return out

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._wake.set()
        if self._proc is not None:
            for f in (self._proc.stdin,):
                try:
                    f.close()
                except OSError:
                    pass
            self._proc.kill()                                # it holds nothing worth waiting for


class Inline:
    """The same interface with no process: every job is done at once. For tests and scripts."""

    def __init__(self, params: dict):
        self.state: dict = {}
        self.done: list = []
        self.setup(params)
        self.alive, self.ready, self.pid = True, True, None

    def setup(self, params: dict) -> None:
        self.done = []
        handle(self.state, "setup", (params,))

    def ask(self, kind, args, tag=None) -> int:
        try:
            self.done.append((kind, tag, True, handle(self.state, kind, args)))
        except Exception:
            self.done.append((kind, tag, False, traceback.format_exc()))
        return 0

    @property
    def pending(self):
        return {i: d[:2] for i, d in enumerate(self.done)}

    def poll(self) -> list:
        out, self.done = self.done, []
        return out

    def close(self) -> None:
        pass


if __name__ == "__main__":
    main()
