"""The engine in its own process, and the supervisor that keeps one running.

    ep = EngineProcess(on_message, boot)       # on_message(kind, payload), from a background thread
    ep.start(); ep.command({"type": "strike"}); ep.request({"type": "pad", "tilt": 0.2}).result(3)

The child steps the arm to the wall clock, takes commands every CYCLE seconds and sends a frame
FRAME_HZ times a second. If it cannot keep up it first shows fewer frames and only then lets
simulated time fall behind, and says how fast it really runs.

A spare child, already loaded, waits beside it. When the engine dies, or says nothing for
QUIET_POLLS polls, the spare takes over from the last frame: same pose and speed, pad, limits and heat.
Polls are counted, not seconds, so a computer coming back from sleep is not taken for a hang.
"""
from __future__ import annotations

import itertools
import math
import multiprocessing as mp
import os
import pickle
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import Future
from typing import Callable

from . import frame as fr

# Timing of the program, not of the arm
FRAME_HZ = 60.0
SLOW_HZ = 20.0            # frames while it is behind
CYCLE = 0.004             # s between looks at the commands
CHUNK = 0.004             # s simulated at most between two looks when behind
SLOW_BEHIND = 0.04        # s behind the clock before frames are given up
MAX_BEHIND = 0.1          # s, more than this is given up
POLL = 0.1                # s
QUIET_POLLS = 6           # this many empty polls in a row: the engine hangs
BOOT_POLLS = 150          # allowed until the first frame
CRASH_WINDOW = 5.0        # s, restarts closer together than this count as a series
SPEEDS = (1.0, 0.25, 0.1, 0.02)


# ====================================================================== the child
class _Outbox:
    """Sends from its own thread so a slow reader never holds the arm up. Only the newest frame waits."""

    def __init__(self, conn):
        self.conn, self.q, self.frame, self.wake = conn, deque(), None, threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def send(self, kind: str, payload) -> None:
        self.q.append((kind, payload))
        self.wake.set()

    def send_frame(self, data: bytes) -> None:
        self.frame = data
        self.wake.set()

    def _run(self) -> None:
        try:
            while True:
                self.wake.wait()
                self.wake.clear()
                while self.q:
                    self.conn.send_bytes(b"P" + pickle.dumps(self.q.popleft(), protocol=5))
                data, self.frame = self.frame, None
                if data:
                    self.conn.send_bytes(b"F" + data)
        except (OSError, ValueError, EOFError):
            os._exit(0)                                  # nobody listens any more


def child(conn) -> None:
    """Load everything, wait for the boot message, then run until the pipe closes."""
    from ..engine.throttle import no_power_throttling
    no_power_throttling()
    sys.setswitchinterval(0.001)
    from ..engine.engine import Engine
    from ..physics.params import Params
    try:
        boot = conn.recv()
        if boot is None:
            return
        out = _Outbox(conn)
        p = Params.load()
        p.apply(boot.get("params") or {})
        e = Engine(p, background=True)
        if boot.get("restore"):
            e.restore(boot["restore"])
        _Loop(e, conn, out).run()
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    except Exception as e:                               # noqa: BLE001  say why before the supervisor starts another
        trace = traceback.format_exc()
        print(trace, file=sys.stderr)
        try:
            conn.send_bytes(b"P" + pickle.dumps(("event", {"n": 0, "t": 0.0, "type": "error", "text": f"{type(e).__name__}: {e}",
                                                           "trace": trace})))
        except (OSError, ValueError):
            pass
    finally:
        os._exit(0)                                      # its helpers end when their input closes


class _Loop:
    def __init__(self, e, conn, out):
        self.e, self.conn, self.out = e, conn, out
        self.ack = self.n = 0
        self.speed, self.real = 1.0, 1.0
        self.details_hz, self.next_details = 0.0, 0.0
        self.events_sent, self.ahead_sent, self.locks_sent, self.arm = 0, 0, -1, None
        self.limits = self.pad = None
        e.on_capture = lambda i, args: out.send("capture", (i, args))

    def rebase(self) -> None:
        self.wall0, self.sim0 = time.perf_counter(), self.e.t
        self.mark = (self.wall0, self.e.t)

    def handle(self, rid, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "speed":
            v = msg.get("value")
            ok = v in SPEEDS
            if ok:
                self.speed, self.real = float(v), 1.0
                self.rebase()
            r = {"ok": True, "speed": self.speed} if ok else {"ok": False, "error": f"speed is one of {', '.join(f'{s:g}' for s in SPEEDS)}"}
        elif kind == "details":
            self.details_hz, r = float(msg["hz"]), {"ok": True}
        else:
            if kind == "params":
                self.out.send("busy", True)              # a rebuild is no hang, even on a busy computer
            r = self.e.command(msg)
            if kind == "params":
                self.rebase()
        n = msg.get("n")
        if isinstance(n, int) and 0 <= n <= 0xFFFFFFFF:
            self.ack = n
        if rid is not None:
            self.out.send("reply", (rid, kind, r))

    def news(self) -> None:
        """Everything that is not a frame and has changed."""
        e, out = self.e, self.out
        for h in e.take_hits():
            out.send("hit", dict(h, ready=False))
        if e._event_no > self.events_sent:
            for ev in e.events:
                if ev["n"] > self.events_sent:
                    out.send("event", dict(ev))
            self.events_sent = e._event_no
        if e.locks_no != self.locks_sent:
            self.locks_sent = e.locks_no
            out.send("locks", e._locks_json())
        if e.punch_ahead_no != self.ahead_sent:
            self.ahead_sent = e.punch_ahead_no
            out.send("punch_ahead", {k: dict(v) for k, v in e.punch_ahead.items() if v})
        if e.limits is not self.limits:
            self.limits = e.limits
            out.send("limits", {"limits": e.limits.to_json(), "custom": e._custom.to_json() if e._custom else None})
        if e.arm is not self.arm:
            self.arm = e.arm
            out.send("scene", dict(e.scene(), dt=e.dt))

    def run(self) -> None:
        e, conn, out = self.e, self.conn, self.out
        e.step(1)
        self.rebase()
        next_frame = time.perf_counter()
        while True:
            while conn.poll(0):
                self.handle(*conn.recv())
            now = time.perf_counter()
            late = self.sim0 + (now - self.wall0) * self.speed - e.t
            if late > MAX_BEHIND * self.speed:
                keep = self.mark
                self.rebase()
                self.mark, late = keep, CHUNK
            behind = late > CHUNK + CYCLE * self.speed
            e.step(int(min(late, CHUNK if behind else late) / e.dt + 1e-9))
            self.news()
            now = time.perf_counter()
            if now >= next_frame:
                w, t = self.mark
                if now - w > 0.5:
                    self.real = (e.t - t) / (now - w) / self.speed
                    self.mark = (now, e.t)
                self.n += 1
                out.send_frame(fr.encode(e.frame(), self.n, self.ack, self.real))
                if self.n % 6 == 0:
                    pad = e._pad_json()
                    if pad != self.pad:
                        self.pad = pad
                        out.send("pad", pad)
                step = 1.0 / (SLOW_HZ if late > SLOW_BEHIND * self.speed else FRAME_HZ)
                next_frame = max(next_frame + step, now)
            if self.details_hz and now >= self.next_details:
                self.next_details = now + 1.0 / self.details_hz
                out.send("details", e.details())
            if not behind:
                pause = min(next_frame, now + CYCLE) - time.perf_counter()
                if pause > 0:
                    time.sleep(pause)


# ====================================================================== the supervisor
class EngineProcess:
    """boot(level) gives {"params", "restore"} for a start. level counts restarts in a quick series:
    0 none, 1 first (carry on where it was), 2 (from guard), 3 and more (factory settings)."""

    def __init__(self, on_message: Callable[[str, object], None], boot: Callable[[int], dict]):
        self.on_message, self.boot = on_message, boot
        self._ctx = mp.get_context("spawn")
        self._lock = threading.RLock()
        self._no = itertools.count(1)
        self._waiting: dict[int, Future] = {}
        self._cur = self._spare = None              # (process, connection)
        self._crashes: deque = deque(maxlen=8)
        self._closed = False
        self.last_frame: bytes | None = None
        self.state, self.restarts, self.reason = "starting", 0, ""

    # ------------------------------------------------------------------ starting
    def _spawn(self):
        a, b = self._ctx.Pipe()
        proc = self._ctx.Process(target=child, args=(b,), daemon=True, name="kinetica-engine")
        proc.start()
        b.close()
        return proc, a

    def start(self) -> None:
        with self._lock:
            if self._cur is None and not self._closed:
                self._launch(0)

    def _launch(self, level: int) -> None:
        cur = self._spare if self._spare and self._spare[0].is_alive() else self._spawn()
        self._cur, self._spare = cur, None
        self._out: deque = deque([self.boot(level)])
        self._wake = threading.Event()
        self._wake.set()
        threading.Thread(target=self._writer, args=(cur, self._out, self._wake), daemon=True).start()
        threading.Thread(target=self._reader, args=(cur,), daemon=True, name="kinetica-reader").start()

    @property
    def pid(self) -> int | None:
        return self._cur[0].pid if self._cur else None

    def info(self) -> dict:
        return {"state": self.state, "restarts": self.restarts, "reason": self.reason}

    # ------------------------------------------------------------------ talking
    def _writer(self, cur, out, wake) -> None:
        while cur is self._cur and not self._closed:
            wake.wait(0.5)
            wake.clear()
            while out:
                try:
                    cur[1].send(out.popleft())
                except (OSError, ValueError, IndexError):
                    return

    def command(self, msg: dict, rid=None) -> None:
        """Send it on. Never waits. rid comes back with the reply, None: no reply."""
        if self._cur is not None:                        # no lock: a restart may hold it for a while
            self._out.append((rid, msg))
            self._wake.set()

    def request(self, msg: dict) -> Future:
        f: Future = Future()
        rid = next(self._no)
        self._waiting[rid] = f
        self.command(msg, rid)
        return f

    def _reader(self, cur) -> None:
        proc, conn = cur
        quiet, first, busy = 0, True, False
        why = "The engine stopped"
        while cur is self._cur and not self._closed:
            try:
                if not conn.poll(POLL):
                    quiet += 1
                    if quiet >= (BOOT_POLLS if first or busy else QUIET_POLLS):
                        why = "The engine did not answer"
                        break
                    continue
                data = conn.recv_bytes()
            except (EOFError, OSError):
                break
            quiet = 0
            if cur is not self._cur:
                return
            try:
                if data[:1] == b"F":
                    self.last_frame, busy = data[1:], False
                    if first:
                        first = False
                        self.state = "running"
                        self.on_message("engine", self.info())
                        threading.Thread(target=self._make_spare, daemon=True).start()
                    self.on_message("frame", self.last_frame)
                    continue
                kind, payload = pickle.loads(data[1:])
                if kind == "busy":
                    busy = True
                    continue
                if kind == "reply" and isinstance(payload[0], int):
                    f = self._waiting.pop(payload[0], None)
                    if f and not f.done():
                        f.set_result(payload[2])
                else:
                    self.on_message(kind, payload)
            except Exception as e:                       # noqa: BLE001  one bad message must not end the reader
                print(f"kinetica: {type(e).__name__}: {e}", file=sys.stderr)
        self._again(cur, why)

    def _make_spare(self) -> None:
        with self._lock:
            if self._spare is None and not self._closed:
                self._spare = self._spawn()

    def _again(self, cur, why: str) -> None:
        with self._lock:
            if self._closed or cur is not self._cur:
                return
            now = time.monotonic()
            self._crashes.append(now)
            level = sum(1 for t in self._crashes if now - t < CRASH_WINDOW)
            self.restarts += 1
            self.state, self.reason = "restarting", why
            self._kill(cur)
            lost, self._waiting = self._waiting, {}
            for f in lost.values():
                if not f.done():
                    f.set_result({"ok": False, "error": why})
            try:
                self.on_message("engine", self.info())
            finally:
                if level > 3:
                    time.sleep(min(level - 3, 3))        # something is badly wrong: do not spin
                self._launch(level)

    @staticmethod
    def _kill(cur) -> None:
        try:
            cur[0].kill()
        except (OSError, ValueError):
            pass
        try:
            cur[1].close()
        except OSError:
            pass

    def last_good(self) -> dict:
        """What the last frame says of the arm, for Engine.restore."""
        if not self.last_frame:
            return {}
        f = fr.decode(self.last_frame)
        if not all(math.isfinite(v) for k in ("q", "w", "winding", "case") for v in f[k]):
            return {}
        return {"t": f["t"], "q": f["q"], "w": f["w"], "winding": f["winding"], "case": f["case"]}

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for cur in (self._cur, self._spare):
                if cur:
                    self._kill(cur)
                    cur[0].join(2.0)
