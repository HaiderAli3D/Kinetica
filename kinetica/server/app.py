"""The Kinetica server: a thin layer between the window and the engine process. PROTOCOL.md is the contract.

    app = create_app()                 # user files in kinetica/user, saved hits in kinetica/hits
    app = create_app(data_dir=tmp)     # both under tmp

Who may do what. Every request must name 127.0.0.1 or localhost as its host. A request to /api or
/ws with an Origin header must come from this server's own pages. Writes must be JSON and carry the
launch key, and so must every command over /ws; without it a socket only watches. The window gets
the key once, from the launch address /?key=..., as a SameSite=Strict cookie. Scripts send it in
the X-Kinetica-Key header. Every number served is simulated.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import mimetypes
import secrets
import threading
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import __version__
from ..engine.engine import PRESS
from ..engine.limits import LIMITERS, MODES, Limits
from ..engine.punch import landing
from ..physics import channels as ch
from ..physics.model import fist_mass
from ..physics.motor import Motor
from ..physics.params import JOINTS, Params
from ..physics.recorder import _plain
from . import frame as fr
from .errors import ApiError
from .hits import HitStore
from .process import SPEEDS, EngineProcess
from .store import FISTS, UI_MAX, ParamState, Session

PACKAGE = Path(__file__).resolve().parents[1]
CONFIG = PACKAGE / "config"
# Windows takes file types from the registry, where these are often missing or wrong.
for _ext, _type in ((".js", "text/javascript"), (".mjs", "text/javascript"), (".css", "text/css"), (".json", "application/json"),
                    (".svg", "image/svg+xml"), (".wasm", "application/wasm"), (".glb", "model/gltf-binary"), (".ico", "image/x-icon"),
                    (".woff2", "font/woff2")):
    mimetypes.add_type(_type, _ext)

HOSTS = ("127.0.0.1", "localhost")
KEY_HEADER = "x-kinetica-key"
NO_KEY = "This window has no launch key, so it can only watch. Open Kinetica with python -m kinetica."
WRITES = {"POST", "PUT", "PATCH", "DELETE"}
COMMANDS = ("goal", "release", "jog", "swivel", "pose", "lock", "aim", "strike", "press", "punch", "pad", "limits", "cool", "reset", "speed", "details")
MESSAGE_MAX = 16 * 1024   # characters of one command
REPLY_WAIT = 4.0          # s
CURVE_STEP, CURVE_TOP = 0.05, 500.0      # rad/s, of the motors' torque curves: a fine step, for near the top speed the torque may fall steeply
DETAILS_HZ = 10.0         # most a window may ask for
BACKLOG = 2000            # messages a window may fall behind before its socket is closed
PADS = (("firm", "Pad firm"), ("soft", "Pad soft"), ("bag", "Heavy bag"), ("none", "None"))
MODE_LABELS = {"unlimited": "Unlimited", "real": "Real supply", "custom": "Custom"}
PLACEHOLDER = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Kinetica (SIMULATED)</title></head>
<body style="background:#0b0c0e;color:#d7dae0;font:15px system-ui;margin:48px"><h1>Kinetica SIMULATED</h1>
<p>The server is running. The window (kinetica/web) is not installed.</p></body></html>"""


class Client:
    """One socket: messages in order, and only the newest frame."""

    def __init__(self, no: int):
        self.no, self.q, self.frame, self.wake, self.details = no, deque(), None, asyncio.Event(), 0.0
        self.pressed = False                             # it holds Strike down

    def send(self, msg: dict) -> None:
        self.q.append(msg)
        self.wake.set()


class Hub:
    """Every open socket. publish and frame may be called from any thread."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: dict[int, Client] = {}

    def _call(self, f, *args) -> None:
        loop = self.loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(f, *args)
            except RuntimeError:                         # closing
                pass

    def publish(self, msg: dict, to: int | None = None) -> None:
        self._call(self._publish, _plain(msg), to)

    def _publish(self, msg, to) -> None:
        for c in list(self.clients.values()):
            if (to is None or c.no == to) and (msg.get("type") != "details" or c.details):
                c.send(msg)

    def frame(self, data: bytes) -> None:
        self._call(self._frame, data)

    def _frame(self, data) -> None:
        for c in self.clients.values():
            c.frame = data
            c.wake.set()


def key_cookie(port: int | None) -> str:
    """Named by port: browsers share cookies between ports."""
    return f"kinetica_key_{port}" if port else "kinetica_key"


def foreign(headers) -> str | None:
    origin = headers.get("origin")
    if origin is None or origin == f"http://{headers.get('host', '')}":
        return None
    return f"requests from {origin} are refused: only the Kinetica window may use this server"


def has_key(key: str, headers, cookies, port) -> bool:
    given = headers.get(KEY_HEADER) or cookies.get(key_cookie(port)) or ""
    return secrets.compare_digest(given.encode("utf-8", "replace"), key.encode())


class Core:
    """The state behind the routes."""

    def __init__(self, base: Path, assets: Path):
        self.assets, self.hub = assets, Hub()
        self.params, self.session = ParamState(base / "user"), Session(base / "user")
        if self.session.old_fist:                            # carried over once
            p = self.params.p.copy()
            p.set("fist.fitted", self.session.old_fist)
            self.params.keep(p)
            self.session.flush(always=True)
        self.hits = HitStore(base / "hits", self.params.p.to_dict(), int(self.params.p["engine.hits_kept"]), self.hub.publish)
        self.engine = EngineProcess(self.on_message, self.boot)
        self.limits, self.custom, self.pad = Limits().to_json(), self.session["custom"], self.session["pad"]
        self.punch_ahead: dict = {}
        self.locks: dict = {}                               # {joint: rad} of the motors that hold their angle. Not kept for the next start
        self.scene: dict | None = None
        self.scene_there = threading.Event()
        self.speed = 1.0
        self.poses = json.loads((CONFIG / "poses.json").read_text(encoding="utf-8"))
        self.styles = json.loads((CONFIG / "strikes.json").read_text(encoding="utf-8"))["punches"]
        self.change = threading.Lock()

    # ------------------------------------------------------------------ the engine
    def boot(self, level: int) -> dict:
        """What a (re)started engine begins with, see EngineProcess."""
        if level >= 3:
            self.speed = 1.0
            self.hub.publish({"type": "notice", "text": "Started with factory settings"})
            return {"params": {}, "restore": {"hit_no": self.hits.newest}}
        s = {"hit_no": self.hits.newest, "limits": self.limits, "custom": self.custom}
        if self.pad:
            pad = {"kind": self.pad["kind"], "auto": bool(self.pad.get("auto"))}
            if not level and pad["kind"] == "none":          # a new launch always has something to hit
                pad["kind"] = "firm"
            if not pad["auto"]:
                pad.update(pos=self.pad["pos"], normal=self.pad["normal"])
            s["pad"] = pad
        if level:
            good = self.engine.last_good()
            if level > 1:
                good.pop("q", None)
                good.pop("w", None)
            s.update(good, locks=self.locks)
        return {"params": self.params.p.changed(), "restore": self._checked(s)}

    def _checked(self, s: dict) -> dict:
        """A damaged session file must not keep the arm from starting."""
        try:
            Limits().changed({k: v for k, v in (s["custom"] or {}).items() if k != "mode"})
        except (ValueError, AttributeError, TypeError):
            s["custom"] = None
        pad = s.get("pad")
        try:
            if pad and (pad["kind"] not in dict(PADS) or any(len(pad[k]) != 3 or not all(abs(float(v)) < 1e3 for v in pad[k])
                                                             for k in ("pos", "normal") if k in pad)
                        or "normal" in pad and not any(pad["normal"])):
                s.pop("pad")
        except (KeyError, ValueError, TypeError):
            s.pop("pad")
        return s

    def on_message(self, kind: str, m) -> None:
        """From the engine's reader thread."""
        if kind == "frame":
            self.hub.frame(m)
        elif kind == "hit":
            self.hits.add(m)
        elif kind == "capture":
            self.hits.capture(*m)
        elif kind == "event":
            self.hub.publish({"type": "event", "event": m})
        elif kind == "locks":
            self.locks = m
            self.hub.publish({"type": "locks", "locks": m})
        elif kind == "punch_ahead":
            self.punch_ahead = m
            self.hub.publish({"type": "punch_ahead", "punches": m})
        elif kind == "limits":
            self.limits = m["limits"]
            if m["custom"]:
                self.custom = m["custom"]
                self.session.set("custom", m["custom"])
            self.hub.publish({"type": "limits", "limits": m["limits"], "custom": self.custom})
        elif kind == "pad":
            self.pad = m
            self.session.set("pad", m)
            self.hub.publish({"type": "pad", "pad": m})
        elif kind == "scene":
            self.scene = m
            self.scene_there.set()
            self.hub.publish({"type": "scene", "bodies": [b["name"] for b in m["bodies"]]})
        elif kind == "details":
            self.hub.publish({"type": "details", **m})
        elif kind == "reply":
            (no, i), what, r = m
            if r.get("ok") and what == "speed" and r["speed"] != self.speed:
                self.speed = r["speed"]
                self.hub.publish({"type": "speed", "value": self.speed})
            if i is not None or not r.get("ok"):
                self.hub.publish({"type": "reply", "id": i, "command": what, **r}, to=no)
        elif kind == "engine":
            if m["state"] == "restarting":
                self.hits.engine_gone()
            else:
                self.want_details()
                if self.speed != 1.0:
                    self.engine.command({"type": "speed", "value": self.speed})
            self.hub.publish({"type": "engine", **m})

    async def ask(self, msg: dict) -> dict:
        try:
            r = await asyncio.wait_for(asyncio.wrap_future(self.engine.request(msg)), REPLY_WAIT)
        except asyncio.TimeoutError:
            raise ApiError(503, "The engine did not answer") from None
        if not r["ok"]:
            raise ApiError(400, r["error"])
        return r

    def want_details(self) -> None:
        self.engine.command({"type": "details", "hz": max((c.details for c in list(self.hub.clients.values())), default=0.0)})

    # ------------------------------------------------------------------ payloads
    def mesh_map(self) -> dict | None:
        try:
            m = json.loads((self.assets / "model_map.json").read_text(encoding="utf-8"))
            return m if isinstance(m.get("bodies"), dict) else None
        except (OSError, ValueError, AttributeError):
            return None

    def power(self) -> dict:
        p = self.params.p
        v = p["supply.v_set"]
        give = {"max_power": ("Supply power", "W", v * p["supply.i_rated"]), "max_current": ("Supply current", "A", p["supply.i_peak"]),
                "budget": ("Firmware target", "W", p["power.budget_real"]), "torque": ("Motor torque", "%", 100.0)}
        fields = [{"name": k, "label": give[k][0], "unit": give[k][1], "type": "number", "min": lo, "max": hi, "suggest": give[k][2],
                   "off": None if k != "torque" else 100.0} for k, (lo, hi) in Limits.RANGES.items()]
        fields += [{"name": k, "label": t, "type": "switch", "off": False}
                   for k, t in (("sag", "Voltage sag"), ("overload", "Overload trip"), ("heat_cutoff", "Heat cutoff"))]
        return {"simulated": True, "limits": self.limits, "custom": self.custom, "fields": fields,
                "modes": [{"name": m, "label": MODE_LABELS[m]} for m in MODES]}

    def pads(self) -> dict:
        return {"simulated": True, "pad": self.pad, "kinds": [{"name": k, "label": t} for k, t in PADS]}

    def fists(self) -> dict:
        m, p, out = self.mesh_map() or {}, self.params.p, []
        for f in FISTS:
            q = p.copy()
            q.set("fist.fitted", f)
            out.append({"name": f, "label": {"plain": "Plain fist", "gauntlet": "Gauntlet fist"}[f], "mass": fist_mass(q), "parts": (m.get("tools") or {}).get(f, [])})
        return {"fist": p["fist.fitted"], "fists": out, "mass": fist_mass(p)}

    def apply(self, make: Callable[[], Params]) -> dict:
        """Give the engine the parameters that make() works out, keep them, and tell every window. From a worker thread."""
        with self.change:                                # one change at a time, so file and engine agree
            p, was = make(), self.params.p["fist.fitted"]
            r = self.engine.request({"type": "params", "reset": True, "set": p.changed()})
            try:
                got = r.result(REPLY_WAIT)
            except TimeoutError:
                raise ApiError(503, "The engine did not answer") from None
            if not got["ok"]:
                raise ApiError(400, got["error"])
            self.params.keep(p)
            self.hits.keep = int(p["engine.hits_kept"])
        self.hub.publish({"type": "params", "changed": p.changed()})
        if p["fist.fitted"] != was:
            self.hub.publish({"type": "fist", "fist": p["fist.fitted"], "mass": fist_mass(p)})
        return got

    def punches(self) -> list:
        """The list of the window, in its order: Strike first, then the styles of config/strikes.json."""
        p = self.params.p
        out = []
        for name, y in self.styles.items():
            fist, normal = landing(p, y) if y.get("hit") else (None, None)
            out.append({"name": name, "label": y["label"], "group": y["group"], "about": y["about"], "hold": name == PRESS, "pulls_back": bool(y.get("back")), "back": y.get("back"),
                        "hit": y.get("hit"), "fist": fist, "normal": normal})
        return out

    def tables(self) -> dict:
        return {"joints": list(JOINTS), "limiters": list(LIMITERS), "states": list(fr.STATES), "strikes": list(fr.STRIKES),
                "pad_kinds": list(fr.PAD_KINDS), "modes": list(MODES)}

    def state(self) -> dict:
        p = self.params.p
        return {"version": __version__, "simulated": True, "engine": self.engine.info(), "tables": self.tables(), "layout": fr.layout(),
                "power": self.power(), "pads": self.pads(), **self.fists(), "speed": self.speed, "speeds": list(SPEEDS),
                "punches": self.punches(), "punch_ahead": self.punch_ahead, "locks": self.locks,
                "poses": [{"name": k, "label": k.capitalize(), "deg": v} for k, v in self.poses.items()],
                "params_changed": p.changed(), "reach": p["geometry.upper_arm_length"] + p["geometry.forearm_length"], "heat": {"warn": p["control.t_warn"], "hold": p["control.t_hold"],
                                                        "fault": {j: p[f"motor.{j}.t_fault"] for j in JOINTS}, "ambient": p["environment.t_ambient"]},
                "ui": self.session["ui"], "notices": self.params.notices + self.session.notices, **self.hits.listing()}


def create_app(data_dir=None, assets_dir=None, web_dir=None, key: str | None = None) -> FastAPI:
    key = key or secrets.token_urlsafe(32)
    base = Path(data_dir) if data_dir else PACKAGE
    assets = Path(assets_dir) if assets_dir else PACKAGE / "assets"
    web = Path(web_dir) if web_dir else PACKAGE / "web"
    core = Core(base, assets)
    hub, hits, session = core.hub, core.hits, core.session
    numbers = itertools.count(1)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.loop = asyncio.get_running_loop()
        core.engine.start()
        await asyncio.to_thread(hits.start)
        try:
            yield
        finally:
            hub.loop = None
            session.flush()
            await asyncio.to_thread(core.engine.close)
            await asyncio.to_thread(hits.close)

    app = FastAPI(title="Kinetica", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.key, app.state.core = key, core

    # ------------------------------------------------------------------ who, and errors
    def fail(status: int, message: str, **extra) -> JSONResponse:
        return JSONResponse(_plain({"error": message, **extra}), status_code=status)

    @app.exception_handler(ApiError)
    async def _api_error(request, e):
        return fail(e.status, e.message, **e.extra)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(request, e):
        return fail(400, "the request is not in the right form: the body must be a JSON object")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request, e):
        if request.url.path.startswith("/api"):
            return fail(e.status_code, f"no such address: {request.method} {request.url.path}" if e.status_code == 404 else str(e.detail))
        return Response(str(e.detail), status_code=e.status_code, media_type="text/plain")

    @app.exception_handler(Exception)
    async def _server_error(request, e):
        return fail(500, f"server error: {type(e).__name__}: {e}")

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        path = request.url.path
        if path == "/" and "key" in request.query_params:
            r = RedirectResponse("/", status_code=303, headers={"Cache-Control": "no-store"})
            if has_key(key, {KEY_HEADER: request.query_params["key"]}, {}, None):
                r.set_cookie(key_cookie(request.url.port), key, httponly=True, samesite="strict", path="/")
            return r
        if path.startswith("/api"):
            why = foreign(request.headers)
            if why:
                return fail(403, why)
            if request.method in WRITES:
                kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
                if request.method != "DELETE" and kind != "application/json":
                    return fail(415, "send the body as JSON (Content-Type: application/json)")
                if not has_key(key, request.headers, request.cookies, request.url.port):
                    return fail(403, NO_KEY)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store" if path.startswith("/api") else "no-cache"
        return response

    # ------------------------------------------------------------------ state and scene
    @app.get("/api/state")
    def get_state(request: Request):
        return _plain({**core.state(), "key": has_key(key, request.headers, request.cookies, request.url.port)})

    @app.get("/api/channels")
    def get_channels():
        return {"simulated": True, "groups": [{"id": g, "label": t} for g, t in ch.GROUPS], "channels": ch.CHANNELS,
                "limited_codes": ch.LIMITED_CODES, "supply_state_codes": ch.SUPPLY_STATE_CODES}

    @app.get("/api/scene")
    def get_scene():
        if not core.scene_there.wait(10.0):
            raise ApiError(503, "The engine has not started yet")
        m, scene = core.mesh_map(), dict(core.scene)
        scene["fist_choice"], scene["meshes"], scene["mesh_info"] = core.params.p["fist.fitted"], None, None
        if m:
            scene["meshes"] = {b: [dict(x, url="/assets/" + x["file"]) for x in e.get("meshes", [])] for b, e in m["bodies"].items()}
            scene["mesh_info"] = {k: v for k, v in m.items() if k != "bodies"}
        return _plain(scene)

    @app.get("/api/fist")
    def get_fist():
        return _plain(core.fists())

    @app.post("/api/fist")
    def post_fist(body: dict = Body(...)):
        if body.get("name") not in FISTS:
            raise ApiError(400, f"name is one of {', '.join(FISTS)}")
        if body["name"] != core.params.p["fist.fitted"]:
            core.apply(lambda: core.params.trial({"set": {"fist.fitted": body["name"]}}))
        return _plain(core.fists())

    @app.get("/api/ui")
    def get_ui():
        return session["ui"]

    @app.post("/api/ui")
    def post_ui(body: dict = Body(...)):
        """Keys given replace the ones kept; null removes a key."""
        ui = {k: v for k, v in {**session["ui"], **body}.items() if v is not None}
        if len(json.dumps(ui)) > UI_MAX:
            raise ApiError(400, "too much to keep")
        session.set("ui", ui)
        return ui

    # ------------------------------------------------------------------ parameters
    @app.get("/api/params")
    def get_params(q: str = ""):
        out = core.params.payload()
        words = q.lower().split()
        if words:
            out["entries"] = [e for e in out["entries"]
                              if all(w in f"{e['key']} {e['label']} {e.get('note') or ''} {e['source']} {e['unit']}".lower() for w in words)]
        return _plain(out)

    @app.post("/api/params")
    def post_params(body: dict = Body(...)):
        got = core.apply(lambda: core.params.trial(body))
        return _plain({**core.params.payload(), "seconds": got["seconds"]})

    # ------------------------------------------------------------------ power, pad, punches
    @app.get("/api/power")
    def get_power():
        return _plain(core.power())

    @app.post("/api/power")
    async def post_power(body: dict = Body(...)):
        core.limits = (await core.ask({**body, "type": "limits"}))["limits"]
        return _plain(core.power())

    @app.get("/api/pad")
    def get_pad():
        return _plain(core.pads())

    @app.post("/api/pad")
    async def post_pad(body: dict = Body(...)):
        core.pad = (await core.ask({**body, "type": "pad"}))["pad"]
        return _plain(core.pads())

    @app.get("/api/motors")
    def get_motors():
        """The most torque each motor can give at each speed, worked out by the same code as the simulation's."""
        p = core.params.p
        v, motors = float(p["supply.v_set"]), {j: Motor(p, j) for j in JOINTS}
        top = 1.0
        while top < CURVE_TOP and any(m.available_torque(top, v) > 0.0 for m in motors.values()):
            top += 1.0
        speed = [round(-top + CURVE_STEP * k, 3) for k in range(int(round(2 * top / CURVE_STEP)) + 1)]
        return _plain({"simulated": True, "v": v, "speed": speed, "joints": {
            j: {"torque": [m.available_torque(w, v) for w in speed], "limit": min(m.torque_peak, float(p[f"limits.{j}.torque"]))} for j, m in motors.items()}})

    @app.get("/api/punches")
    def get_punches():
        return _plain({"simulated": True, "punches": core.punches()})

    # ------------------------------------------------------------------ hits
    @app.get("/api/hits")
    def get_hits():
        return _plain(hits.listing())

    @app.get("/api/hits/{hid}")
    def get_hit(hid: str):
        return _plain(hits.detail(hid))

    @app.get("/api/hits/{hid}/data")
    def get_data(hid: str, channels: str = "", poses: bool = False, rate: str | None = None):
        return Response(hits.data(hid, channels, poses, rate), media_type="application/octet-stream")

    def named(name: str, ext: str) -> dict:
        safe = "".join(c if c.isascii() and (c.isalnum() or c in "-_.") else "_" for c in name)
        return {"Content-Disposition": f'attachment; filename="{safe}.{ext}"'}

    @app.get("/api/hits/{hid}/export.csv")
    def export_csv(hid: str, channels: str = "", rate: str | None = None, second: str | None = None):
        name, lines = hits.csv(hid, channels, rate, second)
        return StreamingResponse(lines, media_type="text/csv; charset=utf-8", headers=named(name, "csv"))

    @app.get("/api/hits/{hid}/export.json")
    def export_json(hid: str, second: str | None = None):
        name, body = hits.export(hid, second)
        return JSONResponse(body, headers=named(name, "json"))

    @app.post("/api/hits/{hid}/save")
    def save_hit(hid: str, body: dict = Body(...)):
        return _plain(hits.save(hid, body.get("label", "")))

    @app.post("/api/hits/{hid}/label")
    def label_hit(hid: str, body: dict = Body(...)):
        return _plain(hits.rename(hid, body.get("label")))

    @app.delete("/api/hits/{hid}")
    def delete_hit(hid: str):
        hits.delete(hid)
        return {"deleted": hid}

    # ------------------------------------------------------------------ the socket
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        if foreign(sock.headers):
            await sock.close(code=1008)
            return
        keyed = has_key(key, sock.headers, sock.cookies, sock.url.port)
        await sock.accept()
        c = Client(next(numbers))
        c.send(_plain({"type": "hello", "version": __version__, "simulated": True, "key": keyed, "frame_version": fr.VERSION,
                       "layout": fr.layout(), "tables": core.tables(), "engine": core.engine.info(), "limits": core.limits, "pad": core.pad}))
        hub.clients[c.no] = c

        async def write():
            while True:
                await c.wake.wait()
                c.wake.clear()
                if len(c.q) > BACKLOG:
                    await sock.close(code=1013)
                    return
                while c.q:
                    await sock.send_text(json.dumps(c.q.popleft(), separators=(",", ":"), allow_nan=False))
                data, c.frame = c.frame, None
                if data:
                    await sock.send_bytes(data)

        async def read():
            while True:
                m = await sock.receive()
                if m["type"] == "websocket.disconnect":
                    return
                why = command(c, m.get("text"), keyed)
                if why:
                    c.send({"type": "reply", "ok": False, **why})

        tasks = [asyncio.ensure_future(write()), asyncio.ensure_future(read())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            hub.clients.pop(c.no, None)
            for t in tasks:
                t.cancel()
            for t in await asyncio.gather(*tasks, return_exceptions=True):
                if isinstance(t, Exception) and not isinstance(t, (WebSocketDisconnect, RuntimeError, OSError)):
                    print(f"kinetica: socket: {type(t).__name__}: {t}")
            if c.details:
                core.want_details()
            if c.pressed:                                    # nobody is left to let go of it
                core.engine.command({"type": "press", "down": False})
            if not hub.clients:
                core.engine.command({"type": "jog", "v": [0, 0, 0]})     # a key held down in a window that has gone

    def command(c: Client, text, keyed: bool) -> dict | None:
        """Pass a command on. Returns what is wrong with it, or None."""
        if not isinstance(text, str) or len(text) > MESSAGE_MAX:
            return {"id": None, "command": None, "error": "a command is a short JSON text"}
        try:
            msg = json.loads(text)
        except (ValueError, RecursionError):
            return {"id": None, "command": None, "error": "a command is JSON"}
        if not isinstance(msg, dict):
            return {"id": None, "command": None, "error": "a command is a JSON object"}
        kind, i = msg.get("type"), msg.pop("id", None)
        where = {"id": i if isinstance(i, (int, str)) else None, "command": kind if isinstance(kind, str) else None}
        if not keyed:
            return {**where, "error": NO_KEY}
        if kind not in COMMANDS:
            return {**where, "error": f"unknown command {kind!r}"}
        if kind == "details":
            hz = msg.get("hz", 0)
            if isinstance(hz, bool) or not isinstance(hz, (int, float)) or not 0 <= hz <= DETAILS_HZ:
                return {**where, "error": f"hz is 0 to {DETAILS_HZ:g}"}
            c.details = float(hz)
            core.want_details()
            return None
        if kind == "press":
            c.pressed = msg.get("down") is True
        core.engine.command(msg, (c.no, where["id"]))
        return None

    # ------------------------------------------------------------------ files
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(HOSTS))
    if (web / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(web), html=True), name="web")
    else:
        @app.get("/", response_class=HTMLResponse)
        def placeholder():
            return PLACEHOLDER
    return app
