"""What must hold whatever arm is in config/: it moves, hits, comes home, keeps to its locks and shows itself. Simulated.

    python -m pytest kinetica/tests/test_public.py -q
"""
import json
import math
import threading
import time

import httpx
import numpy as np
import pytest
import uvicorn

from kinetica.__main__ import free_port
from kinetica.engine.engine import Engine
from kinetica.physics.model import ARM_BODIES, _parts, bodies, join
from kinetica.physics.params import CONFIG_DIR, JOINTS, Params
from kinetica.server.app import create_app

STYLES = [n for n in json.loads((CONFIG_DIR / "strikes.json").read_text(encoding="utf-8"))["punches"] if n != "press"]


def run(e: Engine, seconds: float) -> None:
    e.step(round(seconds / e.dt))


def broken(e: Engine) -> list:
    return [x for x in e.events if x["type"] in ("error", "recovered", "rebuilt")]


def test_the_bodies_are_the_sum_of_their_parts():
    for fist in ("plain", "gauntlet"):
        p = Params.load()
        p.set("fist.fitted", fist)
        for name, b in bodies(p).items():
            s = join([q for q in _parts(p) if q["body"] == name])
            assert b["mass"] == pytest.approx(s["mass"], rel=1e-3) and np.allclose(b["com"], s["com"], atol=1e-4), (fist, name)
            assert np.allclose(b["inertia"], s["inertia"], atol=2e-3 * np.trace(s["inertia"])), (fist, name)


def test_every_part_that_is_drawn_is_there():
    assets = CONFIG_DIR.parent / "assets"
    m = json.loads((assets / "model_map.json").read_text(encoding="utf-8"))
    assert set(m["bodies"]) == {"base", *ARM_BODIES}
    drawn = [x for b in m["bodies"].values() for x in b["meshes"]]
    assert {x["joint"] for x in drawn if x["joint"]} == set(JOINTS) and {x["tool"] for x in drawn if x["tool"]} == {"plain", "gauntlet"}
    for x in drawn:
        assert (assets / x["file"]).read_bytes()[:4] == b"glTF", x["name"]


@pytest.mark.parametrize("name", STYLES)
def test_a_punch_lands_at_its_own_pad_and_comes_home(name):
    e = Engine(background=False)
    run(e, 0.3)
    e.command({"type": "punch", "name": name, "pad": True})
    hits = []
    for _ in range(50):
        run(e, 0.05)
        hits += e.take_hits()
    assert [h["source"] for h in hits] == [name] and hits[0]["force"] > 400.0, (name, hits and hits[0]["force"], list(e.events)[-3:])
    assert max(abs(a - b) for a, b in zip(e.q, e.poses["guard"])) < 0.05 and not broken(e)


def test_a_punch_out_of_reach_is_thrown_all_the_same():
    e = Engine(background=False)
    e.command({"type": "pad", "pos": [0.0, 1.5, 0.0], "normal": [0.0, -1.0, 0.0]})
    run(e, 0.3)
    e.command({"type": "punch", "name": "straight", "pad": False})
    start, far = np.array(e.fist), 0.0
    for _ in range(100):
        run(e, 0.01)
        far = max(far, float(e.fist[1] - start[1]))
    assert far > 0.1 and not e.take_hits() and [x for x in e.events if x["type"] == "miss"] and not broken(e)


def test_a_hand_that_waves_about_never_makes_the_arm_strike():
    e, rng = Engine(background=False), np.random.default_rng(3)
    run(e, 0.3)
    n, face = np.array(e.n), np.array(e.face)
    a = p = np.array(e.fist)
    for k in range(360):
        if k % 7 == 0:
            a = rng.uniform((-0.25, 0.1, -0.4), (0.3, 0.42, 0.25))
        p = p + 0.45 * (a - p)
        e.command({"type": "goal", "pos": (p + max(e.fist_r + 0.02 - float((p - face) @ n), 0.0) * n).tolist(), "drag": True})
        run(e, 1.0 / 60.0)
        assert e.seq is None, k
    assert not e.take_hits() and not broken(e)


def test_a_locked_motor_stands_while_the_others_move_the_fist():
    e, rng = Engine(background=False), np.random.default_rng(2)
    run(e, 0.3)
    e.command({"type": "lock", "joint": "rotation", "on": True})
    at, start, went, off = e.q[2], np.array(e.fist), 0.0, 0.0
    a = p = start
    for k in range(120):
        if k % 12 == 0:
            a = rng.uniform((-0.15, 0.12, -0.4), (0.3, 0.36, 0.1))
        p = p + 0.2 * (a - p)
        e.command({"type": "goal", "pos": p.tolist(), "drag": True})
        run(e, 1.0 / 60.0)
        off, went = max(off, abs(e.q[2] - at)), max(went, float(np.linalg.norm(np.array(e.fist) - start)))
    assert went > 0.15 and off < math.radians(0.05) and not broken(e)


def test_the_window_gets_its_scene_and_only_the_key_may_command(tmp_path):
    app, port = create_app(data_dir=tmp_path), free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        end = time.monotonic() + 20
        while not server.started and time.monotonic() < end:
            time.sleep(0.02)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20) as c:
            scene = c.get("/api/scene").json()
            assert all(c.get(x["url"]).status_code == 200 for b in scene["meshes"].values() for x in b)
            assert c.get("/").status_code == 200 and c.get("/api/state").json()["key"] is False
            assert c.post("/api/fist", json={"name": "gauntlet"}).status_code in (401, 403)
            assert c.post("/api/fist", json={"name": "gauntlet"}, headers={"X-Kinetica-Key": app.state.key}).json()["fist"] == "gauntlet"
    finally:
        server.should_exit = True
        thread.join(15)
