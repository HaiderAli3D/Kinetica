"""What every punch gives and how it moves, with both fists, in Unlimited and on the real supply, as tables in Markdown.

    python -m kinetica.tools.table             # the punches, Hit pad from guard and a fist driven in by hand, about half a minute
    python -m kinetica.tools.table --json F    # and the numbers in a file

Each is thrown by a cool arm at rest, four times with other sensor noise, and the middle of the four is given. A named punch has the
pad where it lands (Pad follows punch), the strike and the drag have the pad that is there at the start. Landing error: from the
pad's middle, or from where the hand was heading. The second table is the
movement itself, of one throw with the plain fist in Unlimited (tools/form.py). Every number is simulated, on the firm pad.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .reversals import PUNCHES

MOVES = (*PUNCHES, "strike", "drag")
LABEL = {"press": "Strike", "body": "Body straight", "bodyhook": "Body hook", "hammer": "Hammer fist", "strike": "Hit pad", "drag": "By hand"}
FISTS = ("plain", "gauntlet")
SEEDS = (1, 2, 3, 4)
MODES = ("unlimited", "real")


def _one_thread() -> None:
    os.environ["KINETICA_THREADS"] = "1"


def drive(e, T: float = 0.08, hz: float = 60.0) -> None:
    """A hand that drives the fist 60 mm into the middle of the pad in T seconds, and holds it there a moment."""
    a, b, t0, due = np.array(e.fist), e.aim_np - 0.06 * np.array(e.n), e.t, e.t
    while e.t - t0 < T + 0.25:
        if e.t >= due - 1e-9:
            e.command({"type": "goal", "pos": (a + (b - a) * min(1.0, (e.t - t0) / T)).tolist(), "drag": True})
            due += 1.0 / hz
        e.step(int(round(1e-3 / e.dt)))
    e.command({"type": "release"})


def throw(job: tuple) -> dict:
    """job: fist, power mode, move, noise seed."""
    from ..engine.engine import Engine
    from ..physics.params import Params
    fist, mode, move, seed = job
    p = Params.load()
    p.apply({"fist.fitted": fist, "sensor.seed": float(seed)})
    e = Engine(p, background=False)
    e.command({"type": "limits", "mode": mode})
    e.step(int(0.3 / e.dt))
    t0 = e.t
    if move == "drag":
        drive(e)
    else:
        e.command({"type": "strike"} if move == "strike" else {"type": "punch", "name": move})
    e.step(int(1.3 / e.dt))
    hits = [h for h in e.take_hits() if h["source"] == move]
    if not hits:
        return {"job": job, "hit": False}
    h = hits[0]
    aim = h["aim"] or [0.0, 0.0]
    return {"job": job, "hit": True, "t": h["t"] - t0, "speed": h["speed"], "force": h["force"], "depth": h["depth"], "miss": math.dist(h["land"], aim), "forearm": h["forearm_force"],
            "trips": [x["text"] for x in e.events if x["type"] == "trip"]}


def middle(rs: list) -> dict:
    """The one whose force is the middle of these throws, with the middle of each of the other numbers."""
    out = {k: float(np.median([r[k] for r in rs])) for k in ("speed", "force", "depth", "miss", "forearm", "t")}
    return {**out, "trips": sum(bool(r["trips"]) for r in rs), "hits": len(rs)}


def measure(seeds=SEEDS) -> dict:
    """{fist: {mode: {move: numbers, or None if it never landed}}}"""
    jobs = [(f, m, n, s) for f in FISTS for m in MODES for n in MOVES for s in seeds]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1), initializer=_one_thread) as pool:
        got = [r for r in pool.map(throw, jobs) if r["hit"]]
    out: dict = {f: {m: {} for m in MODES} for f in FISTS}
    for f, m, n in dict.fromkeys(j[:3] for j in jobs):
        rs = [r for r in got if r["job"][:3] == (f, m, n)]
        out[f][m][n] = middle(rs) if rs else None
    return out


def cell(r: dict | None) -> str:
    if r is None:
        return "no hit"
    return f"{r['speed']:.1f} | {r['force']:,.0f} | {1e3 * r['depth']:.0f} | {1e3 * r['t']:.0f} | {1e3 * r['miss']:.1f}"


def movement(name: str) -> dict | None:
    from .film import shoot
    from .form import form
    return form(shoot(name))


def moves() -> str:
    """The movement of every punch, a row each."""
    out = ["| Punch | Pull-back: joint, fist | Time to it | Then to impact | Elbow bend at impact | and at its deepest | Shoulder turns, at impact | Elbow turns, at impact | Off a straight line | Fist goes, at impact | Home again after | by a way of | and never slower than |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1), initializer=_one_thread) as pool:
        for n, m in zip(PUNCHES, pool.map(movement, PUNCHES)):
            x, y, z = m["heading"]
            way = ", ".join(f"{abs(100 * v):.0f} % {w}" for v, w in ((x, "right" if x > 0 else "left"), (y, "forwards" if y > 0 else "back"), (z, "up" if z > 0 else "down")) if abs(v) > 0.15)
            back = f"{m['back_deg']:.0f} deg, {100 * m['back_m']:.0f} cm" if m["back_deg"] > 1.0 else "none"
            out.append(f"| {LABEL.get(n, n.capitalize())} | {back} | {1e3 * m['t_back']:.0f} ms | {1e3 * m['t_throw']:.0f} ms | {m['bend']:.0f} deg | {m['opened']:.0f} deg | {m['shoulder']:.0f} deg, {m['w_shoulder']:.0f} rad/s |"
                       f" {m['elbow']:.0f} deg, {m['w_elbow']:.0f} rad/s | {100 * m['off_line']:.0f} % | {way} | {1e3 * m['t_home']:.0f} ms | {m['home_long']:.2f} times the direct one | {m['home_slow']:.1f} m/s |")
    return "\n".join(out)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--json", metavar="FILE", help="write the numbers there too")
    a = a.parse_args()
    d = measure()
    print("SIMULATED, firm pad")
    for f in FISTS:
        for m in MODES:
            print(f"\n{f}, {m}\n| Move | Speed m/s | Force N | Stops in mm | Lands after ms | Landing error mm |\n| --- | --- | --- | --- | --- | --- |")
            for n in MOVES:
                print(f"| {LABEL.get(n, n.capitalize())} | {cell(d[f][m][n])} |")
    print(f"\nThe movement, plain fist, unlimited\n{moves()}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)


if __name__ == "__main__":
    main()
