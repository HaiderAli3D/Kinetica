"""How often the motors change direction on the way to the pad, over a hundred and more strikes.

    python -m kinetica.tools.reversals                 # a table by kind of strike, about a minute
    python -m kinetica.tools.reversals --save out.json # every strike as well

A motor that swings between full torque one way and full torque the other many times in a few tens of
milliseconds is a control law sliding along its own switching line, not something a real drive does.
A reversal is counted when a joint's torque goes from past +SHARE of its limit to past -SHARE of it, or
back; a quick one follows the last within QUICK. A strike needs a few: draw back, stop, throw, and the
elbow once more. Every number is simulated.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SHARE = 0.25               # of the torque limit
QUICK = 0.020              # s
PUNCHES = ("press", "jab", "straight", "hook", "uppercut", "overhand", "body", "bodyhook", "hammer")


def reversals(tau, limit, dt: float, share: float = SHARE, quick: float = QUICK) -> tuple[int, int]:
    """(all, quick) reversals in one joint's torque, N.m, sampled every dt."""
    side, last, n, fast = 0, -math.inf, 0, 0
    for i in np.flatnonzero(np.abs(np.asarray(tau)) > share * limit):
        s = 1 if tau[i] > 0.0 else -1
        if side and s != side:
            n += 1
            fast += int((i - last) * dt < quick)
            last = int(i)
        side = s
    return n, fast


def cases() -> list[dict]:
    """The strikes looked at, the same every time."""
    rng = np.random.default_rng(22)
    out = [{"kind": "home", "uv": u} for u in [[0.0, 0.0], *rng.uniform(-0.13, 0.13, (15, 2)).round(3).tolist()]]
    pads = []
    while len(pads) < 40:
        p, turn, tilt = rng.uniform((-0.15, 0.30, -0.30), (0.25, 0.46, 0.30)), rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
        if math.hypot(*p) < 0.5:
            pads.append({"pos": p.round(3).tolist(), "turn": round(turn, 3), "tilt": round(tilt, 3)})
    out += [{"kind": "moved", "pad": p, "uv": [0.0, 0.0]} for p in pads[:30]]
    out += [{"kind": "punch", "punch": n} for n in PUNCHES]
    out += [{"kind": "punch", "punch": n, "pad": p} for p in pads[30:33] for n in PUNCHES]
    out += [{"kind": "500 W", "punch": n} for n in PUNCHES]
    out += [{"kind": "500 W", "uv": u} for u in rng.uniform(-0.12, 0.12, (6, 2)).round(3).tolist()]
    out += [{"kind": "500 W", "pad": p, "uv": [0.0, 0.0]} for p in pads[:8]]
    return out


def play(case: dict) -> dict:
    """One strike on a fresh arm: what it gave, and how often each motor changed direction before contact."""
    from ..engine.capture import joint
    from ..engine.engine import Engine
    e = Engine(background=False)
    send = lambda **m: e.command(m)
    if case["kind"] == "500 W":
        send(type="limits", max_power=500.0)
    if case.get("pad"):
        send(type="pad", **case["pad"])
    e.step(1200)
    e.take_hits()
    t_ask = e.t
    send(type="punch", name=case["punch"]) if case.get("punch") else send(type="strike", uv=case["uv"])
    for _ in range(300):
        e.step(20)
        hits = e.take_hits()
        if hits:
            break
    else:
        return {**case, "hit": False}
    h = hits[0]
    n = e.ring.count - int(round((e.t - h["t"]) / e.dt))     # the row of contact
    rows = e.ring.since(n - int(round(min(h["t"] - t_ask, 0.5) / e.dt)), n)
    tau = joint(rows, "tau_em")
    each = [reversals(tau[:, k], e.drive.limit[k], e.dt) for k in range(4)]
    step = np.abs(np.diff(tau, axis=0)).max() / e.dt if len(tau) > 1 else 0.0
    return {**case, "hit": True, "source": h["source"], "force": h["force"], "speed": h["speed_normal"], "miss": h["miss"], "predicted": h["predicted_force"],
            "land_time": h["t"] - t_ask, "reversals": sum(a for a, _ in each), "quick": sum(b for _, b in each), "joints": [a for a, _ in each],
            "rate": float(step)}


def _one_thread() -> None:
    os.environ["KINETICA_THREADS"] = "1"


def measure(which=None, workers: int | None = None) -> list[dict]:
    todo = [c for c in cases() if which is None or c["kind"] in which]
    with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 4) - 6), initializer=_one_thread) as pool:
        return list(pool.map(play, todo))


def table(rows: list[dict]) -> str:
    out = ["kind     strikes  hit | reversals: median  p90  max | quick: median  p90  max | force N  speed m/s | miss mm: median  p90  max"]
    for kind in [*dict.fromkeys(r["kind"] for r in rows), "all"]:
        r = [x for x in rows if kind in ("all", x["kind"])]
        g = [x for x in r if x["hit"]]
        q = lambda key, p, k=1.0: k * float(np.percentile([x[key] for x in g if x[key] is not None], p)) if g else math.nan
        out.append(f"{kind:8} {len(r):7d} {len(g):4d} | {q('reversals', 50):17.0f} {q('reversals', 90):4.0f} {q('reversals', 100):4.0f} | "
                   f"{q('quick', 50):13.0f} {q('quick', 90):4.0f} {q('quick', 100):4.0f} | {q('force', 50):7.0f} {q('speed', 50):10.2f} | "
                   f"{q('miss', 50, 1e3):15.1f} {q('miss', 90, 1e3):4.1f} {q('miss', 100, 1e3):4.1f}")
    return "\n".join(out)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--save", help="write every strike to this JSON file")
    a.add_argument("--kind", action="append", help="only this kind of strike")
    a = a.parse_args()
    rows = measure(a.kind)
    print("SIMULATED\n" + table(rows))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
