"""What a punch looked like, in numbers: the movement itself, measured on the arm as the live engine moved it.

    s = shoot("hook")            # tools/film.py: the punch thrown in the engine
    form(s)["bend"]              # deg, the elbow at impact

These are what can be held to what has been measured on boxers, and what python -m kinetica.tools.table puts in a table.
The sheets of tools/film.py are the other half: a number can be right and the punch wrong.
Every number is simulated.
"""
from __future__ import annotations

import math

import numpy as np

STILL = 1.0                # rad/s, slower than this on every joint is standing still
NEAR_HOME = 8.0            # deg
LAST = 5                   # control cycles before impact that speeds and directions are taken over


def form(s: dict) -> dict | None:
    """None: it did not land. From the button to the pull-back's end (there is none: from the button), and from there to impact:

    back_deg, back_m     how far the joint that turned most and the fist went into the pull-back; drop: how far the fist sank, m
    elbow_back           m, the elbow behind the shoulder at the end of it; elbow_out: beside it; elbow_low: below it
    poke                 m, how far the fist first went towards the target in the pull-back
    forward              m, how far the fist first went away from the target (a punch with no pull-back)
    t_back, t_throw, t   s to the end of the pull-back, from there to impact, and from the button to impact
    pause                s, the longest the arm stood still in between
    bend, pitch          deg at impact; opened: how far the elbow went on opening in the pad, deg left at the least
    shoulder, elbow      deg the upper arm and the elbow turned in the throw; w_shoulder, w_elbow: rad/s at impact, and top_ the fastest
    long, off_line       m of the throw, and how far the fist was off the straight line of it, as a share of that
    step                 how far shoulder and elbow were out of step: the largest difference of the shares of their way they had gone
    heading              unit vector, the way the fist went at impact: right, forwards, up
    elbow_up             m, the elbow above the fist at impact; level: m the fist rose or fell in the second half of the throw
    over                 m, how far above its landing the fist was at the highest
    fore_off             deg between the forearm, elbow to fist, and the way the fist went at impact: 0 is with the knuckles, 90 with its side
    t_home               s from the deepest place in the pad until every joint is within NEAR_HOME of where it began and stays there, None: not yet
    home_long            how many times the direct way the fist went for that; home_slow: m/s, its lowest speed between the pad and just before the end
    """
    if s["hit"] is None or s["info"] is None:
        return None
    q, w, f, e, t = np.degrees(s["q"]), s["w"], s["fist"], s["elbow"], s["t"]
    b, h, i = s["back"] or 0, s["hit"], s["info"]
    going = np.abs(w).max(1) > STILL
    first = int(np.argmax(going))
    pause = run = 0
    for g in going[first:h]:
        run = 0 if g else run + 1
        pause = max(pause, run)
    way = f[h] - f[b]
    long = float(np.linalg.norm(way))
    u = way / long
    rel = f[b:h + 1] - f[b]
    arm = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q[b:h + 1, :2], axis=0), axis=1))])
    opens = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(q[b:h + 1, 3])))])
    v = f[h] - f[h - LAST]
    half = f[b + (h - b) // 2:h + 1, 2]
    n = np.array(s["pad"].normal)
    deep = h + int(np.argmin(f[h:h + 40] @ n))
    there = np.abs(q - q[0]).max(1) < NEAR_HOME
    done = len(q) - int(np.argmin(there[::-1])) if there[-1] else None
    pace = np.linalg.norm(np.gradient(f, t, axis=0), axis=1)
    off = deep + int(np.argmax((f[deep:] - f[h]) @ n > 0.0))
    fore = f[h] - e[h]
    out = {"t_home": None, "home_long": None, "home_slow": None}
    if done and done > deep:
        out = {"t_home": float(t[done] - t[deep]), "home_long": float(np.linalg.norm(np.diff(f[deep:done + 1], axis=0), axis=1).sum() / np.linalg.norm(f[done] - f[deep])),
               "home_slow": float(pace[off:max(done - 10, off + 1)].min())}
    return {
        **out, "fore_off": float(np.degrees(np.arccos(np.clip(fore @ v / np.linalg.norm(fore) / np.linalg.norm(v), -1.0, 1.0)))),
        "elbow_out": float(e[b, 0]), "elbow_low": float(-e[b, 2]), "poke": float(max(((f[:b + 1] - f[0]) @ ((f[h] - f[0]) / np.linalg.norm(f[h] - f[0]))).max(), 0.0)),
        "back_deg": float(np.abs(q[b] - q[0]).max()), "back_m": float(np.linalg.norm(f[b] - f[0])), "drop": float(f[0, 2] - f[b, 2]), "elbow_back": float(-e[b, 1]),
        "forward": float(max(0.0, -((f[:h + 1] - f[0]) @ ((f[h] - f[0]) / np.linalg.norm(f[h] - f[0]))).min())),
        "t_back": float(t[b]), "t_throw": float(t[h] - t[b]), "t": float(t[h]), "pause": s["cycle"] * pause,
        "bend": float(math.degrees(i["q"][3])), "pitch": float(math.degrees(i["q"][0])), "opened": float(q[h:h + 30, 3].min()),
        "shoulder": float(arm[-1]), "elbow": float(opens[-1]), "w_shoulder": float(np.hypot(*w[h - LAST:h, :2].mean(0))), "w_elbow": float(abs(w[h - LAST:h, 3].mean())),
        "top_shoulder": float(np.hypot(w[b:h, 0], w[b:h, 1]).max()), "top_elbow": float(np.abs(w[b:h, 3]).max()),
        "long": long, "off_line": float(np.linalg.norm(rel - np.outer(rel @ u, u), axis=1).max() / long),
        "step": float(np.abs(arm / max(arm[-1], 1e-9) - opens / max(opens[-1], 1e-9)).max()),
        "heading": (v / np.linalg.norm(v)).tolist(), "elbow_up": float(e[h, 2] - f[h, 2]), "level": float(np.ptp(half)), "over": float(f[b:h + 1, 2].max() - f[h, 2]),
        "speed": i["speed"], "into": i["speed_normal"], "force": i["force"], "depth": i["depth"], "miss": i["miss"], "forearm": i["forearm_force"]}
