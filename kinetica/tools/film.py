"""A contact sheet of a punch: ten moments from guard through the pull-back, the throw and the blow to guard again, seen from the robot's right
side and from above.

    python -m kinetica.tools.film                     # every punch and Strike, into docs/kinetica/punches/
    python -m kinetica.tools.film hook jab            # only these
    python -m kinetica.tools.film hook --mode real --fist gauntlet --pad 0.1,0.42,0 --out DIR

The punch is thrown in the live engine, so the sheet shows what the arm did and not what was planned. Numbers alone do not say whether a
punch looks like the punch it is named after: look at the sheets after every change to config/strikes.json. The arm is the thick line from
the shoulder over the elbow to the fist (that is drawn as wide as it touches), the thin line is the fist's whole way: orange into the pull-back,
blue the throw, grey the way home. Needs only numpy; with Pillow installed the writing is finer. Every number is simulated.
"""
from __future__ import annotations

import argparse
import math
import struct
import zlib
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "docs" / "kinetica" / "punches"
SIZE, FINE = 216, 3                                   # pixels a picture is wide, and how many times finer it is drawn
WIDE = 1.12                                           # m a picture is wide
HEAD, FOOT, GAP = 58, 40, 6                           # pixels
INK, SOFT, POST, PAD, FACE = (0.10, 0.11, 0.13), (0.62, 0.64, 0.67), (0.86, 0.87, 0.88), (0.80, 0.90, 0.82), (0.15, 0.55, 0.30)
BACK, THROW, HOME, FIST = (0.93, 0.55, 0.13), (0.13, 0.40, 0.90), (0.66, 0.68, 0.72), (0.86, 0.20, 0.18)
VIEWS = (("side", 1, 2, -0.42, -0.62), ("above", 0, 1, -0.56, -0.36))        # the two axes, and the least of each that is seen, m
LETTERS = {                                           # 5 x 7, a row in every two hex digits
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F", "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E", "6": "0608101E11110E",
    "7": "1F010204080808", "8": "0E11110E11110E", "9": "0E11110F01020C", "A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E", "D": "1C12111111121C",
    "E": "1F10101E10101F", "F": "1F10101E101010", "G": "0E11101711110F", "H": "1111111F111111", "I": "0E04040404040E", "J": "0702020202120C", "K": "11121418141211",
    "L": "1010101010101F", "M": "111B1515111111", "N": "11111915131111", "O": "0E11111111110E", "P": "1E11111E101010", "Q": "0E11111115120D", "R": "1E11111E141211",
    "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E", "V": "11111111110A04", "W": "11111115151B11", "X": "11110A040A1111", "Y": "1111110A040404",
    "Z": "1F01020408101F", ".": "00000000000C0C", ",": "0000000C040408", "-": "0000001F000000", "/": "00010204081000", "%": "18190204081303", ":": "000C0C000C0C00",
    "(": "02040808080402", ")": "08040202020408"}


class Canvas:
    """A picture drawn FINE times finer than it is written."""

    def __init__(self, w: int, h: int):
        self.a = np.ones((h * FINE, w * FINE, 3))

    def _paint(self, cover, x0: int, y0: int, colour) -> None:
        part = self.a[y0:y0 + cover.shape[0], x0:x0 + cover.shape[1]]
        part += cover[:, :, None] * (np.array(colour) - part)

    def line(self, p, q, wide: float, colour, clip=None) -> None:
        """A line with round ends, `wide` pixels thick. clip: (x, y, w, h) it stays inside."""
        p, q, r = np.array(p) * FINE, np.array(q) * FINE, 0.5 * wide * FINE
        cx, cy, cw, ch = [v * FINE for v in clip] if clip else (0, 0, self.a.shape[1], self.a.shape[0])
        x0, y0 = max(int(min(p[0], q[0]) - r - 1), cx), max(int(min(p[1], q[1]) - r - 1), cy)
        x1, y1 = min(int(max(p[0], q[0]) + r + 2), cx + cw), min(int(max(p[1], q[1]) + r + 2), cy + ch)
        if x1 <= x0 or y1 <= y0:
            return
        X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        d = q - p
        t = np.clip(((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / max(float(d @ d), 1e-9), 0.0, 1.0)
        self._paint(np.clip(r + 0.5 - np.hypot(X - p[0] - t * d[0], Y - p[1] - t * d[1]), 0.0, 1.0), x0, y0, colour)

    def patch(self, points, colour, clip) -> None:
        """The convex shape round these points."""
        P = np.array(points) * FINE
        c = P.mean(0)
        hull, start = [], P[np.argmin(P[:, 0])]
        at = start
        while True:                                          # gift wrapping: a handful of points
            hull.append(at)
            nxt = P[0] if not np.allclose(P[0], at) else P[1]
            for v in P:
                side = (nxt - at)[0] * (v - at)[1] - (nxt - at)[1] * (v - at)[0]
                if side < -1e-9 or abs(side) <= 1e-9 and np.linalg.norm(v - at) > np.linalg.norm(nxt - at):
                    nxt = v
            at = nxt
            if np.allclose(at, start) or len(hull) > len(P):
                break
        x, y, w, h = [v * FINE for v in clip]
        X, Y = np.meshgrid(np.arange(x, x + w) + 0.5, np.arange(y, y + h) + 0.5)
        inside = np.ones(X.shape, dtype=bool)
        for a, b in zip(hull, hull[1:] + hull[:1]):
            s = (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]
            inside &= ((b - a)[0] * (Y - a[1]) - (b - a)[1] * (X - a[0])) * (1.0 if s >= 0.0 else -1.0) >= 0.0
        self._paint(inside.astype(float), x, y, colour)

    def done(self) -> np.ndarray:
        h, w, _ = self.a.shape
        return np.round(255.0 * self.a.reshape(h // FINE, FINE, w // FINE, FINE, 3).mean((1, 3))).astype(np.uint8)


def write_text(img: np.ndarray, words: list) -> np.ndarray:
    """words: [(x, y, text, height in pixels, colour)]."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        for x, y, text, high, colour in words:
            d.text((x, y), text, font=ImageFont.load_default(high), fill=tuple(int(255 * c) for c in colour))
        return np.array(im)
    except (ImportError, TypeError):                         # no Pillow, or one too old to size its own font
        img = img.copy()
        for x, y, text, high, colour in words:
            k = max(high // 9, 1)
            for ch in text.upper():
                rows = bytes.fromhex(LETTERS.get(ch, "00000000000000"))
                for i, r in enumerate(rows):
                    for j in range(5):
                        if r >> (4 - j) & 1:
                            img[y + k * (i + 1):y + k * (i + 2), x + k * j:x + k * (j + 1)] = [int(255 * c) for c in colour]
                x += 6 * k
        return img


def save_png(path: Path, img: np.ndarray) -> None:
    h, w, _ = img.shape
    rows = np.hstack([np.zeros((h, 1), dtype=np.uint8), img.reshape(h, 3 * w)]).tobytes()
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------------- the punch
def shoot(name: str, mode: str = "unlimited", fist: str = "plain", pad=None, after: float = 0.45, limits=None, **params) -> dict:
    """The punch thrown in the engine by an arm at rest in guard: rows of every control cycle from the button to `after` s past the blow.
    t s, q (n, 4) rad, w, fist and elbow (n, 3) m; back and hit, the rows where the pull-back ends and where the fist lands; the hit's numbers. limits: any of the `limits` command's fields; params: parameters."""
    from ..engine.engine import Engine
    from ..physics.params import Params
    p = Params.load()
    p.apply({"fist.fitted": fist, **params})
    e = Engine(p, background=False)
    e.command({"type": "limits", "mode": mode, **(limits or {})})
    if pad:
        e.command({"type": "pad", **pad})
    e.step(int(0.3 / e.dt))
    e.take_hits()
    e.command({"type": "punch", "name": name})
    t0, T, back, hit = e.t, [], None, None
    while e.t - t0 < 1.6 and (hit is None or e.t - T[hit][0] < after):
        T.append((e.t, *e.q, *e.w, *e.fist, *e.d.xpos[e.fore]))
        r = e.seq
        if hit is None and r and r["stage"] == "throw":
            if r["throw"] and e._path and r["throw"].apex and back is None and e._path["t"] >= r["throw"].timed.t[r["throw"].apex]:
                back = len(T) - 1
            if r["touched"]:
                hit = len(T) - 1
        e.step(e.every)
    A, hits, g = np.array(T), e.take_hits(), p.group("geometry")
    return {"name": name, "label": e.punches[name]["label"], "mode": mode, "fist_name": fist, "t": A[:, 0] - t0, "q": A[:, 1:5], "w": A[:, 5:9], "fist": A[:, 9:12], "elbow": A[:, 12:15],
            "back": back, "hit": hit, "info": hits[0] if hits else None, "pad": e.pad, "cycle": p["engine.control_every"], "events": [x["text"] for x in e.events], "fist_wide": 2.0 * g["fist_collision_radius"],
            "post": [(g["post_x"], g["post_y"], g["post_top_z"]), (g["post_x"], g["post_y"], g["post_bottom_z"])], "post_wide": g["post_section"]}


def moments(s: dict) -> list:
    """[(row, what it is)], ten of them."""
    n, back, hit = len(s["t"]), s["back"], s["hit"]
    if hit is None:
        return [(int(i), "no hit") for i in np.linspace(0, n - 1, 10)]
    deep = hit + int(np.argmax((s["fist"][hit:hit + 25] - s["fist"][hit]) @ -np.array(s["pad"].normal)))
    if back:
        first = [(0, "guard"), (back // 2, "drawing back"), (back, "pull-back"), *[(back + int(k * (hit - back)), "throw") for k in (0.35, 0.62, 0.84)]]
    else:
        first = [(0, "guard"), *[(int(k * hit), "throw") for k in (0.3, 0.5, 0.66, 0.8, 0.91)]]
    away = np.abs(s["q"] - s["q"][0]).max(1) > 0.14          # rad: not home yet
    home = n - int(np.argmax(away[::-1])) if away[deep:].any() and not away[-1] else n
    return [*first, (hit, "impact"), (deep, "deepest"), (min(deep + (home - deep) // 2, n - 1), "on the way back"), (n - 1, "guard again" if np.abs(s["q"][-1] - s["q"][0]).max() < 0.1 else "after")]


def sheet(s: dict) -> np.ndarray:
    M = moments(s)
    w, h = len(M) * (SIZE + GAP) + GAP, HEAD + 2 * (SIZE + GAP) + FOOT
    c, words = Canvas(w, h), []
    pad = s["pad"]
    from ..physics.target import _face_axes
    n = np.array(pad.normal)
    ax = _face_axes(n)
    face = [np.array(pad.pos) + pad.half_size * (u * ax[0] + v * ax[1]) for u, v in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    box = face + [v - pad.thickness * n for v in face]
    back, hit = s["back"] or 0, s["hit"] if s["hit"] is not None else len(s["t"]) - 1
    for i, (row, what) in enumerate(M):
        for j, (_, a, b, a0, b0) in enumerate(VIEWS):
            x0, y0 = GAP + i * (SIZE + GAP), HEAD + j * (SIZE + GAP)
            clip = (x0, y0, SIZE, SIZE)
            at = lambda v: (x0 + SIZE * (v[a] - a0) / WIDE, y0 + SIZE * (1.0 - (v[b] - b0) / WIDE))
            k = SIZE / WIDE
            c.patch([(x0, y0), (x0 + SIZE, y0), (x0, y0 + SIZE), (x0 + SIZE, y0 + SIZE)], (0.975, 0.977, 0.98), clip)
            c.line(at(s["post"][0]), at(s["post"][1]), s["post_wide"] * k, POST, clip)
            c.patch([at(v) for v in box], PAD, clip)
            for u, v in zip(face, face[1:] + face[:1]):
                c.line(at(u), at(v), 2.0, FACE, clip)
            F = s["fist"]
            for first, last, colour in ((hit, len(F) - 1, HOME), (0, back, BACK), (back, hit, THROW)):
                for r in range(first, last, 2):
                    c.line(at(F[r]), at(F[min(r + 2, last)]), 1.6, colour, clip)
            e, f = s["elbow"][row], F[row]
            c.line(at((0, 0, 0)), at(e), 0.05 * k, INK, clip)
            c.line(at(e), at(f), 0.042 * k, INK, clip)
            c.line(at(f), at(f), s["fist_wide"] * k, FIST, clip)
            for v in ((0.0, 0.0, 0.0), e):
                c.line(at(v), at(v), 0.024 * k, (1.0, 1.0, 1.0), clip)
        q = np.degrees(s["q"][row])
        words += [(GAP + i * (SIZE + GAP) + 2, 24, f"{1e3 * s['t'][row]:.0f} ms, {what}", 13, INK),
                  (GAP + i * (SIZE + GAP) + 2, 40, f"elbow {q[3]:.0f}, pitch {q[0]:.0f}", 13, INK)]
    v = s["info"]
    said = (f"{v['speed']:.1f} m/s at impact, {v['force']:.0f} N peak stopping in {1e3 * v['depth']:.0f} mm, lands {1e3 * s['t'][s['hit']]:.0f} ms after the button" if v else f"no hit: {', '.join(s['events'])}")
    words += [(GAP, 4, f"{s['label']}   SIMULATED, {'Real supply' if s['mode'] == 'real' else s['mode'].capitalize()}, {s['fist_name']} fist, firm pad: {said}", 15, INK),
              (GAP, h - FOOT + 6, "Upper row: from the robot's right side. Lower row: from above, forwards is up. Angles in degrees: elbow 0 is straight, pitch 0 hangs down and 90 is level.", 13, INK),
              (GAP, h - FOOT + 22, "The fist's way: orange into the pull-back, blue the throw, grey the way home. Green is the pad, light grey the post.", 13, INK)]
    return write_text(c.done(), words)


def main() -> None:
    from ..engine.engine import CONFIG
    import json
    names = list(json.loads((CONFIG / "strikes.json").read_text(encoding="utf-8"))["punches"])
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("punch", nargs="*", help=f"{', '.join(names)}. None: all of them")
    a.add_argument("--mode", default="unlimited", choices=("unlimited", "real"))
    a.add_argument("--fist", default="plain", choices=("plain", "gauntlet"))
    a.add_argument("--pad", help="x,y,z of the pad's face in m, and turn,tilt in degrees after it if need be. Not given: where the punch lands")
    a.add_argument("--out", type=Path, default=OUT)
    a = a.parse_args()
    pad = None
    if a.pad:
        v = [float(x) for x in a.pad.split(",")]
        pad = {"pos": v[:3], "turn": math.radians(v[3]) if len(v) > 3 else 0.0, "tilt": math.radians(v[4]) if len(v) > 4 else 0.0}
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.punch or names:
        if name not in names:
            raise SystemExit(f"unknown punch {name}: {', '.join(names)}")
        s = shoot(name, a.mode, a.fist, pad)
        f = a.out / f"{name}{'' if a.mode == 'unlimited' else '_' + a.mode}{'' if a.fist == 'plain' else '_' + a.fist}{'_moved' if pad else ''}.png"
        save_png(f, sheet(s))
        print(f"SIMULATED {s['label']}: {f}")


if __name__ == "__main__":
    main()
