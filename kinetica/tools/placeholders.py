"""Build the placeholder arm: cylinders, tubes and boxes with made-up weights, so that Kinetica runs without anybody's CAD.

    python -m kinetica.tools.placeholders            # after a change to [geometry] in config/arm.toml or to parts() below

Every part is a few simple solids. From the same solids come what the window shows and what the physics weighs:

    assets/meshes/*.glb, assets/model_map.json    the shapes, one file a part
    config/cad_arm.json                           the parts' masses, and the outline of forearm and elbow for contact
    config/arm.toml                               the numbers of [body.<joint>] and the two fists

To put your own arm in, change the lengths in config/arm.toml, then the solids here, or write the same four outputs from your CAD.
Frames: metres, x right, y forward, z up, arm hanging. The shoulder's centre is the origin, the elbow's axis for the forearm.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from ..physics.model import join
from ..physics.params import CONFIG_DIR, JOINTS, Params
from .glb import crease, weld, write_glb

ASSETS = CONFIG_DIR.parent / "assets"
SOURCE = "placeholders"
SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
SIDES = 56                                       # of a round solid
BODIES = ("base", "bracket_a", "bracket_b", "upper_arm", "forearm")
MOVES = dict(zip(BODIES[1:], JOINTS))            # body: the joint that turns it
LOOK = {"motor": (0.3, 0.5), "printed": (0.0, 0.75), "frame": (0.4, 0.5), "extrusion": (0.6, 0.4)}      # metallic, roughness
JOINT_COLOR = {"pitch": "#e08a70", "abduction": "#d9b45a", "rotation": "#62c3a2", "elbow": "#6aa9e9"}
COLOR = {"printed": "#2f343c", "frame": "#8b919b", "extrusion": "#b9bec7"}


# ---------------------------------------------------------------------- solids: volume, centre, inertia per kg, triangles
def box(low, high) -> dict:
    lo, hi = np.array(low, float), np.array(high, float)
    s = hi - lo
    P = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * s + lo
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    T = [P[[a, b, c]] for a, b, c, d in F] + [P[[a, c, d]] for a, b, c, d in F]
    return {"volume": s.prod(), "com": (lo + hi) / 2, "unit": np.diag((s @ s - s * s) / 12.0), "tris": np.array(T), "low": lo, "high": hi}


def rod(axis: str, r: float, start: float, end: float, at=(0.0, 0.0, 0.0), edge: float = 0.0) -> dict:
    """A cylinder along x, y or z from start to end, through at. edge: bevel of its rims."""
    k = "xyz".index(axis)
    a, b, c = np.eye(3)[k], np.eye(3)[(k + 1) % 3], np.eye(3)[(k + 2) % 3]
    t = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    ring = lambda radius, h: np.array(at) * (1 - a) + a * h + radius * (np.cos(t)[:, None] * b + np.sin(t)[:, None] * c)
    e = min(edge, r / 2, (end - start) / 2)
    levels = [(r - e, start), (r, start + e), (r, end - e), (r - e, end)] if e else [(r, start), (r, end)]
    rings, T = [ring(*x) for x in levels], []
    n = np.roll(np.arange(SIDES), -1)
    for lo, hi in zip(rings, rings[1:]):
        T += [np.stack([lo, lo[n], hi[n]], 1), np.stack([lo, hi[n], hi], 1)]
    for q, h, turn in ((rings[0], start, -1), (rings[-1], end, 1)):
        mid = np.broadcast_to(np.array(at) * (1 - a) + a * h, q.shape)
        T.append(np.stack([mid, q, q[n]] if turn > 0 else [mid, q[n], q], 1))
    length, com = end - start, np.array(at) * (1 - a) + a * (start + end) / 2
    I = np.full(3, (3 * r * r + length ** 2) / 12.0)
    I[k] = r * r / 2
    half = np.where(np.eye(3)[k] > 0, length / 2, r)
    return {"volume": np.pi * r * r * length, "com": com, "unit": np.diag(I), "tris": np.concatenate(T), "low": com - half, "high": com + half}


# ---------------------------------------------------------------------- the arm
def parts(g: dict) -> list[dict]:
    """Every part: name, title, body, kind, mass (kg) and its solids, in the frame of its body. g: the [geometry] group."""
    l1, l2 = g["upper_arm_length"], g["forearm_length"]
    r, h = g["motor_diameter"] / 2, g["motor_depth"] / 2
    px, py, ps, zb, zt = g["post_x"], g["post_y"], g["post_section"] / 2, g["post_bottom_z"], g["post_top_z"]
    t, w, bs = g["bracket_thickness"], g["bracket_width"] / 2, g["base_size"] / 2
    mx, my, mz = g["pitch_motor_x"], g["abduction_motor_y"], -g["pos_rotation_motor"]
    tube, bar = g["extrusion_section"] / 2, 0.8 * g["extrusion_section"] / 2
    fist, rim = g["fist_size"] / 2, 0.004
    under = r + 0.012                                                # what turns with the forearm passes under the elbow motor
    out = []

    def part(name, title, body, kind, mass, *solids, tool=None, joint=None):
        out.append({"name": name, "title": title, "body": body, "kind": kind, "mass": mass, "solids": solids, "tool": tool, "joint": joint})

    part("BASE", "Base", "base", "frame", 5.0, box((px - bs, py - bs, zb - g["base_thickness"]), (px + bs, py + bs, zb)))
    part("post", "Post", "base", "frame", 5.0, box((px - ps, py - ps, zb), (px + ps, py + ps, zt)))
    part("shoulder_mount", "Shoulder mount", "base", "printed", 0.4, box((px + ps, -w, -w), (mx - h, w, w)))
    part("pitch_motor", "Pitch motor", "base", "motor", 1.1, rod("x", r, mx - h, mx + h, edge=rim), joint="pitch")

    part("bracket_a", "Bracket A", "bracket_a", "printed", 0.18,
         rod("x", 0.8 * r, mx + h, mx + h + t), box((mx + h + t, my - h, -0.5 * r), (-0.8 * r, my + h, 0.5 * r)))
    part("abduction_motor", "Abduction motor", "bracket_a", "motor", 1.1, rod("y", r, my - h, my + h, edge=rim), joint="abduction")

    part("bracket_b", "Bracket B", "bracket_b", "printed", 0.30,
         rod("y", 0.8 * r, my + h, my + h + t), box((-0.6 * r, my + h, mz + h), (0.6 * r, my + h + t, 0.0)), box((-0.6 * r, -0.6 * r, mz + h), (0.6 * r, my + h + t, mz + h + t)))
    part("rotation_motor", "Rotation motor", "bracket_b", "motor", 1.1, rod("z", r, mz - h, mz + h, edge=rim), joint="rotation")

    part("top_adapter", "Upper flange", "upper_arm", "printed", 0.10, rod("z", 0.8 * r, mz - h - t, mz - h))
    low, high = g["pos_upper_extrusion"] + g["upper_extrusion_length"] / 2, g["pos_upper_extrusion"] - g["upper_extrusion_length"] / 2
    part("upper_extrusion", "Upper arm tube", "upper_arm", "extrusion", 0.12, rod("z", tube, -low, -high))
    part("elbow_mount", "Elbow housing", "upper_arm", "printed", 0.15, box((-h, -0.5 * r, -l1 + 0.8 * r), (h, 0.5 * r, -l1 + r + 0.03)))
    part("elbow_motor", "Elbow motor", "upper_arm", "motor", 1.1, rod("x", r, -h, h, at=(0, 0, -l1), edge=rim), joint="elbow")

    part("forearm_adapter", "Forearm bracket", "forearm", "printed", 0.17,
         rod("x", 0.7 * r, h, h + t), box((h, -bar, -under - t), (h + t, bar, 0.0)), box((-bar, -bar, -under - t), (h, bar, -under)))
    low, high = g["pos_fore_extrusion"] + g["fore_extrusion_length"] / 2, g["pos_fore_extrusion"] - g["fore_extrusion_length"] / 2
    part("fore_extrusion", "Forearm tube", "forearm", "extrusion", 0.12, rod("z", bar, -low, -high))
    part("plain_fist", "Plain fist", "forearm", "printed", 0.50, rod("z", fist, -l2 - fist, -l2 + fist, edge=0.012), rod("z", 0.6 * fist, -l2 + fist, -low), tool="plain")
    knuckle = [rod("x", 0.3 * fist, -fist, fist, at=(0, y * fist, -l2 - fist)) for y in (-0.5, 0.5)]
    part("gauntlet_fist", "Gauntlet fist", "forearm", "printed", 0.55, box((-fist, -0.9 * fist, -l2 - fist), (fist, 0.9 * fist, -l2 + fist)), *knuckle,
         rod("z", 0.8 * fist, -l2 + fist, -low), tool="gauntlet")
    return out


def rigid(q: dict) -> dict:
    """A part's mass over its solids by their volume: mass, com and inertia about it."""
    volume = sum(s["volume"] for s in q["solids"])
    return join([{"mass": (m := q["mass"] * s["volume"] / volume), "com": s["com"], "inertia": m * s["unit"]} for s in q["solids"]])


def outline(arm: list[dict], g: dict) -> tuple[list, list]:
    """What contact sees: four boxes down the forearm (engine/roll.c counts on four), and the elbow motor as a cylinder about its axis."""
    of = {q["name"]: q["solids"] for q in arm}

    def band(name, solids, fist=None):
        return {"name": name, "fist": fist, "low": np.round(np.min([s["low"] for s in solids], 0), 4).tolist(), "high": np.round(np.max([s["high"] for s in solids], 0), 4).tolist()}

    boxes = [band("hub", of["forearm_adapter"][:1]), band("socket", of["forearm_adapter"][1:]), band("bar", of["fore_extrusion"])]
    boxes += [band("wrist", of[f"{t}_fist"][-1:], t) for t in ("plain", "gauntlet")]
    m = of["elbow_motor"][0]
    return boxes, [{"name": "motor", "radius": g["motor_diameter"] / 2, "from": float(m["low"][0]), "to": float(m["high"][0])}]


def numbers(text: str, tables: dict[str, dict]) -> str:
    """arm.toml with the values of these tables put in, line by line. Everything else stays as it is."""
    out, table = [], None
    for line in text.split("\n"):
        if m := re.match(r"\[(.+?)\]", line):
            table = m[1]
        elif (m := re.match(r"(\w+)( = \{ v = )([^,]+)", line)) and m[1] in tables.get(table, {}):
            line = f"{m[1]}{m[2]}{tables[table][m[1]]:.6g}{line[m.end():]}"
        out.append(line)
    return "\n".join(out)


def run(config: Path = CONFIG_DIR, assets: Path = ASSETS, log=print) -> None:
    there = json.loads((assets / "model_map.json").read_text(encoding="utf-8")) if (assets / "model_map.json").exists() else {}
    if there and there.get("source") != SOURCE:
        raise SystemExit(f"{assets} holds a real model, not placeholders. Move it away first")
    g = Params.load(config / "arm.toml").group("geometry")
    arm = parts(g)
    for q in arm:
        q["rigid"] = rigid(q)

    meshes = assets / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    bodies, total, size = {b: {"meshes": []} for b in BODIES}, 0, 0
    for q in arm:
        verts, faces = weld(np.concatenate([s["tris"] for s in q["solids"]]))
        verts, faces, normals = crease(verts, faces)
        color, (metallic, roughness) = JOINT_COLOR.get(q["joint"]) or COLOR[q["kind"]], LOOK[q["kind"]]
        n = write_glb(meshes / f"{q['name']}.glb", verts, faces, color=color, metallic=metallic, roughness=roughness, name=q["name"], normals=normals)
        total, size = total + len(faces), size + n
        bodies[q["body"]]["meshes"].append({
            "name": q["name"], "file": f"meshes/{q['name']}.glb", "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0], "scale": 1.0, "color": color,
            "metallic": metallic, "roughness": roughness, "triangles": len(faces), "vertices": len(verts), "bytes": n,
            "bounds": [np.round(verts.min(0), 6).tolist(), np.round(verts.max(0), 6).tolist()], "kind": q["kind"], "title": q["title"],
            "material": "placeholder", "tool": q["tool"], "joint": q["joint"], "mass": q["mass"], "com": np.round(q["rigid"]["com"], 5).tolist()})
    write = lambda path, data: path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    write(assets / "model_map.json", {
        "simulated": True, "note": "Written by kinetica/tools/placeholders.py: made-up shapes, not a real arm", "source": SOURCE,
        "frame": "each mesh is in its body's own frame (zero pose, axes as the world: x right, y forward, z up), metres",
        "tools": {t: [q["name"] for q in arm if q["tool"] == t] for t in ("plain", "gauntlet")}, "default_tool": "plain",
        "joint_check": {"ok": True, "problems": []}, "stale": None, "totals": {"files": len(arm), "triangles": total, "bytes": size}, "bodies": bodies, "unassigned": []})

    moving = [q for q in arm if q["body"] in MOVES and not q["tool"]]
    boxes, elbow = outline(arm, g)
    write(config / "cad_arm.json", {
        "simulated": True, "source": SOURCE, "note": "Written by kinetica/tools/placeholders.py. parts: what each body in arm.toml is made of, without the fists. "
        "inertia: xx yy zz xy xz yz about the part's own centre. forearm: boxes round everything the elbow turns, in the forearm's frame (elbow axis, arm hanging). "
        "elbow: cylinders about the elbow's axis that turn with the upper arm",
        "units": {"mass": "kg", "com": "m", "inertia": "kg.m^2", "low": "m", "high": "m"},
        "parts": [{"name": q["name"], "joint": MOVES[q["body"]], "mass": q["mass"], "com": np.round(q["rigid"]["com"], 7).tolist(),
                   "inertia": [float(f"{q['rigid']['inertia'][i, j]:.6g}") for i, j in SYM]} for q in moving],
        "forearm": boxes, "elbow": elbow})

    tables = {f"body.{j}": join([q["rigid"] for q in moving if MOVES[q["body"]] == j]) for j in JOINTS}
    tables |= {f"fist_{t}": next(q["rigid"] for q in arm if q["tool"] == t) for t in ("plain", "gauntlet")}
    tables = {k: {"mass": b["mass"], **{f"com_{a}": b["com"][i] for i, a in enumerate("xyz")},
                  **{f"i{'xyz'[i]}{'xyz'[j]}": b["inertia"][i, j] for i, j in SYM}} for k, b in tables.items()}
    path = config / "arm.toml"
    path.write_text(numbers(path.read_text(encoding="utf-8"), tables), encoding="utf-8", newline="\n")
    log(f"{len(arm)} parts, {total} triangles, {size / 1e3:.0f} kB. Moving mass {sum(tables[f'body.{j}']['mass'] for j in JOINTS) + tables['fist_plain']['mass']:.2f} kg with the plain fist")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    run()
