"""The live frame: one little-endian binary message, about 60 a second. PROTOCOL.md has the same table.

    data = encode(engine.frame(), n=1, ack=0, real=1.0)
    decode(data)["q"]

Fields sit at fixed offsets; the body poses follow them. A window can read the offsets from
the "layout" list in the hello message instead of typing them in.
"""
from __future__ import annotations

import math
import struct

from ..engine.limits import LIMITERS, MODES
from ..physics.params import JOINTS

VERSION = 7
STATES = ("follow", "ready", "strike", "trip")
STRIKES = ("none", "strike", "press", "jab", "straight", "hook", "uppercut", "overhand", "body", "bodyhook", "hammer")
PAD_KINDS = ("none", "firm", "soft", "bag")
FLAGS = ("contact", "stalled", "plan_ready", "auto_place", "goal_is_far", "out_of_reach", "swinging")
NONE = 255
NAN = math.nan

# name, struct code, count, unit, what it is
FIELDS = (
    ("version", "B", 1, "", "7"),
    ("n_bodies", "B", 1, "", "rows of bodies at the end"),
    ("state", "B", 1, "", "index into states"),
    ("flags", "B", 1, "", "bit 0 contact, 1 stalled, 2 plan_ready, 3 auto_place, 4 goal_is_far (gap over 5 mm), 5 out_of_reach (the middle of the pad), 6 swinging (the heavy bag is not at rest: forecasts are for one that is)"),
    ("n", "I", 1, "", "frame number"),
    ("t", "d", 1, "s", "simulated time"),
    ("ack", "I", 1, "", "n of the newest command applied"),
    ("event_no", "I", 1, "", "number of the newest event"),
    ("hits", "I", 1, "", "id of the newest hit"),
    ("limiter", "B", 4, "", "per joint, index into limiters"),
    ("limited_joint", "B", 1, "", "the joint held back most, 255: Free"),
    ("push_by", "B", 1, "", "the joint that limits push, 255: none"),
    ("pad_kind", "B", 1, "", "index into pad_kinds"),
    ("mode", "B", 1, "", "index into modes"),
    ("strike", "B", 1, "", "index into strikes: what is being thrown"),
    ("waiting", "B", 1, "", "strikes that wait their turn"),
    ("spare", "B", 2, "", "0: what follows stays at offsets that go by four"),
    ("real", "f", 1, "", "true speed over the speed asked for, show it below 0.95"),
    ("q", "f", 4, "rad", "joint angles"),
    ("w", "f", 4, "rad/s", "joint speeds"),
    ("torque", "f", 4, "N.m", "motor torque at the output"),
    ("torque_limit", "f", 4, "N.m", "torque available now"),
    ("winding", "f", 4, "degC", "winding temperature"),
    ("case", "f", 4, "degC", "case temperature"),
    ("fist", "f", 3, "m", "fist centre"),
    ("elbow", "f", 3, "m", "elbow centre"),
    ("goal", "f", 3, "m", "fist goal"),
    ("gap", "f", 1, "m", "how far short of the goal the arm stays"),
    ("swivel", "f", 1, "rad", "elbow swivel"),
    ("speed", "f", 1, "m/s", "fist speed"),
    ("power", "f", 1, "W", "from the supply"),
    ("current", "f", 1, "A", "from the supply"),
    ("bus_v", "f", 1, "V", "bus voltage"),
    ("cap_w", "f", 1, "W", "power limit in force, NaN: none"),
    ("push", "f", 1, "N", "static push available into the pad, NaN: no joint resists"),
    ("force", "f", 1, "N", "of the fist on the pad"),
    ("depth", "f", 1, "m", "into the pad"),
    ("pad_pos", "f", 3, "m", "centre of the face"),
    ("pad_normal", "f", 3, "", "out of the face"),
    ("pad_turn", "f", 1, "rad", "about the vertical"),
    ("pad_tilt", "f", 1, "rad", "positive: faces up"),
    ("pad_half", "f", 1, "m", "half the side of the face"),
    ("expect", "f", 1, "N", "what a strike on the pad's middle is worked out to give, NaN: not worked out yet"),
    ("expect_depth", "f", 1, "m", "and its stopping distance, about"),
    ("aim_force", "f", 1, "N", "the same for the spot of the last aim command, NaN: not worked out yet, or no spot"),
    ("aim_depth", "f", 1, "m", "and its stopping distance, about"),
    ("expect_low", "f", 1, "N", "how little the strike on the middle may give, by what is not known of the arm"),
    ("expect_high", "f", 1, "N", "and how much"),
    ("aim_low", "f", 1, "N", "the same for aim_force"),
    ("aim_high", "f", 1, "N", ""),
)
HEAD = struct.Struct("<" + "".join(f"{c}{code}" for _, code, c, _, _ in FIELDS))


def layout() -> list[dict]:
    """[{name, type, offset, count, unit}], then the bodies."""
    out, at = [], 0
    types = {"B": "u8", "I": "u32", "d": "f64", "f": "f32"}
    for name, code, count, unit, _ in FIELDS:
        out.append({"name": name, "type": types[code], "offset": at, "count": count, "unit": unit})
        at += struct.calcsize("<" + code) * count
    out.append({"name": "bodies", "type": "f32", "offset": at, "count": None, "unit": "m, quaternion w x y z"})
    return out


def _index(names, v, other=NONE) -> int:
    return names.index(v) if v in names else other


def encode(f: dict, n: int, ack: int, real: float) -> bytes:
    pad = f["pad"]
    flags = (bool(f["contact"]) | bool(f["stalled"]) << 1 | bool(f["plan_ready"]) << 2 | bool(pad["auto"]) << 3 | (f["gap"] > 0.005) << 4
             | (not f["reachable"]) << 5 | bool(f["swinging"]) << 6)
    limited = f["limited"].split()[0].lower()
    head = HEAD.pack(
        VERSION, len(f["bodies"]), STATES.index(f["state"]), flags, n & 0xFFFFFFFF, f["t"], ack, f["event_no"], f["hits"],
        *[LIMITERS.index(x) for x in f["limiter"]], _index(JOINTS, limited), _index(JOINTS, f["push_by"]),
        PAD_KINDS.index(pad["kind"]), MODES.index(f["limits"]["mode"]), _index(STRIKES, f["strike"], 0), min(f["waiting"], 255), 0, 0, real,
        *f["q"], *f["w"], *f["torque"], *f["torque_limit"], *f["winding"], *f["case"], *f["fist"], *f["elbow"], *f["goal"],
        f["gap"], f["swivel"], f["speed"], f["power"], f["current"], f["bus_v"], NAN if f["cap_w"] is None else f["cap_w"],
        NAN if f["push"] is None else f["push"], f["force"], f["depth"], *pad["pos"], *pad["normal"], pad["turn"], pad["tilt"],
        pad["half_size"], *[NAN if f[k] is None else f[k] for k in ("expect", "expect_depth", "aim_force", "aim_depth")],
        *[NAN if v is None else v for v in (*f["expect_range"], *f["aim_range"])])
    flat = [v for row in f["bodies"] for v in row]
    return head + struct.pack(f"<{len(flat)}f", *flat)


def decode(data: bytes) -> dict:
    """Back to plain values (tests, and the pose an engine is restarted at)."""
    v, out, i = HEAD.unpack_from(data), {}, 0
    for name, _, count, _, _ in FIELDS:
        out[name] = v[i] if count == 1 else list(v[i:i + count])
        i += count
    rows = struct.unpack_from(f"<{out['n_bodies'] * 7}f", data, HEAD.size)
    out["bodies"] = [list(rows[k:k + 7]) for k in range(0, len(rows), 7)]
    out["state"], out["pad_kind"], out["mode"] = STATES[out["state"]], PAD_KINDS[out["pad_kind"]], MODES[out["mode"]]
    out["limiter"], out["strike"] = [LIMITERS[c] for c in out["limiter"]], STRIKES[out["strike"]]
    out["flags"] = {name for k, name in enumerate(FLAGS) if out["flags"] >> k & 1}
    return out
