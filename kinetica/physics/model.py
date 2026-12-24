"""Builds the MuJoCo model of the arm from the parameter set.

Frame: origin at the shoulder centre, x to the robot's right, y forward, z up.
Zero pose: arm hanging straight down. Joint order: pitch, abduction, rotation, elbow.

    pitch      about +x  positive swings the arm forward
    abduction  about -y  positive lifts the arm outward (to +x)
    rotation   about +z  positive turns a bent forearm inward (to -x)
    elbow      about +x  positive bends the forearm forward

The model is generated as text from the parameters, never written by hand, so a changed
length or mass rebuilds it. The bodies are body.<joint> and the fitted fist: any centre of mass,
any inertia tensor. With mass.source = "list" they are made from a list of parts instead (mass.*),
each a point on the arm's centre line plus the inertia of a simple solid about its own centre
(scaled by mass.solid_inertia_scale), for comparing with models of point masses. The software joint
ranges are not set in MuJoCo: they act through the controller, as on a real arm. The two joints
whose own parts meet somewhere (contact.*) stop there. The fist, and the outlines of the forearm
and of the elbow with its motor, collide with the post and the base.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence

import mujoco
import numpy as np

from .params import CONFIG_DIR, JOINTS, Params

JOINT_AXES = {"pitch": (1.0, 0.0, 0.0), "abduction": (0.0, -1.0, 0.0), "rotation": (0.0, 0.0, 1.0), "elbow": (1.0, 0.0, 0.0)}
JOINT_BODY = {"pitch": "bracket_a", "abduction": "bracket_b", "rotation": "upper_arm", "elbow": "forearm"}
ARM_BODIES = ("bracket_a", "bracket_b", "upper_arm", "forearm")

JOINT_COLORS = {"pitch": "#e08a70", "abduction": "#d9b45a", "rotation": "#62c3a2", "elbow": "#6aa9e9"}
COLOR_PRINTED = "#2f343c"
COLOR_EXTRUSION = "#b9bec7"
COLOR_POST = "#8b919b"
COLOR_BASE = "#565c66"
COLOR_FIST = "#c8372d"
COLOR_TARGET = "#7a4a3a"
COLOR_COLLISION = "#ff5a4d"

MIN_INERTIA = 1e-7      # kg.m^2, numerical floor so a line of point masses is still a valid MuJoCo body
_SYM = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")        # MuJoCo's order for fullinertia

_Q_Z = (1.0, 0.0, 0.0, 0.0)                                      # cylinder axis along z
_Q_X = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)                # cylinder axis along x
_Q_Y = (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0)               # cylinder axis along y
_INTEGRATORS = {"euler": "Euler", "implicitfast": "implicitfast", "rk4": "RK4"}


def _box_inertia(m: float, sx: float, sy: float, sz: float) -> np.ndarray:
    return m / 12.0 * np.array([sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy])


def _cyl_inertia(m: float, r: float, h: float, axis: str) -> np.ndarray:
    across = m * (3 * r * r + h * h) / 12.0
    out = np.array([across, across, across])
    out["xyz".index(axis)] = m * r * r / 2.0
    return out


def _tensor(v) -> np.ndarray:
    xx, yy, zz, xy, xz, yz = (float(x) for x in v)
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def join(parts) -> dict:
    """One rigid body from several, by the parallel axis rule: mass, com (3), inertia (3 x 3) about that com."""
    m = sum(q["mass"] for q in parts)
    c = sum(q["mass"] * q["com"] for q in parts) / m
    I = np.zeros((3, 3))
    for q in parts:
        d = q["com"] - c
        I += q["inertia"] + q["mass"] * (d @ d * np.eye(3) - np.outer(d, d))
    return {"mass": m, "com": c, "inertia": I}


@lru_cache(maxsize=1)
def arm_parts() -> dict:
    """config/cad_arm.json: what the arm's bodies are made of, and the outlines of the forearm and the elbow."""
    return json.loads((CONFIG_DIR / "cad_arm.json").read_text(encoding="utf-8"))


def _group_body(p: Params, group: str) -> dict:
    g = p.group(group)
    I = _tensor([g[k] for k in _SYM])
    e = np.linalg.eigvalsh(I)
    if e[0] <= 0.0 or e[2] > (e[0] + e[1]) * (1.0 + 1e-6):
        raise ValueError(f"{group}: no solid body has this inertia ({group}.ixx to {group}.iyz)")
    return {"mass": g["mass"], "com": np.array([g["com_x"], g["com_y"], g["com_z"]]), "inertia": I}


def _parts(p: Params) -> list[dict]:
    """Every mass on the moving arm: name, body, mass, centre (3, in the body's own frame) and inertia about it (3 x 3)."""
    if p["mass.source"] == "list":
        return _listed(p)
    out = []
    for joint in JOINTS:
        own = [{"name": q["name"], "body": JOINT_BODY[joint], "mass": q["mass"], "com": np.array(q["com"]), "inertia": _tensor(q["inertia"])}
               for q in arm_parts()["parts"] if q["joint"] == joint]
        share = p[f"body.{joint}.mass"] / sum(q["mass"] for q in own)          # a body weighed again: its parts in proportion
        out += [{**q, "mass": q["mass"] * share, "inertia": q["inertia"] * share} for q in own]
    return [*out, {"name": "fist", "body": "forearm", **_group_body(p, f"fist_{p['fist.fitted']}")}]


def _listed(p: Params) -> list[dict]:
    """The parts of the list (mass.*), on the arm's centre line."""
    g, m = p.group("geometry"), p.group("mass")
    l1, l2, scale = g["upper_arm_length"], g["forearm_length"], m["solid_inertia_scale"]
    mr, mh = g["motor_diameter"] / 2, g["motor_depth"]
    pw, ph, bw, bt, es = g["printed_part_width"], g["printed_part_height"], g["bracket_width"], g["bracket_thickness"], g["extrusion_section"]
    cube = g["fist_size"] + g["fist_padding"]

    def part(name, body, below, own=(0.0, 0.0, 0.0)):
        """below: m under the body's own joint."""
        return {"name": name, "body": body, "mass": m[name], "com": np.array([0.0, 0.0, -below]), "inertia": scale * np.diag(np.asarray(own, dtype=float))}

    return [
        part("abduction_motor", "bracket_a", g["pos_abduction_motor"], _cyl_inertia(m["abduction_motor"], mr, mh, "y")),
        part("bracket_a", "bracket_a", g["pos_bracket_a"], _box_inertia(m["bracket_a"], bt, bw, bw)),
        part("bracket_b", "bracket_b", g["pos_bracket_b"], _box_inertia(m["bracket_b"], bw, bt, bw)),
        part("rotation_motor", "bracket_b", g["pos_rotation_motor"], _cyl_inertia(m["rotation_motor"], mr, mh, "z")),
        part("top_adapter", "upper_arm", g["pos_top_adapter"], _box_inertia(m["top_adapter"], pw, pw, ph)),
        part("upper_fixings_top", "upper_arm", g["pos_upper_fixings_top"]),
        part("upper_extrusion", "upper_arm", g["pos_upper_extrusion"], _box_inertia(m["upper_extrusion"], es, es, g["upper_extrusion_length"])),
        part("upper_fixings_bottom", "upper_arm", g["pos_upper_fixings_bottom"]),
        part("elbow_mount", "upper_arm", g["pos_elbow_mount"], _box_inertia(m["elbow_mount"], pw, pw, ph)),
        part("elbow_motor", "upper_arm", l1, _cyl_inertia(m["elbow_motor"], mr, mh, "x")),
        part("forearm_adapter", "forearm", g["pos_forearm_adapter"], _box_inertia(m["forearm_adapter"], pw, pw, ph)),
        part("fore_fixings_top", "forearm", g["pos_fore_fixings_top"]),
        part("fore_extrusion", "forearm", g["pos_fore_extrusion"], _box_inertia(m["fore_extrusion"], es, es, g["fore_extrusion_length"])),
        part("fore_fixings_bottom", "forearm", g["pos_fore_fixings_bottom"]),
        part("tool_flange", "forearm", g["pos_tool_flange"], _box_inertia(m["tool_flange"], pw, pw, ph)),
        part("fist", "forearm", l2, _box_inertia(m["fist"], cube, cube, cube)),
    ]


def bodies(p: Params) -> dict[str, dict]:
    """Per moving body: mass, centre of mass (3) in its own frame, and the inertia tensor (3 x 3) about that centre."""
    if p["mass.source"] == "list":
        out = {}
        for body in ARM_BODIES:
            b = out[body] = join([q for q in _listed(p) if q["body"] == body])
            b["inertia"] = np.diag(np.maximum(np.diag(b["inertia"]), MIN_INERTIA))
        return out
    out = {JOINT_BODY[j]: _group_body(p, f"body.{j}") for j in JOINTS}
    out["forearm"] = join([out["forearm"], _group_body(p, f"fist_{p['fist.fitted']}")])
    return out


def believed(p: Params) -> Params:
    """The parameters as the controller has them: every body of the arm heavier by control.model_error than it is, balance unchanged.
    The arm itself is built from p."""
    e = p["control.model_error"]
    if not e:
        return p
    q = p.copy()
    q.set("control.model_error", 0.0)
    if p["mass.source"] == "list":
        keys = [k for k in p.keys() if k.startswith("mass.") and k not in ("mass.source", "mass.solid_inertia_scale")]
    else:
        keys = [f"{g}.{k}" for g in (*(f"body.{j}" for j in JOINTS), "fist_plain", "fist_gauntlet") for k in ("mass", *_SYM)]
    q.apply({k: p[k] * (1.0 + e) for k in keys})
    return q


def fist_mass(p: Params) -> float:
    """kg, the fitted fist."""
    return float(p["mass.fist"] if p["mass.source"] == "list" else p[f"fist_{p['fist.fitted']}.mass"])


def forearm_boxes(p: Params) -> list[dict]:
    """The outline of what the elbow turns, as boxes in the forearm's frame: name, low and high corner (m)."""
    return [b for b in arm_parts()["forearm"] if b["fist"] in (None, p["fist.fitted"])]


def forearm_spots(p: Params) -> list[tuple[float, float]]:
    """The same outline as balls on the line from elbow to fist: (share of the way, radius m), one in the middle of each box and
    as wide as its widest side."""
    out = []
    for b in forearm_boxes(p):
        top, bottom = min(b["high"][2], 0.0), b["low"][2]
        out.append((-0.5 * (top + bottom) / p["geometry.forearm_length"], max(abs(v) for c in ("low", "high") for v in b[c][:2])))
    return out


def _shape(name, kind, size, pos, quat=_Q_Z, color=COLOR_PRINTED, role="visual") -> dict:
    return {"name": name, "type": kind, "size": [float(s) for s in size], "pos": [float(v) for v in pos],
            "quat": [float(v) for v in quat], "color": color, "role": role}


def _shapes(p: Params) -> dict[str, list[dict]]:
    """Simple solids for the 3D view, per body, in each body's own frame (zero pose, axes as the world).

    Sizes: box [x, y, z] full widths, cylinder [radius, length] with its axis along the shape's z,
    sphere [radius]. Role "collision" marks the shapes MuJoCo collides. The others stand in for the
    meshes of assets/model_map.json.
    """
    g = p.group("geometry")
    l1, l2 = g["upper_arm_length"], g["forearm_length"]
    mr, mh = g["motor_diameter"] / 2, g["motor_depth"]
    pw, ph, bw, bt, es = g["printed_part_width"], g["printed_part_height"], g["bracket_width"], g["bracket_thickness"], g["extrusion_section"]
    cube = g["fist_size"] + g["fist_padding"]
    px, py, ps = g["post_x"], g["post_y"], g["post_section"]
    zb, zt = g["post_bottom_z"], g["post_top_z"]
    pmx, amy = g["pitch_motor_x"], g["abduction_motor_y"]
    motor = [mr, mh]

    face_x = pmx + mh / 2                      # pitch motor's output face
    a_side_x = face_x + bt / 2                 # bracket A plate on the pitch output
    a_back_y = amy + mh / 2 + bt / 2           # bracket A plate holding the abduction motor
    b_back_y = a_back_y + bt                   # bracket B plate on the abduction output
    rot_z = -g["pos_rotation_motor"]
    b_floor_z = rot_z - mh / 2 - bt / 2        # bracket B plate holding the rotation motor
    b_top = bw / 2

    base = [
        _shape("post", "box", [ps, ps, zt - zb], [px, py, (zt + zb) / 2], color=COLOR_POST, role="collision"),
        _shape("base_plate", "box", [g["base_size"], g["base_size"], g["base_thickness"]], [px, py, zb - g["base_thickness"] / 2], color=COLOR_BASE, role="collision"),
        _shape("shoulder_mount", "box", [bt, g["mount_width"], g["mount_height"]], [face_x - bt / 2, (py - ps / 2 + mr) / 2, 0.0]),
        _shape("pitch_motor", "cylinder", motor, [pmx, 0, 0], _Q_X, JOINT_COLORS["pitch"]),
    ]
    bracket_a = [
        _shape("bracket_a_side", "box", [bt, abs(a_back_y) + bt / 2 + bw / 2, bw], [a_side_x, (a_back_y - bt / 2 + bw / 2) / 2, 0.0]),
        _shape("bracket_a_back", "box", [bw / 2 - face_x, bt, bw], [(bw / 2 + face_x) / 2, a_back_y, 0.0]),
        _shape("abduction_motor", "cylinder", motor, [0, amy, 0], _Q_Y, JOINT_COLORS["abduction"]),
    ]
    bracket_b = [
        _shape("bracket_b_back", "box", [g["bracket_b_width"], bt, b_top - (b_floor_z - bt / 2)], [0, b_back_y, (b_top + b_floor_z - bt / 2) / 2]),
        _shape("bracket_b_floor", "box", [bw, bw / 2 - (b_back_y - bt / 2), bt], [0, (bw / 2 + b_back_y - bt / 2) / 2, b_floor_z]),
        _shape("rotation_motor", "cylinder", motor, [0, 0, rot_z], _Q_Z, JOINT_COLORS["rotation"]),
    ]
    elbow_plate_top = -(g["pos_elbow_mount"] - ph / 2)
    elbow_plate_bottom = -(l1 + ph)
    upper_arm = [
        _shape("top_adapter", "box", [pw, pw, ph], [0, 0, -g["pos_top_adapter"]]),
        _shape("upper_extrusion", "box", [es, es, g["upper_extrusion_length"]], [0, 0, -g["pos_upper_extrusion"]], color=COLOR_EXTRUSION),
        _shape("elbow_socket", "box", [2 * es, 2 * es, ph], [0, 0, -(g["pos_elbow_mount"] - ph / 2)]),
        _shape("elbow_mount", "box", [bt, bw, elbow_plate_top - elbow_plate_bottom], [0, 0, (elbow_plate_top + elbow_plate_bottom) / 2]),
        _shape("elbow_motor", "cylinder", motor, [-(bt / 2 + mh / 2), 0, -l1], _Q_X, JOINT_COLORS["elbow"]),
        *[_shape(f"elbow_{c['name']}_collision", "cylinder", [c["radius"], c["to"] - c["from"]], [(c["from"] + c["to"]) / 2, 0, -l1], _Q_X, COLOR_COLLISION, "collision")
          for c in arm_parts()["elbow"]],
    ]
    forearm = [
        _shape("forearm_adapter", "box", [bt, bw, bw], [bt, 0, 0]),
        _shape("forearm_socket", "box", [2 * es, 2 * es, ph], [0, 0, -(g["pos_forearm_adapter"] + ph / 2)]),
        _shape("fore_extrusion", "box", [es, es, g["fore_extrusion_length"]], [0, 0, -g["pos_fore_extrusion"]], color=COLOR_EXTRUSION),
        _shape("tool_flange", "box", [pw, pw, ph / 2], [0, 0, -g["pos_tool_flange"]]),
        _shape("fist", "box", [cube, cube, cube], [0, 0, -l2], color=COLOR_FIST),
        *[_shape(f"forearm_{b['name']}", "box", np.subtract(b["high"], b["low"]), np.add(b["high"], b["low"]) / 2, color=COLOR_COLLISION, role="collision")
          for b in forearm_boxes(p)],
        _shape("fist_collision", "sphere", [g["fist_collision_radius"]], [0, 0, -l2], color=COLOR_COLLISION, role="collision"),
    ]
    return {"base": base, "bracket_a": bracket_a, "bracket_b": bracket_b, "upper_arm": upper_arm, "forearm": forearm}


def _f(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


def _geom_xml(s: dict, fixed: bool) -> str:
    size = s["size"]
    if s["type"] == "box":
        spec = f'type="box" size="{_f([v / 2 for v in size])}"'
    elif s["type"] == "sphere":
        spec = f'type="sphere" size="{_f(size[:1])}"'
    else:
        spec = f'type="cylinder" size="{_f([size[0], size[1] / 2])}"'
    bits = 'contype="0" conaffinity="1"' if fixed else 'contype="1" conaffinity="0"'
    return f'<geom name="{s["name"]}" {spec} pos="{_f(s["pos"])}" quat="{_f(s["quat"])}" {bits}/>'


def _bag_layout(target) -> dict:
    """Heavy bag: an upright cylinder whose face centre is target.pos, hanging from a pivot above its centre."""
    n = np.asarray(target.normal, dtype=float)
    n = n / np.linalg.norm(n)
    r = float(target.half_size)
    length = float(target.bag_length)
    height = 0.9 * length
    com = np.asarray(target.pos, dtype=float) - n * r
    pivot = com + np.array([0.0, 0.0, length])
    mass = float(target.bag_mass)
    if mass <= 0 or length <= 0 or r <= 0:
        raise ValueError("target: bag_mass, bag_length and half_size must be above zero")
    return {"pivot": pivot, "com_local": np.array([0.0, 0.0, -length]), "face_local": np.array([0.0, 0.0, -length]) + n * r,
            "radius": r, "height": height, "mass": mass, "inertia": _cyl_inertia(mass, r, height, "z")}


def _xml(p: Params, shapes: dict, inertials: dict, bag: dict | None) -> str:
    l1, l2 = p["geometry.upper_arm_length"], p["geometry.forearm_length"]
    meet = {j: f'limited="true" range="{_f((p[f"contact.{j}_min"], p[f"contact.{j}_max"]))}" solreflimit="{p["contact.timeconst"]:.12g} 1"'
            for j in ("abduction", "elbow")}                       # where the arm's own parts touch
    flag = "" if p["sim.gravity"] > 0 else '<flag gravity="disable"/>'
    out = [
        '<mujoco model="kinetica_arm">',
        '<compiler angle="radian" autolimits="false"/>',
        f'<option timestep="{p["sim.dt"]:.12g}" gravity="0 0 {-p["sim.gravity"]:.12g}" integrator="{_INTEGRATORS[p["sim.integrator"]]}">{flag}</option>',
        f'<default><geom solref="{p["environment.collision_timeconst"]:.12g} 1" friction="{p["environment.collision_friction"]:.12g} 0.005 0.0001"/></default>',
        "<worldbody>",
    ]
    out += [_geom_xml(s, True) for s in shapes["base"] if s["role"] == "collision"]
    depth = 0
    for body, joint in zip(ARM_BODIES, JOINTS):
        ine = inertials[body]
        I = ine["inertia"]
        origin_z = -l1 if body == "forearm" else 0.0        # the forearm's frame sits on the elbow axis
        out.append(f'<body name="{body}" pos="0 0 {origin_z:.12g}">')
        out.append(f'<inertial pos="{_f(ine["com"])}" mass="{ine["mass"]:.12g}" fullinertia="{_f((I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))}"/>')
        out.append(f'<joint name="{joint}" type="hinge" axis="{_f(JOINT_AXES[joint])}" armature="{p[f"motor.{joint}.rotor_inertia"]:.12g}" {meet.get(joint, 'limited="false"')}/>')
        out += [_geom_xml(s, False) for s in shapes[body] if s["role"] == "collision"]
        depth += 1
    out.append(f'<site name="fist" pos="0 0 {-l2:.12g}" size="0.005"/>')
    out += ["</body>"] * depth
    if bag:
        out.append(f'<body name="bag" pos="{_f(bag["pivot"])}">')
        out.append(f'<inertial pos="{_f(bag["com_local"])}" mass="{bag["mass"]:.12g}" diaginertia="{_f(bag["inertia"])}"/>')
        out.append('<joint name="bag" type="ball"/>')
        out.append(f'<site name="bag_face" pos="{_f(bag["face_local"])}" size="0.005"/>')
        out.append("</body>")
    out += ["</worldbody>", "</mujoco>"]
    return "\n".join(out)


@dataclass
class ArmModel:
    mj: mujoco.MjModel
    params: Params
    target: "TargetSpec | None" = None          # noqa: F821  (physics/target.py)
    qpos_adr: np.ndarray = field(default=None, repr=False)   # qpos index of the 4 arm joints
    dof_adr: np.ndarray = field(default=None, repr=False)    # qvel index of the 4 arm joints
    body_id: dict = field(default_factory=dict, repr=False)  # body name -> MuJoCo body id
    bodies: dict = field(default_factory=dict, repr=False)   # body name -> mass, com, inertia tensor about it, in its own frame
    fist_site: int = -1
    bag_body: int = -1                           # MuJoCo body id of the heavy bag, -1 when there is none
    bag_site: int = -1
    xml: str = field(default="", repr=False)
    _scene: dict = field(default=None, repr=False)
    _scratch: mujoco.MjData = field(default=None, repr=False)

    # ---------------------------------------------------------------- state
    def new_data(self) -> mujoco.MjData:
        d = mujoco.MjData(self.mj)
        mujoco.mj_forward(self.mj, d)
        return d

    def set_pose(self, d, q: Sequence[float]) -> None:
        """Set the 4 joint angles (rad), zero every speed, and update the derived quantities."""
        q = np.asarray(q, dtype=float)
        if q.shape != (4,) or not np.all(np.isfinite(q)):
            raise ValueError("a pose is 4 finite joint angles: pitch, abduction, rotation, elbow")
        d.qpos[self.qpos_adr] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.mj, d)

    def q(self, d) -> np.ndarray:
        return d.qpos[self.qpos_adr].copy()

    def w(self, d) -> np.ndarray:
        return d.qvel[self.dof_adr].copy()

    # ---------------------------------------------------------------- fist
    def fist_pos(self, d) -> np.ndarray:
        return d.site_xpos[self.fist_site].copy()

    def fist_jacobian(self, d) -> np.ndarray:
        """3 x 4: fist centre velocity per unit joint speed, world axes."""
        jacp = np.zeros((3, self.mj.nv))
        mujoco.mj_jacSite(self.mj, d, jacp, None, self.fist_site)
        return jacp[:, self.dof_adr]

    def fist_vel(self, d) -> np.ndarray:
        return self.fist_jacobian(d) @ d.qvel[self.dof_adr]

    def mass_matrix(self, d) -> np.ndarray:
        """4 x 4 joint-space inertia of the arm, rotor inertias included."""
        full = self._full_m(d)
        return full[np.ix_(self.dof_adr, self.dof_adr)]

    def _full_m(self, d) -> np.ndarray:
        full = np.zeros((self.mj.nv, self.mj.nv))
        try:
            mujoco.mj_fullM(self.mj, d, full)            # MuJoCo 4
        except TypeError:
            mujoco.mj_fullM(self.mj, full, d.qM)         # MuJoCo 3
        return full

    def effective_mass(self, d, n: np.ndarray) -> float:
        """Mass the fist presents to a push along n with every joint free: 1 / (n J M^-1 J^T n)."""
        n = np.asarray(n, dtype=float)
        n = n / np.linalg.norm(n)
        v = self.fist_jacobian(d).T @ n
        mobility = float(v @ np.linalg.solve(self.mass_matrix(d), v))
        return math.inf if mobility <= 1e-12 else 1.0 / mobility

    # ---------------------------------------------------------------- loads
    def gravity_torque(self, d) -> np.ndarray:
        """Torque each joint's motor must give to hold this pose against gravity (4, N.m)."""
        s = self._scratch
        s.qpos[:] = d.qpos
        s.qvel[:] = 0.0
        mujoco.mj_forward(self.mj, s)
        return s.qfrc_bias[self.dof_adr].copy()

    def joint_reactions(self, d) -> dict[str, np.ndarray]:
        """Per joint: force (3) then moment (3) that the parent side applies to the child side.

        Taken at the joint centre and given in the child body's frame. Gravity, motion, applied
        joint torques and applied body forces are all included, using the accelerations in d
        (call after mj_forward, or accept one step of lag after mj_step). The moment about the
        joint's own axis is the torque passing through that gearbox.
        """
        m = self.mj
        mujoco.mj_rnePostConstraint(m, d)
        out = {}
        for joint in JOINTS:
            b = self.body_id[JOINT_BODY[joint]]
            torque, force = d.cfrc_int[b, :3], d.cfrc_int[b, 3:]
            ref = d.subtree_com[m.body_rootid[b]]            # cfrc_int is taken about this point
            moment = torque + np.cross(ref - d.xpos[b], force)
            R = d.xmat[b].reshape(3, 3)
            out[joint] = np.concatenate([R.T @ force, R.T @ moment])
        return out

    def kinetic_energy(self, d) -> float:
        w = d.qvel[self.dof_adr]
        return float(0.5 * w @ self.mass_matrix(d) @ w)

    def energy(self, d) -> float:
        """Kinetic plus gravitational energy of everything in the model (J)."""
        full = self._full_m(d)
        ke = 0.5 * d.qvel @ full @ d.qvel
        g = -self.mj.opt.gravity[2] if not (self.mj.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_GRAVITY) else 0.0
        pe = sum(self.mj.body_mass[b] * g * d.xipos[b, 2] for b in range(1, self.mj.nbody))
        return float(ke + pe)

    # ---------------------------------------------------------------- mass
    def body_mass(self, name: str) -> float:
        return float(self.mj.body_mass[self.body_id[name]])

    def moving_mass(self) -> float:
        return float(sum(self.mj.body_mass[self.body_id[b]] for b in ARM_BODIES))

    # ---------------------------------------------------------------- bag
    def bag_face_pos(self, d) -> np.ndarray:
        if self.bag_site < 0:
            raise ValueError("this model has no bag")
        return d.site_xpos[self.bag_site].copy()

    # ---------------------------------------------------------------- 3D view
    def scene(self) -> dict:
        """What the 3D view draws: bodies with parents and simple shapes, joints, part masses, the target.

        Plain data, safe to send as JSON. Shape positions are in the body's own frame. The body
        list order is the row order of body_poses().
        """
        return self._scene

    def body_poses(self, d) -> np.ndarray:
        """n_bodies x 7 (position, quaternion w x y z) in the order of scene()["bodies"]."""
        ids = [0] + [self.body_id[b] for b in ARM_BODIES] + ([self.bag_body] if self.bag_body >= 0 else [])
        return np.hstack([d.xpos[ids], d.xquat[ids]])


def build_model(p: Params, target: "TargetSpec | None" = None) -> ArmModel:   # noqa: F821
    """Build the arm from the parameters. target adds a hanging bag body when its kind is "bag".

    A pad target is not a MuJoCo shape: the runner applies its force. It is only listed in the scene.
    """
    p.validate()
    p = p.copy()
    shapes = _shapes(p)
    inertials = bodies(p)
    kind = getattr(target, "kind", "none") if target is not None else "none"
    bag = _bag_layout(target) if kind == "bag" else None
    xml = _xml(p, shapes, inertials, bag)
    mj = mujoco.MjModel.from_xml_string(xml)

    def name_id(obj, name):
        return mujoco.mj_name2id(mj, obj, name)

    joint_ids = [name_id(mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
    body_id = {b: name_id(mujoco.mjtObj.mjOBJ_BODY, b) for b in ARM_BODIES}

    drawn = [{"name": "base", "parent": None, "joint": None, "mass": 0.0, "com": [0.0, 0.0, 0.0], "shapes": shapes["base"]}]
    parent = "base"
    for body, joint in zip(ARM_BODIES, JOINTS):
        drawn.append({"name": body, "parent": parent, "joint": joint, "mass": float(inertials[body]["mass"]),
                      "com": [float(v) for v in inertials[body]["com"]], "shapes": shapes[body]})
        parent = body
    target_info = None
    if kind != "none":
        n = np.asarray(target.normal, dtype=float)
        target_info = {"kind": kind, "name": getattr(target, "name", ""), "pos": [float(v) for v in target.pos],
                       "normal": [float(v) for v in n / np.linalg.norm(n)], "half_size": float(target.half_size),
                       "color": COLOR_TARGET}
    if bag:
        drawn.append({"name": "bag", "parent": "base", "joint": "bag", "mass": bag["mass"],
                      "com": [float(v) for v in bag["com_local"]],
                      "shapes": [_shape("bag", "cylinder", [bag["radius"], bag["height"]], bag["com_local"], color=COLOR_TARGET),
                                 _shape("bag_rope", "cylinder", [0.006, float(target.bag_length) - bag["height"] / 2],
                                        [0, 0, -(float(target.bag_length) - bag["height"] / 2) / 2], color=COLOR_POST)]})
        target_info["pivot"] = [float(v) for v in bag["pivot"]]
        target_info["face_local"] = [float(v) for v in bag["face_local"]]
    scene = {
        "frame": "origin at the shoulder centre, x right, y forward, z up, metres",
        "simulated": True,
        "bodies": drawn,
        "joints": [{"name": j, "body": JOINT_BODY[j], "axis": list(JOINT_AXES[j]), "pos": [0.0, 0.0, 0.0],
                    "range": [p[f"limits.{j}.q_min"], p[f"limits.{j}.q_max"]], "color": JOINT_COLORS[j]} for j in JOINTS],
        "parts": [{"name": q["name"], "body": q["body"], "mass": float(q["mass"]), "pos": [float(v) for v in q["com"]]} for q in _parts(p)],
        "fist": {"name": p["fist.fitted"], "mass": fist_mass(p), "body": "forearm", "pos": [0.0, 0.0, -p["geometry.forearm_length"]], "radius": p["geometry.fist_collision_radius"]},
        "target": target_info,
    }
    return ArmModel(
        mj=mj, params=p, target=target,
        qpos_adr=np.array([mj.jnt_qposadr[j] for j in joint_ids]),
        dof_adr=np.array([mj.jnt_dofadr[j] for j in joint_ids]),
        body_id=body_id, bodies=inertials,
        fist_site=name_id(mujoco.mjtObj.mjOBJ_SITE, "fist"),
        bag_body=name_id(mujoco.mjtObj.mjOBJ_BODY, "bag") if bag else -1,
        bag_site=name_id(mujoco.mjtObj.mjOBJ_SITE, "bag_face") if bag else -1,
        xml=xml, _scene=scene, _scratch=mujoco.MjData(mj),
    )
