"""The loads inside the arm: plain figures for the channels, worked out from what MuJoCo gives for each joint.

    s = Sections(p)
    s.evaluate(...)["mount"]          every load, for many samples at once (runner.channels)

  flange.<joint>  N.m  bending at the output flange that turns this joint: the moment there less its part along the axis
  bend.upper/fore N.m  bending of a limb's bar where it leaves a socket, and corner.<bar> Pa the stress at its corner: (|Mx| + |My|) c / I + |N| / A
  twist.<bar>     N.m  twist of the same sections
  mount           N.m  bending across the pitch axis at the face of the shoulder mount the pitch motor is bolted to
  grip            N.m  the whole moment on the post at the height of the shoulder
  foot, turn      N.m  bending at the foot of the post, and its twist

The arm is rigid here. While its own parts, or the arm and the post, push on each other the figures stand on an assumed contact
stiffness (contact.timeconst, environment.collision_timeconst).
"""
from __future__ import annotations

import numpy as np

from .model import JOINT_AXES, _parts, join
from .params import JOINTS, Params

BARS = (("upper", "upper_arm", 2, "upper_extrusion"), ("fore", "forearm", 3, "fore_extrusion"))      # name, body, its joint, its bar
OFFSETS = {"pitch": ("x", 0), "abduction": ("y", 1), "rotation": ("z", 2), "elbow": ("x", 0)}


def _cuts(p: Params, body: str, ext: str) -> list[dict]:
    """The two sections where a bar leaves its sockets: depth below the body's joint, and what lies between joint and section
    as one rigid body."""
    geo = p.group("geometry")
    length, centre = geo[f"{ext}_length"], geo[f"pos_{ext}"]
    free = max(length / 2 - geo["socket_depth"], 0.0)
    out = []
    for depth in (centre - free, centre + free):
        near = []
        for part in _parts(p):
            if part["body"] != body:
                continue
            if part["name"] == ext:                          # the bar itself, cut at the section
                top = centre - length / 2
                share = min(max((depth - top) / length, 0.0), 1.0)
                if share > 0.0:
                    across = share * part["inertia"] + part["mass"] * share * (share ** 2 - 1.0) * length ** 2 / 12.0 * np.diag([1.0, 1.0, 0.0])
                    near.append({"mass": part["mass"] * share, "com": np.array([*part["com"][:2], -(top + share * length / 2)]), "inertia": across})
            elif -part["com"][2] < depth:
                near.append(part)
        b = join(near) if near else {"mass": 0.0, "com": np.zeros(3), "inertia": np.zeros((3, 3))}
        out.append({"depth": depth, **b})
    return out


class Sections:
    """Where the loads are read, from the parameters."""

    def __init__(self, p: Params):
        g = p.group("geometry")
        # along each joint's axis from its centre to the flange. All four flanges lie on their joint's axis
        self.along = [g[f"flange_{j}_{c}"] * JOINT_AXES[j][i] for j, (c, i) in OFFSETS.items()]
        self.axes = [np.array(JOINT_AXES[j]) for j in JOINTS]
        self.face = np.array([g["mount_face_x"], 0.0, 0.0])
        self.foot = np.array([g["post_x"], g["post_y"], g["post_bottom_z"]])
        self.grip = np.array([g["post_x"], g["post_y"], 0.0])
        self.bend = g["extrusion_c"] / g["extrusion_i"]      # Pa per N.m
        self.area = g["extrusion_area"]
        self.cuts = [_cuts(p, body, ext) for _, body, _, ext in BARS]

    def evaluate(self, f_loc, m_loc, force_w, moment_w, centre, acc, om, touch) -> dict:
        """Loads of n samples. f_loc, m_loc (n, 4, 3): force and moment about its centre that each joint's parent gives the child,
        in the child's frame, and force_w, moment_w the same in the world's. centre (n, 3): of the shoulder. acc (n, 2, 6), om
        (n, 2, 3): upper arm and forearm, angular and linear acceleration of the body's own origin (gravity in it) and angular
        speed, own frame. touch (n, 6): what the post and base push on the arm with, force and moment about the world's origin."""
        out = {}
        for k, j in enumerate(JOINTS):
            a = self.axes[k]
            m = m_loc[:, k] - self.along[k] * np.cross(a, f_loc[:, k])
            out[f"flange.{j}"] = np.linalg.norm(m - (m @ a)[:, None] * a, axis=1)
        for s, (name, _, k, _) in enumerate(BARS):
            alpha, a0, o = acc[:, s, :3], acc[:, s, 3:], om[:, s]
            corner, bend, twist = (np.zeros(len(f_loc)) for _ in range(3))
            for c in self.cuts[s]:
                # what the part beyond the section gets through it: what the joint gives, less what moves the parts before it
                rs, ri = np.array([0.0, 0.0, -c["depth"]]), c["com"]
                push = c["mass"] * (a0 + np.cross(alpha, ri) + np.cross(o, np.cross(o, ri)))
                f = f_loc[:, k] - push
                m = m_loc[:, k] - np.cross(rs, f_loc[:, k]) - np.cross(ri - rs, push) - alpha @ c["inertia"] - np.cross(o, o @ c["inertia"])
                corner = np.maximum(corner, (np.abs(m[:, 0]) + np.abs(m[:, 1])) * self.bend + np.abs(f[:, 2]) / self.area)
                bend, twist = np.maximum(bend, np.hypot(m[:, 0], m[:, 1])), np.maximum(twist, np.abs(m[:, 2]))
            out[f"corner.{name}"], out[f"twist.{name}"], out[f"bend.{name}"] = corner, twist, bend
        f, m = force_w[:, 0], moment_w[:, 0]
        at = m + np.cross(centre - self.face, f)
        out["mount"] = np.hypot(at[:, 1], at[:, 2])
        out["grip"] = np.linalg.norm(m + np.cross(centre - self.grip, f), axis=1)
        # the post carries what the mount gives it and what the arm leans on it with directly
        foot = m + np.cross(centre - self.foot, f) + touch[:, 3:] - np.cross(self.foot, touch[:, :3])
        out["foot"], out["turn"] = np.hypot(foot[:, 0], foot[:, 1]), np.abs(foot[:, 2])
        return out


def touching(m, d, ids, com) -> np.ndarray:
    """What the post and base push on the arm's bodies (ids) with, in this state: force and moment about the world's origin. com: the
    point MuJoCo takes its forces about."""
    ext = d.cfrc_ext[ids]
    push = d.xfrc_applied[ids]
    f = ext[:, 3:].sum(0) - push[:, :3].sum(0)
    t = ext[:, :3].sum(0) - (push[:, 3:] + np.cross(d.xipos[ids] - com, push[:, :3])).sum(0)
    return np.concatenate([f, t + np.cross(com, f)])
