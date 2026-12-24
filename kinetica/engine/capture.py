"""Capture: a ring of raw rows, and every technical channel worked out from them afterwards.

The live loop writes one plain row per step and nothing else. derive() turns a stretch of rows into
a Run with every channel of physics/channels.py and the body poses, by putting each row's state
back into the MuJoCo model. It needs only the rows and the parameters, so it can run in the helper
process while the arm keeps moving.
"""
from __future__ import annotations

import platform
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import mujoco
import numpy as np

from .. import __version__
from ..physics.channels import LIMITED_CODES
from ..physics.loads import touching
from ..physics.model import ARM_BODIES, build_model
from ..physics.params import JOINTS, Params
from ..physics.recorder import Run
from ..physics.runner import _NS, _NSJ, _Rec, _S, _SJ, _Sim
from ..physics.target import TargetSpec
from .limits import LIMITERS

NJ = 4
PER_JOINT = ("q", "w", "tau_cmd", "tau_em", "tau_joint", "tau_limit", "i", "p_elec", "p_cu", "p_gear", "t_winding", "t_case",
             "v", "i_branch", "limited")
SCALARS = ("t", "force", "depth", "rate", "sup_v", "sup_i", "sup_p", "sup_state", "sup_timer", "sup_avg", "sup_duty", "bus_v",
           "e_caps", "clamp_on", "clamp_i", "clamp_p", "t_res")
COL = {name: i for i, name in enumerate(SCALARS)}
JCOL = {name: len(SCALARS) + NJ * i for i, name in enumerate(PER_JOINT)}
PUSH = len(SCALARS) + NJ * len(PER_JOINT)       # the pad's push, N: on the fist, on the forearm, friction on the fist. Then all of it as a
BAG_Q = PUSH + 9                                # force on the forearm's body (3) and its moment about the world's origin (3)
WIDTH = BAG_Q + 7
CODE = np.array([LIMITED_CODES["" if n == "none" else n] for n in LIMITERS], dtype=float)


class Ring:
    """The last n rows."""

    def __init__(self, n: int):
        self.n = int(n)
        self.a = np.zeros((self.n, WIDTH))
        self.count = 0

    def add(self, row) -> None:
        self.a[self.count % self.n] = row
        self.count += 1

    def since(self, first: int, last: int | None = None) -> np.ndarray:
        """Rows by running number, first to last (not included), as a copy. Lost rows are left out."""
        last = self.count if last is None else min(last, self.count)
        first = max(first, self.count - self.n, 0)
        if last <= first:
            return np.zeros((0, WIDTH))
        i, j = first % self.n, (last - 1) % self.n + 1
        return self.a[i:j].copy() if i < j else np.vstack([self.a[i:], self.a[:j]])


def joint(rows: np.ndarray, name: str) -> np.ndarray:
    return rows[:, JCOL[name]:JCOL[name] + NJ]


_kept: dict = {}


def _set_up(params: dict, target: dict, key):
    """Parameters, target and model, kept from the last call when nothing has changed."""
    key = (key if key is not None else repr(sorted(params.items())), repr(target))
    if _kept.get("key") != key:
        p = Params.load()
        p.apply(params)
        tgt = TargetSpec.from_json(target)
        _kept.update(key=key, value=(p, tgt, build_model(p, tgt)))
    return _kept["value"]


def derive(rows: np.ndarray, params: dict, target: dict, dt: float, info: dict, events=(), key=None) -> Run:
    """Every channel for these rows. params: Params.to_dict(). info goes into the summary.
    key: anything that changes when the parameters do, to save comparing them."""
    p, tgt, arm = _set_up(params, target, key)
    m, d = arm.mj, mujoco.MjData(arm.mj)
    n = len(rows)
    ids = np.array([arm.body_id[b] for b in ARM_BODIES])
    pose_ids = np.array([0, *ids] + ([arm.bag_body] if arm.bag_body >= 0 else []))
    root = int(m.body_rootid[ids[0]])
    fore, upper = arm.body_id["forearm"], arm.body_id["upper_arm"]
    rec = _Rec(n, m.nv, len(pose_ids))
    normal = np.asarray(tgt.normal, dtype=float)
    Q, W, TJ, F = joint(rows, "q"), joint(rows, "w"), joint(rows, "tau_joint"), rows[:, COL["force"]]
    jac, res, lost = np.zeros((3, m.nv)), np.zeros(6), np.zeros(n)
    qa, da = arm.qpos_adr, arm.dof_adr
    bag = arm.bag_body >= 0
    body, site = mujoco.mjtObj.mjOBJ_XBODY, mujoco.mjtObj.mjOBJ_SITE
    if bag:
        jnt = int(m.body_jntadr[arm.bag_body])
        bq, bd = int(m.jnt_qposadr[jnt]), int(m.jnt_dofadr[jnt])
    for i in range(n):
        d.qpos[qa], d.qvel[da], d.qfrc_applied[da] = Q[i], W[i], TJ[i]
        if bag:
            d.qpos[bq:bq + 4], d.qvel[bd:bd + 3] = rows[i, BAG_Q:BAG_Q + 4], rows[i, BAG_Q + 4:BAG_Q + 7]
        d.xfrc_applied[:] = 0.0
        if rows[i, PUSH:PUSH + 2].any():
            mujoco.mj_kinematics(m, d)
            f, t = rows[i, PUSH + 3:PUSH + 6], rows[i, PUSH + 6:PUSH + 9]
            d.xfrc_applied[fore] = [*f, *(t - np.cross(d.xipos[fore], f))]
            if bag:
                d.xfrc_applied[arm.bag_body] = [*(-f), *(np.cross(d.xipos[arm.bag_body], f) - t)]
        mujoco.mj_forward(m, d)
        mujoco.mj_rnePostConstraint(m, d)
        rec.Q[i], rec.W[i], rec.A[i] = Q[i], W[i], d.qacc[da]
        rec.CF[i], rec.COM[i] = d.cfrc_int[ids], d.subtree_com[root]
        if d.nefc:
            rec.EXT[i] = touching(m, d, ids, rec.COM[i])
        rec.P[i, :, :3], rec.P[i, :, 3:] = d.xpos[pose_ids], d.xquat[pose_ids]
        mujoco.mj_fullM(m, d, rec.M[i])
        mujoco.mj_jacSite(m, d, jac, None, arm.fist_site)
        rec.JP[i], rec.V[i] = jac, d.qvel
        for k, b in enumerate((upper, fore)):
            mujoco.mj_objectAcceleration(m, d, body, b, res, 1)
            rec.ACC[i, k] = res
            mujoco.mj_objectVelocity(m, d, body, b, res, 1)
            rec.OM[i, k] = res[:3]
        if d.xfrc_applied[fore].any():                  # what the pad takes from the arm: all its push along the way the arm goes
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, fore, res, 0)
            lost[i] = -float(d.xfrc_applied[fore, :3] @ res[3:] + d.xfrc_applied[fore, 3:] @ res[:3])
        mujoco.mj_objectAcceleration(m, d, site, arm.fist_site, res, 0)
        rec.FA[i], rec.FV[i], rec.FP[i] = res[3:], jac @ d.qvel, d.site_xpos[arm.fist_site]
    rec.n = n
    S = rec.S
    for name in ("t", "force", "sup_v", "sup_i", "sup_p", "sup_state", "sup_timer", "sup_avg", "sup_duty", "bus_v", "e_caps",
                 "clamp_on", "clamp_i", "clamp_p", "t_res"):
        S[:n, _S.index(name)] = rows[:, COL[name]]
    S[:n, _S.index("depth")] = np.where(F > 0.0, np.maximum(rows[:, COL["depth"]], 0.0), 0.0)
    wa = rec.V[:n][:, da]
    S[:n, _S.index("ke")] = 0.5 * np.einsum("ni,nij,nj->n", wa, rec.M[:n][:, da][:, :, da], wa)

    def total(x):                                   # J since the first row
        return np.concatenate([[0.0], np.cumsum(x)[:-1]]) * dt if n else np.zeros(0)
    pe = joint(rows, "p_elec")
    S[:n, _S.index("e_supply")] = total(rows[:, COL["sup_p"]])
    S[:n, _S.index("e_cu")] = total(joint(rows, "p_cu").sum(1))
    S[:n, _S.index("e_gear")] = total(joint(rows, "p_gear").sum(1))
    S[:n, _S.index("e_clamp")] = total(rows[:, COL["clamp_p"]])
    S[:n, _S.index("e_target")] = total(lost)
    S[:n, _S.index("fore")], S[:n, _S.index("rub")] = rows[:, PUSH + 1], rows[:, PUSH + 2]
    S[:n, _S.index("e_returned")] = total(np.maximum(-pe, 0.0).sum(1))
    for k in range(NJ):
        for c, name in enumerate(_SJ):
            v = rows[:, JCOL[name] + k]
            S[:n, _NS + k * _NSJ + c] = CODE[v.astype(int)] if name == "limited" else v
    grav = np.array(m.opt.gravity) if p["sim.gravity"] > 0 else np.zeros(3)
    ns = SimpleNamespace(rec=rec, p=p, kind=tgt.kind, n=normal, dadr=da, bag=bag, _gravity=grav)
    t, ch, poses = _Sim.channels(ns)
    meta = {
        "id": None, "simulated": True, "kind": "hit", "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "params": p.to_dict(), "changed": p.changed(), "program": {"name": info.get("name", "hit")}, "target": tgt.to_json(),
        "dt": dt, "fist_radius": p["geometry.fist_collision_radius"],
        "bodies": ["base", *ARM_BODIES] + (["bag"] if bag else []), "joints": list(JOINTS), "limits": info.get("limits"),
        "versions": {"kinetica": __version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
                     "python": platform.python_version()},
    }
    summary = dict(info)
    if n:
        summary["tau_gear_peak"] = {j: float(np.max(np.abs(ch[f"j.{j}.tau_gear"]))) for j in JOINTS}
        summary["stress_peak"] = float(max(ch["limb.upper.stress"].max(), ch["limb.fore.stress"].max()))
        summary["mount_moment_peak"] = float(ch["mount.m"].max())
    return Run(id=f"unsaved-{uuid.uuid4().hex[:8]}", meta=meta, t=t, channels=ch, poses=poses, events=list(events), summary=summary)


def limited_by(rows: np.ndarray, press=None) -> dict:
    """What held the arm back in these rows: how the driving work of the punch divides over the joints, and over what
    limited each of them while it gave its part. All the shares together are 1. The joint that gave the most under a
    limit is the main one, because that is where more would have helped most: share is all it gave under limits, and
    limiter the one it gave the most under.

    press: N.m, each joint's torque limit. For a push, which moves nothing: torque as a share of its limit stands
    for work then.
    """
    code = joint(rows, "limited").astype(int)
    if press is None:
        part = np.maximum(joint(rows, "tau_em") * joint(rows, "w"), 0.0)
    else:
        part = np.abs(joint(rows, "tau_em")) / np.maximum(np.asarray(press, dtype=float), 1e-9)
    total = float(part.sum())
    shares = {j: {name: float(part[code[:, k] == c, k].sum()) / total if total > 0.0 else 0.0 for c, name in enumerate(LIMITERS)}
              for k, j in enumerate(JOINTS)}
    share, j = max((sum(shares[j][c] for c in LIMITERS[1:]), j) for j in JOINTS)
    c = max(LIMITERS[1:], key=shares[j].get)
    if share <= 0.0:
        return {"joint": None, "limiter": "none", "share": 0.0, "label": "Nothing", "joints": shares}
    return {"joint": j, "limiter": c, "share": share, "label": f"{j.capitalize()} {c}", "joints": shares}
