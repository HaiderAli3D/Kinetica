"""The live engine: one arm that is always running and always answers.

    from kinetica.engine.engine import Engine
    e = Engine(background=False)                 # no helper process: planning happens inside the call
    e.command({"type": "strike"})                # hit the middle of the pad
    e.step(2000)                                 # half a second
    e.take_hits()[0]["force"]                    # N, simulated

command(msg) never raises and never waits. step(n) advances n steps of engine.dt. frame() is what
a window draws. take_hits() gives finished hits once each; hit(id) gives one with every channel.

One step: read the state, the pad's force, the motors' own loops under the limits in force, MuJoCo,
the bus, the heat, one captured row. The controller comes in between once per control cycle, as a board
on a CAN bus would (engine/board.py), and planning takes the time it would take. Limits are read on
every step, so a change of power mode acts at once. Whatever goes wrong (a motor fault, a supply trip, a state that is not
finite, a bug) the arm carries on by itself within engine.recover_time and says why.

Messages (all SI, angles in rad unless named deg):
  goal     pos [x, y, z], swivel?, drag?       fist goal. drag true: part of a drag
  release                                       the drag is over
  jog      v [x, y, z]                          move the goal steadily, zeros stop it. Scaled by follow.jog_speed
  swivel   value | delta                        elbow swivel
  pose     name | q [4]                         guard, rest, reach, or joint angles
  strike   pos [x, y, z] | uv [u, v] | nothing  hit that spot of the pad, or its middle
  aim      uv [u, v] | nothing                  the spot a hand points at: worked out while the arm is idle, frame aim_force
  punch    name                                 press (as a tap on Strike), or a style of config/strikes.json
  press    down?                                Strike: true pressed, false let go, nothing a tap
  pad      kind?, pos?, normal? | turn?, tilt?, auto?, reset?
  limits   mode? and any field of Limits
  cool                                          every temperature back to the room's
  params   set {key: value} | reset [keys]      rebuilds the arm where it is, moving as it moves
  reset                                         pad and temperatures back to the start, and the arm goes to guard
Every number that comes out is simulated.
"""
from __future__ import annotations

import json
import math
import time
import traceback
from collections import OrderedDict, deque
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from ..physics.contact import PadContact, friction_of
from ..physics.electrical import PowerSystem, _Rolling
from ..physics.model import ARM_BODIES, _bag_layout, build_model
from ..physics.params import JOINTS, Params
from ..physics.channels import SUPPLY_STATE_CODES
from ..physics.program import load_program
from ..physics.runner import push_along, push_limits
from ..physics.target import TargetSpec, _face_axes, load_targets
from ..physics.thermal import MotorThermal, ResistorThermal
from . import kernel
from .capture import COL, Ring, derive, joint, limited_by
from .follow import NJ, FastIK
from .limits import HEAT, LIMITERS, TORQUE, Drive, Limits, heat_share, preset
from .punch import FAR, LOCKED, REACH, STRETCH, WAY, WEAK, Boxer
from .route import Router
from .strike import LAND_OK, Planner
from .board import Board
from .timing import Warm
from .worker import Helper, Inline

CONFIG = Path(__file__).resolve().parents[1] / "config"
KINDS = {"firm": "firm_bag_5cm", "soft": "soft_pad_10cm", "bag": "heavy_bag", "none": "none"}
MAX_SPEED = 400.0          # rad/s, a joint faster than this is a broken state, not a motion
RETRY = 0.05               # s, a step that fails again within this after a recovery needs a gentler one
NEARLY = 0.015             # m, a landing this near the point can be put right in flight
REHEARSALS = 3             # throws of a strike on the other arm before the click: one differs from the next by the noise of the sensors
GOAL_FAR = 5.0             # m, goals are clipped to this before anything else is done with them
UP = np.array([0.0, 0.0, 1.0])
ROUND = math.radians(200.0)        # rad, a shoulder further round than this counts from the other side
PIN = 1000.0                       # kg.m^2 on a joint that is locked
GRAZE = 0.004              # m, a fist that is no deeper in the pad than this has only brushed it: its punch goes on
PRESS = "press"            # the name of Strike among the punches: straight at the pad with everything, and on into it while the button is down


def normal_of(turn: float, tilt: float) -> tuple:
    """Pad normal from turn (rad, about the vertical, 0 faces the arm) and tilt (rad, positive faces up)."""
    return (math.sin(turn) * math.cos(tilt), -math.cos(turn) * math.cos(tilt), math.sin(tilt))


def turn_tilt(n) -> tuple[float, float]:
    tilt = math.asin(max(-1.0, min(1.0, float(n[2]))))
    return (0.0 if math.hypot(n[0], n[1]) < 1e-9 else math.atan2(float(n[0]), -float(n[1]))), tilt


def _vec(v, n: int, what: str) -> list[float]:
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be {n} numbers") from None
    if len(out) != n or not all(math.isfinite(x) for x in out):
        raise ValueError(f"{what} must be {n} finite numbers")
    return out


class Engine:
    def __init__(self, params: Params | None = None, background: bool = True):
        self.p = (params or Params.load()).copy()
        self.background = background
        self._helpers = None
        self.locks: dict = {}                     # {joint number: rad}: motors that hold their angle whatever is asked of the arm
        self.locks_no = 0                         # counts the changes of it
        self._poses = {k: tuple(math.radians(v) for v in q) for k, q in json.loads((CONFIG / "poses.json").read_text()).items()}
        self._punches = json.loads((CONFIG / "strikes.json").read_text())["punches"]
        self.targets = load_targets()
        self._home = load_program("straight_guard").target_pose
        self.limits = Limits()
        self._custom = None
        self.t = 0.0
        self.steps = 0
        self.events: deque = deque(maxlen=400)
        self._event_no = 0
        self.hits: OrderedDict = OrderedDict()
        self._new_hits: list = []
        self.on_capture = None                    # f(hit id, arguments of capture.derive): takes the rows instead of a helper
        self._hit_no = 0
        self._failed, self._failed_at = 0, -(10 ** 9)
        self._n = 0                               # control cycles since the start
        self.auto_place = True
        self.pad_kind = "firm"
        self.pad = self._home_pad("firm")
        self._build(self._poses["guard"])
        if not self.planner.lib:
            self.event("slow", "Slow strike planning", trace=kernel.why())

    # ================================================================== building
    def _home_pad(self, kind: str) -> TargetSpec:
        """The pad where a straight punch from guard lands (config/punches/straight_guard)."""
        r, n = self.p["geometry.fist_collision_radius"], self._home["normal"]
        return self.targets[KINDS[kind]].placed([x - v * r for x, v in zip(self._home["pos"], n)], n)

    def _build(self, q, w=(0.0,) * 4, keep_heat: bool = False) -> None:
        """Every model from the parameters, with the arm at q. Used at the start and after a parameter change."""
        p = self.p
        heat = list(zip(self.tw, self.tc)) if keep_heat else None
        self.dt = float(p["engine.dt"])
        self._load_keep = math.exp(-float(p["engine.control_every"]) / 0.03)       # the joint that is named changes no faster than a hand can read
        self.steps = int(round(self.t / self.dt))          # the clock goes on when the step changes
        self.every = max(1, int(round(p["engine.control_every"] / self.dt)))
        self.drive = Drive(p)
        self.loop = Board(p, self.drive, self.dt, self.every)
        self.twin = Board(p, self.drive, self.dt, self.every, self.loop)                  # its picture alone, to look ahead with
        self.ramp = [float(p[f"motor.{j}.torque_rate"]) * self.dt for j in JOINTS]         # N.m in one step
        self.planner = Planner(p)
        self._locked()
        self.punches = self._punches
        self.thermals = [MotorThermal(p, j) for j in JOINTS]
        if heat:
            for th, (a, b) in zip(self.thermals, heat):
                th.t_winding, th.t_case = a, b
        self.tw, self.tc = [t.t_winding for t in self.thermals], [t.t_case for t in self.thermals]
        self._th = [t._coeffs(self.dt) for t in self.thermals]
        self.ambient = float(p["environment.t_ambient"])
        self.t_hold = float(p["control.t_hold"])
        self.t_fault = [float(p[f"motor.{j}.t_fault"]) for j in JOINTS]
        self.fist_r = float(p["geometry.fist_collision_radius"])
        self.idle_w = float(p["supply.idle_w"])
        self.overload_time = float(p["supply.t_overload"])
        self._hot = [False] * NJ
        self._soft_until = 0.0
        self.v_set = float(p["supply.v_set"])
        self.wire = float(p["supply.r_out"]) + 2.0 * float(p["wiring.trunk_length"] * p["wiring.trunk_r_per_m"]) + float(p["wiring.branch_length"] * p["wiring.branch_r_per_m"])      # ohm, supply to a motor when two share the load
        self.fp = p.group("follow")
        self.sp = p.group("strike")
        self.pp = p.group("punch")
        self.ep = p.group("engine")
        self.contact_delay = float(p["control.contact_delay"])
        self.push_torque = push_limits(p)["peak"]
        self.rp = p.group("route")
        self.ring = Ring(int((self.ep["capture_before"] + self.ep["capture_after"] + 0.6) / self.dt))
        self._model(q, w)
        self._reset_control(q)
        self._apply_limits(self.limits, reset_power=True)
        self._param_dict = p.to_dict()
        self._ones: OrderedDict = OrderedDict()          # strikes already worked out, by pad, limits, pose and point
        self._tried: dict = {}                           # and what each of them gave another arm, throw by throw (engine/rehearse.py)
        self._trying = None                              # the one that is being thrown there now
        self.punch_ahead: dict = {}                      # {punch: {"force", "depth"} or {"force": None, "why"}}, None while it is being found out
        self.punch_ahead_no, self._ahead_of = getattr(self, "punch_ahead_no", 0) + 1, None      # counts the changes of it; the pad and limits it is for
        self._asked_spot, self._asked_t = None, 0.0      # the newest of them asked for because a hand points there
        self._asked: dict = {}                           # and those being worked out: {key: tag}
        self._lasts: dict = {}                           # s, how long each punch took from its start to the pad, the last time it was worked out
        self._late: list = []                            # answers that are in, but would not be yet: (when, tag, strike)
        if self._helpers is None:
            make = Helper if self.background else Inline
            first = make(self._param_dict)
            self._helpers = (first, make(self._param_dict) if self.background else first)      # strikes, channels
        else:                                            # the same processes with the new arm: nothing to wait for
            for h in dict.fromkeys(self._helpers):
                h.setup(self._param_dict)

    def _model(self, q, w=(0.0,) * 4) -> None:
        """The MuJoCo model for the present pad kind, with the arm at (q, w)."""
        self.arm = arm = build_model(self.p, self.pad)
        self.m = m = arm.mj
        m.opt.timestep = self.dt
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
        self.d = d = mujoco.MjData(m)
        self.site, self.fore = arm.fist_site, arm.body_id["forearm"]
        self.bag = arm.bag_body >= 0
        if self.bag:
            j = int(m.body_jntadr[arm.bag_body])
            self._bq, self._bd = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            m.dof_damping[self._bd:self._bd + 3] = self.ep["bag_damping"]
            self._jac2 = np.zeros((3, m.nv))
        self._jac3 = np.zeros((3, m.nv))
        self.pose_ids = np.array([0] + [arm.body_id[b] for b in ARM_BODIES] + ([arm.bag_body] if self.bag else []))
        d.qpos[:NJ], d.qvel[:NJ] = q, w
        self._jac = np.zeros((3, m.nv))
        self.pc = PadContact(self.p, m.nv)
        self.loop.reset(q, w)
        self.M, self.h = self.loop.M, self.loop.h
        self._at = 0                              # a control cycle begins with the next step
        self._fore_first = False                  # the forearm met the pad before the fist did
        self._slope = [0.0] * NJ
        self._xfrc = False
        self._pin()
        mujoco.mj_forward(m, d)
        self.q, self.w = [float(v) for v in q], [float(v) for v in w]
        self.fist = d.site_xpos[self.site].tolist()
        self._pad_moved(first=True)

    def _reset_control(self, q) -> None:
        q = [float(v) for v in q]
        self.mode = "follow"
        self.seq = None                           # the strike being made ready, thrown or finished
        self._snap = None                         # the pose straight off the pad after a hit, and since when the arm makes for it
        self._hung = getattr(self, "_hung", None)   # the heavy bag as it was put there, while it is turned to meet a punch
        self._sides: dict = {}                    # and how it is turned for each, {(the bag as it hangs, punch): pad}
        self._path = None                         # the timed path the arm is on, and how far along it is, s
        self.queued: deque = deque()
        self.aim = None                           # [u, v] of the pad a hand points at
        self.goal_q, self.goal_w = list(q), [0.0] * NJ
        self.goal = [float(v) for v in self.ik.fist(q)]     # fist goal as asked
        self._goal_after = None                   # (goal, swivel) the arm has again once it is back in the pose a Strike began in
        self.goal_is_pose = True
        self.swivel = None
        self._goal_fist = self.goal
        self.reachable = True                     # the middle of the pad
        self._reach_key = None
        self.gap = 0.0                            # m, how far the arm's reach leaves the fist from the goal
        self._drag = None                         # (from, to, start, duration) of the goal's present stretch
        self._dragging = False                    # the last goal was part of a drag
        self._drive = None                        # (m behind the face, s until when): a hand is driving the fist into the pad
        self._at_pad = False                      # the hand has taken the fist to the pad's face or behind it: a brush on the way past is no hit
        self._struck = False                      # it has, and has not come out again: what follows is no second hit
        self._last_goal_t = -9.0
        self._jog = None
        self._ik_goal = None
        self._stall_t = 0.0
        self.stalled = False
        self._deep, self._push = 0.0, 0.0         # m, how deep in the pad the hand asks the fist to be, and N, what the arm presses with for it now
        self._rests = False                       # the fist has come to rest on the face, and pushes
        self._deep_at = 0.0                       # m, about how deep it is while it pushes
        self._let_go = False                      # the hand is off: a goal the fist cannot have becomes the place it has
        self._load = [0.0] * NJ                   # W, driving power each joint gave lately while something limited it
        self._holding = False                     # a hand is on the fist: goals come from a drag that is not over
        self._by_hand = False                     # the present motion was asked for by a goal, so what it meets is a hit
        self._way: list = []                      # poses to pass on the way to _way_to
        self._way_to = None
        self._way_t = -9.0
        self._stepping = False                    # the first pose on the way only gets the arm clear of the post
        self._tries = 0                           # ways looked for because the last one ended against the post
        self._caught_t = self._rest_t = 0.0
        self._again_t = self._beside_t = -9.0
        self._no_way, self._no_way_to = False, None
        self._said = ("", -9.0)                   # what was last said to be in the way, and when
        self._rest_key, self._rest_q = None, None  # where a pose goal can really be held
        self._straight = True                     # joints move together, on a straight line in joint angles
        self._slow = None                         # rad/s, while the elbow changes side in a slow drag
        self.tau_ask = [0.0] * NJ
        self.given = None                         # N.m, what the motors give now, before the power limit. None: just started
        self._target_q = self.goal_q
        self.trip_until = 0.0
        self.trip_reason = ""
        self.good = list(q)
        self.contact = False
        self.force = self.depth = self.rate = 0.0
        self.fore_force = 0.0                     # N, the pad's push on the forearm and elbow
        self.touch = None
        self.code = [0] * NJ
        self.em, self.tj, self.cur = [0.0] * NJ, [0.0] * NJ, [0.0] * NJ
        self.pe, self.pcu, self.avail = [0.0] * NJ, [0.0] * NJ, [0.0] * NJ
        self.p_supply = self.i_supply = 0.0
        self.v_bus = self.v_set
        self.pcu_avg = [0.0] * NJ
        self.speed = 0.0
        self._still = 0.0

    def close(self) -> None:
        self._close_helpers()

    def _close_helpers(self) -> None:
        for h in set(self._helpers or ()):
            h.close()
        self._helpers = None

    # ================================================================== events
    def event(self, kind: str, text: str = "", **more) -> None:
        self._event_no += 1
        self.events.append({"n": self._event_no, "t": self.t, "type": kind, "text": text, **more})

    # ================================================================== commands
    def command(self, msg: dict) -> dict:
        """Act on a message. Returns {"ok": True, ...} or {"ok": False, "error": why}. Never raises."""
        try:
            f = getattr(self, "_cmd_" + str(msg.get("type")), None) if isinstance(msg, dict) else None
            if f is None:
                return {"ok": False, "error": f"unknown message {msg.get('type') if isinstance(msg, dict) else msg!r}"}
            out = f(msg)
            return {"ok": True, **(out or {})}
        except (ValueError, KeyError, TypeError) as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:                               # a bug must not stop the arm
            self.event("error", f"{type(e).__name__}: {e}", trace=traceback.format_exc())
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _cmd_goal(self, msg) -> None:
        g = [max(-GOAL_FAR, min(GOAL_FAR, v)) for v in _vec(msg.get("pos"), 3, "pos")]
        self.swivel = None if msg.get("swivel") is None else _vec([msg["swivel"]], 1, "swivel")[0]     # else the elbow stays put
        self._jog = None
        drag = bool(msg.get("drag"))
        self._holding, self._by_hand, self._let_go = drag, True, False
        self._set_goal(g, drag)
        self._drive_in(g, drag)
        self._dragging = drag
        self._ret_goal()

    def _drive_in(self, g, drag: bool) -> None:
        """A hand that goes fast into the pad takes the fist there as fast: the arm does not brake before the face, and the faster the hand the
        further behind it the arm aims. Only where the hand itself has gone past the face: one that waves about before it never strikes."""
        n, face, d = self.n, self.face, self._drag
        self._at_pad = self.pad.kind != "none" and sum((a - b) * c for a, b, c in zip(g, face, n)) < self.fist_r
        if not drag or not self._at_pad:
            self._drive, self._struck = None, False
        elif d and self.pc.on is None and d[3] > 0.0:
            pace = sum((a - b) * c for a, b, c in zip(d[0], d[1], n)) / d[3]
            if pace > self.fp["drive_speed"]:
                deep = min(self.fp["drive_time"] * pace, self.fp["drive_depth"])
                self._drive = max(deep, self._drive[0] if self._drive else 0.0), self.t + self.fp["drive_for"]

    def _ret_goal(self) -> None:
        """A goal set while a strike is on is where the arm goes afterwards. One still getting ready is given up."""
        self.queued.clear()
        s = self.seq
        if s and s["stage"] in ("ready", "hold"):
            self.seq = None

    def _set_goal(self, g, joined: bool) -> None:
        now = self.t
        gap = now - self._last_goal_t
        here = self._goal_now()
        if joined and self._dragging and 0.0 < gap <= self.fp["goal_gap"]:
            self._drag = (here, g, now, gap)
        elif joined and gap <= 0.0 and self._drag:
            self._drag = (self._drag[0], g, self._drag[2], self._drag[3])
        else:
            self._drag = None
        self.goal = list(g)
        self.goal_is_pose, self._goal_after = False, None
        self._last_goal_t = now
        self._unstall()

    def _goal_now(self) -> list:
        """The fist goal on its way from the last message's place to the newest one."""
        if self._drag is None:
            return self.goal
        a, b, t0, T = self._drag
        s = (self.t - t0) / T
        if s >= 1.0:
            return b
        return [x + (y - x) * s for x, y in zip(a, b)]

    def _cmd_release(self, msg) -> None:
        self._dragging = self._holding = False
        self._ik_goal = self._drive = None
        self._struck = False
        self._let_go = not self.goal_is_pose

    def _cmd_jog(self, msg) -> None:
        v = _vec(msg.get("v"), 3, "v")
        self._jog = [max(-10.0, min(10.0, x)) * self.fp["jog_speed"] for x in v] if any(v) else None
        if self._jog:
            if self.gap > 0.005 and not self.goal_is_pose:   # from where the fist is, not from a place it never got to
                self.goal, self._drag = [float(x) for x in self._goal_fist], None
            self._dragging = self._holding = self._let_go = False
            self._by_hand = True
            self._ret_goal()

    def _locked(self) -> None:
        """The ways, the IK, the poses and the punches of an arm whose locked joints are no joints. Some 40 ms of work."""
        p, L = self.p, self.locks
        self.poses = {k: tuple(L.get(i, v) for i, v in enumerate(q)) for k, q in self._poses.items()}
        self.router = Router(p, self.poses.values(), L)
        self.ik = FastIK(p, self.router, L)
        self.boxer = Boxer(p, self.planner, self.router, self.ik, {k: v for k, v in self._punches.items() if v.get("hit")}, self.poses["guard"])
        self.loop.locks = self.twin.locks = dict(L)
        self._mine = np.array([0.0 if k in L else 1.0 for k in range(NJ)])         # 1: this joint can turn
        self.lo, self.hi = [float(v) for v in self.ik.lo], [float(v) for v in self.ik.hi]

    def _cmd_lock(self, msg) -> dict:
        """Lock motors where they stand, or let them go. A punch on its way is given up."""
        joint, on = msg.get("joint"), msg.get("on")
        if joint != "all" and joint not in JOINTS:
            raise ValueError(f"joint is all or one of {', '.join(JOINTS)}")
        if not isinstance(on, bool):
            raise ValueError("on is true or false")
        new = dict(self.locks)
        for k in range(NJ) if joint == "all" else (JOINTS.index(joint),):
            if not on:
                new.pop(k, None)
            elif k not in new:
                end = self.goal_q[k]                         # where it is, or where it was just about to come to rest
                new[k] = float(end if abs(end - self.q[k]) < 0.03 and abs(self.w[k]) < 0.3 else min(max(self.q[k], float(self.p[f"limits.{JOINTS[k]}.q_min"])), float(self.p[f"limits.{JOINTS[k]}.q_max"])))
        self._set_locks(new)
        return {"locks": self._locks_json()}

    def _set_locks(self, new: dict) -> None:
        if new == self.locks:
            return
        self.locks, self.locks_no = new, self.locks_no + 1
        self.queued.clear()
        if self.seq or self.mode == "strike":
            self.seq = None
            if self.mode == "strike":
                self.mode = "follow"
        self._path = self._snap = self._drive = None
        self._locked()
        self._pin()
        self._ones.clear()
        self._way, self._way_to, self._ik_goal, self._rest_key = [], None, None, None
        self._sides.clear()
        keep = [new.get(k, v) for k, v in enumerate(self.goal_q)]
        if self.goal_is_pose:
            self._go_pose(keep)
        else:
            self.goal_q = keep
            if self._drag is None:                           # no hand is at it: the fist stays where it is
                self.goal = [float(v) for v in self.fist]
        self._target_q = self.goal_q
        self._unstall()

    def _locks_json(self) -> dict:
        return {JOINTS[k]: v for k, v in sorted(self.locks.items())}

    def _cmd_swivel(self, msg) -> None:
        if self.ik.few:                                      # the elbow has nowhere to go with the fist where it is
            return
        if msg.get("value") is not None:
            self.swivel = _vec([msg["value"]], 1, "value")[0]
        else:
            self.swivel = (self.ik.swivel(self.goal_q) if self.swivel is None else self.swivel) + _vec([msg.get("delta")], 1, "delta")[0]
        self.swivel = math.remainder(self.swivel, 2 * math.pi)
        self.goal_is_pose = False
        self._ik_goal = None
        self._unstall()

    def _cmd_pose(self, msg) -> None:
        if msg.get("q") is not None:
            q = _vec(msg["q"], NJ, "q")
        else:
            if msg.get("name") not in self.poses:
                raise ValueError(f"unknown pose {msg.get('name')!r}")
            q = self.poses[msg["name"]]
        self._ret_goal()
        self._go_pose(q)

    def _go_pose(self, q) -> None:
        turn = 2.0 * math.pi * round((self.q[0] - q[0]) / (2.0 * math.pi))
        if self.lo[0] <= q[0] + turn <= self.hi[0]:          # the short way round
            q = [q[0] + turn, *q[1:]]
        self.goal_q = [min(max(float(v), lo), hi) for v, lo, hi in zip(q, self.lo, self.hi)]
        self.goal_w = [0.0] * NJ
        self.goal = [float(v) for v in self.ik.fist(self.goal_q)]
        self.goal_is_pose, self._goal_after = True, None
        self.swivel = None
        self.gap = 0.0
        self._drag = self._jog = self._ik_goal = None
        self._holding = self._by_hand = self._let_go = False
        self._unstall()

    def _cmd_aim(self, msg) -> None:
        edge = 0.95 * self.pad.half_size
        self.aim = None if msg.get("uv") is None else [max(-edge, min(edge, v)) for v in _vec(msg["uv"], 2, "uv")]

    def _cmd_strike(self, msg) -> dict:
        if self.pad.kind == "none":
            raise ValueError("no pad to hit")
        if msg.get("uv") is not None:
            uv = _vec(msg["uv"], 2, "uv")
        elif msg.get("pos") is not None:
            r = np.array(_vec(msg["pos"], 3, "pos")) - self.face_np
            uv = [float(r @ self.a1), float(r @ self.a2)]
        else:
            uv = [0.0, 0.0]
        edge = 0.95 * self.pad.half_size
        self._request({"source": "strike", "uv": [max(-edge, min(edge, v)) for v in uv], "punch": None})
        return {"uv": uv}

    def _cmd_punch(self, msg) -> None:
        name = msg.get("name")
        if name not in self.punches:
            raise ValueError(f"unknown punch {name!r}")
        if name == PRESS:                                    # as a tap on its button: this is how it is repeated
            self._cmd_press({})
            return
        if self.pad.kind == "none":
            raise ValueError("no pad to hit")
        self._request({"source": name, "uv": [0.0, 0.0], "punch": self.punches[name]})

    def _cmd_press(self, msg) -> None:
        """Strike, the plain one: the fist's goal is set a little inside the pad, and the arm goes there with all it has from wherever it is."""
        down = msg.get("down")
        if down is not None and not isinstance(down, bool):
            raise ValueError("down is true or false")
        if down is False:                                    # let go: one that has not landed yet hits and comes back
            for r in (self.seq, *self.queued):
                if r and r["source"] == PRESS:
                    r["held"] = False
            return
        if self.pad.kind == "none":
            raise ValueError("no pad to hit")
        self._request({"source": PRESS, "uv": None, "punch": None, "held": bool(down)})

    def _cmd_pad(self, msg) -> dict:
        if msg.get("reset"):
            self.auto_place = True
            self._hung = None
            self._place(self._home_pad(self.pad_kind))
        kind = msg.get("kind", self.pad_kind)
        if kind not in KINDS:
            raise ValueError(f"pad kind is one of {', '.join(KINDS)}")
        pos, normal = (self._hung or self.pad).pos, (self._hung or self.pad).normal
        if msg.get("pos") is not None:
            pos = [max(-2.0, min(2.0, v)) for v in _vec(msg["pos"], 3, "pos")]
            self.auto_place = False
        if msg.get("normal") is not None:
            normal = _vec(msg["normal"], 3, "normal")
            self.auto_place = False
        elif msg.get("turn") is not None or msg.get("tilt") is not None:
            turn, tilt = turn_tilt(normal)
            turn = turn if msg.get("turn") is None else _vec([msg["turn"]], 1, "turn")[0]
            tilt = tilt if msg.get("tilt") is None else max(-math.pi / 2, min(math.pi / 2, _vec([msg["tilt"]], 1, "tilt")[0]))
            normal = normal_of(turn, tilt)
            self.auto_place = False
        if isinstance(msg.get("auto"), bool):
            self.auto_place = msg["auto"]
        self.pad_kind = kind
        if kind == "bag" and not self.auto_place:            # it hangs: its face looks to the side it was given, or at the shoulder where that was up or down
            across = math.hypot(normal[0], normal[1])
            x, y = (normal[0], normal[1]) if across > 0.2 else (-pos[0], -pos[1]) if math.hypot(pos[0], pos[1]) > 0.05 else (0.0, -1.0)
            normal = [x / math.hypot(x, y), y / math.hypot(x, y), 0.0]
        was, self._hung = self.pad, None
        self._place(self.targets[KINDS[kind]].placed(pos, normal))
        self._under_way(was)
        return {"pad": self._pad_json()}

    def _under_way(self, was) -> None:
        """The pad has been changed: what this means for the strike that is on."""
        r, pad = self.seq, self.pad
        if not r or r["stage"] not in ("ready", "throw") or r["pad"] == pad and was == pad:
            return
        if pad.kind == "none":
            r["pad"] = pad
            if r["stage"] == "ready":
                self.seq = self._path = None
            elif r["throw"]:                                 # nothing would stop the arm at the end of it but its own joints
                self._strike_over("gone")
        elif r["punch"] and self.auto_place:                 # it still goes to where this punch lands, as what it is now
            r["pad"] = pad.placed(r["pad"].pos, r["pad"].normal)
        elif r["stage"] == "ready":
            if r["pad"] != pad:
                self._begin(r)                               # it has moved under a strike being made ready
        elif r["punch"]:
            r["pad"] = pad                                   # the hand has put it there, and there it stays: the punch follows it if it still can
            if was != pad and not r["touched"] and self._path and self._path["t"] < r["t_contact"] - self.pp["early"] and r["tries"] < 3:
                self._anew(r)

    def _anew(self, r) -> None:
        """The same punch again, from where the arm is and however it moves."""
        self.mode, r["stage"], r["throw"], r["tries"] = "follow", "ready", None, r["tries"] + 1
        self._target_q = list(self.loop.lq)
        self._shape(r) if r["punch"] else self._set_on(r)

    def _place(self, pad: TargetSpec) -> None:
        if pad == self.pad:
            return
        rebuild = "bag" in (pad.kind, self.pad.kind) and pad.kind != self.pad.kind
        self.pad = pad
        if rebuild:
            self._model(self.q, self.w)
        else:
            self._pad_moved()

    def _pad_moved(self, first: bool = False) -> None:
        pad = self.pad
        n = np.asarray(pad.normal, dtype=float)
        self.n = n.tolist()
        ax = _face_axes(n)
        self.a1, self.a2 = ax[0], ax[1]
        self.ax1, self.ax2 = ax[0].tolist(), ax[1].tolist()
        self.face = [float(v) for v in pad.pos]
        self.face_np = np.array(self.face)
        self.aim_np = self.face_np + n * self.fist_r
        self.pad_key = self._pad_key(pad)
        self.pad_t = self.t
        if self.bag:
            lay = _bag_layout(pad)
            b = self.arm.bag_body
            self.m.body_pos[b], self.m.body_ipos[b], self.m.site_pos[self.arm.bag_site] = lay["pivot"], lay["com_local"], lay["face_local"]
            mujoco.mj_kinematics(self.m, self.d)
        # a pad put down over the fist does not throw it out: it counts again once the fist is clear
        self.pc.place(pad)
        self.pc.clear()
        self.pc.on = "inside" if pad.kind != "none" and self.pc.overlaps(self.fist, self.face) else None
        self.pc.cover(self.fist, self.d.xpos[self.fore].tolist(), self.face)
        self.d.xfrc_applied[:] = 0.0
        self.force = self.fore_force = 0.0
        self.contact = False
        self._ik_goal = None
        if not first:
            self._unstall()

    @staticmethod
    def _pad_key(pad) -> tuple:
        return pad.kind, pad.k, pad.n_exp, pad.damping, pad.half_size, pad.thickness, tuple(round(v, 5) for v in (*pad.pos, *pad.normal))

    def _cmd_limits(self, msg) -> dict:
        fields = {k: v for k, v in msg.items() if k not in ("type", "mode", "simulated", "id", "n")}
        mode = msg.get("mode")
        if mode == "custom" and self.limits.mode == "real":      # to change something about the real supply
            lim = self.limits.changed({})
        else:
            lim = self.limits if mode is None else preset(mode, self.p, self._custom)
        if fields:
            lim = lim.changed(fields)
        if lim.mode == "custom":
            self._custom = lim
        self._apply_limits(lim)
        return {"limits": lim.to_json()}

    def _apply_limits(self, lim: Limits, reset_power: bool = False) -> None:
        was = self.limits
        self.limits = lim
        if reset_power or lim.sag != was.sag:
            real = self.p.copy()
            real.set("supply.ideal", False)
            self.power = PowerSystem(real, NJ)
            self.power.arrays = False
            self.power.t_overload = math.inf               # the engine keeps the overload clock itself
            self.rth = ResistorThermal(self.p)
            self.rolling = _Rolling(float(self.p["supply.avg_window"]))
            self.v_m = [self.v_set] * NJ
            self.over_t = 0.0
            self.ps = None
        self.power.i_peak = lim.max_current if lim.max_current is not None else 1e5
        most = (lim.max_current or 1e5) * self.v_set
        # what the supply cannot pass, at every instant, and what the controller keeps to by itself, once per cycle
        caps = [v for v in (lim.max_power, most if lim.max_current is not None and not lim.sag else None) if v is not None]
        cap = min(caps) if caps else 0.0                    # W from the supply, 0: none
        budget = lim.budget * (1.0 - float(self.p["power.budget_margin"])) if lim.budget is not None else 0.0
        # with sag and no budget the supply's own limit is what a strike can count on
        # W a punch may plan with: a little less than what the supply cannot pass, for that is cut from all four motors at once
        self.watts = min((v for v in (float(self.p["punch.power_share"]) * (cap or (most if lim.sag and not budget else 0.0)), budget) if v), default=0.0)
        self.volts = 1.0 - self.watts / self.v_set ** 2 * self.wire if lim.sag else 1.0      # share of the set voltage its motors will have
        self.plan_cap = (cap or (0.95 * most if lim.sag and not budget else 0.0), budget)
        if self._soft_until > self.t and lim.sag:
            # just after a trip: well inside what the supply gives, or the next move would trip it again
            soft = most * float(self.p["power.after_trip_share"])
            budget = min(budget or soft, soft)
        self.budget, self.loop.cap = budget, cap
        self.cap_total = min((v for v in (cap, budget) if v), default=0.0)
        self.cap_w = max(cap - self.idle_w - self.drive.fixed_w, 0.0) if cap else math.inf
        self._limit_torques()
        self.drive.heat = lim.heat_cutoff
        self.lim_key = (*(round(v, 1) for v in self.plan_cap), tuple(round(v, 1) for v in self.top))
        if reset_power or lim != was:
            self._unstall()
        if lim != was:
            self._time_again()

    def _warm(self, share: float = 1.0) -> Warm | None:
        """What heat will take from the motors, for engine/timing.py. share: of their torque. None: no heat cutoff is on."""
        most = share * self.limits.torque / 100.0
        return Warm([most * v for v in self.drive.limit], list(self.tw), list(self.tc)) if self.limits.heat_cutoff else None

    def _return_top(self) -> list:
        """N.m for the way back: follow.return_share of what the motors are built for, and no more than they may give now."""
        return [min(t, self.fp["return_share"] * v) for t, v in zip(self.top, self.drive.limit)]

    def _time_again(self) -> None:
        """The motors may do more or less than before: the rest of the path the arm is on gets a new timing. Where there is none, it goes on
        with the old one, and that waits for the arm (_along)."""
        P, r = self._path, self.seq
        if not P or not r or r["stage"] not in ("throw", "back"):
            return
        x = r["throw"] if r["stage"] == "throw" else None
        got = self.boxer.rest(P["timed"], P["t"], self.top if x else self._return_top(), self.watts, self.volts, self._warm(1.0 if x else self.fp["return_share"]), bool(x) and not x.air)
        if got is None:
            return
        timed, t, rows = got
        self._path = {"timed": timed, "t": t}
        if x:
            r["throw"] = replace(x, timed=timed, apex=max(x.apex - rows, 0))
            r["t_contact"] = self.t - r["t0"] + timed.seconds - t
            r["expect"] = r["t_contact"] + 0.5
            if not x.air:
                self._plan_back(r)

    def _limit_torques(self) -> None:
        share = self.limits.torque / 100.0
        top, why = [v * share for v in self.drive.limit], [TORQUE] * NJ
        if self.limits.heat_cutoff:
            floor = float(self.p["power.heat_floor"])
            for k in range(NJ):
                s = heat_share(self.tw[k], self.t_hold, self.t_fault[k], floor)
                if s < 1.0 and self.drive.limit[k] * s < top[k]:
                    top[k], why[k] = self.drive.limit[k] * s, HEAT
        self.top, self.why = top, why

    def _cmd_cool(self, msg) -> None:
        for k, th in enumerate(self.thermals):
            th.reset()
            self.tw[k], self.tc[k] = th.t_winding, th.t_case
        self.rth.reset()
        self.over_t = 0.0
        self._hot = [False] * NJ
        self._limit_torques()
        if self.mode == "trip" and "too hot" in self.trip_reason:      # nothing left to wait for, or to go easy on
            self._untrip()
            self._soft_until = 0.0
            self._apply_limits(self.limits)

    def _cmd_params(self, msg) -> dict:
        p = self.p.copy()
        if msg.get("reset") is not None:
            for k in (msg["reset"] if isinstance(msg["reset"], (list, tuple)) else p.keys()):
                p.reset(k)
        p.apply(dict(msg.get("set") or {}))
        p.validate()
        t = time.perf_counter()
        old = self.p
        self.p = p
        q, w, given = list(self.q), list(self.w), self.given
        goal, pose, goal_q = self.goal, self.goal_is_pose, self.goal_q
        try:
            self._build(q, w, keep_heat=True)
        except Exception:
            self.p = old
            self._build(q, w, keep_heat=True)
            raise
        finally:
            self.given = given                               # the motors go on from the torque they gave
            self.loop.reset(self.q, self.w, given)
        if pose:
            self._go_pose(goal_q)
        else:
            self._set_goal(goal, False)
        self.event("rebuilt", "Parameters changed")
        return {"changed": p.changed(), "seconds": time.perf_counter() - t}

    def _cmd_reset(self, msg) -> None:
        """Pad, temperatures and supply as at the start. The arm goes to guard by its own motors, from where it is."""
        self.auto_place = True
        self.seq = self.aim = None
        self.queued.clear()
        self._dragging = False
        self._hung = None
        self._set_locks({})
        self._place(self._home_pad(self.pad_kind))
        if self.bag:                                         # somebody holds it still
            self.d.qpos[self._bq:self._bq + 4], self.d.qvel[self._bd:self._bd + 3] = (1.0, 0.0, 0.0, 0.0), 0.0
            mujoco.mj_kinematics(self.m, self.d)
        self._cmd_cool(msg)
        if self.mode == "trip":
            self._untrip()
        self.mode = "follow"
        self._soft_until = 0.0
        self._apply_limits(self.limits, reset_power=True)
        self._go_pose(self.poses["guard"])

    def restore(self, s: dict) -> None:
        """Carry on from what another engine last showed. Every key may be left out:
        t, hit_no, pad {kind, pos, normal, auto}, limits and custom (fields of Limits), q and w (the arm goes on as it
        moved, w left out: standing still), winding, case."""
        if s.get("t"):
            self.steps = int(round(float(s["t"]) / self.dt))
            self.t = self.steps * self.dt
        self._hit_no = int(s.get("hit_no") or self._hit_no)
        if s.get("custom"):
            self._custom = Limits(**{**s["custom"], "mode": "custom"})
        if s.get("limits"):
            self.limits = Limits(**s["limits"])
        if s.get("pad"):
            self._cmd_pad(s["pad"])
        if s.get("winding") and s.get("case"):
            for th, a, b in zip(self.thermals, s["winding"], s["case"]):
                th.t_winding, th.t_case = float(a), float(b)
            self.tw, self.tc = [t.t_winding for t in self.thermals], [t.t_case for t in self.thermals]
        q = _vec(s["q"], NJ, "q") if s.get("q") else self.q
        w = _vec(s["w"], NJ, "w") if s.get("q") and s.get("w") else [0.0] * NJ
        if "locks" in s:
            self.locks, self.locks_no = {JOINTS.index(j): float(v) for j, v in (s["locks"] or {}).items() if j in JOINTS}, self.locks_no + 1
            self._locked()
            self.goal_q = list(q)
        self._model(q, w)
        self._reset_control(q)
        self._apply_limits(self.limits, reset_power=True)

    # ================================================================== strikes
    def _request(self, r: dict) -> None:
        r["asked"] = self.t
        busy = self.seq and (self.seq["stage"] != "back" or self._still_in(r))
        if self.mode in ("trip", "strike") or busy:
            if len(self.queued) >= int(self.sp["queue"]):    # the ones asked for first keep their place, and the hand is told
                self.event("full", f"{len(self.queued)} hits waiting")
            else:
                self.queued.append(r)
                self._think_ahead()
            return
        self._begin(r)

    def _still_in(self, r) -> bool:
        """The fist is only just coming out of the pad: a punch or a Strike r begins off it."""
        s = self.seq
        return bool((r["punch"] or r["source"] == PRESS) and (self._snap or s.get("home")) and self._off_face() < self.sp["clearance"] and self.t - s["t_back"] < 0.1)

    def _begin(self, r: dict) -> None:
        self._jog = None
        punch = r["punch"]
        r["ret"] = ("pose", list(self.goal_q)) if self.goal_is_pose else ("goal", None)
        if self._hung and not punch:
            self._hang_back()
        r.update(pad=self.pad, throw=None, start=None, solution=None, job=None, stage="ready", t_ready=self.t,
                 tries=0, glide=None, go_at=None, turn_at=None, near=None)
        self.seq = r
        if len(self.locks) == NJ:
            self._cannot(r, LOCKED)
            return
        if punch:
            self._shape(r)
            return
        if r["source"] == PRESS or self.locks:
            r["was"] = list(self.goal), self.goal_is_pose, list(self.goal_q), self.swivel, self._goal_after
            self._set_on(r)
            return
        self._path = None
        still = max(abs(v) for v in self.w) < 0.5
        r["rest"] = list(self.q) if still else list(self._end())
        r["settled"] = still
        self._ask(r)

    # ------------------------------------------------------------------ Strike
    def _in_front_of(self) -> list:
        """The spot of the face the fist is in front of, or the middle where it is off the face: Strike goes straight behind it. Where the arm
        would be all but straight there, a spot so far in from the middle that it has some way left to push."""
        uv = self._on_face(self.fist)
        return uv if max(map(abs, uv)) <= self.pad.half_size else self._bent([0.0, 0.0])

    def _on_face(self, x) -> list:
        rel = [a - b for a, b in zip(x, self.face)]
        return [sum(a * b for a, b in zip(rel, ax)) for ax in (self.ax1, self.ax2)]

    def _set_on(self, r) -> None:
        """Strike begins: straight at the pad from wherever the arm is (Boxer.reach)."""
        n = self._cycles(self.pp["plan_time"])
        q, w, _ = self._will_be(r, n)
        r["uv"], r["start"] = self._in_front_of() if r["source"] == PRESS else list(r["uv"]), None
        got = REACH
        for uv in ([r["uv"], [0.0, 0.0]] if any(r["uv"]) else [r["uv"]]):       # not there: the middle, then
            r["uv"] = uv
            got = self._at_its_time(r, "reach", n * self.loop.T, lambda pad: self.boxer.reach(q, w, pad, uv, self.top, self.watts, self.volts, self._warm()))
            if got not in (REACH, WAY):
                break
        if not isinstance(got, str):
            r["throw"], r["go_at"] = got, self.t + n * self.loop.T
        elif got == FAR and r["tries"] < 1:                  # it moves too fast to be turned: from where it comes to rest
            r.update(tries=1, start=self.boxer.stops(q, w), near=None, glide=None)
            self._path = None
        else:
            if got in (REACH, WAY):                          # towards it, then, as far as the arm goes; or straight ahead, where even that way is not free
                args = q, w, self.pad, [0.0, 0.0], self.top, got, self.watts, self.volts, self._warm()
                air = self.boxer.out(*args)
                if isinstance(air, str):
                    air = self.boxer.air("jab", *args)
                if not isinstance(air, str):
                    r["throw"], r["go_at"], r["uv"] = air, self.t + n * self.loop.T, [0.0, 0.0]
                    return
            self._cannot(r, got)

    def _pin(self) -> None:
        """So heavy that no blow turns it, for the joints that are locked."""
        self.m.dof_armature[:NJ] = [float(self.p[f"motor.{j}.rotor_inertia"]) + (PIN if k in self.locks else 0.0) for k, j in enumerate(JOINTS)]

    def _cannot(self, r, why: str) -> None:
        """The motors have not the torque for it, or not even a way past the post is free: say so, and leave the arm at what it was at."""
        self.seq = self._path = None
        self.event("blocked" if why == WAY else "miss", why, source=r["source"])       # every time: somebody has pressed a button

    def _at_its_time(self, r, name: str, ahead: float, plan):
        """plan(pad) with the pad where it will be when this punch lands. Only a heavy bag that swings moves meanwhile: then it is worked out a
        second time, with the time the first gave."""
        lasts = self._lasts.get(name, 0.25)
        got = plan(self._then(ahead + lasts, r["pad"]))
        if not isinstance(got, str):
            self._lasts[name] = got.t_contact
            if self._bag_way() >= 0.02 and abs(got.t_contact - lasts) > 0.005:
                got = plan(self._then(ahead + got.t_contact, r["pad"]))
        return got

    def _hold(self, r) -> None:
        """The blow has landed and the button is still down: now it is a hand that pushes the fist on into the pad, for as long as it is."""
        self.mode, r["stage"], r["pressed"] = "follow", "hold", True
        self._holding = self._by_hand = True
        self._let_go = self.goal_is_pose = False
        self.swivel = self._drag = self._jog = self._ik_goal = None
        self._path, r["uv"] = None, self._on_face(self.fist)          # it pushes where it is: dragged to another spot the fist would break loose
        self.goal_q = list(self.q)
        self.loop.fresh()
        self.M, self.h = self.loop.M, self.loop.h
        self._push = 0.0
        self._unstall()

    def _bent(self, uv) -> list:
        """This spot of the face, or one so far in from it that the elbow is bent by punch.push_bend there."""
        l1, l2 = self.ik.l1, self.ik.l2
        most = math.sqrt(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * math.cos(self.pp["push_bend"]))
        x = np.array(self.face) + self.fist_r * np.array(self.n) + uv[0] * self.a1 + uv[1] * self.a2
        far = float(np.linalg.norm(x))
        flat = np.array([float(x @ self.a1), float(x @ self.a2)])          # the way out along the face
        if far <= most or float(np.linalg.norm(flat)) < 1e-6:
            return uv
        up = far * far - float(flat @ flat)                  # what no sliding along the face changes
        keep = math.sqrt(max(most * most - up, 0.0)) / float(np.linalg.norm(flat))
        edge = max(self.pad.half_size - self.fist_r, 0.0)
        return [float(max(-edge, min(edge, a - (1.0 - keep) * b))) for a, b in zip(uv, flat)]

    def _held_on(self, r) -> None:
        """Where that hand is, once per cycle. The pad may be moved meanwhile."""
        u, v = r["uv"]
        self._holding = True
        self.goal = [f + u * a + v * b - self.sp["inside"] * n for f, a, b, n in zip(self.face, self.ax1, self.ax2, self.n)]

    def _as_before(self, r) -> None:
        """Strike is over: the arm goes back to the joint angles it had, and to the goal they were for."""
        goal, is_pose, q, swivel, after = r["was"]
        self._deep = self._push = 0.0
        self._go_pose(q)                                     # the fist alone would come back with the elbow elsewhere
        self._goal_after = after if is_pose else (goal, swivel)

    # ------------------------------------------------------------------ named punches
    def _shape(self, r) -> None:
        """Work out a named punch from where the arm will be by then, on its way there as it was: engine/punch.py."""
        name = r["source"]
        r["ret"], r["again_at"] = ("pose", list(self.poses["guard"])), None
        if self.auto_place:                                  # where the pad stands when it is thrown
            fist, normal = self.boxer.place(name)
            r["pad"] = self.pad.placed(fist - self.fist_r * normal, normal)
        elif self.bag:                                       # it is round: a hook takes its side, a straight its front
            hung = self._hung or self.pad
            key = self._pad_key(hung), name
            if key not in self._sides:
                if len(self._sides) > 200:
                    self._sides.clear()
                self._sides[key] = self.boxer.side(name, hung)
            r["pad"], r["uv"], r["turn"] = self._sides[key]
            if r["pad"] != self.pad and self._hung is None:
                self._hung = self.pad
        if self.bag and not self._xfrc:                      # and hooks turn the bag about its rope: it is turned back to face the punch
            self._unturn()
        n = self._cycles(self.pp["plan_time"])
        ahead = n * self.loop.T
        q, w, _ = self._will_be(r, n)
        limits = self.top, self.watts, self.volts, self._warm()
        got = self._at_its_time(r, name, ahead, lambda pad: self.boxer.throw(name, q, w, pad, r["uv"], *limits, turn=r.get("turn")))
        far = not isinstance(got, str) and self.boxer.styles[name]["path"] == "line" and self._stands_off(got.pad, name) > self.pp["bag_far"]
        if (far or got in (REACH, WAY, STRETCH)) and self._comes_back(r, name, ahead):
            pass                                             # a straight punch has no reach to spare for a bag that swings away from it
        elif not isinstance(got, str):
            r["throw"], r["start"], r["go_at"] = got, None, self.t + ahead
        elif got in (FAR, WAY) and r["tries"] < 1:           # from guard, then, at rest
            r.update(tries=1, start=list(self.poses["guard"]), glide=None, near=None, go_at=None)
            self._path = None
        else:                                                # it is thrown all the same: at a pad a little too far off softer, else past it or short of it
            pad, why = self._then(ahead + self._lasts.get(name, 0.25), r["pad"]), got
            if got == STRETCH:
                got = self.boxer.throw(name, q, w, pad, r["uv"], *limits, soft=True, turn=r.get("turn"))
            if isinstance(got, str) and why != WEAK:
                got = self.boxer.air(name, q, w, pad, r["uv"], self.top, why, *limits[1:])
            if isinstance(got, str):
                self._cannot(r, got if got == WEAK else why)
            else:
                r["throw"], r["start"], r["go_at"] = got, None, self.t + ahead
                if not got.air:
                    self.event("soft", why, source=name)     # it lands, but not as hard as it could

    def _stands_off(self, pad, name: str) -> float:
        """m the pad is further from the shoulder than where this punch lands by itself."""
        return float(np.linalg.norm(np.array(pad.pos) + self.fist_r * np.array(pad.normal)) - np.linalg.norm(self.boxer.place(name)[0]))

    def _comes_back(self, r, name: str, ahead: float) -> bool:
        """The heavy bag has swung away from this punch: wait for it, for half a swing or so. False: it stays away."""
        if self._bag_way() < 0.05:
            return False
        r.setdefault("bag_until", self.t + self.pp["bag_wait"])
        far = ahead + self._lasts.get(name, 0.25)
        for wait in np.arange(0.02, r["bag_until"] - self.t, 0.02):
            if self._stands_off(self._then(far + wait, r["pad"]), name) < self.pp["bag_near"]:
                self._path, r["again_at"], r["start"], r["glide"] = None, self.t + float(wait), None, None
                return True
        return False

    def _will_be(self, r, n: int) -> tuple:
        """Where the arm will be in n cycles, and how it moves then: on along its path home, or towards the goal it has now."""
        P, L = self._path, self.loop
        if P:
            q, w, a = P["timed"].at(P["t"] + n * L.T)
            now, pace, _ = P["timed"].at(P["t"])
            left = max(1.0 - n * L.T / self.pp["join"], 0.0) ** 2             # what it is off its way by now is put right meanwhile, in part
            return [x + left * (b - c) for x, b, c in zip(q, L.lq, now)], [x + left * (b - c) for x, b, c in zip(w, L.lw, pace)], a
        return self._glide(r, n)

    def _plan_back(self, r) -> None:
        """The way back is worked out while the punch is still on its way, from about where the pad will have stopped it. So the arm turns for
        home at once when it has. The throw takes several times as long as this does (punch.plan_time)."""
        x, goal = r["throw"], r["was"][2] if r["source"] == PRESS else self.poses["guard"]
        end = self.router.beside(goal, x.pad)
        n = np.asarray(x.pad.normal)
        face = np.asarray(x.pad.pos) + self.fist_r * n + r["uv"][0] * self.a1 + r["uv"][1] * self.a2
        self.twin.cap, self.twin.rub = self.loop.cap, (friction_of(x.pad, self.p), float(self.p["pad.slide_speed"]))
        timed = self.boxer.home(x, *self.twin.after(x, face.tolist(), n.tolist(), self.top, self.budget), end, x.pad, self._return_top(), self.top, self.watts, self.volts, self._warm())
        r["way_back"] = timed and (timed, tuple(float(v) for v in goal), end)

    def _way_home(self, r) -> None:
        """The same where that was not to be had: a miss, a Strike that was held, a way that something was in. From how the arm moves now."""
        n = self._cycles(self.pp["plan_time"])
        q, w, _ = self.loop.preview(n, self._snap[0] if self._snap else self._target_q, [0.0] * NJ, self.top)
        self._rest_key, self._rest_q = (self.pad_key, tuple(self.goal_q)), self.router.beside(self.goal_q, self.pad)
        timed = self.boxer.home(r["throw"], q, w, self._rest_q, self.pad, self._return_top(), self.top, self.watts, self.volts, self._warm())
        r["home"] = timed and (timed, self.t + n * self.loop.T, tuple(self.goal_q))

    def _cycles(self, seconds: float) -> int:
        """Control cycles until something that takes this long can be used."""
        return int(math.ceil(seconds / self.loop.T - 1e-6))

    def _known(self) -> list:
        """Strikes that are worked out already with the pose each was worked out from (None: a moving arm), the newest first: on this pad,
        or on the one before it was moved."""
        all_ = [(k, (v, None if isinstance(k[1], str) else k[2])) for k, v in reversed(self._ones.items()) if v is not None and self.lim_key in (k[1], k[3])]
        return ([v for k, v in all_ if k[0] == self.pad_key] or [v for k, v in all_ if v[1]])[:3]

    def _bag_way(self) -> float:
        """m/s and 2 pi times m: how much the face of the heavy bag moves, or is off its place. 0 for a pad."""
        if not self.bag:
            return 0.0
        q, w = self.d.qpos[self._bq:self._bq + 4], self.d.qvel[self._bd:self._bd + 3]
        return float(self.pad.bag_length * (np.linalg.norm(w) + 2.0 * math.pi * np.linalg.norm(q[1:])))

    def _then(self, ahead: float, pad=None):
        """The pad, or this one, as it will stand in so many seconds: the bag swings on meanwhile, as a pendulum with its damping does."""
        pad = pad or self.pad
        if self._bag_way() < 0.02:
            return pad
        lay, q = _bag_layout(pad), self.d.qpos[self._bq:self._bq + 4]
        rope, w, x, part, both = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(4), np.zeros(4)
        mujoco.mju_rotVecQuat(rope, -UP, q)
        mujoco.mju_rotVecQuat(w, self.d.qvel[self._bd:self._bd + 3], q)
        lean = np.cross(-UP, rope)                           # how far the rope hangs off straight down, as an angle about the way it turned
        size = float(np.linalg.norm(lean))
        lean = lean * math.atan2(size, -rope[2]) / max(size, 1e-9)
        L, c, m = float(np.linalg.norm(lay["com_local"])), self.ep["bag_damping"], lay["mass"]
        across, up = m * L * L + lay["inertia"][0], lay["inertia"][2]
        a, most = 0.5 * c / across, float(self.p["sim.gravity"]) * m * L / across
        f = math.sqrt(max(most - a * a, 1e-6))
        self._turned(lean, part)
        mujoco.mju_negQuat(part, part)
        mujoco.mju_mulQuat(both, part, q)                    # what is left is its turn about the rope, which nothing brings back
        turn = 2.0 * math.atan2(both[3], both[0]) + w[2] * (up / c * -math.expm1(-c / up * ahead) if c > 0.0 else ahead)
        w[2] = 0.0
        self._turned(math.exp(-a * ahead) * (lean * math.cos(f * ahead) + (w + a * lean) * math.sin(f * ahead) / f), part)
        self._turned(turn * UP, both)
        mujoco.mju_mulQuat(both, part, both.copy())
        mujoco.mju_rotVecQuat(x, lay["face_local"], both)
        return pad.placed((lay["pivot"] + x).tolist(), pad.normal)

    def _unturn(self) -> None:
        """The heavy bag hangs and swings as it does, with its turn about the rope taken out."""
        q, rope = self.d.qpos[self._bq:self._bq + 4], np.zeros(3)
        mujoco.mju_rotVecQuat(rope, -UP, q)
        lean = np.cross(-UP, rope)
        size, w = float(np.linalg.norm(lean)), np.zeros(3)
        mujoco.mju_rotVecQuat(w, self.d.qvel[self._bd:self._bd + 3], q)
        self._turned(lean * math.atan2(size, -rope[2]) / max(size, 1e-9), q)
        back = np.zeros(4)
        mujoco.mju_negQuat(back, q)
        mujoco.mju_rotVecQuat(self.d.qvel[self._bd:self._bd + 3], np.array([w[0], w[1], 0.0]), back)

    @staticmethod
    def _turned(v, q) -> None:
        """The quaternion q of the rotation vector v."""
        size = float(np.linalg.norm(v))
        mujoco.mju_axisAngle2Quat(q, v / max(size, 1e-9), size)

    def _glide(self, r, n: int) -> tuple:
        """The arm goes on for n cycles to where it is going (r["glide"]): a throw is fitted to where that takes it. Returns where it will be
        then, and what its motors give."""
        at, pace = list(self._target_q), [0.0] * NJ
        r["glide"] = at, pace, self.t, n * self.loop.T
        return self.loop.preview(n, at, pace, self.top)

    def _fit(self, r, known: list) -> bool:
        """Fit a strike that is known to this one: thrown on from where the arm is and how it moves, or from its own start pose after a way
        back to it, if that is worth so much more with the time it takes that the arm should turn round. False: neither is worth throwing.
        known: [(strike, where it began)]."""
        n = self._cycles(self.sp["quick_time"])
        q, w, u = self._glide(r, n)
        best = [s for s, _ in known]
        a = self.planner.quick(q, w, self._then(n * self.loop.T + 0.06), r["uv"], best, self.top, self.plan_cap, u, moving=True)
        b = self.planner.quick(q, w, self.pad, r["uv"], [s if s.start is not None else replace(s, start=tuple(at)) for s, at in known if s.start is not None or at],
                               self.top, self.plan_cap)
        a, b = (s if s and s.error < self.sp["reach_from"] and s.value > self.sp["own_share"] * self.sp["full_force"] else None for s in (a, b))
        if b and (a is None or a.value < self.sp["on_share"] * b.value):
            r.update(solution=b, start=list(b.start), answered=True, settled=False, near=None, go_at=None, turn_at=self.t + n * self.loop.T)
        elif a:
            r.update(solution=a, start=None, answered=True, go_at=self.t + n * self.loop.T)
        return bool(a or b)

    def _ask(self, r) -> None:
        """The strike r needs: known already, soon fitted from one that is, or worked out by the helper."""
        hurry = self.sp["hurry"] if self.queued else 1.0     # others wait: a short way back is worth more
        one = self._strike_key(r["rest"], r["pad"], r["uv"])
        key = (*one, hurry)
        r["from"] = list(r["rest"])
        for k in (key, (*one, 1.0), (*one, self.sp["hurry"])):
            if self._ones.get(k) is not None:
                self._answer(r, self._ones[k])
                return
        if key not in self._ones and self.planner.lib and r["pad"] == self.pad:
            known = [s for s, at in self._known() if at]
            s = self.planner.quick(r["rest"], [0.0] * NJ, self.pad, r["uv"], known, self.top, self.plan_cap, None, hurry) if known else None
            if s and s.error < NEARLY:
                good = s.value > self.sp["quick_share"] * max(self.sp["full_force"], *(k.value for k in known))
                if good or s.start is not None:              # good: thrown as it is. If not, the arm draws back for it while a better one is looked for
                    tag = ("quick", key, self.t)
                    self._late.append((self.t + self.sp["quick_time"], tag, s))
                    if good:
                        r["job"] = tag
                        return
                    r["meanwhile"] = tag
        r["job"] = tag = ("one", key, self.t)
        if key in self._ones:                                # it is being worked out already, for a hand that pointed there
            r["job"] = self._asked.get(key, tag)
        if r["job"] is tag:
            self._asked[key] = tag
            self._helpers[0].ask("strike", (list(r["rest"]), r["pad"], tuple(r["uv"]), self.top, self.plan_cap, hurry), tag)

    def _think_ahead(self) -> None:
        """While one strike is on, the next one that waits is worked out, from where the arm will come to rest."""
        r = self.queued[0] if self.queued else None
        if r is None or r["source"] == PRESS or r["punch"] or self.pad.kind == "none" or not self.planner.lib:
            return
        hurry = self.sp["hurry"] if len(self.queued) > 1 else 1.0
        kind, q = self.seq["ret"] if self.seq else ("", None)
        rest = q if kind == "pose" and self._rest_key != (self.pad_key, tuple(q)) else self._end() if kind != "pose" else self._rest_q
        key = (*self._strike_key(rest, self.pad, r["uv"]), hurry)
        if key not in self._ones:
            self._ones[key] = None
            tag = self._asked[key] = ("one", key, self.t)
            self._helpers[0].ask("strike", (list(rest), self.pad, tuple(r["uv"]), self.top, self.plan_cap, hurry), tag)

    def _strike_key(self, q, pad, uv) -> tuple:
        return self._pad_key(pad), self.lim_key, tuple(round(v, 2) for v in q), tuple(round(v, 4) for v in uv)

    def _answer(self, r, s) -> None:
        """The strike for r has been worked out. s None: none lands there."""
        if (s and s.start is not None and not r["punch"] and not r.get("direct") and r["pad"] == self.pad and self.planner.lib
                and self.router.route(self.q, s.start, self.pad) is None):
            # there is no way round the pad to where it is to be thrown from: another start, one the arm gets to straight
            r["direct"] = True
            r["job"] = tag = ("direct", None, self.t)
            self._helpers[0].ask("strike", (list(r["rest"]), r["pad"], tuple(r["uv"]), self.top, self.plan_cap, 1.0, False), tag)
            return
        r["solution"], r["job"], r["answered"] = s, None, True
        if s and s.start is not None:
            r["start"] = list(s.start)
        elif not r["punch"] or r.get("moving"):
            r["start"] = None if r["settled"] or r.get("moving") else list(r["rest"])

    def _launch(self) -> None:
        r = self.seq
        self._path = None
        r["stage"], r["t0"], r["row0"] = "throw", self.t, self.ring.count
        r["touched"], r["until"], r["seen"], r["new"] = False, math.inf, None, None
        self._fore_first = False
        self.mode = "strike"
        r["from_at"] = list(self.fist)
        r["expect"] = self.sp["timeout"]
        r["aim_at"] = math.inf
        self._way, self._way_to = [], None
        if r["throw"]:
            r["t_contact"] = r["throw"].t_contact
            self._path = {"timed": r["throw"].timed, "t": 0.0}
            r["expect"] = r["t_contact"] + 0.5                # the end of its path counts, which may wait for the arm (_law)
            if not r["throw"].air:
                self._plan_back(r)
            return
        s, L = r["solution"], self.loop
        if self.planner.lib:                                 # from where the arm really stands, not where it was to stand
            now = s and self.planner.aim(L.lq, L.lw, self._then(s.t_contact), r["uv"], s.mu, s.T, 0.0, self.top, self.plan_cap, 3, L.lu)
            fits = now and now.error < self.sp["reach_from"] and now.force > self.sp["fit_share"] * s.force
            if (s or r["start"] is not None) and not fits and r["tries"] < 3:
                # it was made for an arm that stood or moved otherwise: fit it to this one, or work out another
                r.update(tries=r["tries"] + 1, stage="ready", start=None, answered=False, t_ready=self.t, rest=list(self.q), settled=False, moving=True, near=None, go_at=None,
                         turn_at=None)
                self.mode = "follow"
                if s and self._fit(r, [(s, r.get("from")), *self._known()]):
                    return
                self._glide(r, 0)                            # it stays where it is meanwhile
                r["job"] = tag = ("one", (self.pad_key, "again", self.t, self.lim_key), self.t)
                self._helpers[0].ask("onward", (list(L.lq), list(L.lw), list(L.lu), self.pad, tuple(r["uv"]), self.top, self.plan_cap), tag)
                return
        if s is None:
            self._reach(r)
            return
        r["mu"], r["T"], r["predicted"], r["t_contact"] = s.mu, s.T, s.force, s.t_contact
        r["range"] = [v / s.force for v in self._range(s)] if s.force > 0.0 else None
        r["expect"] = min(self.sp["timeout"], max(2.0 * s.t_contact, 0.1))
        r["aim_at"], r["new"] = self.t if self.planner.lib else self.t + self.sp["aim_every"], None

    def _reach_of_pad(self) -> None:
        """Whether the fist can get to the middle of the pad at all. A few looks a second while the pad moves."""
        if self._reach_key == self.pad_key:
            return
        self._reach_key = self.pad_key
        if self.pad.kind == "none":
            self.reachable = True
            return
        settled, q = self.ik.settled, list(self.q)           # this must not disturb the goal on its way
        for _ in range(4):
            q, exact = self.ik.step(self.aim_np.tolist(), q)
            if exact or self.ik.settled:
                break
        self.reachable = bool(math.dist(self.ik.fist(q), self.aim_np) < 2 * LAND_OK)
        self.ik.settled = settled

    def _can_touch(self, uv) -> bool:
        """Whether the fist can get to touch this spot of the pad."""
        point = self.aim_np + uv[0] * self.a1 + uv[1] * self.a2
        settled, q = self.ik.settled, list(self.q)           # this must not disturb the goal on its way
        for _ in range(20):
            q, exact = self.ik.step(point.tolist(), q)
            if exact or self.ik.settled:
                break
        self.ik.settled = settled
        return math.dist(self.ik.fist(q), point) < 2 * LAND_OK

    def _reach(self, r) -> None:
        """No strike lands there: a throw by the follow controller at a point behind the face, as far as the arm goes."""
        point = self.aim_np + r["uv"][0] * self.a1 + r["uv"][1] * self.a2 - self.sp["reach_depth"] * np.array(self.n)
        q = list(self.q)
        for _ in range(12):
            q, exact = self.ik.step(point.tolist(), q)
            if exact or self.ik.settled:
                break
        r["reach"] = [float(v) for v in q]

    def _aim_again(self, r) -> None:
        """Put right in flight what the plan left out: a sagging supply, a start not quite where it was to be, an arm that is not
        quite what the controller takes it for. Worked out for the moment the answer can be used."""
        L, t, n = self.loop, self.t - r["t0"], self._cycles(self.sp["aim_time"])
        lag = n * L.T
        r["aim_at"] = self.t + self.sp["aim_every"] if self.planner.lib and t + lag + 1.5 * self.sp["aim_every"] < r["t_contact"] else math.inf
        q, w, u, pad = L.lq, L.lw, L.lu, self._then(max(r["t_contact"] - t, 0.0))
        if n:
            R = self.planner.roll(q, w, pad, np.array(r["mu"])[:, None], np.array([r["T"]]), self.sp["plan_dt_fine"], self.top, self.plan_cap, t, lag, u0=u)
            if math.isfinite(R["t"][0]):
                return                                       # it will have landed by then
            q, w, u = R["q"][:, 0], R["w"][:, 0], R["u"][:, 0]
        s = self.planner.aim(q, w, pad, r["uv"], r["mu"], r["T"], t + lag, self.top, self.plan_cap, u0=u, wide=True)
        if s:                                                # never worse than going on as before
            r["new"] = (self.t + lag, s)

    def _law(self) -> None:
        """The torques of a strike in flight (engine/strike.py for the law, and why)."""
        r, L = self.seq, self.loop
        t = self.t - r["t0"]                                 # since the first command landed, when these ones do
        x = r["throw"]
        if x and x.air:
            if self._path and not self._along(self.top):
                if self._lost():                             # something holds it
                    self._strike_over("hit" if r["touched"] else "miss")
                return
            if self._path and r.get("held"):                 # Strike with its button down: the arm stays out there, and pushes should the pad come
                self._hold(r)
            else:
                self._strike_over("hit" if r["touched"] else "miss")
            return
        if x:
            if self._path and not (r["touched"] and self.depth > GRAZE) and not self._along(self.top):
                if self._lost() and r["tries"] < 3:          # something has pushed it off its way: the same punch again, from here
                    self._path = None
                    self._anew(r)
                return
            if self._path:                                       # there: every motor drives the fist on into the pad, a punch in its form
                r["expect"], self._path = t + self.pp["late"], None
                if self.contact and not r["touched"]:        # it was in the pad before it was due
                    self._touch(self.fist, self.fist_v, self.rate)
            if r["punch"] or self.locks or self.depth > 0.5 * x.on.end:   # Strike too stops at the end of its way
                L.drive_on(x.on, self.aim_np.tolist(), self.n, self.pad, self.top, self.budget)
            else:
                L.throw((0.0, 0.0), 1.0, self.n, self.ax1, self.ax2, self.top, self.budget)
            return
        if r.get("reach"):
            L.follow(r["reach"], [0.0] * NJ, self.top, False, math.inf, self.budget)
            return
        if r["new"] and self.t >= r["new"][0] - 1e-9:
            s, r["new"] = r["new"][1], None
            r["mu"], r["T"], r["predicted"], r["t_contact"] = s.mu, s.T, s.force, s.t_contact
            r["expect"] = min(self.sp["timeout"], max(2.0 * s.t_contact, 0.1))
        if self.t >= r["aim_at"] - 1e-9 and not r["touched"] and not r["new"]:
            self._aim_again(r)
        L.throw(r["mu"], max(1.0 - (t + 0.5 * L.T) / r["T"], 0.0), self.n, self.ax1, self.ax2, self.top, self.budget)

    def _strike_over(self, how: str) -> None:
        r = self.seq
        self.mode = "follow"
        r["stage"], r["t_back"] = "back", self.t
        self._snap = self._path = None
        r["home"] = None if r["throw"] else False            # None: still to be worked out
        if r["touched"]:                                     # the pad has pushed the arm about: the way back begins from what the motors say
            self.loop.fresh()
            self.M, self.h = self.loop.M, self.loop.h
        kind, q = r["ret"]
        if r["source"] == PRESS:
            self._as_before(r)
        elif kind == "pose" and (self.goal_is_pose or r["punch"]):
            self._go_pose(q)
        back = r.get("way_back") if how == "hit" and not r.get("pressed") else None
        if how == "miss":
            self.event("miss", self._why_missed(r), source=r["source"])
        elif how == "gone":
            pass
        elif back and back[1] == tuple(self.goal_q) and max(abs(a - b) for a, b in zip(back[0].Q[0], self.loop.lq)) < self.pp["join_from"]:         # home at once
            self._rest_key, self._rest_q = (self.pad_key, back[1]), back[2]
            r["home"] = back[0], self.t, back[1]
        else:
            # straight back off the face first, so the fist snaps away instead of sliding along it
            touch = self.touch["fist"] if self.touch else self.fist
            q, exact = self.ik.step([a + b * self.sp["snap_back"] for a, b in zip(touch, self.n)], self.q)
            if exact:
                self._snap = (q.tolist(), self.t)
        self._ik_goal = None
        self.goal_w = [0.0] * NJ
        self._unstall()

    def _why_missed(self, r) -> str:
        """Out of reach only when it is: the fist cannot get to the point, or not far enough to press on it."""
        if r["throw"] and r["throw"].air:
            return r["throw"].air
        if r.get("reach") is None:
            return "Missed"
        return "Missed" if self._can_touch(r["uv"]) else "Out of reach"

    def _sequence(self) -> None:
        """Once per control cycle: start pose reached, strike finished, next one waiting."""
        r = self.seq
        if r is None:
            if self.queued and self.mode == "follow":
                self._begin(self.queued.popleft())
            elif self._hung:
                self._hang_back()
            return
        if r["punch"] and (self.auto_place or self.bag) and r["pad"] != self.pad and r["stage"] in ("ready", "throw") and not self._xfrc and self.router.off_pad(self.q, r["pad"]) > 0.005:
            self._place(r["pad"])                            # it follows the punch as soon as the arm is clear of both places. Always the kind it is
        if r["stage"] == "ready":
            if r.get("go_at") is not None:                   # its throw is fitted to where the arm will be then
                if self.t >= r["go_at"] - 1e-9:
                    self._launch()
                return
            if r.get("again_at") is not None:                # the bag is on its way back
                if self.t >= r["again_at"] - 1e-9:
                    self._shape(r)
                return
            wait = self.t - r["t_ready"]
            late = wait > self.sp["ready_timeout"]
            if r["job"] and self.planner.lib and (late or wait > self.sp["answer_wait"] and not self._helpers[0].ready):
                # the helper is starting up or gone: work it out here, at the cost of a few frames. Not when it is only
                # busy: this computer is then slow, and doing the work twice makes it slower
                r["job"] = None
                L, go = self.loop, (r["pad"], r["uv"], self.top, self.plan_cap)
                self._answer(r, self.planner.onward(L.lq, L.lw, L.lu, *go) if r.get("moving") else self.planner.strike(r["rest"], *go))
            if r["job"]:
                return
            if r["start"] is None:
                self._launch()
                return
            err = max(abs(a - b) for a, b in zip(r["start"], self.q))
            at = [self.q, *self._way, r["start"]]            # how far it is still to go, round whatever is in the way
            left = sum(max(abs(a - b) for a, b in zip(p, q)) for p, q in zip(at, at[1:]))
            if r.get("near") is None or r["near"][2] != (self._way_t, r["start"]) or left < r["near"][0] - 0.03:
                r["near"] = left, self.t, (self._way_t, r["start"])
            late = self.t - r["near"][1] > self.sp["ready_stuck"] or wait > 4.0 * self.sp["ready_timeout"]       # it gets no nearer
            if r["punch"] or r["source"] == PRESS:
                if late or err < self.sp["ready_error"] and max(abs(v) for v in self.w) < self.sp["ready_speed"]:
                    self._shape(r) if r["punch"] else self._set_on(r)
            elif err < self.sp["ready_error"] and max(abs(v) for v in self.w) < self.sp["ready_speed"]:
                self._launch()
            elif late:
                self._launch()
        elif r["stage"] == "throw":
            t = self.t - r["t0"]
            if r["touched"] and r.get("held"):
                if self.contact and self.rate <= 0.0 or not self.contact or self.t >= r["until"]:
                    self._hold(r)
            elif r["touched"]:
                if r["seen"] is None and (not self.contact or self.rate <= 0.0):       # the pad has stopped the fist
                    r["seen"] = self.t + self.contact_delay                            # and the controller notices
                if self.t >= min(r["until"], r["seen"] or math.inf) - 1e-9:
                    self._strike_over("hit")
            elif t > r["expect"] or self._passed():
                self._strike_over("miss")
        elif r["stage"] == "hold":
            if not r["held"] or self.pad.kind == "none":
                self._strike_over("hit")
        elif r["stage"] == "back":
            if self.queued and not self._still_in(self.queued[0]):
                self._begin(self.queued.popleft())
                return
            err = max(abs(a - b) for a, b in zip(self._end(), self.q))
            if not self._path and ((not self._snap and err < 0.012 and max(abs(v) for v in self.w) < 0.2) or self.t - r["t_back"] > 0.6):
                self.seq = None

    def _hang_back(self) -> None:
        """The heavy bag looks again where it was made to look, once the arm is clear of it."""
        if self.router.off_pad(self.q, self._hung) > 0.005:
            pad, self._hung = self._hung, None
            if self.bag:
                self._place(pad)

    def _passed(self) -> bool:
        """The fist has gone past the pad without touching it."""
        along = sum((self.fist[i] - self.face[i]) * self.n[i] for i in range(3))
        return along < -self.fist_r and not self.contact and self.t - self.seq["t0"] > (self.seq.get("t_contact") or 0.0)

    # ------------------------------------------------------------------ plans
    def _range(self, s) -> tuple:
        """N: how little and how much a strike may give. Worked out for itself, or as for the last one on this pad, or as a rule."""
        for x in (s, *(k for k, _ in self._known())):
            if x is not None and x.high:
                return s.force * x.low / x.force, s.force * x.high / x.force
        return s.force * (1.0 - self.sp["forecast_low"]), s.force * (1.0 + self.sp["forecast_high"])

    def _middle(self):
        """The key of the strike on the middle of the pad from where the arm stands."""
        return (*self._strike_key(self.q, self.pad, (0.0, 0.0)), 1.0)

    def _spot(self):
        """The key of the strike on the spot the hand points at, or None."""
        return (*self._strike_key(self.q, self.pad, self.aim), 1.0) if self.aim and self.pad.kind != "none" else None

    def _prepare(self) -> None:
        """Have the strike on the middle of the pad ready before it is asked for."""
        if self.pad.kind == "none":
            return
        if self.locks:                                       # the planner throws with every motor: a locked arm strikes along a path (_set_on)
            if self.background and self._trying is None and None not in self.punch_ahead.values() and self._still > self.pp["rehearse_after"]:
                self._rehearse_punch()
            return
        key, uv = self._middle(), (0.0, 0.0)
        if key in self._ones:
            key, uv = self._spot(), self.aim
            if key is None or key in self._ones or self._ones.get(self._asked_spot, 0) is None and self.t - self._asked_t < 1.0:
                self._rehearse()
                return                                       # one spot at a time: the hand may be moving
            self._asked_spot, self._asked_t = key, self.t
        self._ones[key] = None
        tag = self._asked[key] = ("one", key, self.t)
        self._helpers[0].ask("strike", (list(self.q), self.pad, tuple(uv), self.top, self.plan_cap), tag)

    def _rehearse(self) -> None:
        """Have the strikes that a hand may ask for next thrown on another arm, to say what they will give on this one. One at a time,
        the spot the hand points at first."""
        if not self.background or self._trying is not None or None in self.punch_ahead.values():
            return
        for n in range(REHEARSALS):
            for key, uv in ((self._spot(), self.aim), (self._middle(), (0.0, 0.0))):
                if key and self._ones.get(key) is not None and len(self._tried.get(key, ())) == n:
                    self._trying = key
                    self._helpers[1].ask("rehearse", (list(self.q), self._ones[key], self.pad, tuple(uv), self.limits.to_json(), n), key)
                    return
        if self._still > self.pp["rehearse_after"]:
            self._rehearse_punch()

    def _rehearse_punch(self) -> None:
        """The same for the named punches, one at a time while nothing else is asked of the arm: on the pad that is there, or on their own where
        it follows them, from guard and with cool motors. Known until the pad, the limits or the arm are others."""
        about = (self.pad_kind if self.auto_place else self._pad_key(self._hung or self.pad), self.limits, tuple(self.locks.items()))
        if about != self._ahead_of:
            self._ahead_of, self.punch_ahead, self.punch_ahead_no = about, {}, self.punch_ahead_no + 1
        name = next((n for n, y in self.punches.items() if y.get("hit") and n not in self.punch_ahead), None)
        if name:
            self.punch_ahead[name] = None
            self._helpers[1].ask("throws", (name, self.pad_kind, None if self.auto_place else self._hung or self.pad, self.limits.to_json(), self._locks_json()), ("punch", name, about))

    def _expected(self, s, key) -> tuple:
        """N, m, N, N: what the strike s will give, how deep, and how little and how much. Thrown in full on another arm it gives what
        this one will, aiming in flight and all, which the search leaves out: some strikes gain a good deal by that."""
        if s is None:
            return (None,) * 4
        low, high = self._range(s)
        runs = [c for c in self._tried.get(key, ()) if c and c["force"] > 0.0]
        if not runs:
            return s.force, s.depth, low, high
        told = runs if len(runs) >= REHEARSALS else runs[:1]          # the number stands still while more come in
        own, all_ = self.sp["forecast_error"], [c["force"] for c in told]
        more = 0.5 * (max(all_) - min(all_))                 # three throws do not show how far apart many would come out
        return (sum(all_) / len(told), sum(c["depth"] for c in told) / len(told),
                max(min(low, min(all_) * (1.0 - own) - more), 0.0), max(high, max(all_) * (1.0 + own) + more))

    def _answers(self) -> None:
        for h in dict.fromkeys(self._helpers):
            for kind, tag, ok, value in h.poll():
                if tag == "old":
                    continue
                if kind == "throws":                         # whether a named punch will land, and what it gives
                    if tag[2] == self._ahead_of and tag[1] in self.punch_ahead:
                        self.punch_ahead[tag[1]] = value if ok and value else {"force": None, "why": ""}
                        self.punch_ahead_no += 1
                    continue
                if kind == "rehearse":                       # a word to show, nothing waits for it
                    self._trying = None
                    self._tried.setdefault(tag, []).append(value if ok else None)
                    while len(self._tried) > 60:
                        self._tried.pop(next(iter(self._tried)))
                    continue
                if not ok:
                    self.event("error", f"{kind} failed", trace=str(value)[-1500:])
                    if kind == "derive" and tag in self.hits:
                        self.hits[tag]["asked"] = False
                    if kind == "spread":
                        continue
                    if kind in ("strike", "onward"):
                        self._ones.pop(tag[1], None)
                        self._asked.pop(tag[1], None)
                        if self.seq and self.seq.get("job") == tag:
                            self._answer(self.seq, None)
                    continue
                if kind == "spread":                         # how sure the force of a strike is: a figure to show, nothing waits for it
                    if self._ones.get(tag) is not None and self._ones[tag].mu == value.mu:
                        self._ones[tag] = value
                    continue
                if kind in ("strike", "onward"):              # not before it could be had on the arm
                    self._late.append((tag[2] + self.sp["plan_time"], tag, value))
                elif kind == "derive" and tag in self.hits:
                    self.hits[tag]["run"] = value
                    self.hits[tag]["rows"] = None
        if self._late:
            due = [x for x in self._late if x[0] <= self.t + 1e-9]
            if due:
                self._late = [x for x in self._late if x[0] > self.t + 1e-9]
                for _, tag, value in due:
                    self._has(tag, value)

    def _has(self, tag, value) -> None:
        """A strike has been worked out."""
        if tag[0] == "one":                                  # one that was only fitted is not kept: the search may find better
            self._asked.pop(tag[1], None)
            self._ones[tag[1]] = value
            self._ones.move_to_end(tag[1])
            key = tag[1]
            if value is not None and not isinstance(key[1], str) and key[0] == self.pad_key and key[1] == self.lim_key and self.planner.lib:
                self._helpers[0].ask("spread", (list(key[2]), value, self.pad, key[3], self.top, self.plan_cap), key)
            while len(self._ones) > 60:
                self._ones.popitem(last=False)
        r = self.seq
        if r and r.get("job") == tag:
            old = r.get("solution")
            self._answer(r, old if old and (value is None or old.value > value.value) else value)
        elif r and r["stage"] == "ready" and r.get("meanwhile") == tag and value.start is not None:
            r["solution"], r["start"] = value, list(value.start)

    # ================================================================== following
    def _end(self) -> list:
        """Where the arm comes to rest if nothing more is asked of it."""
        return self._rest_q if self.goal_is_pose and self._rest_q is not None else self.goal_q

    def _unstall(self) -> None:
        self.stalled = False
        self._tries = 0
        self._stall_t = 0.0

    def _turn_over(self) -> None:
        """The shoulder has gone round past the top or the bottom: its angle is told a turn less, so it can go on round for ever and never has to
        come back the long way. A punch keeps the angles it was made with until it is over."""
        if self.seq or self._path or self._snap:
            return
        turn = -math.copysign(2.0 * math.pi, self.q[0])
        self.d.qpos[0] += turn
        self.q[0] += turn
        self.goal_q = [self.goal_q[0] + turn, *self.goal_q[1:]]
        self._target_q, self._way, self._way_to, self._ik_goal = self.goal_q, [], None, None
        self.loop.reset(self.q, self.w, list(self.loop.u))
        self.M, self.h = self.loop.M, self.loop.h

    def _follow_goal(self) -> None:
        """Once per control cycle: where the joints should be, and how fast that place is moving."""
        r = self.seq
        dtc = self.every * self.dt
        if r and r["stage"] == "back" and r["home"] is not False and self._homeward(r):
            return
        if r and r["stage"] == "hold":
            self._held_on(r)
        if self._path and not (r and r["stage"] == "ready"):
            self._path = None
        if self._path:                                       # another punch is being worked out: it is thrown from this way
            return
        if self._snap:                                       # first straight off the pad that has just been hit, whatever comes next
            if r and self._off_face() < self.sp["clearance"] and self.t - self._snap[1] < 0.12 and (r["stage"] == "back" or self._xfrc):
                self._target_q, self.goal_w, self._straight = self._snap[0], [0.0] * NJ, False
                return
            self._snap = None
        if r and r["stage"] == "ready" and r["glide"] and (r["start"] is None or self.t < (r["turn_at"] or 0.0) - 1e-9):
            at, pace, t0, most = r["glide"]
            self._target_q, self.goal_w, self._straight, self._way = [a + v * min(self.t - t0, most) for a, v in zip(at, pace)], [0.0] * NJ, False, []
            self._way_to = None
            return
        if r and r["stage"] == "ready" and r["start"] is not None:
            self._head_for(r["start"], self.pad)
            return
        if self._jog:
            g = self.ik.clamp_goal([a + v * dtc for a, v in zip(self.goal, self._jog)])[0]
            self.goal, self.goal_is_pose, self._drag = [float(v) for v in g], False, None
            self._last_goal_t = self.t
            self._unstall()
        if self.goal_is_pose:
            key = (self.pad_key, tuple(self.goal_q))
            if self._rest_key != key:                        # a pad may stand where the pose is
                self._rest_key, self._rest_q = key, self.router.beside(self.goal_q, self.pad)
            if self._goal_after and self.seq is None and max(abs(a - b) for a, b in zip(self.goal_q, self.q)) < 0.012:
                self.goal, self.swivel = list(self._goal_after[0]), self._goal_after[1]
                self.goal_is_pose, self._goal_after, self._ik_goal = False, None, None
            else:
                self._head_for(self._rest_q, self.pad)
                return
        g = self._in_front(self._goal_now())
        moving = self._drag is not None or self._jog is not None
        if g != self._ik_goal or not self.ik.settled:
            q, exact = self.ik.step(g, self.goal_q, self.swivel)
            q = q.tolist()
            if self.router.free(q) < 0.0:                    # the post or the base is there: as near as the arm can be
                q = self.router.nearest(g, self.goal_q)
            elif self.pad.kind != "none" and self._deep <= 0.0 and self.pc.on != "inside" and self._pad_room(q) < 0.0:
                # the pad is there, and this is no push on its face. A few looks a second: each takes as long as a cycle
                if self.t - self._beside_t < self.rp["every"]:
                    q, g = self.goal_q, self._ik_goal
                else:
                    self._beside_t = self.t
                    q = self.router.beside_pad(g, self.goal_q, self.ik, self.swivel, self.pad)
                    if math.dist(self.ik.fist(q), g) > 0.05:
                        self._blocked("Pad in the way")
            v = [(a - b) / dtc for a, b in zip(q, self.goal_q)]
            lead, share = self.fp["lead_angle"], self.fp["accel_share"]
            turn = max(abs(x) for x in v) * dtc
            if moving and self._ik_goal is not None and turn > self.fp["turn_angle"] and math.dist(g, self._ik_goal) < 0.2 * turn:
                # the elbow has to change side here. In a drag it does so at the pace of the hand, not at full speed
                pace = math.dist(g, self._ik_goal) / dtc
                self._slow = max(self.fp["turn_speed"], pace * self.fp["turn_pace"])
            for k in range(NJ):
                # only as much lead as the joint can stop from inside lead_angle
                most = math.sqrt(2.0 * share * self.top[k] / max(self.M[k][k], 1e-3) * lead)
                v[k] = max(-most, min(most, v[k])) if moving and not self._slow else 0.0
            self.goal_q, self.goal_w = q, v
            self._ik_goal = g
            self._goal_fist = self.ik.fist(q)
        else:
            self.goal_w = [0.0] * NJ
        if self._let_go and self.ik.settled and self.seq is None:
            # nothing is left hanging where the fist cannot be: the next jog moves it at once
            self._let_go = False
            if math.dist(self._goal_fist, self.goal) > 1e-4:
                self.goal, self._drag, self._ik_goal = [float(x) for x in self._goal_fist], None, None
        self.gap = math.dist(self._goal_fist, self._goal_now())
        err = max(abs(a - b) for a, b in zip(self.goal_q, self.q))
        if self._slow and err < self.fp["turn_angle"]:
            self._slow = None
        w = self.goal_w
        if moving and not self._slow and err < self.rp["near"]:
            self._target_q, self._straight, self._way = self.goal_q, False, []
            return
        self._head_for(self.goal_q, "hand" if self._by_hand else self.pad, moving)
        if self._target_q is self.goal_q:
            self.goal_w = w

    def _along(self, top) -> bool:
        """One cycle along the timed path the arm is on. When the arm falls behind it, for less power or more mass than it was timed for,
        the path waits: the arm is late then, and in form. True: that path is at its end."""
        P, L, r = self._path, self.loop, self.seq
        timed, t = P["timed"], P["t"]
        if t > timed.seconds - 1e-9:
            return True
        q, w, _ = timed.at(t)
        if "off" in P:                                       # it began a little beside its way
            left, T = 1.0 - min(t / self.pp["join"], 1.0), self.pp["join"]
            q = [a + b * left * left for a, b in zip(q, P["off"])]
            w = [a - 2.0 * b * left / T for a, b in zip(w, P["off"])]
        on = timed.at(t + L.T)[1]                            # what the speeds have to become by the next command
        if "off" in P:
            left = 1.0 - min((t + L.T) / T, 1.0)
            on = [a - 2.0 * b * left / T for a, b in zip(on, P["off"])]
        far = sum(b * b for b in w)
        late = sum((a - b) * v for a, b, v in zip(q, L.lq, w)) / far if far > 1.0 else 0.0           # s
        fast = 0.5 * max(map(abs, w))
        if fast > 0.5 and r and r["stage"] == "throw":       # one joint that lags bends the fist's way, whatever the others do
            late = max(late, *((a - b) / v for a, b, v in zip(q, L.lq, w) if abs(v) > fast))
        go = 1.0 - min(max(late - self.pp["behind"], 0.0) / self.pp["wait"], 0.8)
        touch = (self.aim_np.tolist(), self.n, self.pad) if r and r["stage"] == "back" and self._xfrc and not self.bag else None
        L.track(q, [go * v for v in w], [go * (a - b) / L.T for a, b in zip(on, w)], top, self.budget, touch)
        P["t"] = t + go * L.T
        return False

    def _lost(self) -> bool:
        """The arm is so far off its path that something must hold it, or has pushed it."""
        P = self._path
        left = max(1.0 - P["t"] / self.pp["join"], 0.0) ** 2
        return max(abs(a + left * o - b) for a, o, b in zip(P["timed"].at(P["t"])[0], P.get("off", [0.0] * NJ), self.q)) > self.pp["lost"]

    def _homeward(self, r) -> bool:
        """The way back of a named punch: straight off the pad first, then along its path. False: that is not, or no longer, the way."""
        if not self.goal_is_pose:                            # a hand wants the arm
            r["home"] = False
            return False
        if r["home"] is None:
            wait = self.t - r["t_back"]
            if wait >= r.get("look", 0.0) and (not self._xfrc or wait > 0.05):
                self._way_home(r)
                r["look"] = wait + 0.01                      # none yet: once more when it has slowed down
                if not r["home"] and wait > 0.06:
                    r["home"] = False
            if not r["home"]:
                return False
        timed, t0, goal = r["home"]
        if self._path:
            timed = self._path["timed"]                      # another one than at first if the motors may do more or less since (_time_again)
        if goal != tuple(self.goal_q) or self._path and self._lost() or self._path and self._path["t"] > timed.seconds - 1e-9:
            self._path, r["home"] = None, False
            self._way, self._way_to = [], None
            return False
        if self.t < t0 - 1e-9:
            self.goal_w, self._straight = [0.0] * NJ, False
            if self._snap:
                self._target_q = self._snap[0]
            return True
        if self._path is None:
            q = timed.at(0.0)[0]
            self._path, self._snap = {"timed": timed, "t": 0.0, "off": [a - b for a, b in zip(self.loop.lq, q)]}, None
            self._way, self._way_to = [], None               # a way looked for before this one is not to be taken up again at its end
        self._target_q = timed.at(self._path["t"])[0]
        return True

    def _off_face(self) -> float:
        """m between the fist and the plane of the pad's face, below 0 in it."""
        return sum((a - b) * c for a, b, c in zip(self.fist, self.face, self.n)) - self.fist_r

    def _head_for(self, q, pad, moving: bool = False) -> None:
        """Aim the joints at q by a way that keeps off the post, the base and the pad. pad "hand": a hand set this goal, and may push
        the fist into the pad (_past). moving: q comes from a drag, so the way is not looked for on every cycle."""
        self.goal_w, self._straight = [0.0] * NJ, True
        new = self._way_to is None or self.pad_t > self._way_t or max(abs(a - b) for a, b in zip(self._way_to, q)) > 0.02
        if new and (not moving or self.t - self._way_t >= self.rp["every"]):
            self._find_way(q, pad)
        while self._way and not (self._no_way and len(self._way) == 1):
            err = max(abs(a - b) for a, b in zip(self._way[0], self.q))
            if err > (0.05 if self._stepping else self.rp["near"]) and not (self._stepping and self.router.clear(self.q, self._step_pad)):
                break
            self._way.pop(0)
            self._stepping = False
        if self._way:
            self._target_q = self._way[0]
        else:
            self._target_q, self._straight = q, not moving or self._slow is not None

    def _pad_room(self, q) -> float:
        """m between the arm at q and the pad, below 0 in it."""
        return self.router.fixed.pad_gap_one((self.pc.frame, self.face, self.pc.half, self.pc.thick), q)

    def _past(self, q):
        """The pad, when a hand's goal lies clear of it but the straight way there runs into it: the arm has to go round. None: that is
        not so. A goal on the pad or in it is a push."""
        pad = self.pad
        if pad.kind == "none" or self.pc.on == "inside" or self._deep > 0.0 or self._pad_room(q) < 0.0:
            return None
        return pad if self.pc.on == "side" or self.router.crosses(self.q, q, pad) else None

    def _find_way(self, q, pad) -> None:
        if pad == "hand":
            pad = self._past(q)
        off = self.router.step_off(self.q, pad)              # first away from what the arm is up against
        way = self.router.route(off or self.q, q, pad)
        if way is None and pad is not None:
            way = self.router.route(off or self.q, q)        # no way past the pad: the post still counts
            if self._by_hand:
                self._blocked("Pad in the way")
        self._stepping, self._step_pad = off is not None, pad
        self._way, self._way_to, self._way_t = ([off] if off else []) + (way or []), list(q), self.t
        self._no_way = way is None                           # then the arm stays clear of the post rather than push through it
        if way is None and not off:
            self._way = [list(self.q)]
        if way is None and self._no_way_to != self._way_to:
            self._no_way_to = self._way_to
            self._blocked("Post in the way")

    def _blocked(self, by: str) -> None:
        """Say what is in the way, once for as long as it is: a hand that drags on asks for a new way 50 times a second."""
        was, self._said = self._said, (by, self.t)
        if was[0] != by or self.t - was[1] > 1.0:
            self.event("blocked", by)

    def _in_front(self, g) -> list:
        """A goal past the pad's face, with the fist in front of it, presses. The further the hand goes in, the harder,
        up to what the motors can push. Once the hand lets go it only leans. self._deep: how deep that is."""
        self._deep = 0.0
        if self.pad.kind == "none" or self.pc.on in ("side", "inside"):
            return g
        n, face = self.n, self.face
        rel = [g[i] - face[i] for i in range(3)]
        along = sum(rel[i] * n[i] for i in range(3)) - self.fist_r
        if self._holding or self._jog:
            least = -min(self.fp["press_gain"] * max(-along, 0.0), self.fp["press_depth"])
        else:
            least = -self.fp["lean_depth"]
        if along >= least:
            return g
        side = max(abs(sum(rel[i] * a[i] for i in range(3))) for a in (self.ax1, self.ax2))
        here = [self.fist[i] - face[i] for i in range(3)]
        here_side = max(abs(sum(here[i] * a[i] for i in range(3))) for a in (self.ax1, self.ax2))
        half = self.pad.half_size
        if side > half + self.fist_r and here_side > half * 0.98:
            return g                                       # going round the edge
        off = sum(here[i] * n[i] for i in range(3))
        d = self._drive
        if d and (self.t > d[1] or self.contact and self.rate <= 0.0):       # the pad has stopped the fist: from here on the hand pushes
            d = self._drive = None
        if off < -self.fist_r or here_side > half * 0.98 and off < 0.9 * self.fist_r and self.pc.on != "face":
            return g                                       # already on the far side, or beside it
        if along < -self.pc.thick - 2.0 * self.fist_r and sum(a * b for a, b in zip(face, n)) > 0.0:
            return g                                       # the face looks away from the shoulder and the hand is back on this side: round it, no push
        if d:
            self._deep = d[0]
            return [a - (d[0] + along) * c for a, c in zip(g, n)]
        self._deep = max(-least, 0.0)
        if self._deep > 0.0 and self._leans():
            # it pushes with a force, and no pose further in is asked for: the forearm would be driven into the pad with it
            depth = max(self.fist_r - off, 0.0)
            if abs(depth - self._deep_at) > 0.004:
                self._deep_at = depth
            least = max(least, -self._deep_at)
        return [g[i] + (least - along) * n[i] for i in range(3)]

    def _leans(self) -> bool:
        """The fist is on the pad's face to push, or has only just come off it."""
        return not self.bag and (self.contact or self._push > 0.0 and sum((a - b) * c for a, b, c in zip(self.fist, self.face, self.n)) < self.fist_r + 0.005)

    def _follow(self) -> None:
        top, press = self.top, None
        if self._path and not self._along(top):
            return
        if self.seq and self.seq["stage"] == "back" and not self._snap:
            top = self._return_top()
        budget = self.budget
        leans = self._deep > 0.0 and not self._drive and self._target_q is self.goal_q and not self.goal_is_pose and self._leans()
        # an arm that still swings from its blow is held first, joint by joint: told to push along the face meanwhile it gives way to the side
        self._rests = leans and (self._rests or max(map(abs, self.w)) < self.fp["press_still"])
        if self._rests:
            # on the face the hand asks for a force: what the pad pushes back with at that depth. It comes and goes evenly
            most = self.fp["press_rate"] * self.loop.T
            want = self.sp["press_force"] if self.seq and self.seq["stage"] == "hold" else self.pad.k * self._deep ** self.pad.n_exp      # N
            self._push += max(-most, min(most, want - self._push))
            press = (self.n, self._push)
            # a push knows of the hard limit too: cut from outside, from all four motors at once, the fist would judder and come off the pad
            hard = self.p["punch.power_share"] * self.plan_cap[0]
            budget = min((v for v in (budget, hard) if v), default=0.0)
        else:
            self._push = 0.0
        self.loop.follow(self._target_q, self.goal_w, top, self._straight, self._slow or math.inf, budget, self.top,
                         self.fp["stall_share"] if self.stalled else None, press)

    # ================================================================== the pad
    def _pad_force(self, x, v) -> float:
        """The pad's push on the arm in this step (physics/contact.py), and what it means: a hit begins or ends."""
        pc, d = self.pc, self.d
        c = self.face
        if self.bag:
            c = d.site_xpos[self.arm.bag_site].tolist()
        e = d.xpos[self.fore].tolist()
        was = pc.on
        near = pc.look(x, c)
        n = self.n
        if not near and (e[0] - c[0]) * n[0] + (e[1] - c[1]) * n[1] + (e[2] - c[2]) * n[2] >= pc.wide and pc.at[2] >= pc.wide:
            force = False
            pc.fist = pc.fore = 0.0
        else:
            vb = (0.0, 0.0, 0.0)
            if self.bag:
                mujoco.mj_jacSite(self.m, d, self._jac2, None, self.arm.bag_site)
                vb = (self._jac2 @ d.qvel).tolist()
            mujoco.mj_jacBody(self.m, d, self._jac3, None, self.fore)
            ve = (self._jac3 @ d.qvel).tolist()
            force = pc.push(self.m, d, self.fore, self.dt, x, v, e, ve, c, vb)
            v = (v[0] - vb[0], v[1] - vb[1], v[2] - vb[2])
        self.depth = pc.depth
        self.rate = rate = -(v[0] * n[0] + v[1] * n[1] + v[2] * n[2])
        if pc.on == "face":
            if was != "face":
                self.contact = True
                self._touch(x, v, rate)
        elif self.contact:
            self.contact = False
            if self.touch and self.touch["t_off"] is None:
                self.touch["t_off"] = self.touch["t_last"]        # a fist that leaves faster than the pad comes back has let go before
        f = pc.fist if self.contact else 0.0
        self.fore_force = pc.fore
        if pc.fore > 0.0 and self.mode == "strike" and not self.seq["touched"]:
            self._fore_first = True
        if force:
            fx, fy, fz, mx, my, mz = pc.fx, pc.fy, pc.fz, pc.mx, pc.my, pc.mz
            c = d.xipos[self.fore].tolist()
            d.xfrc_applied[self.fore] = (fx, fy, fz, mx - (c[1] * fz - c[2] * fy), my - (c[2] * fx - c[0] * fz), mz - (c[0] * fy - c[1] * fx))
            if self.bag:
                b = self.arm.bag_body
                c = d.xipos[b].tolist()
                d.xfrc_applied[b] = (-fx, -fy, -fz, c[1] * fz - c[2] * fy - mx, c[2] * fx - c[0] * fz - my, c[0] * fy - c[1] * fx - mz)
            self._xfrc = True
            u = self.touch
            if u is not None and u["t_off"] is None:
                u["fore"] = max(u["fore"], pc.fore)
                if f > 0.0:
                    u["impulse"] += f * self.dt
                    u["t_last"] = self.t + self.dt
                    if f > u["force"]:
                        u["force"], u["t_force"] = f, self.t
                    if pc.depth > u["depth"]:
                        u["depth"] = pc.depth
        elif self._xfrc:
            d.xfrc_applied[:] = 0.0
            self._xfrc = False
            pc.clear()
        return f

    def _touch(self, x, v, rate: float) -> None:
        """The fist has just met the pad. A strike, or anything faster than engine.hit_speed, is a hit."""
        r = self.seq if self.mode == "strike" else None
        way = r and r["throw"]
        if r and self._path and self._path["t"] < (float(way.timed.t[way.apex]) if way and way.air else r["t_contact"] - self.pp["early"]):
            self.touch = None                                # brushed on the way: the punch is still to come (_law looks again when it is due)
            return
        if r:
            r["touched"] = True
            r["until"] = self.t + self.sp["drive_through"]
        old = self.touch
        if old is not None and not old["done"]:
            if self.t - old["t"] < self.ep["result_delay"]:
                return                                      # a bounce of the same hit
            self._result(old)
        # a brush on the way to or from a strike, or one the arm made by itself after a trip, is no hit
        if not r and (rate < self.ep["hit_speed"] or self.seq or not self._by_hand or self._struck or self._dragging and not self._at_pad):
            self.touch = None
            return
        self._struck = not r and self._dragging
        c = self.d.site_xpos[self.arm.bag_site].tolist() if self.bag else self.face       # the bag may be swinging: where its face is now
        rel = [x[i] - c[i] for i in range(3)]
        self.touch = {"t": self.t, "row": self.ring.count, "row0": r["row0"] if r else None, "t0": r["t0"] if r else None,
                      "source": r["source"] if r else "drag", "uv": r["uv"] if r else None, "predicted": r.get("predicted") if r else None, "range": r.get("range") if r else None,
                      "speed": math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2), "normal": rate, "q": list(self.q), "w": list(self.w),
                      "land": [sum(rel[i] * a[i] for i in range(3)) for a in (self.ax1, self.ax2)], "fist": list(x), "run_up": math.dist(r["from_at"], x) if r and r.get("from_at") else None,
                      "force": 0.0, "t_force": self.t, "depth": 0.0, "impulse": 0.0, "fore": 0.0, "first": self._fore_first, "t_last": self.t, "t_off": None, "done": False,
                      "meff": self.arm.effective_mass(self.d, self.n), "pad": self.pad, "limits": self.limits, "bag": self.bag}

    def _result(self, u: dict) -> None:
        """Turn a finished touch into a hit: the numbers now, the channels when the capture is complete."""
        u["done"] = True
        dt = self.dt
        before = int(self.ep["capture_before"] / dt)
        row0 = u["row0"] if u["row0"] is not None else u["row"] - int(0.3 / dt)
        rows = self.ring.since(row0)
        drive = rows[:max(u["row"] - max(row0, self.ring.count - len(rows)), 1)]
        if u["row0"] is None and len(drive):
            # a hit from a drag: count from the last time the fist was nearly still
            slow = np.flatnonzero(np.abs(joint(drive, "w")).max(1) < 0.5)
            if len(slow):
                drive = drive[slow[-1]:]
        self.arm._scratch.qpos[:] = self.d.qpos
        j = np.zeros((3, self.m.nv))
        s = self.arm._scratch
        s.qpos[:NJ], s.qvel[:] = u["q"], 0.0
        mujoco.mj_forward(self.m, s)
        mujoco.mj_jacSite(self.m, s, j, None, self.site)
        push, by = push_along(s.qfrc_bias[:NJ] * self._mine, j[:, :NJ] * self._mine, [-v for v in u["pad"].normal],
                              [a * self.limits.torque / 100.0 for a in self.push_torque])
        end = u["t_off"] if u["t_off"] is not None else self.t
        self._hit_no += 1
        i = self._hit_no
        uv = u["uv"]
        info = {
            "id": i, "simulated": True, "t": u["t"], "source": u["source"],
            "name": {"strike": "Hit", "drag": "Drag"}.get(u["source"]) or self.punches[u["source"]]["label"],
            "force": u["force"], "speed": u["speed"], "speed_normal": u["normal"], "depth": u["depth"],
            "power": float(rows[:, COL["sup_p"]].max()) if len(rows) else 0.0,
            "push": None if push is None else max(push, 0.0), "push_by": by, "impulse": u["impulse"], "contact_time": end - u["t"], "separated": u["t_off"] is not None,
            "t_force": u["t_force"] - u["t"], "time_to_land": u["t"] - u["t0"] if u["t0"] is not None else None, "run_up": u["run_up"],
            "effective_mass": u["meff"] if math.isfinite(u["meff"]) else None,
            "land": u["land"], "aim": uv, "miss": math.dist(u["land"], uv) if uv is not None else None,
            "predicted_force": u["predicted"], "predicted_range": [v * u["predicted"] for v in u["range"]] if u["predicted"] and u["range"] else None,
            "forearm_force": u["fore"], "forearm_first": u["first"], "q": u["q"], "w": u["w"], "fist": u["fist"],
            "limited_by": limited_by(drive), "limits": u["limits"].to_json(), "pad_kind": self.pad_kind,
            "pad": {"pos": list(u["pad"].pos), "normal": list(u["pad"].normal)},
            "heat": {n: float((joint(rows, "p_cu")[:, k].sum() + joint(rows, "p_gear")[:, k].sum()) * dt) for k, n in enumerate(JOINTS)},
            "winding": {n: self.tw[k] for k, n in enumerate(JOINTS)}, "params_changed": self.p.changed(), "ready": False,
        }
        self.hits[i] = {"info": info, "touch": u, "drive": row0 if u["row0"] is not None else u["row"] - len(drive), "rows": None, "run": None, "asked": False, "first": u["row"] - before,
                        "last": u["row"] + int(self.ep["capture_after"] / dt), "row": u["row"], "pad": u["pad"], "bag": u["bag"],
                        "params": self._param_dict, "t_contact": u["t"], "t_force": u["t_force"], "ring": self.ring}
        self._new_hits.append(info)
        while len(self.hits) > int(self.ep["hits_kept"]):
            self.hits.popitem(last=False)

    def _captures(self) -> None:
        for i, h in reversed(self.hits.items()):
            if h["rows"] is not None or h["run"] is not None:
                break
            if self.ring is not h["ring"] or self.ring.count >= h["last"]:
                h["rows"] = h["ring"].since(h["first"], h["last"])
                self._whole(h)
                h["ring"] = None
                h["info"]["ready"] = True
                if self.on_capture:
                    self.on_capture(i, self._derive_args(h))
                    h["rows"] = np.zeros((0, 1))
                    continue
                if self.background:
                    h["asked"] = True
                    self._helpers[1].ask("derive", self._derive_args(h), i)

    def _whole(self, h) -> None:
        """The first numbers come soon after contact (engine.result_delay). Put them right with the rest of a longer one, so that they say
        what the channels say. A drag that pressed on rather than hit is a push, limited by what it pushed with."""
        u, info = h["touch"], h["info"]
        if info["separated"]:
            return
        end = u["t_off"] if u["t_off"] is not None else self.t
        info.update(force=u["force"], forearm_force=u["fore"], depth=u["depth"], impulse=u["impulse"], t_force=u["t_force"] - u["t"], contact_time=end - u["t"],
                    separated=u["t_off"] is not None)
        h["t_force"] = u["t_force"]
        if u["source"] == "drag" and u["t_force"] - u["t"] > self.ep["result_delay"]:
            info["name"], info["pressed"] = "Push", True
            info["limited_by"] = limited_by(h["ring"].since(u["row"], u["row"] + int((end - u["t"]) / self.dt)), self.drive.limit)

    def _derive_args(self, h) -> tuple:
        c = h["t_contact"]
        ev = [{"t": c, "type": "contact"}, {"t": h["t_force"], "type": "peak_force"}]
        return h["rows"], h["params"], h["pad"].to_json(), self.dt, h["info"], ev

    def take_hits(self) -> list[dict]:
        """The numbers of every hit finished since the last call, oldest first."""
        out, self._new_hits = self._new_hits, []
        return out

    def hit(self, i: int, wait: bool = True) -> dict:
        """One hit: {"info", "run"}. run is a Run with every channel and the body poses, None while it is
        still being captured. With wait it is worked out here if the helper has not finished it."""
        h = self.hits.get(int(i))
        if h is None:
            raise KeyError(f"no hit {i}")
        self._answers()
        if h["run"] is None and h["rows"] is not None and wait:
            h["run"] = derive(*self._derive_args(h))
            h["rows"] = np.zeros((0, 1))
        return {"info": h["info"], "run": h["run"]}

    # ================================================================== stepping
    def step(self, n: int = 1) -> None:
        """Advance n steps of engine.dt. Never raises: a step that fails puts the arm back and carries on."""
        for _ in range(n):
            try:
                self._tick()
            except Exception as e:
                self._recover(f"{type(e).__name__}: {e}", traceback.format_exc())

    @property
    def behind(self) -> bool:
        """The fist is at the side or the back of the pad, or the pad was put down over it: no hit until it is clear."""
        return self.pc.on in ("side", "inside")

    def _recover(self, why: str, trace: str = "") -> None:
        """Carry on from the last usable state, moving as the arm moved then. If that fails again at once: standing still
        there, and after that from the last pose the arm stood still in."""
        self.event("recovered", why, trace=trace)
        self._failed = self._failed + 1 if self.steps - self._failed_at < RETRY / self.dt else 1
        self._failed_at = self.steps
        q, w = [(self.q, self.w), (self.q, (0.0,) * NJ), (self.good, (0.0,) * NJ)][min(self._failed, 3) - 1]
        given = self.given
        goal, is_pose, goal_q, stalled = self.goal, self.goal_is_pose, self.goal_q, self.stalled
        for k, th in enumerate(self.thermals):
            if not math.isfinite(self.tw[k] + self.tc[k]):
                self.tw[k], self.tc[k] = self.ambient, self.ambient
        self.t += self.dt
        self.steps += 1
        self._model(q, w)
        self._reset_control(q)
        self._apply_limits(self.limits, reset_power=True)
        if self._failed == 1 and given and all(math.isfinite(v) for v in given):
            self.given = given
        if is_pose and all(math.isfinite(v) for v in goal_q):
            self._go_pose(goal_q)
        elif all(math.isfinite(v) for v in goal):
            self._set_goal(goal, False)

    def _trip(self, reason: str) -> None:
        """The motors go off, the arm coasts, and it comes back by itself."""
        if self.mode == "trip":
            return
        self.mode = "trip"
        self.trip_until = self.t + self.ep["recover_time"]
        self.trip_reason = reason
        r = self.seq
        if r and (r["stage"] == "ready" or r["stage"] == "throw" and r["punch"] and self._path and self._path["t"] < r["throw"].timed.t[r["throw"].apex]):
            self.queued.appendleft(r)                        # it had only drawn back: throw it when the power is back
        elif r and r["stage"] == "hold":
            self._as_before(r)
        self.seq = self._path = None
        self._by_hand = False                               # until the next goal, what the arm meets it meets by itself
        self._way_to = None
        self.event("trip", reason)

    def _untrip(self) -> None:
        self.mode = "follow"
        self.trip_reason = ""
        self._soft_until = self.t + float(self.p["power.after_trip_time"])
        self._apply_limits(self.limits, reset_power=True)
        self._ik_goal = self._way_to = None
        self._unstall()
        self.event("back", "Running again")

    def _tick(self) -> None:
        m, d, dt = self.m, self.d, self.dt
        steps = self.steps
        q, w = d.qpos[:NJ].tolist(), d.qvel[:NJ].tolist()
        fast = max(w[0], w[1], w[2], w[3], -w[0], -w[1], -w[2], -w[3])
        if not fast < MAX_SPEED or not math.isfinite(q[0] + q[1] + q[2] + q[3] + w[0] + w[1] + w[2] + w[3]):
            raise ArithmeticError("the arm's state is not usable")
        self.q, self.w = q, w
        for k, v in self.locks.items():                      # as if a pin went through it: whatever hits the arm, this joint stands
            q[k] = d.qpos[k] = v
            w[k] = d.qvel[k] = 0.0
        mujoco.mj_step1(m, d)
        mujoco.mj_jacSite(m, d, self._jac, None, self.site)
        x = self.fist = d.site_xpos[self.site].tolist()
        v = self.fist_v = (self._jac @ d.qvel).tolist()
        self.speed = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        force = self.force = self._pad_force(x, v) if self.pad.kind != "none" else 0.0

        loop, i = self.loop, self._at
        self._at = (i + 1) % self.every
        if i == 0:
            self._n += 1
            loop.observe()
            self.M, self.h = loop.M, loop.h
            self._cycle(fast)
            if self.mode == "follow":
                self._follow()
            elif self.mode == "strike":
                self._law()
            else:
                loop.off()
        top = self.top
        ask = self.tau_ask = loop.motors(i, q, w, top)
        for k in self.locks:
            ask[k] = 0.0
        off = self.mode == "trip"
        if off:
            ask = self.tau_ask = [0.0] * NJ
        v_m = self.v_m if not off else [self.v_set] * NJ      # with the motors off nothing holds the supply down
        give, was = list(ask), self.given
        end = give
        if was is not None and not off:                      # torque takes its time: motor.<joint>.torque_rate
            end = list(give)                                 # where it has got to when the step ends. The mean on the way there acts
            for k, r in enumerate(self.ramp):
                x = give[k] - was[k]
                if not -r <= x <= r:
                    x = r if x > 0.0 else -r
                    end[k] = was[k] + x
                give[k] = was[k] + x * (1.0 - 0.5 * abs(x) / r)
        em, tj, slope, cur, pe, pcu, pg, code, avail = self.drive.step(give, w, v_m, self.tw, top, self.why, self.cap_w)
        self.given = [-a if u < -a else a if u > a else u for u, a in zip(end, avail)]
        if off:
            code = [0] * NJ
            pe = [0.0] * NJ
        else:
            for k, c in enumerate(loop.code):                # what the controller itself held back
                if c > TORQUE:
                    code[k] = c
                elif c and not code[k]:
                    code[k] = self.why[k]
        old = self._slope
        # friction is stiff: MuJoCo takes its slope implicitly, the rest as applied torque
        d.qfrc_applied[:NJ] = [tj[k] + old[k] * w[k] for k in range(NJ)]
        m.dof_damping[:NJ] = slope
        self._slope = slope
        mujoco.mj_step2(m, d)

        # bus
        lim = self.limits
        if lim.sag and not off:
            ps = self.ps = self.power.step(pe, dt)
            v_m = self.v_m = ps.v_motor
            i_s, p_s = ps.i_supply, ps.p_supply
            self.rth.step(ps.p_clamp, dt)
            bus = (ps.v_supply, i_s, p_s, SUPPLY_STATE_CODES[ps.supply_state], self.over_t, ps.p_avg, ps.duty, ps.v_bus, ps.e_caps,
                   1.0 if ps.clamp_on else 0.0, ps.i_clamp, ps.p_clamp, self.rth.t)
            ib = ps.i_branch
            self.v_bus = ps.v_bus
            for k in range(NJ):
                mot = self.drive.motors[k]
                if v_m[k] < mot.v_under:
                    self._trip("Supply voltage collapsed")
                elif v_m[k] > mot.v_over:
                    self._trip("Bus over voltage")
        else:
            p_s = 0.0 if off else pe[0] + pe[1] + pe[2] + pe[3] + self.idle_w
            vs = self.v_set
            i_s = p_s / vs
            self.rolling.add(dt, p_s, i_s > self.power.i_rated)
            bus = (vs, i_s, p_s, 2.0 if off else 0.0, self.over_t, self.rolling.average(), self.rolling.share(), vs, 0.0, 0.0, 0.0, 0.0, self.rth.t)
            ib = [a / vs for a in pe]
            self.v_bus = vs
        self.p_supply, self.i_supply = p_s, i_s
        if lim.overload:
            self.over_t = self.over_t + dt if i_s > self.power.i_rated else 0.0
            if self.over_t >= self.overload_time:
                self._trip("Supply overload")
                self.over_t = 0.0

        # heat, the exact two-node step of physics/thermal.py
        tw, tc, amb = self.tw, self.tc, self.ambient
        for k in range(NJ):
            c = self._th[k]
            a, b = tw[k] - amb, tc[k] - amb
            case = pg[k] + self.drive.c[k][10]
            tw[k] = amb + c[0] * a + c[1] * b + c[4] * pcu[k] + c[5] * case
            tc[k] = amb + c[2] * a + c[3] * b + c[6] * pcu[k] + c[7] * case

        self.em, self.tj, self.cur, self.pe, self.pcu, self.code, self.avail, self.pg = em, tj, cur, pe, pcu, code, avail, pg
        pc = self.pc
        push = (pc.fist, pc.fore, pc.rub, pc.fx, pc.fy, pc.fz, pc.mx, pc.my, pc.mz) if self._xfrc else (0.0,) * 9
        row = [self.t, force, self.depth if force > 0.0 else 0.0, self.rate, *bus, *q, *w, *ask, *em, *tj, *avail, *cur, *pe, *pcu, *pg, *tw, *tc, *v_m, *ib, *code, *push]
        if self.bag:
            row += d.qpos[self._bq:self._bq + 4].tolist() + d.qvel[self._bd:self._bd + 3].tolist()
        else:
            row += (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.ring.add(row)
        self.steps = steps + 1
        self.t = self.steps * dt

    def _cycle(self, fast: float) -> None:
        """What happens once per control cycle (engine.control_every)."""
        if self._n % 5 == 0 or (self.seq and (self.seq.get("job") or self.seq["stage"] == "ready")):
            self._answers()
        keep, w = self._load_keep, self.w
        for k in range(NJ):
            x = self._load[k] * keep
            self._load[k] = x + max(self.em[k] * w[k], 0.0) if self.code[k] else x
        lim = self.limits
        if lim.heat_cutoff:
            self._limit_torques()
            for k in range(NJ):
                if self.tw[k] < self.t_fault[k]:
                    self._hot[k] = False
                elif not self._hot[k]:
                    self._hot[k] = True
                    self._trip(f"{JOINTS[k].capitalize()} motor too hot")
        if self.mode == "trip":
            if self.t >= self.trip_until:
                self._untrip()
            else:
                return
        if self._soft_until and self.t >= self._soft_until:
            self._soft_until = 0.0
            self._apply_limits(self.limits)
        self._sequence()
        if self.mode == "follow":
            if abs(self.q[0]) > ROUND:
                self._turn_over()
            self._follow_goal()
            self._stall(fast)
        u = self.touch
        if u is not None and not u["done"]:
            age = self.t - u["t"]
            # a hand that pushes on into the pad has no peak yet: its numbers come when the force has settled
            rising = u["source"] == "drag" and self.t - u["t_force"] < 0.03 and age < self.ep["capture_after"]
            if u["t_off"] is not None and age > 0.005 or age >= self.ep["result_delay"] and not rising:
                self._result(u)
        if self._n % 8 == 0:
            self._captures()
            self._reach_of_pad()
            a = 0.05
            self.pcu_avg = [(1 - a) * x + a * y for x, y in zip(self.pcu_avg, self.pcu)]
            if fast < 0.5:
                self.good = list(self.q)
                self._still += self.every * 8 * self.dt
            else:
                self._still = 0.0
            if (self._still > 0.04 and self.mode == "follow" and self.seq is None and self.t - self.pad_t > 0.06
                    and max(abs(a - b) for a, b in zip(self._end(), self.q)) < 0.02):
                self._prepare()

    def _stall(self, fast: float) -> None:
        """Pushing hard against something that does not give: ease off after a while, and say so. A hand that
        presses the fist into the pad is meant to push, so that goes on."""
        if self.stalled:
            if fast > 0.5 and not self._tries:              # it gave way after all
                self._unstall()
            return
        if self._path:                                       # a path knows by itself when it is lost
            return
        r = self.seq
        goal = r["start"] if r and r["stage"] == "ready" and r["start"] is not None else self._end()
        held = self.d.ncon > 0 or (self.contact or self._xfrc) and self.mode == "follow" and not (self._by_hand and self._deep > 0.0)
        slow = 0.5 if self.d.ncon > 0 else 3.0              # rad/s: a fist that slides along a pad it leans on is caught too
        if held and fast < slow and not (self._no_way and self._way) and max(abs(a - b) for a, b in zip(goal, self.q)) > 0.05:
            self._caught_t += self.every * self.dt
            if self._caught_t > self.rp["caught"]:          # held by the post or base: off it, and another way
                self._caught_t, self._tries = 0.0, self._tries + 1
                if self._tries > self.rp["tries"]:
                    self._blocked("Post in the way" if self.d.ncon > 0 else "Pad in the way")
                    off = self.router.step_off(self.q, self.pad)
                    self._way, self._way_to, self._way_t = [off or list(self.q)], list(goal), self.t        # wait clear of it
                    self._no_way, self._stepping = True, False
                    self._tries = 0
                    return
                self._find_way(goal, self.pad)
        else:
            self._caught_t = 0.0
        # at rest short of a pose on the way, with nothing in the way: look for another way, and if that is no better pass this pose over
        if self._way and not self._no_way and not held and fast < 0.3:
            self._rest_t += self.every * self.dt
            if self._rest_t > 0.15:
                self._rest_t = 0.0
                if self.t - self._again_t > 1.0:
                    self._again_t, self._way_to = self.t, None
                else:
                    self._way.pop(0)
        else:
            self._rest_t = 0.0
        share = self.fp["stall_share"]
        pressing = self.contact and (self._holding or self._jog)
        if not pressing and fast < 0.15 and any(abs(e - h) > share * t for e, t, h in zip(self.em, self.top, self.h)):
            self._stall_t += self.every * self.dt
            if self._stall_t > self.fp["stall_time"]:
                self.stalled = True
                if not self.contact:
                    self._blocked("Pad in the way" if self._xfrc else "Post in the way")
        else:
            self._stall_t = 0.0

    # ================================================================== what the window sees
    def _pad_json(self) -> dict:
        pad = self._hung or self.pad
        turn, tilt = turn_tilt(pad.normal)
        return {"kind": self.pad_kind, "pos": list(pad.pos), "normal": list(pad.normal), "turn": turn, "tilt": tilt,
                "half_size": self.pad.half_size, "auto": self.auto_place}

    def frame(self) -> dict:
        """The present state, small enough to send 60 times a second."""
        n = self.n if self.pad.kind != "none" else [0.0, -1.0, 0.0]
        push, by = push_along(self.h, self._jac[:, :NJ] * self._mine, [-v for v in n], self.top)
        # the joint that gives the most while something limits it, as in a hit; standing still, the one nearest its limit
        most = max(self._load)
        best = max(range(NJ), key=lambda k: (self.code[k] != 0, self._load[k] if most > 20.0 else 0.0, abs(self.em[k]) / max(self.top[k], 1e-9)))
        limited = f"{JOINTS[best].capitalize()} {LIMITERS[self.code[best]]}" if self.code[best] else "Free"
        r = self.seq
        plan = self._ones.get(self._middle()) if self.pad.kind != "none" else None
        spot = self._spot()
        aim = self._ones.get(spot) if spot else None
        expect, aimed = self._expected(plan, self._middle() if plan is not None else None), self._expected(aim, spot)
        return {
            "simulated": True, "t": self.t, "q": list(self.q), "w": list(self.w),
            "bodies": np.hstack([self.d.xpos[self.pose_ids], self.d.xquat[self.pose_ids]]).tolist(),
            "fist": list(self.fist), "elbow": self.d.xpos[self.fore].tolist(), "speed": self.speed,
            "goal": list(self._goal_now()), "gap": math.dist(self.fist, self._goal_now()) if (self.stalled or self._no_way and self._way) and not self.contact else self.gap if not self.goal_is_pose else 0.0, "swivel": self.ik.swivel(self.q),
            "torque": list(self.em), "torque_limit": list(self.avail), "limiter": [LIMITERS[c] for c in self.code], "limited": limited,
            "winding": list(self.tw), "case": list(self.tc), "power": self.p_supply, "current": self.i_supply, "bus_v": self.v_bus,
            "cap_w": self.cap_total or None, "push": None if push is None else max(push, 0.0), "push_by": by, "force": self.force,
            "depth": max(self.depth, 0.0) if self.contact else 0.0, "contact": self.contact, "pad": self._pad_json(),
            "limits": self.limits.to_json(), "state": self.mode if self.mode != "follow" or not r else {"ready": "ready", "hold": "strike"}.get(r["stage"], self.mode),
            "trip": self.trip_reason, "stalled": self.stalled or bool(self._no_way and self._way), "strike": r["source"] if r else None, "plan_ready": plan is not None,
            "expect": expect[0], "expect_depth": expect[1], "aim_force": aimed[0], "aim_depth": aimed[1],
            "expect_range": expect[2:], "aim_range": aimed[2:],
            "waiting": len(self.queued), "reachable": self.reachable, "swinging": self._bag_way() > 0.05,
            "event_no": self._event_no, "hits": self._hit_no,
        }

    def details(self) -> dict:
        """Every channel at this instant, from the last captured row (about 1 ms: ask 5 to 10 times a second)."""
        if not self.ring.count:
            self.step(1)
        run = derive(self.ring.since(self.ring.count - 1), self._param_dict, self.pad.to_json(), self.dt, {"name": "live"},
                     key=id(self._param_dict))
        out = {"simulated": True, "t": self.t, "channels": {k: float(v[0]) for k, v in run.channels.items()}}
        g = [th.g_wc for th in self.thermals]
        cw = [th.c_winding for th in self.thermals]
        left = {}
        for k, j in enumerate(JOINTS):
            # winding alone, case taken as steady: seconds until the fault temperature at the present load
            settle = self.tc[k] + self.pcu_avg[k] / g[k]
            lim = self.t_fault[k]
            if self.tw[k] >= lim:
                left[j] = 0.0
            elif settle <= lim:
                left[j] = None
            else:
                left[j] = cw[k] / g[k] * math.log((settle - self.tw[k]) / (settle - lim))
        out["time_to_limit"] = left
        return out

    def scene(self) -> dict:
        """Bodies, shapes, joints and masses for the 3D view. Changes only with the parameters or the pad kind."""
        return self.arm.scene()

    def state(self) -> dict:
        """Everything a window needs once, when it opens."""
        return {"scene": self.scene(), "pad": self._pad_json(), "limits": self.limits.to_json(), "poses": {k: list(v) for k, v in self.poses.items()},
                "punches": {k: v["label"] for k, v in self.punches.items()}, "hits": [h["info"] for h in self.hits.values()],
                "params": self.p.entries(), "dt": self.dt, "simulated": True}
