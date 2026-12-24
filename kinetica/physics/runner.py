"""Runs the whole simulation: arm, controller, motors, bus, clamp, heat and target together.

    from kinetica.physics.params import Params
    from kinetica.physics.program import load_program
    from kinetica.physics.target import load_targets
    from kinetica.physics.runner import run_punch

    p = Params.load()
    run = run_punch(p, load_program("swing"), load_targets()["firm_bag_5cm"])
    run.summary["peak_force"], run.channels["fist.speed"], run.save("kinetica/runs")

Order inside one step of sim.dt:
  1. read the joint angles and speeds, the fist position and its velocity
  2. target: depth and force on the fist (and on the bag)
  3. controller: the four motor commands
  4. motors: torque, current, losses and bus power, from the voltages and winding
     temperatures at the end of the last step
  5. MuJoCo advances the arm with those joint torques and the target force
  6. supply, bus and clamp advance with the motors' powers
  7. heat advances
  8. one row is recorded. A row holds the state at the start of the step with the torques,
     forces and accelerations that acted during it.

Every result is simulated. Nothing here has been measured.
"""
from __future__ import annotations

import copy
import itertools
import math
import platform
import uuid
from datetime import datetime, timezone
from typing import Callable, Sequence

import mujoco
import numpy as np

from .. import __version__
from .channels import LIMITED_CODES, SUPPLY_STATE_CODES, channel_names
from .contact import PadContact
from .controller import Controller
from .electrical import PowerSystem
from .loads import Sections, touching
from .model import ARM_BODIES, JOINT_AXES, believed, build_model
from .motor import Motor, MotorCommand
from .params import JOINTS, Params
from .program import PunchProgram
from .recorder import Run
from .target import TargetSpec, _face_axes
from .thermal import MotorThermal, ResistorThermal

NJ = len(JOINTS)
# How the older planar model that the legacy spring compares with works out a hit
LEGACY_FACTOR = math.pi / 4.0          # it reports the peak of its spring times this
LEGACY_K_RANGE = (1e3, 5e6)            # N/m, the bracket the stiffness is looked for in
LEGACY_ITERATIONS = 26
LEGACY_WINDOW = 0.12                   # s after contact that it follows a hit
MEFF_CAP = 1000.0                      # kg, shown when the arm cannot give way along the direction at all
STOP_CHECK_STEPS = 64                  # the stop callback is asked this often
REST_STEP = 0.05                       # s, largest step while the arm rests in a session (also its 20 Hz record rate)
RETURN_TIMEOUT = 4.0                   # s, a session gives the arm this long to get back to the start pose
RETURN_TOLERANCE = 0.01                # rad, how close to the start pose counts as back
# Numerical: the contact is integrated explicitly, so it needs enough steps per oscillation of
# the fist on the target. The run is refused when sim.dt^2 x contact stiffness / effective
# mass passes this (about 28 steps per oscillation). At the limit the energy balance is off
# by about 2%.
CONTACT_STEP_LIMIT = 0.05
ENERGY_NOTE_LIMIT = 0.02               # a run whose energy balance is off by more than this says so in its notes

# scalar columns of the raw record, then 13 per joint
_S = ("t", "force", "depth", "sup_v", "sup_i", "sup_p", "sup_state", "sup_timer", "sup_avg", "sup_duty",
      "bus_v", "e_caps", "clamp_on", "clamp_i", "clamp_p", "t_res",
      "e_supply", "ke", "e_cu", "e_gear", "e_clamp", "e_target", "e_returned", "rub", "fore")
_SJ = ("tau_cmd", "tau_em", "tau_joint", "tau_limit", "i", "p_elec", "p_cu", "p_gear", "t_winding", "t_case",
       "v", "i_branch", "limited")
_NS = len(_S)
_NSJ = len(_SJ)


class SimulationError(RuntimeError):
    """The simulation produced a value that is not a finite number."""


class SimulationStopped(RuntimeError):
    """The stop callback asked for the run to end. Nothing is returned or saved."""


class _Rec:
    """Raw per-row storage. Channels are worked out from it once, after the run."""

    def __init__(self, cap: int, nv: int, n_pose: int):
        self.n = 0
        self.cap = max(int(cap), 16)
        c = self.cap
        self.S = np.zeros((c, _NS + NJ * _NSJ))
        self.Q = np.zeros((c, NJ))
        self.W = np.zeros((c, NJ))
        self.A = np.zeros((c, NJ))
        self.CF = np.zeros((c, NJ, 6))        # cfrc_int of the four arm bodies
        self.COM = np.zeros((c, 3))           # the point cfrc_int is taken about
        self.P = np.zeros((c, n_pose, 7), dtype=np.float32)
        self.M = np.zeros((c, nv, nv))
        self.JP = np.zeros((c, 3, nv))
        self.V = np.zeros((c, nv))
        self.ACC = np.zeros((c, 2, 6))        # upper arm and forearm: angular then linear acceleration, own frame
        self.OM = np.zeros((c, 2, 3))         # their angular velocity, own frame
        self.EXT = np.zeros((c, 6))           # what post and base push on the arm with: force, moment about the world's origin
        self.FV = np.zeros((c, 3))            # fist velocity
        self.FA = np.zeros((c, 3))            # fist acceleration
        self.FP = np.zeros((c, 3))            # fist position

    _NAMES = ("S", "Q", "W", "A", "CF", "COM", "P", "M", "JP", "V", "ACC", "OM", "EXT", "FV", "FA", "FP")

    def grow(self) -> None:
        self.cap *= 2
        for name in self._NAMES:
            old = getattr(self, name)
            new = np.zeros((self.cap,) + old.shape[1:], dtype=old.dtype)
            new[: self.n] = old[: self.n]
            setattr(self, name, new)


def _check_inputs(p: Params, program: PunchProgram, target: TargetSpec | None) -> TargetSpec:
    p.validate()
    problems = program.validate(p)
    if problems:
        raise ValueError(f"punch program '{program.name}': " + "; ".join(problems))
    if target is None:
        target = TargetSpec(kind="none", name="none")
    problems = target.validate()
    if problems:
        raise ValueError(f"target '{target.name or 'unnamed'}': " + "; ".join(problems))
    return target


class _Sim:
    """One simulation: every model and the raw record. run_punch and run_session drive it."""

    def __init__(self, p: Params, program: PunchProgram, target: TargetSpec | None, *,
                 thermal_start: dict | None = None, record: bool = True, capacity: int = 0, place: bool = True):
        target = _check_inputs(p, program, target)
        self.p = p = p.copy()
        self.program = program
        self.target_in = target
        self.fist_r = p["geometry.fist_collision_radius"]
        # place: move the target to where the program expects it. False: use it where it is
        self.target = tgt = program.place(target, self.fist_r) if place else target
        self.arm = arm = build_model(p, tgt)
        self.mj = m = arm.mj
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        self.d = d = mujoco.MjData(m)
        arm.set_pose(d, program.start_pose)
        self.dt = float(p["sim.dt"])
        self.rk4 = p["sim.integrator"] == "rk4"
        self.t = 0.0
        self.steps = 0
        self.t_end = min(float(p["sim.t_max"]), float(program.t_max))

        self.qadr = arm.qpos_adr
        self.dadr = arm.dof_adr
        self.fist_site = arm.fist_site
        self.forearm = arm.body_id["forearm"]
        self.upper = arm.body_id["upper_arm"]
        self.arm_bodies = np.array([arm.body_id[b] for b in ARM_BODIES])
        self.root = int(m.body_rootid[self.arm_bodies[0]])
        self.pose_ids = np.array([0] + list(self.arm_bodies) + ([arm.bag_body] if arm.bag_body >= 0 else []))
        self.nv = m.nv
        self._jac = np.zeros((3, m.nv))
        self._jac2 = np.zeros((3, m.nv))
        self._res6 = np.zeros(6)
        self._qvel0 = np.zeros(m.nv)
        self._gravity = np.array(m.opt.gravity) if not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_GRAVITY) else np.zeros(3)

        # motors, heat, bus, controller
        self.motors = [Motor(p, j) for j in JOINTS]
        for k, j in enumerate(JOINTS):
            self.motors[k].torque_limit = min(self.motors[k].torque_peak, p[f"limits.{j}.torque"])
        self.thermals = [MotorThermal(p, j) for j in JOINTS]
        self.rth = ResistorThermal(p)
        self.power = PowerSystem(p, NJ)
        self._known = build_model(believed(p), tgt) if p["control.model_error"] else arm        # the arm as the controller takes it to be
        self._know = self._known.new_data()
        self.ctrl = Controller(p, program, self._loads)
        self._set_temperatures(thermal_start)
        self.tw = [th.t_winding for th in self.thermals]
        self.tc = [th.t_case for th in self.thermals]
        self.vm = list(self.power.v_m)
        self.cap = float(p["supply.ideal_power_cap"]) if p["supply.ideal"] else 0.0
        self.idle_w = float(p["supply.idle_w"])
        self.budget_on = float(p["control.power_budget_w"]) > 0.0
        self._outs = [None] * NJ
        self._ps = None
        self._faulted = [False] * NJ
        self._res_over = False

        # target
        self.kind = tgt.kind
        self.tgt_on = tgt.kind != "none"
        self.bag = arm.bag_body >= 0
        self.bag_site = arm.bag_site
        self.bounded = tgt.kind != "legacy_spring"
        n = np.asarray(tgt.normal, dtype=float)
        n = n / np.linalg.norm(n)
        self.n = n
        self.nx, self.ny, self.nz = (float(v) for v in n)
        axes = _face_axes(n)
        self.ax = tuple(float(v) for v in axes[0])
        self.bx = tuple(float(v) for v in axes[1])
        self.face = tuple(float(v) for v in tgt.pos)
        self.half = float(tgt.half_size)
        self.k = float(tgt.k)
        self.n_exp = float(tgt.n_exp)
        self.damp = float(tgt.damping)
        self.k_pending = tgt.kind == "legacy_spring"       # the spring stiffness is solved at first contact
        if self.k_pending:
            self.n_exp, self.damp = 1.0, 0.0
        self.stop_distance = tgt.stop_distance
        self.pc = PadContact(p, m.nv)               # what the target does to fist and forearm
        self.pc.place(tgt)
        self._jac3, self._jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.in_contact = False
        self.n_contacts = 0             # touches so far (a punch normally has one)
        self.behind = False
        self.depth = -math.inf
        self.force = 0.0
        self.depth_max = 0.0
        self.past_peak = False
        self.t_contact: float | None = None
        self.t_separation: float | None = None
        self.at_contact: dict | None = None
        self._xfrc_set = False
        self._collided = False
        self._m_contact = 0.0           # kg the fist presented at first contact, for the step check
        self._guard = True              # check the step against the contact stiffness
        self._uv_noted = False
        self._bag_noted = False
        self.bag_qadr = self.bag_dadr = -1
        if self.bag:
            jnt = int(m.body_jntadr[arm.bag_body])
            self.bag_qadr, self.bag_dadr = int(m.jnt_qposadr[jnt]), int(m.jnt_dofadr[jnt])
        self.notes: list[str] = []
        self.stop: Callable[[], bool] | None = None

        # energy sums (J), kept every step so a thinned record still has them right
        self.e_supply = self.e_cu = self.e_gear = self.e_clamp = self.e_target = self.e_returned = 0.0
        self.e_wire = self.e_idle = self.e_drive = self.e_delivered = self.e_motor = 0.0
        self.e_heat_cu = [0.0] * NJ
        self.e_heat_case = [0.0] * NJ
        self.e_caps0 = self.power.e_caps()
        self.e_mech0 = float(d.energy[0] + d.energy[1])
        self.e_mech = self.e_mech0
        self.ke = float(d.energy[1])

        self.events: list[dict] = []
        self._n_ctrl_events = 0
        self.rec_every = 1
        self._since = 0                 # steps since the record rate last changed
        self._fresh = True              # no step taken yet in this punch
        self.rec = _Rec(capacity or (math.ceil(self.t_end / self.dt) + 2), m.nv, len(self.pose_ids)) if record else None

    # ------------------------------------------------------------------ set-up helpers
    def _set_temperatures(self, start: dict | None) -> None:
        if not start:
            return
        unknown = sorted(set(start) - {"winding", "case", "resistor"})
        if unknown:
            raise ValueError(f"thermal_start: unknown key {', '.join(unknown)} (use winding, case, resistor)")

        def per_joint(v, label):
            if isinstance(v, dict):
                vals = [float(v[j]) for j in JOINTS]
            elif isinstance(v, (list, tuple, np.ndarray)):
                vals = [float(x) for x in v]
            else:
                vals = [float(v)] * NJ
            if len(vals) != NJ or not all(math.isfinite(x) for x in vals):
                raise ValueError(f"thermal_start: {label} must be one temperature or {NJ} finite temperatures, degC")
            return vals

        wind = per_joint(start["winding"], "winding") if "winding" in start else None
        case = per_joint(start["case"], "case") if "case" in start else None
        for k, th in enumerate(self.thermals):
            if wind is None and case is None:
                continue
            tw = wind[k] if wind is not None else th.t_winding
            tc = case[k] if case is not None else (wind[k] if wind is not None else th.t_case)
            th.reset(tc)                    # clears the energy counters
            th.t_winding = tw
            th._e_start = th._heat()
        if "resistor" in start:
            self.rth.reset(float(start["resistor"]))

    def _loads(self, q, w):
        """Mass matrix and bias torque of the arm in a state, for the controller's feed-forward."""
        k, m = self._know, self._known.mj
        k.qpos[self.qadr], k.qvel[self.dadr] = q, w
        mujoco.mj_forward(m, k)
        return self._known.mass_matrix(k), k.qfrc_bias[self.dadr].copy()

    def event(self, t: float, kind: str, joint: str | None = None, detail: str | None = None) -> None:
        e = {"t": float(t), "type": kind}
        if joint is not None:
            e["joint"] = joint
        if detail is not None:
            e["detail"] = detail
        self.events.append(e)

    def _named_event(self, t: float, name: str) -> None:
        """Events that arrive as text: "phase:<name>", "temp_warn:<joint>", or a plain name."""
        parts = name.split(":")
        if len(parts) == 1:
            self.event(t, name)
        elif parts[0] == "phase":
            self.event(t, "phase", detail=":".join(parts[1:]))
        else:
            self.event(t, parts[0], joint=parts[1], detail=parts[2] if len(parts) > 2 else None)

    def clone(self) -> "_Sim":
        """An independent copy of the present state that records nothing."""
        c = copy.copy(self)
        memo = {id(self.p): self.p, id(self.program): self.program}
        c.d = copy.copy(self.d)
        c.ctrl = copy.deepcopy(self.ctrl, memo)
        c.motors = copy.deepcopy(self.motors, memo)
        c.thermals = copy.deepcopy(self.thermals, memo)
        c.rth = copy.deepcopy(self.rth, memo)
        c.power = copy.deepcopy(self.power, memo)
        c.rec = None
        c.pc = copy.copy(self.pc)
        c._jac3, c._jacr = self._jac3.copy(), self._jacr.copy()
        c.events = []
        c.notes = []
        c._jac, c._jac2, c._res6, c._qvel0 = self._jac.copy(), self._jac2.copy(), self._res6.copy(), self._qvel0.copy()
        c._outs = [None] * NJ
        c.tw, c.tc, c.vm = list(self.tw), list(self.tc), list(self.vm)
        c.e_heat_cu, c.e_heat_case = list(self.e_heat_cu), list(self.e_heat_case)
        c._faulted = list(self._faulted)
        c.k_pending = False
        return c

    # ------------------------------------------------------------------ target
    def _face(self):
        """Middle of the target's face and how it moves."""
        if not self.bag:
            return self.face, (0.0, 0.0, 0.0)
        d = self.d
        mujoco.mj_jacSite(self.mj, d, self._jac2, None, self.bag_site)
        return d.site_xpos[self.bag_site].tolist(), (self._jac2 @ d.qvel).tolist()

    def _depth(self, fx, fy, fz, vx, vy, vz):
        """Depth of the fist in the target (m, -inf when clear of the face) and how fast it is sinking in."""
        c, vb = self._face()
        self.pc.look((fx, fy, fz), c)
        return self.pc.depth, -((vx - vb[0]) * self.nx + (vy - vb[1]) * self.ny + (vz - vb[2]) * self.nz)

    def _forearm_near(self) -> bool:
        """The elbow or the fist is so near the plane of the face that the forearm may touch the target."""
        pc, e = self.pc, self.d.xpos[self.forearm].tolist()
        return not pc.endless and min(pc.at[2], pc.frame(e, self._face()[0])[2]) < pc.wide

    def _push(self, x, v) -> float:
        """The target's push on the arm, and on the bag, as applied forces. Returns the power it takes from the arm, W."""
        d, pc = self.d, self.pc
        c, vb = self._face()
        mujoco.mj_jacBody(self.mj, d, self._jac3, self._jacr, self.forearm)
        e, ve, om = d.xpos[self.forearm].tolist(), (self._jac3 @ d.qvel).tolist(), (self._jacr @ d.qvel).tolist()
        pc.k = self.k
        if not pc.push(self.mj, d, self.forearm, self.dt, x, v, e, ve, c, vb):
            return 0.0
        F, M = np.array((pc.fx, pc.fy, pc.fz)), np.array((pc.mx, pc.my, pc.mz))
        d.xfrc_applied[self.forearm] = [*F, *(M - np.cross(d.xipos[self.forearm], F))]
        if self.bag:
            b = self.arm.bag_body
            d.xfrc_applied[b] = [*-F, *(np.cross(d.xipos[b], F) - M)]
        self._xfrc_set = True
        return -float(F @ (np.array(ve) - vb - np.cross(om, e)) + M @ om)

    def _solve_spring(self) -> None:
        """Legacy linear spring: bisect the stiffness so the fist's deepest point is stop_distance.

        LEGACY_ITERATIONS halvings of LEGACY_K_RANGE, each trial followed from this first touch
        to its deepest point.
        """
        lo, hi = LEGACY_K_RANGE
        k = math.sqrt(lo * hi)
        for _ in range(LEGACY_ITERATIONS):
            k = math.sqrt(lo * hi)
            c = self.clone()
            c.k = k
            c._guard = False            # a trial spring may be far stiffer than the one kept
            t_stop = min(self.t + LEGACY_WINDOW, self.t_end)
            while c.t < t_stop and not c.past_peak:
                c.step()
                if self.stop is not None and c.steps % STOP_CHECK_STEPS == 0 and self.stop():
                    raise SimulationStopped("stopped")
            if c.depth_max > self.stop_distance:
                lo = k
            else:
                hi = k
        self.k = k
        self.k_pending = False

    # ------------------------------------------------------------------ one step
    def step(self) -> None:
        m, d, dt, t = self.mj, self.d, self.dt, self.t
        if self.rk4:
            mujoco.mj_forward(m, d)
        else:
            mujoco.mj_step1(m, d)
        q = d.qpos[self.qadr].tolist()
        w = d.qvel[self.dadr].tolist()
        self._qvel0[:] = d.qvel
        jac = self._jac
        mujoco.mj_jacSite(m, d, jac, None, self.fist_site)
        fx, fy, fz = d.site_xpos[self.fist_site].tolist()
        vx, vy, vz = (jac @ d.qvel).tolist()
        self.ke = ke = float(d.energy[1])
        self.e_mech = float(d.energy[0]) + ke

        # target
        force = 0.0
        rate = 0.0
        depth = -math.inf
        if self.tgt_on:
            depth, rate = self._depth(fx, fy, fz, vx, vy, vz)
            if depth > 0.0:
                if not self.in_contact and not self.behind:
                    if self._fresh:
                        self.tgt_on = False
                        self.event(t, "target_overlap")
                        self.notes.append("The fist starts inside the target, so the target is ignored for this run.")
                    elif self.pc.on != "face":
                        self.behind = True          # came in from the side: pushed out again, and no hit
                    else:
                        if self.k_pending:
                            self._solve_spring()
                        self.in_contact = True
                        self.n_contacts += 1
                        if self.t_contact is not None:
                            # a later touch: the step check uses the mass the fist has now
                            meff = self.arm.effective_mass(d, self.n)
                            self._m_contact = float(meff) if math.isfinite(meff) and meff > 0.0 else 0.0
                        else:
                            self.t_contact = t
                            self.event(t, "contact")
                            speed = math.sqrt(vx * vx + vy * vy + vz * vz)
                            self.at_contact = {"t": t, "q": list(q), "w": list(w), "speed": speed, "speed_normal": rate,
                                               "meff": self.arm.effective_mass(d, self.n), "ke": ke,
                                               "fist": [fx, fy, fz]}
                            meff = self.at_contact["meff"]
                            self._m_contact = float(meff) if math.isfinite(meff) and meff > 0.0 else 0.0
            else:
                if self.in_contact:
                    self.in_contact = False
                    if self.t_separation is None:
                        self.t_separation = t
                        self.event(t, "separation")
                self.behind = False
        lost = 0.0                                  # W, what the target takes from the arm
        touching = self.tgt_on and (self.in_contact or self.behind or self._forearm_near())
        if touching:
            lost = self._push((fx, fy, fz), (vx, vy, vz))
        if not touching or not (self.pc.fist > 0.0 or self.pc.fore > 0.0):
            if self._xfrc_set:
                d.xfrc_applied[:] = 0.0
                self._xfrc_set = False
        if self.in_contact and self.tgt_on:
            force = self.pc.fist
            if depth > self.depth_max:
                self.depth_max = depth
                if self._guard and self._m_contact > 0.0:
                    stiff = self.k * self.n_exp * depth ** (self.n_exp - 1.0)
                    if dt * dt * stiff > CONTACT_STEP_LIMIT * self._m_contact:
                        self._too_stiff(t, depth, stiff)
            elif depth < self.depth_max - 1e-6:
                self.past_peak = True
        self.force = force
        self.depth = depth

        if d.ncon and not self._collided:
            self._collided = True
            con = d.contact[0]
            a = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1))
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2))
            self.event(t, "self_collision", detail=f"{a} against {b}")

        # controller and motors
        ctrl = self.ctrl
        cmds = ctrl.step(t, q, w, self.tw, self.in_contact)
        ce = ctrl.events
        if len(ce) > self._n_ctrl_events:
            for te, name in ce[self._n_ctrl_events:]:
                self._named_event(te, name)
            self._n_ctrl_events = len(ce)
        motors, outs, vm, tw = self.motors, self._outs, self.vm, self.tw
        for k in range(NJ):
            outs[k] = motors[k].step(cmds[k], q[k], w[k], vm[k], tw[k], dt)
        if self.cap > 0.0 and ctrl.t_brake is None:
            self._power_cap(cmds, q, w)
        if self.budget_on:
            cut = ctrl.budget_limited
            for k in range(NJ):
                if cut[k] and not outs[k].limited_by:
                    outs[k].limited_by = "budget"       # the controller's power budget cut this torque
        check = 0.0
        for k in range(NJ):
            o = outs[k]
            check += o.tau_joint + o.tau_em + o.p_elec + o.p_cu + o.p_gear
            if o.fault and not self._faulted[k]:
                self._fault(t, k, o.fault)
        if not math.isfinite(check):
            self._bad_motor(t)

        # mechanics
        d.qfrc_applied[self.dadr] = [o.tau_joint for o in outs]
        if self.rk4:
            mujoco.mj_step(m, d)
        else:
            mujoco.mj_step2(m, d)
        if d.time < t * 0.5 - 1e-12 or not math.isfinite(d.qacc[self.dadr[0]]):
            self._unstable(t)
        self.t = t + dt
        d.time = self.t

        # bus and heat
        ps = self._ps = self.power.step([o.p_elec for o in outs], dt)
        self.vm = ps.v_motor.tolist()
        for name in ps.events:
            self.event(t, name)
        p_cu = p_gear = p_drive = p_ret = p_motor = 0.0
        for k in range(NJ):
            o = outs[k]
            case = o.p_gear + o.p_drive
            self.tw[k], self.tc[k] = self.thermals[k].step(o.p_cu, case, dt)
            p_cu += o.p_cu
            p_gear += o.p_gear
            p_drive += o.p_drive
            p_motor += o.p_elec
            if o.p_elec < 0.0:
                p_ret -= o.p_elec
            self.e_heat_cu[k] += o.p_cu * dt
            self.e_heat_case[k] += case * dt
        self.rth.step(ps.p_clamp, dt)
        if self.rth.over_rating != self._res_over:
            self._res_over = self.rth.over_rating
            if self._res_over:
                self.event(t, "resistor_over_rating")
        self.e_supply += ps.p_supply * dt
        self.e_cu += p_cu * dt
        self.e_gear += p_gear * dt
        self.e_drive += p_drive * dt
        self.e_motor += p_motor * dt
        self.e_returned += p_ret * dt
        self.e_clamp += ps.p_clamp * dt
        self.e_wire += ps.p_wire * dt
        self.e_idle += ps.p_idle * dt
        self.e_delivered += float(ps.p_delivered.sum()) * dt
        self.e_target += lost * dt

        if self.rec is not None and self._since % self.rec_every == 0:
            self._record(t, q, w, force, depth, (vx, vy, vz), (fx, fy, fz))
        elif not math.isfinite(sum(q) + sum(w)):
            self._unstable(t)
        self.steps += 1
        self._since += 1
        self._fresh = False

    def _power_cap(self, cmds, q, w) -> None:
        """Legacy power cap: one factor on every motor torque so that shaft power + copper loss + the
        fixed loads fit inside supply.ideal_power_cap."""
        outs, motors, tw = self._outs, self.motors, self.tw
        shaft = sum(max(o.tau_em * w[k], 0.0) for k, o in enumerate(outs))
        fixed = sum(o.p_drive for o in outs) + self.idle_w
        if shaft + sum(o.p_cu for o in outs) + fixed <= self.cap:
            return
        room = self.cap - fixed
        lo, hi = 0.0, 1.0
        for _ in range(14):
            kk = 0.5 * (lo + hi)
            if shaft * kk + sum(motors[k].copper_loss(outs[k].tau_em * kk, tw[k]) for k in range(NJ)) > room:
                hi = kk
            else:
                lo = kk
        for k in range(NJ):
            outs[k] = motors[k].step(cmds[k], q[k], w[k], self.vm[k], tw[k], self.dt, scale=lo)

    def _fault(self, t: float, k: int, kind: str) -> None:
        self._faulted[k] = True
        self.event(t, "fault", joint=JOINTS[k], detail=kind)
        if kind == "undervoltage" and not self._uv_noted:
            self._uv_noted = True
            self.notes.append(
                f"The {JOINTS[k]} motor faulted on under-voltage at {t * 1000:.1f} ms: its supply pins fell below "
                f"{self.motors[k].v_under:g} V while the supply was held at its current limit. "
                + (f"The controller's power budget (control.power_budget_w = {float(self.p['control.power_budget_w']):g} W) "
                   f"was on and did not prevent it: it only scales feed-forward torques (simulated)."
                   if self.budget_on else
                   "Nothing shares the supply's power between the motors unless control.power_budget_w is set (simulated)."))

    def _too_stiff(self, t: float, depth: float, stiff: float) -> None:
        steps = 2.0 * math.pi / (self.dt * math.sqrt(stiff / self._m_contact))
        raise SimulationError(
            f"the target is too stiff for the step at t = {t * 1000:.2f} ms: target k = {self.k:g} gives "
            f"{stiff:.3g} N/m at {depth * 1000:.2f} mm depth against {self._m_contact:.2f} kg of fist, which "
            f"sim.dt = {self.dt:g} s follows with only {steps:.0f} steps per oscillation. Lower the target's k or sim.dt")

    def settle_bag(self) -> None:
        """Session only: hang the bag straight down and still. Its swing between punches is not simulated."""
        if not self.bag:
            return
        d = self.d
        d.qpos[self.bag_qadr:self.bag_qadr + 4] = (1.0, 0.0, 0.0, 0.0)
        d.qvel[self.bag_dadr:self.bag_dadr + 3] = 0.0
        if not self._bag_noted:
            self._bag_noted = True
            self.notes.append("Between punches the bag is put back hanging still. Its swing after a hit is "
                              "simulated only until the arm starts its rest.")

    def _bad_motor(self, t: float) -> None:
        for k, j in enumerate(JOINTS):
            o = self._outs[k]
            for name, v in (("tau_joint", o.tau_joint), ("tau_em", o.tau_em), ("p_elec", o.p_elec), ("p_cu", o.p_cu),
                            ("p_gear", o.p_gear)):
                if not math.isfinite(v):
                    raise SimulationError(f"channel j.{j}.{name} is not a finite number at t = {t * 1000:.2f} ms. "
                                          f"Check the motor.{j} and gearbox.{j} parameters and sim.dt = {self.dt:g} s")

    def _unstable(self, t: float) -> None:
        raise SimulationError(
            f"the simulation became unstable at t = {t * 1000:.2f} ms: channel j.pitch.a (joint acceleration) is not a "
            f"finite number. sim.dt = {self.dt:g} s is probably too large for the gains or inertias in use")

    # ------------------------------------------------------------------ recording
    def _record(self, t, q, w, force, depth, fv, fp) -> None:
        r, d, m = self.rec, self.d, self.mj
        i = r.n
        if i >= r.cap:
            r.grow()
        ps = self._ps
        row = [t, force, depth if force > 0.0 or self.in_contact else 0.0,
               ps.v_supply, ps.i_supply, ps.p_supply, SUPPLY_STATE_CODES[ps.supply_state], ps.overload_timer,
               ps.p_avg, ps.duty, ps.v_bus, ps.e_caps, 1.0 if ps.clamp_on else 0.0, ps.i_clamp, ps.p_clamp, self.rth.t,
               self.e_supply, self.ke, self.e_cu, self.e_gear, self.e_clamp, self.e_target, self.e_returned,
               *((self.pc.rub, self.pc.fore) if self._xfrc_set else (0.0, 0.0))]
        vm, ib = self.vm, ps.i_branch.tolist()
        motors = self.motors
        for k in range(NJ):
            o = self._outs[k]
            mot = motors[k]
            wk = w[k] if o.tau_em >= 0.0 else -w[k]
            lim = mot.available_torque(wk, vm[k], self.tw[k])
            if lim > mot.torque_limit:
                lim = mot.torque_limit
            row.extend((o.tau_demand, o.tau_em, o.tau_joint, lim, o.i_rms, o.p_elec, o.p_cu, o.p_gear,
                        self.tw[k], self.tc[k], vm[k], ib[k], LIMITED_CODES.get(o.limited_by, 0)))
        if not math.isfinite(sum(row) + sum(q) + sum(w)):
            self._bad_row(t, row, q, w)
        r.S[i] = row
        r.Q[i] = q
        r.W[i] = w
        r.A[i] = d.qacc[self.dadr]
        mujoco.mj_rnePostConstraint(m, d)
        r.CF[i] = d.cfrc_int[self.arm_bodies]
        r.COM[i] = d.subtree_com[self.root]
        if d.ncon:
            r.EXT[i] = touching(m, d, self.arm_bodies, r.COM[i])
        r.P[i, :, :3] = d.xpos[self.pose_ids]
        r.P[i, :, 3:] = d.xquat[self.pose_ids]
        mujoco.mj_fullM(m, d, r.M[i])
        r.JP[i] = self._jac
        r.V[i] = self._qvel0
        res = self._res6
        # XBODY: the acceleration of the body's own origin (its joint), in the body's frame. Plain
        # BODY would give it at the centre of mass, and channels() measures from the joint.
        body = mujoco.mjtObj.mjOBJ_XBODY
        for n, b in enumerate((self.upper, self.forearm)):
            mujoco.mj_objectAcceleration(m, d, body, b, res, 1)
            r.ACC[i, n] = res
            mujoco.mj_objectVelocity(m, d, body, b, res, 1)
            r.OM[i, n] = res[:3]
        mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_SITE, self.fist_site, res, 0)
        r.FA[i] = res[3:]
        r.FV[i] = fv
        r.FP[i] = fp
        r.n = i + 1

    def _bad_row(self, t, row, q, w) -> None:
        names = list(_S) + [f"j.{j}.{s}" for j in JOINTS for s in _SJ]
        for name, v in zip(names, row):
            if not math.isfinite(v):
                raise SimulationError(f"channel {name} is not a finite number at t = {t * 1000:.2f} ms. "
                                      f"Check the parameters it depends on and sim.dt = {self.dt:g} s")
        for label, vals in (("q", q), ("w", w)):
            for j, v in zip(JOINTS, vals):
                if not math.isfinite(v):
                    raise SimulationError(f"channel j.{j}.{label} is not a finite number at t = {t * 1000:.2f} ms. "
                                          f"sim.dt = {self.dt:g} s is probably too large")
        raise SimulationError(f"a recorded value is not a finite number at t = {t * 1000:.2f} ms")

    def record_rest_row(self, q, outs) -> None:
        """One row while the arm rests between punches: the mechanics are frozen, heat and bus move on."""
        self._outs = outs
        w = [0.0] * NJ
        fp = self.d.site_xpos[self.fist_site].tolist()
        self._qvel0[:] = 0.0
        self._record(self.t, q, w, 0.0, 0.0, (0.0, 0.0, 0.0), fp)

    # ------------------------------------------------------------------ results
    def channels(self) -> tuple[np.ndarray, dict, np.ndarray]:
        """Time, every channel in the table (float32) and the body poses, from the raw record."""
        r, p, n = self.rec, self.p, self.rec.n
        S = r.S[:n]
        col = {name: S[:, i] for i, name in enumerate(_S)}
        ch: dict[str, np.ndarray] = {}
        t = col["t"].copy()

        # rotation matrices of the four arm bodies from the recorded quaternions
        quat = r.P[:n, 1:1 + NJ, 3:].astype(np.float64)
        qw, qx, qy, qz = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
        R = np.empty((n, NJ, 3, 3))
        R[..., 0, 0] = 1 - 2 * (qy * qy + qz * qz); R[..., 0, 1] = 2 * (qx * qy - qz * qw); R[..., 0, 2] = 2 * (qx * qz + qy * qw)
        R[..., 1, 0] = 2 * (qx * qy + qz * qw); R[..., 1, 1] = 1 - 2 * (qx * qx + qz * qz); R[..., 1, 2] = 2 * (qy * qz - qx * qw)
        R[..., 2, 0] = 2 * (qx * qz - qy * qw); R[..., 2, 1] = 2 * (qy * qz + qx * qw); R[..., 2, 2] = 1 - 2 * (qx * qx + qy * qy)
        xpos = np.empty((n, NJ, 3))
        xpos[:] = r.P[:n, 1:1 + NJ, :3]
        torque_w, force_w = r.CF[:n, :, :3], r.CF[:n, :, 3:]
        moment_w = torque_w + np.cross(r.COM[:n, None, :] - xpos, force_w)     # about each joint centre
        f_loc = np.einsum("nbji,nbj->nbi", R, force_w)                        # parent on child, child frame
        m_loc = np.einsum("nbji,nbj->nbi", R, moment_w)

        rotor = [p[f"motor.{j}.rotor_inertia"] for j in JOINTS]
        for k, j in enumerate(JOINTS):
            base = _NS + k * _NSJ
            sj = {name: S[:, base + i] for i, name in enumerate(_SJ)}
            axis = np.array(JOINT_AXES[j])
            f_ax = f_loc[:, k] @ axis
            m_ax = m_loc[:, k] @ axis
            ch[f"j.{j}.q"] = r.Q[:n, k]
            ch[f"j.{j}.w"] = r.W[:n, k]
            ch[f"j.{j}.a"] = r.A[:n, k]
            for name in ("tau_cmd", "tau_em", "tau_joint", "tau_limit"):
                ch[f"j.{j}.{name}"] = sj[name]
            ch[f"j.{j}.tau_gear"] = sj["tau_joint"] - rotor[k] * r.A[:n, k]
            for name in ("i", "p_elec", "p_cu", "p_gear", "t_winding", "t_case"):
                ch[f"j.{j}.{name}"] = sj[name]
            ch[f"j.{j}.f_radial"] = np.linalg.norm(f_loc[:, k] - f_ax[:, None] * axis, axis=1)
            ch[f"j.{j}.f_axial"] = f_ax
            ch[f"j.{j}.m_overturn"] = np.linalg.norm(m_loc[:, k] - m_ax[:, None] * axis, axis=1)
            for name in ("v", "i_branch", "limited"):
                ch[f"j.{j}.{name}"] = sj[name]

        # fist
        ch["fist.x"], ch["fist.y"], ch["fist.z"] = r.FP[:n, 0], r.FP[:n, 1], r.FP[:n, 2]
        speed = np.linalg.norm(r.FV[:n], axis=1)
        ch["fist.speed"] = speed
        ch["fist.accel"] = np.linalg.norm(r.FA[:n] + self._gravity, axis=1)
        dadr = self.dadr
        Maa = r.M[:n][:, dadr][:, :, dadr]
        Ja = r.JP[:n][:, :, dadr]
        if self.kind != "none":
            direction = np.broadcast_to(self.n, (n, 3))
        else:
            direction = np.zeros((n, 3))
            moving = speed > 1e-6
            direction[moving] = r.FV[:n][moving] / speed[moving, None]
            if n:
                idx = np.where(moving, np.arange(n), -1)
                np.maximum.accumulate(idx, out=idx)
                first = int(np.argmax(moving)) if moving.any() else -1
                filled = np.where(idx >= 0, idx, first)
                direction = direction[filled] if first >= 0 else np.tile([0.0, 1.0, 0.0], (n, 1))
        v = np.einsum("nij,ni->nj", Ja, direction)
        mobility = np.einsum("ni,ni->n", v, np.linalg.solve(Maa, v[..., None])[..., 0]) if n else np.zeros(0)
        with np.errstate(divide="ignore"):
            ch["fist.meff"] = np.where(mobility > 1.0 / MEFF_CAP, 1.0 / np.maximum(mobility, 1e-300), MEFF_CAP)
        wa = r.V[:n][:, dadr]
        ch["fist.ke"] = 0.5 * np.einsum("ni,nij,nj->n", wa, Maa, wa)

        # structure (physics/loads.py)
        L = Sections(p).evaluate(f_loc, m_loc, force_w, moment_w, xpos[:, 0], r.ACC[:n], r.OM[:n], r.EXT[:n])
        for j in JOINTS:
            ch[f"j.{j}.m_flange"] = L[f"flange.{j}"]
        for bar in ("upper", "fore"):
            ch[f"limb.{bar}.m_bend"], ch[f"limb.{bar}.stress"], ch[f"limb.{bar}.twist"] = L[f"bend.{bar}"], L[f"corner.{bar}"], L[f"twist.{bar}"]
        ch["mount.f"], ch["mount.m"], ch["mount.m_post"] = np.linalg.norm(force_w[:, 0], axis=1), L["mount"], L["grip"]
        ch["post_base.m"], ch["post_base.twist"] = L["foot"], L["turn"]

        # target, supply, bus, clamp, energy
        ch["target.force"] = col["force"]
        ch["target.friction"], ch["target.forearm"] = col["rub"], col["fore"]
        ch["target.depth"] = col["depth"]
        if self.bag:
            bw = np.clip(np.abs(r.P[:n, -1, 3].astype(np.float64)), 0.0, 1.0)
            ch["target.bag_angle"] = 2.0 * np.arccos(bw)
        else:
            ch["target.bag_angle"] = np.zeros(n)
        for name, key in (("supply.v", "sup_v"), ("supply.i", "sup_i"), ("supply.p", "sup_p"), ("supply.state", "sup_state"),
                          ("supply.overload_timer", "sup_timer"), ("supply.p_avg", "sup_avg"), ("supply.duty", "sup_duty"),
                          ("bus.v", "bus_v"), ("bus.e_caps", "e_caps"), ("clamp.on", "clamp_on"), ("clamp.i", "clamp_i"),
                          ("clamp.p", "clamp_p"), ("clamp.t_resistor", "t_res"), ("energy.supply", "e_supply"),
                          ("energy.kinetic", "ke"), ("energy.heat_cu", "e_cu"), ("energy.heat_gear", "e_gear"),
                          ("energy.clamp", "e_clamp"), ("energy.target", "e_target"), ("energy.returned", "e_returned")):
            ch[name] = col[key]

        out = {}
        for name in channel_names():
            a = np.asarray(ch[name], dtype=np.float64)
            if not np.all(np.isfinite(a)):
                bad = int(np.argmax(~np.isfinite(a)))
                raise SimulationError(f"channel {name} is not a finite number at t = {t[bad] * 1000:.2f} ms")
            out[name] = a.astype(np.float32)
        return t, out, r.P[:n].copy()

    def energy_balance(self) -> dict:
        """Where the supply's energy went, J, and what is left unexplained."""
        d_caps = self.power.e_caps() - self.e_caps0
        d_mech = self.e_mech - self.e_mech0
        mech_out = self.e_motor - self.e_cu - self.e_drive - self.e_gear          # work done on the joints
        electrical = self.e_supply - (d_caps + self.e_wire + self.e_idle + self.e_clamp + self.e_delivered)
        mechanical = mech_out - (d_mech + self.e_target)
        through = (abs(self.e_supply) + self.e_returned + abs(d_mech) + abs(self.e_target) + self.e_cu + self.e_gear)
        residual = electrical + mechanical + (self.e_delivered - self.e_motor)
        return {"supply": self.e_supply, "capacitors": d_caps, "wiring": self.e_wire, "idle": self.e_idle,
                "clamp": self.e_clamp, "copper": self.e_cu, "drive": self.e_drive, "gearbox": self.e_gear,
                "arm_and_bag": d_mech, "target": self.e_target, "returned": self.e_returned,
                "not_delivered": self.e_motor - self.e_delivered,
                "residual": residual, "error": abs(residual) / max(through, 1e-6)}

    def meta(self, kind: str) -> dict:
        tgt = self.target.to_json()
        tgt["preset"] = self.target_in.name
        if self.kind == "legacy_spring" and not self.k_pending:
            tgt["k"] = self.k
        return {
            "id": None, "simulated": True, "kind": kind,
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "params": self.p.to_dict(), "changed": self.p.changed(),
            "program": self.program.to_json(), "target": tgt,
            "dt": self.dt, "fist_radius": self.fist_r,
            "bodies": ["base", *ARM_BODIES] + (["bag"] if self.bag else []),
            "joints": list(JOINTS),
            "versions": {"kinetica": __version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
                         "python": platform.python_version()},
        }


# ====================================================================== summaries
def _first_index(t: np.ndarray, when: float | None) -> int | None:
    if when is None or len(t) == 0:
        return None
    return int(min(np.searchsorted(t, when - 1e-12), len(t) - 1))


def _punch_summary(sim: _Sim, t: np.ndarray, ch: dict, events: list[dict], i0: int = 0, i1: int | None = None,
                   ctrl: Controller | None = None) -> dict:
    """Result of one punch from rows i0 to i1 of the record."""
    ctrl = ctrl or sim.ctrl
    sl = slice(i0, i1)
    tt = t[sl]
    force = ch["target.force"][sl].astype(np.float64)
    depth = ch["target.depth"][sl]
    speed = ch["fist.speed"][sl]
    ac = sim.at_contact
    contact = ac is not None
    out: dict = {"simulated": True, "contact": bool(contact)}
    dt = sim.dt
    t_first = ctrl.t_first_motion
    out["t_first_motion"] = t_first
    out["fist_speed_peak"] = float(speed.max()) if len(speed) else 0.0
    if contact:
        tc = ac["t"]
        ts = sim.t_separation
        # The hit lasts from contact to separation. A braked arm can come to rest still pressing
        # on the pad: the hit then ends when the arm has stopped, so the impulse and the contact
        # time do not grow with the length of the run. Only a punch that never stops (a
        # drive-through pressing on) is counted to the end of its record.
        if ts is not None:
            end, ended = ts, "separation"
        elif ctrl.t_stopped is not None and ctrl.t_stopped > tc:
            end, ended = ctrl.t_stopped, "stopped"
        else:
            end, ended = (float(tt[-1]) + dt if len(tt) else tc), "end_of_run"
        first = (tt >= tc - 1e-12) & (tt < end - 1e-12)
        out.update({
            "fist_speed": ac["speed"], "fist_speed_normal": ac["speed_normal"],
            "t_contact": tc, "time_to_land": tc - (t_first or 0.0),
            "peak_force": float(force.max()) if len(force) else 0.0,
            "depth": float(depth.max()) if len(depth) else 0.0,
            "impulse": float(force[first].sum() * dt), "contact_time": end - tc,
            "separated": ts is not None, "impulse_until": ended,
            "effective_mass": ac["meff"] if math.isfinite(ac["meff"]) else MEFF_CAP,
            "ke_at_contact": ac["ke"],
            "q_contact": list(ac["q"]), "w_contact": list(ac["w"]), "fist_at_contact": list(ac["fist"]),
        })
        if sim.kind == "legacy_spring":
            out["peak_force_legacy"] = out["peak_force"] * LEGACY_FACTOR
            out["spring_k"] = sim.k
    else:
        out.update({"fist_speed": out["fist_speed_peak"], "fist_speed_normal": None, "t_contact": None,
                    "time_to_land": None, "peak_force": 0.0, "depth": 0.0, "impulse": 0.0, "contact_time": 0.0,
                    "separated": False, "impulse_until": None, "effective_mass": None, "ke_at_contact": None, "q_contact": None,
                    "w_contact": None, "fist_at_contact": None})

    # how far each joint ran on past the contact angle (or past where braking began on a miss)
    ref_t = ac["t"] if contact else ctrl.t_brake
    overrun = {}
    k_ref = _first_index(tt, ref_t)
    for j in JOINTS:
        if k_ref is None:
            overrun[j] = None
            continue
        q = ch[f"j.{j}.q"][sl].astype(np.float64)
        w_ref = float(ch[f"j.{j}.w"][sl][k_ref])
        dq = q[k_ref:] - q[k_ref]
        if abs(w_ref) > 1e-3:
            overrun[j] = float(max(np.max(dq * math.copysign(1.0, w_ref)), 0.0) * 180.0 / math.pi)
        else:
            overrun[j] = float(np.max(np.abs(dq)) * 180.0 / math.pi)
    out["overrun_deg"] = overrun
    out["overrun_from"] = "contact" if contact else ("brake_start" if ctrl.t_brake is not None else None)
    out["t_brake"] = ctrl.t_brake
    out["t_stopped"] = ctrl.t_stopped
    out["stop_time"] = (ctrl.t_stopped - ctrl.t_brake) if (ctrl.t_stopped is not None and ctrl.t_brake is not None) else None
    out["tau_gear_peak"] = {j: float(np.max(np.abs(ch[f"j.{j}.tau_gear"][sl]))) if len(tt) else 0.0 for j in JOINTS}
    out["stress_peak"] = float(max(ch["limb.upper.stress"][sl].max(), ch["limb.fore.stress"][sl].max())) if len(tt) else 0.0
    out["p_supply_peak"] = float(ch["supply.p"][sl].max()) if len(tt) else 0.0
    out["v_bus_min"] = float(ch["bus.v"][sl].min()) if len(tt) else 0.0
    out["v_bus_max"] = float(ch["bus.v"][sl].max()) if len(tt) else 0.0
    out["t_winding_max"] = {j: float(ch[f"j.{j}.t_winding"][sl].max()) if len(tt) else 0.0 for j in JOINTS}
    out["push_force"] = push_at(sim.arm, ac["q"], -sim.n) if contact else None
    return out


def _finish_events(sim: _Sim, t: np.ndarray, ch: dict) -> list[dict]:
    """Add the peak force marker and put the events in time order."""
    events = list(sim.events)
    force = ch["target.force"]
    if len(force) and float(force.max()) > 0.0:
        events.append({"t": float(t[int(np.argmax(force))]), "type": "peak_force",
                       "detail": f"{float(force.max()):.0f} N"})
    events.sort(key=lambda e: e["t"])
    return events


def _count(events: list[dict]) -> dict:
    out: dict[str, int] = {}
    for e in events:
        out[e["type"]] = out.get(e["type"], 0) + 1
    return out


def _whole_run(sim: _Sim, t: np.ndarray, ch: dict, events: list[dict]) -> dict:
    bal = sim.energy_balance()
    if bal["error"] > ENERGY_NOTE_LIMIT:
        sim.notes.append(f"The energy balance is off by {bal['error'] * 100:.1f}%, so this run is not reliable. "
                         f"sim.dt = {sim.dt:g} s is probably too large for it.")
    return {
        "e_supply": sim.e_supply, "e_clamp": sim.e_clamp, "e_returned": sim.e_returned, "e_target": sim.e_target,
        "heat": {j: sim.e_heat_cu[k] + sim.e_heat_case[k] for k, j in enumerate(JOINTS)},
        "heat_cu": {j: sim.e_heat_cu[k] for k, j in enumerate(JOINTS)},
        "t_winding_end": {j: sim.tw[k] for k, j in enumerate(JOINTS)},
        "t_case_end": {j: sim.tc[k] for k, j in enumerate(JOINTS)},
        "t_resistor_max": float(ch["clamp.t_resistor"].max()) if len(t) else sim.rth.t,
        "supply_state_end": sim._ps.supply_state if sim._ps is not None else "ok",
        "faults": {JOINTS[k]: sim.motors[k].fault for k in range(NJ) if sim.motors[k].fault},
        "events": _count(events),
        "energy": bal, "energy_balance_error": bal["error"],
        "duration": float(sim.t), "rows": int(len(t)), "steps": int(sim.steps), "dt": sim.dt,
        "notes": list(sim.notes),
    }


# ====================================================================== running
def _drive(sim: _Sim, n_steps_max: int, done: Callable[[], bool] | None, progress, stop, p0: float, p1: float) -> None:
    """Step until done() is true or n_steps_max more steps have run, reporting progress from p0 to p1."""
    start = sim.steps
    every = max(n_steps_max // 50, 1)
    step = sim.step
    while sim.steps - start < n_steps_max:
        step()
        k = sim.steps - start
        if k % STOP_CHECK_STEPS == 0 and stop is not None and stop():
            raise SimulationStopped("stopped")
        if progress is not None and k % every == 0:
            progress(p0 + (p1 - p0) * k / n_steps_max)
        if done is not None and done():
            break


def _punch_done(sim: _Sim, settle: float, until: str = "stop") -> Callable[[], bool]:
    ctrl = sim.ctrl
    has_end = sim.program.end_pose is not None

    def done() -> bool:
        if until == "separation" and sim.t_separation is not None:
            return True
        ts = ctrl.t_stopped
        if ts is None:
            return False
        if has_end:
            return ctrl.t_move_done is not None and sim.t >= ctrl.t_move_done + settle
        return sim.t >= ts + settle
    return done


def run_punch(p: Params, program: PunchProgram, target: TargetSpec | None, *, progress=None, stop=None,
              thermal_start: dict | None = None, place_target: bool = True, _until: str = "stop") -> Run:
    """Simulate one punch and return it as a Run (not saved: call run.save(root)).

    The run ends at the smaller of sim.t_max and the program's t_max, or control.stop_settle_time
    after the arm has stopped following a brake. target None means no target. progress is called
    with a fraction from 0 to 1. stop is called often: when it returns True the run ends with
    SimulationStopped and nothing is returned. thermal_start sets start temperatures in degC:
    {"winding": x or [4], "case": x or [4], "resistor": x}.

    place_target True moves the target to where the program expects it (its target_pose); False
    uses the target where it is, as the app's one global target is used.

    Raises ValueError for a bad parameter, program or target (naming it) and SimulationError
    if a value stops being a finite number.
    """
    sim = _Sim(p, program, target, thermal_start=thermal_start, place=place_target)
    sim.stop = stop
    if stop is not None and stop():
        raise SimulationStopped("stopped")
    n_max = int(math.ceil(sim.t_end / sim.dt - 1e-9))
    _drive(sim, n_max, _punch_done(sim, float(sim.p["control.stop_settle_time"]), _until), progress, stop, 0.0, 1.0)
    t, ch, poses = sim.channels()
    events = _finish_events(sim, t, ch)
    summary = _punch_summary(sim, t, ch, events)
    summary.update(_whole_run(sim, t, ch, events))
    if progress is not None:
        progress(1.0)
    return Run(id=f"unsaved-{uuid.uuid4().hex[:8]}", meta=sim.meta("punch"), t=t, channels=ch, poses=poses,
               events=events, summary=summary)


def run_session(p: Params, program: PunchProgram, target: TargetSpec | None, *, count: int, rest_s: float,
                progress=None, stop=None, thermal_start: dict | None = None, place_target: bool = True) -> Run:
    """Repeat a punch count times with rest_s seconds between a stop and the next start.

    After each punch the arm is moved back to the start pose at control.return_speed and held
    there. That move is simulated at the full step but recorded at 20 Hz. For what is left of
    the rest the arm is taken as still: each motor holds its gravity torque, and the bus, the
    supply trackers and the temperatures advance in steps of up to 0.05 s, recorded at 20 Hz.
    Each punch itself is recorded at every step. Faults and a latched supply carry over from
    one punch to the next, as they would on the bench.

    The arm is never placed on the start pose by hand. If it does not get back within 4 s
    (a faulted motor, a latched supply), or the controller has dropped to Hold on temperature,
    the session ends there: summary["count_done"] punches of summary["count"], with the reason
    in summary["ended_early"], the notes and a session_ended event. A heavy bag is put back
    hanging still before each rest and each punch, so every punch meets the same target.
    """
    count = int(count)
    rest_s = float(rest_s)
    if count < 1:
        raise ValueError("count must be at least 1 punch")
    if not (math.isfinite(rest_s) and rest_s >= 0.0):
        raise ValueError("rest_s must be 0 s or more")
    sim = _Sim(p, program, target, thermal_start=thermal_start, place=place_target)
    sim.stop = stop
    if stop is not None and stop():
        raise SimulationStopped("stopped")
    dt = sim.dt
    settle = float(sim.p["control.stop_settle_time"])
    n_punch = int(math.ceil(sim.t_end / dt - 1e-9))
    n_return = int(math.ceil(RETURN_TIMEOUT / dt))
    thin = max(int(round(REST_STEP / dt)), 1)
    start_pose = [float(v) for v in program.start_pose]
    marks = []          # per punch: rows, controller and contact record
    ended_early = None
    for n in range(count):
        f0, f1 = n / count, (n + 1) / count
        t0 = sim.t
        if n:
            _reset_for_next_punch(sim, t0)
        row0 = sim.rec.n
        sim.event(t0, "punch_start", detail=str(n + 1))
        sim.rec_every, sim._since = 1, 0
        ctrl = sim.ctrl
        done = _punch_done(sim, settle)
        _drive(sim, n_punch, done, progress, stop, f0, f0 + 0.5 * (f1 - f0))
        marks.append({"row0": row0, "row1": sim.rec.n, "ctrl": ctrl, "at_contact": sim.at_contact,
                      "t_separation": sim.t_separation, "t0": t0, "t1": sim.t, "e_supply": sim.e_supply,
                      "tw": list(sim.tw), "tc": list(sim.tc)})
        last = n == count - 1
        if last and rest_s == 0.0:
            break
        t_stop = sim.t
        qadr, dadr = sim.qadr, sim.dadr

        def back() -> bool:
            if ctrl.t_move_done is None:
                return False
            q = sim.d.qpos[qadr]
            return bool(np.max(np.abs(q - start_pose)) < RETURN_TOLERANCE and np.max(np.abs(sim.d.qvel[dadr])) < 0.05)

        if ctrl.hold_mode:
            # Hold on temperature is latched: the controller takes no more moves, so the arm
            # stays where it is and no further punch is thrown.
            why = f"the controller dropped to Hold at {sim.p['control.t_hold']:g} degC during punch {n + 1}"
        else:
            # back to the start pose
            sim.event(t_stop, "return_start", detail=str(n + 1))
            ctrl.go_to(start_pose, sim.t - _ctrl_time_offset(sim, ctrl))
            sim.rec_every, sim._since = thin, 0
            _drive(sim, n_return, back, None, stop, 0.0, 0.0)
            why = None
            if not back():
                faults = [JOINTS[k] for k in range(NJ) if sim._faulted[k]]
                why = (f"after punch {n + 1} the arm was not back at the start pose within {RETURN_TIMEOUT:g} s"
                       + (f" (motor fault: {', '.join(faults)})" if faults else "")
                       + (" (supply latched off)" if sim.power.latched else ""))
        # rest
        left = rest_s - (sim.t - t_stop)
        if left > 0.0:
            _rest(sim, left, stop)
        if progress is not None:
            progress(f1)
        if why is not None:
            if not last:
                ended_early = why
                sim.event(sim.t, "session_ended", detail=why)
                sim.notes.append(f"The session ended after {n + 1} of {count} punches: {why}. "
                                 f"The arm is never moved to the start pose by hand.")
                break
            sim.notes.append(why[0].upper() + why[1:] + ".")
    t, ch, poses = sim.channels()
    events = _finish_events(sim, t, ch)
    punches = []
    for n, mk in enumerate(marks):
        sim.at_contact, sim.t_separation = mk["at_contact"], mk["t_separation"]
        s = _punch_summary(sim, t, ch, events, mk["row0"], mk["row1"], mk["ctrl"])
        s.update({"n": n + 1, "t_start": mk["t0"], "t_end": mk["t1"],
                  "t_winding_end": {j: mk["tw"][k] for k, j in enumerate(JOINTS)},
                  "t_case_end": {j: mk["tc"][k] for k, j in enumerate(JOINTS)}})
        punches.append(s)
    hits = [s for s in punches if s["contact"]]
    best = max(hits, key=lambda s: s["peak_force"]) if hits else punches[0]
    summary = dict(best)
    summary.pop("n", None)
    summary.update(_whole_run(sim, t, ch, events))
    summary.update({
        "kind": "session", "count": count, "count_done": len(punches), "ended_early": ended_early,
        "rest_s": rest_s, "hits": len(hits), "punches": punches,
        "p_supply_peak": float(ch["supply.p"].max()), "v_bus_min": float(ch["bus.v"].min()),
        "v_bus_max": float(ch["bus.v"].max()),
        "p_supply_average": sim.e_supply / sim.t if sim.t > 0 else 0.0,
        "t_winding_max": {j: float(ch[f"j.{j}.t_winding"].max()) for j in JOINTS},
        "tau_gear_peak": {j: float(np.max(np.abs(ch[f"j.{j}.tau_gear"]))) for j in JOINTS},
        "stress_peak": float(max(ch["limb.upper.stress"].max(), ch["limb.fore.stress"].max())),
    })
    if progress is not None:
        progress(1.0)
    meta = sim.meta("session")
    meta["session"] = {"count": count, "rest_s": rest_s}
    return Run(id=f"unsaved-{uuid.uuid4().hex[:8]}", meta=meta, t=t, channels=ch, poses=poses, events=events,
               summary=summary)


def _ctrl_time_offset(sim: _Sim, ctrl: Controller) -> float:
    """Controllers in a session count time from the start of their own punch."""
    return getattr(ctrl, "_t0", 0.0)


class _ShiftedController:
    """A Controller that sees time from the start of its own punch and reports events in run time."""

    def __init__(self, ctrl: Controller, t0: float):
        self._c = ctrl
        self._t0 = t0
        self.events: list[tuple[float, str]] = []
        self._n = 0

    def step(self, t, q, w, temps, contact):
        c = self._c
        cmds = c.step(t - self._t0, q, w, temps, contact)
        if len(c.events) > self._n:
            self.events.extend((te + self._t0, name) for te, name in c.events[self._n:])
            self._n = len(c.events)
        return cmds

    def go_to(self, pose, t):
        self._c.go_to(pose, t)

    def _abs(self, v):
        return None if v is None else v + self._t0

    hold_mode = property(lambda self: self._c.hold_mode)
    t_first_motion = property(lambda self: self._abs(self._c.t_first_motion))
    t_brake = property(lambda self: self._abs(self._c.t_brake))
    t_stopped = property(lambda self: self._abs(self._c.t_stopped))
    t_move_done = property(lambda self: self._abs(self._c.t_move_done))
    phase = property(lambda self: self._c.phase)
    budget_limited = property(lambda self: self._c.budget_limited)
    budget_scale = property(lambda self: self._c.budget_scale)
    moving = property(lambda self: self._c.moving)


def _reset_for_next_punch(sim: _Sim, t0: float) -> None:
    """Start the next punch of a session: a fresh controller, the bag hanging still.

    This is only reached with the arm within RETURN_TOLERANCE of the start pose and still, so
    putting it exactly on the pose moves it by under 0.6 deg.
    """
    sim.d.xfrc_applied[:] = 0.0
    sim.d.qfrc_applied[:] = 0.0
    sim.settle_bag()
    sim.arm.set_pose(sim.d, sim.program.start_pose)
    sim.d.time = sim.t
    e_now = float(sim.d.energy[0] + sim.d.energy[1])
    sim.e_mech0 += e_now - sim.e_mech       # the small jump onto the exact start pose is not lost energy
    sim.e_mech = e_now
    sim._fresh = True
    sim.ctrl = _ShiftedController(Controller(sim.p, sim.program, sim._loads), t0)
    sim._n_ctrl_events = 0
    sim.in_contact = sim.behind = False
    sim.pc.on = None
    sim.t_contact = sim.t_separation = sim.at_contact = None
    sim.depth_max = 0.0
    sim.past_peak = False
    sim._xfrc_set = False
    sim._collided = False
    sim.tgt_on = sim.kind != "none" and not any(e["type"] == "target_overlap" for e in sim.events)


def _rest(sim: _Sim, duration: float, stop) -> None:
    """The arm is still at its pose. Motors hold gravity, the bus and the heat advance in large steps."""
    arm, d = sim.arm, sim.d
    sim.settle_bag()
    q = arm.q(d).tolist()
    d.qvel[:] = 0.0
    mujoco.mj_forward(sim.mj, d)
    hold = arm.gravity_torque(d).tolist()
    d.xfrc_applied[:] = 0.0
    d.qfrc_applied[:] = 0.0
    d.qfrc_applied[sim.dadr] = hold
    mujoco.mj_forward(sim.mj, d)
    # the arm is set still for the rest: whatever motion was left is not counted as lost energy
    e_now = float(d.energy[0] + d.energy[1])
    sim.e_mech0 += e_now - sim.e_mech
    sim.e_mech = e_now
    sim.ke = 0.0
    n = max(int(math.ceil(duration / REST_STEP - 1e-9)), 1)
    h = duration / n
    for i in range(n):
        if stop is not None and stop():
            raise SimulationStopped("stopped")
        t = sim.t
        outs = []
        for k in range(NJ):
            cmd = MotorCommand(q_des=q[k], tau_ff=hold[k])
            o = sim.motors[k].step(cmd, q[k], 0.0, sim.vm[k], sim.tw[k], h)
            outs.append(o)
            if o.fault and not sim._faulted[k]:
                sim._fault(t, k, o.fault)
        ps = sim._ps = sim.power.step([o.p_elec for o in outs], h)
        sim.vm = ps.v_motor.tolist()
        for name in ps.events:
            sim.event(t, name)
        for k, o in enumerate(outs):
            case = o.p_gear + o.p_drive
            sim.tw[k], sim.tc[k] = sim.thermals[k].step(o.p_cu, case, h)
            sim.e_heat_cu[k] += o.p_cu * h
            sim.e_heat_case[k] += case * h
            sim.e_cu += o.p_cu * h
            sim.e_gear += o.p_gear * h
            sim.e_drive += o.p_drive * h
            sim.e_motor += o.p_elec * h
        sim.rth.step(ps.p_clamp, h)
        if sim.rth.over_rating != sim._res_over:
            sim._res_over = sim.rth.over_rating
            if sim._res_over:
                sim.event(t, "resistor_over_rating")
        sim.e_supply += ps.p_supply * h
        sim.e_clamp += ps.p_clamp * h
        sim.e_wire += ps.p_wire * h
        sim.e_idle += ps.p_idle * h
        sim.e_delivered += float(ps.p_delivered.sum()) * h
        sim.record_rest_row(q, outs)
        sim.t = t + h
        d.time = sim.t


# ====================================================================== static pose
PUSH_DIRECTIONS = {"fwd": (0.0, 1.0, 0.0), "up": (0.0, 0.0, 1.0), "down": (0.0, 0.0, -1.0),
                   "side": (1.0, 0.0, 0.0), "side_in": (-1.0, 0.0, 0.0)}


def push_along(grav: Sequence[float], jac: np.ndarray, direction: Sequence[float],
               limits: Sequence[float]) -> tuple[float | None, str | None]:
    """Largest static force (N) the fist can press with along direction, and the joint that sets it.

    Each joint's torque is gravity + J^T F and must stay within its limit.
    (None, None) when no joint resists that direction.
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    jt = jac.T @ d
    best, which = math.inf, None
    for k in range(NJ):
        if abs(jt[k]) < 1e-6:
            continue
        f = max((limits[k] - grav[k]) / jt[k], (-limits[k] - grav[k]) / jt[k])
        if f < best:
            best, which = f, JOINTS[k]
    return (None, None) if which is None else (float(best), which)


def push_limits(p: Params) -> dict:
    """Torques the push force is worked out at: "peak" (each motor's peak torque, held to the
    joint's working limit, limits.<joint>.torque) and "rated" (its rated torque, held the same way)."""
    out = {"peak": [], "rated": []}
    for j in JOINTS:
        mot = Motor(p, j)
        cap = float(p[f"limits.{j}.torque"])
        out["peak"].append(min(mot.torque_peak, cap))
        out["rated"].append(min(mot.torque_rated, cap))
    return out


def push_at(arm, q: Sequence[float], direction: Sequence[float], limits: dict | None = None) -> dict:
    """Static push force at pose q (rad) along direction: at the peak and at the rated torques.

    {"peak", "rated" (N, None if no joint resists), "peak_limited_by", "rated_limited_by",
    "direction" (unit), "q"}. arm is a built ArmModel; its other bodies (a bag) are left where
    they hang.
    """
    limits = limits or push_limits(arm.params)
    d = mujoco.MjData(arm.mj)
    arm.set_pose(d, q)
    grav = arm.gravity_torque(d)
    jac = arm.fist_jacobian(d)
    n = np.asarray(direction, dtype=float)
    n = n / np.linalg.norm(n)
    out = {"simulated": True, "direction": [float(v) for v in n], "q": [float(v) for v in q]}
    for level in ("peak", "rated"):
        out[level], out[f"{level}_limited_by"] = push_along(grav, jac, n, limits[level])
    return out


def static_pose(p: Params, q: Sequence[float]) -> dict:
    """What the arm can do standing still at joint angles q (rad): pitch, abduction, rotation, elbow.

    gravity_torque   N.m each motor must give to hold the pose
    hold_current     A rms per phase for that torque
    hold_heat        W of copper loss for that torque, winding at ambient
    push             for forward, up, down and sideways (side is outward, +x): the largest force
                     the fist can press with before a joint reaches its torque, with every motor
                     at its peak torque ("peak") and at its rated torque ("rated"), and the joint
                     that sets it: torque = gravity + J^T F
    fist             fist centre, m
    effective_mass   kg the fist presents along forward, up and sideways
    collisions       pairs of shapes that touch in this pose
    in_range         whether each joint is inside its software range
    """
    q = [float(v) for v in q]
    if len(q) != NJ or not all(math.isfinite(v) for v in q):
        raise ValueError("a pose is 4 finite joint angles: pitch, abduction, rotation, elbow")
    arm = build_model(p)
    m, d = arm.mj, arm.new_data()
    arm.set_pose(d, q)
    grav = arm.gravity_torque(d)
    jac = arm.fist_jacobian(d)
    motors = [Motor(p, j) for j in JOINTS]
    t_amb = p["environment.t_ambient"]
    limits = {"peak": [mot.torque_peak for mot in motors], "rated": [mot.torque_rated for mot in motors]}
    push = {}
    for name, direction in PUSH_DIRECTIONS.items():
        entry = {}
        for level, lim in limits.items():
            entry[level], entry[f"{level}_limited_by"] = push_along(grav, jac, direction, lim)
        push[name] = entry
    collisions = []
    for i in range(d.ncon):
        con = d.contact[i]
        a = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1))
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2))
        if [a, b] not in collisions:
            collisions.append([a, b])
    meff = {}
    for name in ("fwd", "up", "side"):
        v = arm.effective_mass(d, np.array(PUSH_DIRECTIONS[name]))
        meff[name] = float(v) if math.isfinite(v) else None
    return {
        "simulated": True,
        "q": q,
        "gravity_torque": {j: float(grav[k]) for k, j in enumerate(JOINTS)},
        "hold_current": {j: float(motors[k].current_for_torque(grav[k])) for k, j in enumerate(JOINTS)},
        "hold_heat": {j: float(motors[k].copper_loss(grav[k], t_amb)) for k, j in enumerate(JOINTS)},
        "hold_within_rated": {j: bool(abs(grav[k]) <= motors[k].torque_rated) for k, j in enumerate(JOINTS)},
        "push": push,
        "push_torques": {"peak": {j: limits["peak"][k] for k, j in enumerate(JOINTS)},
                         "rated": {j: limits["rated"][k] for k, j in enumerate(JOINTS)}},
        "fist": [float(v) for v in arm.fist_pos(d)],
        "effective_mass": meff,
        "collisions": collisions,
        "in_range": {j: bool(p[f"limits.{j}.q_min"] - 1e-9 <= q[k] <= p[f"limits.{j}.q_max"] + 1e-9) for k, j in enumerate(JOINTS)},
        "body_poses": arm.body_poses(d).tolist(),
    }


# ====================================================================== timing search
OBJECTIVES = {"peak_force": "peak_force", "impulse": "impulse", "fist_speed": "fist_speed"}


def _set_field(program: PunchProgram, phase: str, field: str, value: float) -> None:
    """Set one number in a phase: a start field ("delay", "t", "value") or "<joint>.<field>" of an action."""
    try:
        ph = program.phase(phase)
    except KeyError:
        raise ValueError(f"timing search: the program has no phase '{phase}'") from None
    if "." in field:
        joint, name = field.split(".", 1)
        if joint not in ph.actions or name not in ("value", "kp", "kd"):
            raise ValueError(f"timing search: phase '{phase}' has no action field '{field}'")
        setattr(ph.actions[joint], name, float(value))
        return

    def put(s: dict) -> bool:
        if field in s and field != "type":
            s[field] = float(value)
            return True
        return any(put(sub) for sub in s.get("of", ())) if s.get("type") == "any" else False

    if not put(ph.start):
        raise ValueError(f"timing search: the start of phase '{phase}' has no field '{field}'")


def timing_search(p: Params, program: PunchProgram, target: TargetSpec | None, vary: list[dict], objective: str, *,
                  progress=None, stop=None, place_target: bool = True) -> dict:
    """Try every combination of up to two varied values and keep the best by the objective.

    vary: [{"phase": name, "field": f, "values": [...]}]. field is a field of the phase's start
    condition ("delay", "t" or "value") or "<joint>.value" for a joint's action in that phase.
    objective: "peak_force", "impulse" or "fist_speed" (at contact). A combination that does not
    land scores nothing. Each trial runs until the fist leaves the target.

    Returns {"objective", "vary", "results": [{"values", "score", "contact", ...}], "best": that
    entry or None, "program": the best program as JSON or None}.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}")
    if not isinstance(vary, (list, tuple)) or not 1 <= len(vary) <= 2:
        raise ValueError("timing search varies one or two values")
    axes = []
    for v in vary:
        if not isinstance(v, dict) or set(v) != {"phase", "field", "values"}:
            raise ValueError("each varied value needs 'phase', 'field' and 'values'")
        values = [float(x) for x in v["values"]]
        if not values or not all(math.isfinite(x) for x in values):
            raise ValueError(f"timing search: '{v['phase']}.{v['field']}' needs at least one finite value")
        _set_field(program.copy(), v["phase"], v["field"], values[0])      # fail early on a bad name
        axes.append(values)
    combos = list(itertools.product(*axes))
    results = []
    best = None
    best_program = None
    for n, combo in enumerate(combos):
        if stop is not None and stop():
            raise SimulationStopped("stopped")
        trial = program.copy()
        for v, value in zip(vary, combo):
            _set_field(trial, v["phase"], v["field"], value)
        entry = {"values": list(combo), "score": None, "contact": False, "error": None}
        problems = trial.validate(p)
        if problems:
            entry["error"] = "; ".join(problems)
        else:
            sub = None if progress is None else (lambda f, n=n: progress((n + f) / len(combos)))
            try:
                run = run_punch(p, trial, target, progress=sub, stop=stop, place_target=place_target, _until="separation")
            except SimulationError as e:
                entry["error"] = str(e)
            else:
                s = run.summary
                entry.update({"contact": s["contact"], "peak_force": s["peak_force"], "impulse": s["impulse"],
                              "fist_speed": s["fist_speed"] if s["contact"] else None,
                              "time_to_land": s["time_to_land"], "depth": s["depth"]})
                if s["contact"]:
                    entry["score"] = float(s[OBJECTIVES[objective]])
                    if best is None or entry["score"] > best["score"]:
                        best, best_program = entry, trial
        results.append(entry)
        if progress is not None:
            progress((n + 1) / len(combos))
    return {"simulated": True, "objective": objective,
            "vary": [{"phase": v["phase"], "field": v["field"], "values": [float(x) for x in v["values"]]} for v in vary],
            "results": results, "best": best,
            "program": best_program.to_json() if best_program is not None else None}
