"""The recorded channels: name, unit, label and group. The app builds its channel browser from this.

Names are fixed here so the simulation, the server and the window agree. Units are SI,
angles in rad. Every value is simulated.
"""

from __future__ import annotations

from .params import JOINTS

GROUPS = [
    ("joint", "Joints"),
    ("fist", "Fist"),
    ("structure", "Structure"),
    ("target", "Pad"),
    ("supply", "Supply"),
    ("bus", "Bus"),
    ("clamp", "Regen clamp"),
    ("energy", "Energy"),
]

# name, unit, label (the joint name is put in front for joint channels)
_JOINT = [
    ("q", "rad", "angle"),
    ("w", "rad/s", "speed"),
    ("a", "rad/s^2", "acceleration"),
    ("tau_cmd", "N.m", "torque asked for"),
    ("tau_em", "N.m", "motor torque at the output"),
    ("tau_joint", "N.m", "torque on the joint after gearbox losses"),
    ("tau_limit", "N.m", "torque available at this speed and voltage"),
    ("tau_gear", "N.m", "torque through the gearbox"),
    ("i", "A", "phase current, rms"),
    ("p_elec", "W", "electrical power from the bus"),
    ("p_cu", "W", "copper loss"),
    ("p_gear", "W", "gearbox loss"),
    ("t_winding", "degC", "winding temperature"),
    ("t_case", "degC", "case temperature"),
    ("f_radial", "N", "bearing radial load"),
    ("f_axial", "N", "bearing axial load"),
    ("m_overturn", "N.m", "bearing overturning moment"),
    ("m_flange", "N.m", "bending at the output flange"),
    ("v", "V", "voltage at the motor"),
    ("i_branch", "A", "branch current"),
    ("limited", "", "limit in force (0 none, 1 torque, 2 current, 3 voltage, 4 fault, 5 legacy power cap, 6 power budget, 7 speed, 8 supply, 9 heat, 10 range)"),
]

LIMITED_CODES = {"": 0, "torque": 1, "current": 2, "voltage": 3, "fault": 4, "power": 5, "budget": 6,
                 "speed": 7, "supply": 8, "heat": 9, "range": 10}
SUPPLY_STATE_CODES = {"ok": 0, "current_limit": 1, "latched_off": 2}

_OTHER = [
    ("fist.x", "m", "Fist position x (right)", "fist"),
    ("fist.y", "m", "Fist position y (forward)", "fist"),
    ("fist.z", "m", "Fist position z (up)", "fist"),
    ("fist.speed", "m/s", "Fist speed", "fist"),
    ("fist.accel", "m/s^2", "Fist acceleration", "fist"),
    ("fist.meff", "kg", "Effective mass at the fist", "fist"),
    ("fist.ke", "J", "Kinetic energy of the arm", "fist"),
    ("limb.upper.m_bend", "N.m", "Upper arm bending moment", "structure"),
    ("limb.upper.stress", "Pa", "Upper arm corner stress", "structure"),
    ("limb.upper.twist", "N.m", "Upper arm twist", "structure"),
    ("limb.fore.m_bend", "N.m", "Forearm bending moment", "structure"),
    ("limb.fore.stress", "Pa", "Forearm corner stress", "structure"),
    ("limb.fore.twist", "N.m", "Forearm twist", "structure"),
    ("mount.f", "N", "Shoulder mount force", "structure"),
    ("mount.m", "N.m", "Shoulder mount bending", "structure"),
    ("mount.m_post", "N.m", "Moment on the post at the shoulder", "structure"),
    ("post_base.m", "N.m", "Post base bending moment", "structure"),
    ("post_base.twist", "N.m", "Post twist", "structure"),
    ("target.force", "N", "Force of the fist on the pad", "target"),
    ("target.friction", "N", "Friction between fist and pad", "target"),
    ("target.forearm", "N", "Force of forearm and elbow on the pad", "target"),
    ("target.depth", "m", "Depth in pad", "target"),
    ("target.bag_angle", "rad", "Bag swing angle", "target"),
    ("supply.v", "V", "Supply output voltage", "supply"),
    ("supply.i", "A", "Supply current", "supply"),
    ("supply.p", "W", "Supply power", "supply"),
    ("supply.state", "", "Supply state (0 ok, 1 current limit, 2 latched off)", "supply"),
    ("supply.overload_timer", "s", "Supply overload timer", "supply"),
    ("supply.p_avg", "W", "Supply average power", "supply"),
    ("supply.duty", "", "Share of time above rated current", "supply"),
    ("bus.v", "V", "Bus voltage at the bars", "bus"),
    ("bus.e_caps", "J", "Energy in the capacitors", "bus"),
    ("clamp.on", "", "Clamp conducting (0 or 1)", "clamp"),
    ("clamp.i", "A", "Clamp resistor current", "clamp"),
    ("clamp.p", "W", "Clamp resistor power", "clamp"),
    ("clamp.t_resistor", "degC", "Clamp resistor temperature", "clamp"),
    ("energy.supply", "J", "Energy from the supply", "energy"),
    ("energy.kinetic", "J", "Kinetic energy", "energy"),
    ("energy.heat_cu", "J", "Heat in the windings", "energy"),
    ("energy.heat_gear", "J", "Heat in the gearboxes", "energy"),
    ("energy.clamp", "J", "Energy burnt in the clamp resistor", "energy"),
    ("energy.target", "J", "Energy absorbed by the target", "energy"),
    ("energy.returned", "J", "Energy returned to the bus by the motors", "energy"),
]


def _build() -> list[dict]:
    out = []
    for j in JOINTS:
        for short, unit, label in _JOINT:
            out.append({"name": f"j.{j}.{short}", "unit": unit, "label": f"{j.capitalize()} {label}", "group": "joint", "joint": j})
    for name, unit, label, group in _OTHER:
        out.append({"name": name, "unit": unit, "label": label, "group": group, "joint": None})
    return out


CHANNELS: list[dict] = _build()
_BY_NAME = {c["name"]: c for c in CHANNELS}


def channel_names() -> list[str]:
    return [c["name"] for c in CHANNELS]


def channel(name: str) -> dict:
    """The table row for a channel. Raises KeyError naming it if unknown."""
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(f"unknown channel {name!r}") from None


def unit(name: str) -> str:
    return channel(name)["unit"]


def joint_channel(joint: str, short: str) -> str:
    return f"j.{joint}.{short}"
