"""Spec for the fused Unitree Go2 + ARX5 (X5) robot ("go2_arx5"). Pure python.

Sources:
- LeggedManip_Lab go2_arx5 USD inspection: arm mount pose and PD gains.
- arx5-sdk ``X5.urdf``: arm joint limits (the X5A URDF only has +-10 rad placeholders).
- ARX's official ``X5A.urdf`` (github.com/ARXroboticsX/ARX_Model, ``X5/X5A``): link masses, the two prismatic
  finger joints (``joint7``/``joint8``) and the geometry the TCP offset is derived from.
- LeggedManip_Lab MuJoCo model ctrlrange: arm effort limits.

Decision: the fused robot keeps the stock Isaac Lab Go2 body
(``UNITREE_GO2_CFG``, root body ``base``) so legs-only baselines stay
comparable. The repo's ROS xacro Go2 is NOT used as the physics body.

Arm role: legs-only RL policy + IK-driven arm, so the arm
uses simple implicit PD actuators. The gripper is two independent prismatic
fingers (no mimic joint) driven by their own implicit PD actuator group; the
whole robot is 20 DoF: 12 legs + joint1..6 + joint7, joint8.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from os import environ
from pathlib import Path

from common.cerberus_description.embodiment import EmbodimentCfg, compose_embodiments

GO2_ROOT_BODY = "base"
GO2_LEG_JOINTS: tuple[str, ...] = tuple(
    f"{leg}_{part}_joint"
    for leg in ("FL", "FR", "RL", "RR")
    for part in ("hip", "thigh", "calf")
)

ARX5_ARM_JOINTS: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 7))
# X5A gripper: two independent prismatic fingers, mirrored axes, no <mimic> tag in the URDF.
GRIPPER_JOINT_NAMES: tuple[str, ...] = ("joint7", "joint8")
GRIPPER_OPEN_M = 0.044  # per finger
GRIPPER_CLOSED_M = 0.0  # per finger
ARX5_FINGER_LINKS: tuple[str, ...] = ("link7", "link8")
ARX5_BODY_NAMES: tuple[str, ...] = (
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    *ARX5_FINGER_LINKS,
    "eef_link",
)
# Tool-centre-point body: a fixed child of link6 added by the URDF patch (X5A has none).
TCP_BODY_NAME = "eef_link"
ARX5_EEF_BODY = TCP_BODY_NAME

# Arm joint limits taken from the SDK X5.urdf. X5A.urdf only has +-10 rad placeholders for joint1..6, which
# the URDF patch replaces with these.
ARX5_JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = {
    "joint1": (-10.0, 10.0),
    "joint2": (0.0, 3.14),
    "joint3": (0.0, 3.14),
    "joint4": (-1.57079632679, 1.57079632679),
    "joint5": (-1.67, 1.67),
    "joint6": (-1.57, 1.57),
}
# PROVISIONAL: the SDK X5.urdf has 10 rad/s on two joints and a 1000 placeholder on the rest; one conservative
# value for all six, replacing the X5A 1000 placeholder. Not from the ARX datasheet.
ARX5_JOINT_VELOCITY_LIMIT_RAD_S = 10.0


@dataclass(frozen=True)
class FingerSpec:
    """One prismatic gripper finger (X5A.urdf joint7 / joint8)."""

    link: str
    lower_m: float
    upper_m: float
    axis: tuple[float, float, float]
    mass_kg: float
    # PROVISIONAL: X5A.urdf has effort 100 / velocity 1000 placeholders; effort follows the gripper actuator
    # effort (50 N), velocity is a guess. Check against the ARX datasheet before relying on grip force.
    effort_n: float = 50.0
    velocity_m_s: float = 1.0


# joint7 slides along +y, joint8 along -y, so q=0 is closed (fingers touching at y=0 in the link6 frame) and
# q=0.044 is open for both.
ARX5_FINGER_SPECS: dict[str, FingerSpec] = {
    "joint7": FingerSpec("link7", 0.0, 0.044, (0.0, 1.0, 0.0), 0.0648),
    "joint8": FingerSpec("link8", 0.0, 0.044, (0.0, -1.0, 0.0), 0.0648),
}

# X5A.urdf link masses (kg); eef_link is massless there and excluded. Total with fingers: 3.454 kg
# (the fingers use 0.064798 kg each in the URDF, rounded to 0.0648 in ARX5_FINGER_SPECS).
ARX5_LINK_MASSES_KG: dict[str, float] = {
    "base_link": 0.43995,
    "link1": 0.066982,
    "link2": 1.0795,
    "link3": 0.54534,
    "link4": 0.11714,
    "link5": 0.63488,
    "link6": 0.44089,
    "link7": 0.064798,
    "link8": 0.064798,
}
# The old SDK X5.urdf (gripper baked into link6; no finger joints), kept for the X5 variant only.
ARX5_SDK_X5_LINK_MASSES_KG: dict[str, float] = {
    "base_link": 0.428,
    "link1": 0.064,
    "link2": 1.165,
    "link3": 0.546,
    "link4": 0.080971,
    "link5": 0.655,
    "link6": 0.581,
}

# Fingertip midpoint in the link6 frame (metres), derived from X5A geometry. Derivation (recomputed by
# test_go2_arx5_spec.py::test_tcp_offset_matches_x5a_geometry):
#   - joint7/joint8 origins in X5A.urdf, expressed in link6: (0.08657, +0.024896, -0.0002436) and
#     (0.08657, -0.0249, -0.00024366), no rotation, finger joints at q=0 (closed);
#   - the fingertip pad of each finger is the part of its binary STL (link7.STL / link8.STL, in metres, in the
#     finger link frame) with x >= x_max - 0.015 (x_max = 0.071, so x in [0.056, 0.071], 47 vertices);
#   - TCP = midpoint of the two pad bounding-box centres, each shifted by its joint origin:
#       pad centres in link6: (0.150185, +0.001498, -0.00003) and (0.150185, -0.001502, -0.00003)
#       midpoint: (0.150185, -0.000002, -0.00003) -> rounded to 0.1 mm: (0.1502, 0.0, 0.0).
# The pads touch at y=0 when closed, so the TCP is on the grasp centre line, ~7.1 cm past the link6 mesh end.
GO2_ARX5_TCP_OFFSET_XYZ: tuple[float, float, float] = (0.1502, 0.0, 0.0)
# Constants the derivation test recomputes from (kept here so the number and its inputs live together).
ARX5_FINGER_JOINT_ORIGINS_LINK6: dict[str, tuple[float, float, float]] = {
    "joint7": (0.08657, 0.024896, -0.0002436),
    "joint8": (0.08657, -0.0249, -0.00024366),
}
# Collision boxes derived from the X5A STL collision meshes (third_party/arx-model/X5/X5A/meshes)
# in the TCP (eef_link) frame: TCP is link6 translated by GO2_ARX5_TCP_OFFSET_XYZ. Finger boxes
# are at q=0; joint7 slides +y and joint8 -y by their prismatic joint value (GRIPPER_OPEN_M open).
# Link5 is transformed to link6 at joint6=0 via the URDF joint6 origin/rpy (x -0.02895, y/z flipped).
# Each entry is (center_xyz_m, half_extents_xyz_m). Source bounds:
# link6 x[0,0.084] y[-0.087,0.087] z[-0.030,0.0303]; link7 x[-0.0186,0.071] y[-0.0764,0.0125]
# z[-0.0303,0.0307] (split at x=0.015); link8 mirror; link5 x[-0.031,0.032] y[-0.0309,0.031]
# z[0.002,0.1151].
ARX5_GRIPPER_BOXES_TCP_M: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    # link6 split along x into mesh slices so the wide bracket does not widen the front face.
    "palm_rear": ((-0.1402, 0.0, 0.0), (0.009, 0.0285, 0.0285)),
    "palm_neck": ((-0.0962, 0.0, 0.0), (0.001, 0.022901, 0.02625)),
    "palm_shoulder": ((-0.0922, 0.0, 0.000152), (0.001, 0.028793, 0.030152)),
    "palm_bracket": ((-0.081561, 0.0, 0.000152), (0.007361, 0.087, 0.030152)),
    "palm_bridge": ((-0.072615, -0.000002, 0.0), (0.001415, 0.085, 0.0095)),
    "palm_mount": ((-0.0682, 0.0, 0.0), (0.002, 0.005, 0.0125)),
    # link7 (joint7) split at mesh x slices; q=0 frame, slides +y with joint7.
    "left_base_wide": ((-0.07543, -0.007057, 0.0), (0.0068, 0.044405, 0.0305)),
    "left_base_mid": ((-0.058454, 0.022898, 0.0), (0.008376, 0.01445, 0.0305)),
    "left_tip": ((-0.02013, 0.011287, -0.001125), (0.0275, 0.011289, 0.016625)),
    # link8 (joint8) mirrored; slides -y with joint8.
    "right_base_wide": ((-0.07543, 0.007054, 0.0), (0.0068, 0.044417, 0.0305)),
    "right_base_mid": ((-0.058454, -0.022902, 0.0), (0.008376, 0.01445, 0.0305)),
    "right_tip": ((-0.02013, -0.011291, -0.001125), (0.0275, 0.011289, 0.016625)),
    "link5": ((-0.17865, -0.000046, 0.02795), (0.03145, 0.030952, 0.05655)),
}
ARX5_FINGER_PAD_DEPTH_M = 0.015

# Stowed arm (same as LeggedManip_Lab's default; note joint2/joint3 lower limit is 0.0) with the gripper open.
ARX5_STOWED_JOINT_POS: dict[str, float] = {
    **{j: 0.0 for j in ARX5_ARM_JOINTS},
    **{j: GRIPPER_OPEN_M for j in GRIPPER_JOINT_NAMES},
}


@dataclass(frozen=True)
class ArmActuatorGains:
    stiffness: float
    damping: float
    armature: float
    effort_limit: float


# Stiffness/damping from LeggedManip_Lab. Effort limits (N*m) are taken from
# LeggedManip_Lab's MuJoCo ctrlrange; the ARX datasheet was NOT verified.
ARX5_ACTUATOR_GAINS: dict[str, ArmActuatorGains] = {
    "joint1": ArmActuatorGains(50.0, 3.0, 0.01, 20.0),
    "joint2": ArmActuatorGains(50.0, 2.0, 0.01, 20.0),
    "joint3": ArmActuatorGains(80.0, 3.0, 0.01, 20.0),
    "joint4": ArmActuatorGains(30.0, 3.0, 0.01, 7.0),
    "joint5": ArmActuatorGains(30.0, 2.5, 0.01, 5.0),
    "joint6": ArmActuatorGains(20.0, 1.0, 0.01, 5.0),
}


@dataclass(frozen=True)
class ArmGravityCompensationCfg:
    """Robot-config switch and parameters for the arm gravity feed-forward."""

    arm_gravity_compensation: str = "on"  # "off" or "on"; policy-driven arms never get it
    torque_share_max: float = 0.8  # feed-forward cap as a share of each arm joint's effort limit
    gravity_m_s2: float = 9.81


ARM_GRAVITY_COMPENSATION = ArmGravityCompensationCfg()

DIRECT_ARM_DRIVERS: tuple[str, ...] = ("replay", "random")


def arm_gravity_compensation_enabled(cfg: ArmGravityCompensationCfg | None = None) -> bool:
    """True when the robot-config arm gravity-compensation switch is on."""
    active = ARM_GRAVITY_COMPENSATION if cfg is None else cfg
    if active.arm_gravity_compensation not in ("off", "on"):
        raise ValueError(
            "arm_gravity_compensation must be 'off' or 'on', got "
            f"{active.arm_gravity_compensation!r}"
        )
    if not 0.0 < float(active.torque_share_max) <= 1.0:
        raise ValueError(f"torque_share_max must be in (0, 1], got {active.torque_share_max!r}")
    return active.arm_gravity_compensation == "on"


def arm_gravity_compensation_active(
    body_config: Mapping[str, object] | str,
    cfg: ArmGravityCompensationCfg | None = None,
) -> bool:
    """Switch on AND arm joint targets commanded directly; never for arm_driver='policy'.

    ``body_config`` is a training/body config mapping (reads ``switches.arm_driver``) or the
    driver name itself. Direct drivers are ``replay`` (precise controller) and ``random``
    (separate body).
    """
    if not arm_gravity_compensation_enabled(cfg):
        return False
    if isinstance(body_config, str):
        arm_driver = body_config
    elif isinstance(body_config, Mapping):
        switches = body_config.get("switches") or {}
        if not isinstance(switches, Mapping):
            raise TypeError("body_config['switches'] must be a mapping")
        arm_driver = str(switches.get("arm_driver", "policy"))
    else:
        raise TypeError(f"body_config must be a mapping or arm_driver name, got {type(body_config).__name__}")
    if arm_driver == "policy":
        return False
    if arm_driver not in DIRECT_ARM_DRIVERS:
        raise ValueError(f"unknown arm_driver {arm_driver!r}")
    return True


def policy_arm_gravity_compensation(
    task_cfg: Mapping[str, object], cfg: ArmGravityCompensationCfg | None = None
) -> bool:
    """True when a policy-driven task config opts into the arm gravity help."""
    if not arm_gravity_compensation_enabled(cfg):
        return False
    switches = task_cfg.get("switches") or {}
    if not isinstance(switches, Mapping):
        raise TypeError("task_cfg['switches'] must be a mapping")
    if switches.get("arm_driver", "policy") != "policy":
        return False
    value = switches.get("arm_gravity_compensation", False)
    if not isinstance(value, bool):
        raise TypeError("switches.arm_gravity_compensation must be a boolean")
    return value


@dataclass(frozen=True)
class GripperActuatorGains:
    stiffness: float  # N/m
    damping: float  # N*s/m
    effort_limit: float  # N


# PROVISIONAL: untuned starting values (stiffness ~1e3 N/m, damping ~1e2 N*s/m, 50 N), not from a datasheet.
# Tune on a pod once the gripper test phase of spawn_hold_go2_arx5.py gives real settling data.
GRIPPER_ACTUATOR_GAINS = GripperActuatorGains(
    stiffness=1.0e3, damping=1.0e2, effort_limit=50.0
)

# Arm base_link origin in the Go2 `base` frame. Decision: 0.07 m. With z=0 the arm base sits fully inside the Go2
# body shell; LeggedManip_Lab uses 0.07 (USD) and 0.06 (MuJoCo). The real mounting-plate thickness was not checked
# in hardware docs.
GO2_ARX5_MOUNT_XYZ: tuple[float, float, float] = (0.0, 0.0, 0.07)
GO2_ARX5_MOUNT_RPY_DEG: tuple[float, float, float] = (0.0, 0.0, 0.0)

# Prim paths in the fused USD, relative to the robot default prim (`/go2_arx5`, i.e. under `{ENV_REGEX_NS}/Robot/`
# once spawned). The USD is produced by `UrdfConverter` from the kinematic chain of the merged URDF (one prim per
# link, nested along the chain); verified by the convert script's conformance check and by the offline test
# `test_go2_arx5_spec.py::test_default_fused_usd_structure`.
GO2_ARX5_BASE_PRIM_REL_PATH = "Geometry/base"
# The URDF patch puts `eef_link` 0.145 m out from link6, but the X5A pads sit closer in. Measured with
# `common/cerberus_description/usd_checks.grasp_geometry` on data/assets/go2_arx5/go2_arx5.usd (2026-12-02):
# the TCP prim is 0.0636 m in +X from the mid-point between the two pad bodies, so a grasp commanded at `eef_link`
# puts the pads 6.4 cm BEHIND the object and they close on air. This offset moves both the commanded frame (IK
# body_offset) and the observed frame (the ee_frame transformer) onto the pad mid-point, so the controller, the
# recorder and Mimic all share one grasp point.
# MEASURED: the TCP prim is 0.0636 m beyond the pad mid-point at the default pose (usd_checks.grasp_geometry).
# APPLIED AS ZERO until the frame convention is verified: applying it to the IK body_offset while the ee_frame
# observation did not shift the same way left the controller 6.1 cm short of every target (2026-12-02, box run:
# descend_pick stalls at eef_z 0.3853 with the object at 0.3240, exactly the offset's magnitude). The number stays
# here as the calibration constant for the next attempt; the *collider* fix is what this session can test cleanly.
TCP_TO_PAD_MID_OFFSET_XYZ_M: tuple[float, float, float] = (0.0, 0.0, 0.0)
TCP_TO_PAD_MID_TOLERANCE_M = 0.008
"""How close the offset must be to the measured value before it counts as the same point (metres)."""

GO2_ARX5_TCP_PRIM_REL_PATH = (
    "Geometry/base/base_link/link1/link2/link3/link4/link5/link6/eef_link"
)

GO2_ARX5_USD_ENV = "CERBERUS_GO2_ARX5_USD"


def default_fused_usd_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "data"
        / "assets"
        / "go2_arx5"
        / "go2_arx5.usd"
    )


def fused_usd_path() -> Path:
    override = environ.get(GO2_ARX5_USD_ENV)
    return Path(override) if override else default_fused_usd_path()


# Name of the effort-limit field on ImplicitActuatorCfg, by Isaac Lab line: `effort_limit_sim` (2.3.2) and
# `joint_effort_limit` (3.0 line). Detected from the dataclass fields, never from a version string.
ACTUATOR_EFFORT_LIMIT_FIELDS: tuple[str, ...] = (
    "effort_limit_sim",
    "joint_effort_limit",
)
# Name of the solver/soft velocity-limit field on ImplicitActuatorCfg: Lab 3.0 uses
# `joint_velocity_limit` (Lab's Franka cabinet override sets it); older lines use `velocity_limit_sim`.
ACTUATOR_VELOCITY_LIMIT_FIELDS: tuple[str, ...] = (
    "joint_velocity_limit",
    "velocity_limit_sim",
)


def implicit_actuator_kwargs(
    cfg_cls: type,
    joint_names_expr: Sequence[str],
    stiffness: float,
    damping: float,
    effort_limit: float,
    armature: float | None = None,
) -> dict:
    """Constructor kwargs for an ImplicitActuatorCfg-like dataclass on either Isaac Lab line.

    Picks the effort-limit field name that `dataclasses.fields(cfg_cls)` offers (first match in
    ACTUATOR_EFFORT_LIMIT_FIELDS); `armature` is only passed when given and the class has it.
    Raises TypeError if `cfg_cls` is not a dataclass and ValueError if no effort-limit field exists.
    """
    if not is_dataclass(cfg_cls):
        raise TypeError(f"{cfg_cls!r} is not a dataclass; cannot inspect its fields")
    names = {f.name for f in fields(cfg_cls)}
    effort_field = next((n for n in ACTUATOR_EFFORT_LIMIT_FIELDS if n in names), None)
    if effort_field is None:
        raise ValueError(
            f"{cfg_cls.__name__} has none of the effort-limit fields {list(ACTUATOR_EFFORT_LIMIT_FIELDS)}"
        )
    kwargs = {
        "joint_names_expr": list(joint_names_expr),
        "stiffness": stiffness,
        "damping": damping,
        effort_field: effort_limit,
    }
    if armature is not None and "armature" in names:
        kwargs["armature"] = armature
    return kwargs


def with_actuator_velocity_limit(actuator_cfg: object, velocity_limit: float):
    """Copy an actuator cfg with its joint/soft velocity limit set (no mutation of shared cfgs).

    Lab 3.0's Franka cabinet task sets ``joint_velocity_limit = 0.3``; for implicit actuators Lab
    3.0's actuator kernel publishes that value into ``soft_joint_vel_limits`` (which feeds Lab's
    ``joint_vel_limits`` reward). On the 2.3 line the field is named ``velocity_limit_sim``.
    """
    from dataclasses import fields, is_dataclass, replace

    if not is_dataclass(actuator_cfg):
        raise TypeError(f"{actuator_cfg!r} is not a dataclass")
    if (
        isinstance(velocity_limit, bool)
        or not isinstance(velocity_limit, (int, float))
        or not math.isfinite(float(velocity_limit))
        or float(velocity_limit) <= 0.0
    ):
        raise ValueError(
            f"velocity limit must be a finite number > 0, got {velocity_limit!r}"
        )
    names = {f.name for f in fields(actuator_cfg)}
    field = next((n for n in ACTUATOR_VELOCITY_LIMIT_FIELDS if n in names), None)
    if field is None:
        raise ValueError(
            f"{type(actuator_cfg).__name__} has none of the velocity-limit fields "
            f"{list(ACTUATOR_VELOCITY_LIMIT_FIELDS)}"
        )
    changes = {field: float(velocity_limit)}
    replace_method = getattr(actuator_cfg, "replace", None)
    if callable(replace_method):
        return replace_method(**changes)
    return replace(actuator_cfg, **changes)


GO2_ARX5_ARTICULATION_ENTRY_POINT = (
    "common.cerberus_description.go2_arx5_cfg:GO2_ARX5_CFG"
)

GO2_EMBODIMENT = EmbodimentCfg(
    "go2", "isaaclab_assets.robots.unitree:UNITREE_GO2_CFG", {"legs": GO2_LEG_JOINTS}
)
# The arm is only ever spawned fused, hence the fused entry point.
ARX5_EMBODIMENT = EmbodimentCfg(
    "arx5",
    GO2_ARX5_ARTICULATION_ENTRY_POINT,
    {"arm": ARX5_ARM_JOINTS, "gripper": GRIPPER_JOINT_NAMES},
)
GO2_ARX5_EMBODIMENT = compose_embodiments(
    "go2_arx5", GO2_EMBODIMENT, ARX5_EMBODIMENT, GO2_ARX5_ARTICULATION_ENTRY_POINT
)
