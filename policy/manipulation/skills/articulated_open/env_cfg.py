"""Isaac Lab ManagerBasedRLEnv config for Go2 + ARX5 opening a drawer/door (articulated_open).

Pure helpers at the top are CPU-testable; the env cfg classes require Isaac Lab.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import MISSING
from pathlib import Path
from typing import Any

import yaml

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_FINGER_JOINT_ORIGINS_LINK6,
    GO2_ARX5_TCP_OFFSET_XYZ,
    with_actuator_velocity_limit,
)
from common.cerberus_description.sensors.arm_camera_config import (
    FIXED_GLOBAL_CAMERA_PRIM_PATH,
    WRIST_CAMERA_PRIM_PATH,
    look_at_quat_xyzw,
    wrist_camera_mount,
)
from policy.interfaces.structured_arm_rollpitch import StructuredArmRollPitch
from policy.manipulation.skills.articulated_open.rewards import (
    APPROACH_THRESHOLD_M,
    GRASP_THRESHOLD_M,
    GRIPPER_OFFSET_M,
    HANDLE_DISTANCE_M,
    SUCCESS_THRESHOLD_M,
)
from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
    load_teacher_config,
)
from policy.manipulation.skills.articulated_open.success import (
    articulated_open_success,
    load_strict_success,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
ARM_AWARE_V2_CONFIG = (
    REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml"
)
TARGET_JOINT_BY_TASK = {"drawer": "drawer_top_joint", "door": "door_left_joint"}
DEFAULT_ACCEPT_VERDICTS = ("openable_by_drive", "openable_by_contact")
CABINET_USD_ENV = "CERBERUS_CABINET_USD"
_USD_FILE_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")

# Lab `Isaac-Open-Drawer-Franka` (data/ref/IsaacLab-v3.0.0 core/cabinet) reward weights.
# Grep-verified against cabinet_env_cfg.py (base RewardsCfg) + franka joint_pos_env_cfg.py overrides.
LAB_REWARD_WEIGHTS: dict[str, float] = {
    "approach_ee_handle": 2.0,
    "align_ee_handle": 0.5,
    "approach_gripper_handle": 5.0,
    "align_grasp_around_handle": 0.125,
    "grasp_handle": 0.5,
    "open_drawer_bonus": 7.5,
    "multi_stage_open_drawer": 1.0,
    "action_rate_l2": -0.05,
    "joint_vel": -5.0,
    "joint_pos_limits": -10.0,
    "joint_vel_limits": -100.0,
}
# Lab Franka cabinet override (`joint_pos_env_cfg.py:107`): soft joint-position limits at 0.9 of range.
# Lab 3.0's ArticulationCfg default is 1.0, so without this `joint_pos_limits` sees the hard range only.
LAB_SOFT_JOINT_POS_LIMIT_FACTOR = 0.90
# Lab Franka cabinet override (`joint_pos_env_cfg.py:112`): arm actuator joint_velocity_limit = 0.3 rad/s.
LAB_ARM_JOINT_VELOCITY_LIMIT_RAD_S = 0.3
# ARX5 eef/link6 -> Lab EE frame convention: EE x = -ARX5 y (finger travel), EE y = -ARX5 z, EE z = ARX5 x
# (approach). Verified by the pure rotation check in tests/test_lab_recipe_switches.py (UNTESTED IN SIMULATOR).
EE_FRAME_ROT_XYZW = (-0.5, 0.5, -0.5, 0.5)
# Finger pad bodies relative to the link7/link8 URDF prim origins: pads sit on the grasp centre line
# (TCP) when closed at q=0 (INFERRED from go2_arx5_spec origins + TCP offset; pads move with the joint).
FINGER_FRAME_OFFSET_XYZ = {
    "left": tuple(
        GO2_ARX5_TCP_OFFSET_XYZ[i] - ARX5_FINGER_JOINT_ORIGINS_LINK6["joint7"][i]
        for i in range(3)
    ),
    "right": tuple(
        GO2_ARX5_TCP_OFFSET_XYZ[i] - ARX5_FINGER_JOINT_ORIGINS_LINK6["joint8"][i]
        for i in range(3)
    ),
}


# Optional drawer teacher camera rig (recipe.cameras=false by default; training unaffected).
DRAWER_CAMERA_RESOLUTION = 224
# Fixed global view from in front-above the cabinet; matches the eval_teacher video eye/target so
# both the arm, cabinet and handle region are in frame (env-local metres, ROS optical rotation).
DRAWER_GLOBAL_CAMERA_EYE_XYZ: tuple[float, float, float] = (-0.35, -1.15, 0.95)
DRAWER_GLOBAL_CAMERA_TARGET_XYZ: tuple[float, float, float] = (0.42, 0.0, 0.55)


def drawer_camera_specs() -> dict[str, dict[str, Any]]:
    """Pure description of the optional 224x224 TiledCamera rig (wrist_cam + global_cam).

    Wrist pose is the canonical `arm_camera_config.wrist_camera_mount()` used by the pick_place
    Go2+ARX5 embodiment (common/cerberus_description/sensors/arm_camera_config.py; the old
    `sensor_configs.WRIST_CAMERA_CFG` is None). The global camera is a fixed scene camera at
    `{ENV_REGEX_NS}/GlobalCam`, eye/target as in scripts/eval_teacher.py. Both sensors are RGB
    only (wrist depth omitted to save memory; layout supports optional wrist depth later).
    """
    wrist = wrist_camera_mount()
    global_rot = look_at_quat_xyzw(
        DRAWER_GLOBAL_CAMERA_EYE_XYZ, DRAWER_GLOBAL_CAMERA_TARGET_XYZ
    )
    return {
        "wrist_cam": {
            "prim_path": WRIST_CAMERA_PRIM_PATH,
            "pos": tuple(float(v) for v in wrist.pos_xyz),
            "rot": tuple(float(v) for v in wrist.rot_xyzw),
            "convention": "ros",
            "height": DRAWER_CAMERA_RESOLUTION,
            "width": DRAWER_CAMERA_RESOLUTION,
            "data_types": ["rgb"],
            "focal_length": 2.8,
            "focus_distance": 28.0,
            "horizontal_aperture": 5.376,
            "clipping_range": (0.02, 1.0e3),
        },
        "global_cam": {
            "prim_path": FIXED_GLOBAL_CAMERA_PRIM_PATH,
            "pos": tuple(float(v) for v in DRAWER_GLOBAL_CAMERA_EYE_XYZ),
            "rot": tuple(float(v) for v in global_rot),
            "convention": "ros",
            "height": DRAWER_CAMERA_RESOLUTION,
            "width": DRAWER_CAMERA_RESOLUTION,
            "data_types": ["rgb"],
            "focal_length": 24.0,
            "focus_distance": 400.0,
            "horizontal_aperture": 20.955,
            "clipping_range": (0.1, 1.0e5),
        },
    }


def cabinet_usd_path(default_usd: str, env: Mapping[str, str] | None = None) -> str:
    """Local override from CERBERUS_CABINET_USD, else the Lab stock Nucleus URL."""
    environment = os.environ if env is None else env
    override = str(environment.get(CABINET_USD_ENV, "") or "").strip()
    return override or str(default_usd)


def _looks_like_usd_file(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower().endswith(_USD_FILE_SUFFIXES)


# --- pure helpers (CPU-tested; no isaaclab/torch imports) -------------------------------------------------
def success_parameters(skill_yaml: str | Path | None = None) -> dict[str, Any]:
    """Thresholds for the success predicate (from ``skill.yaml`` strict_success)."""
    return dict(load_strict_success(skill_yaml))


def joint_fraction(q: float, lower: float, upper: float) -> float:
    """Joint range fraction as in ``articulated_open_success``; guards a zero range."""
    if upper <= lower:
        raise ValueError(f"joint upper ({upper}) must be > lower ({lower})")
    return (float(q) - float(lower)) / (float(upper) - float(lower))


def required_hold_steps(hold_time_s: float, control_dt: float) -> int:
    """Consecutive control samples needed for ``hold_time_s`` of elapsed time: n samples span (n - 1) * dt, so ceil(hold/dt) + 1."""
    if not math.isfinite(hold_time_s) or hold_time_s <= 0.0:
        raise ValueError(f"hold_time_s must be finite and > 0, got {hold_time_s!r}")
    if not math.isfinite(control_dt) or control_dt <= 0.0:
        raise ValueError(f"control_dt must be finite and > 0, got {control_dt!r}")
    return math.ceil(hold_time_s / control_dt - 1e-9) + 1


def evaluate_open_success(
    joint_pos: Sequence[float],
    joint_lower: float,
    joint_upper: float,
    dt: float,
    *,
    task: str = "drawer",
    params: Mapping[str, Any] | None = None,
):
    """Direct call to the pre-registered predicate (eval/scoring helper)."""
    return articulated_open_success(
        {
            "joint_pos": list(joint_pos),
            "joint_lower": joint_lower,
            "joint_upper": joint_upper,
            "dt": dt,
            "task": task,
        },
        params,
        task,
    )


def interface_action_spec() -> dict[str, Any]:
    """Command/action layout from ``policy/interfaces/structured_arm_rollpitch.py``."""
    return StructuredArmRollPitch().command_spec()


def load_base_velocity_commands() -> dict[str, Any]:
    """Base-velocity command ranges from the arm-aware v2 config (no numbers in code)."""
    if not ARM_AWARE_V2_CONFIG.is_file():
        raise FileNotFoundError(f"arm-aware v2 config not found at {ARM_AWARE_V2_CONFIG}")
    data = yaml.safe_load(ARM_AWARE_V2_CONFIG.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("commands"), Mapping):
        raise ValueError(f"{ARM_AWARE_V2_CONFIG}: missing commands mapping")
    commands = dict(data["commands"])
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z", "resampling_time_s"):
        value = commands.get(key)
        if not isinstance(value, Sequence) or len(value) != 2:
            raise ValueError(f"{ARM_AWARE_V2_CONFIG}: commands.{key} must be a 2-element range")
    return commands


def articulation_audit_block(teacher_cfg: Mapping[str, Any]) -> dict[str, Any]:
    objects = teacher_cfg.get("objects")
    if objects is None:
        return {}
    if not isinstance(objects, Mapping):
        raise ValueError("teacher.yaml 'objects' must be a mapping")
    block = objects.get("articulation_audit")
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise ValueError("teacher.yaml objects.articulation_audit must be a mapping")
    return dict(block)


def audit_enabled(teacher_cfg: Mapping[str, Any]) -> bool:
    return bool(articulation_audit_block(teacher_cfg).get("enabled", False))


def load_audited_objects(
    teacher_cfg: Mapping[str, Any] | None = None,
    *,
    repo_root: str | Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Audited-openable objects from the audit JSON (absent/disabled block -> []), filtered by verdict.

    Supports the audit document shape (``objects`` list) and the compiler product shape (``allowed`` list).
    """
    cfg = dict(teacher_cfg) if teacher_cfg is not None else load_teacher_config()
    block = articulation_audit_block(cfg)
    if not block.get("enabled", False):
        return []
    ref = block.get("audit_json")
    if not ref:
        raise ValueError(
            "objects.articulation_audit.enabled is true but objects.articulation_audit.audit_json is null"
        )
    path = Path(str(ref)).expanduser()
    if not path.is_absolute():
        path = Path(repo_root) / path
    if not path.is_file():
        raise FileNotFoundError(f"articulation audit JSON not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: could not parse articulation audit JSON: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise ValueError(f"{path}: articulation audit JSON must be a mapping")
    accept = block.get("accept_verdicts") or list(DEFAULT_ACCEPT_VERDICTS)
    accept_set = {str(v) for v in accept}

    if isinstance(doc.get("objects"), list):
        out: list[dict[str, Any]] = []
        for entry in doc["objects"]:
            if not isinstance(entry, Mapping):
                raise ValueError(f"{path}: each audit object must be a mapping")
            verdict = entry.get("verdict")
            if verdict is None:
                raise ValueError(f"{path}: audit object missing verdict: {entry.get('object_id')!r}")
            if str(verdict) in accept_set:
                out.append(dict(entry))
        return out
    if isinstance(doc.get("allowed"), list):
        out = []
        for entry in doc["allowed"]:
            if not isinstance(entry, Mapping):
                raise ValueError(f"{path}: each allowed entry must be a mapping")
            verdict = entry.get("verdict")
            if verdict is not None and str(verdict) not in accept_set:
                continue
            out.append(dict(entry))
        return out
    raise ValueError(f"{path}: expected an audit document with 'objects' or an 'allowed' list")


def audited_object_usd(entry: Mapping[str, Any]) -> str:
    """Standalone USD file path of an audited object entry.

    Rejects prim paths (compiler-product entries) and scene-composed entries instead of passing a prim
    path to ``UsdFileCfg(usd_path=...)``.
    """
    source = entry.get("source_usd")
    if _looks_like_usd_file(source):
        object_path = entry.get("object_path")
        if (
            isinstance(object_path, str)
            and object_path.strip().startswith("/")
            and not _looks_like_usd_file(object_path)
        ):
            raise ValueError(
                "audited object entry is composed inside an interaction scene "
                f"(source_usd={source!r}, object_path={object_path!r}); a standalone USD for the "
                "object is required to spawn it as the cabinet (package the audited prim first)"
            )
        return str(source).strip()
    for key in ("object_path", "object_id"):
        value = entry.get(key)
        if _looks_like_usd_file(value):
            return str(value).strip()
    raise ValueError(
        "audited object entry has no usable USD file path (source_usd/object_path/object_id): "
        f"{entry!r}; compiler-product 'allowed' entries need a standalone USD path"
    )


def audited_joint_name(entry: Mapping[str, Any]) -> str | None:
    """First movable joint name (last prim-path component) of an audited object, if listed."""
    joints = entry.get("joints")
    if not isinstance(joints, Sequence) or isinstance(joints, (str, bytes)):
        return None
    for joint in joints:
        if not isinstance(joint, Mapping):
            continue
        if joint.get("joint_type") not in ("revolute", "prismatic"):
            continue
        prim = joint.get("prim_path")
        if isinstance(prim, str) and prim.strip():
            return prim.strip().rstrip("/").rsplit("/", 1)[-1]
    return None


def stage_reward_weights(
    teacher_cfg: Mapping[str, Any] | None = None, task: str | None = None
) -> list[tuple[int, str, str, float]]:
    """Numeric stage reward weights for ``task`` (raises on TODO_TUNE placeholders)."""
    from policy.manipulation.skills.articulated_open.stages import load_stage_machine

    cfg = dict(teacher_cfg) if teacher_cfg is not None else load_teacher_config()
    if task is None:
        raise ValueError("task is required")
    machine = load_stage_machine(str(task), cfg)
    out: list[tuple[int, str, str, float]] = []
    for stage_index, stage in enumerate(machine.stages):
        for term, value in stage.reward_weights.items():
            if isinstance(value, str):
                raise ValueError(
                    f"stage reward weight {task}.{stage.name}.{term} is placeholder {value!r}; "
                    "fill numeric first-pass values in teacher.yaml"
                )
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(
                    f"stage reward weight {task}.{stage.name}.{term} must be a finite number, got {value!r}"
                )
            out.append((stage_index, stage.name, str(term), float(value)))
    if not out:
        raise ValueError(f"task {task!r} has no numeric stage reward weights")
    return out


def penalty_weights(teacher_cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Global penalty weights from the teacher.yaml ``penalties`` block."""
    cfg = dict(teacher_cfg) if teacher_cfg is not None else load_teacher_config()
    block = cfg.get("penalties")
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise ValueError("teacher.yaml 'penalties' must be a mapping")
    out: dict[str, float] = {}
    for name, value in block.items():
        if isinstance(value, (bool, str)) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"penalty weight {name!r} must be a finite number, got {value!r}")
        out[str(name)] = float(value)
    return out


def canonical_task(task: str) -> str:
    aliases = {
        "drawer": "drawer",
        "cabinet_door": "door",
        "door": "door",
        "room_door": "door",
    }
    if task not in aliases:
        raise ValueError(f"unknown articulated_open task {task!r}; expected one of {sorted(aliases)}")
    return aliases[task]


SWITCH_NAMES: tuple[str, ...] = (
    "success_termination",
    "stage_gating",
    "staged_reset_buffer",
    "start_open_curriculum",
    "push_or_hook",
)
RECIPE_DEFAULTS: dict[str, Any] = {
    "name": "lab",
    "label": "LAB baseline",
    "pin_base": True,
    "start_open_m": 0.10,
    "drawer_joint_range_m": 0.40,
    "handle_distance_m": HANDLE_DISTANCE_M,
    "arm_joint_velocity_limit": LAB_ARM_JOINT_VELOCITY_LIMIT_RAD_S,
    "cameras": False,
    "free_base_obs_mode": "raw",
    "switches": {name: False for name in SWITCH_NAMES},
}
_RECIPE_KEYS = frozenset(RECIPE_DEFAULTS) | {"switches"}


def recipe_config(teacher_cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Read/validate the ``teacher.yaml`` ``recipe`` block (lab default + independent switches).

    All switches are OFF in the lab baseline; the effective label lists any switch turned on.
    """
    cfg = dict(teacher_cfg) if teacher_cfg is not None else load_teacher_config()
    block = cfg.get("recipe")
    if block is None:
        block = {}
    if not isinstance(block, Mapping):
        raise ValueError("teacher.yaml 'recipe' must be a mapping")
    unknown = sorted(set(block) - _RECIPE_KEYS)
    if unknown:
        raise ValueError(f"teacher.yaml recipe: unknown keys {unknown}")
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in RECIPE_DEFAULTS.items()}
    for key in ("name", "label"):
        if key in block:
            value = block[key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"recipe.{key} must be a non-empty string, got {value!r}")
            out[key] = value.strip()
    if "pin_base" in block:
        if not isinstance(block["pin_base"], bool):
            raise ValueError(f"recipe.pin_base must be a boolean, got {block['pin_base']!r}")
        out["pin_base"] = block["pin_base"]
    for key in ("start_open_m", "drawer_joint_range_m", "handle_distance_m"):
        if key in block:
            value = block[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"recipe.{key} must be a finite number, got {value!r}")
            out[key] = float(value)
    if "cameras" in block:
        if not isinstance(block["cameras"], bool):
            raise ValueError(
                f"recipe.cameras must be a boolean, got {block['cameras']!r}"
            )
        out["cameras"] = block["cameras"]
    if "free_base_obs_mode" in block:
        mode = block["free_base_obs_mode"]
        if mode not in ("raw", "pinned_distribution"):
            raise ValueError(
                "recipe.free_base_obs_mode must be 'raw' or 'pinned_distribution', "
                f"got {mode!r}"
            )
        out["free_base_obs_mode"] = mode
    if "arm_joint_velocity_limit" in block:
        value = block["arm_joint_velocity_limit"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(
                "recipe.arm_joint_velocity_limit must be a finite number > 0, "
                f"got {value!r}"
            )
        out["arm_joint_velocity_limit"] = float(value)
    switches_block = block.get("switches")
    if switches_block is not None:
        if not isinstance(switches_block, Mapping):
            raise ValueError(f"recipe.switches must be a mapping, got {type(switches_block).__name__}")
        unknown_sw = sorted(set(switches_block) - set(SWITCH_NAMES))
        if unknown_sw:
            raise ValueError(
                f"recipe.switches: unknown switches {unknown_sw}; known: {list(SWITCH_NAMES)}"
            )
        for name, value in switches_block.items():
            if not isinstance(value, bool):
                raise ValueError(f"recipe.switches.{name} must be a boolean, got {value!r}")
            out["switches"][name] = value
    if out["start_open_m"] < 0.0:
        raise ValueError(f"recipe.start_open_m must be >= 0, got {out['start_open_m']!r}")
    if out["drawer_joint_range_m"] <= 0.0:
        raise ValueError(
            f"recipe.drawer_joint_range_m must be > 0, got {out['drawer_joint_range_m']!r}"
        )
    if out["handle_distance_m"] <= 0.0:
        raise ValueError(
            f"recipe.handle_distance_m must be > 0, got {out['handle_distance_m']!r}"
        )
    open_threshold = float(success_parameters()["open_threshold"])
    if out["start_open_m"] / out["drawer_joint_range_m"] >= open_threshold:
        raise ValueError(
            "recipe.start_open_m / drawer_joint_range_m must stay below the pre-registered "
            f"open_threshold ({open_threshold}); got {out['start_open_m']!r}"
        )
    active = [name for name in SWITCH_NAMES if out["switches"][name]]
    if active:
        out["label"] = f"{out['label']} + " + ",".join(active)
    return out


def with_arm_joint_velocity_limit(robot_cfg: Any, velocity_limit: float) -> Any:
    """Copy a fused Go2+ARX5 robot cfg with the ARX5 arm actuator groups limited to velocity_limit.

    Lab's Franka override sets ``actuators["panda_arm"].joint_velocity_limit = 0.3``. Our arm is six
    single-joint implicit actuator groups (``arx5_joint1..6``); legs and gripper groups are untouched.
    Applied before scene construction, so Lab 3.0's implicit-actuator kernel publishes the limit into
    ``soft_joint_vel_limits`` and Lab's ``joint_vel_limits`` reward (weight -100, soft_ratio 1.0) uses it.
    """
    actuators = dict(robot_cfg.actuators)
    changed = False
    for joint in ARX5_ARM_JOINTS:
        group = f"arx5_{joint}"
        if group in actuators:
            actuators[group] = with_actuator_velocity_limit(actuators[group], velocity_limit)
            changed = True
    if not changed:
        raise ValueError("robot cfg has no arx5_<joint> arm actuator groups")
    replace_method = getattr(robot_cfg, "replace", None)
    if callable(replace_method):
        return replace_method(actuators=actuators)
    from dataclasses import replace

    return replace(robot_cfg, actuators=actuators)


# --- Isaac Lab classes (loaded only when isaaclab is importable; CPU tests skip these) ---------------------
try:
    import isaaclab  # noqa: F401
    import isaaclab_tasks  # noqa: F401

    _HAS_ISAACLAB = True
except ModuleNotFoundError:
    _HAS_ISAACLAB = False

if _HAS_ISAACLAB:
    from isaaclab import sim as sim_utils
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.envs import mdp as lab_mdp
    from isaaclab.envs.mdp.actions.actions_cfg import (
        BinaryJointPositionActionCfg,
        JointPositionActionCfg,
    )
    from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
    from isaaclab.managers import (
        EventTermCfg as EventTerm,
    )
    from isaaclab.managers import (
        ManagerTermBase,
        SceneEntityCfg,
    )
    from isaaclab.managers import (
        ObservationGroupCfg as ObsGroup,
    )
    from isaaclab.managers import (
        ObservationTermCfg as ObsTerm,
    )
    from isaaclab.managers import (
        RewardTermCfg as RewTerm,
    )
    from isaaclab.managers import (
        TerminationTermCfg as DoneTerm,
    )
    from isaaclab.sensors import FrameTransformerCfg, RayCasterCfg
    from isaaclab.sensors.camera import CameraCfg, TiledCameraCfg
    from isaaclab.sensors.frame_transformer import OffsetCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: F401
    from isaaclab_tasks.core.cabinet import mdp as cabinet_mdp
    from isaaclab_tasks.core.cabinet.cabinet_env_cfg import (
        CABINET_CFG,
        FRAME_MARKER_SMALL_CFG,
        CabinetSceneCfg,
    )

    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_compat.physics import pin_physx
    from common.cerberus_description.go2_arx5_cfg import GO2_ARX5_CFG, make_go2_arx5_cfg
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        GRIPPER_CLOSED_M,
        GRIPPER_JOINT_NAMES,
        GRIPPER_OPEN_M,
    )
    from policy.manipulation.go2_arx5_stack import layout

    def stage_gated_reward(
        env,
        term_name: str,
        stage_index: int,
        task: str,
        open_threshold: float,
        hold_time_s: float,
        secondary_threshold: float,
        control_dt: float,
        handle_distance_m: float,
        push_or_hook_allowed: bool = False,
    ):
        """Reward manager term: stage reward value multiplied by the stage gate."""
        from policy.manipulation.skills.articulated_open import reward_terms

        state = reward_terms.get_reward_state(
            env,
            {
                "task": task,
                "open_threshold": open_threshold,
                "hold_time_s": hold_time_s,
                "secondary_threshold": secondary_threshold,
                "control_dt": control_dt,
                "handle_distance_m": handle_distance_m,
                "push_or_hook_allowed": push_or_hook_allowed,
            },
        )
        state.update(env)
        raw = state.raw_value(str(term_name))
        gate = (state.stage_idx == int(stage_index)).to(raw.dtype)
        return raw * gate

    class ArticulatedOpenSuccessTerm(ManagerTermBase):
        """Streaming form of ``articulated_open_success``: threshold held for ``hold_time_s``.

        Mirrors the predicate start condition: an episode starting at/above threshold never succeeds.
        """

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._hold_steps = None
            self._seen_start = None
            self._start_ok = None

        def reset(self, env_ids):
            if env_ids is None:
                env_ids = slice(None)
            if self._hold_steps is not None:
                self._hold_steps[env_ids] = 0
                self._seen_start[env_ids] = False
                self._start_ok[env_ids] = False

        def __call__(
            self,
            env,
            asset_cfg: SceneEntityCfg,
            task: str,
            open_threshold: float,
            hold_time_s: float,
        ):
            import torch

            cabinet = env.scene[asset_cfg.name]
            joint_ids = asset_cfg.joint_ids
            q_all = as_tensor(cabinet.data.joint_pos)
            lim_all = as_tensor(cabinet.data.joint_pos_limits)
            q_sel = q_all[:, joint_ids]
            lim_sel = lim_all[:, joint_ids]
            if q_sel.ndim == 1:
                q = q_sel
                lower = lim_sel[:, 0]
                upper = lim_sel[:, 1]
            else:
                q = q_sel[:, 0]
                lower = lim_sel[:, 0, 0]
                upper = lim_sel[:, 0, 1]
            span = torch.clamp(upper - lower, min=1e-6)
            fraction = (q - lower) / span
            threshold = float(open_threshold) - 1e-12
            if self._hold_steps is None:
                self._hold_steps = torch.zeros(
                    env.num_envs, dtype=torch.long, device=env.device
                )
                self._seen_start = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                self._start_ok = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            newly = ~self._seen_start
            if newly.any():
                self._start_ok = torch.where(newly, fraction < threshold, self._start_ok)
                self._seen_start = self._seen_start | newly
            above = (fraction >= threshold) & self._start_ok
            self._hold_steps = torch.where(
                above, self._hold_steps + 1, torch.zeros_like(self._hold_steps)
            )
            need = required_hold_steps(float(hold_time_s), float(env.step_dt))
            return self._hold_steps >= need

    def _drawer_tiled_camera_cfg(spec: Mapping[str, Any]) -> Any:
        """Build one 224x224 RGB TiledCameraCfg from a pure drawer_camera_specs() entry."""
        return TiledCameraCfg(
            prim_path=str(spec["prim_path"]),
            update_period=0.0,
            height=int(spec["height"]),
            width=int(spec["width"]),
            data_types=list(spec["data_types"]),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(spec["focal_length"]),
                focus_distance=float(spec["focus_distance"]),
                horizontal_aperture=float(spec["horizontal_aperture"]),
                clipping_range=tuple(spec["clipping_range"]),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=tuple(spec["pos"]),
                rot=tuple(spec["rot"]),
                convention=str(spec["convention"]),
            ),
        )

    @configclass
    class ArticulatedOpenSceneCfg(CabinetSceneCfg):
        """Cabinet env scene with GO2_ARX5_CFG and the ARX5 TCP/finger frames."""

        # Declared so callers (frozen-policy smoke) can attach the JEPLO mid360 lidar as a scene entity;
        # default None keeps the plain cabinet env free of the ray caster.
        mid360: RayCasterCfg | None = None
        # Optional drawer camera rig (recipe.cameras; default None so training env has no cameras).
        wrist_cam: Any = None
        global_cam: Any = None

    @configclass
    class ActionsCfg:
        """Arm joint targets + gripper; base velocity is in CommandsCfg (interface layout)."""

        arm_action: JointPositionActionCfg = MISSING
        gripper_action: BinaryJointPositionActionCfg = MISSING

    @configclass
    class CommandsCfg:
        base_velocity: UniformVelocityCommandCfg = MISSING

    @configclass
    class ObservationsCfg:
        @configclass
        class PolicyCfg(ObsGroup):
            base_lin_vel = ObsTerm(func=lab_mdp.base_lin_vel)
            base_ang_vel = ObsTerm(func=lab_mdp.base_ang_vel)
            projected_gravity = ObsTerm(func=lab_mdp.projected_gravity)
            velocity_commands = ObsTerm(
                func=lab_mdp.generated_commands, params={"command_name": "base_velocity"}
            )
            joint_pos = ObsTerm(func=lab_mdp.joint_pos_rel)
            joint_vel = ObsTerm(func=lab_mdp.joint_vel_rel)
            arm_joint_pos = ObsTerm(
                func=lab_mdp.joint_pos_rel,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(ARX5_ARM_JOINTS))},
            )
            arm_joint_vel = ObsTerm(
                func=lab_mdp.joint_vel_rel,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(ARX5_ARM_JOINTS))},
            )
            actions = ObsTerm(func=lab_mdp.last_action, clip=(-5.0, 5.0))
            ee_pos = ObsTerm(func=cabinet_mdp.ee_pos)
            ee_quat = ObsTerm(func=cabinet_mdp.ee_quat)
            cabinet_joint_pos = ObsTerm(
                func=lab_mdp.joint_pos_rel,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "cabinet", joint_names=["drawer_top_joint"]
                    )
                },
            )
            cabinet_joint_vel = ObsTerm(
                func=lab_mdp.joint_vel_rel,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "cabinet", joint_names=["drawer_top_joint"]
                    )
                },
            )
            rel_ee_drawer_distance = ObsTerm(func=cabinet_mdp.rel_ee_drawer_distance)

            def __post_init__(self):
                self.enable_corruption = True
                self.concatenate_terms = True

        policy: PolicyCfg = PolicyCfg()

    @configclass
    class EventCfg:
        """Lab cabinet EventCfg (startup material randomization + reset events)."""

        robot_physics_material = EventTerm(
            func=lab_mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0.8, 1.25),
                "dynamic_friction_range": (0.8, 1.25),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 16,
            },
        )
        cabinet_physics_material = EventTerm(
            func=lab_mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("cabinet", body_names="drawer_handle_top"),
                "static_friction_range": (1.0, 1.25),
                "dynamic_friction_range": (1.25, 1.5),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 16,
            },
        )
        reset_all = EventTerm(func=lab_mdp.reset_scene_to_default, mode="reset")
        reset_robot_joints = EventTerm(
            func=lab_mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
        )

    @configclass
    class RewardsCfg:
        # Lab baseline fields populated from Lab cabinet_mdp/lab_mdp in __post_init__
        # (stage_gating OFF); legacy stage fields used only when stage_gating is ON.
        approach_ee_handle: Any = None
        align_ee_handle: Any = None
        approach_gripper_handle: Any = None
        align_grasp_around_handle: Any = None
        grasp_handle: Any = None
        open_drawer_bonus: Any = None
        multi_stage_open_drawer: Any = None
        action_rate_l2: Any = None
        joint_vel: Any = None
        joint_pos_limits: Any = None
        joint_vel_limits: Any = None
        stage_progress: Any = None
        stage_joint_vel_l2: Any = None
        hold_bonus: Any = None
        success_hold: Any = None
        unlatch_turn: Any = None
        handle_contact_bonus: Any = None

    @configclass
    class TerminationsCfg:
        time_out = DoneTerm(func=lab_mdp.time_out, time_out=True)
        success: Any = None

    @configclass
    class ArticulatedOpenEnvCfg(ManagerBasedRLEnvCfg):
        task: str = "drawer"
        scene: ArticulatedOpenSceneCfg = ArticulatedOpenSceneCfg(
            num_envs=1, env_spacing=2.5, replicate_physics=False
        )
        observations: ObservationsCfg = ObservationsCfg()
        actions: ActionsCfg = ActionsCfg()
        commands: CommandsCfg = CommandsCfg()
        events: EventCfg = EventCfg()
        rewards: RewardsCfg = RewardsCfg()
        terminations: TerminationsCfg = TerminationsCfg()

        def __post_init__(self):
            self.decimation = 5
            self.episode_length_s = 30.0
            self.sim.dt = 0.01
            self.sim.render_interval = 2
            pin_physx(self.sim)

            self.task = canonical_task(self.task)
            variant = self.task
            target_joint = TARGET_JOINT_BY_TASK[self.task]

            teacher_cfg = load_teacher_config()
            audited = load_audited_objects(teacher_cfg)
            if audit_enabled(teacher_cfg) and not audited:
                raise RuntimeError(
                    "articulation_audit is enabled but the configured audit JSON has no "
                    "audited-openable objects; refusing to spawn an unaudited object"
                )
            audited_usd = None
            if audited:
                entry = audited[0]
                audited_usd = audited_object_usd(entry)
                audited_joint = audited_joint_name(entry)
                if audited_joint:
                    target_joint = audited_joint

            recipe = recipe_config(teacher_cfg)
            switches = recipe["switches"]
            self.cameras_enabled = False
            if recipe["cameras"]:
                self.enable_camera_rig()
            # allowed diff: pin the Go2 base (Go2 root link fixed); the frozen leg policy is not built.
            robot_cfg = make_go2_arx5_cfg(fix_base=bool(recipe["pin_base"])).replace(
                prim_path="{ENV_REGEX_NS}/Robot",
                init_state=GO2_ARX5_CFG.init_state.replace(pos=layout.ROBOT_BASE_POS),
                soft_joint_pos_limit_factor=LAB_SOFT_JOINT_POS_LIMIT_FACTOR,
            )
            # Lab Franka recipe mapping: arm actuator joint_velocity_limit=0.3 rad/s -> soft vel limits.
            self.scene.robot = with_arm_joint_velocity_limit(
                robot_cfg, recipe["arm_joint_velocity_limit"]
            )
            # Lab drawer starts closed (joint 0.0); start_open_curriculum spawns it pre-opened.
            init_joint_pos = dict(CABINET_CFG.init_state.joint_pos)
            start_open = (
                float(recipe["start_open_m"])
                if variant == "drawer" and switches["start_open_curriculum"]
                else 0.0
            )
            init_joint_pos["drawer_top_joint"] = start_open
            cabinet_cfg = CABINET_CFG.replace(
                prim_path="{ENV_REGEX_NS}/Cabinet",
                init_state=CABINET_CFG.init_state.replace(joint_pos=init_joint_pos),
            )
            cabinet_cfg = cabinet_cfg.replace(
                spawn=cabinet_cfg.spawn.replace(
                    usd_path=cabinet_usd_path(cabinet_cfg.spawn.usd_path)
                )
            )
            if audited_usd is not None:
                cabinet_cfg = cabinet_cfg.replace(
                    spawn=cabinet_cfg.spawn.replace(usd_path=audited_usd)
                )
            self.scene.cabinet = cabinet_cfg

            finger_base = layout.EEF_PRIM_RELATIVE_PATH.rsplit("/", 1)[0]
            self.scene.ee_frame = FrameTransformerCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{layout.BASE_PRIM_RELATIVE_PATH}",
                debug_vis=False,
                visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(
                    prim_path="/Visuals/ArticulatedOpenEEFrameTransformer"
                ),
                target_frames=[
                    FrameTransformerCfg.FrameCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Robot/{layout.EEF_PRIM_RELATIVE_PATH}",
                        name="ee_tcp",
                        offset=OffsetCfg(pos=(0.0, 0.0, 0.0), rot=EE_FRAME_ROT_XYZW),
                    ),
                    FrameTransformerCfg.FrameCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Robot/{finger_base}/link7",
                        name="tool_leftfinger",
                        offset=OffsetCfg(pos=FINGER_FRAME_OFFSET_XYZ["left"]),
                    ),
                    FrameTransformerCfg.FrameCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Robot/{finger_base}/link8",
                        name="tool_rightfinger",
                        offset=OffsetCfg(pos=FINGER_FRAME_OFFSET_XYZ["right"]),
                    ),
                ],
            )

            # Actions: interface arm joint targets (absolute, by name) + binary gripper.
            self.actions.arm_action = JointPositionActionCfg(
                asset_name="robot",
                joint_names=list(ARX5_ARM_JOINTS),
                preserve_order=True,
                use_default_offset=False,
            )
            self.actions.gripper_action = BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=list(GRIPPER_JOINT_NAMES),
                open_command_expr={name: GRIPPER_OPEN_M for name in GRIPPER_JOINT_NAMES},
                close_command_expr={name: GRIPPER_CLOSED_M for name in GRIPPER_JOINT_NAMES},
            )
            self.gripper_joint_names = list(GRIPPER_JOINT_NAMES)
            self.gripper_threshold = layout.GRIPPER_THRESHOLD
            # The frozen leg-policy bridge consuming base_velocity is not part of this cfg.

            cv = load_base_velocity_commands()
            ranges_kwargs = {
                "lin_vel_x": tuple(float(v) for v in cv["lin_vel_x"]),
                "lin_vel_y": tuple(float(v) for v in cv["lin_vel_y"]),
                "ang_vel_z": tuple(float(v) for v in cv["ang_vel_z"]),
            }
            if cv.get("heading"):
                ranges_kwargs["heading"] = tuple(float(v) for v in cv["heading"])
            self.commands.base_velocity = UniformVelocityCommandCfg(
                asset_name="robot",
                resampling_time_range=tuple(float(v) for v in cv["resampling_time_s"]),
                heading_command=bool(cv.get("heading_command", False)),
                heading_control_stiffness=float(cv.get("heading_control_stiffness", 1.0)),
                rel_standing_envs=float(cv.get("rel_standing_envs", 0.0)),
                ranges=UniformVelocityCommandCfg.Ranges(**ranges_kwargs),
            )

            # Dynamic target-joint config for cabinet observations and success term.
            self.observations.policy.cabinet_joint_pos.params = {
                "asset_cfg": SceneEntityCfg("cabinet", joint_names=[target_joint])
            }
            self.observations.policy.cabinet_joint_vel.params = {
                "asset_cfg": SceneEntityCfg("cabinet", joint_names=[target_joint])
            }
            params = success_parameters()
            if switches["success_termination"]:
                self.terminations.success = DoneTerm(
                    func=ArticulatedOpenSuccessTerm,
                    params={
                        "asset_cfg": SceneEntityCfg("cabinet", joint_names=[target_joint]),
                        "task": variant,
                        "open_threshold": float(params["open_threshold"]),
                        "hold_time_s": float(params["hold_time_s"]),
                    },
                )
            if switches["stage_gating"]:
                self._wire_stage_rewards(teacher_cfg, variant, params, recipe)
            else:
                self._wire_lab_rewards(task=variant, target_joint=target_joint)

        def enable_camera_rig(self) -> Any:
            """Attach the optional 224x224 RGB TiledCamera rig (wrist_cam + global_cam) to the scene.

            Idempotent; call after `load_env_cfg(...)` in an eval harness that needs cameras when
            the loaded teacher config left `recipe.cameras: false`.
            """
            if getattr(self, "cameras_enabled", False):
                return self
            camera_specs = drawer_camera_specs()
            self.scene.wrist_cam = _drawer_tiled_camera_cfg(camera_specs["wrist_cam"])
            self.scene.global_cam = _drawer_tiled_camera_cfg(camera_specs["global_cam"])
            self.cameras_enabled = True
            return self

        def _wire_lab_rewards(self, *, task: str, target_joint: str) -> None:
            """Lab `Isaac-Open-Drawer-Franka` reward terms/weights (cabinet_mdp + lab_mdp)."""
            arm_cfg = SceneEntityCfg("robot", joint_names=list(ARX5_ARM_JOINTS))
            finger_cfg = SceneEntityCfg("robot", joint_names=list(GRIPPER_JOINT_NAMES))
            cabinet_cfg = SceneEntityCfg("cabinet", joint_names=[target_joint])
            w = LAB_REWARD_WEIGHTS
            self.rewards.approach_ee_handle = RewTerm(
                func=cabinet_mdp.approach_ee_handle,
                weight=w["approach_ee_handle"],
                params={"threshold": APPROACH_THRESHOLD_M},
            )
            self.rewards.align_ee_handle = RewTerm(
                func=cabinet_mdp.align_ee_handle, weight=w["align_ee_handle"]
            )
            self.rewards.approach_gripper_handle = RewTerm(
                func=cabinet_mdp.approach_gripper_handle,
                weight=w["approach_gripper_handle"],
                params={"offset": GRIPPER_OFFSET_M},
            )
            self.rewards.align_grasp_around_handle = RewTerm(
                func=cabinet_mdp.align_grasp_around_handle,
                weight=w["align_grasp_around_handle"],
            )
            self.rewards.grasp_handle = RewTerm(
                func=cabinet_mdp.grasp_handle,
                weight=w["grasp_handle"],
                params={
                    "threshold": GRASP_THRESHOLD_M,
                    "open_joint_pos": float(GRIPPER_OPEN_M),
                    "asset_cfg": finger_cfg,
                },
            )
            self.rewards.open_drawer_bonus = RewTerm(
                func=cabinet_mdp.open_drawer_bonus,
                weight=w["open_drawer_bonus"],
                params={
                    "asset_cfg": cabinet_cfg,
                    "success_threshold": SUCCESS_THRESHOLD_M,
                },
            )
            self.rewards.multi_stage_open_drawer = RewTerm(
                func=cabinet_mdp.multi_stage_open_drawer,
                weight=w["multi_stage_open_drawer"],
                params={"asset_cfg": cabinet_cfg},
            )
            self.rewards.action_rate_l2 = RewTerm(
                func=lab_mdp.action_rate_l2, weight=w["action_rate_l2"]
            )
            self.rewards.joint_vel = RewTerm(
                func=lab_mdp.joint_vel_l2, weight=w["joint_vel"]
            )
            self.rewards.joint_pos_limits = RewTerm(
                func=lab_mdp.joint_pos_limits,
                weight=w["joint_pos_limits"],
                params={"asset_cfg": arm_cfg},
            )
            self.rewards.joint_vel_limits = RewTerm(
                func=lab_mdp.joint_vel_limits,
                weight=w["joint_vel_limits"],
                params={"soft_ratio": 1.0, "asset_cfg": arm_cfg},
            )

        def _wire_stage_rewards(
            self,
            teacher_cfg,
            task: str,
            params: Mapping[str, Any],
            recipe: Mapping[str, Any],
        ) -> None:
            """Build stage-gated RewTerms from teacher.yaml (numeric first-pass values)."""
            stage_weights = stage_reward_weights(teacher_cfg, task)
            penalties = penalty_weights(teacher_cfg)
            common = {
                "task": task,
                "open_threshold": float(params["open_threshold"]),
                "hold_time_s": float(params["hold_time_s"]),
                "secondary_threshold": float(params["secondary_open_threshold"]),
                "control_dt": float(self.sim.dt) * int(self.decimation),
                "handle_distance_m": float(recipe["handle_distance_m"]),
                "push_or_hook_allowed": bool(recipe["switches"]["push_or_hook"]),
            }
            field_for = {"joint_vel_l2": "stage_joint_vel_l2"}
            seen: set[str] = set()
            for stage_index, stage_name, term_name, weight in stage_weights:
                field = field_for.get(term_name, term_name)
                if field in seen:
                    raise ValueError(
                        f"term {term_name!r} appears in more than one stage for task {task!r} "
                        f"(stage {stage_name!r}); one stage-gated term per name"
                    )
                if not hasattr(self.rewards, field):
                    raise ValueError(
                        f"teacher.yaml term {term_name!r} has no RewardsCfg field {field!r}"
                    )
                seen.add(field)
                setattr(
                    self.rewards,
                    field,
                    RewTerm(
                        func=stage_gated_reward,
                        weight=float(weight),
                        params={
                            "task": task,
                            "open_threshold": common["open_threshold"],
                            "hold_time_s": common["hold_time_s"],
                            "secondary_threshold": common["secondary_threshold"],
                            "control_dt": common["control_dt"],
                            "handle_distance_m": common["handle_distance_m"],
                            "push_or_hook_allowed": common["push_or_hook_allowed"],
                            "term_name": term_name,
                            "stage_index": int(stage_index),
                        },
                    ),
                )
            if abs(float(penalties.get("action_rate_l2", 0.0))) > 0.0:
                self.rewards.action_rate_l2 = RewTerm(
                    func=lab_mdp.action_rate_l2,
                    weight=float(penalties["action_rate_l2"]),
                )
            if abs(float(penalties.get("joint_vel_l2", 0.0))) > 0.0:
                self.rewards.joint_vel = RewTerm(
                    func=lab_mdp.joint_vel_l2,
                    weight=float(penalties["joint_vel_l2"]),
                    params={"asset_cfg": SceneEntityCfg("robot")},
                )

    @configclass
    class ArticulatedOpenDrawerEnvCfg(ArticulatedOpenEnvCfg):
        task: str = "drawer"

    @configclass
    class ArticulatedOpenDoorEnvCfg(ArticulatedOpenEnvCfg):
        task: str = "door"

else:

    class ArticulatedOpenDrawerEnvCfg:  # type: ignore[no-redef]
        """Isaac Lab unavailable: real cfg is defined when isaaclab is importable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("ArticulatedOpenDrawerEnvCfg requires Isaac Lab (run on Box E/F)")

    class ArticulatedOpenDoorEnvCfg:  # type: ignore[no-redef]
        """Isaac Lab unavailable: real cfg is defined when isaaclab is importable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("ArticulatedOpenDoorEnvCfg requires Isaac Lab (run on Box E/F)")


def make_env_cfg(task: str = "drawer", *, num_envs: int | None = None):
    """Build the articulated_open env cfg (drawer or door); requires Isaac Lab."""
    if not _HAS_ISAACLAB:
        raise RuntimeError(
            "articulated_open env_cfg requires Isaac Lab; pure helpers are testable on CPU, "
            "run make_env_cfg on Box E/F"
        )
    canonical = canonical_task(task)
    cfg = (
        ArticulatedOpenDrawerEnvCfg() if canonical == "drawer" else ArticulatedOpenDoorEnvCfg()
    )
    if num_envs is not None:
        cfg.scene.num_envs = int(num_envs)
    return cfg
