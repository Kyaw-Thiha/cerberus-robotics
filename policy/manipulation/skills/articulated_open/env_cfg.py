"""Isaac Lab ManagerBasedRLEnv config for Go2 + ARX5 opening a drawer/door (articulated_open).

Source basis (local pinned Isaac Lab checkout):
- ``third_party/IsaacLab-Arena/submodules/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/core/cabinet/cabinet_env_cfg.py``
  (``CABINET_CFG``, cabinet scene/rewards/events structure; the local 3.0 package renamed the task ids to
  ``Isaac-Open-Drawer-Franka`` / ``IsaacContrib-Open-Drawer-Franka-IK-Rel``; CHANGELOG lines 1419-1420 note the
  v0 suffix was dropped. The task text's ``Isaac-Open-Drawer-Franka-v0`` is the same cabinet env).
- ``.../core/cabinet/config/franka/joint_pos_env_cfg.py`` (Franka robot/frame/reward parameter overrides)
- ``.../contrib/cabinet/config/franka/ik_rel_env_cfg.py`` (relative-IK action pattern)
- ``policy/manipulation/go2_arx5_stack/env_cfg.py`` (Go2+ARX5 scene/action/observation/termination structure).

Source is AVAILABLE locally at the paths above; verify on Box E/F because THIS FILE IS
**UNTESTED IN SIMULATOR** (CPU tests cover only the pure helpers at the top).

Robot = ``GO2_ARX5_CFG`` (floating base, so the arm-aware v2 leg policy can drive the legs). Arm goals and base
velocity follow ``policy/interfaces/*``: the 10-D high-level command layout is
``StructuredArmRollPitch`` = arm joint targets (6, by joint name) + gripper (1) + base velocity (3). In this
ManagerBased cfg the arm joint targets and binary gripper are Lab action terms; base velocity is the
``base_velocity`` command term (ranges read from ``policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml``).
The frozen arm-aware v2 leg policy consumes the base velocity and drives the 12 leg joints; that bridge is not
committed in this package and must be wired in the box wrapper (``UNTESTED IN SIMULATOR``).

Success = the pre-registered predicate in ``policy/manipulation/skills/articulated_open/success.py`` (>=33% of
joint range for 1.0 s; thresholds loaded from ``skill.yaml``). The ManagerBased success term implements that
streaming criterion on the cabinet joint fraction and references ``articulated_open_success`` for evaluation.

Objects: by default this uses Isaac Lab's stock cabinet asset (the audit is off in ``teacher.yaml`` until the art
track's audit JSON exists). When ``objects.articulation_audit.enabled`` is true, only audited-openable objects
from the configured audit JSON (verdict in ``accept_verdicts``) are selected; an enabled audit with no allowed
objects raises. This is thin and untested in simulation.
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

from policy.interfaces.structured_arm_rollpitch import StructuredArmRollPitch
from policy.manipulation.skills.articulated_open.rewards import HANDLE_DISTANCE_M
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


def cabinet_usd_path(default_usd: str, env: Mapping[str, str] | None = None) -> str:
    """Cabinet USD path: local override from CERBERUS_CABINET_USD, else the Lab stock Nucleus URL.

    The stock CABINET_CFG USD lives on NVIDIA's Nucleus asset root; docs/host_contract.md requires outbound
    HTTPS to that root on the box. For an offline/mirrored box set CERBERUS_CABINET_USD to the local
    sektion_cabinet_instanceable.usd (same pattern as CERBERUS_GO2_ARX5_USD for the fused robot).
    """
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
    """Return the audited-openable objects from the configured audit JSON.

    Default OFF: an absent/disabled block returns ``[]``. When enabled, ``audit_json`` must exist and
    only objects whose verdict is in ``accept_verdicts`` (default: GPU-promoted drive/contact openable,
    matching configs/scene_profiles/go2_arx5_jeplo.yaml) are returned. Supports the audit document
    shape (``objects`` list) and the compiler product shape (``allowed`` list).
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

    Only a value that looks like a USD file is accepted. An audit document entry from a composed
    interaction scene has ``source_usd`` = the whole interaction scene and ``object_path`` = a prim
    path inside it; spawning that scene as one cabinet is not a standalone object, and a compiler
    product ``allowed`` entry has only an ``object_path`` (no file). Both raise with an actionable
    message instead of handing a prim path to ``UsdFileCfg(usd_path=...)``.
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


CURRICULUM_DEFAULTS: dict[str, Any] = {
    "label": "standard",
    "arm_only_fixed_base": False,
    "drawer_init_fraction": 0.0,
    "drawer_joint_range_m": 0.40,
    "handle_distance_m": HANDLE_DISTANCE_M,
    "push_or_hook_allowed": False,
}


def curriculum_config(teacher_cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Read/validate the ``teacher.yaml`` ``curriculum`` block (easier labelled curriculum options).

    ``arm_only_fixed_base`` pins the Go2 base (arm-only teacher). ``drawer_init_fraction`` spawns the
    drawer pre-opened as a fraction of its range (must stay below the 33% open threshold so the
    success predicate's start condition holds). ``push_or_hook_allowed`` treats ee_at_handle as
    grasp/contact for the drawer (no physical gripper close required). Results produced under
    non-default options are an easier labelled curriculum, not the standard task.
    """
    cfg = dict(teacher_cfg) if teacher_cfg is not None else load_teacher_config()
    block = cfg.get("curriculum")
    if block is None:
        block = {}
    if not isinstance(block, Mapping):
        raise ValueError("teacher.yaml 'curriculum' must be a mapping")
    out = dict(CURRICULUM_DEFAULTS)
    for key in ("arm_only_fixed_base", "push_or_hook_allowed"):
        if key in block:
            value = block[key]
            if not isinstance(value, bool):
                raise ValueError(f"curriculum.{key} must be a boolean, got {value!r}")
            out[key] = value
    if "label" in block:
        label = block["label"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"curriculum.label must be a non-empty string, got {label!r}")
        out["label"] = label.strip()
    for key in ("drawer_init_fraction", "drawer_joint_range_m", "handle_distance_m"):
        if key in block:
            value = block[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"curriculum.{key} must be a finite number, got {value!r}")
            out[key] = float(value)
    if not (0.0 <= out["drawer_init_fraction"] < 1.0):
        raise ValueError(
            f"curriculum.drawer_init_fraction must be in [0, 1), got {out['drawer_init_fraction']!r}"
        )
    open_threshold = float(success_parameters()["open_threshold"])
    if out["drawer_init_fraction"] >= open_threshold:
        raise ValueError(
            "curriculum.drawer_init_fraction must stay below the pre-registered open_threshold "
            f"({open_threshold}); got {out['drawer_init_fraction']!r}"
        )
    if out["drawer_joint_range_m"] <= 0.0:
        raise ValueError(
            f"curriculum.drawer_joint_range_m must be > 0, got {out['drawer_joint_range_m']!r}"
        )
    if out["handle_distance_m"] <= 0.0:
        raise ValueError(
            f"curriculum.handle_distance_m must be > 0, got {out['handle_distance_m']!r}"
        )
    return out


# --- Isaac Lab classes (loaded only when isaaclab is importable; CPU tests skip these) ---------------------
try:
    import isaaclab  # noqa: F401
    import isaaclab_tasks  # noqa: F401

    _HAS_ISAACLAB = True
except ModuleNotFoundError:
    _HAS_ISAACLAB = False

if _HAS_ISAACLAB:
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
        """Reward manager term: stage reward value multiplied by the stage gate (UNTESTED IN SIMULATOR)."""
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
        """Streaming form of ``articulated_open_success`` (threshold held for hold_time_s).

        Mirrors the predicate's start condition: an episode whose first sample is already at or above
        the open threshold (spawned pre-opened, or an inverted-direction joint) can never succeed.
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

    @configclass
    class ArticulatedOpenSceneCfg(CabinetSceneCfg):
        """Cabinet env scene with GO2_ARX5_CFG and the ARX5 TCP/finger frames."""

        # Declared so callers (frozen-policy smoke) can attach the JEPLO mid360 lidar as a scene entity;
        # default None keeps the plain cabinet env free of the ray caster.
        mid360: RayCasterCfg | None = None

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
            actions = ObsTerm(func=lab_mdp.last_action)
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
                self.enable_corruption = False
                self.concatenate_terms = True

        policy: PolicyCfg = PolicyCfg()

    @configclass
    class EventCfg:
        reset_scene = EventTerm(
            func=lab_mdp.reset_scene_to_default,
            mode="reset",
            params={"reset_joint_targets": True},
        )

    @configclass
    class RewardsCfg:
        # Populated in ArticulatedOpenEnvCfg.__post_init__ from teacher.yaml stage weights:
        # one stage-gated RewTerm per (stage, term); non-applicable task terms stay None.
        approach_ee_handle: Any = None
        align_ee_handle: Any = None
        grasp_handle: Any = None
        align_grasp_around_handle: Any = None
        stage_progress: Any = None
        stage_joint_vel_l2: Any = None
        hold_bonus: Any = None
        success_hold: Any = None
        unlatch_turn: Any = None
        handle_contact_bonus: Any = None
        action_rate_l2: Any = None
        joint_vel_l2: Any = None

    @configclass
    class TerminationsCfg:
        time_out = DoneTerm(func=lab_mdp.time_out, time_out=True)
        success: DoneTerm = MISSING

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
            # Structural timing copied from the existing Go2+ARX5 stack env (go2_arx5_stack/env_cfg.py).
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

            curriculum = curriculum_config(teacher_cfg)
            # teacher.yaml curriculum.arm_only_fixed_base: pin the Go2 base (ARM-ONLY teacher
            # curriculum; no base navigation/balance). On the floating base the frozen v2 leg policy
            # toppled/drifted under random arm motion even with zero base command (Box E probe).
            self.scene.robot = make_go2_arx5_cfg(
                fix_base=bool(curriculum["arm_only_fixed_base"])
            ).replace(
                prim_path="{ENV_REGEX_NS}/Robot",
                init_state=GO2_ARX5_CFG.init_state.replace(pos=layout.ROBOT_BASE_POS),
            )
            # teacher.yaml curriculum.drawer_init_fraction: easier labelled curriculum spawns the
            # drawer pre-opened as a fraction of its range (below the 33% open threshold so start_ok holds).
            init_joint_pos = dict(CABINET_CFG.init_state.joint_pos)
            init_joint_pos["drawer_top_joint"] = (
                float(curriculum["drawer_init_fraction"]) * float(curriculum["drawer_joint_range_m"])
            )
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
                        offset=OffsetCfg(pos=(0.0, 0.0, 0.0)),
                    ),
                    FrameTransformerCfg.FrameCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Robot/{finger_base}/link7",
                        name="tool_leftfinger",
                        offset=OffsetCfg(pos=(0.0, 0.0, 0.0)),
                    ),
                    FrameTransformerCfg.FrameCfg(
                        prim_path=f"{{ENV_REGEX_NS}}/Robot/{finger_base}/link8",
                        name="tool_rightfinger",
                        offset=OffsetCfg(pos=(0.0, 0.0, 0.0)),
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
            # UNTESTED IN SIMULATOR: the frozen arm-aware v2 leg policy bridge that consumes the
            # base_velocity command and applies the 12 leg joint targets is not part of this cfg.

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
            self.terminations.success = DoneTerm(
                func=ArticulatedOpenSuccessTerm,
                params={
                    "asset_cfg": SceneEntityCfg("cabinet", joint_names=[target_joint]),
                    "task": variant,
                    "open_threshold": float(params["open_threshold"]),
                    "hold_time_s": float(params["hold_time_s"]),
                },
            )
            self._wire_stage_rewards(teacher_cfg, variant, params)

        def _wire_stage_rewards(self, teacher_cfg, task: str, params: Mapping[str, Any]) -> None:
            """Build stage-gated RewTerms from teacher.yaml (numeric first-pass values)."""
            stage_weights = stage_reward_weights(teacher_cfg, task)
            penalties = penalty_weights(teacher_cfg)
            curriculum = curriculum_config(teacher_cfg)
            common = {
                "task": task,
                "open_threshold": float(params["open_threshold"]),
                "hold_time_s": float(params["hold_time_s"]),
                "secondary_threshold": float(params["secondary_open_threshold"]),
                "control_dt": float(self.sim.dt) * int(self.decimation),
                "handle_distance_m": float(curriculum["handle_distance_m"]),
                "push_or_hook_allowed": bool(curriculum["push_or_hook_allowed"]),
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
                self.rewards.joint_vel_l2 = RewTerm(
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
        """Isaac Lab unavailable (CPU box): real cfg is defined when isaaclab is importable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("ArticulatedOpenDrawerEnvCfg requires Isaac Lab (run on Box E/F)")

    class ArticulatedOpenDoorEnvCfg:  # type: ignore[no-redef]
        """Isaac Lab unavailable (CPU box): real cfg is defined when isaaclab is importable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("ArticulatedOpenDoorEnvCfg requires Isaac Lab (run on Box E/F)")


def make_env_cfg(task: str = "drawer", *, num_envs: int | None = None):
    """Build the articulated_open env cfg (drawer or door); requires Isaac Lab on Box E/F."""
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
