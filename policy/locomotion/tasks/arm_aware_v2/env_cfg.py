"""Isaac Lab task cfg: Go2 + ARX5 arm-aware leg policy v2 (flat terrain, 235-D v1 obs + 17-D arm block, history 5).

UNTESTED IN SIMULATOR (CPU-only session 18): the structure copies the working ``go2_arx5`` platform env and
the manipulation stack's relative-DLS arm action, and all numbers come from ``configs/arm_aware_v2.yaml``.

Terrain choice (logged decision): Lab 3.0's stock *flat* Go2 cfg removes height_scan (48-D obs), while
the v1 contract required here is the 235-D observation including height_scan. To honour both the
requested ``Flat`` task id and the 235-D v1 terms, this cfg derives from the fused ``go2_arx5`` rough
cfg and switches only the terrain to a plane (height scanner retained on /World/ground); the v1
reward/observation term set is then exactly the saved GA contract. Switch to the stock flat cfg only
if a 48-D v1 contract is explicitly wanted.

Action contract: the policy output is the 12-D leg ``joint_pos`` term (contract order by name). Arm motion
is driven internally by the existing ``DifferentialInverseKinematicsActionCfg`` (relative pose, dls) from
goals sampled out of the reachable-pose-set npz every 3-6 s; the joint-target-interface eval swaps that
term for ``JointPositionActionCfg`` (arm joint PD). ``env_runtime.ArmAwareGo2Arx5Env`` keeps both terms in
the Lab action manager (12 + 6) and exposes only the 12 leg dims to the policy.
"""

from __future__ import annotations

from typing import Any

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
)
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS, TCP_BODY_NAME
from policy.locomotion.core.platforms.go2_arx5.env_cfg import (
    CONTRACT_LEG_JOINTS,
    UnitreeGo2Arx5RoughCerberusEnvCfg,
    UnitreeGo2Arx5RoughCerberusEnvCfg_PLAY,
)
from policy.locomotion.tasks.arm_aware_v2 import env_terms
from policy.locomotion.tasks.arm_aware_v2.config import (
    PLAY_TASK_ID,
    TRAIN_TASK_ID,
    load_config,
    resolve_repo_path,
    validate_config,
)


def _arm_asset_cfg() -> SceneEntityCfg:
    """Arm joints by name in canonical order; a fresh object per manager term (Lab mutates joint_ids)."""
    return SceneEntityCfg("robot", joint_names=list(ARX5_ARM_JOINTS), preserve_order=True)


def _make_ee_ik_action_cfg(cfg: dict[str, Any]) -> DifferentialInverseKinematicsActionCfg:
    return DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=list(ARX5_ARM_JOINTS),
        body_name=TCP_BODY_NAME,
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=float(cfg["action"]["arm_ik_scale"]),
        body_offset=None,
    )


def _make_joint_target_action_cfg() -> JointPositionActionCfg:
    return JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(ARX5_ARM_JOINTS),
        preserve_order=True,
        scale=1.0,
        offset=0.0,
        use_default_offset=False,
    )


def configure_arm_interface(env_cfg: Any, mode: str) -> None:
    """Swap the internal arm action term for the eval runner's two controller interfaces."""
    if mode == "ee_ik":
        cfg = load_config()
        env_cfg.actions.arm_action = _make_ee_ik_action_cfg(cfg)
    elif mode == "joint_target":
        env_cfg.actions.arm_action = _make_joint_target_action_cfg()
    else:
        raise ValueError(f"unknown arm interface {mode!r}; expected 'ee_ik' or 'joint_target'")
    env_cfg.arm_control_mode = mode


def strip_arm_obs_for_v1_eval(env_cfg: Any) -> None:
    """Turn the v2 Play cfg into the 235-D no-history v1 observation contract for arm-stowed checkpoints.

    The arm is still randomly driven (same event + internal arm action), so a v1 checkpoint sees the
    same arm motion as v2 while consuming its trained 235-D observation.
    """
    policy = env_cfg.observations.policy
    for name in ("arm_joint_pos", "arm_joint_vel", "dcpc"):
        if hasattr(policy, name):
            setattr(policy, name, None)
    policy.history_length = None
    if hasattr(policy, "history_order"):
        policy.history_order = "term"


def _apply_arm_aware(env_cfg: Any, *, play: bool) -> None:
    cfg = load_config()
    validate_config(cfg)
    if tuple(getattr(env_cfg, "contract_leg_joints", CONTRACT_LEG_JOINTS)) != tuple(CONTRACT_LEG_JOINTS):
        raise ValueError("leg contract order changed")

    # Flat terrain, v1 235-D observation + reward terms retained (see module docstring).
    env_cfg.scene.terrain.terrain_type = "plane"
    env_cfg.scene.terrain.terrain_generator = None
    for name in ("terrain_levels", "terrain_level_max", "terrain_level_frac_at_max"):
        if hasattr(env_cfg.curriculum, name):
            setattr(env_cfg.curriculum, name, None)

    # Training episode count/id comes from the YAML only; Play keeps the stock small default.
    if not play:
        env_cfg.scene.num_envs = int(cfg["training"]["num_envs"])

    # Actions: 12-D leg action (same scale as v1 config) + internal 6-D arm action.
    obs_cfg = cfg["observation"]
    env_cfg.actions.joint_pos.scale = float(cfg["action"]["scale"])
    env_cfg.actions.arm_action = _make_ee_ik_action_cfg(cfg)
    env_cfg.leg_action_dim = int(cfg["action"]["dim"])
    env_cfg.arm_action_dim = len(ARX5_ARM_JOINTS)
    env_cfg.arm_control_mode = "ee_ik"
    env_cfg.arm_ik_scale = float(cfg["action"]["arm_ik_scale"])
    env_cfg.arm_max_command_step_m = float(cfg["action"]["arm_max_command_step_m"])
    env_cfg.arm_max_command_rot_rad = float(cfg["action"]["arm_max_command_rot_rad"])

    # Observations: v1 terms (already in inherited cfg) + arm joint pos/vel + 5-D DCPC, 5-frame history.
    policy = env_cfg.observations.policy
    policy.concatenate_terms = True
    policy.flatten_history_dim = True
    policy.history_length = int(obs_cfg["history_length"])
    if hasattr(policy, "history_order"):
        policy.history_order = str(obs_cfg["history_order"])
    policy.arm_joint_pos = ObsTerm(
        func=env_terms.arm_joint_pos_obs,
        params={"asset_cfg": _arm_asset_cfg()},
        scale=float(obs_cfg["arm_joint_pos_scale"]),
    )
    policy.arm_joint_vel = ObsTerm(
        func=env_terms.arm_joint_vel_obs,
        params={"asset_cfg": _arm_asset_cfg()},
        scale=float(obs_cfg["arm_joint_vel_scale"]),
    )
    policy.dcpc = ObsTerm(
        func=env_terms.arm_dcpc_obs,
        params={"asset_cfg": _arm_asset_cfg()},
        scale=float(obs_cfg["dcpc_scale"]),
    )

    # Commands: numbers from YAML only.
    cmd_cfg = cfg["commands"]
    cmd = env_cfg.commands.base_velocity
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z", "heading"):
        setattr(cmd.ranges, key, tuple(float(v) for v in cmd_cfg[key]))
    cmd.resampling_time_range = tuple(float(v) for v in cmd_cfg["resampling_time_s"])
    cmd.rel_standing_envs = float(cmd_cfg["rel_standing_envs"])
    cmd.heading_command = bool(cmd_cfg["heading_command"])
    cmd.heading_control_stiffness = float(cmd_cfg["heading_control_stiffness"])

    # Rewards: v1 terms inherited; append the HIT graded manipulability penalty and the disabled tilt slot.
    hit = cfg["hit"]
    rew_cfg = cfg["rewards"]
    env_cfg.rewards.manipulability_penalty = RewTerm(
        func=env_terms.manipulability_penalty_reward,
        weight=-float(rew_cfg["manipulability_penalty_weight"]),
        params={
            "asset_cfg": _arm_asset_cfg(),
            "reference_manipulability": float(cfg["reference_manipulability"]),
            "rho_critical": float(hit["rho_critical"]),
            "rho_soft": float(hit["rho_soft"]),
            "kappa": float(hit["kappa"]),
            "lam": float(hit["lambda"]),
        },
    )
    tilt_cfg = cfg["base_tilt_tolerance"]
    env_cfg.rewards.base_tilt_penalty = RewTerm(
        func=env_terms.base_tilt_penalty_reward,
        weight=-float(rew_cfg["base_tilt_penalty_weight"]),
        params={"tolerance_rad": float(tilt_cfg["tolerance_rad"]), "enabled": bool(tilt_cfg["enabled"])},
    )

    # Arm-specific randomization events from the go2_arx5 base are disabled (stowed hold/payload draw
    # are not part of v2; the known torch-index assert workaround is therefore moot).
    env_cfg.events.arm_hold_offset = None
    if hasattr(env_cfg.events, "payload_mass"):
        env_cfg.events.payload_mass = None

    # Reachable-pose-set arm goal resampling: reset + interval event every 3-6 s.
    rps = cfg["reachable_pose_set"]
    npz_path = str(resolve_repo_path(rps["npz_path"]))
    interval = tuple(float(v) for v in rps["resample_interval_s"])
    if len(interval) != 2 or interval[0] > interval[1]:
        raise ValueError(f"invalid resample_interval_s {interval}")
    env_cfg.events.arm_pose_goal_reset = EventTerm(
        func=env_terms.resample_arm_goal,
        mode="reset",
        params={"npz_path": npz_path},
    )
    env_cfg.events.arm_pose_goal_interval = EventTerm(
        func=env_terms.resample_arm_goal,
        mode="interval",
        interval_range_s=interval,
        params={"npz_path": npz_path},
    )


@configclass
class UnitreeGo2Arx5ArmAwareFlatCerberusEnvCfg(UnitreeGo2Arx5RoughCerberusEnvCfg):
    """Training cfg: flat plane, v2 252-D per-frame obs x5 history, internal relative-DLS arm."""

    arm_control_mode: str = "ee_ik"
    leg_action_dim: int = 0
    arm_action_dim: int = 0
    arm_ik_scale: float = 0.0
    arm_max_command_step_m: float = 0.0
    arm_max_command_rot_rad: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        _apply_arm_aware(self, play=False)


@configclass
class UnitreeGo2Arx5ArmAwareFlatCerberusEnvCfg_PLAY(UnitreeGo2Arx5RoughCerberusEnvCfg_PLAY):
    """Play/eval cfg: same v2 terms, no random pushes/corruption (arm motion goal events stay active)."""

    arm_control_mode: str = "ee_ik"
    leg_action_dim: int = 0
    arm_action_dim: int = 0
    arm_ik_scale: float = 0.0
    arm_max_command_step_m: float = 0.0
    arm_max_command_rot_rad: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        _apply_arm_aware(self, play=True)


__all__ = [
    "PLAY_TASK_ID",
    "TRAIN_TASK_ID",
    "UnitreeGo2Arx5ArmAwareFlatCerberusEnvCfg",
    "UnitreeGo2Arx5ArmAwareFlatCerberusEnvCfg_PLAY",
    "configure_arm_interface",
    "strip_arm_obs_for_v1_eval",
]
