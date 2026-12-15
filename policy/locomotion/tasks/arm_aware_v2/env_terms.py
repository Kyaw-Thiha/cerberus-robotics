"""Manager-term functions for the arm-aware v2 env (Isaac Lab 3.0, lazy torch).

CPU-import-safe: torch/isaaclab are imported inside the functions. Functions are wired in ``env_cfg.py``
as ObservationTermCfg / RewardTermCfg / EventTermCfg callables; every joint lookup resolves joint ids
through the ``SceneEntityCfg`` built by name (never runtime index slicing).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.cerberus_compat.isaac_data import as_tensor

from . import torch_ops


def _arm_joint_pos(asset, asset_cfg) -> Any:
    joint_pos = as_tensor(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    return joint_pos


def arm_joint_pos_obs(env: Any, asset_cfg: Any) -> Any:
    """Arm joint positions (6, canonical order via the named SceneEntityCfg), relative to default pose.

    All ARX5 arm defaults are 0 rad, so relative == absolute here, matching the v1 leg ``joint_pos`` term.
    """
    import torch

    asset = env.scene[asset_cfg.name]
    joint_pos = _arm_joint_pos(asset, asset_cfg)
    default = as_tensor(asset.data.default_joint_pos)[:, asset_cfg.joint_ids]
    return (joint_pos - default).clone().to(torch.float32)


def arm_joint_vel_obs(env: Any, asset_cfg: Any) -> Any:
    """Arm joint velocities (6, canonical order via the named SceneEntityCfg)."""
    asset = env.scene[asset_cfg.name]
    return as_tensor(asset.data.joint_vel)[:, asset_cfg.joint_ids].clone()


def ensure_arm_goal_buffers(env: Any) -> None:
    """Allocate per-env goal buffers on first use (zeros until the reset event resamples them)."""
    import torch

    if getattr(env, "arm_goal_q", None) is not None:
        return
    n = int(env.num_envs)
    device = env.device
    env.arm_goal_q = torch.zeros((n, 6), dtype=torch.float32, device=device)
    env.arm_goal_pos_b = torch.zeros((n, 3), dtype=torch.float32, device=device)
    env.arm_goal_rot_b = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).repeat(n, 1, 1)


def _as_env_ids(env_ids: Any, env: Any):
    import torch

    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=env.device, dtype=torch.long)


def resample_arm_goal(env: Any, env_ids: Any = None, npz_path: str = "") -> None:
    """Event term: sample one reachable pose per env and store its joint vector + FK TCP pose.

    Used as both a reset event (initial/reshuffled pose on episode reset) and an interval event
    (resampled every 3-6 s by EventTermCfg.interval_range_s from the YAML config).
    """
    import numpy as np
    import torch

    ensure_arm_goal_buffers(env)
    ids = _as_env_ids(env_ids, env)
    if ids.numel() == 0:
        return
    data = getattr(env, "_arm_pose_set_data", None)
    if data is None:
        path = Path(npz_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"reachable pose set npz not found: {path}. Generate it on the GPU box with "
                "policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py (Box A step in the runbook)."
            )
        with np.load(path) as loaded:
            data = {
                "poses": np.asarray(loaded["poses"], dtype=np.float32),
                "ee_positions": np.asarray(loaded["ee_positions"], dtype=np.float32),
            }
        if data["poses"].ndim != 2 or data["poses"].shape[1] != 6:
            raise ValueError(f"{path}: poses must have shape (N, 6), got {data['poses'].shape}")
        if data["poses"].shape[0] == 0:
            raise ValueError(f"{path}: reachable pose set is empty")
        env._arm_pose_set_data = data
    poses = torch.as_tensor(data["poses"], device=env.device, dtype=torch.float32)
    idx = torch.randint(0, poses.shape[0], (ids.numel(),), device=env.device)
    q_goal = poses[idx]
    # The npz stores joint poses + positions; orientation is the FK of the same joint pose.
    pos_goal, rot_goal = torch_ops.forward_kinematics(q_goal)
    env.arm_goal_q[ids] = q_goal
    env.arm_goal_pos_b[ids] = pos_goal.to(env.arm_goal_pos_b.dtype)
    env.arm_goal_rot_b[ids] = rot_goal.to(env.arm_goal_rot_b.dtype)


def arm_dcpc_obs(env: Any, asset_cfg: Any) -> Any:
    """5-D DCPC message built from FK of the measured arm joints and the sampled goal pose."""
    import torch

    ensure_arm_goal_buffers(env)
    asset = env.scene[asset_cfg.name]
    q = _arm_joint_pos(asset, asset_cfg).to(torch.float32)
    pos_cur, _ = torch_ops.forward_kinematics(q)
    jac = torch_ops.geometric_jacobian(q)
    goal_pos = env.arm_goal_pos_b.to(device=pos_cur.device, dtype=pos_cur.dtype)
    return torch_ops.dcpc_message(goal_pos, pos_cur, jac).to(torch.float32)


def manipulability_penalty_reward(
    env: Any,
    asset_cfg: Any,
    reference_manipulability: float,
    rho_critical: float,
    rho_soft: float,
    kappa: float,
    lam: float,
) -> Any:
    """HIT graded relative-manipulability penalty (positive; the reward weight in YAML is negative)."""
    import torch

    ref = float(reference_manipulability)
    if ref <= 0.0:
        raise ValueError(f"reference_manipulability must be > 0, got {ref}")
    asset = env.scene[asset_cfg.name]
    q = _arm_joint_pos(asset, asset_cfg).to(torch.float32)
    jac = torch_ops.geometric_jacobian(q)
    manip = torch_ops.yoshikawa_manipulability(jac)
    rho = manip / ref
    return torch_ops.graded_manipulability_penalty(
        rho, rho_critical=rho_critical, rho_soft=rho_soft, kappa=kappa, lam=lam
    ).to(torch.float32)


def base_tilt_penalty_reward(
    env: Any,
    tolerance_rad: float,
    enabled: bool = False,
    asset_name: str = "robot",
) -> Any:
    """Optional tilt-tolerance hinge ``max(|roll|,|pitch|)-tolerance``; zero when disabled (default)."""
    import torch

    asset = env.scene[asset_name]
    quat = as_tensor(asset.data.root_quat_w).to(torch.float32)
    if not enabled:
        return torch.zeros(quat.shape[0], device=quat.device, dtype=torch.float32)
    if float(tolerance_rad) < 0.0:
        raise ValueError("tolerance_rad must be >= 0")
    roll, pitch, _ = torch_ops.euler_xyz_from_quat_xyzw(quat)
    tilt = torch.maximum(roll.abs(), pitch.abs())
    return torch.clamp(tilt - float(tolerance_rad), min=0.0).to(torch.float32)


__all__ = [
    "arm_dcpc_obs",
    "arm_joint_pos_obs",
    "arm_joint_vel_obs",
    "base_tilt_penalty_reward",
    "ensure_arm_goal_buffers",
    "manipulability_penalty_reward",
    "resample_arm_goal",
]
