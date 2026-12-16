# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Reset events adapted to the Lab 3.0 DirectRLEnv / GO2_ARX5 port.

UNTESTED IN SIMULATOR.  Imports isaaclab/torch lazily inside functions so CPU tests can import the
module.  Changes vs JEPLO:
- root writers use the Lab 3.0 ``*_index`` methods (old names are deprecated aliases),
- root state / quaternion fields are read through ``as_tensor(...)`` (ProxyArray -> .torch in 3.0),
- orientations stay xyzw throughout (default root_state is xyzw in Lab 3.0; math_utils is xyzw).
"""

from __future__ import annotations

from common.cerberus_compat.isaac_data import as_tensor


def _env_id_tensor(env, env_ids):
    import torch

    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=env.device, dtype=torch.long)


def nominal_base_mass_from_event(event_manager, base_body_id: int, num_envs: int, device: str):
    """Nominal base-body mass snapshot owned by the startup mass-randomization event term.

    Lab 3.0 ``mdp.randomize_rigid_body_mass`` (class term) clones the pre-randomization
    ``asset.data.body_mass`` into ``self.default_mass`` on its first call (startup event).
    Returns ``(num_envs, 1)`` tensor or ``None`` when the term is absent (e.g. Play cfg).
    """
    import torch

    if event_manager is None:
        return None
    try:
        term_cfg = event_manager.get_term_cfg("randomize_rigid_body_mass_base")
    except (ValueError, KeyError):
        return None
    func = getattr(term_cfg, "func", None)
    default_mass = getattr(func, "default_mass", None)
    if default_mass is None:
        return None
    nominal = as_tensor(default_mass)
    nominal = torch.as_tensor(nominal, device=device)
    if nominal.ndim != 2 or nominal.shape[0] != int(num_envs):
        raise ValueError(
            f"mass-event default_mass shape {tuple(nominal.shape)} != ({int(num_envs)}, num_bodies)"
        )
    return nominal[:, int(base_body_id) : int(base_body_id) + 1].clone()


def randomize_motor_zero_offset(env, env_ids=None, offset_range=(-0.035, 0.035)) -> None:
    """Apply RobotLab's per-joint motor zero-offset distribution (policy leg joints, action order)."""
    import isaaclab.utils.math as math_utils
    import torch

    ids = _env_id_tensor(env, env_ids)
    if ids.numel() == 0:
        return
    if not hasattr(env, "_motor_zero_offset") or env._motor_zero_offset is None:
        env._motor_zero_offset = torch.zeros(env.num_envs, env._num_actions, device=env.device)
    env._motor_zero_offset[ids] = math_utils.sample_uniform(
        offset_range[0],
        offset_range[1],
        (ids.numel(), env._num_actions),
        env.device,
    )


def reset_root_state_uniform(env, env_ids, pose_range: dict, velocity_range: dict) -> None:
    """Apply RobotLab's root reset distribution around this task's spawn anchors."""
    import isaaclab.utils.math as math_utils
    import torch

    ids = _env_id_tensor(env, env_ids)
    if ids.numel() == 0:
        return
    robot = env._robot
    # default_root_state is a deprecated alias; compose the non-deprecated default pose + vel.
    default_root_state = torch.cat(
        [as_tensor(robot.data.default_root_pose), as_tensor(robot.data.default_root_vel)], dim=-1
    )
    root_states = default_root_state[ids].clone()

    root_states[:, :2] = env._env_goals[ids, 0, :2]
    root_states[:, 2] = env._env_goals[ids, 0, 2] + 0.4
    direct_resets = env._direct_command_terrain_mask[ids]
    direct_env_ids = ids[direct_resets]
    if direct_env_ids.numel() > 0:
        origins = env._terrain.env_origins
        root_states[direct_resets, :2] = origins[direct_env_ids, :2]
        root_states[direct_resets, 2] = origins[direct_env_ids, 2] + 0.4

    pose_ranges = torch.tensor(
        [pose_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
        device=env.device,
        dtype=torch.float32,
    )
    pose_samples = math_utils.sample_uniform(
        pose_ranges[:, 0], pose_ranges[:, 1], (ids.numel(), 6), env.device
    )
    waypoint_resets = env._waypoint_command_terrain_mask[ids]
    pose_samples[waypoint_resets, :3] = 0.0
    pose_samples[waypoint_resets, 5] = 0.0
    positions = root_states[:, :3] + pose_samples[:, :3]
    orientation_delta = math_utils.quat_from_euler_xyz(
        pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5]
    )
    # Lab 3.0: root_states[:, 3:7] and orientation_delta are both xyzw
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientation_delta)

    velocity_ranges = torch.tensor(
        [velocity_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")],
        device=env.device,
        dtype=torch.float32,
    )
    velocity_samples = math_utils.sample_uniform(
        velocity_ranges[:, 0], velocity_ranges[:, 1], (ids.numel(), 6), env.device
    )
    velocities = root_states[:, 7:13] + velocity_samples

    root_pose = torch.cat([positions, orientations], dim=-1)
    if hasattr(robot, "write_root_pose_to_sim_index"):
        robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=velocities, env_ids=ids)
    else:  # Lab 2.x fallback
        robot.write_root_pose_to_sim(root_pose, env_ids=ids)
        robot.write_root_velocity_to_sim(velocities, env_ids=ids)


__all__ = ["randomize_motor_zero_offset", "reset_root_state_uniform"]
