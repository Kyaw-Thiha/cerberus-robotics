"""Shared simulator-side Play-v2 setup for the P3b / P4-IK / carry scripts (CPU-import-safe).

Heavy imports (torch, gymnasium, Isaac Lab) happen only inside ``setup_play_v2`` so the
scripts' dry-run paths stay CPU-only. Simulator paths are UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
PLAY_TASK_SOURCE = (
    "policy.locomotion.plugins.jeplo_lab3.env.register:PLAY_TASK_ID_ARM_AWARE_V2"
)
DEFAULT_CAPABILITY = "configs/capabilities/jeplo_adapted.yaml"
# Parquet/HDF5 column constant (outputs/s19_status/il/inventory.md); verified against the runtime
# robot.joint_names order by resolve_arm_joint_indices before any replay runs.
ARM_JOINT_INDICES = (8, 13, 14, 15, 16, 17)


def resolve_arm_joint_indices(robot: Any) -> tuple[int, ...]:
    """Resolve joint1..joint6 indices from robot.joint_names by name; abort unless they match the constant."""
    from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS

    names = list(getattr(robot, "joint_names", None) or [])
    if not names:
        raise RuntimeError("robot.joint_names is unavailable; cannot resolve arm joints by name")
    missing = [str(n) for n in ARX5_ARM_JOINTS if str(n) not in [str(x) for x in names]]
    if missing:
        raise RuntimeError(f"robot.joint_names missing arm joints by name: {missing}")
    resolved = tuple(names.index(str(n)) for n in ARX5_ARM_JOINTS)
    if resolved != ARM_JOINT_INDICES:
        raise RuntimeError(
            f"arm joint indices resolved by name from robot.joint_names {list(resolved)} "
            f"!= expected parquet/action column constant {list(ARM_JOINT_INDICES)}; refusing to replay"
        )
    return resolved


def _load_pure_module(relative_path: str, name: str):
    path = _REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_play_task_id(task: str | None = None) -> str:
    """Play-v2 task id: explicit --task override, else lazy import from the env register."""
    if task is not None and str(task).strip():
        return str(task)
    from policy.locomotion.plugins.jeplo_lab3.env.register import (
        PLAY_TASK_ID_ARM_AWARE_V2,
    )

    return PLAY_TASK_ID_ARM_AWARE_V2


def patch_obs_commands(obs: Any, commands: Any, layout: Any, device: str) -> Any:
    """Overwrite command columns in every history frame while preserving policy/depth keys."""
    from policy.locomotion.plugins.jeplo_lab3.rl.eval import (
        eval_jeplo_lab3 as jeplo_eval,
    )

    if hasattr(obs, "keys") and "policy" in obs:
        patched = jeplo_eval._patch_obs_commands(obs["policy"], commands, layout, device)
        out = obs.clone() if hasattr(obs, "clone") else dict(obs)
        out["policy"] = patched
        return out
    return jeplo_eval._patch_obs_commands(obs, commands, layout, device)


def setup_play_v2(
    args: Any,
    *,
    arm_interface: str = "joint_targets",
) -> dict[str, Any]:
    """Build the Play-v2 env, load the v2 checkpoint and fixed capability commands."""
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.locomotion.eval import arm_eval_core as core
    from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout
    from policy.locomotion.plugins.jeplo_lab3.env import register as jeplo_env_register
    from policy.locomotion.plugins.jeplo_lab3.rl.eval import (
        eval_jeplo_lab3 as jeplo_eval,
    )

    if not hasattr(jeplo_env_register, "register_all"):
        raise RuntimeError("jeplo_lab3 env register lacks register_all")
    jeplo_env_register.register_all()
    task_id = resolve_play_task_id(getattr(args, "task", None))
    try:
        gym.spec(task_id)
    except Exception as exc:
        raise RuntimeError(f"Gym task id {task_id!r} is not registered") from exc
    if arm_interface not in ("ik", "joint_targets"):
        raise ValueError(f"unknown arm_interface {arm_interface!r}")

    env_cfg = load_env_cfg(task_id)
    num_envs = int(args.num_episodes)
    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = num_envs
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = num_envs
    else:
        raise ValueError("env cfg exposes neither scene.num_envs nor num_envs")
    env_cfg.seed = int(args.seed)
    if getattr(args, "device", None):
        env_cfg.sim.device = str(args.device)
    if not hasattr(env_cfg, "arm_interface"):
        raise ValueError(f"{task_id!r} env cfg has no arm_interface field")
    env_cfg.arm_interface = arm_interface
    # Replay drives the arm itself: disable the random reachable-pose resampling events.
    for event in ("arm_pose_goal_reset", "arm_pose_goal_interval"):
        if hasattr(env_cfg, "events") and hasattr(env_cfg.events, event):
            setattr(env_cfg.events, event, None)

    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    layout = arm_aware_layout()
    cfg = jeplo_eval._CONFIG.load_config()
    cfg["observation"]["arm_aware"] = True
    device = str(getattr(args, "device", None) or getattr(raw_env, "device", "cuda:0"))
    if "cuda" in device and not torch.cuda.is_available():
        print(f"[play_v2_harness] requested device {device} but CUDA is unavailable; using cpu", flush=True)
        device = "cpu"

    obs = env.get_observations()
    policy_obs, _ = jeplo_eval._JepoInferencePolicy._obs_and_depth(None, obs, None)
    if int(policy_obs.shape[1]) != int(layout.observation_space):
        raise ValueError(
            f"Play-v2 observation dim {policy_obs.shape[1]} != layout {layout.observation_space}"
        )
    policy, estimator, update_interval = jeplo_eval._load_jepo_policy(
        str(args.checkpoint), layout, cfg, device
    )
    inference = jeplo_eval._JepoInferencePolicy(policy, estimator, update_interval, device)
    capability = core.load_capability(args.capability_config)
    command_np = core.sample_capability_commands(num_envs, capability, seed=int(args.seed))
    torch_device = getattr(raw_env, "device", device)
    commands = torch.as_tensor(command_np, device=torch_device, dtype=torch.float32)
    jeplo_eval._apply_fixed_commands(raw_env, commands)
    obs = patch_obs_commands(obs, commands, layout, torch_device)
    control_dt = float(getattr(env_cfg.sim, "dt", 0.005)) * int(getattr(env_cfg, "decimation", 4))
    robot = raw_env._robot if hasattr(raw_env, "_robot") else raw_env.scene["robot"]
    arm_joint_indices = resolve_arm_joint_indices(robot)
    return {
        "task_id": task_id,
        "arm_joint_indices": arm_joint_indices,
        "env": env,
        "raw_env": raw_env,
        "robot": robot,
        "layout": layout,
        "inference": inference,
        "commands": commands,
        "obs": obs,
        "device": device,
        "torch_device": torch_device,
        "control_dt": control_dt,
        "env_cfg": env_cfg,
        "jeplo_eval": jeplo_eval,
    }


__all__ = [
    "ARM_JOINT_INDICES",
    "DEFAULT_CAPABILITY",
    "PLAY_TASK_SOURCE",
    "patch_obs_commands",
    "resolve_arm_joint_indices",
    "resolve_play_task_id",
    "setup_play_v2",
]
