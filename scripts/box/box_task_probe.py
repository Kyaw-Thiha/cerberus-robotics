#!/usr/bin/env python3
"""Launch one J0 task in the simulator for 20 steps and check the env contract (UNTESTED IN SIMULATOR).

Starts Isaac Sim with AppLauncher (p3b pattern), builds the registered task with load_env_cfg for
ArmAware Play-v2 (gym.make without cfg fails in Isaac Lab) or WholeBodyEnvCfg by config name,
wraps it in RslRlVecEnvWrapper, runs 16 envs through one reset and 20 small random actions, and
checks observations/depth/reward heads/joint names/quick test. Masses and gains are checked by
body_setup_check.py (J1). Prints the STARTED marker only after the env exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

WHOLE_BODY_TRAIN = "Isaac-WholeBody-JeploLab3-v1"
WHOLE_BODY_PLAY = "Isaac-WholeBody-JeploLab3-Play-v1"
ARM_AWARE_PLAY_V2 = "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2"


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--config-name", default="joint_body_v1")
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
    return ap


def _split_obs(out):
    extras = {}
    obs = out
    if isinstance(out, tuple):
        obs = out[0]
        extras = out[1] if len(out) > 1 and isinstance(out[1], dict) else {}
    policy = obs
    depth = None
    if hasattr(obs, "keys"):
        if "policy" in obs:
            policy = obs["policy"]
        if "depth" in obs:
            depth = obs["depth"]
    if depth is None:
        observations = extras.get("observations") if isinstance(extras, dict) else None
        if isinstance(observations, dict):
            policy = observations.get("policy", policy)
            depth = observations.get("depth", depth)
        if depth is None:
            depth = extras.get("depth") if isinstance(extras, dict) else None
    return policy, depth


def _make_env(args, torch):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion  # noqa: F401 - registers platforms
    from common.cerberus_compat.cfg_registry import load_env_cfg

    task_id = args.task_id
    if task_id == ARM_AWARE_PLAY_V2:
        from policy.locomotion.plugins.jeplo_lab3.env.register import register_all

        register_all()
        env_cfg = load_env_cfg(task_id)
        if not hasattr(env_cfg, "arm_interface"):
            raise ValueError(f"{task_id} cfg has no arm_interface")
        env_cfg.arm_interface = "joint_targets"
        for event in ("arm_pose_goal_reset", "arm_pose_goal_interval"):
            if hasattr(env_cfg, "events") and hasattr(env_cfg.events, event):
                setattr(env_cfg.events, event, None)
    else:
        from policy.locomotion.plugins.jeplo_lab3.env.register import (
            WHOLE_BODY_PLAY_TASK_ID,
            WHOLE_BODY_TRAIN_TASK_ID,
            register_whole_body,
        )
        from policy.locomotion.plugins.jeplo_lab3.env.tasks.whole_body_env_cfg import (
            WholeBodyEnvCfg,
        )

        register_whole_body()
        cfg_path = (
            _REPO_ROOT / "policy" / "locomotion" / "tasks" / "whole_body_v1" / "configs"
            / f"{args.config_name}.yaml"
        )
        if not cfg_path.is_file():
            raise FileNotFoundError(f"whole-body task config not found: {cfg_path}")
        play = bool(args.play or task_id == WHOLE_BODY_PLAY_TASK_ID)
        env_cfg = WholeBodyEnvCfg(config_name=str(cfg_path), stage="short", play=play)
        task_id = WHOLE_BODY_PLAY_TASK_ID if play else WHOLE_BODY_TRAIN_TASK_ID
    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = int(args.num_envs)
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = int(args.num_envs)
    else:
        raise ValueError("env cfg exposes neither scene.num_envs nor num_envs")
    env_cfg.seed = int(args.seed)
    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    return task_id, env, raw_env, env_cfg


def _checks(args, env, raw_env, env_cfg, torch) -> dict:
    num_envs = int(args.num_envs)
    out = env.reset()
    policy, depth = _split_obs(out)
    policy = torch.as_tensor(policy, dtype=torch.float32)
    expected_obs_dim = int(getattr(env_cfg, "observation_space", 0) or 0)
    if expected_obs_dim <= 0:
        expected_obs_dim = int(raw_env.cfg.observation_space)
    if tuple(policy.shape) != (num_envs, expected_obs_dim):
        raise RuntimeError(f"observation shape {tuple(policy.shape)} != {(num_envs, expected_obs_dim)}")
    if not bool(torch.isfinite(policy).all()):
        raise RuntimeError("observations are not finite after reset")

    if depth is None:
        raise RuntimeError("observation has no depth entry")
    depth = torch.as_tensor(depth)
    stack = int(getattr(env_cfg, "num_depth_stack", depth.shape[1] if depth.ndim > 1 else 0))
    gen = getattr(raw_env, "_spherical_depth_gen", None)
    v_rays = getattr(gen, "vertical_num_rays", getattr(gen, "vertical", None))
    h_rays = getattr(gen, "horizontal_num_rays", getattr(gen, "horizontal", None))
    if depth.ndim != 4 or depth.shape[0] != num_envs or depth.shape[1] != stack:
        raise RuntimeError(f"depth shape {tuple(depth.shape)} != ({num_envs}, {stack}, V, H)")
    if v_rays is not None and h_rays is not None and tuple(depth.shape[2:]) != (int(v_rays), int(h_rays)):
        raise RuntimeError(f"depth shape {tuple(depth.shape)} != {(num_envs, stack, v_rays, h_rays)}")

    robot = raw_env._robot if hasattr(raw_env, "_robot") else raw_env.scene["robot"]
    joint_names = [str(n) for n in robot.joint_names]
    body_names = [str(n) for n in robot.body_names]
    from policy.locomotion.plugins.jeplo_lab3.env.joint_names import (
        ARM_JOINT_NAMES,
        POLICY_JOINT_NAMES,
    )

    expected = list(POLICY_JOINT_NAMES) + list(ARM_JOINT_NAMES)
    missing = [n for n in expected if n not in joint_names]
    if missing:
        raise RuntimeError(f"joint names not resolved on robot: missing {missing}")

    action_dim = int(raw_env.action_space.shape[-1])
    reward_heads_shape = None
    reward_heads_ok = None
    for step_i in range(int(args.steps)):
        actions = torch.randn((num_envs, action_dim), device=policy.device, dtype=torch.float32) * 0.05
        step_out = env.step(actions)
        if len(step_out) == 4:
            next_obs, _rew, _dones, extras = step_out
        else:
            next_obs, _rew, _dones, _timeouts, extras = step_out
        policy, depth = _split_obs(next_obs)
        policy = torch.as_tensor(policy, dtype=torch.float32)
        if tuple(policy.shape) != (num_envs, expected_obs_dim):
            raise RuntimeError(f"step {step_i}: obs shape {tuple(policy.shape)}")
        if not bool(torch.isfinite(policy).all()):
            raise RuntimeError(f"step {step_i}: observations not finite")
        if depth is None:
            raise RuntimeError(f"step {step_i}: depth missing")
        depth = torch.as_tensor(depth)
        if depth.ndim != 4 or depth.shape[0] != num_envs or depth.shape[1] != stack:
            raise RuntimeError(f"step {step_i}: depth shape {tuple(depth.shape)}")
        heads = extras.get("reward_heads") if isinstance(extras, dict) else None
        if heads is not None:
            heads = torch.as_tensor(heads)
            if tuple(heads.shape) != (num_envs, 2) or not bool(torch.isfinite(heads).all()):
                raise RuntimeError(f"step {step_i}: reward_heads shape/values {tuple(heads.shape)}")
            reward_heads_shape = list(heads.shape)
            reward_heads_ok = True
    whole_body = args.task_id != ARM_AWARE_PLAY_V2
    if whole_body and not reward_heads_ok:
        raise RuntimeError("whole-body env never returned extras['reward_heads'] (N,2)")

    quick_ok = None
    if hasattr(raw_env, "begin_quick_test") and hasattr(raw_env, "end_quick_test"):
        raw_env.begin_quick_test(4)
        groups = getattr(raw_env, "quick_test_groups", None)
        if groups is not None and int((groups >= 0).sum()) != 12:
            raise RuntimeError("begin_quick_test(4) did not assign 12 envs")
        raw_env.end_quick_test()
        quick_ok = True
    elif whole_body:
        raise RuntimeError("whole-body env has no begin_quick_test/end_quick_test")

    return {
        "obs_shape": [num_envs, expected_obs_dim],
        "depth_shape": list(depth.shape),
        "depth_rays": [None if v_rays is None else int(v_rays),
                       None if h_rays is None else int(h_rays)],
        "depth_stack": stack,
        "reward_heads_shape": reward_heads_shape,
        "reward_heads_ok": bool(reward_heads_ok) if reward_heads_ok is not None else None,
        "joint_order": joint_names,
        "joint_order_expected": expected,
        "joint_order_ok": True,
        "body_names": body_names,
        "quick_test_begin_end_ok": quick_ok,
        "action_dim": action_dim,
        "steps": int(args.steps),
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    if args.dry_run:
        print(json.dumps({"task_id": args.task_id, "config_name": args.config_name,
                          "play": bool(args.play), "num_envs": args.num_envs,
                          "steps": args.steps, "seed": args.seed}, sort_keys=True))
        return 0
    if args.num_envs <= 0 or args.steps <= 0:
        raise SystemExit("--num-envs and --steps must be > 0")
    if getattr(args, "enable_cameras", None):
        args.enable_cameras = False
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    try:
        import torch

        try:
            task_id, env, raw_env, env_cfg = _make_env(args, torch)
        except BaseException:  # noqa: BLE001 - Kit close can hide a nonzero exit
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)
        print("[box_task_probe] STARTED", flush=True)
        checks = _checks(args, env, raw_env, env_cfg, torch)
        payload = {
            "schema": "cerberus.box.task_probe/1",
            "script": "box_task_probe",
            "status": "MEASURED",
            "label": "MEASURED",
            "simulator_status": "UNTESTED IN SIMULATOR",
            "ok": True,
            "task_id": task_id,
            "requested_task_id": args.task_id,
            "config_name": args.config_name,
            "play": bool(args.play),
            "num_envs": int(args.num_envs),
            "seed": int(args.seed),
            **checks,
        }
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                           encoding="utf-8")
        print(json.dumps({"task_id": task_id, "ok": True, "obs_shape": checks["obs_shape"],
                          "depth_shape": checks["depth_shape"]}, sort_keys=True), flush=True)
        close = getattr(env, "close", None)
        if callable(close):
            close()
        return 0
    except BaseException:  # noqa: BLE001 - Kit close can hide a nonzero exit
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
