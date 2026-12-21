#!/usr/bin/env python3
"""Probe P4: v2 on replayed scripted arm joint trajectories through the joint-target interface.

256 episodes per condition: cond1 no force; cond2 a 20 N horizontal EE force with random direction
applied for 2 s starting at a random time in 5-15 s. Reports no-fall with Wilson 95% CI and base
tilt percentiles. ``--dry-run`` prints the plan on CPU; simulator path UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

PLAY_TASK = "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2"
DEFAULT_CAPABILITY = "configs/capabilities/jeplo_adapted.yaml"
# joint_pos runtime order (inventory §2): arm joint1..joint6 at 8,13,14,15,16,17.
ARM_JOINT_INDICES = (8, 13, 14, 15, 16, 17)


def extract_arm_joint_trajectory(joint_pos: np.ndarray, arm_indices: tuple[int, ...] = ARM_JOINT_INDICES) -> np.ndarray:
    """Arm joint positions (T, 6) from a recorded (T, 20) joint_pos array."""
    arr = np.asarray(joint_pos, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] <= max(arm_indices):
        raise ValueError(f"joint_pos must be (T, >= {max(arm_indices) + 1}), got {arr.shape}")
    return arr[:, list(arm_indices)]


def tile_trajectories(trajectories: list[np.ndarray], num_envs: int, steps: int) -> np.ndarray:
    """(steps, num_envs, 6) replay targets cycling demos and holding the last value when short."""
    if not trajectories:
        raise ValueError("at least one demo trajectory is required")
    out = np.zeros((int(steps), int(num_envs), 6), dtype=np.float64)
    for env_id in range(int(num_envs)):
        traj = np.asarray(trajectories[env_id % len(trajectories)], dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] != 6:
            raise ValueError(f"trajectory must be (T, 6), got {traj.shape}")
        n = traj.shape[0]
        idx = np.minimum(np.arange(int(steps)), n - 1)
        out[:, env_id, :] = traj[idx]
    return out


def load_hdf5_arm_trajectories(hdf5_path: str | Path) -> list[np.ndarray]:
    """Read every ``data/demo_N/obs/joint_pos`` and return its (T, 6) arm trajectory (h5py lazy)."""
    import h5py

    trajs: list[np.ndarray] = []
    with h5py.File(str(hdf5_path), "r") as fh:
        data = fh.get("data")
        if data is None:
            raise ValueError(f"{hdf5_path}: missing data group")
        def _num(name: str) -> int:
            try:
                return int(name.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                return 0

        for demo_name in sorted(data.keys(), key=_num):
            group = data[demo_name]
            if "obs/joint_pos" not in group or "actions" not in group:
                continue
            raw = group["obs/joint_pos"][()]
            if getattr(raw, "ndim", 0) == 2 and raw.shape[0] > 1:
                trajs.append(extract_arm_joint_trajectory(raw))
    if not trajs:
        raise ValueError(f"{hdf5_path}: no demo obs/joint_pos trajectories found")
    return trajs


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "probe": "P4",
        "status": "DRY_RUN",
        "task": PLAY_TASK,
        "arm_interface": "joint_target",
        "arm_joint_indices": list(ARM_JOINT_INDICES),
        "hdf5": str(args.hdf5),
        "checkpoint": str(args.checkpoint),
        "conditions": {k: dict(v) for k, v in common.P4_CONDITIONS.items()},
        "defaults": dict(common.P4_DEFAULTS),
        "label": "UNTESTED IN SIMULATOR",
    }


def _episode_force_steps(args: argparse.Namespace, control_dt: float, condition: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cond = common.P4_CONDITIONS[condition]
    if float(cond["force_n"]) <= 0.0:
        zeros = np.zeros(int(args.num_episodes), dtype=np.int64)
        return zeros, zeros, np.zeros(int(args.num_episodes))
    return common.force_windows(
        int(args.num_episodes), control_dt,
        start_s=tuple(cond["start_s"]), duration_s=float(cond["duration_s"]), seed=int(args.seed),
    )


def _run_condition(args: argparse.Namespace, condition: str, targets: np.ndarray) -> dict[str, Any]:
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion
    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import (
        check_checkpoint_format,
        make_runner,
    )
    from policy.locomotion.eval import arm_eval_core as core
    from policy.locomotion.tasks.arm_aware_v2.env_cfg import configure_arm_interface

    env_cfg = load_env_cfg(PLAY_TASK)
    num_envs = int(args.num_episodes)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = int(args.seed)
    if getattr(args, "device", None):
        env_cfg.sim.device = str(args.device)
    configure_arm_interface(env_cfg, "joint_target")
    for event in ("arm_pose_goal_reset", "arm_pose_goal_interval"):
        if hasattr(env_cfg.events, event):
            setattr(env_cfg.events, event, None)
    env = gym.make(PLAY_TASK, cfg=env_cfg)
    raw_env = env.unwrapped
    agent_cfg = load_agent_cfg(PLAY_TASK)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))
    device = str(raw_env.device)
    check_checkpoint_format(str(args.checkpoint))
    runner = make_runner(env, agent_cfg, log_dir=None, device=device)
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=device)

    capability = core.load_capability(args.capability_config)
    command_np = core.sample_capability_commands(num_envs, capability, seed=int(args.seed))
    torch_device = getattr(raw_env, "device", device)
    commands = torch.as_tensor(command_np, device=torch_device, dtype=torch.float32)
    command_term = raw_env.command_manager.get_term("base_velocity")

    def apply_commands() -> None:
        command_term.vel_command_b[:, :3] = commands

    obs = env.get_observations()
    apply_commands()
    obs = env.get_observations()

    robot = raw_env.scene["robot"]
    control_dt = float(getattr(env_cfg.sim, "dt", 0.005)) * int(getattr(env_cfg, "decimation", 4))
    start_steps, end_steps, angles = _episode_force_steps(args, control_dt, condition)
    force_n = float(common.P4_CONDITIONS[condition]["force_n"])
    force_vecs = common.horizontal_force_vectors(angles, force_n)
    body_ids, _ = robot.find_bodies(".*eef.*")
    if not body_ids:
        body_ids = [0]
    eef_body = int(body_ids[0])
    zero_forces = np.zeros((num_envs, 1, 3), dtype=np.float32)

    root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
    root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
    initial_z = root_z.copy()
    tilt = common.tilt_deg_from_quat_xyzw(root_q)
    fallen = common.fall_flags(root_z, tilt, initial_z=initial_z)
    max_tilt = tilt.copy()
    steps = int(args.steps)
    with torch.inference_mode():
        for step in range(steps):
            apply_commands()
            if step < targets.shape[0]:
                raw_env.arm_goal_q.copy_(torch.as_tensor(targets[step], device=raw_env.device, dtype=torch.float32))
            if force_n > 0.0:
                active = (step >= start_steps) & (step < end_steps)
                forces = np.where(active[:, None], force_vecs, 0.0).astype(np.float32)
                f_t = torch.as_tensor(forces, device=raw_env.device, dtype=torch.float32).unsqueeze(1)
                t_t = torch.zeros_like(f_t)
                robot.set_external_force_and_torque(f_t, t_t, body_ids=[eef_body], env_ids=torch.arange(num_envs, device=raw_env.device))
                if hasattr(robot, "write_data_to_sim"):
                    robot.write_data_to_sim()
            actions = policy(obs)
            obs, _rew, dones, extras = env.step(actions)
            if force_n > 0.0:
                # Clear external force after the physics step so it is only applied in its window.
                f_zero = torch.as_tensor(zero_forces, device=raw_env.device, dtype=torch.float32)
                robot.set_external_force_and_torque(f_zero, torch.zeros_like(f_zero), body_ids=[eef_body], env_ids=torch.arange(num_envs, device=raw_env.device))
            apply_commands()
            root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
            root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
            tilt = common.tilt_deg_from_quat_xyzw(root_q)
            max_tilt = np.maximum(max_tilt, tilt)
            fallen |= common.fall_flags(root_z, tilt, initial_z=initial_z)
    env.close()
    no_fall = int((~fallen).sum())
    summary = common.wilson_summary(no_fall, num_envs)
    return {
        "condition": condition,
        "force": dict(common.P4_CONDITIONS[condition]),
        "env_episodes": num_envs,
        "steps": steps,
        "control_dt_s": control_dt,
        "no_fall_rate": summary["rate"],
        "wilson_ci_95": [summary["wilson_lo"], summary["wilson_hi"]],
        "tilt_percentiles_deg": common.tilt_percentiles(max_tilt),
        "force_active_steps_range": [int(start_steps.min()), int(end_steps.max())] if force_n > 0 else [0, 0],
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--checkpoint", required=True, help="arm-aware v2 checkpoint (model_<it>.pt)")
    ap.add_argument("--hdf5", required=True, help="205-demo pick_place HDF5 with obs/joint_pos")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--capability-config", default=DEFAULT_CAPABILITY)
    ap.add_argument("--seed", type=int, default=int(common.P4_DEFAULTS["seed"]))
    ap.add_argument("--num-episodes", type=int, default=int(common.P4_DEFAULTS["num_episodes"]))
    ap.add_argument("--steps", type=int, default=int(common.P4_DEFAULTS["steps"]))
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)  # no cameras: RTX renderer stalls under --headless
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    ap = build_parser(add_launcher=not cpu_only)
    args = ap.parse_args(argv)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trajectories = load_hdf5_arm_trajectories(args.hdf5)
    targets = tile_trajectories(trajectories, int(args.num_episodes), int(args.steps))
    names = args.conditions or list(common.P4_CONDITION_ORDER)
    args.enable_cameras = False
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    results = []
    rc = 0
    try:
        for condition in names:
            if condition not in common.P4_CONDITIONS:
                raise SystemExit(f"unknown P4 condition {condition!r}")
            t0 = time.monotonic()
            row = _run_condition(args, condition, targets)
            row["wall_clock_s"] = time.monotonic() - t0
            results.append(row)
            common.write_json(out_dir / f"p4_{condition}.json", row)
            print(f"[probe_p4] {condition}: no_fall={row['no_fall_rate']:.4f} CI={row['wilson_ci_95']}", flush=True)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    common.write_json(out_dir / "p4_summary.json",
                      {"probe": "P4", "status": "MEASURED" if rc == 0 else "FAILED",
                       "num_demo_trajectories": len(trajectories), "conditions": results})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
