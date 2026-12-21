#!/usr/bin/env python3
"""Probe P4: v2 on replayed scripted arm joint trajectories through the joint-target interface.

256 episodes per condition: cond1 no force; cond2 a 20 N horizontal EE force with random direction
applied for 2 s starting at a random time in 5-15 s; cond3_gaussian_arm ("training env, no bridge"):
128 episodes, no force, untrained Gaussian absolute arm joint targets std 1.0 (same draw as P3)
injected into the same Play-v2 JointTargets training env. Reports no-fall with Wilson 95% CI and
base tilt percentiles. ``--dry-run`` prints the plan on CPU; simulator path UNTESTED IN SIMULATOR.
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


def resolve_p4_condition(
    condition: str,
    *,
    num_episodes: int | None = None,
    steps: int | None = None,
    seed: int = 42,
    arm_action_std: float | None = None,
) -> dict[str, Any]:
    """Resolve a P4 condition into its effective episode/step/action/force parameters."""
    if condition not in common.P4_CONDITIONS:
        raise ValueError(f"unknown P4 condition {condition!r}")
    cond = common.P4_CONDITIONS[condition]
    arm_action = str(cond.get("arm_action", "scripted_demo"))
    std_default = float(cond.get("arm_action_std", 1.0)) if arm_action == "gaussian" else None
    std = float(arm_action_std) if arm_action_std is not None and arm_action == "gaussian" else std_default
    return {
        "condition": condition,
        "num_episodes": int(
            num_episodes if num_episodes is not None
            else cond.get("num_episodes", common.P4_DEFAULTS["num_episodes"])
        ),
        "steps": int(
            steps if steps is not None else cond.get("steps", common.P4_DEFAULTS["steps"])
        ),
        "seed": int(seed),
        "force_n": float(cond.get("force_n", 0.0)),
        "duration_s": float(cond.get("duration_s", 0.0)),
        "start_s": tuple(float(v) for v in cond.get("start_s", (0.0, 0.0))),
        "arm_action": arm_action,
        "arm_action_std": std,
        "gaussian_arm": arm_action == "gaussian",
        "label": str(cond.get("label", "")),
    }


def build_condition_targets(
    resolved: dict[str, Any], trajectories: list[np.ndarray] | None = None
) -> np.ndarray:
    """(steps, envs, 6) arm targets for a resolved condition: Gaussian or replayed demo trajectories."""
    if resolved["gaussian_arm"]:
        return common.sample_gaussian_arm_targets(
            int(resolved["seed"]),
            int(resolved["num_episodes"]),
            int(resolved["steps"]),
            std=float(resolved["arm_action_std"]),
        )
    if not trajectories:
        raise ValueError("scripted-demo conditions require at least one demo trajectory")
    return tile_trajectories(
        trajectories, int(resolved["num_episodes"]), int(resolved["steps"])
    )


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
        "resolved_conditions": {
            name: resolve_p4_condition(
                name,
                num_episodes=args.num_episodes,
                steps=args.steps,
                seed=args.seed,
                arm_action_std=args.arm_action_std,
            )
            for name in (args.conditions or common.P4_CONDITION_ORDER)
        },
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


def _set_ee_force(raw_env, robot, eef_body: int, forces_t: Any) -> None:
    """Apply world-frame forces (N,1,3) at one body on every env; clear when forces are zero."""
    import torch

    env_ids = torch.arange(int(raw_env.num_envs), device=raw_env.device)
    torques = torch.zeros_like(forces_t)
    composer = getattr(robot, "permanent_wrench_composer", None)
    if composer is not None and hasattr(composer, "set_forces_and_torques_index"):
        composer.set_forces_and_torques_index(
            forces=forces_t, torques=torques, body_ids=[int(eef_body)], env_ids=env_ids, is_global=True
        )
    else:
        # Deprecated Lab 3.0 fallback; is_global=True keeps the horizontal world-frame direction.
        robot.set_external_force_and_torque(
            forces_t, torques, body_ids=[int(eef_body)], env_ids=env_ids, is_global=True
        )
    if hasattr(robot, "write_data_to_sim"):
        robot.write_data_to_sim()


def _patch_obs_commands(obs: Any, commands: Any, layout: Any, device: str) -> Any:
    """Overwrite command columns in every history frame while preserving policy/depth keys."""
    from policy.locomotion.plugins.jeplo_lab3.rl.eval import (
        eval_jeplo_lab3 as jeplo_eval,
    )

    if hasattr(obs, "keys") and "policy" in obs:
        patched = jeplo_eval._patch_obs_commands(obs["policy"], commands, layout, device)
        out = obs.clone() if hasattr(obs, "clone") else dict(obs)  # TensorDict iteration walks the batch dim, not keys
        out["policy"] = patched
        return out
    return jeplo_eval._patch_obs_commands(obs, commands, layout, device)


def _run_condition(args: argparse.Namespace, condition: str, targets: np.ndarray) -> dict[str, Any]:
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import TCP_BODY_NAME
    from policy.locomotion.eval import arm_eval_core as core
    from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout
    from policy.locomotion.plugins.jeplo_lab3.env import register as jeplo_env_register
    from policy.locomotion.plugins.jeplo_lab3.rl.eval import (
        eval_jeplo_lab3 as jeplo_eval,
    )

    # Register the JEPLO plugin tasks (same registration import P2 uses after AppLauncher).
    if hasattr(jeplo_env_register, "register_all"):
        jeplo_env_register.register_all()
    try:
        gym.spec(PLAY_TASK)
    except Exception as exc:
        raise RuntimeError(
            f"Gym task id {PLAY_TASK!r} is not registered. Registered JEPLO ids: "
            f"{getattr(jeplo_env_register, 'TASK_IDS', ())}"
        ) from exc

    env_cfg = load_env_cfg(PLAY_TASK)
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
        raise ValueError(f"{PLAY_TASK!r} env cfg has no arm_interface field")
    env_cfg.arm_interface = "joint_targets"
    # P4 replays demo targets into arm_goal_q every control step: disable random goal resampling.
    for event in ("arm_pose_goal_reset", "arm_pose_goal_interval"):
        if hasattr(env_cfg, "events") and hasattr(env_cfg.events, event):
            setattr(env_cfg.events, event, None)

    env = gym.make(PLAY_TASK, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    layout = arm_aware_layout()
    cfg = jeplo_eval._CONFIG.load_config()
    cfg["observation"]["arm_aware"] = True
    device = str(getattr(args, "device", None) or getattr(raw_env, "device", "cuda:0"))
    if "cuda" in device and not torch.cuda.is_available():
        print(f"[probe_p4] requested device {device} but CUDA is unavailable; using cpu", flush=True)
        device = "cpu"

    obs = env.get_observations()
    policy_obs, _ = jeplo_eval._JepoInferencePolicy._obs_and_depth(None, obs, None)
    if int(policy_obs.shape[1]) != int(layout.observation_space):
        raise ValueError(
            f"Task {PLAY_TASK!r} observation dim {policy_obs.shape[1]} != layout {layout.observation_space}"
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
    obs = _patch_obs_commands(obs, commands, layout, torch_device)

    robot = raw_env._robot if hasattr(raw_env, "_robot") else raw_env.scene["robot"]
    control_dt = float(getattr(env_cfg.sim, "dt", 0.005)) * int(getattr(env_cfg, "decimation", 4))
    start_steps, end_steps, angles = _episode_force_steps(args, control_dt, condition)
    force_n = float(common.P4_CONDITIONS[condition]["force_n"])
    force_vecs = common.horizontal_force_vectors(angles, force_n)
    body_ids, _ = robot.find_bodies(TCP_BODY_NAME)
    if len(body_ids) != 1:
        raise RuntimeError(f"expected one TCP body {TCP_BODY_NAME!r}, got {body_ids}")
    eef_body = int(body_ids[0])
    zero_forces = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=torch_device)

    root_z = as_tensor(robot.data.root_pos_w)[:, 2].detach().cpu().numpy().astype(np.float64)
    root_q = as_tensor(robot.data.root_quat_w).detach().cpu().numpy().astype(np.float64)
    initial_z = root_z.copy()
    tilt = common.tilt_deg_from_quat_xyzw(root_q)
    fallen = common.fall_flags(root_z, tilt, initial_z=initial_z)
    max_tilt = tilt.copy()
    steps = int(args.steps)
    with torch.inference_mode():
        for step in range(steps):
            jeplo_eval._apply_fixed_commands(raw_env, commands)
            if step < targets.shape[0]:
                raw_env.arm_goal_q.copy_(
                    torch.as_tensor(targets[step], device=raw_env.arm_goal_q.device, dtype=torch.float32)
                )
            if force_n > 0.0:
                active = (step >= start_steps) & (step < end_steps)
                forces = np.where(active[:, None], force_vecs, 0.0).astype(np.float32)
                f_t = torch.as_tensor(forces, device=torch_device, dtype=torch.float32).unsqueeze(1)
                _set_ee_force(raw_env, robot, eef_body, f_t)
            actions = inference(obs)
            obs, _rew, dones, extras = env.step(actions)
            if force_n > 0.0:
                _set_ee_force(raw_env, robot, eef_body, zero_forces)
            jeplo_eval._apply_fixed_commands(raw_env, commands)
            root_z = as_tensor(robot.data.root_pos_w)[:, 2].detach().cpu().numpy().astype(np.float64)
            root_q = as_tensor(robot.data.root_quat_w).detach().cpu().numpy().astype(np.float64)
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
    ap.add_argument("--num-episodes", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--arm-action-std", type=float, default=None)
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
    names = args.conditions or list(common.P4_CONDITION_ORDER)
    for condition in names:
        if condition not in common.P4_CONDITIONS:
            raise SystemExit(f"unknown P4 condition {condition!r}")
    resolved = {
        condition: resolve_p4_condition(
            condition,
            num_episodes=args.num_episodes,
            steps=args.steps,
            seed=args.seed,
            arm_action_std=args.arm_action_std,
        )
        for condition in names
    }
    trajectories = None
    if any(not item["gaussian_arm"] for item in resolved.values()):
        trajectories = load_hdf5_arm_trajectories(args.hdf5)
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
            item = resolved[condition]
            run_args = argparse.Namespace(**vars(args))
            run_args.num_episodes = int(item["num_episodes"])
            run_args.steps = int(item["steps"])
            targets = build_condition_targets(item, trajectories)
            t0 = time.monotonic()
            row = _run_condition(run_args, condition, targets)
            row["arm_action"] = item["arm_action"]
            row["arm_action_std"] = item["arm_action_std"]
            row["label"] = item["label"]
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
                       "num_demo_trajectories": len(trajectories or []), "conditions": results})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
