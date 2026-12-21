#!/usr/bin/env python3
"""P3b: v2 evaluated in the Play-v2 training env (not the bridge) with the rate limiter ON.

Two conditions, 256 env-episodes of 600 control steps each at 50 Hz:
  cond1_scripted_joint_targets: same replayed scripted joint-target trajectories as P4
  cond2_random_arm_commands: same Gaussian (std 1.0) arm commands as P3
Every target stream passes through leg_bridge.ArmTargetRateLimiter before being written to
arm_goal_q of the Play-v2 joint-target env. ``--dry-run`` runs the pure planning + synthetic
target path on CPU; the simulator path is UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

CONDITIONS = {
    "cond1_scripted_joint_targets": {"arm_target_source": "scripted_demo_replay_p4", "num_episodes": 256},
    "cond2_random_arm_commands": {"arm_target_source": "gaussian_arm_p3", "num_episodes": 256},
}
CONDITION_ORDER = tuple(CONDITIONS)
P4_STEPS = 600
P4_SEED = 42


def _load_by_path(relative: str, name: str):
    path = _REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load_by_path("policy/locomotion/eval/replay_eval_core.py", "_replay_eval_core_for_p3b")
harness = _load_by_path("policy/locomotion/eval/play_v2_harness.py", "_play_v2_harness_for_p3b")


def resolve_condition(
    condition: str, *, num_episodes: int | None, steps: int, seed: int, arm_std: float,
    task: str | None = None,
) -> dict:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown P3b condition {condition!r}; expected {list(CONDITIONS)}")
    spec = CONDITIONS[condition]
    return {
        "condition": condition,
        "arm_target_source": spec["arm_target_source"],
        "num_episodes": int(spec["num_episodes"] if num_episodes is None else num_episodes),
        "steps": int(steps),
        "seed": int(seed),
        "arm_action_std": float(arm_std),
        "rate_limiter": "on",
        "task": task or harness.PLAY_TASK_SOURCE,
        "arm_interface": "joint_targets",
        "bridge": False,
    }


def build_raw_targets(condition: str, resolved: dict, trajectories: list[np.ndarray] | None) -> np.ndarray:
    if resolved["arm_target_source"] == "gaussian_arm_p3":
        return core.sample_gaussian_arm_targets(
            resolved["seed"], resolved["num_episodes"], resolved["steps"], std=resolved["arm_action_std"]
        )
    if not trajectories:
        raise ValueError("scripted condition requires demo joint trajectories")
    return core.tile_trajectories(trajectories, resolved["num_episodes"], resolved["steps"])


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    names = args.conditions or list(CONDITION_ORDER)
    return {
        "script": "p3b_training_env_eval",
        "status": "DRY_RUN",
        "task": args.task or harness.PLAY_TASK_SOURCE,
        "arm_interface": "joint_targets",
        "rate_limiter": "on (leg_bridge.ArmTargetRateLimiter, 50 Hz)",
        "bridge": False,
        "base_free": True,
        "hdf5": str(args.hdf5),
        "checkpoint": str(args.checkpoint),
        "capability_config": str(args.capability_config),
        "defaults": {"num_episodes": 256, "steps": P4_STEPS, "seed": P4_SEED, "arm_action_std": 1.0},
        "resolved_conditions": {
            name: resolve_condition(
                name, num_episodes=args.num_episodes, steps=args.steps,
                seed=args.seed, arm_std=args.arm_action_std, task=args.task or harness.PLAY_TASK_SOURCE,
            )
            for name in names
        },
        "fall_definition": {"tilt_deg": 45.0, "drop_m": 0.15},
        "label": "UNTESTED IN SIMULATOR",
    }


def dry_run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    traj = np.tile(np.array([0.0, 1.0, 1.0, -0.2, 0.0, 0.2]), (3, 1))
    raw = {
        "cond1_scripted_joint_targets": core.tile_trajectories([traj], 2, 4),
        "cond2_random_arm_commands": core.sample_gaussian_arm_targets(0, 2, 4, std=1.0).astype(np.float64),
    }
    out = {}
    limits = np.asarray(core._leg_bridge().DEFAULT_ARM_STEP_LIMIT_RAD)
    for name, targets in raw.items():
        limited = core.rate_limit_arm_targets(targets, initial_q=np.zeros(6))
        delta = np.abs(np.diff(limited, axis=0))
        assert limited.shape == targets.shape
        assert delta.size == 0 or np.all(delta <= limits[None, None, :] + 1e-12)
        out[name] = {"raw_shape": list(targets.shape), "limited_shape": list(limited.shape),
                     "max_step_rad": [float(v) for v in (delta.max(axis=(0, 1)) if delta.size else np.zeros(6))]}
    return out


def _arm_initial_q(robot, num_envs: int) -> np.ndarray:
    from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS

    ids, names = robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    if [str(n) for n in names] != list(ARX5_ARM_JOINTS):
        raise RuntimeError(f"arm joint order mismatch: {names}")
    q = robot.data.joint_pos[:, ids]
    return q.detach().cpu().numpy().astype(np.float64).reshape(num_envs, 6)


def _run_condition(args, resolved: dict, trajectories: list[np.ndarray] | None) -> dict:
    import torch

    from common.cerberus_compat.isaac_data import as_tensor

    ctx = harness.setup_play_v2(args, arm_interface="joint_targets")
    env = ctx["env"]
    raw_env = ctx["raw_env"]
    robot = ctx["robot"]
    jeplo_eval = ctx["jeplo_eval"]
    device = ctx["torch_device"]
    commands = ctx["commands"]
    obs = ctx["obs"]
    num_envs = resolved["num_episodes"]
    steps = resolved["steps"]

    raw_targets = build_raw_targets(resolved["condition"], resolved, trajectories)
    initial_q = _arm_initial_q(robot, num_envs)
    limited = core.rate_limit_arm_targets(raw_targets, initial_q=initial_q)

    root_z = as_tensor(robot.data.root_pos_w)[:, 2].detach().cpu().numpy().astype(np.float64)
    root_q = as_tensor(robot.data.root_quat_w).detach().cpu().numpy().astype(np.float64)
    initial_z = root_z.copy()
    tilt = common.tilt_deg_from_quat_xyzw(root_q)
    fallen = common.fall_flags(root_z, tilt, initial_z=initial_z)
    max_tilt = tilt.copy()
    with torch.inference_mode():
        for step in range(steps):
            jeplo_eval._apply_fixed_commands(raw_env, commands)
            raw_env.arm_goal_q.copy_(
                torch.as_tensor(limited[step], device=raw_env.arm_goal_q.device, dtype=torch.float32)
            )
            actions = ctx["inference"](obs)
            obs, _rew, _dones, _extras = env.step(actions)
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
        "condition": resolved["condition"],
        "arm_target_source": resolved["arm_target_source"],
        "rate_limiter": "on",
        "bridge": False,
        "env_episodes": num_envs,
        "steps": steps,
        "control_dt_s": ctx["control_dt"],
        "no_fall_rate": summary["rate"],
        "wilson_ci_95": [summary["wilson_lo"], summary["wilson_hi"]],
        "tilt_percentiles_deg": common.tilt_percentiles(max_tilt),
        "fall_definition": {"tilt_deg": 45.0, "drop_m": 0.15},
        "label": "MEASURED",
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--checkpoint", required=True, help="arm-aware v2 checkpoint (model_<it>.pt)")
    ap.add_argument("--hdf5", required=True, help="scripted pick_place HDF5 with obs/joint_pos")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--capability-config", default=harness.DEFAULT_CAPABILITY)
    ap.add_argument("--seed", type=int, default=P4_SEED)
    ap.add_argument("--num-episodes", type=int, default=None)
    ap.add_argument("--steps", type=int, default=P4_STEPS)
    ap.add_argument("--arm-action-std", type=float, default=1.0)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--task", default=None, help="override Play-v2 task id (default: lazy import from env register)")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    ap = build_parser(add_launcher=not cpu_only)
    args = ap.parse_args(argv)
    plan = build_plan(args)
    if args.dry_run:
        plan["synthetic"] = dry_run_synthetic(args)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    names = args.conditions or list(CONDITION_ORDER)
    for name in names:
        if name not in CONDITIONS:
            raise SystemExit(f"unknown P3b condition {name!r}")
    resolved = {
        name: resolve_condition(
            name, num_episodes=args.num_episodes, steps=args.steps,
            seed=args.seed, arm_std=args.arm_action_std,
        )
        for name in names
    }
    trajectories = None
    if any(CONDITIONS[n]["arm_target_source"] == "scripted_demo_replay_p4" for n in names):
        trajectories = core.load_hdf5_arm_trajectories(args.hdf5)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.enable_cameras = False
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    results = []
    try:
        for name in names:
            t0 = time.monotonic()
            row = _run_condition(args, resolved[name], trajectories)
            row["wall_clock_s"] = time.monotonic() - t0
            results.append(row)
            common.write_json(out_dir / f"p3b_{name}.json", row)
            print(f"[p3b] {name}: no_fall={row['no_fall_rate']:.4f} CI={row['wilson_ci_95']}", flush=True)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    common.write_json(out_dir / "p3b_summary.json", {"script": "P3b", "status": "MEASURED", "conditions": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
