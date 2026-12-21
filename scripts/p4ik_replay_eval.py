#!/usr/bin/env python3
"""P4-IK: replay the recorded IK EE action stream in Play-v2 (base free, v2 legs, 256 episodes).

The scripted pick_place demos were recorded through the relative-IK action interface (task
Cerberus-Go2-Arx5-Stack-Cube-IK-Rel-v0; HDF5 actions (T, 7) = 6-D relative IK pose delta + binary
gripper, manifest action_dim 7). This replays those 7-D actions one recorded frame per 50 Hz control
step (same tiling rule as P4): action[0:6] goes straight into the Play-v2 DiffIK arm action term;
action[6] sets the gripper joint targets. ``--dry-run`` is CPU-only; simulator path UNTESTED.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common


def _load_by_path(relative: str, name: str):
    path = _REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load_by_path("policy/locomotion/eval/replay_eval_core.py", "_replay_eval_core_for_p4ik")
harness = _load_by_path("policy/locomotion/eval/play_v2_harness.py", "_play_v2_harness_for_p4ik")

DEFAULT_EPISODES = 256
DEFAULT_STEPS = 600
DEFAULT_SEED = 42


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "script": "p4ik_replay_eval",
        "status": "DRY_RUN",
        "task": args.task or harness.PLAY_TASK_SOURCE,
        "arm_interface": "ik",
        "action_stream": "recorded 7-D IK actions: 0:6 relative pose delta (DiffIK scale 0.5), 6 gripper (+1 open / -1 close)",
        "demo_interface_evidence": "manifest task Cerberus-Go2-Arx5-Stack-Cube-IK-Rel-v0, action_dim 7",
        "base_free": True,
        "hdf5": str(args.hdf5),
        "checkpoint": str(args.checkpoint),
        "capability_config": str(args.capability_config),
        "num_episodes": int(args.num_episodes),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "fall_definition": {"tilt_deg": 45.0, "drop_m": 0.15},
        "label": "UNTESTED IN SIMULATOR",
    }


def dry_run_synthetic() -> dict[str, Any]:
    acts = np.zeros((5, 7), dtype=np.float64)
    acts[:, 0] = np.linspace(0.0, 0.02, 5)
    acts[:, 6] = [1.0, 1.0, -1.0, -1.0, -1.0]
    tiled = core.tile_ik_actions([acts], num_envs=2, steps=6)
    assert tiled.shape == (6, 2, 7)
    assert np.allclose(tiled[5, 0], acts[-1])
    return {
        "raw_shape": list(acts.shape),
        "tiled_shape": list(tiled.shape),
        "gripper_closed_fraction": float(np.mean(tiled[:, :, 6] < 0.0)),
        "pose_delta_abs_max": float(np.abs(tiled[:, :, :6]).max()),
    }


def _patch_replay_arm(raw_env) -> None:
    """Route the recorded 6-D IK action straight into the Play-v2 DiffIK action term."""

    def _replay_pre_physics(self):
        self._arm_action.process_actions(self._replay_arm_action)

    raw_env._arm_pre_physics_step = types.MethodType(_replay_pre_physics, raw_env)


def _integrate_dcpc_goal(raw_env, action6) -> None:
    """Set the DCPC goal buffers to the one-step commanded IK target (base frame)."""
    torch = sys.modules.get("torch")
    robot = raw_env._robot
    ops = raw_env._torch_ops
    root_pos_w = robot.data.root_pos_w.to(torch.float32)
    root_quat_w = robot.data.root_quat_w.to(torch.float32)
    eef_pos_w = robot.data.body_pos_w[:, raw_env._eef_body_idx].to(torch.float32)
    eef_quat_w = robot.data.body_quat_w[:, raw_env._eef_body_idx].to(torch.float32)
    cur_pos_b = ops.quat_rotate_inverse(root_quat_w, eef_pos_w - root_pos_w)
    root_rot = ops.quat_to_matrix(root_quat_w)
    eef_rot = ops.quat_to_matrix(eef_quat_w)
    cur_rot_b = root_rot.transpose(-1, -2) @ eef_rot
    scaled = action6.to(device=cur_pos_b.device, dtype=torch.float32) * float(raw_env._arm_ik_scale)
    pos_delta = scaled[:, :3]
    rot_vec = scaled[:, 3:6]
    theta = torch.linalg.norm(rot_vec, dim=-1, keepdim=True)
    axis = rot_vec / theta.clamp(min=1e-12)
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c = torch.cos(theta[:, 0])
    s = torch.sin(theta[:, 0])
    c1 = 1.0 - c
    rot = torch.zeros((theta.shape[0], 3, 3), device=cur_pos_b.device, dtype=torch.float32)
    rot[:, 0, 0] = x * x * c1 + c
    rot[:, 0, 1] = x * y * c1 - z * s
    rot[:, 0, 2] = x * z * c1 + y * s
    rot[:, 1, 0] = y * x * c1 + z * s
    rot[:, 1, 1] = y * y * c1 + c
    rot[:, 1, 2] = y * z * c1 - x * s
    rot[:, 2, 0] = z * x * c1 - y * s
    rot[:, 2, 1] = z * y * c1 + x * s
    rot[:, 2, 2] = z * z * c1 + c
    small = (theta[:, 0] < 1e-9)
    if bool(small.any()):
        eye = torch.eye(3, device=cur_pos_b.device, dtype=torch.float32).unsqueeze(0)
        rot = torch.where(small[:, None, None], eye, rot)
    raw_env.arm_goal_pos_b.copy_(cur_pos_b + pos_delta)
    raw_env.arm_goal_rot_b.copy_(cur_rot_b @ rot)


def _set_gripper_targets(robot, joint_ids, action6_np: np.ndarray) -> None:
    import torch

    from common.cerberus_description.go2_arx5_spec import (
        GRIPPER_CLOSED_M,
        GRIPPER_OPEN_M,
    )

    closed = np.asarray(action6_np[:, 6]) < 0.0
    values = np.where(closed, float(GRIPPER_CLOSED_M), float(GRIPPER_OPEN_M)).astype(np.float32)
    target = torch.as_tensor(np.repeat(values[:, None], len(joint_ids), axis=1), device=robot.device)
    if hasattr(robot, "set_joint_position_target_index"):
        robot.set_joint_position_target_index(target=target, joint_ids=joint_ids)
    else:
        robot.set_joint_position_target(target=target, joint_ids=list(joint_ids))


def _run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import GRIPPER_JOINT_NAMES

    actions = core.load_hdf5_ik_actions(args.hdf5)
    tiled = core.tile_ik_actions(actions, int(args.num_episodes), int(args.steps))
    ctx = harness.setup_play_v2(args, arm_interface="ik")
    env, raw_env, robot = ctx["env"], ctx["raw_env"], ctx["robot"]
    jeplo_eval, device, obs = ctx["jeplo_eval"], ctx["torch_device"], ctx["obs"]
    commands = ctx["commands"]
    num_envs, steps = int(args.num_episodes), int(args.steps)

    _patch_replay_arm(raw_env)
    raw_env._replay_arm_action = torch.zeros((num_envs, 6), dtype=torch.float32, device=device)
    gripper_ids, gripper_names = robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
    if [str(n) for n in gripper_names] != list(GRIPPER_JOINT_NAMES):
        raise RuntimeError(f"gripper joint order mismatch: {gripper_names}")

    root_z = as_tensor(robot.data.root_pos_w)[:, 2].detach().cpu().numpy().astype(np.float64)
    root_q = as_tensor(robot.data.root_quat_w).detach().cpu().numpy().astype(np.float64)
    initial_z = root_z.copy()
    tilt = common.tilt_deg_from_quat_xyzw(root_q)
    fallen = common.fall_flags(root_z, tilt, initial_z=initial_z)
    max_tilt = tilt.copy()
    with torch.inference_mode():
        for step in range(steps):
            jeplo_eval._apply_fixed_commands(raw_env, commands)
            act_step = tiled[step]
            action6 = torch.as_tensor(act_step[:, :6], device=device, dtype=torch.float32)
            raw_env._replay_arm_action.copy_(action6)
            _integrate_dcpc_goal(raw_env, action6)
            _set_gripper_targets(robot, gripper_ids, act_step)
            leg_actions = ctx["inference"](obs)
            obs, _rew, _dones, _extras = env.step(leg_actions)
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
        "condition": "replayed_ik_actions",
        "arm_interface": "ik",
        "action_stream": "recorded 7-D IK actions (HDF5 data/demo_N/actions)",
        "env_episodes": num_envs,
        "steps": steps,
        "control_dt_s": ctx["control_dt"],
        "no_fall_rate": summary["rate"],
        "wilson_ci_95": [summary["wilson_lo"], summary["wilson_hi"]],
        "tilt_percentiles_deg": common.tilt_percentiles(max_tilt),
        "fall_definition": {"tilt_deg": 45.0, "drop_m": 0.15},
        "num_demo_action_trajectories": len(actions),
        "dry_run": False,
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--checkpoint", required=True, help="arm-aware v2 checkpoint (model_<it>.pt)")
    ap.add_argument("--hdf5", required=True, help="scripted pick_place HDF5 with data/demo_N/actions")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--capability-config", default=harness.DEFAULT_CAPABILITY)
    ap.add_argument("--num-episodes", type=int, default=DEFAULT_EPISODES)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
        plan["synthetic"] = dry_run_synthetic()
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.enable_cameras = False
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    row = None
    try:
        t0 = time.monotonic()
        row = _run(args)
        row["wall_clock_s"] = time.monotonic() - t0
        common.write_json(out_dir / "p4ik_replayed_ik.json", row)
        print(f"[p4ik] no_fall={row['no_fall_rate']:.4f} CI={row['wilson_ci_95']}", flush=True)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    common.write_json(out_dir / "p4ik_summary.json", {
        "script": "P4-IK", "status": "MEASURED",
        "interface_recorded": True,
        "evidence": "manifest task Cerberus-Go2-Arx5-Stack-Cube-IK-Rel-v0, action_dim 7",
        "rows": [row] if row else [],
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
