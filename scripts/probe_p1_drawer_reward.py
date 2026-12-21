#!/usr/bin/env python3
"""Probe P1 (GPU box): Lab reward terms on synthetic drawer poses. UNTESTED IN SIMULATOR.

Builds the Lab-recipe drawer teacher env (pinned base, 1 env), teleports the arm to probe poses
(reset; 5 cm in front of handle; ideal grasp; ideal grasp rotated 90 deg about the approach axis;
10 cm away), advances 2 physics steps with zero action, and prints raw + weighted every active
Lab reward term. Writes a JSON report; pass criteria are recorded next to the numbers.

Run with ``$ISAACLAB_PATH/isaaclab.sh -p scripts/probe_p1_drawer_reward.py --out outputs/probe_p1.json``.
CPU-side pose math (`probe_ee_pose`, `finger_world_positions`, `evaluate_probe_criteria`) is tested
without Isaac Lab; the simulator path is UNTESTED IN SIMULATOR."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STATUS_LABEL = "UNTESTED_IN_SIMULATOR"
GRIPPER_PROBE_Q = 0.015  # pad centres +-1.5 cm around the handle line at the ideal grasp
POSES = ("reset", "front_5cm", "ideal_grasp", "rotated_90deg", "away_10cm")


def _quat_mat(q_xyzw: Any) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def probe_ee_pose(
    handle_pos: Any,
    handle_quat_xyzw: Any,
    *,
    offset_m: float = 0.0,
    rotate_about_approach_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Lab EE pose for the handle frame: EE z = -handle_x, EE x = -handle_y (then optional roll)."""
    h = _quat_mat(handle_quat_xyzw)
    hx, hy, hz = h[:, 0], h[:, 1], h[:, 2]
    r_ee = np.column_stack([-hy, hz, -hx])
    if abs(float(rotate_about_approach_deg)) > 1e-12:
        a = np.deg2rad(float(rotate_about_approach_deg))
        c, s = np.cos(a), np.sin(a)
        r_ee = r_ee @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pos = np.asarray(handle_pos, dtype=np.float64).reshape(3) + float(offset_m) * hx
    return pos, r_ee


def finger_world_positions(
    tcp_pos: Any, r_ee: np.ndarray, q_left: float, q_right: float
) -> tuple[np.ndarray, np.ndarray]:
    """Finger pad centres from ARX5 geometry: left = -q * EE x, right = +q * EE x at the TCP."""
    tcp = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
    ex = np.asarray(r_ee, dtype=np.float64)[:, 0]
    return tcp - float(q_left) * ex, tcp + float(q_right) * ex


def arm_base_world(root_pos: Any, root_quat_xyzw: Any) -> tuple[np.ndarray, np.ndarray]:
    """World pose of the ARX5 base_link (mount origin in the Go2 base frame)."""
    from common.cerberus_description.go2_arx5_spec import GO2_ARX5_MOUNT_XYZ

    r_root = _quat_mat(root_quat_xyzw)
    origin = np.asarray(root_pos, dtype=np.float64).reshape(3) + r_root @ np.asarray(
        GO2_ARX5_MOUNT_XYZ, dtype=np.float64
    )
    return origin, r_root


def solve_probe_arm_q(
    target_pos_world: Any,
    r_ee_world: np.ndarray,
    *,
    base_pos_world: Any,
    base_rot_world: np.ndarray,
    q0: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """IK for the ARX5 arm joints placing the EE frame at the target pose (EE frame rotation offset)."""
    from policy.manipulation.go2_arx5_stack.place_margin import (
        load_chain,
        quat_from_matrix,
        solve_ik,
    )
    from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW

    r_map = _quat_mat(EE_FRAME_ROT_XYZW)
    r_arx_world = np.asarray(r_ee_world, dtype=np.float64) @ r_map.T
    base_pos = np.asarray(base_pos_world, dtype=np.float64).reshape(3)
    base_rot = np.asarray(base_rot_world, dtype=np.float64)
    pos_local = base_rot.T @ (np.asarray(target_pos_world, dtype=np.float64).reshape(3) - base_pos)
    r_arx_local = base_rot.T @ r_arx_world
    kin = load_chain()
    return solve_ik(kin, pos_local, quat_from_matrix(r_arx_local), q0, iterations=400)


def evaluate_probe_criteria(results: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    """Pass criteria from CARD_drawer item 7 applied to {pose: {term: {"raw","weighted"}}}."""
    ideal = results.get("ideal_grasp", {})
    front = results.get("front_5cm", {})
    away = results.get("away_10cm", {})
    rotated = results.get("rotated_90deg", {})

    def w(pose: dict[str, Any], term: str) -> float:
        return float(pose.get(term, {}).get("weighted", 0.0))

    positive_terms = (
        "approach_ee_handle",
        "align_ee_handle",
        "approach_gripper_handle",
        "align_grasp_around_handle",
        "grasp_handle",
        "open_drawer_bonus",
        "multi_stage_open_drawer",
    )
    checks = {
        "all_positive_lab_terms_gt0_at_ideal": all(w(ideal, t) > 0.0 for t in positive_terms),
        "approach_ee_falloff_ideal_gt_5cm_gt_10cm": (
            w(ideal, "approach_ee_handle")
            > w(front, "approach_ee_handle")
            > w(away, "approach_ee_handle")
        ),
        "align_ee_non_increasing_ideal_ge_5cm_ge_10cm": (
            w(ideal, "align_ee_handle")
            >= w(front, "align_ee_handle")
            >= w(away, "align_ee_handle")
        ),
        "align_grasp_non_increasing_ideal_ge_5cm_ge_10cm": (
            w(ideal, "align_grasp_around_handle")
            >= w(front, "align_grasp_around_handle")
            >= w(away, "align_grasp_around_handle")
        ),
        "grasp_terms_lower_at_rotated_90deg": (
            w(rotated, "align_grasp_around_handle")
            < w(ideal, "align_grasp_around_handle")
            and w(rotated, "approach_gripper_handle")
            < w(ideal, "approach_gripper_handle")
            and w(rotated, "align_ee_handle") < w(ideal, "align_ee_handle")
        ),
    }
    return {"checks": checks, "passed": all(checks.values())}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Probe P1: Lab reward terms on synthetic drawer poses (GPU box).")
    p.add_argument("--task", choices=("drawer",), default="drawer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--leg_models", default=None, help="ignored on the pinned-base lab recipe")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if not str(args.out).strip():
        raise ValueError("--out must be non-empty")
    if int(args.seed) < 0:
        raise ValueError("--seed must be >= 0")


def preflight_probe(args: argparse.Namespace) -> None:
    """Stdlib-only preflight before Kit startup."""
    out = Path(str(args.out))
    if not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)


def _evaluate_terms(env: Any, torch: Any) -> dict[str, dict[str, float]]:
    env.reward_manager.compute(dt=env.step_dt)
    names = list(env.reward_manager.active_terms)
    weighted_row = env.reward_manager._step_reward[0].detach().cpu().numpy()
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        weight = float(env.reward_manager._term_cfgs[i].weight)
        weighted = float(weighted_row[i])
        raw = weighted / weight if abs(weight) > 1e-12 else float("nan")
        out[str(name)] = {"raw": raw, "weighted": weighted, "weight": weight}
    return out


def run_probe(args: argparse.Namespace, app: Any) -> int:
    import torch

    from common.cerberus_compat.cfg_registry import load_env_cfg
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        GRIPPER_JOINT_NAMES,
    )
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all()
    task_id = register.TASK_ID_DRAWER if args.task == "drawer" else register.TASK_ID_DOOR
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(args.seed)
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = str(args.device)
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=None,
        seed=int(args.seed),
        staged_reset=False,
        experiment_tag="probe_p1",
    )
    arm_ids, arm_names = env.robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    grip_ids, grip_names = env.robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
    if list(arm_names) != list(ARX5_ARM_JOINTS) or list(grip_names) != list(GRIPPER_JOINT_NAMES):
        raise RuntimeError(f"joint order mismatch: arm={arm_names} grip={grip_names}")
    arm_ids_list = [int(i) for i in arm_ids]
    grip_ids_list = [int(i) for i in grip_ids]

    handle_pos = env.cabinet_frame.data.target_pos_w[0, 0].detach().cpu().numpy().astype(np.float64)
    handle_quat = env.cabinet_frame.data.target_quat_w[0, 0].detach().cpu().numpy().astype(np.float64)
    root_pos = env.robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
    root_quat = env.robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
    base_pos, base_rot = arm_base_world(root_pos, root_quat)
    q_now = env.robot.data.joint_pos[0, arm_ids].detach().cpu().numpy().astype(np.float64)

    pose_targets: dict[str, dict[str, Any]] = {"reset": {}}
    for name, offset, rot_deg in (
        ("front_5cm", 0.05, 0.0),
        ("ideal_grasp", 0.0, 0.0),
        ("rotated_90deg", 0.0, 90.0),
        ("away_10cm", 0.10, 0.0),
    ):
        tgt_pos, r_ee = probe_ee_pose(
            handle_pos, handle_quat, offset_m=offset, rotate_about_approach_deg=rot_deg
        )
        q_sol, info = solve_probe_arm_q(
            tgt_pos,
            r_ee,
            base_pos_world=base_pos,
            base_rot_world=base_rot,
            q0=q_now,
        )
        pose_targets[name] = {
            "q": q_sol,
            "ik": info,
            "target_pos": tgt_pos,
            "r_ee": r_ee,
        }

    env_ids = torch.tensor([0], device=env.device, dtype=torch.long)
    results: dict[str, dict[str, dict[str, float]]] = {}
    pose_meta: dict[str, Any] = {}
    for pose_name in POSES:
        # Reset the scene to the lab closed-drawer state before every pose.
        env._reset_idx(env_ids)
        if hasattr(env, "episode_length_buf"):
            env.episode_length_buf[0] = 0
        if pose_name != "reset":
            target = pose_targets[pose_name]
            joint_pos = env.robot.data.joint_pos.clone()
            joint_pos[0, arm_ids_list] = torch.as_tensor(
                np.asarray(target["q"], dtype=np.float32), device=env.device
            )
            joint_pos[0, grip_ids_list] = float(GRIPPER_PROBE_Q)
            env.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
            env.robot.write_joint_velocity_to_sim_index(
                velocity=torch.zeros_like(joint_pos), env_ids=env_ids
            )
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(dt=env.physics_dt)
        # Two physics steps with zero action (no action target written).
        for _ in range(2):
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
        results[pose_name] = _evaluate_terms(env, torch)
        ee_pos = env.ee_frame.data.target_pos_w[0, 0].detach().cpu().numpy()
        handle_now = env.cabinet_frame.data.target_pos_w[0, 0].detach().cpu().numpy()
        pose_meta[pose_name] = {
            "ee_pos": [float(v) for v in ee_pos],
            "handle_pos": [float(v) for v in handle_now],
            "distance_m": float(np.linalg.norm(handle_now - ee_pos)),
            "drawer_joint_pos": float(
                env.cabinet.data.joint_pos[0, env.target_joint_id].detach().cpu().item()
            ),
        }
        if pose_name != "reset":
            pose_meta[pose_name]["ik"] = pose_targets[pose_name]["ik"]

    criteria = evaluate_probe_criteria(results)
    report = {
        "schema": "cerberus.probe_p1_drawer_reward/1",
        "status": STATUS_LABEL,
        "ee_frame_rot_xyzw": list(EE_FRAME_ROT_XYZW),
        "gripper_probe_q": GRIPPER_PROBE_Q,
        "poses": list(POSES),
        "pose_meta": pose_meta,
        "results": results,
        "criteria": criteria,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[probe_p1] status={STATUS_LABEL} passed={criteria['passed']} out={out}", flush=True)
    for pose_name in POSES:
        print(f"[probe_p1] {pose_name}:", flush=True)
        for term, vals in results[pose_name].items():
            print(
                f"  {term}: raw={vals['raw']:.6f} weighted={vals['weighted']:.6f} "
                f"weight={vals['weight']}",
                flush=True,
            )
    try:
        env.close()
    except Exception:  # noqa: BLE001
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    from common.cerberus_compat.launcher import add_launcher_args

    parser = build_parser()
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    validate_args(args)
    preflight_probe(args)
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run_probe(args, app)
    except BaseException:  # noqa: BLE001 - preserve failure
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            app.close()


if __name__ == "__main__":
    raise SystemExit(main())
