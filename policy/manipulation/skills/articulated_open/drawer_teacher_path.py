"""Record the old drawer teacher's hand path as a handle-relative npz for the ``teacher_path`` variant.

What the old teacher sends out: 10-D action = 6 absolute arm joint targets + binary gripper +
3 base-velocity slots (see ``teacher_env.py`` ``step`` around the ``split_teacher_action`` call and
``env_cfg.py`` ``JointPositionActionCfg``/``BinaryJointPositionActionCfg``). That is joint
commands, not hand poses, so this recorder runs the checkpoint in the pinned-base Lab cabinet env
and stores the measured EE pose relative to the closed handle frame. Pure helpers are CPU-tested;
the simulator path is UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from policy.manipulation.skills.articulated_open import drawer_demo as dd

TASK_ID_DRAWER = "Cerberus-Go2Arx5-ArticulatedOpen-v0"
TEACHER_OUTPUT = {
    "dim": 10,
    "fields": ["arm_joint1..joint6 (rad, absolute targets)", "gripper (+1 open, -1 close)", "base_vel_xyz"],
    "hand_poses": False,
    "source": {
        "action_split": "policy/manipulation/skills/articulated_open/teacher_env.py:1189-1196",
        "action_cfg": "policy/manipulation/skills/articulated_open/env_cfg.py:953-966",
    },
}


def hand_path_in_handle_frame(
    hand_pos_world: Sequence[Sequence[float]] | np.ndarray,
    hand_quat_world: Sequence[Sequence[float]] | np.ndarray,
    handle_pos0: Sequence[float] | np.ndarray,
    handle_quat0: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Express world hand poses relative to the closed handle pose (rigid-frame invariant)."""
    pos = np.asarray(hand_pos_world, dtype=float).reshape(-1, 3)
    quat = np.asarray(hand_quat_world, dtype=float).reshape(-1, 4)
    if pos.shape[0] != quat.shape[0] or pos.shape[0] < 2:
        raise ValueError(f"hand path needs matching arrays with >=2 samples, got {pos.shape} / {quat.shape}")
    h_pos = np.asarray(handle_pos0, dtype=float).reshape(3)
    h_quat = dd.quat_normalize(handle_quat0)
    h_rot = dd.quat_to_matrix(h_quat)
    rel_pos = (pos - h_pos[None, :]) @ h_rot
    rel_quat = np.stack([dd.quat_mul(dd.quat_inv(h_quat), q) for q in quat], axis=0)
    for i in range(rel_quat.shape[0]):
        rel_quat[i] = dd.quat_normalize(rel_quat[i])
    return {"hand_pos_in_handle": rel_pos, "hand_quat_in_handle": rel_quat}


def save_hand_path(
    path: str | Path,
    hand_pos_world: Sequence[Sequence[float]] | np.ndarray,
    hand_quat_world: Sequence[Sequence[float]] | np.ndarray,
    gripper: Sequence[float] | np.ndarray,
    handle_pos0: Sequence[float],
    handle_quat0: Sequence[float],
    control_dt_s: float,
    meta: Mapping[str, Any] | None = None,
    max_step_m: float | None = None,
) -> Path:
    rel = hand_path_in_handle_frame(hand_pos_world, hand_quat_world, handle_pos0, handle_quat0)
    limit = float(dd.load_config()["teacher_path"]["max_step_m"]) if max_step_m is None else float(max_step_m)
    dd.validate_hand_path_steps(rel["hand_pos_in_handle"], max_step_m=limit)
    grip = np.asarray(gripper, dtype=float).reshape(-1)
    if grip.shape[0] != rel["hand_pos_in_handle"].shape[0]:
        raise ValueError("gripper length must match the hand path length")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **rel,
        "gripper": grip,
        "control_dt_s": np.asarray(float(control_dt_s), dtype=float),
    }
    if meta:
        payload["meta_json"] = np.asarray(json.dumps(dict(meta), sort_keys=True))
    np.savez(out, **payload)
    return out


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema": "cerberus.articulated_open.drawer_teacher_path/1",
        "status": "DRY_RUN",
        "label": "UNTESTED IN SIMULATOR",
        "teacher_output": TEACHER_OUTPUT,
        "checkpoint": str(args.checkpoint),
        "out": str(args.out),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "device": str(args.device),
        "env_id": TASK_ID_DRAWER,
        "note": "runs the pinned-base Lab teacher env; writes hand pose relative to the closed handle",
    }


def record_teacher_hand_path(args: argparse.Namespace, app: Any = None) -> int:
    """Simulator path: roll out the old teacher (reset first, up to 5 seeds, save only on success)."""
    del app
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import check_checkpoint_format, make_runner
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.success import articulated_open_success, load_strict_success
    from policy.manipulation.skills.articulated_open.teacher_env import ArticulatedOpenTeacherEnv

    register.register_all()
    env_cfg = load_env_cfg(TASK_ID_DRAWER)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(args.seed)
    env_cfg.sim.device = str(args.device)
    control_dt = float(env_cfg.sim.dt) * int(env_cfg.decimation)
    env_cfg.episode_length_s = float(args.steps) * control_dt
    env = ArticulatedOpenTeacherEnv(
        env_cfg, leg_models=None, seed=int(args.seed), staged_reset=False,
        experiment_tag="drawer_teacher_path",
    )
    agent_cfg = load_agent_cfg(TASK_ID_DRAWER)
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = str(args.device)
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    vec = RslRlVecEnvWrapper(env)  # resets the env once; reset explicit seeds below
    vec.num_actions = int(env.action_dim)
    check_checkpoint_format(str(args.checkpoint))
    runner = make_runner(vec, agent_cfg, log_dir=None, device=str(args.device))
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=str(args.device))

    def _np(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=float)

    params = load_strict_success()
    lower, upper = float(env.joint_lower), float(env.joint_upper)
    max_attempts = int(dd.load_config()["teacher_path"]["max_attempts"])
    max_step_m = float(dd.load_config()["teacher_path"]["max_step_m"])
    out_path = Path(str(args.out))
    attempts_log: list[dict[str, Any]] = []
    t0 = time.monotonic()
    chosen: dict[str, Any] | None = None
    try:
        for attempt in range(max_attempts):
            seed_i = int(args.seed) + attempt
            torch.manual_seed(seed_i)
            np.random.seed(seed_i % (2**32 - 1))
            env.reset()
            handle_pos0 = _np(env.cabinet_frame.data.target_pos_w).reshape(1, 3)[0]
            handle_quat0 = _np(env.cabinet_frame.data.target_quat_w).reshape(1, 4)[0]
            obs = vec.get_observations().to(str(args.device))
            ee_positions: list[np.ndarray] = []
            ee_quats: list[np.ndarray] = []
            grippers: list[float] = []
            joint_traj: list[float] = [
                float(_np(env.cabinet.data.joint_pos).reshape(1, -1)[0, env.target_joint_id])
            ]
            success = False
            steps_run = 0
            with torch.inference_mode():
                for step in range(int(args.steps)):
                    actions = policy(obs)
                    act = _np(actions).reshape(1, -1)
                    ee_positions.append(_np(env.ee_frame.data.target_pos_w).reshape(1, 3)[0].copy())
                    # ee_frame carries the EE_FRAME_ROT offset; the hand command frame is eef_link.
                    ee_quats.append(
                        dd.ee_frame_to_eef_link_quat(_np(env.ee_frame.data.target_quat_w).reshape(1, 4)[0]).copy()
                    )
                    grippers.append(1.0 if float(act[0, 6]) >= 0.0 else -1.0)
                    obs, _rew, _done, _extras = vec.step(actions.to(str(args.device)))
                    steps_run = step + 1
                    joint_traj.append(
                        float(_np(env.cabinet.data.joint_pos).reshape(1, -1)[0, env.target_joint_id])
                    )
                    res = articulated_open_success(
                        {
                            "joint_pos": np.asarray(joint_traj, dtype=float),
                            "joint_lower": lower,
                            "joint_upper": upper,
                            "dt": control_dt,
                            "task": "drawer",
                        },
                        params,
                        task="drawer",
                    )
                    if res.success:
                        success = True
                        break
            entry: dict[str, Any] = {"attempt": attempt, "seed": seed_i, "steps": steps_run,
                                     "samples": len(ee_positions), "success": success}
            if not success or len(ee_positions) < 2:
                entry["reason"] = "roll-out did not succeed"
                attempts_log.append(entry)
                continue
            try:
                dd.validate_hand_path_steps(
                    hand_path_in_handle_frame(ee_positions, ee_quats, handle_pos0, handle_quat0)["hand_pos_in_handle"],
                    max_step_m=max_step_m,
                )
                save_hand_path(
                    out_path, ee_positions, ee_quats, grippers, handle_pos0, handle_quat0, control_dt,
                    meta={"checkpoint": str(args.checkpoint), "teacher_output": TEACHER_OUTPUT,
                          "steps": steps_run, "seed": seed_i},
                    max_step_m=max_step_m,
                )
            except ValueError as exc:
                entry["reason"] = f"path refused: {exc}"
                attempts_log.append(entry)
                continue
            entry["saved"] = str(out_path)
            attempts_log.append(entry)
            chosen = entry
            break
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    summary = {
        **build_plan(args),
        "status": "MEASURED" if chosen is not None else "FAILED",
        "saved": chosen is not None,
        "path": str(out_path) if chosen is not None else None,
        "attempts": attempts_log,
        "max_attempts": max_attempts,
        "max_step_m": max_step_m,
        "control_dt_s": control_dt,
        "wall_clock_s": round(time.monotonic() - t0, 3),
    }
    if chosen is None:
        summary["reason"] = "no successful roll-out within max_attempts (or every path exceeded max_step_m)"
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if chosen is not None else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    try:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
    except ModuleNotFoundError:  # CPU dry run without Isaac Lab
        ap.add_argument("--headless", action="store_true", default=False)
        ap.add_argument("--enable_cameras", action="store_true", default=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="/workspace/cerberus-data/drawer/teacher_hand_path.npz")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, sort_keys=True))
        return 0
    if not Path(str(args.checkpoint)).is_file():
        print(f"[drawer-teacher-path] checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2
    from isaaclab.app import AppLauncher

    app = AppLauncher(args).app
    try:
        return record_teacher_hand_path(args, app)
    finally:
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
