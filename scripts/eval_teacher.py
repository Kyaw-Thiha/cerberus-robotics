#!/usr/bin/env python3
"""Evaluate an articulated_open teacher checkpoint (deterministic + stochastic) on the lab recipe.

Requires Isaac Lab (run with ``$ISAACLAB_PATH/isaaclab.sh -p``). Outputs eval JSON per mode,
training-curve CSV every 10 iterations, a per-step log for 3 episodes and (unless --no_video) an mp4.
Preflight uses stdlib only before AppLauncher."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_EYE = (-0.35, -1.15, 0.95)
DEFAULT_TARGET = (0.42, 0.0, 0.55)
LOGGED_ENVS = 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate an articulated_open teacher checkpoint (lab recipe).")
    p.add_argument("--checkpoint", required=True, help="any checkpoint path (model_<it>.pt)")
    p.add_argument("--task", choices=("drawer", "door"), default="drawer")
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", choices=("both", "deterministic", "stochastic"), default="both")
    p.add_argument("--leg_models", default=os.environ.get("JEPLO_V2_MODELS") or None,
                   help="frozen leg ONNX pair (only required when recipe.pin_base is false)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--run_dir", default=None,
                   help="training run dir for training-curve CSV / checkpoint selection (default: checkpoint parent)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--final_window_frac", type=float, default=0.2)
    p.add_argument("--video", action="store_true", default=True)
    p.add_argument("--no_video", dest="video", action="store_false")
    p.add_argument("--frame_every", type=int, default=2)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--enable_cameras", action="store_true", default=True)
    return p


def validate_args(args: argparse.Namespace) -> None:
    if int(args.num_envs) <= 0:
        raise ValueError(f"--num_envs must be > 0, got {args.num_envs}")
    if int(args.steps) <= 0:
        raise ValueError(f"--steps must be > 0, got {args.steps}")
    if int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if int(args.frame_every) <= 0 or int(args.fps) <= 0:
        raise ValueError("--frame_every and --fps must be > 0")
    if not (0.0 < float(args.final_window_frac) <= 1.0):
        raise ValueError("--final_window_frac must be in (0, 1]")
    if not str(args.checkpoint).strip() or not str(args.out_dir).strip():
        raise ValueError("--checkpoint and --out_dir must be non-empty")


def leg_models_exists(path: str | None) -> bool:
    if not path:
        return False
    p = Path(str(path))
    if p.is_dir():
        return (p / "policy.onnx").is_file() and (p / "sensor_estimator.onnx").is_file()
    return p.is_file() and p.with_name("policy.onnx").is_file()


def preflight_eval(args: argparse.Namespace) -> None:
    """Fail fast before Kit startup using stdlib only."""
    if not Path(str(args.checkpoint)).is_file():
        raise SystemExit(f"--checkpoint does not exist: {args.checkpoint!r}")
    from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
        load_teacher_config,
    )

    teacher_cfg = load_teacher_config()
    recipe = teacher_cfg.get("recipe") or {}
    pin_base = bool(recipe.get("pin_base", True)) if isinstance(recipe, dict) else True
    if not pin_base and not leg_models_exists(args.leg_models):
        raise SystemExit(
            "--leg_models (or JEPLO_V2_MODELS) must point to the frozen arm-aware v2 ONNX pair "
            f"when recipe.pin_base is false; got {args.leg_models!r}"
        )
    if args.video and os.environ.get("PATH") and not _which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH (needed to encode the eval video)")


def _which(name: str) -> str | None:
    import shutil

    return shutil.which(name)


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


def _encode_video(frames_dir: Path, out_path: Path, fps: int) -> Path:
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-framerate", str(int(fps)),
        "-i", str(frames_dir / "frame_%04d.jpg"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({result.returncode}): {result.stderr[-1500:]}")
    return out_path


def _read_tb_scalars(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """Read tensorboard scalar events from a training run dir (tags needed for the curves CSV)."""
    from policy.manipulation.skills.articulated_open.eval_teacher import (
        is_training_curve_tag,
    )

    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except Exception as exc:  # noqa: BLE001 - optional export
        print(f"[eval] tensorboard unavailable for training curves CSV: {exc!r}", flush=True)
        return {}
    scalars: dict[str, list[tuple[int, float]]] = {}
    for path in sorted(glob.glob(str(run_dir / "events.out.tfevents.*"))):
        try:
            acc = EventAccumulator(path, size_guidance={"scalars": 0})
            acc.Reload()
            for tag in acc.Tags().get("scalars", []):
                if not is_training_curve_tag(tag):
                    continue
                for event in acc.Scalars(tag):
                    scalars.setdefault(tag, []).append((int(event.step), float(event.value)))
        except Exception as exc:  # noqa: BLE001 - skip unreadable event file
            print(f"[eval] could not read {path}: {exc!r}", flush=True)
    return {tag: sorted(set(points)) for tag, points in scalars.items()}


def _run_mode(args: argparse.Namespace, *, stochastic: bool, record_video: bool) -> dict[str, Any]:
    """Build a fresh env + runner, roll out --steps control steps and return the report."""
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from isaaclab.sensors import CameraCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import make_runner
    from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS
    from common.cerberus_description.sensors.arm_camera_config import look_at_quat_xyzw
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.eval_teacher import (
        build_eval_report,
    )
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
        success_parameters_for_tracker,
    )
    from policy.manipulation.skills.articulated_open.teacher_metrics import (
        TeacherMetricsTracker,
    )

    register.register_all()
    task_id = register.TASK_ID_DRAWER if args.task == "drawer" else register.TASK_ID_DOOR
    device = str(args.device)
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = int(args.seed)
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device
    if record_video:
        rot = look_at_quat_xyzw(DEFAULT_EYE, DEFAULT_TARGET)
        env_cfg.scene.vid_cam = CameraCfg(
            prim_path="/World/envs/env_0/VidCam",
            update_period=0.0,
            height=int(args.height),
            width=int(args.width),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 100.0),
            ),
            offset=CameraCfg.OffsetCfg(pos=DEFAULT_EYE, rot=rot, convention="ros"),
        )
    # Eval has no navigation command; the 3 base action dims are ignored/zero so a pinned-trained
    # teacher policy cannot inject ungrounded velocity commands into the leg bridge.
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=args.leg_models,
        seed=int(args.seed),
        staged_reset=False,
        experiment_tag="eval_teacher",
        hold_base_velocity_zero=True,
    )
    agent_cfg = load_agent_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = device
    agent_cfg.seed = int(args.seed)
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    vec = RslRlVecEnvWrapper(env)
    vec.num_actions = int(env.action_dim)
    runner = make_runner(vec, agent_cfg, log_dir=None, device=device)
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=device)
    obs = vec.get_observations().to(device)

    params = success_parameters_for_tracker()
    env.metrics = TeacherMetricsTracker(
        env.machine,
        env.num_envs,
        open_threshold=params["open_threshold"],
        hold_time_s=params["hold_time_s"],
        control_dt=float(env.step_dt),
        secondary_threshold=params["secondary_threshold"],
    )
    mode = "stochastic" if stochastic else "deterministic"
    out_dir = Path(args.out_dir)
    frames_dir = out_dir / f"frames_{mode}"
    if record_video:
        frames_dir.mkdir(parents=True, exist_ok=True)

    arm_ids, arm_names = env.robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    if list(arm_names) != list(ARX5_ARM_JOINTS):
        raise RuntimeError(f"arm joint order mismatch: {list(arm_names)}")
    arm_ids_np = np.asarray(arm_ids, dtype=np.int64)
    log_env_ids = list(range(min(LOGGED_ENVS, env.num_envs)))
    term_names = list(getattr(env.reward_manager, "active_terms", []))
    base_free = not bool(getattr(env, "_arm_only_fixed_base", True))
    initial_root_z = None
    fallen_latched = None
    if base_free:
        from scripts.box_g import boxg_common as bg

        initial_root_z = (
            env.robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64).copy()
        )
        fallen_latched = np.zeros(env.num_envs, dtype=bool)
    else:
        bg = None

    initial_fraction = float(np.mean(env._joint_fraction_numpy()))
    ee_frac_sum = 0.0
    opened_frac_sum = 0.0
    term_sums = np.zeros(len(term_names), dtype=np.float64)
    step_rows: list[dict[str, Any]] = []
    frame_count = 0

    def grab() -> int:
        nonlocal frame_count
        try:
            env.unwrapped.sim.render()
        except Exception:  # noqa: BLE001 - render is best effort
            pass
        try:
            rgb = env.scene["vid_cam"].data.output.get("rgb")
            if rgb is not None:
                import imageio.v2 as imageio

                img = rgb[0].detach().cpu().numpy().astype(np.uint8)[..., :3]
                imageio.imwrite(frames_dir / f"frame_{frame_count:04d}.jpg", img, quality=88)
                frame_count += 1
                return 1
        except Exception as exc:  # noqa: BLE001
            print(f"[eval] cam grab failed: {exc!r}", flush=True)
        return 0

    if record_video:
        print(f"[eval] first_camera_frame={bool(grab())}", flush=True)
    final_distance = float("nan")
    t0 = time.monotonic()
    for step in range(int(args.steps)):
        with torch.inference_mode():
            if stochastic:
                actions = policy(obs, stochastic_output=True)
            else:
                actions = policy(obs)
            obs, rew, dones, extras = vec.step(actions.to(device))
        action_np = actions.detach().cpu().numpy().reshape(env.num_envs, -1)
        flags = env._state_flags()
        ee_frac_sum += float(np.mean(flags["ee_at_handle"]))
        frac_all = env._joint_fraction_numpy()
        opened_frac_sum += float(np.mean(frac_all))
        ee_pos = env.ee_frame.data.target_pos_w[:, 0, :].detach().cpu().numpy()
        handle_pos = env.cabinet_frame.data.target_pos_w[:, 0, :].detach().cpu().numpy()
        dist_all = np.linalg.norm(handle_pos - ee_pos, axis=-1)
        final_distance = float(np.mean(dist_all))
        joint_pos = env.robot.data.joint_pos.detach().cpu().numpy()
        target_q = env.cabinet.data.joint_pos.detach().cpu().numpy()[:, env.target_joint_id]
        if base_free:
            root_pos_all = env.robot.data.root_pos_w.detach().cpu().numpy().astype(np.float64)
            root_quat_all = env.robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
            tilt_all = bg.tilt_deg_from_quat_xyzw(root_quat_all)
            cmd_all = env.commanded_base_velocity()
            fallen_latched |= bg.fall_flags(
                root_pos_all[:, 2], tilt_all, initial_z=initial_root_z
            )
        if term_names and hasattr(env.reward_manager, "_step_reward"):
            step_reward = env.reward_manager._step_reward.detach().cpu().numpy()
            term_sums += np.mean(step_reward, axis=0)
        for env_id in log_env_ids:
            row = {
                "env_id": env_id,
                "step": step + 1,
                "ee_handle_distance": float(dist_all[env_id]),
                "opening_fraction": float(frac_all[env_id]),
                "opening_m": float(target_q[env_id]),
                "gripper_cmd": float(action_np[env_id, 6]),
            }
            for slot, q_value in enumerate(joint_pos[env_id, arm_ids_np], start=1):
                row[f"arm_joint_{slot}"] = float(q_value)
            if base_free:
                row.update({
                    "root_x": float(root_pos_all[env_id, 0]),
                    "root_y": float(root_pos_all[env_id, 1]),
                    "root_z": float(root_pos_all[env_id, 2]),
                    "base_tilt_deg": float(tilt_all[env_id]),
                    "cmd_base_vx": float(cmd_all[env_id, 0]),
                    "cmd_base_vy": float(cmd_all[env_id, 1]),
                    "cmd_base_wz": float(cmd_all[env_id, 2]),
                    "fallen": bool(fallen_latched[env_id]),
                })
            step_rows.append(row)
        if record_video and (step % int(args.frame_every) == 0 or step == int(args.steps) - 1):
            grab()
        if (step + 1) % 100 == 0:
            print(
                f"[eval:{mode}] steps={step + 1}/{args.steps} episodes={env.metrics.episodes} "
                f"succ33={env.metrics.successes_33}",
                flush=True,
            )
    elapsed = time.monotonic() - t0
    snap = env.metrics.snapshot()
    steps = int(args.steps)
    report = build_eval_report(
        mode=mode,
        checkpoint=str(args.checkpoint),
        tracker_snapshot=snap,
        num_envs=int(args.num_envs),
        steps=steps,
        seed=int(args.seed),
        initial_opening_fraction=initial_fraction,
        mean_opened_fraction=opened_frac_sum / max(steps, 1),
        mean_episode_max_fraction=float(snap.get("mean_max_joint_fraction") or 0.0),
        ee_at_handle_step_fraction=ee_frac_sum / max(steps, 1),
        final_ee_handle_distance=final_distance,
        per_term_reward_means={
            name: float(term_sums[i] / max(steps, 1)) for i, name in enumerate(term_names)
        },
        recipe_label=str(env._recipe.get("label", "")),
    )
    report["wall_clock_s"] = float(elapsed)
    report["reward_term_mean_formula"] = (
        "mean over envs/steps of Lab _step_reward = weight * raw (not dt-scaled, not episode-summed)"
    )
    from policy.manipulation.skills.articulated_open.eval_teacher import (
        FREE_BASE_STEP_LOG_FIELDS,
        write_step_log_csv,
    )

    step_log_path = write_step_log_csv(
        step_rows, out_dir / f"episode_log_{mode}.csv", base_free=base_free
    )
    report["per_step_log"] = str(step_log_path)
    report["per_step_logged_envs"] = log_env_ids
    report["base_free"] = bool(base_free)
    report["base_velocity_command_held_zero"] = bool(
        getattr(env, "_hold_base_velocity_zero", False)
    )
    if base_free:
        report["free_base_step_log_fields"] = list(FREE_BASE_STEP_LOG_FIELDS)
        report["free_base_fallen_envs"] = int(fallen_latched.sum())
    else:
        report["free_base_step_log_fields"] = None
        report["free_base_fallen_envs"] = None
    if record_video and frame_count > 0:
        clip = _encode_video(frames_dir, out_dir / f"eval_{mode}.mp4", int(args.fps))
        report["video"] = str(clip)
        report["video_frames"] = int(frame_count)
    write_json_atomic(out_dir / f"eval_{mode}.json", report)
    print(
        f"[eval:{mode}] episodes={snap.get('episodes_completed')} "
        f"success33={snap.get('success_rate_33')} mean_opened={report['mean_opened_fraction']:.4f} "
        f"ee_at_handle={report['ee_at_handle_step_fraction']:.4f} "
        f"final_dist={report['final_ee_handle_distance']:.4f} wall={elapsed:.1f}s",
        flush=True,
    )
    try:
        env.close()
    except Exception:  # noqa: BLE001 - keep results
        pass
    return report


def run_eval(args: argparse.Namespace, app: Any) -> int:
    from policy.manipulation.skills.articulated_open.eval_teacher import (
        list_checkpoint_iterations,
        load_epoch_scores,
        select_checkpoints,
        write_training_curves_csv,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir) if args.run_dir else Path(str(args.checkpoint)).resolve().parent
    modes = ["deterministic", "stochastic"] if args.mode == "both" else [args.mode]
    reports: dict[str, Any] = {}
    for mode in modes:
        stochastic = mode == "stochastic"
        reports[mode] = _run_mode(
            args,
            stochastic=stochastic,
            record_video=bool(args.video) and mode == "deterministic",
        )

    selection = select_checkpoints(
        load_epoch_scores(run_dir / "results"),
        list_checkpoint_iterations(run_dir),
        final_window_frac=float(args.final_window_frac),
    )
    write_json_atomic(out_dir / "checkpoint_selection.json", selection)
    scalars = _read_tb_scalars(run_dir)
    csv_path = write_training_curves_csv(scalars, out_dir / "training_curves_every10.csv", every=10)
    summary = {
        "schema": "cerberus.articulated_open_teacher.eval_teacher_summary/1",
        "status": "MEASURED_EVAL",
        "checkpoint": str(args.checkpoint),
        "run_dir": str(run_dir),
        "checkpoint_selection": selection,
        "training_curves_csv": str(csv_path),
        "training_curve_tags": sorted(scalars),
        "modes": reports,
    }
    write_json_atomic(out_dir / "eval_teacher.json", summary)
    print(
        f"[eval] wrote {out_dir / 'eval_teacher.json'} selection={selection} "
        f"curves_tags={len(scalars)}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    from common.cerberus_compat.launcher import add_launcher_args

    parser = build_parser()
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    validate_args(args)
    try:
        preflight_eval(args)
    except SystemExit as exc:
        print(f"[eval_teacher] REFUSING TO EVAL: {exc}", file=sys.stderr, flush=True)
        return 2
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run_eval(args, app)
    except BaseException:  # noqa: BLE001 - Kit exits 0 on close; preserve failure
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
