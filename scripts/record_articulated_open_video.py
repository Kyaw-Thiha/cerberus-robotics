#!/usr/bin/env python3
"""Record an MP4 clip of the articulated_open drawer/door teacher (trained or untrained policy).

Adds a ``VidCam`` camera to the scene, captures RGB frames during a rollout and encodes them to
H.264 with ffmpeg. Run inside the Box E container with ``$ISAACLAB_PATH/isaaclab.sh -p``; the
preflight check runs before ``AppLauncher`` (no isaaclab/pxr import first).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_EYE = (-0.35, -1.15, 0.95)
DEFAULT_TARGET = (0.42, 0.0, 0.55)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record an articulated_open teacher video clip.")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--task", choices=("drawer", "door"), default="drawer")
    p.add_argument("--steps", type=int, default=360)
    p.add_argument("--frame_every", type=int, default=2)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--leg_models", default=os.environ.get("JEPLO_V2_MODELS") or None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--enable_cameras", action="store_true", default=True)
    return p


def validate_video_args(args: argparse.Namespace) -> None:
    if int(args.steps) <= 0:
        raise ValueError(f"--steps must be > 0, got {args.steps}")
    if int(args.frame_every) <= 0:
        raise ValueError(f"--frame_every must be > 0, got {args.frame_every}")
    if int(args.fps) <= 0:
        raise ValueError(f"--fps must be > 0, got {args.fps}")
    if int(args.width) <= 0 or int(args.height) <= 0:
        raise ValueError("--width and --height must be > 0")
    if int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if not str(args.out_dir).strip():
        raise ValueError("--out_dir must be non-empty")
    if not args.untrained and not args.checkpoint:
        raise ValueError("pass --checkpoint or --untrained")


def leg_models_exists(path: str | None) -> bool:
    if not path:
        return False
    p = Path(str(path))
    if p.is_dir():
        return (p / "policy.onnx").is_file() and (p / "sensor_estimator.onnx").is_file()
    return p.is_file() and p.with_name("policy.onnx").is_file()


def preflight_video(args: argparse.Namespace) -> None:
    """Fail fast before Kit startup using stdlib only (no isaaclab/pxr import)."""
    if not args.untrained and (
        not args.checkpoint or not Path(str(args.checkpoint)).is_file()
    ):
        raise SystemExit(f"--checkpoint does not exist: {args.checkpoint!r}")
    if not leg_models_exists(args.leg_models):
        raise SystemExit(
            "--leg_models (or JEPLO_V2_MODELS) must point to the frozen arm-aware v2 ONNX pair "
            f"(sensor_estimator.onnx + policy.onnx); got {args.leg_models!r}"
        )
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH (needed to encode the MP4)")


def build_ffmpeg_command(
    frames_dir: str | Path, out_path: str | Path, fps: int, pattern: str = "frame_%04d.jpg"
) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-framerate",
        str(int(fps)),
        "-i",
        str(Path(frames_dir) / pattern),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]


def encode_video(frames_dir: str | Path, out_path: str | Path, fps: int) -> Path:
    cmd = build_ffmpeg_command(frames_dir, out_path, fps)
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({result.returncode}): {result.stderr[-1500:]}")
    return Path(out_path)


def run_video(args: argparse.Namespace, app: Any) -> int:
    import imageio.v2 as imageio
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from isaaclab.sensors import CameraCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import make_runner
    from common.cerberus_description.sensors.arm_camera_config import look_at_quat_xyzw
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all()
    task_id = register.TASK_ID_DRAWER if args.task == "drawer" else register.TASK_ID_DOOR
    device = str(args.device)
    cfg = load_env_cfg(task_id)
    cfg.scene.num_envs = 1
    cfg.seed = int(args.seed)
    cfg.sim.device = device
    rot = look_at_quat_xyzw(DEFAULT_EYE, DEFAULT_TARGET)
    cam = CameraCfg(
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
    cfg.scene.vid_cam = cam
    env = ArticulatedOpenTeacherEnv(
        cfg,
        leg_models=args.leg_models,
        seed=int(args.seed),
        staged_reset=False,
        experiment_tag="video",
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
    if args.checkpoint and not args.untrained:
        runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=device)
    obs = vec.get_observations().to(device)
    out = Path(args.out_dir)
    frames = out / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    state = {"count": 0}

    def grab() -> bool:
        try:
            env.unwrapped.sim.render()
        except Exception:  # noqa: BLE001 - render is best-effort
            pass
        try:
            rgb = env.scene["vid_cam"].data.output.get("rgb")
            if rgb is not None:
                img = rgb[0].detach().cpu().numpy().astype(np.uint8)[..., :3]
                imageio.imwrite(frames / f"frame_{state['count']:04d}.jpg", img, quality=88)
                state["count"] += 1
                return True
        except Exception as exc:  # noqa: BLE001
            print("cam grab failed", type(exc).__name__, exc, flush=True)
        return False

    ok = grab()
    print("first_camera_frame", ok, flush=True)
    torch.manual_seed(int(args.seed))
    for i in range(int(args.steps)):
        with torch.inference_mode():
            if args.untrained:
                try:
                    actions = policy(obs, stochastic_output=True)
                except Exception:  # noqa: BLE001 - fallback random exploration
                    actions = torch.randn_like(policy(obs)) * 1.0
            else:
                actions = policy(obs)
            obs, rew, dones, extras = vec.step(actions.to(device))
        if i % int(args.frame_every) == 0 or i == int(args.steps) - 1:
            grab()
    ee = env.ee_frame.data.target_pos_w[:, 0, :]
    h = env.cabinet_frame.data.target_pos_w[:, 0, :]
    dist = float((h - ee).norm(dim=-1)[0].item())
    frac = float(
        (
            env.cabinet.data.joint_pos[0, env.target_joint_id] - env.joint_lower
        ).item()
        / (env.joint_upper - env.joint_lower)
    )
    clip = out / "clip.mp4"
    if state["count"] > 0:
        encode_video(frames, clip, int(args.fps))
    print(
        f"video_done frames={state['count']} clip={clip} final_dist={dist:.3f} "
        f"final_frac={frac:.3f} episodes={env.metrics.episodes}",
        flush=True,
    )
    env.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    from common.cerberus_compat.launcher import add_launcher_args

    parser = build_parser()
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    validate_video_args(args)
    try:
        preflight_video(args)
    except SystemExit as exc:
        print(f"[video] REFUSING TO RECORD: {exc}", file=sys.stderr, flush=True)
        return 2
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run_video(args, app)
    except BaseException:  # noqa: BLE001 - Kit exits 0 on close; preserve failure
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)  # app.close() would swallow the failure and exit 0
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            app.close()


if __name__ == "__main__":
    raise SystemExit(main())
