#!/usr/bin/env python3
"""Record a 2 cm hand-target jump video (asked target markers vs real hand) for each body (UNTESTED IN SIMULATOR).

Reuses body_videos.py markers and frame helpers; ``--dry-run`` is pure CPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_jump_video_common", Path(__file__).with_name("body_common.py"))
videos = _load("_jump_video_body_videos", Path(__file__).with_name("body_videos.py"))

SENSOR_SCRIPT = "jump_video"
JUMP_M = 0.02
SETTLE_S = 1.0
DURATION_S = 3.0
DT = 0.02


def _plan(args: argparse.Namespace) -> dict[str, Any]:
    bodies = {}
    for name in args.body:
        card = common.load_card(name)
        bodies[name] = {
            "card": card["_path"],
            "checkpoint": _checkpoint_for(args, name) or card["checkpoint_path"],
            "task_config": card.get("task_config"),
        }
    suffix = "side_by_side" if args.side_by_side and len(args.body) > 1 else None
    if suffix is None:
        outs = {name: str(Path(args.out_dir) / f"jump_2cm_{name}.mp4") for name in args.body}
    else:
        outs = {suffix: str(Path(args.out_dir) / f"jump_2cm_{suffix}.mp4")}
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "bodies": bodies,
        "jump_m": float(args.jump_m),
        "seed": int(args.seed),
        "steps": round(DURATION_S / DT),
        "jump_step": round(SETTLE_S / DT),
        "dt_s": DT,
        "side_by_side": bool(args.side_by_side and len(args.body) > 1),
        "outputs": outs,
        "markers": "asked target = red ball and target axes; real hand = hand axes (body_videos.py helpers)",
    }


def _checkpoint_for(args: argparse.Namespace, body: str) -> str | None:
    if not args.checkpoint:
        return None
    default = None
    per_body: dict[str, str] = {}
    for item in args.checkpoint:
        if "=" in str(item):
            name, path = str(item).split("=", 1)
            per_body[name] = path
        else:
            default = str(item)
    return per_body.get(body, default)


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", nargs="+", required=True, help="body card name(s)")
    ap.add_argument("--checkpoint", action="append", default=None, help="PATH or NAME=PATH per body")
    ap.add_argument("--out-dir", default="outputs/s26_status/hold/jump_video")
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--jump-m", type=float, default=JUMP_M)
    ap.add_argument("--settle-s", type=float, default=SETTLE_S)
    ap.add_argument("--duration-s", type=float, default=DURATION_S)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--side-by-side", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=True)
    return ap


# The training environment cannot reset with a single robot; robot 0 is filmed.
NUM_ENVS = 2


def _record_body(
    args: argparse.Namespace,
    card: dict[str, Any],
    cfg: dict[str, Any],
    *,
    body_name: str,
    train_args: argparse.Namespace,
    markers: dict[str, Any],
) -> list[np.ndarray]:
    from policy.locomotion.core.script_utils import capture_viewport_frame, point_viewport_at_env, wait_for_viewport

    env, raw_env = common.setup_whole_body_play(
        train_args, NUM_ENVS, configure_cfg=lambda c: common.apply_card_config(c, card)
    )
    body = common.load_body_backend(
        body_name,
        checkpoint=_checkpoint_for(args, body_name),
        device=str(env.device),
        random_init=args.random_init,
    )
    video_cfg = cfg["video"]
    point_viewport_at_env(raw_env, 0)
    videos._show_only(raw_env, 0)
    task_config = str(card["task_config"])
    sampled = common.draw_training_hand_targets("reachable", NUM_ENVS, int(args.seed), task_config)
    start = sampled["hand_pos"].astype(np.float64)
    quat = sampled["hand_quat"].astype(np.float64)
    steps = round(float(args.duration_s) / DT)
    jump_step = round(float(args.settle_s) / DT)
    path_pos = np.tile(start[None], (steps, 1, 1))
    path_pos[jump_step:] = start[None] + np.array([[0.0, 0.0, float(args.jump_m)]])
    path_quat = np.tile(quat[None], (steps, 1, 1))
    command = {
        "hand_pos": path_pos.astype(np.float32),
        "hand_quat": path_quat.astype(np.float32),
        "base_lin_vel": np.zeros((NUM_ENVS, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((NUM_ENVS, 1), dtype=np.float32),
        "static_smooth": False,
        "move_duration_s": 1.0,
        "payload_kg": 0.0,
    }
    stride = int(args.stride if args.stride is not None else video_cfg["stride"])
    frames: list[np.ndarray] = []

    def on_step(step: int, raw: Any) -> None:
        if step % stride != 0:
            return
        videos._update_scene(raw, 0, markers, video_cfg)
        if not frames:
            wait_for_viewport(raw)
        frame = videos._frame_uint8(capture_viewport_frame(raw))
        lines = [
            f"{body_name} 2 cm hand target jump",
            "red ball = asked target; hand axes = real hand",
            f"t = {step * DT:.2f} s" + ("  (after jump)" if step >= jump_step else "  (settled)"),
        ]
        frames.append(videos._annotate(frame, lines))

    try:
        common.run_eval_loop(
            env,
            body,
            body_name=body_name,
            node_kind="jump_video",
            node_id="jump_2cm",
            steps=steps,
            n_score=NUM_ENVS,
            dt=DT,
            gains_spec=card["trained_leg_gains"],
            command=command,
            log_path=None,
            write_logs=False,
            capture_metrics=False,
            tilt_deg=float(cfg["fall_thresholds"]["tilt_deg"]),
            drop_m=float(cfg["fall_thresholds"]["drop_m"]),
            drop_is_fall=False,
            on_step=on_step,
        )
    finally:
        env.close()
    return frames


def _write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=int(fps))
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    if args.dry_run:
        print(json.dumps(common.json_safe(_plan(args)), indent=2, sort_keys=True))
        return 0
    cfg = common.load_eval_config("body_test.yaml")
    fps = int(args.fps if args.fps is not None else cfg["video"]["fps"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    app = None
    start = time.monotonic()
    try:
        app = common.launch_app(args, enable_cameras=True)
        markers = videos._make_markers(cfg["video"])
        prepared = [(name, common.load_card(name)) for name in args.body]
        if args.side_by_side and len(prepared) > 1:
            by_body: dict[str, list[np.ndarray]] = {}
            for body_name, card in prepared:
                by_body[body_name] = _record_body(
                    args, card, cfg, body_name=body_name, train_args=args, markers=markers
                )
            combined = videos._compose_side_by_side([by_body[n] for n, _ in prepared])
            path = out_dir / "jump_2cm_side_by_side.mp4"
            _write_video(path, combined, fps)
            print(f"[{SENSOR_SCRIPT}] wrote {path} frames={len(combined)}", flush=True)
        else:
            for body_name, card in prepared:
                frames = _record_body(
                    args, card, cfg, body_name=body_name, train_args=args, markers=markers
                )
                path = out_dir / f"jump_2cm_{body_name}.mp4"
                _write_video(path, frames, fps)
                print(f"[{SENSOR_SCRIPT}] wrote {path} frames={len(frames)}", flush=True)
        common.write_json(
            out_dir / "body_jump_video.json",
            {
                **_plan(args),
                "status": "MEASURED",
                "label": "MEASURED",
                "simulator_status": "RAN IN SIMULATOR",
                "wall_clock_s": time.monotonic() - start,
            },
        )
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        if app is not None:
            app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
