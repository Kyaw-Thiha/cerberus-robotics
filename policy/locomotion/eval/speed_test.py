#!/usr/bin/env python3
"""Quick base-speed test: commanded speed/direction cells and standing drift, one simulator launch.

``--dry-run`` is pure CPU and prints the plan. ``--no-reach`` skips the body_test normal-target reach share.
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

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_speed_test_common", Path(__file__).with_name("body_common.py"))
body_test = _load("_speed_test_body_test", Path(__file__).with_name("body_test.py"))

SENSOR_SCRIPT = "speed_test"
DIRECTIONS = {
    "forward": (1.0, 0.0),
    "backward": (-1.0, 0.0),
    "sideways": (0.0, 1.0),
}
DEFAULT_OUT = "outputs/s27_status/slow/speed_test.json"


def load_config() -> dict[str, Any]:
    return common.load_eval_config("speed_test.yaml")


def _speed_tag(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


def speed_cells(cfg: dict[str, Any], robots_per_cell: int) -> list[dict[str, Any]]:
    """Speed-direction cells in config order, each with the env slice and body-frame direction."""
    n = int(robots_per_cell)
    if n <= 0:
        raise ValueError(f"robots_per_cell must be > 0, got {n}")
    cells = []
    for speed in cfg["speeds_mps"]:
        for direction in cfg["directions"]:
            if direction not in DIRECTIONS:
                raise ValueError(f"unknown direction {direction!r}")
            cells.append(
                {
                    "key": f"{direction}_{_speed_tag(float(speed))}",
                    "direction": direction,
                    "asked": float(speed),
                    "dir_xy": DIRECTIONS[direction],
                    "start": len(cells) * n,
                    "n": n,
                }
            )
    return cells


def env_count(cfg: dict[str, Any], robots_per_cell: int) -> int:
    # One standing cell follows the speed cells; the reach scenario reuses the same envs.
    return (len(speed_cells(cfg, robots_per_cell)) + 1) * int(robots_per_cell)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config()
    n = int(args.robots_per_cell)
    cells = speed_cells(cfg, n)
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "body": args.body,
        "checkpoint": _checkpoint_for(args, args.body),
        "robots_per_cell": n,
        "num_envs": env_count(cfg, n),
        "step_dt_s": float(cfg["step_dt_s"]),
        "settle_s": float(cfg["settle_s"]),
        "measure_s": float(cfg["measure_s"]),
        "standing_s": float(cfg["standing_s"]),
        "cells": {
            cell["key"]: {
                "direction": cell["direction"],
                "asked": cell["asked"],
                "mean": None,
                "sd": None,
                "n": cell["n"],
                "falls": None,
            }
            for cell in cells
        },
        "standing_drift": {"mean_m": None, "sd_m": None, "n": n, "falls": None},
        "reach": {"scenario": str(cfg["reach"]["scenario"]), "n": n} if getattr(args, "reach", True) else None,
        "time_estimate_s": round(
            (len(cells) + 1) * n * (float(cfg["settle_s"]) + float(cfg["measure_s"])) / 1024.0 * 1.0,
            1,
        ),
        "wall_clock_s": None,
    }


def _checkpoint_for(args: argparse.Namespace, body: str) -> str | None:
    if not getattr(args, "checkpoint", None):
        return None
    items = args.checkpoint if isinstance(args.checkpoint, list) else [args.checkpoint]
    default = None
    per_body: dict[str, str] = {}
    for item in items:
        if "=" in str(item):
            name, path = str(item).split("=", 1)
            per_body[name] = path
        else:
            default = str(item)
    return per_body.get(body, default)


def summarize_speed(
    velocity: np.ndarray,
    fall_step: np.ndarray,
    *,
    settle_step: int,
) -> dict[str, Any]:
    """Per-robot mean projected speed over the post-settle window; mean/sd over non-fallen robots."""
    steps, n = velocity.shape
    start = max(0, int(settle_step))
    per_robot = []
    for robot in range(n):
        end = steps if int(fall_step[robot]) < 0 else min(steps, int(fall_step[robot]))
        if end <= start:
            continue
        per_robot.append(float(np.mean(velocity[start:end, robot])))
    vals = np.asarray(per_robot, dtype=np.float64)
    return {
        "mean": None if vals.size == 0 else float(np.mean(vals)),
        "sd": None if vals.size == 0 else float(np.std(vals)),
        "n": int(vals.size),
    }


def summarize_drift(
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    fall_step: np.ndarray,
) -> dict[str, Any]:
    """Standing displacement over the window; stats over non-fallen robots."""
    alive = np.asarray(fall_step) < 0
    xy = end_xy[:, :2] - start_xy[:, :2]
    drift = np.linalg.norm(xy, axis=-1)
    vals = drift[alive] if bool(alive.any()) else np.zeros((0,), dtype=np.float64)
    return {
        "mean_m": None if vals.size == 0 else float(np.mean(vals)),
        "sd_m": None if vals.size == 0 else float(np.std(vals)),
        "median_m": None if vals.size == 0 else float(np.median(vals)),
        "max_m": None if vals.size == 0 else float(np.max(vals)),
        "n": int(vals.size),
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", required=True, help="body card name")
    ap.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="PATH for the body, or NAME=PATH (repeatable)",
    )
    ap.add_argument("--robots-per-cell", dest="robots_per_cell", type=int, default=64)
    ap.add_argument("--out", default=DEFAULT_OUT, help="output JSON path")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reach", action="store_true", default=True, help="also run the normal-target reach check")
    ap.add_argument("--no-reach", action="store_false", dest="reach", help="skip the reach check")
    ap.add_argument("--random-init", action="store_true", help="random weights (plumbing/fake-env tests)")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    if args.dry_run:
        print(json.dumps(common.json_safe(build_plan(args)), indent=2, sort_keys=True))
        return 0

    import torch

    cfg = load_config()
    robots = int(args.robots_per_cell)
    cells = speed_cells(cfg, robots)
    total = env_count(cfg, robots)
    n_speed = len(cells) * robots
    dt = float(cfg["step_dt_s"])
    settle_s, measure_s, standing_s = float(cfg["settle_s"]), float(cfg["measure_s"]), float(cfg["standing_s"])
    steps = round(max(settle_s + measure_s, standing_s) / dt)
    settle_step = round(settle_s / dt)
    card = common.load_card(args.body)
    checkpoint = _checkpoint_for(args, args.body) or card["checkpoint_path"]
    t0 = time.monotonic()
    run: dict[str, Any] | None = None
    reach_row: dict[str, Any] | None = None
    env = None
    app = None
    try:
        app = common.launch_app(args, enable_cameras=False)

        def _configure(env_cfg):
            common.apply_card_config(env_cfg, card)

        env, _raw = common.setup_whole_body_play(args, total, configure_cfg=_configure)
        device = str(env.device)
        common.seed_env(env, int(args.seed))
        body = common.load_body_backend(
            args.body,
            checkpoint=_checkpoint_for(args, args.body),
            device=device,
            random_init=bool(args.random_init),
        )

        arm_pose_q = np.asarray(cfg["arm_pose_q"], dtype=np.float64)
        hand_pos_one, hand_quat_one = common.stowed_hand_pose(arm_pose_q)
        hand_pos = np.tile(hand_pos_one.astype(np.float32), (total, 1))
        hand_quat = np.tile(hand_quat_one.astype(np.float32), (total, 1))
        lin_vel = np.zeros((total, 2), dtype=np.float32)
        for cell in cells:
            sl = slice(cell["start"], cell["start"] + cell["n"])
            lin_vel[sl] = np.asarray(cell["dir_xy"], dtype=np.float32) * float(cell["asked"])
        yaw_rate = np.zeros((total, 1), dtype=np.float32)
        speed_cfg = common.task_config(common.card_env_config_name(card))

        # Body-frame unit vector per speed env, for projecting measured velocity onto the asked direction.
        dir_xy = np.zeros((n_speed, 2), dtype=np.float32)
        for cell in cells:
            sl = slice(cell["start"], cell["start"] + cell["n"])
            dir_xy[sl] = np.asarray(cell["dir_xy"], dtype=np.float32)

        velocity = np.zeros((steps, n_speed), dtype=np.float32)
        stand_start = np.zeros((robots, 3), dtype=np.float32)
        stand_end = np.zeros((robots, 3), dtype=np.float32)
        stand_slice = slice(n_speed, n_speed + robots)
        device_t = torch.device(device)

        def _on_reset(raw_env: Any) -> None:
            state = raw_env.body_state()
            pos = common.state_value(torch, state, "root_pos_w", device_t, (total, 3))
            stand_start[:] = pos[stand_slice].detach().cpu().numpy()

        def _on_step(step: int, raw_env: Any) -> None:
            state = raw_env.body_state()
            lin = common.state_value(torch, state, "root_lin_vel_b", device_t, (total, 3))
            proj = (lin[:n_speed, :2].detach().cpu().numpy() * dir_xy).sum(axis=-1)
            velocity[step] = proj
            if step == steps - 1:
                pos = common.state_value(torch, state, "root_pos_w", device_t, (total, 3))
                stand_end[:] = pos[stand_slice].detach().cpu().numpy()

        command = {
            "hand_pos": hand_pos,
            "hand_quat": hand_quat,
            "base_lin_vel": lin_vel,
            "base_yaw_rate": yaw_rate,
            "static_smooth": True,
            "move_duration_s": float(speed_cfg["targets"]["move_duration_s"]),
        }
        run = common.run_eval_loop(
            env,
            body,
            body_name=args.body,
            node_kind="speed_test",
            node_id="cells",
            steps=steps,
            n_score=total,
            dt=dt,
            gains_spec=card["trained_leg_gains"],
            command=command,
            write_logs=False,
            capture_metrics=False,
            tilt_deg=float(cfg["fall_thresholds"]["tilt_deg"]),
            drop_m=float(cfg["fall_thresholds"]["drop_m"]),
            drop_is_fall=False,
            on_reset=_on_reset,
            on_step=_on_step,
        )
        fall_step = run["fall_step_all"]
        cell_payload: dict[str, Any] = {}
        for cell in cells:
            sl = slice(cell["start"], cell["start"] + cell["n"])
            s = summarize_speed(velocity[:, sl], fall_step[sl], settle_step=settle_step)
            cell_payload[cell["key"]] = {
                "direction": cell["direction"],
                "asked": float(cell["asked"]),
                "mean": s["mean"],
                "sd": s["sd"],
                "n": s["n"],
                "falls": int((fall_step[sl] >= 0).sum()),
            }
        drift = summarize_drift(stand_start, stand_end, fall_step[stand_slice])
        drift["falls"] = int((fall_step[stand_slice] >= 0).sum())

        if bool(args.reach):
            body_cfg = common.load_eval_config("body_test.yaml")
            scenario_name = str(cfg["reach"]["scenario"])
            scenario = body_test.resolve_scenarios(body_cfg, scenarios=scenario_name, n_override=robots)[0]
            reach_row = body_test.run_scenario(
                env,
                body,
                card,
                scenario,
                body_cfg,
                {},
                body_name=args.body,
                write_logs=False,
                log_path=None,
            )

        payload = {
            "schema": 1,
            "script": SENSOR_SCRIPT,
            "status": "MEASURED",
            "label": "MEASURED",
            "simulator_status": "RAN IN SIMULATOR",
            "body": args.body,
            "card": card.get("_path"),
            "task_config": card.get("task_config"),
            "checkpoint": checkpoint,
            "random_init": bool(args.random_init),
            "device": device,
            "step_dt_s": dt,
            "settle_s": settle_s,
            "measure_s": measure_s,
            "standing_s": standing_s,
            "robots_per_cell": robots,
            "cells": cell_payload,
            "standing_drift": drift,
            "reach": None
            if reach_row is None
            else {
                "scenario": scenario["name"],
                "reached": int(reach_row["reached"]),
                "n": int(reach_row["n"]),
                "share": float(reach_row["reached_rate"]),
                "falls": int(reach_row["n"] - reach_row["no_fall"]),
            },
            "wall_clock_s": time.monotonic() - t0,
        }
        common.write_json(args.out, payload)
        print(
            f"[speed_test] {args.body} wall={payload['wall_clock_s']:.1f}s "
            f"stand_drift_med={drift['median_m']} reach_share={None if reach_row is None else reach_row['reached_rate']}",
            flush=True,
        )
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        if env is not None:
            env.close()
        if app is not None:
            app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
