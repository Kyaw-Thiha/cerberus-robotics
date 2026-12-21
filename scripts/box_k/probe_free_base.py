#!/usr/bin/env python3
"""Probe the free-base drawer teacher env with a zero base-velocity command (1 env, 300 steps).

Confirms whether the v2 leg bridge holds a free base when the command is exactly zero; writes
per-step base position/tilt/command and the first fall step to JSON. ``--dry-run`` runs on CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

DEFAULT_TEACHER_CONFIG = (
    _REPO_ROOT / "policy/manipulation/skills/articulated_open/eval_free_base.yaml"
)
DEFAULT_OUT = "outputs/s20_status/bridge/probe_free_base.json"
DEFAULT_STEPS = 300
DEFAULT_SEED = 42
FALL_TILT_DEG = 45.0
FALL_DROP_M = 0.15


def _leg_models_ok(path: str | None) -> bool:
    raw = str(path or "").strip()
    if not raw:
        return False
    p = Path(raw)
    if p.is_dir():
        return (p / "policy.onnx").is_file() and (p / "sensor_estimator.onnx").is_file()
    return p.is_file() and p.with_name("policy.onnx").is_file()


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "probe": "free_base_drawer",
        "status": "DRY_RUN",
        "label": "UNTESTED IN SIMULATOR",
        "teacher_config": str(args.teacher_config),
        "num_envs": 1,
        "steps": int(args.steps),
        "seed": int(args.seed),
        "free_base": True,
        "hold_base_velocity_zero": True,
        "base_velocity_command": [0.0, 0.0, 0.0],
        "arm_action": "zeros",
        "fall_definition": {"max_tilt_deg": FALL_TILT_DEG, "max_drop_m": FALL_DROP_M},
        "leg_models": str(args.leg_models or ""),
        "out": str(args.out),
        "per_step_fields": [
            "step",
            "root_pos_xyz",
            "base_tilt_deg",
            "commanded_base_velocity",
            "fallen",
        ],
        "summary_fields": ["first_fall_step", "fallen", "max_tilt_deg", "max_root_displacement_m"],
    }


def _run_probe(args: argparse.Namespace) -> dict[str, Any]:
    import gymnasium as gym
    import torch

    import policy.manipulation.skills.articulated_open.staged_reset_buffer as srb

    srb.DEFAULT_TEACHER_CONFIG = Path(args.teacher_config).resolve()
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all(gym)
    env_cfg = load_env_cfg(register.TASK_ID_DRAWER)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(args.seed)
    if getattr(args, "device", None):
        env_cfg.sim.device = str(args.device)
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=str(args.leg_models),
        seed=int(args.seed),
        staged_reset=False,
        experiment_tag="probe_free_base",
        hold_base_velocity_zero=True,
    )
    try:
        env.reset()
        robot = env.scene["robot"]
        root_pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
        initial_root_pos = root_pos.copy()
        initial_root_z = float(root_pos[2])
        steps: list[dict[str, Any]] = []
        first_fall_step: int | None = None
        fallen = False
        max_tilt = 0.0
        max_disp = 0.0
        action = torch.zeros((1, 10), device=env.device, dtype=torch.float32)
        for step in range(int(args.steps)):
            env.step(action)
            root_pos = robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
            root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
            tilt = float(common.tilt_deg_from_quat_xyzw(root_quat))
            command = env.commanded_base_velocity()[0].astype(np.float64)
            fallen_now = bool(
                common.fall_flags(
                    np.array([root_pos[2]]),
                    np.array([tilt]),
                    initial_z=np.array([initial_root_z]),
                    max_tilt_deg=FALL_TILT_DEG,
                    max_drop_m=FALL_DROP_M,
                )[0]
            )
            if fallen_now and not fallen:
                first_fall_step = step + 1
            fallen = fallen or fallen_now
            max_tilt = max(max_tilt, tilt)
            max_disp = max(max_disp, float(np.linalg.norm(root_pos - initial_root_pos)))
            steps.append({
                "step": step + 1,
                "root_pos_xyz": [float(v) for v in root_pos],
                "base_tilt_deg": tilt,
                "commanded_base_velocity": [float(v) for v in command],
                "fallen": bool(fallen),
            })
        payload = {
            "probe": "free_base_drawer",
            "status": "MEASURED",
            "label": "MEASURED",
            "teacher_config": str(args.teacher_config),
            "leg_models": str(args.leg_models),
            "num_envs": 1,
            "steps": int(args.steps),
            "seed": int(args.seed),
            "free_base": True,
            "hold_base_velocity_zero": True,
            "base_velocity_command": [0.0, 0.0, 0.0],
            "fall_definition": {"max_tilt_deg": FALL_TILT_DEG, "max_drop_m": FALL_DROP_M},
            "initial_root_pos_xyz": [float(v) for v in initial_root_pos],
            "initial_root_z": initial_root_z,
            "first_fall_step": first_fall_step,
            "fallen": bool(fallen),
            "max_tilt_deg": float(max_tilt),
            "max_root_displacement_m": float(max_disp),
            "steps_data": steps,
        }
        common.write_json(args.out, payload)
        return payload
    finally:
        env.close()


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--leg_models", default=os.environ.get("JEPLO_V2_MODELS") or "")
    ap.add_argument("--teacher_config", default=str(DEFAULT_TEACHER_CONFIG))
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", default=None)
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
    if int(args.steps) <= 0:
        print("--steps must be > 0", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, sort_keys=True))
        return 0
    if not _leg_models_ok(args.leg_models):
        print(
            "--leg_models must point to the frozen arm-aware v2 ONNX pair "
            f"(policy.onnx + sensor_estimator.onnx); got {args.leg_models!r}",
            file=sys.stderr,
        )
        return 2
    if not Path(args.teacher_config).is_file():
        print(f"--teacher_config not found: {args.teacher_config}", file=sys.stderr)
        return 2
    args.enable_cameras = False
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    try:
        payload = _run_probe(args)
        print(
            f"[probe_free_base] first_fall_step={payload['first_fall_step']} "
            f"fallen={payload['fallen']} max_tilt_deg={payload['max_tilt_deg']:.2f} "
            f"max_disp_m={payload['max_root_displacement_m']:.3f} out={args.out}",
            flush=True,
        )
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
