#!/usr/bin/env python3
"""Probe P3: bridge isolation conditions A-F (base free, 128 envs, 600 steps, untrained Gaussian arm).

A is legacy_bridge as S18 with arm moving (Gaussian std 1.0); B = A with the arm action zeroed;
C = B + leg_rate_50hz; D = arm moving + leg_rate_50hz + fix_dcpc_order; E = D + arm_lidar_mask;
F = E + arm_target_rate_limit (all fixes). Recipe base pin is off via a temporary variant teacher
YAML; teacher.yaml is never edited. ``--dry-run`` prints the table on CPU; sim path UNTESTED.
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
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

TASK_ID = "Cerberus-Go2Arx5-ArticulatedOpen-v0"
TEACHER_YAML = "policy/manipulation/skills/articulated_open/teacher.yaml"


def sample_untrained_arm_policy(seed: int, num_envs: int, steps: int, *, std: float = 1.0) -> np.ndarray:
    """(steps, num_envs, 10) actions: Gaussian arm targets std 1.0, random gripper sign, zero base."""
    rng = np.random.default_rng(int(seed))
    actions = np.zeros((int(steps), int(num_envs), 10), dtype=np.float32)
    actions[..., :6] = rng.normal(0.0, float(std), size=(int(steps), int(num_envs), 6)).astype(np.float32)
    actions[..., 6] = np.where(rng.random((int(steps), int(num_envs))) < 0.5, 1.0, -1.0).astype(np.float32)
    return actions


def write_base_free_teacher_config(out_dir: Path) -> Path:
    """Write a temporary teacher.yaml copy with recipe.pin_base=false (lab switches off)."""
    base = yaml.safe_load((_REPO_ROOT / TEACHER_YAML).read_text(encoding="utf-8")) or {}
    recipe = base.setdefault("recipe", {})
    recipe["pin_base"] = False
    switches = recipe.setdefault("switches", {})
    for name in ("success_termination", "stage_gating", "staged_reset_buffer", "start_open_curriculum", "push_or_hook"):
        switches[name] = False
    out = Path(out_dir) / "teacher_base_free.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return out


def build_condition_table() -> list[dict[str, Any]]:
    rows = []
    for name in common.P3_CONDITION_ORDER:
        cond = common.P3_CONDITIONS[name]
        rows.append({
            "condition": name,
            "legacy_bridge": bool(cond.get("legacy_bridge", False)),
            "bridge_flags": dict(cond.get("bridge_flags", {})),
            "arm_action": str(cond.get("arm_action", "random")),
            "effective_flags": common.resolve_p3_flags(cond),
        })
    return rows


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "probe": "P3",
        "status": "DRY_RUN",
        "conditions": build_condition_table(),
        "defaults": dict(common.P3_DEFAULTS),
        "seed": int(args.seed),
        "out_dir": str(args.out_dir),
        "leg_models": str(args.leg_models),
        "label": "UNTESTED IN SIMULATOR",
    }


def _run_condition(args: argparse.Namespace, name: str, variant_yaml: Path, actions: np.ndarray) -> dict[str, Any]:
    import gymnasium as gym
    import torch

    # Patch the config path BEFORE env_cfg/teacher_env import reads it.
    import policy.manipulation.skills.articulated_open.staged_reset_buffer as srb

    srb.DEFAULT_TEACHER_CONFIG = variant_yaml
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all(gym)
    cond = common.P3_CONDITIONS[name]
    actions = common.apply_p3_arm_action(actions, cond)
    env_cfg = load_env_cfg(TASK_ID)
    num_envs = int(args.num_episodes)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = int(args.seed)
    if getattr(args, "device", None):
        env_cfg.sim.device = str(args.device)
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=str(args.leg_models),
        seed=int(args.seed),
        legacy_bridge=bool(cond.get("legacy_bridge", False)),
        bridge_flags=dict(cond.get("bridge_flags", {})),
        experiment_tag=f"p3_{name}",
    )
    try:
        env.reset()
        robot = env.scene["robot"]
        root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
        root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
        initial_z = root_z.copy()
        tilt = common.tilt_deg_from_quat_xyzw(root_q)
        fallen = common.fall_flags(root_z, tilt, initial_z=initial_z, max_tilt_deg=args.fall_tilt_deg,
                                   max_drop_m=args.fall_drop_m)
        max_tilt = tilt.copy()
        for step in range(int(args.steps)):
            act = torch.as_tensor(actions[step], device=env.device, dtype=torch.float32)
            env.step(act)
            root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
            root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
            tilt = common.tilt_deg_from_quat_xyzw(root_q)
            max_tilt = np.maximum(max_tilt, tilt)
            fallen |= common.fall_flags(root_z, tilt, initial_z=initial_z,
                                        max_tilt_deg=args.fall_tilt_deg, max_drop_m=args.fall_drop_m)
        no_fall = int((~fallen).sum())
        summary = common.wilson_summary(no_fall, num_envs)
        return {
            "condition": name,
            "arm_action": str(cond.get("arm_action", "random")),
            "effective_flags": common.resolve_p3_flags(cond),
            "env_episodes": num_envs,
            "steps": int(args.steps),
            "fall_tilt_deg": float(args.fall_tilt_deg),
            "fall_drop_m": float(args.fall_drop_m),
            "no_fall_rate": summary["rate"],
            "wilson_ci_95": [summary["wilson_lo"], summary["wilson_hi"]],
            "tilt_percentiles_deg": common.tilt_percentiles(max_tilt),
            "base_free": True,
            "recipe_label": getattr(env, "_recipe", {}).get("label", ""),
        }
    finally:
        env.close()


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--leg_models", required=True, help="frozen arm-aware v2 ONNX dir")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=int(common.P3_DEFAULTS["seed"]))
    ap.add_argument("--num-episodes", type=int, default=int(common.P3_DEFAULTS["num_episodes"]))
    ap.add_argument("--steps", type=int, default=int(common.P3_DEFAULTS["steps"]))
    ap.add_argument("--arm-action-std", type=float, default=float(common.P3_DEFAULTS["arm_action_std"]))
    ap.add_argument("--fall-tilt-deg", type=float, default=float(common.P3_DEFAULTS["fall_tilt_deg"]))
    ap.add_argument("--fall-drop-m", type=float, default=float(common.P3_DEFAULTS["fall_drop_m"]))
    ap.add_argument("--device", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)  # conflict_handler resolve lets the launcher --device win
        ap.set_defaults(enable_cameras=False)  # no cameras: RTX renderer stalls under --headless
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    ap = build_parser(add_launcher=not cpu_only)
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if not Path(args.leg_models).exists():
        print(f"[probe_p3] --leg_models missing: {args.leg_models}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    variant_yaml = write_base_free_teacher_config(out_dir)
    actions = sample_untrained_arm_policy(args.seed, args.num_episodes, args.steps, std=args.arm_action_std)
    names = args.conditions or list(common.P3_CONDITION_ORDER)
    args.enable_cameras = False
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    results: list[dict[str, Any]] = []
    rc = 0
    try:
        for name in names:
            if name not in common.P3_CONDITIONS:
                raise SystemExit(f"unknown P3 condition {name!r}; expected {list(common.P3_CONDITIONS)}")
            t0 = time.monotonic()
            row = _run_condition(args, name, variant_yaml, actions)
            row["wall_clock_s"] = time.monotonic() - t0
            results.append(row)
            common.write_json(out_dir / f"p3_{name}.json", row)
            print(f"[probe_p3] {name}: no_fall={row['no_fall_rate']:.4f} "
                  f"CI={row['wilson_ci_95']}", flush=True)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    summary = {"probe": "P3", "status": "MEASURED" if rc == 0 else "FAILED",
               "defaults": dict(common.P3_DEFAULTS), "conditions": results}
    common.write_json(out_dir / "p3_summary.json", summary)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
