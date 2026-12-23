#!/usr/bin/env python3
"""Fall-test cells for one body card: no-fall rates, rate-limiter clipping, Newcombe pairs, logs.

One simulator launch runs cells sequentially on 256 envs; results are written atomically
after every cell and ``--resume`` skips cells already done with the same config hash.
The simulator path is UNTESTED IN SIMULATOR; ``--dry-run`` is pure CPU.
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


common = _load("_body_fall_eval_common", Path(__file__).with_name("body_common.py"))
arm_core = _load("_body_fall_arm_core", Path(__file__).with_name("arm_eval_core.py"))

SENSOR_SCRIPT = "body_fall_test"
FALL_TILT_DEG = 45.0
FALL_DROP_M = 0.15
RESULT_KEYS = (
    "schema",
    "script",
    "status",
    "label",
    "simulator_status",
    "config_hash",
    "harness_ok",
    "harness",
    "cells",
    "pairs",
    "wall_clock_s",
)


def _synthetic_replay() -> dict[str, Any]:
    """Tiny deterministic replay used only to build a dry-run plan when the real file is absent."""
    t = np.arange(25, dtype=np.float64)[:, None]
    pos = np.concatenate([0.2 * np.sin(2.0 * np.pi * t / 24.0 + i) + 0.5 * i * t / 24.0 for i in range(6)], axis=1)
    return {
        "joint_positions": pos,
        "episode_bounds": np.array([[0, pos.shape[0]]], dtype=np.int64),
        "joint_names": [f"joint{i}" for i in range(1, 7)],
        "dt": 0.05,
        "source_path": "synthetic",
        "source_sha256": "0" * 64,
        "path": "synthetic",
        "synthetic": True,
    }


def resolve_cells(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    cells = []
    for raw in cfg["cells"]:
        cell = {
            "id": str(raw["id"]),
            "column": str(raw["column"]),
            "arm": str(raw["arm"]),
            "duration_s": float(raw["duration_s"]),
            "steps": int(raw.get("steps", round(float(raw["duration_s"]) / float(cfg["step_dt_s"])))),
            "n": int(raw["n"]),
            "seed": int(raw["seed"]),
            "replay_speed": None if raw.get("replay_speed") is None else float(raw["replay_speed"]),
            "protocol": str(raw.get("protocol", "cell")),
            "commands": str(raw.get("commands", "column")),
            "arm_rate_limiter": str(raw.get("arm_rate_limiter", cfg.get("rate_limiter", "on"))),
            "walking_speed_mps": float(cfg["walking_speed_mps"]),
            "leg_gains": str(raw.get("leg_gains", "training")),
        }
        if cell["replay_speed"] is not None:
            cell["speed_vs_recorded"] = 2.5 * cell["replay_speed"]
        else:
            cell["speed_vs_recorded"] = None
        if cell["protocol"] == "old_test":
            cell["duration_s"] = float(cfg["step_dt_s"]) * cell["steps"]
        if cell["leg_gains"] not in common.LEG_GAIN_SPECS:
            raise ValueError(f"cell {cell['id']}: unknown leg_gains {cell['leg_gains']!r}")
        cell["leg_gains_spec"] = common.leg_gain_spec(cell["leg_gains"])
        cells.append(cell)
    ids = [c["id"] for c in cells]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate cell ids: {ids}")
    return cells


def _replay_for_plan(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    replay_path = Path(args.replay_arm)
    if replay_path.is_file():
        return common.load_replay_arm(replay_path), "file"
    if not args.dry_run:
        raise FileNotFoundError(f"replay_arm.npz not found: {replay_path}")
    return _synthetic_replay(), "SYNTHETIC (file absent; NOT RUN)"


def load_context(args: argparse.Namespace) -> dict[str, Any]:
    cfg = common.load_eval_config("body_fall_test.yaml")
    card = common.load_card(args.body)
    replay, replay_source = _replay_for_plan(args)
    cells = resolve_cells(cfg)
    identity = {
        "script": SENSOR_SCRIPT,
        "body": args.body,
        "card_sha": common.file_sha256(card["_path"]),
        "task_yaml_sha": common.file_sha256(
            common.REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v1.yaml"
        ),
        "fall_yaml_sha": common.file_sha256(common.CONFIGS_DIR / "body_fall_test.yaml"),
        "replay_sha": replay["source_sha256"],
        "checkpoint": args.checkpoint or card["checkpoint_path"],
        "random_init": bool(args.random_init),
        "seed": int(args.seed),
        "num_envs": int(args.num_envs),
        "cells": cells,
        "cell_filter": sorted(str(c) for c in args.cell) if getattr(args, "cell", None) else None,
    }
    return {
        "cfg": cfg,
        "card": card,
        "replay": replay,
        "replay_source": replay_source,
        "cells": cells,
        "config_hash": common.config_hash(identity),
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    ctx = load_context(args)
    cfg, card, replay, cells = ctx["cfg"], ctx["card"], ctx["replay"], ctx["cells"]
    log_fields = common.LOG_FIELDS
    saved_total = sum(
        min(c["n"], common.LOG_N_FALL + common.LOG_N_SURVIVE) * c["steps"] * common.LOG_FLOAT_DIM * 4 for c in cells
    )
    ring_max = max(c["n"] * c["steps"] * common.LOG_FLOAT_DIM * 4 for c in cells)
    log_plan = {
        "fields": log_fields,
        "field_dims": common.LOG_FIELD_DIMS,
        "floats_per_step": common.LOG_FLOAT_DIM,
        "bytes_per_step": common.LOG_FLOAT_DIM * 4,
        "saved_per_cell_limit": {"falling": common.LOG_N_FALL, "surviving": common.LOG_N_SURVIVE},
        "saved_bytes_total_uncompressed": int(saved_total),
        "ring_buffer_bytes_max": int(ring_max),
        "under_2gb": bool(saved_total < 2 * 1024**3 and ring_max < 2 * 1024**3),
    }
    for cell in cells:
        cell["rate_limiter_initial"] = (
            "zeros (stowed)" if cell["arm"] == "replay" else "first target (no startup clip)"
        )
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "config_hash": ctx["config_hash"],
        "body": args.body,
        "joint_names": common.policy_joint_names(),
        "card": {
            "path": card.get("_path"),
            "reference_no_fall": card.get("reference_no_fall"),
            "reference_no_fall_n": card.get("reference_no_fall_n"),
            "native_task_id": card.get("native_task_id"),
            "checkpoint_path": args.checkpoint or card["checkpoint_path"],
        },
        "checkpoint": args.checkpoint or card["checkpoint_path"],
        "seed": int(args.seed),
        "step_dt_s": float(cfg["step_dt_s"]),
        "replay": {
            "source": ctx["replay_source"],
            "path": str(args.replay_arm),
            "episodes": len(replay["episode_bounds"]),
            "frames": int(replay["joint_positions"].shape[0]),
            "dt_s": float(replay["dt"]),
            "source_sha256": replay["source_sha256"],
            "old_playback": "1 demo frame per 50 Hz step = 2.5x recorded speed",
        },
        "fall": {
            "tilt_deg": FALL_TILT_DEG,
            "drop_m": FALL_DROP_M,
            **cfg["fall"],
        },
        "leg_gains_specs": common.LEG_GAIN_SPECS,
        "rate_limiter": {"rate_hz": 50, "default_limits_rad": list(common.leg_bridge_defaults())},
        "cells": cells,
        "pairs": list(cfg["pairs"]),
        "harness": cfg["harness"],
        "logs": log_plan,
        "harness_ok": False,
        "wall_clock_s": None,
    }


def _cell_command(cell: dict[str, Any], n: int, cfg: dict[str, Any], capability_cfg: dict[str, Any] | None):
    if cell["commands"] == "capability":
        if capability_cfg is None:
            raise ValueError("capability_cfg is required for capability-command cells")
        seed_n = int(cell.get("command_n", n))
        sampled = arm_core.sample_capability_commands(seed_n, capability_cfg, seed=int(cell["seed"]))
        if seed_n != n:
            reps = int(np.ceil(n / seed_n))
            sampled = np.tile(sampled, (reps, 1))[:n]
        lin_vel = sampled[:, :2].astype(np.float32)
        yaw_rate = sampled[:, 2:3].astype(np.float32)
    elif cell["column"] == "walking":
        lin_vel = np.zeros((n, 2), dtype=np.float32)
        lin_vel[:, 0] = float(cfg["walking_speed_mps"])
        yaw_rate = np.zeros((n, 1), dtype=np.float32)
    else:
        lin_vel = np.zeros((n, 2), dtype=np.float32)
        yaw_rate = np.zeros((n, 1), dtype=np.float32)
    hand_pos, hand_quat = common.stowed_hand_pose(np.zeros(6))
    return {
        "hand_pos": np.tile(hand_pos.astype(np.float32)[None], (n, 1)),
        "hand_quat": np.tile(hand_quat.astype(np.float32)[None], (n, 1)),
        "base_lin_vel": lin_vel,
        "base_yaw_rate": yaw_rate,
        "static_smooth": False,
        "payload_kg": 0.0,
    }


def _cell_arm_targets(cell: dict[str, Any], replay: dict[str, Any], cfg: dict[str, Any], n: int) -> dict[str, Any]:
    steps = int(cell["steps"])
    if cell["arm"] == "replay":
        raw = common.replay_stream(replay, n, steps, float(cell["replay_speed"]))
        initial = np.zeros((n, 6), dtype=np.float64)
    elif cell["arm"] == "static_poses":
        poses = common.sample_static_poses(replay, int(cfg["static_pose_count"]), int(cfg["static_pose_seed"]))
        posed = common.static_pose_stream(poses, n)
        raw = np.tile(posed[None], (steps, 1, 1))
        initial = posed.copy()
    elif cell["arm"] == "stowed":
        raw = np.zeros((steps, n, 6), dtype=np.float64)
        initial = np.zeros((n, 6), dtype=np.float64)
    else:
        raise ValueError(f"unknown arm mode {cell['arm']!r}")
    limited = common.rate_limit_targets(raw, initial_q=initial)
    clipped = {k: v for k, v in limited.items() if k != "limited"}
    return {"stream": limited["limited"], "clipped": clipped}


def run_cell(
    env: Any,
    body: Any,
    card: dict[str, Any],
    cell: dict[str, Any],
    *,
    replay: dict[str, Any],
    cfg: dict[str, Any],
    body_name: str,
    capability_cfg: dict[str, Any] | None = None,
    log_path: Path | None = None,
    write_logs: bool = True,
    device: Any = None,
    on_step: Any = None,
    stop_step: int | None = None,
    on_started: Any = None,
) -> dict[str, Any]:
    """Run one cell through the shared loop; all env calls happen on env.unwrapped."""
    del device  # loop uses env.device (wrapper exposes it)
    n = int(cell["n"])
    steps = int(cell["steps"])
    command = _cell_command(cell, n, cfg, capability_cfg)
    arm = _cell_arm_targets(cell, replay, cfg, n)
    command["arm_targets"] = arm["stream"]
    run = common.run_eval_loop(
        env,
        body,
        body_name=body_name,
        node_kind="cell",
        node_id=str(cell["id"]),
        steps=steps,
        n_score=n,
        dt=float(cfg["step_dt_s"]),
        gains_spec=cell["leg_gains_spec"],
        command=command,
        log_path=log_path,
        write_logs=write_logs,
        capture_metrics=False,
        tilt_deg=FALL_TILT_DEG,
        drop_m=FALL_DROP_M,
        on_step=on_step,
        stop_step=stop_step,
        on_started=on_started,
    )
    fallen = run["fallen_all"][:n]
    fell_old = run["fell_old_all"][:n]
    fell_env = run["fell_env_all"][:n]
    reason_np = run["reason_all"][:n]
    no_fall = int((~fallen).sum())
    no_fall_old = int((~fell_old).sum())
    no_fall_env = int((~fell_env).sum())
    clipped = arm["clipped"]
    result = {
        "id": cell["id"],
        "column": cell["column"],
        "arm": cell["arm"],
        "leg_gains": cell["leg_gains"],
        "leg_gains_spec": cell["leg_gains_spec"],
        "leg_gains_actuator": run["gains"],
        "replay_speed": cell["replay_speed"],
        "speed_vs_recorded": cell["speed_vs_recorded"],
        "seed": int(cell["seed"]),
        "n": n,
        "steps": steps,
        "duration_s": steps * float(cfg["step_dt_s"]),
        "joint_names": run["joint_names"],
        "no_fall": no_fall,
        "no_fall_rate": no_fall / n,
        "no_fall_wilson": common.wilson_report(no_fall, n),
        "no_fall_old_rule": no_fall_old,
        "no_fall_old_rule_rate": no_fall_old / n,
        "no_fall_old_rule_wilson": common.wilson_report(no_fall_old, n),
        "no_fall_env_mask_rate": no_fall_env / n,
        "fall_reasons": {
            "tilt": int((reason_np == 1).sum()),
            "drop": int((reason_np == 2).sum()),
            "env_fall": int((reason_np == 3).sum()),
        },
        "env_fall_steps": run["env_fall_steps"],
        "rate_limiter_clipped_share": clipped["clipped_share"],
        "rate_limiter_clipped_any_share": clipped["clipped_any_share"],
        "rate_limiter_clipped_joint_share": clipped["clipped_joint_share"],
        "rate_limiter_max_raw_step_rad": clipped["max_raw_step_rad"],
        "rate_limiter_step_limits_rad": clipped["step_limits_rad"],
        "log": run["log"],
    }
    return result


def evaluate_harness(cells: dict[str, dict[str, Any]], cfg: dict[str, Any], card: dict[str, Any]) -> dict[str, Any]:
    harness_cfg = cfg["harness"]
    tol = float(harness_cfg["p_reference_tolerance"])
    min_cell = float(harness_cfg["reference_min_no_fall"])
    ref = card.get("reference_no_fall")
    p = cells.get("P")
    p_rate = None if p is None else float(p["no_fall_old_rule_rate"])
    ref_ok = None
    p_diff = None
    if ref is None:
        reason = "card has no reference_no_fall"
    elif p_rate is None:
        reason = "cell P not run yet"
    else:
        p_diff = p_rate - float(ref)
        ref_ok = bool(abs(p_diff) <= tol)
        reason = None if ref_ok else f"P differs from reference by {p_diff:.4f} (tolerance {tol})"
    reference_cells = list(harness_cfg["reference_cells"])
    cell_rates = {cid: float(cells[cid]["no_fall_rate"]) for cid in reference_cells if cid in cells}
    cells_ok = bool(len(cell_rates) == len(reference_cells) and all(r >= min_cell for r in cell_rates.values()))
    ok = bool(ref_ok is True and cells_ok)
    if reason is None and not cells_ok:
        reason = f"reference cells {reference_cells} below {min_cell}: {cell_rates}"
    return {
        "ok": ok,
        "reason": reason,
        "p_cell_present": p is not None,
        "p_reference_no_fall": ref,
        "p_no_fall_old_rule_rate": p_rate,
        "p_difference": p_diff,
        "p_within_tolerance": ref_ok,
        "tolerance": tol,
        "reference_cell_rates": cell_rates,
        "reference_cells_ok": cells_ok,
        "reference_min_no_fall": min_cell,
    }


def compose_payload(
    ctx: dict[str, Any],
    args: argparse.Namespace,
    results: dict[str, dict[str, Any]],
    *,
    status: str,
    wall_clock_s: float | None,
) -> dict[str, Any]:
    cfg, card = ctx["cfg"], ctx["card"]
    ordered = {cell["id"]: results[cell["id"]] for cell in ctx["cells"] if cell["id"] in results}
    present_pairs = [
        pair for pair in cfg["pairs"] if all(part in ordered for part in str(pair).split("-"))
    ]
    pairs = common.compare_pairs(ordered, present_pairs) if present_pairs else []
    harness = evaluate_harness(ordered, cfg, card)
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": status,
        "label": "MEASURED",
        "simulator_status": "RAN IN SIMULATOR",
        "config_hash": ctx["config_hash"],
        "body": args.body,
        "joint_names": common.policy_joint_names(),
        "card": {
            "path": card.get("_path"),
            "reference_no_fall": card.get("reference_no_fall"),
            "reference_no_fall_n": card.get("reference_no_fall_n"),
            "native_task_id": card.get("native_task_id"),
            "trained_leg_gains": card["trained_leg_gains"],
        },
        "checkpoint": args.checkpoint or card["checkpoint_path"],
        "random_init": bool(args.random_init),
        "seed": int(args.seed),
        "step_dt_s": float(cfg["step_dt_s"]),
        "replay": {
            "path": str(args.replay_arm),
            "episodes": len(ctx["replay"]["episode_bounds"]),
            "frames": int(ctx["replay"]["joint_positions"].shape[0]),
            "dt_s": float(ctx["replay"]["dt"]),
            "source_sha256": ctx["replay"]["source_sha256"],
        },
        "cells": ordered,
        "pairs": pairs,
        "harness": harness,
        "harness_ok": bool(harness["ok"]),
        "logs": {
            "dir": str(Path(args.out_dir) / "logs"),
            "fields": list(common.LOG_FIELDS),
            "n_fall": common.LOG_N_FALL,
            "n_survive": common.LOG_N_SURVIVE,
            "total_bytes": int(sum((r.get("log") or {}).get("bytes", 0) for r in ordered.values())),
        },
        "wall_clock_s": wall_clock_s,
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", required=True, help="body card name in policy/locomotion/bodies/cards")
    ap.add_argument("--replay-arm", default="replay_arm.npz")
    ap.add_argument("--checkpoint", default=None, help="override the card checkpoint path")
    ap.add_argument("--random-init", action="store_true", help="random weights (fake-env/plumbing tests)")
    ap.add_argument("--out-dir", default="outputs/s22_status/tests/body_fall")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--cell", action="append", default=None, help="run only these cell ids (default all)")
    ap.add_argument("--no-logs", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip cells already in the result JSON (same config hash)")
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

    ctx = load_context(args)
    cfg, card, replay, cells = ctx["cfg"], ctx["card"], ctx["replay"], ctx["cells"]
    if args.cell:
        wanted = set(args.cell)
        cells = [c for c in cells if c["id"] in wanted]
        if not cells:
            raise SystemExit(f"no cells matched {sorted(wanted)}")
        ctx["cells"] = cells
    out_dir = Path(args.out_dir)
    out_path = out_dir / f"body_fall_test_{args.body}.json"
    results: dict[str, dict[str, Any]] = {}
    if args.resume:
        existing = common.load_resume(out_path, ctx["config_hash"])
        if existing is not None:
            results = {
                cid: row for cid, row in (existing.get("cells") or {}).items()
                if cid in {c["id"] for c in cells}
            }
    pending = [c for c in cells if c["id"] not in results]
    started = time.monotonic()
    if pending:
        app = None
        env = None
        marker = {"printed": False}

        def _on_started() -> None:
            if not marker["printed"]:
                print("[body_fall_test] STARTED", flush=True)
                marker["printed"] = True

        try:
            app = common.launch_app(args, enable_cameras=False)
            env, _raw_env = _setup_env(args)
            device = str(env.device)
            body = common.load_body_backend(
                args.body, checkpoint=args.checkpoint, device=device, random_init=args.random_init
            )
            capability_cfg = arm_core.load_capability(
                common.REPO_ROOT / "configs/capabilities/jeplo_adapted.yaml"
            )
            for cell in pending:
                common.seed_env(env, int(cell["seed"]))
                log_path = None if args.no_logs else out_dir / "logs" / f"{args.body}_cell_{cell['id']}.npz"
                t0 = time.monotonic()
                row = run_cell(
                    env,
                    body,
                    card,
                    cell,
                    replay=replay,
                    cfg=cfg,
                    capability_cfg=capability_cfg,
                    body_name=args.body,
                    log_path=log_path,
                    write_logs=not args.no_logs,
                    on_started=_on_started,
                )
                row["wall_clock_s"] = time.monotonic() - t0
                results[cell["id"]] = row
                remaining = [c["id"] for c in cells if c["id"] not in results]
                payload = compose_payload(
                    ctx,
                    args,
                    results,
                    status="PARTIAL" if remaining else "MEASURED",
                    wall_clock_s=time.monotonic() - started,
                )
                common.write_json(out_path, payload)
                print(
                    f"[fall] cell {cell['id']}: no_fall={row['no_fall_rate']:.3f} "
                    f"old_rule={row['no_fall_old_rule_rate']:.3f} "
                    f"clipped={row['rate_limiter_clipped_share']:.3f} wall={row['wall_clock_s']:.2f}s",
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
    all_done = len(results) == len(cells)
    prior_wall = None
    if all_done and args.resume:
        existing = common.load_resume(out_path, ctx["config_hash"])
        if existing is not None and not pending:
            prior_wall = existing.get("wall_clock_s")
    payload = compose_payload(
        ctx,
        args,
        results,
        status="MEASURED" if all_done else "PARTIAL",
        wall_clock_s=float(prior_wall) if prior_wall is not None else time.monotonic() - started,
    )
    common.write_json(out_path, payload)
    print(
        f"[fall] wrote {out_path} cells={len(results)}/{len(cells)} "
        f"harness_ok={payload['harness_ok']} wall={payload['wall_clock_s']:.2f}s",
        flush=True,
    )
    return 0


def _setup_env(args: argparse.Namespace):
    return common.setup_whole_body_play(args, int(args.num_envs))


if __name__ == "__main__":
    raise SystemExit(main())
