#!/usr/bin/env python3
"""Whole-body Play test: no-fall rates, hand/velocity errors, gates, atomic per-scenario writes.

Every body runs the same scenario seeds and loop; one simulator launch runs all bodies and
scenarios sequentially. ``--resume`` skips finished scenarios with the same config hash.
Simulator path is UNTESTED IN SIMULATOR; ``--dry-run`` is pure CPU.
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


common = _load("_body_test_common", Path(__file__).with_name("body_common.py"))

SENSOR_SCRIPT = "body_test"
SKIP_FIRST_S = 2.0
RESULT_KEYS = (
    "schema",
    "script",
    "status",
    "label",
    "simulator_status",
    "config_hash",
    "gates_ok",
    "gates",
    "bodies",
    "wall_clock_s",
)


def _synthetic_replay() -> dict[str, Any]:
    t = np.arange(25, dtype=np.float64)[:, None]
    pos = np.concatenate([0.2 * np.sin(2.0 * np.pi * t / 24.0 + i) + 0.5 * i * t / 24.0 for i in range(6)], axis=1)
    return {
        "joint_positions": pos,
        "episode_bounds": np.array([[0, pos.shape[0]]], dtype=np.int64),
        "joint_names": [f"joint{i}" for i in range(1, 7)],
        "dt": 0.05,
        "source_path": "synthetic",
        "source_sha256": "0" * 64,
        "synthetic": True,
    }


def resolve_scenarios(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    dt = float(cfg["step_dt_s"])
    out = []
    for raw in cfg["scenarios"]:
        steps = round(float(cfg["duration_s"]) / dt)
        replay_speed = None if raw.get("replay_speed") is None else float(raw["replay_speed"])
        out.append(
            {
                "name": str(raw["name"]),
                "family": str(raw["family"]),
                "command": str(raw["command"]),
                "n": int(raw["n"]),
                "steps": steps,
                "duration_s": steps * dt,
                "seed": int(raw["seed"]),
                "payload_kg": float(raw.get("payload_kg", 0.0)),
                "replay_speed": replay_speed,
                "speed_vs_recorded": None if replay_speed is None else 2.5 * replay_speed,
                "walking_speed_mps": float(cfg["walking_speed_mps"]),
            }
        )
    return out


def checkpoint_for(args: argparse.Namespace, body: str) -> str | None:
    """Resolve ``--checkpoint PATH`` (all bodies) or repeated ``NAME=PATH`` overrides."""
    if not args.checkpoint:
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


def _replay_for_plan(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    replay_path = Path(args.replay_arm)
    if replay_path.is_file():
        return common.load_replay_arm(replay_path), "file"
    if not args.dry_run:
        raise FileNotFoundError(f"replay_arm.npz not found: {replay_path}")
    return _synthetic_replay(), "SYNTHETIC (file absent; NOT RUN)"


def _body_identity(args: argparse.Namespace, body: str, card: dict[str, Any], cfg: dict[str, Any], replay: dict[str, Any], scenarios: list[dict[str, Any]]) -> str:
    return common.config_hash(
        {
            "script": SENSOR_SCRIPT,
            "body": body,
            "card_sha": common.file_sha256(card["_path"]),
            "task_yaml_sha": common.file_sha256(
                common.REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v1.yaml"
            ),
            "test_yaml_sha": common.file_sha256(common.CONFIGS_DIR / "body_test.yaml"),
            "replay_sha": replay["source_sha256"],
            "checkpoint": checkpoint_for(args, body) or card["checkpoint_path"],
            "random_init": bool(args.random_init),
            "seed": int(args.seed),
            "scenarios": scenarios,
        }
    )


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    cfg = common.load_eval_config("body_test.yaml")
    replay, replay_source = _replay_for_plan(args)
    scenarios = resolve_scenarios(cfg)
    bodies = {}
    max_envs = int(cfg["max_envs"])
    for name in args.body:
        card = common.load_card(name)
        bodies[name] = {
            "card": card.get("_path"),
            "checkpoint": checkpoint_for(args, name) or card["checkpoint_path"],
            "random_init": bool(args.random_init),
            "native_task_id": card["native_task_id"],
            "trained_leg_gains": card["trained_leg_gains"],
            "reference_no_fall": card.get("reference_no_fall"),
            "config_hash": _body_identity(args, name, card, cfg, replay, scenarios),
        }
    ring_max = max(max_envs * s["steps"] * common.LOG_FLOAT_DIM * 4 for s in scenarios)
    saved_total = sum(
        min(s["n"], common.LOG_N_FALL + common.LOG_N_SURVIVE) * s["steps"] * common.LOG_FLOAT_DIM * 4 for s in scenarios
    )
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "gates_ok": False,
        "bodies": bodies,
        "joint_names": common.policy_joint_names(),
        "step_dt_s": float(cfg["step_dt_s"]),
        "replay": {
            "source": replay_source,
            "path": str(args.replay_arm),
            "episodes": len(replay["episode_bounds"]),
            "frames": int(replay["joint_positions"].shape[0]),
            "dt_s": float(replay["dt"]),
            "source_sha256": replay["source_sha256"],
            "old_playback": "1 demo frame per 50 Hz step = 2.5x recorded speed",
        },
        "max_envs": max_envs,
        "scenarios": scenarios,
        "error_thresholds_m": cfg["error_thresholds_m"],
        "gates": cfg["gates"],
        "logs": {
            "fields": list(common.LOG_FIELDS),
            "field_dims": common.LOG_FIELD_DIMS,
            "floats_per_step": common.LOG_FLOAT_DIM,
            "bytes_per_step": common.LOG_FLOAT_DIM * 4,
            "ring_buffer_bytes_max": int(ring_max),
            "saved_bytes_total_uncompressed": int(saved_total),
            "under_2gb": bool(saved_total < 2 * 1024**3 and ring_max < 2 * 1024**3),
        },
        "wall_clock_s": None,
    }


def _scenario_command(scenario: dict[str, Any], num_envs: int, cfg: dict[str, Any], card: dict[str, Any], replay: dict[str, Any]) -> dict[str, Any]:
    family = scenario["family"]
    if family == "replay":
        path = common.hand_path_from_replay(replay, num_envs, scenario["steps"], float(scenario["replay_speed"]))
        hand_pos = path["hand_pos"].astype(np.float32)
        hand_quat = path["hand_quat"].astype(np.float32)
        static_smooth = False
    else:
        if family == "stretched":
            pos, quat = common.stowed_hand_pose(np.asarray(cfg["stretched_arm_q"], dtype=np.float64))
            hand_pos = np.tile(pos.astype(np.float32)[None], (num_envs, 1))
            hand_quat = np.tile(quat.astype(np.float32)[None], (num_envs, 1))
        else:
            sampled = common.sample_hand_targets(family, num_envs, int(scenario["seed"]))
            hand_pos = sampled["hand_pos"].astype(np.float32)
            hand_quat = sampled["hand_quat"].astype(np.float32)
        static_smooth = True
    if scenario["command"] == "walking":
        lin_vel = np.zeros((num_envs, 2), dtype=np.float32)
        lin_vel[:, 0] = float(scenario["walking_speed_mps"])
    else:
        lin_vel = np.zeros((num_envs, 2), dtype=np.float32)
    yaw_rate = np.zeros((num_envs, 1), dtype=np.float32)
    move_duration = float(common.task_config("joint_body_v1")["targets"]["move_duration_s"])
    return {
        "hand_pos": hand_pos,
        "hand_quat": hand_quat,
        "base_lin_vel": lin_vel,
        "base_yaw_rate": yaw_rate,
        "static_smooth": static_smooth,
        "move_duration_s": move_duration,
        "initial_arm_stowed": bool(scenario["name"] == "walking_stowed"),
        "payload_kg": float(scenario["payload_kg"]),
    }


def _metric(active: np.ndarray, values: np.ndarray, fn: str) -> float | None:
    if not bool(active.any()):
        return None
    vals = values[active]
    return float(np.median(vals)) if fn == "median" else float(np.percentile(vals, 90))


def run_scenario(
    env: Any,
    body: Any,
    card: dict[str, Any],
    scenario: dict[str, Any],
    cfg: dict[str, Any],
    replay: dict[str, Any],
    *,
    body_name: str,
    log_path: Path | None = None,
    write_logs: bool = True,
    device: Any = None,
    on_step: Any = None,
    stop_step: int | None = None,
    on_started: Any = None,
) -> dict[str, Any]:
    """Run one body-test scenario through the shared loop; all env calls happen on env.unwrapped."""
    del device  # loop uses env.device (wrapper exposes it)
    num_envs = int(env.num_envs)
    n = int(scenario["n"])
    steps = int(scenario["steps"])
    if n > num_envs:
        raise ValueError(f"env num_envs {num_envs} < scenario n {n}")
    dt = float(cfg["step_dt_s"])
    command = _scenario_command(scenario, num_envs, cfg, card, replay)
    run = common.run_eval_loop(
        env,
        body,
        body_name=body_name,
        node_kind="scenario",
        node_id=scenario["name"],
        steps=steps,
        n_score=n,
        dt=dt,
        gains_spec=card["trained_leg_gains"],
        command=command,
        log_path=log_path,
        write_logs=write_logs,
        capture_metrics=True,
        tilt_deg=45.0,
        drop_m=0.15,
        drop_is_fall=False,
        on_step=on_step,
        stop_step=stop_step,
        on_started=on_started,
    )
    metrics = run["metrics"]
    fall_step = run["fall_step_all"][:n]
    steps_idx = np.arange(steps, dtype=np.int64)[:, None]
    skip_steps = round(SKIP_FIRST_S / dt)
    active = (steps_idx >= skip_steps) & (
        (fall_step[None, :] < 0) | (steps_idx < fall_step[None, :])
    )
    n_samples = int(active.sum())
    pos = metrics["pos_err"]
    ori = metrics["ori_err"]
    vel = metrics["vel_err"]
    thr = cfg["error_thresholds_m"]
    pos_active = pos[active]
    within_3 = float(np.sum(pos_active <= float(thr["within_3cm"])) / n_samples) if n_samples else None
    within_5 = float(np.sum(pos_active <= float(thr["within_5cm"])) / n_samples) if n_samples else None

    fallen = run["fallen_all"][:n]
    fell_old = run["fell_old_all"][:n]
    fell_env = run["fell_env_all"][:n]
    reason_np = run["reason_all"][:n]
    no_fall = int((~fallen).sum())
    no_fall_old = int((~fell_old).sum())
    no_fall_env = int((~fell_env).sum())
    payload_kg = float(scenario["payload_kg"])
    result = {
        "name": scenario["name"],
        "family": scenario["family"],
        "command": scenario["command"],
        "seed": int(scenario["seed"]),
        "n": n,
        "steps": steps,
        "duration_s": steps * dt,
        "joint_names": run["joint_names"],
        "payload_kg": payload_kg,
        "payload_applied": True,
        "replay_speed": scenario.get("replay_speed"),
        "speed_vs_recorded": scenario.get("speed_vs_recorded"),
        "leg_gains_spec": card["trained_leg_gains"],
        "leg_gains_actuator": run["gains"],
        "no_fall": no_fall,
        "no_fall_rate": no_fall / n,
        "no_fall_wilson": common.wilson_report(no_fall, n),
        "no_fall_old_rule_rate": no_fall_old / n,
        "no_fall_env_mask_rate": no_fall_env / n,
        "fall_reasons": {
            "tilt": int((reason_np == 1).sum()),
            "drop": int((reason_np == 2).sum()),
            "env_fall": int((reason_np == 3).sum()),
        },
        "metrics_window": {
            "skip_first_s": float(SKIP_FIRST_S),
            "exclude_steps_at_or_after_fall": True,
            "n_samples": n_samples,
        },
        "hand_position_error_m": {
            "median": _metric(active, pos, "median"),
            "p90": _metric(active, pos, "p90"),
        },
        "hand_orientation_error_rad": {
            "median": _metric(active, ori, "median"),
            "p90": _metric(active, ori, "p90"),
        },
        "hand_within_3cm_share": within_3,
        "hand_within_5cm_share": within_5,
        "velocity_error_mps": {
            "median": _metric(active, vel, "median"),
            "p90": _metric(active, vel, "p90"),
        },
        "log": run["log"],
    }
    if scenario["name"] == "low":
        heights = metrics["heights"]
        pitches = np.degrees(metrics["pitches"])
        if n_samples:
            result["body_height_m"] = {
                "median": float(np.median(heights[active])),
                "p90": float(np.percentile(heights[active], 90)),
                "min": float(np.min(heights[active])),
                "max": float(np.max(heights[active])),
            }
            result["body_pitch_deg"] = {
                "median": float(np.median(pitches[active])),
                "p90": float(np.percentile(pitches[active], 90)),
                "min": float(np.min(pitches[active])),
                "max": float(np.max(pitches[active])),
            }
        else:
            result["body_height_m"] = None
            result["body_pitch_deg"] = None
    return result


def evaluate_gates(cfg: dict[str, Any], results_by_body: dict[str, dict[str, Any]]) -> dict[str, Any]:
    gate_cfg = cfg["gates"]
    min_rate = float(gate_cfg["min_no_fall"])
    replay_cfg = gate_cfg["replay_comparison"]
    versus = str(replay_cfg["versus_body"])
    out: dict[str, dict[str, Any]] = {}
    for body, payload in results_by_body.items():
        scenarios = payload["scenarios"]
        no_fall_checks = {}
        for name in gate_cfg["no_fall_scenarios"]:
            row = scenarios.get(name)
            if row is None:
                no_fall_checks[name] = {"status": "MISSING", "min": min_rate, "ok": False}
                continue
            no_fall_checks[name] = {
                "rate": row["no_fall_rate"],
                "n": row["n"],
                "wilson": row["no_fall_wilson"],
                "min": min_rate,
                "ok": bool(row["no_fall_rate"] >= min_rate),
            }
        comparison: dict[str, Any]
        comp_ok: bool | None
        reasons: list[str] = []
        if body == versus:
            comparison = {"status": "NOT APPLICABLE (this is the reference body)", "scenarios": {}}
            comp_ok = None
        elif versus not in results_by_body:
            comparison = {"status": f"NOT RUN ({versus} not in --body)", "scenarios": {}}
            comp_ok = None
            reasons.append(f"comparison body {versus} not run")
        else:
            comp_rows = {}
            for name in replay_cfg["scenarios"]:
                a = scenarios.get(name)
                b = results_by_body[versus]["scenarios"].get(name)
                if a is None or b is None:
                    comp_rows[name] = {"status": "MISSING", "ok": False}
                    continue
                iv = common.newcombe_diff_interval(a["no_fall"], a["n"], b["no_fall"], b["n"])
                comp_rows[name] = {
                    **iv,
                    "versus": versus,
                    "rule": str(replay_cfg["rule"]),
                    "ok": bool(iv["lo"] > 0.0),
                }
            comp_ok = bool(comp_rows) and all(bool(r["ok"]) for r in comp_rows.values())
            comparison = {"status": "MEASURED", "scenarios": comp_rows}
        no_fall_ok = all(bool(c["ok"]) for c in no_fall_checks.values())
        if not no_fall_ok:
            reasons.append("no-fall gate failed or scenario missing")
        if body == versus:
            gates_ok = bool(no_fall_ok)
            reasons.append("reference body: replay comparison not applicable")
        elif comp_ok is None:
            gates_ok = False
        else:
            gates_ok = bool(no_fall_ok and comp_ok)
            if not comp_ok:
                reasons.append("replay path not clearly above v2.1")
        out[body] = {
            "no_fall": no_fall_checks,
            "no_fall_ok": bool(no_fall_ok),
            "replay_comparison": comparison,
            "replay_comparison_ok": comp_ok,
            "gates_ok": gates_ok,
            "reasons": reasons,
        }
    return out


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", nargs="+", required=True, help="body card name(s)")
    ap.add_argument("--replay-arm", default="replay_arm.npz")
    ap.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="PATH for all bodies, or NAME=PATH per body (repeatable)",
    )
    ap.add_argument("--random-init", action="store_true", help="random weights (plumbing/fake-env tests)")
    ap.add_argument("--out-dir", default="outputs/s22_status/tests/body_test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-logs", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip scenarios already in the result JSON (same config hash)")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def _compose_body_payload(
    args: argparse.Namespace,
    body_name: str,
    card: dict[str, Any],
    cfg: dict[str, Any],
    body_results: dict[str, dict[str, Any]],
    ordered_names: list[str],
    *,
    config_hash: str,
    wall_clock_s: float,
) -> dict[str, Any]:
    ordered = {name: body_results[name] for name in ordered_names if name in body_results}
    missing = [name for name in ordered_names if name not in ordered]
    gates = evaluate_gates(cfg, {body_name: {"scenarios": ordered}})[body_name]
    logs = [row["log"] for row in ordered.values() if row.get("log") is not None]
    body_payload = {
        "card": card.get("_path"),
        "checkpoint": checkpoint_for(args, body_name) or card["checkpoint_path"],
        "random_init": bool(args.random_init),
        "native_task_id": card["native_task_id"],
        "trained_leg_gains": card["trained_leg_gains"],
        "scenarios": ordered,
        "logs": logs,
    }
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "PARTIAL" if missing else "MEASURED",
        "label": "MEASURED",
        "simulator_status": "RAN IN SIMULATOR",
        "config_hash": config_hash,
        "body": body_name,
        "joint_names": common.policy_joint_names(),
        "checkpoint": checkpoint_for(args, body_name) or card["checkpoint_path"],
        "random_init": bool(args.random_init),
        "step_dt_s": float(cfg["step_dt_s"]),
        "bodies": {body_name: body_payload},
        "gates": gates,
        "gates_ok": bool(gates["gates_ok"]),
        "wall_clock_s": wall_clock_s,
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    if args.dry_run:
        print(json.dumps(common.json_safe(build_plan(args)), indent=2, sort_keys=True))
        return 0

    cfg = common.load_eval_config("body_test.yaml")
    replay = common.load_replay_arm(args.replay_arm)
    ordered_scenarios = resolve_scenarios(cfg)
    card_by_body = {name: common.load_card(name) for name in args.body}
    identities = {
        name: _body_identity(args, name, card_by_body[name], cfg, replay, ordered_scenarios) for name in args.body
    }
    out_dir = Path(args.out_dir)
    max_envs = max(int(cfg["max_envs"]), max(s["n"] for s in ordered_scenarios))
    env = None
    app = None
    marker = {"printed": False}

    def _on_started() -> None:
        if not marker["printed"]:
            print("[body_test] STARTED", flush=True)
            marker["printed"] = True

    try:
        for body_name in args.body:
            scenarios = list(ordered_scenarios)
            out_path = out_dir / f"body_test_{body_name}.json"
            completed: dict[str, dict[str, Any]] = {}
            if args.resume:
                existing = common.load_resume(out_path, identities[body_name])
                if existing is not None:
                    completed = dict(
                        ((existing.get("bodies") or {}).get(body_name) or {}).get("scenarios") or {}
                    )
            pending = [s for s in scenarios if s["name"] not in completed]
            body_wall_start = time.monotonic()
            prior_wall = None
            if args.resume and not pending:
                existing = common.load_resume(out_path, identities[body_name])
                if existing is not None:
                    prior_wall = existing.get("wall_clock_s")
            if pending:
                if env is None:
                    app = common.launch_app(args, enable_cameras=False)
                    env, _raw_env = common.setup_whole_body_play(args, max_envs)
                device = str(env.device)
                body = common.load_body_backend(
                    body_name,
                    checkpoint=checkpoint_for(args, body_name),
                    device=device,
                    random_init=args.random_init,
                )
                for scenario in pending:
                    common.seed_env(env, int(scenario["seed"]))
                    log_path = None if args.no_logs else out_dir / "logs" / f"{body_name}_{scenario['name']}.npz"
                    t0 = time.monotonic()
                    row = run_scenario(
                        env,
                        body,
                        card_by_body[body_name],
                        scenario,
                        cfg,
                        replay,
                        body_name=body_name,
                        log_path=log_path,
                        write_logs=not args.no_logs,
                        on_started=_on_started,
                    )
                    row["wall_clock_s"] = time.monotonic() - t0
                    completed[scenario["name"]] = row
                    payload = _compose_body_payload(
                        args,
                        body_name,
                        card_by_body[body_name],
                        cfg,
                        completed,
                        [s["name"] for s in scenarios],
                        config_hash=identities[body_name],
                        wall_clock_s=time.monotonic() - body_wall_start,
                    )
                    common.write_json(out_path, payload)
                    print(
                        f"[body] {body_name} {scenario['name']}: no_fall={row['no_fall_rate']:.3f} "
                        f"pos_med={row['hand_position_error_m']['median']} "
                        f"within5cm={row['hand_within_5cm_share']} wall={row['wall_clock_s']:.2f}s",
                        flush=True,
                    )
            payload = _compose_body_payload(
                args,
                body_name,
                card_by_body[body_name],
                cfg,
                completed,
                [s["name"] for s in scenarios],
                config_hash=identities[body_name],
                wall_clock_s=float(prior_wall) if prior_wall is not None else time.monotonic() - body_wall_start,
            )
            common.write_json(out_path, payload)
            print(
                f"[body] wrote {out_path} scenarios={len(completed)}/{len(scenarios)} "
                f"gates_ok={payload['gates_ok']} wall={payload['wall_clock_s']:.2f}s",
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
