#!/usr/bin/env python3
"""Whole-body Play test: no-fall and reached rates, hand/tilt errors, goals, atomic per-scenario writes.

All bodies and scenarios run in one sequential launch (UNTESTED IN SIMULATOR); ``--dry-run`` is pure CPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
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
_IK_CACHE: dict[str, Any] = {}


def _whole_body_ik_module():
    return _load(
        "_body_test_precise_ik",
        _REPO_ROOT / "policy/locomotion/tasks/precise_body_v1/whole_body_ik.py",
    )


def _ik_for(task_config: str, cfg: dict[str, Any], hand_pos: Any):
    key = (str(task_config), str(getattr(hand_pos, "device", "cpu")), "cpu")
    ik = _IK_CACHE.get(key)
    if ik is None:
        module = _whole_body_ik_module()
        ik = module.WholeBodyIK(
            str(task_config), device="cpu", extra_pose_q=[cfg.get("stretched_arm_q")]
        )
        _IK_CACHE[key] = ik
    return ik


def _is_precise_card(card: dict[str, Any]) -> bool:
    command = card.get("command") or {}
    return command.get("spec") == "precise_body_command"

SENSOR_SCRIPT = "body_test"
SKIP_FIRST_S = 2.0
RESULT_KEYS = (
    "schema",
    "script",
    "status",
    "label",
    "simulator_status",
    "config_hash",
    "goals_met",
    "goals",
    "missed_goals",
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


def parse_scenario_names(raw: Any) -> list[str] | None:
    """``--scenarios a,b,c`` (or a sequence) to scenario names; ``None`` means all."""
    if raw is None:
        return None
    items = [raw] if isinstance(raw, str) else list(raw)
    names = [part.strip() for item in items for part in str(item).split(",") if part.strip()]
    if not names:
        raise ValueError("--scenarios needs at least one scenario name")
    if len(set(names)) != len(names):
        raise ValueError(f"--scenarios has duplicates: {names}")
    return names


def scenario_target_task(scenario: dict[str, Any], cfg: dict[str, Any]) -> str:
    """Task config declared for a scenario (``target_task_config``, else the file default)."""
    return str(scenario.get("target_task_config", cfg["target_task_config"]))


def resolve_scenarios(
    cfg: dict[str, Any],
    *,
    scenarios: Any = None,
    n_override: int | None = None,
) -> list[dict[str, Any]]:
    dt = float(cfg["step_dt_s"])
    raw_list = list(cfg["scenarios"])
    by_name = {str(raw["name"]): raw for raw in raw_list}
    if scenarios is None:
        selected = raw_list
    else:
        names = parse_scenario_names(scenarios) or []
        unknown = [name for name in names if name not in by_name]
        if unknown:
            raise ValueError(f"unknown scenario name(s): {unknown}; known: {sorted(by_name)}")
        selected = [by_name[name] for name in names]
    out = []
    for raw in selected:
        steps = round(float(cfg["duration_s"]) / dt)
        replay_speed = None if raw.get("replay_speed") is None else float(raw["replay_speed"])
        n = int(raw["n"]) if n_override is None else int(n_override)
        if n <= 0:
            raise ValueError(f"scenario {raw['name']}: n must be > 0, got {n}")
        if n > int(cfg["max_envs"]):
            raise ValueError(f"scenario {raw['name']}: n {n} exceeds max_envs {cfg['max_envs']}")
        out.append(
            {
                "name": str(raw["name"]),
                "family": str(raw["family"]),
                "command": str(raw["command"]),
                "n": n,
                "steps": steps,
                "duration_s": steps * dt,
                "seed": int(raw["seed"]),
                "payload_kg": float(raw.get("payload_kg", 0.0)),
                "replay_speed": replay_speed,
                "speed_vs_recorded": None if replay_speed is None else 2.5 * replay_speed,
                "walking_speed_mps": float(cfg["walking_speed_mps"]),
                "target_sampler": str(raw.get("target_sampler", "training")),
                "target_task_config": scenario_target_task(raw, cfg),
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


def _body_identity(
    args: argparse.Namespace,
    body: str,
    card: dict[str, Any],
    cfg: dict[str, Any],
    replay: dict[str, Any],
    scenarios: list[dict[str, Any]],
) -> str:
    task_configs = sorted({scenario_target_task(s, cfg) for s in scenarios} | {str(cfg["target_task_config"])})
    per_task = {}
    for name in task_configs:
        path = common.task_config_path(name)
        try:
            cfg_hash = common.config_hash(common.task_config(name))
        except FileNotFoundError:
            cfg_hash = "missing"
        per_task[name] = {
            "yaml_sha": common.file_sha256(path) if path.is_file() else "missing",
            "config_hash": cfg_hash,
        }
    return common.config_hash(
        {
            "script": SENSOR_SCRIPT,
            "body": body,
            "card_sha": common.file_sha256(card["_path"]),
            "target_task_config": str(cfg["target_task_config"]),
            "target_task_configs": per_task,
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
    scenarios = resolve_scenarios(
        cfg,
        scenarios=getattr(args, "scenarios", None),
        n_override=getattr(args, "n_override", None),
    )
    bodies = {}
    env_count = int(max(s["n"] for s in scenarios)) if scenarios else 0
    max_allowed = int(cfg["max_envs"])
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
    ring_max = max(env_count * s["steps"] * common.LOG_FLOAT_DIM * 4 for s in scenarios) if scenarios else 0
    saved_total = sum(
        min(s["n"], common.LOG_N_FALL + common.LOG_N_SURVIVE) * s["steps"] * common.LOG_FLOAT_DIM * 4
        for s in scenarios
    )
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "goals_met": False,
        "bodies": bodies,
        "joint_names": common.policy_joint_names(),
        "step_dt_s": float(cfg["step_dt_s"]),
        "target_task_config": str(cfg["target_task_config"]),
        "reached": cfg["reached"],
        "goals": cfg["goals"],
        "video_scenarios": list(cfg.get("video_scenarios", [])),
        "replay": {
            "source": replay_source,
            "path": str(args.replay_arm),
            "episodes": len(replay["episode_bounds"]),
            "frames": int(replay["joint_positions"].shape[0]),
            "dt_s": float(replay["dt"]),
            "source_sha256": replay["source_sha256"],
            "old_playback": "1 demo frame per 50 Hz step = 2.5x recorded speed",
        },
        "max_envs": env_count,
        "max_envs_allowed": max_allowed,
        "scenarios": scenarios,
        "time_estimate": {
            "sim_s": float(
                sum(
                    80.0 * (s["steps"] / 500.0) * (max_allowed / 1024.0)
                    for s in scenarios
                )
                if scenarios
                else 0.0
            ),
            "rule": "S23: 80 s per 500 steps of a scenario of up to 1,024 robots; the env holds max(n) robots",
            "envs": max_allowed,
            "launch_overhead_s_estimate": 600,
        },
        "goals_by_task_config": cfg.get("goals_by_task_config", {}),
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


def _scenario_command(
    scenario: dict[str, Any],
    num_envs: int,
    cfg: dict[str, Any],
    card: dict[str, Any],
    replay: dict[str, Any],
) -> dict[str, Any]:
    family = scenario["family"]
    legacy = scenario.get("target_sampler") == "legacy"
    declared_task = scenario_target_task(scenario, cfg)
    target_task = "joint_body_v1" if legacy else declared_task
    check_forward = scenario["name"] != "old_official"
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
        elif legacy:
            sampled = common.sample_hand_targets(family, num_envs, int(scenario["seed"]))
            hand_pos = sampled["hand_pos"].astype(np.float32)
            hand_quat = sampled["hand_quat"].astype(np.float32)
        elif family == "look":
            sampled = common.look_targets_equal_parts(target_task, num_envs, int(scenario["seed"]))
            hand_pos = sampled["hand_pos"].astype(np.float32)
            hand_quat = sampled["hand_quat"].astype(np.float32)
        else:
            sampled = common.draw_training_hand_targets(
                family, num_envs, int(scenario["seed"]), target_task
            )
            hand_pos = sampled["hand_pos"].astype(np.float32)
            hand_quat = sampled["hand_quat"].astype(np.float32)
        static_smooth = True
    if check_forward:
        # Task config x_min_m wins; cfg target_x_min_m is the fallback no-behind limit.
        x_min = common.task_config(target_task).get("targets", {}).get("x_min_m")
        if x_min is None:
            x_min = cfg.get("target_x_min_m", 0.0)
        common.assert_targets_forward(hand_pos, float(x_min), scenario["name"])
    if scenario["command"] == "walking":
        lin_vel = np.zeros((num_envs, 2), dtype=np.float32)
        lin_vel[:, 0] = float(scenario["walking_speed_mps"])
    else:
        lin_vel = np.zeros((num_envs, 2), dtype=np.float32)
    yaw_rate = np.zeros((num_envs, 1), dtype=np.float32)
    move_duration = float(common.task_config(target_task)["targets"]["move_duration_s"])
    out = {
        "hand_pos": hand_pos,
        "hand_quat": hand_quat,
        "base_lin_vel": lin_vel,
        "base_yaw_rate": yaw_rate,
        "static_smooth": static_smooth,
        "move_duration_s": move_duration,
        "target_task_config": declared_task,
        "look_pose_counts": None if family != "look" else sampled.get("pose_counts"),
        "initial_arm_stowed": bool(scenario["name"] == "walking_stowed"),
        "payload_kg": float(scenario["payload_kg"]),
    }
    if _is_precise_card(card):
        import torch

        ik = _ik_for(str(card["task_config"]), cfg, hand_pos)
        is_path = hand_pos.ndim == 3
        if is_path:
            # Replay envs share a few demo trajectories; convert each unique trajectory once.
            unique_pos, unique_quat, inverse = _unique_trajectories(hand_pos, hand_quat)
            converted = ik.convert_sequence(unique_pos, unique_quat, iterations=12)
            arm = converted["arm_joint_pos"].numpy()[:, inverse, :].astype(np.float32)
            roll = converted["body_roll"].numpy()[:, inverse].astype(np.float32)
            pitch = converted["body_pitch"].numpy()[:, inverse].astype(np.float32)
            height = converted["body_height"].numpy()[:, inverse].astype(np.float32)
            ik_pos = converted["ik_pos_error"].numpy()[:, inverse]
            ik_ori = converted["ik_ori_error"].numpy()[:, inverse]
            matched_pool = float(0.0)
            matched_known = float(0.0)
            free_body = float(0.0)
        else:
            converted = ik.convert(hand_pos, hand_quat, family=str(scenario["family"]))
            arm_static = converted["arm_joint_pos"].numpy().astype(np.float32)
            arm = np.broadcast_to(arm_static[None], (int(scenario["steps"]),) + arm_static.shape).copy()
            roll = np.broadcast_to(converted["body_roll"].numpy()[None], (int(scenario["steps"]), num_envs)).copy()
            pitch = np.broadcast_to(converted["body_pitch"].numpy()[None], (int(scenario["steps"]), num_envs)).copy()
            height = np.broadcast_to(converted["body_height"].numpy()[None], (int(scenario["steps"]), num_envs)).copy()
            ik_pos = np.broadcast_to(converted["ik_pos_error"].numpy()[None], (int(scenario["steps"]), num_envs)).copy()
            ik_ori = np.broadcast_to(converted["ik_ori_error"].numpy()[None], (int(scenario["steps"]), num_envs)).copy()
            matched_pool = float(np.asarray(converted["matched_pool"]).mean())
            matched_known = float(np.asarray(converted["matched_known"]).mean())
            free_body = float(np.asarray(converted["free_body"]).mean())
        out["arm_targets"] = arm.astype(np.float32)
        out["body_roll_cmd"] = roll.astype(np.float32)
        out["body_pitch_cmd"] = pitch.astype(np.float32)
        out["body_height_cmd"] = height.astype(np.float32)
        out["precise_body_commands"] = {
            "roll": out["body_roll_cmd"],
            "pitch": out["body_pitch_cmd"],
            "height": out["body_height_cmd"],
        }
        out["precise_ik"] = {
            "matched_pool_share": matched_pool,
            "matched_known_share": matched_known,
            "free_body_share": free_body,
            "ik_pos_error_m": {"median": float(np.median(ik_pos)), "p90": float(np.percentile(ik_pos, 90))},
            "ik_ori_error_rad": {"median": float(np.median(ik_ori)), "p90": float(np.percentile(ik_ori, 90))},
        }
        # Precise commands are constant per static scenario (body_test drives the exact 13-D command).
        out["static_smooth"] = False
    return out


def _unique_trajectories(hand_pos: np.ndarray, hand_quat: np.ndarray):
    steps, n = hand_pos.shape[:2]
    keys: dict[bytes, int] = {}
    unique_envs: list[int] = []
    inverse = np.zeros(n, dtype=np.int64)
    for env_id in range(n):
        key = (
            np.ascontiguousarray(hand_pos[:, env_id, :], dtype=np.float32).tobytes()
            + np.ascontiguousarray(hand_quat[:, env_id, :], dtype=np.float32).tobytes()
        )
        idx = keys.get(key)
        if idx is None:
            idx = len(unique_envs)
            keys[key] = idx
            unique_envs.append(env_id)
        inverse[env_id] = idx
    pos = hand_pos[:, unique_envs, :].astype(np.float32)
    quat = hand_quat[:, unique_envs, :].astype(np.float32)
    return pos, quat, inverse


def _metric(active: np.ndarray, values: np.ndarray, fn: str) -> float | None:
    if not bool(active.any()):
        return None
    vals = values[active]
    return float(np.median(vals)) if fn == "median" else float(np.percentile(vals, 90))


def _reached_mask(
    pos_err: np.ndarray,
    ori_err: np.ndarray,
    fall_step: np.ndarray,
    *,
    position_m: float,
    orientation_rad: float,
    hold_s: float,
    dt: float,
    start_step: int,
) -> np.ndarray:
    """No-fall episodes with a contiguous hold_s window inside both error limits from start_step on."""
    steps, n = pos_err.shape
    ok = (pos_err <= float(position_m)) & (ori_err <= float(orientation_rad))
    run = np.zeros(n, dtype=np.int64)
    best = np.zeros(n, dtype=np.int64)
    for t in range(max(0, int(start_step)), steps):
        run = np.where(ok[t], run + 1, 0)
        best = np.maximum(best, run)
    return (fall_step[:n] < 0) & (best * dt >= float(hold_s) - 1e-9)


def _label(no_fall: bool, reached: bool) -> str:
    if not no_fall:
        return "fell"
    return "reached" if reached else "not_reached"


ROLL_SIGN_TEXT = "positive roll = +y (left) side up / right side down"
PITCH_SIGN_TEXT = "positive pitch = nose down"
ATTITUDE_SIGN_CONVENTION = (
    "root_quat_w xyzw; R = Rz(yaw) @ Ry(pitch) @ Rx(roll); "
    "roll = atan2(2(wx+yz), 1-2(x^2+y^2)), pitch = asin(2(wy-xz)); "
    f"{ROLL_SIGN_TEXT}; {PITCH_SIGN_TEXT}; degrees"
)


def _tilt_report(
    rolls_rad: np.ndarray,
    pitches_rad: np.ndarray,
    active: np.ndarray,
    *,
    n_samples: int,
) -> dict[str, Any]:
    roll = np.degrees(rolls_rad)
    pitch = np.degrees(pitches_rad)
    counts = active.sum(axis=0)
    valid = counts > 0
    n_ep = int(valid.sum())
    if n_ep:
        ep_roll = np.where(active, roll, 0.0).sum(axis=0)[valid] / counts[valid]
        ep_pitch = np.where(active, pitch, 0.0).sum(axis=0)[valid] / counts[valid]
        mean_roll = float(ep_roll.mean())
        mean_pitch = float(ep_pitch.mean())
        spread_roll = float(ep_roll.std())
        spread_pitch = float(ep_pitch.std())
        half_roll = float(common.Z_95 * spread_roll / math.sqrt(n_ep))
        half_pitch = float(common.Z_95 * spread_pitch / math.sqrt(n_ep))
        ci_roll = [mean_roll - half_roll, mean_roll + half_roll]
        ci_pitch = [mean_pitch - half_pitch, mean_pitch + half_pitch]
    else:
        mean_roll = mean_pitch = spread_roll = spread_pitch = None
        ci_roll = ci_pitch = None
    roll_report = {
        "signed_mean_roll_deg": mean_roll,
        "mean_size_roll_deg": float(np.abs(roll[active]).mean()) if n_samples else None,
        "share_time_above_5_deg": float((np.abs(roll[active]) > 5.0).mean()) if n_samples else None,
        "n_samples": int(n_samples),
        "definitions": {
            "signed_mean_roll_deg": "mean signed roll over active samples; positive = +y (left) side up",
            "mean_size_roll_deg": "mean of |roll| over active samples",
            "share_time_above_5_deg": "share of active samples with |roll| > 5 degrees",
            "active_samples": "after skip_first_s, before fall, all scored episodes",
        },
    }
    pitch_report = {
        "signed_mean_pitch_deg": mean_pitch,
        "mean_size_pitch_deg": float(np.abs(pitch[active]).mean()) if n_samples else None,
        "share_time_above_5_deg": float((np.abs(pitch[active]) > 5.0).mean()) if n_samples else None,
        "n_samples": int(n_samples),
        "definitions": {
            "signed_mean_pitch_deg": "mean signed pitch over active samples; positive = nose down",
            "mean_size_pitch_deg": "mean of |pitch| over active samples",
            "share_time_above_5_deg": "share of active samples with |pitch| > 5 degrees",
        },
    }
    return {
        "sign_convention": ATTITUDE_SIGN_CONVENTION,
        "roll_report": roll_report,
        "pitch_report": pitch_report,
        "mean_roll": {
            "mean": mean_roll,
            "spread": spread_roll,
            "ci95": ci_roll,
            "n_episodes": n_ep,
        },
        "mean_pitch": {
            "mean": mean_pitch,
            "spread": spread_pitch,
            "ci95": ci_pitch,
            "n_episodes": n_ep,
        },
        "mean_abs_roll_deg": float(np.abs(roll[active]).mean()) if n_samples else None,
        "mean_abs_pitch_deg": float(np.abs(pitch[active]).mean()) if n_samples else None,
        "spread_definition": "std (ddof=0) across episode means over active samples",
        "ci95_definition": "mean +/- 1.96 * spread / sqrt(n_episodes) across episode means",
    }


def _start_state_record(state_arrays: dict[str, np.ndarray], env_id: int) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for name in common.STATE_FIELDS:
        value = state_arrays[name][int(env_id)]
        if name in ("terrain_level", "terrain_col"):
            record[name] = int(value)
        elif name == "payload_kg":
            record[name] = float(np.asarray(value).reshape(-1)[0])
        else:
            record[name] = np.asarray(value, dtype=np.float64).tolist()
    return record


def _episode_records(
    context: dict[str, Any],
    episode_ids: list[int],
    *,
    scenario: dict[str, Any],
    labels: list[str],
    reached: np.ndarray,
    reached_strict: np.ndarray,
    no_fall: np.ndarray,
) -> list[dict[str, Any]]:
    steps = int(context["steps"])
    out = []
    for eid, label in zip(episode_ids, labels):
        eid = int(eid)
        if context["path_pos"] is not None:
            hand_pos = np.asarray(context["path_pos"][:, eid, :], dtype=np.float64)
            hand_quat = np.asarray(context["path_quat"][:, eid, :], dtype=np.float64)
        else:
            hand_pos = np.tile(np.asarray(context["target_pos_const"][eid], dtype=np.float64), (steps, 1))
            hand_quat = np.tile(np.asarray(context["target_quat_const"][eid], dtype=np.float64), (steps, 1))
        base_lin = np.tile(np.asarray(context["base_lin_vel"][eid], dtype=np.float64), (steps, 1))
        base_yaw = np.tile(np.asarray(context["base_yaw_rate"][eid], dtype=np.float64), (steps, 1))
        arm_targets = (
            None
            if context["arm_targets"] is None
            else np.asarray(context["arm_targets"][:, eid, :], dtype=np.float64).tolist()
        )
        start_state = _start_state_record(context["start_state"], eid)
        out.append(
            {
                "episode_id": eid,
                "scenario": str(scenario["name"]),
                "family": str(scenario["family"]),
                "label": str(label),
                "no_fall": bool(no_fall[eid]),
                "reached": bool(reached[eid]),
                "reached_strict": bool(reached_strict[eid]),
                "seeds": {
                    "scenario": int(scenario["seed"]),
                    "env": int(scenario["seed"]),
                    "target_sampler": int(scenario["seed"]),
                },
                "steps": steps,
                "dt": float(context["dt"]),
                "start_state": start_state,
                "command": {
                    "hand_pos": hand_pos.tolist(),
                    "hand_quat": hand_quat.tolist(),
                    "base_lin_vel": base_lin.tolist(),
                    "base_yaw_rate": base_yaw.tolist(),
                    "arm_targets": arm_targets,
                    "reset_hand_pos": np.asarray(context["reset_hand_pos"][eid], dtype=np.float64).tolist(),
                    "reset_hand_quat": np.asarray(context["reset_hand_quat"][eid], dtype=np.float64).tolist(),
                    "static_smooth": bool(context["static_smooth"]),
                    "move_duration_s": float(context["move_duration_s"]),
                    "initial_arm_stowed": bool(context["initial_arm_stowed"]),
                    "payload_kg": float(start_state["payload_kg"]),
                },
            }
        )
    return out


def select_video_episode_ids(
    reached: np.ndarray,
    cfg: dict[str, Any],
) -> list[int]:
    """First ``k_reached`` reached and ``k_not`` not-reached episode ids in seed (index) order."""
    k_reached, k_not = (int(v) for v in cfg.get("video_episode_selection", [2, 2]))
    ids = np.arange(len(reached), dtype=np.int64)
    reached_ids = [int(i) for i in ids if bool(reached[i])]
    not_ids = [int(i) for i in ids if not bool(reached[i])]
    return sorted(reached_ids[:k_reached] + not_ids[:k_not])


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
    record_video: bool = False,
    prechosen_episode_ids: list[int] | None = None,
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
        capture_record=bool(record_video),
        tilt_deg=float(cfg["fall_thresholds"]["tilt_deg"]),
        drop_m=float(cfg["fall_thresholds"]["drop_m"]),
        drop_is_fall=False,
        on_step=on_step,
        stop_step=stop_step,
        on_started=on_started,
    )
    metrics = run["metrics"]
    fall_step = run["fall_step_all"][:n]
    steps_idx = np.arange(steps, dtype=np.int64)[:, None]
    skip_first_s = float(cfg.get("metrics_skip_first_s", SKIP_FIRST_S))
    skip_steps = round(skip_first_s / dt)
    active = (steps_idx >= skip_steps) & (
        (fall_step[None, :] < 0) | (steps_idx < fall_step[None, :])
    )
    n_samples = int(active.sum())
    pos = metrics["pos_err"]
    ori = metrics["ori_err"]
    vel = metrics["vel_err"]
    rolls = metrics["rolls"]
    pitches = metrics["pitches"]
    heights = metrics["heights"]

    reached_cfg = cfg["reached"]
    hold_s = float(reached_cfg["hold_s"])
    static_start = round(float(command["move_duration_s"]) / dt)
    start_step = 0 if scenario["family"] == "replay" else static_start
    ori_limit = math.radians(float(reached_cfg["orientation_deg"]))
    ori_strict = math.radians(float(reached_cfg["strict_orientation_deg"]))
    reached = _reached_mask(
        pos,
        ori,
        fall_step,
        position_m=float(reached_cfg["position_m"]),
        orientation_rad=ori_limit,
        hold_s=hold_s,
        dt=dt,
        start_step=start_step,
    )
    reached_strict = _reached_mask(
        pos,
        ori,
        fall_step,
        position_m=float(reached_cfg["strict_position_m"]),
        orientation_rad=ori_strict,
        hold_s=hold_s,
        dt=dt,
        start_step=start_step,
    )

    fallen = run["fallen_all"][:n]
    fell_old = run["fell_old_all"][:n]
    fell_env = run["fell_env_all"][:n]
    reason_np = run["reason_all"][:n]
    no_fall_mask = ~fallen
    no_fall = int(no_fall_mask.sum())
    n_reached = int(reached.sum())
    n_reached_strict = int(reached_strict.sum())
    payload_kg = float(scenario["payload_kg"])
    ori_deg = np.degrees(ori)
    tilt = _tilt_report(rolls, pitches, active, n_samples=n_samples)
    body_height = (
        {
            "median": float(np.median(heights[active])),
            "p90": float(np.percentile(heights[active], 90)),
            "min": float(np.min(heights[active])),
            "max": float(np.max(heights[active])),
        }
        if n_samples
        else None
    )
    result = {
        "name": scenario["name"],
        "family": scenario["family"],
        "command": scenario["command"],
        "seed": int(scenario["seed"]),
        "target_sampler": scenario.get("target_sampler", "training"),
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
        "reached": n_reached,
        "reached_rate": n_reached / n,
        "reached_wilson": common.wilson_report(n_reached, n),
        "reached_strict": n_reached_strict,
        "reached_strict_rate": n_reached_strict / n,
        "reached_strict_wilson": common.wilson_report(n_reached_strict, n),
        "no_fall_old_rule_rate": float((~fell_old).sum()) / n,
        "no_fall_env_mask_rate": float((~fell_env).sum()) / n,
        "fall_reasons": {
            "tilt": int((reason_np == 1).sum()),
            "drop": int((reason_np == 2).sum()),
            "env_fall": int((reason_np == 3).sum()),
        },
        "reached_rule": {
            "no_fall": (
                "episode did not fall: tilt above tilt_deg from vertical or env fall mask; "
                "a crouch drop is allowed and not scored"
            ),
            "reached": (
                "no_fall AND hand position error <= position_m AND hand angle error <= orientation_deg "
                "for hold_s in a row; static targets: after the target move (move_duration_s), "
                "any window before episode end; moving replay path: 1.0 s in a row against the moving target"
            ),
            "reached_strict": "as reached with strict_position_m and strict_orientation_deg",
            "position_m": float(reached_cfg["position_m"]),
            "orientation_deg": float(reached_cfg["orientation_deg"]),
            "hold_s": hold_s,
            "strict_position_m": float(reached_cfg["strict_position_m"]),
            "strict_orientation_deg": float(reached_cfg["strict_orientation_deg"]),
            "requires_no_fall": True,
            "target_motion": "moving replay path" if scenario["family"] == "replay" else "static",
            "window_start_step": int(start_step),
            "window_note": (
                "moving replay path: 1.0 s in a row against the moving target over the whole episode"
                if scenario["family"] == "replay"
                else f"static targets: window starts at step {int(start_step)} after move_duration_s"
            ),
        },
        "metrics_window": {
            "skip_first_s": float(skip_first_s),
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
        "hand_orientation_error_deg": {
            "median": _metric(active, ori_deg, "median"),
            "p90": _metric(active, ori_deg, "p90"),
        },
        "velocity_error_mps": {
            "median": _metric(active, vel, "median"),
            "p90": _metric(active, vel, "p90"),
        },
        "tilt_deg": tilt,
        "body_height_m": body_height,
        "log": run["log"],
    }
    if "body_roll_cmd" in command:
        cmd_roll = np.asarray(command["body_roll_cmd"], dtype=np.float64)[:, :n]
        cmd_pitch = np.asarray(command["body_pitch_cmd"], dtype=np.float64)[:, :n]
        cmd_height = np.asarray(command["body_height_cmd"], dtype=np.float64)[:, :n]
        active_cmd = active

        def _cmd_err(measured: np.ndarray, cmd: np.ndarray) -> dict[str, Any] | None:
            if not bool(active_cmd.any()):
                return None
            vals = np.abs(np.asarray(measured, dtype=np.float64) - cmd)[active_cmd]
            return {"median": float(np.median(vals)), "p90": float(np.percentile(vals, 90))}

        result["body_command_errors"] = {
            "body_roll_error_rad": _cmd_err(rolls, cmd_roll),
            "body_pitch_error_rad": _cmd_err(pitches, cmd_pitch),
            "body_height_error_m": _cmd_err(heights, cmd_height),
            "n_samples": n_samples,
            "command_source": "hand target -> whole-body IK (precise_body_command)",
            "definitions": {
                "body_roll_error_rad": "|measured root roll - commanded body_roll|, rad, active samples",
                "body_pitch_error_rad": "|measured root pitch - commanded body_pitch|, rad, active samples",
                "body_height_error_m": "|measured base height (root z on flat) - commanded body_height|, m",
            },
        }
        results_precise = command.get("precise_ik")
        if results_precise:
            result["precise_ik"] = results_precise
    elif run.get("body_command_path") is not None:
        cmd_path = np.asarray(run["body_command_path"], dtype=np.float64)[:, :n]
        active_cmd = active

        def _cmd_err_live(measured: np.ndarray, cmd: np.ndarray) -> dict[str, Any] | None:
            if not bool(active_cmd.any()):
                return None
            vals = np.abs(np.asarray(measured, dtype=np.float64) - cmd)[active_cmd]
            return {"median": float(np.median(vals)), "p90": float(np.percentile(vals, 90))}

        result["body_command_errors"] = {
            "body_roll_error_rad": _cmd_err_live(rolls, cmd_path[:, :, 0]),
            "body_pitch_error_rad": _cmd_err_live(pitches, cmd_path[:, :, 1]),
            "body_height_error_m": _cmd_err_live(heights, cmd_path[:, :, 2]),
            "n_samples": n_samples,
            "command_source": "hand target -> live whole-body IK (separate body)",
            "definitions": {
                "body_roll_error_rad": "|measured root roll - commanded body_roll|, rad, active samples",
                "body_pitch_error_rad": "|measured root pitch - commanded body_pitch|, rad, active samples",
                "body_height_error_m": "|measured base height (root z on flat) - commanded body_height|, m",
            },
        }
    if record_video and run.get("record_context") is not None:
        context = run["record_context"]
        if prechosen_episode_ids is not None:
            selection = [int(i) for i in prechosen_episode_ids]
            if any(i < 0 or i >= n for i in selection):
                raise ValueError(f"prechosen episode ids {selection} outside 0..{n - 1}")
        else:
            selection = select_video_episode_ids(reached, cfg)
        labels = [_label(bool(no_fall_mask[i]), bool(reached[i])) for i in selection]
        result["video_episode_ids"] = selection
        result["episode_records"] = _episode_records(
            context,
            selection,
            scenario=scenario,
            labels=labels,
            reached=reached,
            reached_strict=reached_strict,
            no_fall=no_fall_mask,
        )
    return result


def evaluate_goals(
    cfg: dict[str, Any],
    results_by_body: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for body, payload in results_by_body.items():
        task_config = str(payload.get("task_config") or cfg["target_task_config"])
        goal_cfg = (cfg.get("goals_by_task_config") or {}).get(task_config) or cfg["goals"]
        min_rate = float(goal_cfg["no_fall_min"])
        excluded = set(str(v) for v in goal_cfg.get("no_fall_exclude", []))
        report_only = set(str(v) for v in goal_cfg.get("report_only", []))
        scenarios = payload["scenarios"]
        expected = list(payload.get("expected", scenarios.keys()))
        entries: dict[str, dict[str, Any]] = {}

        def add(name: str, value: Any, goal: float, op: str) -> None:
            if value is None:
                ok = False
            elif op == ">=":
                ok = bool(float(value) >= goal)
            else:
                ok = bool(float(value) <= goal)
            entries[name] = {
                "value": None if value is None else float(value),
                "goal": float(goal),
                "op": op,
                "ok": ok,
            }

        for name in expected:
            if name in excluded:
                continue
            row = scenarios.get(name)
            add(f"no_fall:{name}", None if row is None else row.get("no_fall_rate"), min_rate, ">=")

        def add_mapping(key: str, mapping_key: str, value_fn: Any, op: str) -> None:
            mapping = goal_cfg.get(mapping_key, {}) or {}
            for name, target in mapping.items():
                name = str(name)
                if name in report_only or name not in expected:
                    continue
                row = scenarios.get(name)
                add(f"{key}:{name}", None if row is None else value_fn(row), float(target), op)

        add_mapping("reached", "reached_min", lambda r: r.get("reached_rate"), ">=")
        add_mapping(
            "position_median_m",
            "position_median_max_m",
            lambda r: (r.get("hand_position_error_m") or {}).get("median"),
            "<=",
        )
        add_mapping(
            "angle_median_deg",
            "angle_median_max_deg",
            lambda r: (r.get("hand_orientation_error_deg") or {}).get("median"),
            "<=",
        )

        def _abs_mean_roll(row: dict[str, Any]) -> float | None:
            mean = ((row.get("tilt_deg") or {}).get("mean_roll") or {}).get("mean")
            return None if mean is None else abs(float(mean))

        add_mapping("abs_mean_roll_deg", "abs_mean_roll_max_deg", _abs_mean_roll, "<=")
        missed = [name for name, entry in entries.items() if not entry["ok"]]
        out[body] = {
            "entries": entries,
            "goals_met": bool(not missed),
            "missed_goals": missed,
            "task_config": task_config,
            "report_hope": dict(goal_cfg.get("report_hope", {}) or {}),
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
    ap.add_argument("--scenarios", default=None, help="comma-separated subset of scenario names")
    ap.add_argument("--n-override", type=int, default=None, help="override every selected scenario's episode count")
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
    goal_eval = evaluate_goals(
        cfg,
        {body_name: {"scenarios": ordered, "expected": ordered_names, "task_config": card.get("task_config")}},
    )[body_name]
    logs = [row["log"] for row in ordered.values() if row.get("log") is not None]
    video_ids = {
        name: row["video_episode_ids"]
        for name, row in ordered.items()
        if row.get("video_episode_ids") is not None
    }
    body_payload = {
        "card": card.get("_path"),
        "checkpoint": checkpoint_for(args, body_name) or card["checkpoint_path"],
        "random_init": bool(args.random_init),
        "native_task_id": card["native_task_id"],
        "trained_leg_gains": card["trained_leg_gains"],
        "scenarios": ordered,
        "video_episode_ids": video_ids,
        "logs": logs,
    }
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "PARTIAL" if missing else "MEASURED",
        "label": "MEASURED",
        "simulator_status": "RAN IN SIMULATOR",
        "config_hash": config_hash,
        "target_task_config": str(cfg["target_task_config"]),
        "task_config": card.get("task_config"),
        "body": body_name,
        "joint_names": common.policy_joint_names(),
        "checkpoint": checkpoint_for(args, body_name) or card["checkpoint_path"],
        "random_init": bool(args.random_init),
        "step_dt_s": float(cfg["step_dt_s"]),
        "bodies": {body_name: body_payload},
        "goals": goal_eval["entries"],
        "goals_met": goal_eval["goals_met"],
        "missed_goals": goal_eval["missed_goals"],
        "report_hope": goal_eval.get("report_hope", {}),
        "wall_clock_s": wall_clock_s,
    }


def existing_video_episode_ids(
    out_dir: str | Path,
    scenario_name: str,
    n: int,
    *,
    exclude_path: Path | None = None,
) -> list[int] | None:
    """Reuse the episode ids already picked for another body so every body films the same episodes."""
    exclude = None if exclude_path is None else Path(exclude_path).resolve()
    for path in sorted(Path(out_dir).glob("body_test_*.json")):
        if exclude is not None and path.resolve() == exclude:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for payload in (data.get("bodies") or {}).values():
            row = (payload.get("scenarios") or {}).get(scenario_name)
            if row is None or row.get("video_episode_ids") is None:
                continue
            if int(row.get("n", -1)) != int(n):
                continue
            return [int(v) for v in row["video_episode_ids"]]
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    if args.dry_run:
        print(json.dumps(common.json_safe(build_plan(args)), indent=2, sort_keys=True))
        return 0

    cfg = common.load_eval_config("body_test.yaml")
    replay = common.load_replay_arm(args.replay_arm)
    ordered_scenarios = resolve_scenarios(
        cfg, scenarios=getattr(args, "scenarios", None), n_override=getattr(args, "n_override", None)
    )
    card_by_body = {name: common.load_card(name) for name in args.body}
    identities = {
        name: _body_identity(args, name, card_by_body[name], cfg, replay, ordered_scenarios) for name in args.body
    }
    out_dir = Path(args.out_dir)
    env_count = int(max(s["n"] for s in ordered_scenarios)) if ordered_scenarios else 0
    video_scenarios = set(str(v) for v in cfg.get("video_scenarios", []))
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
                card_body = card_by_body[body_name]
                precise_env = _is_precise_card(card_body)
                task_config = common.card_env_config_name(card_body)
                env_kind = ("precise:" if precise_env else "joint:") + task_config
                if env is not None and env_kind != getattr(args, "_env_kind", None):
                    env.close()
                    env = None
                    raw_env = None
                if env is None:
                    if app is None:
                        app = common.launch_app(args, enable_cameras=False)
                    if precise_env:
                        from policy.locomotion.plugins.jeplo_lab3.env.tasks.precise_body_env import (
                            PRECISE_PLAY_TASK_ID,
                            register_precise_play_task,
                        )

                        register_precise_play_task()

                        def _configure_precise(env_cfg, card=card_body):
                            common.apply_card_config(env_cfg, card)
                            env_cfg.reference_shards = ()

                        env, _raw_env = common.setup_whole_body_play(
                            args,
                            env_count,
                            configure_cfg=_configure_precise,
                            task_id=PRECISE_PLAY_TASK_ID,
                        )
                    else:
                        def _configure_joint(env_cfg, card=card_body):
                            common.apply_card_config(env_cfg, card)

                        env, _raw_env = common.setup_whole_body_play(
                            args, env_count, configure_cfg=_configure_joint
                        )
                    args._env_kind = env_kind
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
                    record_video = scenario["name"] in video_scenarios
                    prechosen = None
                    if record_video:
                        prechosen = existing_video_episode_ids(
                            out_dir, scenario["name"], int(scenario["n"]), exclude_path=out_path
                        )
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
                        record_video=record_video,
                        prechosen_episode_ids=prechosen,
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
                        f"reached={row['reached_rate']:.3f} "
                        f"pos_med={row['hand_position_error_m']['median']} "
                        f"angle_med_deg={row['hand_orientation_error_deg']['median']} "
                        f"wall={row['wall_clock_s']:.2f}s",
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
                f"goals_met={payload['goals_met']} wall={payload['wall_clock_s']:.2f}s",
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
