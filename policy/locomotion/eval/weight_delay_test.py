#!/usr/bin/env python3
"""Weight test, hand-target delay test and guarded old_official test for both bodies.

Sibling of body_test.py: same cards, loading, labels and Wilson code; ``--dry-run`` is pure CPU.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from contextlib import contextmanager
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


common = _load("_weight_delay_common", Path(__file__).with_name("body_common.py"))
body_test = _load("_weight_delay_body_test", Path(__file__).with_name("body_test.py"))
estimator_mod = _load(
    "_weight_delay_estimator", _REPO_ROOT / "policy/locomotion/bodies/weight_estimator.py"
)
guard_mod = _load("_weight_delay_guard", _REPO_ROOT / "policy/interfaces/command_guard.py")

SENSOR_SCRIPT = "weight_delay_test"
FAMILY_TO_SAMPLER = {"normal": "reachable", "low": "low", "floor": "floor"}


# ---- metric code (pure numpy; tested on synthetic traces) --------------------------------------
def _summary(values: np.ndarray) -> dict[str, Any]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"n": 0, "median": None, "p90": None}
    return {
        "n": int(vals.size),
        "median": float(np.median(vals)),
        "p90": float(np.percentile(vals, 90)),
    }


def step_response_metrics(
    actual: np.ndarray,
    asked: np.ndarray,
    jump_step: int,
    dt: float,
    *,
    thresholds: tuple[float, ...] = (0.63, 0.90),
    fall_step: np.ndarray | None = None,
) -> dict[str, Any]:
    """Time to each fraction of a target step, overshoot and final error from (T, N, 3) traces."""
    actual = np.asarray(actual, dtype=np.float64)
    asked = np.asarray(asked, dtype=np.float64)
    if actual.shape != asked.shape or actual.ndim != 3 or actual.shape[2] != 3:
        raise ValueError(f"traces must both be (T, N, 3), got {actual.shape} and {asked.shape}")
    steps, n, _ = actual.shape
    jump_step = int(jump_step)
    if not 0 < jump_step < steps:
        raise ValueError(f"jump_step {jump_step} outside 1..{steps - 1}")
    p0 = asked[jump_step - 1]
    p1 = asked[-1]
    delta = p1 - p0
    dist = np.linalg.norm(delta, axis=-1)
    direction = delta / np.maximum(dist[:, None], 1e-12)
    baseline = actual[max(0, jump_step - 3):jump_step].mean(axis=0)
    progress = np.einsum("tni,ni->tn", actual - baseline[None], direction) / np.maximum(dist[None, :], 1e-12)
    post = progress[jump_step:]
    times = np.arange(1, steps - jump_step + 1, dtype=np.float64) * dt
    valid = dist > 1e-9
    if fall_step is not None:
        valid &= np.asarray(fall_step, dtype=np.int64) < 0
    out: dict[str, Any] = {
        "thresholds": list(thresholds),
        "n": int(n),
        "n_valid": int(valid.sum()),
        "time_to_fraction_s": {},
        "reached_fraction": {},
        # Share of the asked move done 0.5 s after the jump, over all robots that stood (also the slow ones).
        "progress_at_0p5s": _summary(np.where(valid, post[min(round(0.5 / dt), len(post)) - 1], np.nan)),
        "overshoot_frac": _summary(np.where(valid, np.maximum(0.0, post.max(axis=0) - 1.0), np.nan)),
        "overshoot_m": _summary(
            np.where(valid, np.maximum(0.0, post.max(axis=0) - 1.0) * dist, np.nan)
        ),
        "final_error_m": _summary(np.where(valid, np.linalg.norm(actual[-1] - asked[-1], axis=-1), np.nan)),
    }
    for thr in thresholds:
        key = f"{int(round(thr * 100))}pct"
        times_thr = np.full(n, np.nan)
        for env in range(n):
            if not valid[env]:
                continue
            hit = np.nonzero(post[:, env] >= thr)[0]
            if hit.size == 0:
                continue
            k = int(hit[0])
            if k == 0:
                v0 = float(post[0, env])
                times_thr[env] = times[0] * (thr / v0) if v0 > thr else times[0]
            else:
                v_prev, v_now = float(post[k - 1, env]), float(post[k, env])
                t_prev, t_now = float(times[k - 1]), float(times[k])
                frac = (thr - v_prev) / max(v_now - v_prev, 1e-12)
                times_thr[env] = t_prev + frac * (t_now - t_prev)
        reached = int(np.isfinite(times_thr).sum())
        out["time_to_fraction_s"][key] = _summary(times_thr)
        out["reached_fraction"][key] = common.wilson_report(reached, int(valid.sum()))
    return out


def demo_path_alignment_metrics(
    asked: np.ndarray,
    actual: np.ndarray,
    dt: float,
    *,
    max_shift_s: float = 0.5,
    fall_step: np.ndarray | None = None,
) -> dict[str, Any]:
    """Best lag (actual behind asked) and path error left after that shift, per env (T, N, 3)."""
    asked = np.asarray(asked, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if asked.shape != actual.shape or asked.ndim != 3 or asked.shape[2] != 3:
        raise ValueError(f"traces must both be (T, N, 3), got {asked.shape} and {actual.shape}")
    steps, n, _ = asked.shape
    max_shift = round(float(max_shift_s) / float(dt))
    if max_shift < 1 or max_shift >= steps:
        raise ValueError(f"max_shift_s {max_shift_s} gives {max_shift} steps for {steps} samples")
    valid = np.ones(n, dtype=bool)
    if fall_step is not None:
        valid &= np.asarray(fall_step, dtype=np.int64) < 0
    errs = np.empty((max_shift + 1, n), dtype=np.float64)
    for k in range(max_shift + 1):
        diff = actual - asked if k == 0 else actual[k:] - asked[:-k]
        errs[k] = np.linalg.norm(diff, axis=-1).mean(axis=0)
    best = np.where(valid, errs.argmin(axis=0), 0)
    cols = np.arange(n)
    best_shift_s = np.where(valid, best * float(dt), np.nan)
    best_err = np.where(valid, errs[best, cols], np.nan)
    raw_err = np.where(valid, errs[0], np.nan)
    at_max = int(np.sum(valid & (best == max_shift)))
    return {
        "max_shift_s": float(max_shift_s),
        "n": int(n),
        "n_valid": int(valid.sum()),
        "best_shift_s": {**_summary(best_shift_s), "at_max_shift": at_max},
        "residual_error_m": _summary(best_err),
        "unshifted_error_m": _summary(raw_err),
    }


def weight_response_metrics(
    actual: np.ndarray,
    target_pos: np.ndarray,
    dt: float,
    *,
    load_step: int,
    release_step: int,
    drop_check_s: float,
    pre_window_s: float,
    recovery_tol_m: float,
    recovery_hold_s: float,
    fall_step: np.ndarray | None = None,
) -> dict[str, Any]:
    """Drop 2 s after the weight appears, recovery time, falls and the upward jump on release."""
    actual = np.asarray(actual, dtype=np.float64)
    if actual.ndim != 3 or actual.shape[2] != 3:
        raise ValueError(f"actual must be (T, N, 3), got {actual.shape}")
    steps, n, _ = actual.shape
    pre_steps = max(1, round(float(pre_window_s) / dt))
    base = actual[max(0, load_step - pre_steps + 1):load_step + 1].mean(axis=0)
    z0 = base[:, 2]
    check = min(steps - 1, load_step + round(float(drop_check_s) / dt))
    valid = np.ones(n, dtype=bool) if fall_step is None else (np.asarray(fall_step, dtype=np.int64) < 0)
    drop = np.where(valid, z0 - actual[check, :, 2], np.nan)
    displacement = np.where(valid, np.linalg.norm(actual[check] - base, axis=-1), np.nan)

    hold_steps = max(1, round(float(recovery_hold_s) / dt))
    within = np.abs(actual[:, :, 2] - z0[None, :]) <= float(recovery_tol_m)
    recovery = np.full(n, np.nan)
    for t in range(load_step + 1, min(release_step, steps - hold_steps) + 1):
        ok = within[t:t + hold_steps].all(axis=0) & valid
        fresh = np.isnan(recovery) & ok
        recovery[fresh] = (t + hold_steps - load_step) * dt
    release = min(steps - 1, int(release_step))
    if release + 1 < steps:
        after = actual[release + 1:]
        release_pose = actual[release]
        jump_up = np.where(valid, np.max(after[:, :, 2] - release_pose[None, :, 2], axis=0), np.nan)
        jump_disp = np.where(valid, np.max(np.linalg.norm(after - release_pose[None], axis=-1), axis=0), np.nan)
    else:
        jump_up = np.full(n, np.nan)
        jump_disp = np.full(n, np.nan)
    return {
        "n": int(n),
        "n_valid": int(valid.sum()),
        "drop_after_2s_m": _summary(drop),
        "displacement_after_2s_m": _summary(displacement),
        "recovery_time_s": _summary(recovery),
        "recovered": common.wilson_report(int(np.isfinite(recovery).sum()), int(valid.sum())),
        "release_jump_up_m": _summary(jump_up),
        "release_displacement_max_m": _summary(jump_disp),
        "hand_error_before_load_m": _summary(
            np.where(valid, np.linalg.norm(base - np.asarray(target_pos, dtype=np.float64), axis=-1), np.nan)
        ),
    }


# ---- simulator plumbing ------------------------------------------------------------------------
def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _set_fingers(raw_env: Any, open_m: float, n: int) -> None:
    import torch
    from common.cerberus_description.go2_arx5_spec import GRIPPER_JOINT_NAMES

    names = [str(n) for n in raw_env._robot.joint_names]
    ids = [names.index(str(n)) for n in GRIPPER_JOINT_NAMES]
    device = raw_env.device
    target = torch.full((n, len(ids)), float(open_m), device=device, dtype=torch.float32)
    raw_env._robot.set_joint_position_target_index(
        target=target, joint_ids=torch.tensor(ids, dtype=torch.long, device=device)
    )


class _GuardBody:
    """Body proxy that resets the guard and seeds it from the measured hand pose at reset."""

    def __init__(self, body: Any, guard: Any, raw_env: Any) -> None:
        self._body = body
        self._guard = guard
        self._raw_env = raw_env

    def reset(self, env_ids: Any = None) -> None:
        if env_ids is None:
            ids = None
        else:
            ids = [int(v) for v in (env_ids.tolist() if hasattr(env_ids, "tolist") else env_ids)]
            if not ids:
                return self._body.reset(env_ids)  # empty env_ids: no guard rows to clear
        pos, quat = _measured_hand_pose(self._raw_env)
        if pos is None:
            self._guard.reset(ids)
        elif ids is None:
            self._guard.reset(None, hand_pos=pos, hand_quat=quat)
        else:
            self._guard.reset(ids, hand_pos=pos, hand_quat=quat)
        return self._body.reset(env_ids)

    def act(self, obs: Any, command: Any) -> Any:
        return self._body.act(obs, command)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._body, name)


def _measured_hand_pose(raw_env: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    hand_state = getattr(raw_env, "hand_state", None)
    if callable(hand_state):
        pos, quat = hand_state()
        return _to_numpy(pos), _to_numpy(quat)
    body_state = getattr(raw_env, "body_state", None)
    if callable(body_state):
        state = body_state()
        if "hand_pos_heading" in state and "hand_quat_heading" in state:
            return _to_numpy(state["hand_pos_heading"]), _to_numpy(state["hand_quat_heading"])
    return None, None


class _MaskedPayloadBody:
    """Body proxy that zeros the privileged payload-mass column so the body never sees the test weight."""

    def __init__(self, body: Any) -> None:
        self._body = body
        _, layout = common.whole_body_layout()
        self._col = int(layout.obs_priv_range[0]) + int(layout.priv_slices["payload_mass"].start)
        self._dim = int(layout.total_obs_dim)

    def reset(self, env_ids: Any = None) -> None:
        return self._body.reset(env_ids)

    def _mask(self, obs: Any) -> Any:
        if not hasattr(obs, "shape") or obs.ndim < 2 or int(obs.shape[-1]) != self._dim:
            return obs
        masked = obs.clone()
        masked[..., self._col] = 0.0
        return masked

    def act(self, obs: Any, command: Any) -> Any:
        if isinstance(obs, dict) and "policy" in obs:
            masked = dict(obs)
            masked["policy"] = self._mask(obs["policy"])
            return self._body.act(masked, command)
        return self._body.act(self._mask(obs), command)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._body, name)


@contextmanager
def guarded_commands(raw_env: Any, guard: Any, dt: float):
    """Route raw_env.set_command through the guard and record the applied targets."""
    original = raw_env.set_command
    last: dict[str, Any] = {"pos": None, "quat": None}
    stats = {"changed_rows": 0, "total_rows": 0}

    def set_command(hand_pos, hand_quat, base_lin_vel, base_yaw_rate, env_ids=None):
        if env_ids is not None:
            raise ValueError("guarded_commands expects full-batch set_command calls")
        out_pos, out_quat = guard.apply(hand_pos, hand_quat, dt)
        a = np.atleast_2d(_to_numpy(hand_pos).astype(np.float64))
        b = np.atleast_2d(_to_numpy(out_pos).astype(np.float64))
        qa = np.atleast_2d(_to_numpy(hand_quat).astype(np.float64))
        qb = np.atleast_2d(_to_numpy(out_quat).astype(np.float64))
        changed = (np.abs(a - b).max(axis=-1) > 1e-6) | (np.abs(qa - qb).max(axis=-1) > 1e-6)
        stats["changed_rows"] += int(changed.sum())
        stats["total_rows"] += int(changed.size)
        last["pos"], last["quat"] = out_pos, out_quat
        return original(out_pos, out_quat, base_lin_vel, base_yaw_rate, env_ids=None)

    raw_env.set_command = set_command
    try:
        yield last, stats
    finally:
        raw_env.set_command = original


def _base_command(hand_pos: np.ndarray, hand_quat: np.ndarray, n: int, *, static_smooth: bool,
                  move_duration_s: float) -> dict[str, Any]:
    return {
        "hand_pos": np.asarray(hand_pos, dtype=np.float32),
        "hand_quat": np.asarray(hand_quat, dtype=np.float32),
        "base_lin_vel": np.zeros((n, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((n, 1), dtype=np.float32),
        "static_smooth": bool(static_smooth),
        "move_duration_s": float(move_duration_s),
        "payload_kg": 0.0,
    }


def _config_hash(args: Any, body: str, card: dict[str, Any], cfg: dict[str, Any], checks: list[str]) -> str:
    return common.config_hash(
        {
            "script": SENSOR_SCRIPT,
            "body": body,
            "card_sha": common.file_sha256(card["_path"]),
            "task_config": str(card.get("task_config")),
            "checkpoint": body_test.checkpoint_for(args, body) or card["checkpoint_path"],
            "test_yaml_sha": common.file_sha256(common.CONFIGS_DIR / "weight_delay_test.yaml"),
            "guard_yaml_sha": common.file_sha256(guard_mod.CONFIG_PATH),
            "estimator_yaml_sha": common.file_sha256(estimator_mod.CONFIG_PATH),
            "seed": int(args.seed),
            "checks": checks,
            "weight_estimator": str(args.weight_estimator),
            "command_guard": str(args.command_guard),
            "smoke": bool(getattr(args, "smoke", False)),
            "eval_config": cfg,
        }
    )


def parse_checks(raw: str) -> list[str]:
    names = [p.strip() for p in str(raw).split(",") if p.strip()]
    known = ("weight", "delay", "old_official")
    if "all" in names:
        return list(known)
    unknown = [n for n in names if n not in known]
    if unknown or not names:
        raise ValueError(f"--checks must be a subset of {known} or 'all', got {raw!r}")
    return names


def weight_cells(cfg: dict[str, Any], args: Any) -> list[dict[str, Any]]:
    wcfg = cfg["weight"]
    dt = float(cfg["step_dt_s"])
    steps = round(float(wcfg["duration_s"]) / dt)
    modes = ["off", "on"]
    cells = []
    for fam_index, family in enumerate(wcfg["families"]):
        for weight in wcfg["weights_kg"]:
            for mode in modes:
                cells.append(
                    {
                        "name": f"weight_{family}_{float(weight):.1f}kg_est_{mode}",
                        "family": str(family),
                        "weight_kg": float(weight),
                        "estimator": mode,
                        "guard": str(args.command_guard),
                        "n": int(wcfg["n"]),
                        "seed": int(wcfg["seed"]) + fam_index,
                        "steps": int(steps),
                        "settle_s": float(wcfg["settle_s"]),
                        "drop_check_s": float(wcfg["drop_check_s"]),
                        "release_s": float(wcfg["release_s"]),
                        "duration_s": float(wcfg["duration_s"]),
                    }
                )
    return cells


def delay_cells(cfg: dict[str, Any], args: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dcfg = cfg["delay"]
    dt = float(cfg["step_dt_s"])
    steps = round(float(dcfg["duration_s"]) / dt)
    jumps = []
    for jump in dcfg["jumps_m"]:
        jumps.append(
            {
                "name": f"jump_{round(float(jump) * 100):d}cm",
                "jump_m": float(jump),
                "n": int(dcfg["n"]),
                "seed": int(dcfg["seed"]),
                "steps": int(steps),
                "settle_s": float(dcfg["settle_s"]),
                "duration_s": float(dcfg["duration_s"]),
                "guard": str(args.command_guard),
            }
        )
    demo_cfg = dcfg["demo"]
    demo_steps = round(float(demo_cfg["duration_s"]) / dt)
    demos = []
    for label, speed in demo_cfg["speeds"].items():
        demos.append(
            {
                "name": f"demo_path_{label}",
                "label": str(label),
                "replay_speed": float(speed),
                "n": int(demo_cfg["n"]),
                "seed": int(demo_cfg["seed"]),
                "steps": int(demo_steps),
                "duration_s": float(demo_cfg["duration_s"]),
                "max_shift_s": float(demo_cfg["max_shift_s"]),
                "guard": str(args.command_guard),
            }
        )
    return jumps, demos


def smoke_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy the eval config with the smoke timeline substituted for the measured one."""
    sm = cfg.get("smoke")
    if not isinstance(sm, dict):
        return cfg
    out = copy.deepcopy(cfg)
    for key in ("settle_s", "drop_check_s", "release_s", "duration_s"):
        out["weight"][key] = float(sm["weight"][key])
    out["delay"]["settle_s"] = float(sm["delay"]["settle_s"])
    out["delay"]["duration_s"] = float(sm["delay"]["duration_s"])
    out["delay"]["max_shift_s"] = float(sm["delay"]["max_shift_s"])
    return out


def smoke_weight_cells(cfg: dict[str, Any], args: Any) -> list[dict[str, Any]]:
    sm = cfg["smoke"]
    wcfg = sm["weight"]
    dt = float(cfg["step_dt_s"])
    return [
        {
            "name": f"smoke_weight_{wcfg['family']}_{float(wcfg['weight_kg']):.1f}kg_est_{wcfg['estimator']}",
            "family": str(wcfg["family"]),
            "weight_kg": float(wcfg["weight_kg"]),
            "estimator": str(wcfg["estimator"]),
            "guard": str(args.command_guard),
            "n": int(sm["n"]),
            "seed": int(cfg["weight"]["seed"]),
            "steps": int(round(float(wcfg["duration_s"]) / dt)),
            "settle_s": float(wcfg["settle_s"]),
            "drop_check_s": float(wcfg["drop_check_s"]),
            "release_s": float(wcfg["release_s"]),
            "duration_s": float(wcfg["duration_s"]),
        }
    ]


def smoke_delay_cells(cfg: dict[str, Any], args: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sm = cfg["smoke"]
    dcfg = sm["delay"]
    dt = float(cfg["step_dt_s"])
    steps = int(round(float(dcfg["duration_s"]) / dt))
    jumps = [
        {
            "name": "smoke_jump_2cm",
            "jump_m": float(dcfg["jump_m"]),
            "n": int(sm["n"]),
            "seed": int(cfg["delay"]["seed"]),
            "steps": steps,
            "settle_s": float(dcfg["settle_s"]),
            "duration_s": float(dcfg["duration_s"]),
            "guard": str(args.command_guard),
        }
    ]
    demos = [
        {
            "name": f"smoke_demo_path_{dcfg['demo_label']}",
            "label": str(dcfg["demo_label"]),
            "replay_speed": float(dcfg["demo_speed"]),
            "n": int(sm["n"]),
            "seed": int(cfg["delay"]["demo"]["seed"]),
            "steps": steps,
            "duration_s": float(dcfg["duration_s"]),
            "max_shift_s": float(dcfg["max_shift_s"]),
            "guard": str(args.command_guard),
        }
    ]
    return jumps, demos


def _old_official_scenario(args: Any, cfg: dict[str, Any], official_cfg: dict[str, Any]) -> dict[str, Any]:
    body_cfg = common.load_eval_config("body_test.yaml")
    if getattr(args, "smoke", False):
        body_cfg = copy.deepcopy(body_cfg)
        body_cfg["duration_s"] = float(cfg["smoke"]["old_official"]["duration_s"])
        return body_test.resolve_scenarios(
            body_cfg, scenarios=str(official_cfg["scenario"]), n_override=int(cfg["smoke"]["n"])
        )[0]
    return body_test.resolve_scenarios(body_cfg, scenarios=str(official_cfg["scenario"]))[0]


def weight_batches(cells: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group weight cells by estimator mode and family to run side by side in one env batch."""
    batches = []
    for mode in ("off", "on"):
        for family in ("normal", "low", "floor"):
            group = [c for c in cells if c["estimator"] == mode and c["family"] == family]
            if group:
                batches.append(group)
    return batches


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    smoke = bool(getattr(args, "smoke", False))
    base_cfg = common.load_eval_config("weight_delay_test.yaml")
    cfg = smoke_config(base_cfg) if smoke else base_cfg
    checks = ["weight", "delay", "old_official"] if smoke else parse_checks(args.checks)
    bodies = {}
    for name in args.body:
        card = common.load_card(name)
        bodies[name] = {
            "card": card.get("_path"),
            "checkpoint": body_test.checkpoint_for(args, name) or card["checkpoint_path"],
            "random_init": bool(args.random_init),
            "native_task_id": card["native_task_id"],
            "task_config": card.get("task_config"),
            "config_hash": _config_hash(args, name, card, cfg, checks),
        }
    oc = cfg["old_official"]
    if smoke:
        wcells = smoke_weight_cells(cfg, args)
        jumps, demos = smoke_delay_cells(cfg, args)
    else:
        wcells = weight_cells(cfg, args) if "weight" in checks else []
        jumps, demos = delay_cells(cfg, args) if "delay" in checks else ([], [])
    official = [_old_official_scenario(args, cfg, oc)]
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "SMOKE" if smoke else "NOT RUN",
        "smoke": smoke,
        "simulator_status": "UNTESTED IN SIMULATOR",
        "goals_met": False,
        "bodies": bodies,
        "checks": checks,
        "weight_estimator_arg": str(args.weight_estimator),
        "command_guard_arg": str(args.command_guard),
        "step_dt_s": float(cfg["step_dt_s"]),
        "max_envs": int(cfg["max_envs"]),
        "weight_cells": wcells,
        "weight_batches": [[c["name"] for c in group] for group in weight_batches(wcells)],
        "delay_jump_cells": jumps if "delay" in checks else [],
        "delay_demo_cells": demos if "delay" in checks else [],
        "delay_batch": [c["name"] for c in jumps + demos] if "delay" in checks else [],
        "old_official": {
            "scenario": official,
            "guard": bool(oc["guard"]),
        }
        if "old_official" in checks
        else {},
        "weight_metric_definitions": {
            "drop_after_2s_m": "hand z before load minus hand z 2 s after the true weight appears in the closed hand",
            "recovery_time_s": "time after load until |hand z - pre-load z| <= recovery_tol_m for recovery_hold_s",
            "release_jump_up_m": "max hand z after release minus hand z at release (payload removed, gripper opened)",
            "hand_error_before_load_m": "hand position error to the static target just before the weight appears",
        },
        "delay_metric_definitions": {
            "time_to_fraction_s": "time after the target step to reach the stated fraction of the jump, linear interpolation",
            "overshoot_frac": "max progress minus 1, clipped at 0",
            "final_error_m": "distance from the hand to the final target at the last step",
            "best_shift_s": "non-negative time shift k that minimises mean ||actual(t) - asked(t-k)||",
            "residual_error_m": "mean path error left after that shift",
        },
        "wall_clock_s": None,
    }


# ---- simulator runs ----------------------------------------------------------------------------
def _new_estimator(enabled: bool) -> Any:
    cfg = estimator_mod.load_config(enabled="on" if enabled else "off")
    return estimator_mod.WeightEstimator(cfg)


def _setup_env(args: argparse.Namespace, env_count: int, card: dict[str, Any]):
    # Setting config_name alone keeps the default config that was already loaded.
    return common.setup_whole_body_play(
        args, env_count, configure_cfg=lambda env_cfg: common.apply_card_config(env_cfg, card)
    )


def _pad_batch(arr: np.ndarray, total: int, axis: int) -> np.ndarray:
    arr = np.asarray(arr)
    n = arr.shape[axis]
    if n > total:
        raise ValueError(f"batch has {n} rows, env holds {total}")
    if n == total:
        return arr
    reps = math.ceil(total / n)
    pattern = [1] * arr.ndim
    pattern[axis] = reps
    tiled = np.tile(arr, pattern)
    selector = [slice(None)] * arr.ndim
    selector[axis] = slice(0, total)
    return tiled[tuple(selector)]


def _null_guard(raw_env: Any):
    @contextmanager
    def _cm():
        yield {"pos": None, "quat": None}, {"changed_rows": 0, "total_rows": 0}

    return _cm()


def run_weight_batch(
    env: Any,
    body: Any,
    card: dict[str, Any],
    cells: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    body_name: str,
    estimator_on: bool,
    guard_on: bool,
) -> list[dict[str, Any]]:
    """Run several weight cells side by side in one env batch (cells share timeline and estimator mode)."""
    dt = float(cfg["step_dt_s"])
    num_envs = int(env.num_envs)
    if not cells:
        return []
    steps = int(cells[0]["steps"])
    load_step = round(float(cells[0]["settle_s"]) / dt)
    release_step = round(float(cells[0]["release_s"]) / dt)
    for cell in cells:
        if int(cell["steps"]) != steps or round(float(cell["settle_s"]) / dt) != load_step \
                or round(float(cell["release_s"]) / dt) != release_step:
            raise ValueError("weight cells side by side must share steps and timeline")
    task_config = str(card["task_config"])
    wcfg = cfg["weight"]
    hold_m = float(wcfg["grasp_hold_m"])
    pieces_pos, pieces_quat, spans, targets = [], [], [], []
    offset = 0
    for cell in cells:
        n = int(cell["n"])
        sampled = common.draw_training_hand_targets(
            FAMILY_TO_SAMPLER[cell["family"]], n, int(cell["seed"]), task_config
        )
        pos = sampled["hand_pos"].astype(np.float32)
        quat = sampled["hand_quat"].astype(np.float32)
        x_min = float(common.task_config(task_config)["targets"].get("x_min_m", 0.0))
        common.assert_targets_forward(pos, x_min, cell["name"])
        pieces_pos.append(pos)
        pieces_quat.append(quat)
        targets.append(pos.astype(np.float64))
        spans.append((offset, offset + n))
        offset += n
    total = offset
    if total > num_envs:
        raise ValueError(f"weight batch has {total} envs, env holds {num_envs}")
    hand_pos = _pad_batch(np.concatenate(pieces_pos, axis=0), num_envs, axis=0)
    hand_quat = _pad_batch(np.concatenate(pieces_quat, axis=0), num_envs, axis=0)
    unit = np.zeros(num_envs, dtype=np.float32)
    for cell, (a, b) in zip(cells, spans):
        unit[a:b] = float(cell["weight_kg"])
    task_move_s = float(common.task_config(task_config)["targets"]["move_duration_s"])
    command = _base_command(hand_pos, hand_quat, num_envs, static_smooth=True, move_duration_s=task_move_s)
    raw_env = env.unwrapped
    estimator = _new_estimator(estimator_on) if estimator_on else None
    raw_env._weight_estimator = estimator
    guard = guard_mod.CommandGuard() if guard_on else None
    run_body = _MaskedPayloadBody(_GuardBody(body, guard, raw_env) if guard is not None else body)
    actual = np.zeros((steps, total, 3), dtype=np.float64)

    def on_reset(raw: Any) -> None:
        _set_fingers(raw, hold_m, num_envs)

    with (guarded_commands(raw_env, guard, dt) if guard is not None else _null_guard(raw_env)) as (_last, stats):
        import torch

        payload = torch.as_tensor(unit, device=raw_env.device)

        def on_step(step: int, raw: Any) -> None:
            actual[step] = _to_numpy(raw.body_state()["hand_pos_heading"])[:total]
            _set_fingers(raw, hold_m if step < release_step else 0.044, num_envs)
            if step == load_step:
                raw.set_payload_mass(payload)
            elif step == release_step:
                raw.set_payload_mass(0.0)

        run = common.run_eval_loop(
            env,
            run_body,
            body_name=body_name,
            node_kind="weight_batch",
            node_id="+".join(str(c["name"]) for c in cells),
            steps=steps,
            n_score=total,
            dt=dt,
            gains_spec=card["trained_leg_gains"],
            command=command,
            log_path=None,
            write_logs=False,
            capture_metrics=False,
            tilt_deg=float(cfg["fall_thresholds"]["tilt_deg"]),
            drop_m=float(cfg["fall_thresholds"]["drop_m"]),
            drop_is_fall=False,
            on_step=on_step,
            on_reset=on_reset,
        )
    fall_all = run["fall_step_all"][:total]
    fallen = run["fallen_all"][:total]
    reason_all = run["reason_all"][:total]
    rows = []
    for idx_cell, (cell, (a, b)) in enumerate(zip(cells, spans)):
        fall_step = fall_all[a:b]
        slice_fallen = fallen[a:b]
        n = b - a
        rows.append(
            {
                "name": cell["name"],
                "family": cell["family"],
                "weight_kg": float(cell["weight_kg"]),
                "estimator": cell["estimator"],
                "guard": cell["guard"],
                "grasp_hold_m": hold_m,
                "n": n,
                "steps": steps,
                "seed": int(cell["seed"]),
                "load_step": int(load_step),
                "release_step": int(release_step),
                "no_fall": int((~slice_fallen).sum()),
                "no_fall_rate": float((~slice_fallen).mean()),
                "no_fall_wilson": common.wilson_report(int((~slice_fallen).sum()), n),
                "fall_reasons": {
                    "tilt": int((reason_all[a:b] == 1).sum()),
                    "drop": int((reason_all[a:b] == 2).sum()),
                    "env_fall": int((reason_all[a:b] == 3).sum()),
                },
                "falls_after_load": int(((fall_step >= load_step) & (fall_step >= 0)).sum()),
                "estimator_called": bool(estimator is not None and estimator._kg is not None),
                **weight_response_metrics(
                    actual[:, a:b],
                    targets[idx_cell],
                    dt,
                    load_step=load_step,
                    release_step=release_step,
                    drop_check_s=float(wcfg["drop_check_s"]),
                    pre_window_s=float(wcfg["pre_window_s"]),
                    recovery_tol_m=float(wcfg["recovery_tol_m"]),
                    recovery_hold_s=float(wcfg["recovery_hold_s"]),
                    fall_step=fall_step,
                ),
                "guard_changed_row_share": (float(stats["changed_rows"]) / stats["total_rows"]) if stats["total_rows"] else 0.0,
            }
        )
    return rows


def run_weight_cell(
    env: Any,
    body: Any,
    card: dict[str, Any],
    cell: dict[str, Any],
    cfg: dict[str, Any],
    *,
    body_name: str,
    estimator_on: bool,
    guard_on: bool,
) -> dict[str, Any]:
    return run_weight_batch(
        env, body, card, [cell], cfg, body_name=body_name, estimator_on=estimator_on, guard_on=guard_on
    )[0]


def run_delay_batch(
    env: Any,
    body: Any,
    card: dict[str, Any],
    jump_cells: list[dict[str, Any]],
    demo_cells: list[dict[str, Any]],
    cfg: dict[str, Any],
    replay: dict[str, Any] | None,
    *,
    body_name: str,
    estimator_on: bool,
    guard_on: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run jump and demo-path cells side by side in one standing env batch."""
    dt = float(cfg["step_dt_s"])
    num_envs = int(env.num_envs)
    all_cells = list(jump_cells) + list(demo_cells)
    if not all_cells:
        return [], []
    steps = int(all_cells[0]["steps"])
    for cell in all_cells:
        if int(cell["steps"]) != steps:
            raise ValueError("delay cells side by side must share steps")
    task_config = str(card["task_config"])
    pieces_pos, pieces_quat, meta = [], [], []
    offset = 0
    for cell in jump_cells:
        n = int(cell["n"])
        sampled = common.draw_training_hand_targets("reachable", n, int(cell["seed"]), task_config)
        start_pos = sampled["hand_pos"].astype(np.float64)
        start_quat = sampled["hand_quat"].astype(np.float64)
        x_min = float(common.task_config(task_config)["targets"].get("x_min_m", 0.0))
        common.assert_targets_forward(start_pos, x_min, cell["name"])
        rng = np.random.default_rng(int(cell["seed"]) + 1000)
        dirs = rng.normal(size=(n, 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
        jump_step = round(float(cell["settle_s"]) / dt)
        path_pos = np.tile(start_pos[None], (steps, 1, 1))
        path_pos[jump_step:] = start_pos[None] + float(cell["jump_m"]) * dirs[None]
        path_quat = np.tile(start_quat[None], (steps, 1, 1))
        pieces_pos.append(path_pos)
        pieces_quat.append(path_quat)
        meta.append(("jump", cell, offset, offset + n, jump_step))
        offset += n
    for cell in demo_cells:
        if replay is None:
            raise ValueError("demo cells need replay_arm data")
        n = int(cell["n"])
        path = common.hand_path_from_replay(replay, n, steps, float(cell["replay_speed"]))
        pieces_pos.append(np.asarray(path["hand_pos"], dtype=np.float64))
        pieces_quat.append(np.asarray(path["hand_quat"], dtype=np.float64))
        meta.append(("demo", cell, offset, offset + n, None))
        offset += n
    total = offset
    if total > num_envs:
        raise ValueError(f"delay batch has {total} envs, env holds {num_envs}")
    path_pos = _pad_batch(np.concatenate(pieces_pos, axis=1), num_envs, axis=1)
    path_quat = _pad_batch(np.concatenate(pieces_quat, axis=1), num_envs, axis=1)
    command = _base_command(path_pos, path_quat, num_envs, static_smooth=False, move_duration_s=1.0)
    raw_env = env.unwrapped
    raw_env._weight_estimator = _new_estimator(estimator_on) if estimator_on else None
    guard = guard_mod.CommandGuard() if guard_on else None
    run_body = _GuardBody(body, guard, raw_env) if guard is not None else body
    actual = np.zeros((steps, total, 3), dtype=np.float64)
    asked = np.zeros((steps, total, 3), dtype=np.float64)
    with (guarded_commands(raw_env, guard, dt) if guard is not None else _null_guard(raw_env)) as (last, stats):
        def on_step(step: int, raw: Any) -> None:
            actual[step] = _to_numpy(raw.body_state()["hand_pos_heading"])[:total]
            if guard is not None and last["pos"] is not None:
                asked[step] = _to_numpy(last["pos"])[:total]
            else:
                asked[step] = path_pos[step, :total]

        run = common.run_eval_loop(
            env,
            run_body,
            body_name=body_name,
            node_kind="delay_batch",
            node_id="+".join(str(c["name"]) for c in all_cells),
            steps=steps,
            n_score=total,
            dt=dt,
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
    fall_all = run["fall_step_all"][:total]
    fallen = run["fallen_all"][:total]
    change_share = (float(stats["changed_rows"]) / stats["total_rows"]) if stats["total_rows"] else 0.0
    jump_rows, demo_rows = [], []
    for kind, cell, a, b, jump_step in meta:
        n = b - a
        slice_fallen = fallen[a:b]
        fall_step = fall_all[a:b]
        common_fields = {
            "name": cell["name"],
            "guard": cell["guard"],
            "n": n,
            "steps": steps,
            "seed": int(cell["seed"]),
            "no_fall": int((~slice_fallen).sum()),
            "no_fall_rate": float((~slice_fallen).mean()),
            "no_fall_wilson": common.wilson_report(int((~slice_fallen).sum()), n),
            "guard_changed_row_share": change_share,
        }
        if kind == "jump":
            metrics = step_response_metrics(
                actual[:, a:b], asked[:, a:b], int(jump_step), dt,
                thresholds=tuple(float(v) for v in cfg["delay"]["thresholds"]), fall_step=fall_step,
            )
            jump_rows.append({**common_fields, "jump_m": float(cell["jump_m"]), "jump_step": int(jump_step), **metrics})
        else:
            metrics = demo_path_alignment_metrics(
                asked[:, a:b], actual[:, a:b], dt,
                max_shift_s=float(cell["max_shift_s"]), fall_step=fall_step,
            )
            demo_rows.append(
                {
                    **common_fields,
                    "label": cell["label"],
                    "replay_speed": float(cell["replay_speed"]),
                    "speed_vs_recorded": float(cell["replay_speed"]) * 2.5,
                    **metrics,
                }
            )
    return jump_rows, demo_rows


def run_delay_jump(
    env: Any,
    body: Any,
    card: dict[str, Any],
    cell: dict[str, Any],
    cfg: dict[str, Any],
    *,
    body_name: str,
    estimator_on: bool,
    guard_on: bool,
) -> dict[str, Any]:
    return run_delay_batch(
        env, body, card, [cell], [], cfg, None,
        body_name=body_name, estimator_on=estimator_on, guard_on=guard_on,
    )[0][0]


def run_demo_path(
    env: Any,
    body: Any,
    card: dict[str, Any],
    cell: dict[str, Any],
    cfg: dict[str, Any],
    replay: dict[str, Any],
    *,
    body_name: str,
    estimator_on: bool,
    guard_on: bool,
) -> dict[str, Any]:
    return run_delay_batch(
        env, body, card, [], [cell], cfg, replay,
        body_name=body_name, estimator_on=estimator_on, guard_on=guard_on,
    )[1][0]


def run_old_official(
    env: Any,
    body: Any,
    card: dict[str, Any],
    cfg: dict[str, Any],
    *,
    body_name: str,
    estimator_on: bool,
    guard_on: bool,
    scenario_name: str,
    smoke: bool = False,
) -> dict[str, Any]:
    dt = float(cfg["step_dt_s"])
    body_cfg = common.load_eval_config("body_test.yaml")
    if smoke:
        body_cfg = copy.deepcopy(body_cfg)
        body_cfg["duration_s"] = float(cfg["smoke"]["old_official"]["duration_s"])
        scenario = body_test.resolve_scenarios(
            body_cfg, scenarios=str(scenario_name), n_override=int(cfg["smoke"]["n"])
        )[0]
    else:
        scenario = body_test.resolve_scenarios(body_cfg, scenarios=str(scenario_name))[0]
    replay = body_test._synthetic_replay()
    guard = guard_mod.CommandGuard() if guard_on else None
    raw_env = env.unwrapped
    raw_env._weight_estimator = _new_estimator(estimator_on) if estimator_on else None
    run_body = _GuardBody(body, guard, raw_env) if guard is not None else body
    with (guarded_commands(raw_env, guard, dt) if guard is not None else _null_guard(raw_env)) as (last, stats):
        row = body_test.run_scenario(
            env,
            run_body,
            card,
            scenario,
            body_cfg,
            replay,
            body_name=body_name,
            log_path=None,
            write_logs=False,
        )
    row["guard"] = "on" if guard_on else "off"
    row["guard_changed_row_share"] = (float(stats["changed_rows"]) / stats["total_rows"]) if stats["total_rows"] else 0.0
    if smoke:
        row["smoke"] = True
    return row


def _load_replay(args: argparse.Namespace) -> dict[str, Any]:
    path = Path(args.replay_arm)
    if path.is_file():
        return common.load_replay_arm(path)
    return body_test._synthetic_replay()


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", nargs="+", required=True, help="body card name(s)")
    ap.add_argument("--checkpoint", action="append", default=None,
                    help="PATH for all bodies, or NAME=PATH per body (repeatable)")
    ap.add_argument("--replay-arm", default="replay_arm.npz")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--out-dir", default="outputs/s26_status/hold/weight_delay")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--checks", default="all", help="weight, delay, old_official or all")
    ap.add_argument("--weight-estimator", choices=("on", "off"), default="off",
                    help="weight test runs both modes; this sets it for the other checks")
    ap.add_argument("--command-guard", choices=("on", "off"), default="off",
                    help="guard on/off for the weight and delay checks (old_official always uses its config)")
    ap.add_argument("--smoke", action="store_true", default=False,
                    help="one small cell per check (weight est on, 2 cm jump, demo, old_official); labelled SMOKE")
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

    smoke = bool(getattr(args, "smoke", False))
    cfg = common.load_eval_config("weight_delay_test.yaml")
    if smoke:
        cfg = smoke_config(cfg)
        checks = ["weight", "delay", "old_official"]
    else:
        checks = parse_checks(args.checks)
    dt = float(cfg["step_dt_s"])
    if smoke:
        wcells = smoke_weight_cells(cfg, args)
        jump_cells, demo_cells = smoke_delay_cells(cfg, args)
    else:
        wcells = weight_cells(cfg, args) if "weight" in checks else []
        jump_cells, demo_cells = delay_cells(cfg, args) if "delay" in checks else ([], [])
    official_cfg = cfg["old_official"]
    wbatches = weight_batches(wcells)
    batches_total = [sum(int(c["n"]) for c in group) for group in wbatches]
    delay_total = sum(int(c["n"]) for c in jump_cells + demo_cells)
    env_count = max(batches_total + [delay_total, 0])
    if "old_official" in checks:
        scenario = _old_official_scenario(args, cfg, official_cfg)
        env_count = max(env_count, int(scenario["n"]))
    if env_count > int(cfg["max_envs"]):
        raise ValueError(f"env count {env_count} exceeds max_envs {cfg['max_envs']}")

    replay = _load_replay(args) if "delay" in checks else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    app = None
    env = None
    try:
        for body_name in args.body:
            card = common.load_card(body_name)
            if body_test._is_precise_card(card):
                raise ValueError(f"{body_name}: precise_body_command cards are not run by {SENSOR_SCRIPT}")
            if app is None:
                app = common.launch_app(args, enable_cameras=False)
            if env is not None:
                env.close()
            env, _raw_env = _setup_env(args, env_count, card)
            body = common.load_body_backend(
                body_name,
                checkpoint=body_test.checkpoint_for(args, body_name),
                device=str(env.device),
                random_init=args.random_init,
            )
            payload: dict[str, Any] = {
                "schema": 1,
                "script": SENSOR_SCRIPT,
                "status": "SMOKE" if smoke else "MEASURED",
                "label": "SMOKE" if smoke else "MEASURED",
                "smoke": bool(smoke),
                "simulator_status": "RAN IN SIMULATOR (SMOKE)" if smoke else "RAN IN SIMULATOR",
                "config_hash": _config_hash(args, body_name, card, cfg, checks),
                "body": body_name,
                "checkpoint": body_test.checkpoint_for(args, body_name) or card["checkpoint_path"],
                "random_init": bool(args.random_init),
                "step_dt_s": dt,
                "checks": checks,
                "weight_cells": {},
                "delay_jumps": {},
                "delay_demos": {},
                "old_official": {},
                "wall_clock_s": None,
            }
            t0 = time.monotonic()
            for group in wbatches:
                rows = run_weight_batch(
                    env, body, card, group, cfg,
                    body_name=body_name,
                    estimator_on=(group[0]["estimator"] == "on"),
                    guard_on=(group[0]["guard"] == "on"),
                )
                for row in rows:
                    payload["weight_cells"][row["name"]] = row
                    print(f"[weight] {body_name} {row['name']}: drop={row['drop_after_2s_m']['median']} "
                          f"rec={row['recovery_time_s']['median']} no_fall={row['no_fall_rate']:.3f}", flush=True)
            if jump_cells or demo_cells:
                jump_rows, demo_rows = run_delay_batch(
                    env, body, card, jump_cells, demo_cells, cfg, replay,
                    body_name=body_name,
                    estimator_on=(args.weight_estimator == "on"),
                    guard_on=((jump_cells + demo_cells)[0]["guard"] == "on"),
                )
                for row in jump_rows:
                    payload["delay_jumps"][row["name"]] = row
                    print(f"[delay] {body_name} {row['name']}: t63={row['time_to_fraction_s']['63pct']['median']} "
                          f"t90={row['time_to_fraction_s']['90pct']['median']} "
                          f"over={row['overshoot_m']['median']} final={row['final_error_m']['median']}", flush=True)
                for row in demo_rows:
                    payload["delay_demos"][row["name"]] = row
                    print(f"[demo] {body_name} {row['name']}: shift={row['best_shift_s']['median']} "
                          f"residual={row['residual_error_m']['median']}", flush=True)
            if "old_official" in checks:
                row = run_old_official(
                    env, body, card, cfg,
                    body_name=body_name,
                    estimator_on=(args.weight_estimator == "on"),
                    guard_on=bool(official_cfg["guard"]),
                    scenario_name=str(official_cfg["scenario"]),
                    smoke=smoke,
                )
                payload["old_official"] = row
                print(f"[old_official] {body_name}: no_fall={row['no_fall_rate']:.3f} "
                      f"reached={row['reached_rate']:.3f} guard_changed={row['guard_changed_row_share']:.3f}",
                      flush=True)
            payload["wall_clock_s"] = time.monotonic() - t0
            out_path = out_dir / f"{SENSOR_SCRIPT}_{body_name}.json"
            common.write_json(out_path, payload)
            print(f"[{SENSOR_SCRIPT}] wrote {out_path} wall={payload['wall_clock_s']:.2f}s", flush=True)
            env.close()
            env = None
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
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
