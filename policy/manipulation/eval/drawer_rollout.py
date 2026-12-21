"""Batched closed-loop rollout engine for articulated_open drawer eval (pure numpy; sim injected).

Same per-env action-queue discipline as pick_place's rollout.py. Raw obs protocol:
  joint_pos (B,20), gripper_pos (B,2), eef_pos (B,3), eef_quat (B,4), drawer_joint_pos (B,),
  joint_lower scalar/(B,), joint_upper scalar/(B,), optional done bool (B,), optional images dict
  ({wrist_cam_rgb, global_cam_rgb}: (B,224,224,3) uint8). Predicate = articulated_open_success
  (>=33% of joint range held 1.0 s; 75% reached reported as secondary).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from policy.manipulation.datasets.obs_spec import load_observation_spec
from policy.manipulation.eval.harness import wilson_interval
from policy.manipulation.eval.obs_builder import build_eval_observation_batch
from policy.manipulation.eval.rollout import (
    RESULTS_COLUMNS,
    ActionQueue,
    _normalize_policy_output,
    _notify_policy_reset,
)
from policy.manipulation.skills.articulated_open.success import (
    articulated_open_success,
    load_strict_success,
)


class DrawerRolloutError(ValueError):
    """Raised on invalid drawer rollout inputs or policy output shapes."""


DRAWER_RESULTS_COLUMNS: tuple[str, ...] = RESULTS_COLUMNS + (
    "predicate",
    "open_threshold",
    "hold_time_s",
    "secondary_open_threshold",
    "successes_75",
    "success_rate_33",
    "success_rate_75",
    "wilson_lo_75",
    "wilson_hi_75",
)


class _DrawerSlot:
    def __init__(self, index: int) -> None:
        self.index = index
        self.seed: int | None = None
        self.active = False
        self.step = 0
        self.queue = ActionQueue()
        self.joint_pos: list[float] = []
        self.first_33_step: int | None = None
        self.first_75_step: int | None = None
        self.joint_lower = 0.0
        self.joint_upper = 0.40
        self.last_action: np.ndarray | None = None

    def clear_episode(self) -> None:
        self.queue.clear()
        self.step = 0
        self.joint_pos = []
        self.first_33_step = None
        self.first_75_step = None
        self.last_action = None


def _scalar_batch(value: Any, batch: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(batch, float(arr), dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != batch:
        raise DrawerRolloutError(f"raw obs {name} must be scalar or ({batch},), got {arr.shape}")
    return arr


def _failure_tag(result: Any, fraction0: float, open_threshold: float, hold_time_s: float) -> str:
    if result.success:
        return "success"
    if fraction0 >= open_threshold - 1e-12:
        return "started_open"
    if not result.reached_primary:
        return "not_opened"
    if result.held_s < hold_time_s - 1e-9:
        return "not_held_1s"
    return "other"


def score_drawer_trajectory(
    slot: _DrawerSlot,
    *,
    dt: float,
    task: str = "drawer",
) -> dict[str, Any]:
    """Score the accumulated joint trajectory with the pre-registered predicate."""
    q = np.asarray(slot.joint_pos, dtype=np.float64)
    params = load_strict_success()
    open_threshold = float(params["open_threshold"])
    hold_time_s = float(params["hold_time_s"])
    try:
        result = articulated_open_success(
            {
                "joint_pos": q,
                "joint_lower": float(slot.joint_lower),
                "joint_upper": float(slot.joint_upper),
                "dt": float(dt),
                "task": task,
            },
            params,
            task,
        )
        span = max(float(slot.joint_upper - slot.joint_lower), 1e-9)
        fraction0 = float((q[0] - slot.joint_lower) / span) if len(q) else 0.0
        tag = _failure_tag(result, fraction0, open_threshold, hold_time_s)
        return {
            "success": bool(result.success),
            "reached_33": bool(result.reached_primary),
            "reached_75": bool(result.reached_75),
            "max_fraction": float(result.max_fraction),
            "min_fraction": float(result.min_fraction),
            "held_s": float(result.held_s),
            "failure_tag": tag,
            "step_first_33": slot.first_33_step,
            "step_first_75": slot.first_75_step,
            "steps": int(slot.step) if int(slot.step) > 0 else len(q),
            "reason": result.reason,
        }
    except ValueError as exc:
        return {
            "success": False,
            "reached_33": False,
            "reached_75": False,
            "max_fraction": 0.0,
            "min_fraction": 0.0,
            "held_s": 0.0,
            "failure_tag": "predicate_error",
            "step_first_33": slot.first_33_step,
            "step_first_75": slot.first_75_step,
            "steps": len(q),
            "reason": f"predicate error: {exc}",
        }


def _append_and_track(slot: _DrawerSlot, raw: Mapping[str, Any], slot_idx: int) -> None:
    params = load_strict_success()
    open_threshold = float(params["open_threshold"])
    secondary = float(params["secondary_open_threshold"])
    q = float(np.asarray(raw["drawer_joint_pos"])[slot_idx])
    slot.joint_pos.append(q)
    lower = float(slot.joint_lower)
    span = max(float(slot.joint_upper - lower), 1e-9)
    frac = (q - lower) / span
    if slot.first_33_step is None and frac >= open_threshold - 1e-12:
        slot.first_33_step = slot.step
    if slot.first_75_step is None and frac >= secondary - 1e-12:
        slot.first_75_step = slot.step


def _init_slot_from_obs(slot: _DrawerSlot, raw: Mapping[str, Any], idx: int, num_envs: int) -> None:
    slot.clear_episode()
    slot.joint_lower = float(_scalar_batch(raw["joint_lower"], num_envs, "joint_lower")[idx])
    slot.joint_upper = float(_scalar_batch(raw["joint_upper"], num_envs, "joint_upper")[idx])
    _append_and_track(slot, raw, idx)


def run_drawer_rollout(
    env: Any,
    policy: Callable[[dict[str, np.ndarray]], Any],
    seeds: Sequence[int],
    *,
    max_episode_steps: int,
    dt: float = 0.05,
    spec: Mapping[str, Any] | None = None,
    obs_variant: str | None = "vision",
    predicate_fn: Callable[[Mapping[str, Any]], Any] | None = None,
    task: str = "drawer",
    on_episode: Callable[[dict[str, Any]], None] | None = None,
    on_step: Callable[[int, int, Mapping[str, Any]], None] | None = None,
    on_episode_end: Callable[[int, Mapping[str, Any]], None] | None = None,
    on_reset: Callable[[list[int]], None] | None = None,
) -> dict[str, Any]:
    """Run every seed through a vector env with per-slot action queues and episode resets."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise DrawerRolloutError("seeds must be non-empty")
    if len(set(seeds)) != len(seeds):
        raise DrawerRolloutError("seeds must be unique")
    if int(max_episode_steps) < 2:
        raise DrawerRolloutError("max_episode_steps must be >= 2")
    num_envs = int(env.num_envs)
    if num_envs < 1:
        raise DrawerRolloutError("env.num_envs must be >= 1")
    spec = spec or load_observation_spec(skill="articulated_open")
    action_dim = int(spec["action"]["dim"])
    slots = [_DrawerSlot(i) for i in range(num_envs)]
    next_seed_pos = 0
    reset_slots: list[int] = []
    reset_seeds: list[int] = []
    for i in range(min(num_envs, len(seeds))):
        slots[i].seed = seeds[next_seed_pos]
        slots[i].active = True
        reset_slots.append(i)
        reset_seeds.append(seeds[next_seed_pos])
        next_seed_pos += 1
    _notify_policy_reset(policy, reset_slots, reset_seeds)
    raw_obs = env.reset_slots(reset_slots, reset_seeds)
    for idx in reset_slots:
        _init_slot_from_obs(slots[idx], raw_obs, idx, num_envs)
    if on_reset is not None:
        on_reset(reset_slots)
    uses_raw_obs = bool(getattr(policy, "uses_raw_obs", False))
    records: list[dict[str, Any]] = []
    done_seeds = 0
    while done_seeds < len(seeds):
        active = [s.index for s in slots if s.active]
        if not active and next_seed_pos >= len(seeds):
            break
        needy = [idx for idx in active if len(slots[idx].queue) == 0]
        if needy:
            if uses_raw_obs:
                model_obs = raw_obs
            else:
                model_obs = build_eval_observation_batch(
                    raw_obs, spec=spec, obs_variant=obs_variant
                )
            out = policy(model_obs)
            chunks = _normalize_policy_output(out, num_envs, action_dim)
            for idx in needy:
                slots[idx].queue.push_chunk(chunks[idx])
        step_actions = np.zeros((num_envs, action_dim), dtype=np.float32)
        popped: dict[int, np.ndarray] = {}
        for idx in active:
            act = slots[idx].queue.pop()
            if act is None:
                raise DrawerRolloutError(f"slot {idx} queue empty after refill")
            act = np.array(act, dtype=np.float32, copy=True)
            step_actions[idx] = act
            popped[idx] = act
        next_obs = env.step(step_actions)
        done_mask = next_obs.get("done")
        done_mask = np.asarray(done_mask, dtype=bool) if done_mask is not None else np.zeros(num_envs, dtype=bool)
        reset_after: list[int] = []
        reset_seeds_after: list[int] = []
        for idx in active:
            slot = slots[idx]
            slot.step += 1
            slot.last_action = popped[idx]
            _append_and_track(slot, next_obs, idx)
            if on_step is not None:
                on_step(idx, slot.step, next_obs)
            finished = slot.step >= int(max_episode_steps) or bool(done_mask[idx])
            if not finished:
                continue
            if predicate_fn is not None:
                scored = dict(predicate_fn(slot, dt, task))
            else:
                scored = score_drawer_trajectory(slot, dt=dt, task=task)
            record = {"seed": int(slot.seed), **scored}
            records.append(record)
            if on_episode_end is not None:
                on_episode_end(idx, record)
            if on_episode is not None:
                on_episode(record)
            done_seeds += 1
            slot.active = False
            slot.clear_episode()
            if next_seed_pos < len(seeds):
                slot.seed = seeds[next_seed_pos]
                slot.active = True
                reset_after.append(idx)
                reset_seeds_after.append(seeds[next_seed_pos])
                next_seed_pos += 1
        if reset_after:
            _notify_policy_reset(policy, reset_after, reset_seeds_after)
            raw_obs = env.reset_slots(reset_after, reset_seeds_after)
            for idx in reset_after:
                _init_slot_from_obs(slots[idx], raw_obs, idx, num_envs)
            if on_reset is not None:
                on_reset(reset_after)
        else:
            raw_obs = next_obs
    records.sort(key=lambda r: seeds.index(int(r["seed"])))
    return {"episodes": records, "n_eval": len(records)}


def build_drawer_episode_json(record: Mapping[str, Any], *, cell_id: str, seed: int) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "seed": int(seed),
        "success": bool(record.get("success", False)),
        "reached_33": bool(record.get("reached_33", False)),
        "reached_75": bool(record.get("reached_75", False)),
        "failure_tag": record.get("failure_tag", "other"),
        "max_fraction": record.get("max_fraction"),
        "held_s": record.get("held_s"),
        "step_first_33": record.get("step_first_33"),
        "step_first_75": record.get("step_first_75"),
        "steps": record.get("steps"),
        "reason": record.get("reason", ""),
        "predicate_version": "articulated_open_strict_v1",
    }


def write_drawer_episode_records(
    out_dir: str | Path, cell_id: str, records: Sequence[Mapping[str, Any]]
) -> list[Path]:
    dir_path = Path(out_dir) / cell_id
    dir_path.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for rec in records:
        seed = int(rec["seed"])
        doc = build_drawer_episode_json(rec, cell_id=cell_id, seed=seed)
        path = dir_path / f"episode_{seed}.json"
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths


def upsert_drawer_results_row(csv_path: str | Path, row: Mapping[str, Any]) -> Path:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {col: row.get(col, "") for col in DRAWER_RESULTS_COLUMNS}
    existing: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            existing = [r for r in reader if r.get("cell_id") != clean["cell_id"]]
    existing.append(clean)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(DRAWER_RESULTS_COLUMNS))
        writer.writeheader()
        for r in existing:
            writer.writerow({col: r.get(col, "") for col in DRAWER_RESULTS_COLUMNS})
    return path


def drawer_results_row(
    *,
    cell_id: str,
    algo: str,
    obs_variant: str,
    data_source: str,
    n_demos: int,
    steps: int,
    seed: int,
    n_eval: int,
    successes: int,
    successes_75: int,
    expert_successes: int | str,
    env_id: str,
    scene: str,
    dataset_id: str,
    predicate_version: str,
    predicate: str,
    open_threshold: float,
    hold_time_s: float,
    secondary_open_threshold: float,
    commit: str,
    pretrained_backbone_loaded: bool | str,
    deviations: str = "",
) -> dict[str, Any]:
    lo, hi = wilson_interval(int(successes), int(n_eval))
    lo75, hi75 = wilson_interval(int(successes_75), int(n_eval))
    rate33 = (float(successes) / float(n_eval)) if n_eval else 0.0
    rate75 = (float(successes_75) / float(n_eval)) if n_eval else 0.0
    return {
        "cell_id": cell_id,
        "algo": algo,
        "obs_variant": obs_variant,
        "data_source": data_source,
        "n_demos": int(n_demos),
        "steps": int(steps),
        "seed": int(seed),
        "n_eval": int(n_eval),
        "successes": int(successes),
        "wilson_lo": round(float(lo), 6),
        "wilson_hi": round(float(hi), 6),
        "expert_successes": expert_successes,
        "env_id": env_id,
        "scene": scene,
        "dataset_id": dataset_id,
        "predicate_version": predicate_version,
        "commit": commit,
        "pretrained_backbone_loaded": pretrained_backbone_loaded,
        "deviations": deviations,
        "predicate": predicate,
        "open_threshold": float(open_threshold),
        "hold_time_s": float(hold_time_s),
        "secondary_open_threshold": float(secondary_open_threshold),
        "successes_75": int(successes_75),
        "success_rate_33": round(rate33, 6),
        "success_rate_75": round(rate75, 6),
        "wilson_lo_75": round(float(lo75), 6),
        "wilson_hi_75": round(float(hi75), 6),
    }
