"""Batched closed-loop rollout engine with per-env action queues (pure numpy; sim injected).

The env protocol is deliberately tiny so CPU tests can inject a deterministic fake env:
  - ``num_envs: int``
  - ``reset_slots(slot_indices, seeds) -> raw_obs`` (raw obs batch with leading num_envs)
  - ``step(actions np.ndarray (num_envs, action_dim)) -> raw_obs``
Raw obs must carry the policy terms plus predicate fields (cube_pos, cube_vel, eef_pos,
gripper_contact, plate_center, plate_half_extents) and optional ``done`` bool mask.
"""

from __future__ import annotations

import csv
import json
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from policy.manipulation.datasets.obs_spec import load_observation_spec
from policy.manipulation.eval.harness import wilson_interval
from policy.manipulation.eval.obs_builder import build_eval_observation_batch
from policy.manipulation.skills.pick_place.success import (
    load_strict_success,
    pick_place_success,
)

RESULTS_COLUMNS: tuple[str, ...] = (
    "cell_id", "algo", "obs_variant", "data_source", "n_demos", "steps", "seed", "n_eval",
    "successes", "wilson_lo", "wilson_hi", "expert_successes", "env_id", "scene", "dataset_id",
    "predicate_version", "commit", "pretrained_backbone_loaded", "deviations",
)


class RolloutError(ValueError):
    """Raised on invalid rollout inputs or policy output shapes."""


class ActionQueue:
    """Per-env FIFO of queued action vectors."""

    def __init__(self) -> None:
        self._q: deque[np.ndarray] = deque()

    def push_chunk(self, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 1:
            self._q.append(arr)
        elif arr.ndim == 2:
            for row in arr:
                self._q.append(np.asarray(row, dtype=np.float32))
        else:
            raise RolloutError(f"action chunk must be (C,A) or (A,), got {arr.shape}")

    def pop(self) -> np.ndarray | None:
        return self._q.popleft() if self._q else None

    def clear(self) -> None:
        self._q.clear()

    def __len__(self) -> int:
        return len(self._q)


class _Slot:
    def __init__(self, index: int) -> None:
        self.index = index
        self.seed: int | None = None
        self.active = False
        self.step = 0
        self.queue = ActionQueue()
        self.cube_pos: list[np.ndarray] = []
        self.cube_vel: list[np.ndarray] = []
        self.ee_pos: list[np.ndarray] = []
        self.closed: list[bool] = []
        self.contact: list[bool] = []
        self.first_grasp: int | None = None
        self.first_drop: int | None = None
        self.last_action: np.ndarray | None = None

    def clear_episode(self) -> None:
        self.queue.clear()
        self.step = 0
        self.cube_pos = []
        self.cube_vel = []
        self.ee_pos = []
        self.closed = []
        self.contact = []
        self.first_grasp = None
        self.first_drop = None
        self.last_action = None


def _as_batch_array(value: Any, tail: tuple[int, ...], batch: int, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == len(tail):
        arr = np.broadcast_to(arr, (batch, *tail))
    if arr.ndim != len(tail) + 1 or arr.shape[1:] != tail or arr.shape[0] != batch:
        raise RolloutError(f"raw obs {name} must be ({batch}, {', '.join(map(str, tail))}), got {arr.shape}")
    return arr


def _normalize_policy_output(out: Any, batch: int, action_dim: int) -> np.ndarray:
    arr = np.asarray(out, dtype=np.float32)
    if arr.ndim == 2 and arr.shape == (batch, action_dim):
        return arr[:, None, :]
    if arr.ndim == 3 and arr.shape[0] == batch and arr.shape[2] == action_dim:
        return arr
    raise RolloutError(f"policy output must be ({batch},{action_dim}) or ({batch},C,{action_dim}), got {arr.shape}")


def _failure_tag(result: Any) -> str:
    if result.strict_success:
        return "success"
    if not result.picked:
        return "no_grasp"
    if not result.held_through:
        return "dropped"
    if result.released and not result.rests_on_plate:
        return "placed_outside"
    if not (result.lifted and result.transported and result.descended):
        return "other"
    if not result.released:
        return "timeout"
    return "other"


def score_trajectory(
    slot: _Slot,
    plate_center: np.ndarray,
    plate_half: np.ndarray,
    dt: float,
    predicate_fn: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Build the pre-registered trajectory dict, score it, and derive the failure tag."""
    traj = {
        "cube_pos": np.asarray(slot.cube_pos, dtype=float),
        "cube_vel": np.asarray(slot.cube_vel, dtype=float),
        "ee_pos": np.asarray(slot.ee_pos, dtype=float),
        "gripper_closed": np.asarray(slot.closed, dtype=bool),
        "gripper_contact": np.asarray(slot.contact, dtype=bool),
        "plate_center": np.asarray(plate_center, dtype=float),
        "plate_half_extents": np.asarray(plate_half, dtype=float),
        "dt": float(dt),
    }
    fn = predicate_fn or pick_place_success
    try:
        result = fn(traj)
        success = bool(result.strict_success)
        tag = _failure_tag(result)
        reason = getattr(result, "reason", "")
    except ValueError as exc:
        success = False
        tag = "other"
        reason = f"predicate error: {exc}"
    return {
        "success": success,
        "failure_tag": tag,
        "step_first_grasp": slot.first_grasp,
        "step_first_drop": slot.first_drop,
        "steps": slot.step,
        "reason": reason,
    }


def _update_slot(
    slot: _Slot,
    raw: Mapping[str, Any],
    slot_idx: int,
    action: np.ndarray,
    tol: float,
) -> None:
    cube_pos = np.asarray(raw["cube_pos"])[slot_idx].astype(float)
    cube_vel = np.asarray(raw["cube_vel"])[slot_idx].astype(float)
    ee_pos = np.asarray(raw["eef_pos"])[slot_idx].astype(float)
    contact = bool(np.asarray(raw["gripper_contact"])[slot_idx])
    closed = bool(float(action[6]) < 0.0)
    slot.cube_pos.append(cube_pos)
    slot.cube_vel.append(cube_vel)
    slot.ee_pos.append(ee_pos)
    slot.closed.append(closed)
    slot.contact.append(contact)
    holding = closed and contact and float(np.linalg.norm(cube_pos - ee_pos)) <= tol
    if slot.first_grasp is None and holding:
        slot.first_grasp = slot.step
    elif slot.first_grasp is not None and slot.first_drop is None and closed and not holding:
        slot.first_drop = slot.step


def _notify_policy_reset(policy: Any, slots: list[int], seeds: list[int]) -> None:
    fn = getattr(policy, "reset_slots", None)
    if not callable(fn):
        return
    try:
        fn(slots, seeds)
    except TypeError:
        fn(slots)


def run_rollout(
    env: Any,
    policy: Callable[[dict[str, np.ndarray]], Any],
    seeds: Sequence[int],
    *,
    max_episode_steps: int,
    dt: float = 0.05,
    spec: Mapping[str, Any] | None = None,
    obs_variant: str | None = None,
    predicate_fn: Callable[[Mapping[str, Any]], Any] | None = None,
    on_episode: Callable[[dict[str, Any]], None] | None = None,
    on_step: Callable[[int, int, Mapping[str, Any]], None] | None = None,
    on_episode_end: Callable[[int, Mapping[str, Any]], None] | None = None,
    on_reset: Callable[[list[int]], None] | None = None,
) -> dict[str, Any]:
    """Run every seed through a vector env with per-slot action queues and episode resets."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise RolloutError("seeds must be non-empty")
    if len(set(seeds)) != len(seeds):
        raise RolloutError("seeds must be unique")
    if int(max_episode_steps) < 1:
        raise RolloutError("max_episode_steps must be >= 1")
    num_envs = int(env.num_envs)
    if num_envs < 1:
        raise RolloutError("env.num_envs must be >= 1")
    spec = spec or load_observation_spec()
    action_dim = int(spec["action"]["dim"])
    params = load_strict_success()
    tol = float(params["held_dist_tol_m"])
    slots = [_Slot(i) for i in range(num_envs)]
    next_seed_pos = 0
    reset_slots: list[int] = []
    reset_seeds: list[int] = []
    for i in range(min(num_envs, len(seeds))):
        slots[i].seed = seeds[next_seed_pos]
        slots[i].active = True
        slots[i].clear_episode()
        reset_slots.append(i)
        reset_seeds.append(seeds[next_seed_pos])
        next_seed_pos += 1
    _notify_policy_reset(policy, reset_slots, reset_seeds)
    raw_obs = env.reset_slots(reset_slots, reset_seeds)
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
                model_obs = build_eval_observation_batch(raw_obs, spec=spec, obs_variant=obs_variant)
            out = policy(model_obs)
            chunks = _normalize_policy_output(out, num_envs, action_dim)
            for idx in needy:
                slots[idx].queue.push_chunk(chunks[idx])
        step_actions = np.zeros((num_envs, action_dim), dtype=np.float32)
        popped: dict[int, np.ndarray] = {}
        for idx in active:
            act = slots[idx].queue.pop()
            if act is None:
                raise RolloutError(f"slot {idx} queue empty after refill")
            # snapshot action vector (avoid aliasing chunk buffer)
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
            action = popped[idx]
            slot.last_action = action
            _update_slot(slot, next_obs, idx, action, tol)
            slot.step += 1
            if on_step is not None:
                on_step(idx, slot.step, next_obs)
            finished = slot.step >= int(max_episode_steps) or bool(done_mask[idx])
            if not finished:
                continue
            plate_center = np.asarray(next_obs["plate_center"])[idx].astype(float)
            plate_half = np.asarray(next_obs["plate_half_extents"])[idx].astype(float)
            scored = score_trajectory(slot, plate_center, plate_half, dt, predicate_fn)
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
            if on_reset is not None:
                on_reset(reset_after)
        else:
            raw_obs = next_obs
    records.sort(key=lambda r: seeds.index(int(r["seed"])))
    return {"episodes": records, "n_eval": len(records)}


def build_episode_json(record: Mapping[str, Any], *, cell_id: str, seed: int) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "seed": int(seed),
        "success": bool(record.get("success", False)),
        "failure_tag": record.get("failure_tag", "other"),
        "step_first_grasp": record.get("step_first_grasp"),
        "step_first_drop": record.get("step_first_drop"),
        "steps": record.get("steps"),
        "reason": record.get("reason", ""),
    }


def write_episode_records(out_dir: str | Path, cell_id: str, records: Sequence[Mapping[str, Any]]) -> list[Path]:
    dir_path = Path(out_dir) / cell_id
    dir_path.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for rec in records:
        seed = int(rec["seed"])
        doc = build_episode_json(rec, cell_id=cell_id, seed=seed)
        path = dir_path / f"episode_{seed}.json"
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths


def upsert_results_row(csv_path: str | Path, row: Mapping[str, Any]) -> Path:
    """Insert/replace one cell row in results.csv (fixed column order)."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {col: row.get(col, "") for col in RESULTS_COLUMNS}
    existing: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            existing = [r for r in reader if r.get("cell_id") != clean["cell_id"]]
    existing.append(clean)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(RESULTS_COLUMNS))
        writer.writeheader()
        for r in existing:
            writer.writerow({col: r.get(col, "") for col in RESULTS_COLUMNS})
    return path


def results_row(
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
    expert_successes: int | str,
    env_id: str,
    scene: str,
    dataset_id: str,
    predicate_version: str,
    commit: str,
    pretrained_backbone_loaded: bool | str,
    deviations: str = "",
) -> dict[str, Any]:
    lo, hi = wilson_interval(int(successes), int(n_eval))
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
    }
