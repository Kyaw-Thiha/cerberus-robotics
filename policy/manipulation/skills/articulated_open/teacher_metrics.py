"""Pure-numpy stage / success metrics for the articulated_open RL teacher.

Import-safe on CPU (no torch, no isaaclab): the tracking logic here is used by the Box E
training env wrapper and exercised by the CPU dry-run of ``scripts/train_articulated_open_teacher.py``.

Per episode the tracker records the furthest stage reached, the maximum joint range fraction, the
longest continuous run at/above the pre-registered 33% open threshold (``skill.yaml``), and whether
the 75% secondary threshold was reached. Success requires the predicate's start condition too: the
joint must start below the open threshold (see ``success.py``); a trajectory that starts already open
never counts as a success.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from policy.manipulation.skills.articulated_open.env_cfg import required_hold_steps
from policy.manipulation.skills.articulated_open.stages import StageMachine


def _as_bool_array(value: Any, n: int, name: str) -> np.ndarray:
    if value is None:
        return np.zeros(n, dtype=bool)
    arr = np.asarray(value, dtype=bool).reshape(-1)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    return arr


class TeacherMetricsTracker:
    """Vectorised (numpy) per-env stage/progress tracker with episode-level counters."""

    def __init__(
        self,
        machine: StageMachine,
        num_envs: int,
        *,
        open_threshold: float,
        hold_time_s: float,
        control_dt: float,
        secondary_threshold: float = 0.75,
    ) -> None:
        if not isinstance(machine, StageMachine):
            raise TypeError("machine must be a StageMachine")
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        if not np.isfinite(open_threshold) or not (0.0 < float(open_threshold) < 1.0):
            raise ValueError(f"open_threshold must be in (0, 1), got {open_threshold!r}")
        if not np.isfinite(secondary_threshold) or not (0.0 < float(secondary_threshold) < 1.0):
            raise ValueError(f"secondary_threshold must be in (0, 1), got {secondary_threshold!r}")
        self.machine = machine
        self.num_envs = int(num_envs)
        self.open_threshold = float(open_threshold)
        self.secondary_threshold = float(secondary_threshold)
        self.hold_time_s = float(hold_time_s)
        self.control_dt = float(control_dt)
        self.hold_steps_needed = required_hold_steps(self.hold_time_s, self.control_dt)
        self.stage_names = machine.stage_names
        self._reset_state()

    def _reset_state(self) -> None:
        n = self.num_envs
        self.stage_idx = np.zeros(n, dtype=np.int64)
        self.max_stage_idx = np.zeros(n, dtype=np.int64)
        self.max_fraction = np.zeros(n, dtype=np.float64)
        self.held_steps = np.zeros(n, dtype=np.int64)
        self.max_held_s = np.zeros(n, dtype=np.float64)
        self.episode_steps = np.zeros(n, dtype=np.int64)
        self.seen_start = np.zeros(n, dtype=bool)
        self.start_ok = np.zeros(n, dtype=bool)
        self.success_33 = np.zeros(n, dtype=bool)
        self.reached_75 = np.zeros(n, dtype=bool)
        self.episodes = 0
        self.successes_33 = 0
        self.reached_75_episodes = 0
        self.max_fraction_sum = 0.0
        self.max_held_s_sum = 0.0
        self.stage_reach_episodes = {name: 0 for name in self.stage_names}
        self.stage_transition_counts: dict[str, int] = {}
        self._episode_max_fraction: list[float] = []
        self._episode_max_held_s: list[float] = []

    def _condition_mask(
        self,
        condition_name: str,
        n: int,
        fraction: np.ndarray,
        flags: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        if condition_name == "always":
            return np.ones(n, dtype=bool)
        if condition_name == "reached_open_fraction":
            return fraction >= self.open_threshold - 1e-12
        if condition_name in flags:
            return flags[condition_name]
        raise ValueError(
            f"stage entry condition {condition_name!r} needs state flag {condition_name!r} "
            f"(supplied: {sorted(flags)})"
        )

    def update(
        self,
        joint_fraction: Sequence[float] | np.ndarray,
        *,
        ee_at_handle: Any = None,
        grasp_acquired: Any = None,
        unlatched: Any = None,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, int]:
        """Advance one control step for all envs (or only ``env_ids``); returns transitions by key."""
        n = self.num_envs
        frac = np.asarray(joint_fraction, dtype=np.float64).reshape(-1)
        if not np.isfinite(frac).all():
            raise ValueError("joint_fraction must be finite")
        if env_ids is None:
            active = np.ones(n, dtype=bool)
            if frac.shape != (n,):
                raise ValueError(f"joint_fraction must have shape ({n},), got {frac.shape}")
        else:
            ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
            if ids.size and (ids.min() < 0 or ids.max() >= n):
                raise ValueError(f"env_ids out of range [0, {n}): {ids.tolist()}")
            active = np.zeros(n, dtype=bool)
            active[ids] = True
            if frac.shape == (ids.size,):
                full = np.zeros(n, dtype=np.float64)
                full[ids] = frac
                frac = full
            elif frac.shape != (n,):
                raise ValueError(
                    f"joint_fraction must have shape ({ids.size},) or ({n},), got {frac.shape}"
                )

        def _flag(value: Any, name: str) -> np.ndarray:
            if value is None:
                return np.zeros(n, dtype=bool)
            arr = np.asarray(value, dtype=bool).reshape(-1)
            if arr.size == 1:
                return np.full(n, bool(arr[0]), dtype=bool)
            if env_ids is not None and ids.size != n and arr.shape == (ids.size,):
                full = np.zeros(n, dtype=bool)
                full[ids] = arr
                return full
            if arr.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
            return arr

        flags = {
            "ee_at_handle": _flag(ee_at_handle, "ee_at_handle"),
            "grasp_acquired": _flag(grasp_acquired, "grasp_acquired"),
            "unlatched": _flag(unlatched, "unlatched"),
        }
        if not active.any():
            return {}

        # Monotonic forward stage transitions, matching StageMachine.stage_index semantics.
        transitions: dict[str, int] = {}
        for next_idx in range(1, len(self.stage_names)):
            cond_name = self.machine.stages[next_idx].entry_condition_name
            mask = (
                active
                & (self.stage_idx == next_idx - 1)
                & self._condition_mask(cond_name, n, frac, flags)
            )
            count = int(mask.sum())
            if count:
                self.stage_idx[mask] = next_idx
                key = f"{self.stage_names[next_idx - 1]}->{self.stage_names[next_idx]}"
                transitions[key] = count
                self.stage_transition_counts[key] = (
                    self.stage_transition_counts.get(key, 0) + count
                )
        np.maximum(self.max_stage_idx, self.stage_idx, out=self.max_stage_idx)

        # Per-env episode bookkeeping only on the active rows.
        cur_max_fraction = np.where(active, np.maximum(self.max_fraction, frac), self.max_fraction)
        self.max_fraction[:] = cur_max_fraction

        newly_seen = active & ~self.seen_start
        if newly_seen.any():
            self.start_ok[newly_seen] = frac[newly_seen] < self.open_threshold
            self.seen_start[newly_seen] = True
        above = active & (frac >= self.open_threshold - 1e-12) & self.start_ok
        new_held = np.where(above, self.held_steps + 1, 0)
        self.held_steps = np.where(active, new_held, self.held_steps)
        held_s = np.maximum(self.held_steps - 1, 0) * self.control_dt
        self.max_held_s = np.where(active, np.maximum(self.max_held_s, held_s), self.max_held_s)
        self.success_33 |= active & (self.held_steps >= self.hold_steps_needed)
        self.reached_75 |= active & (self.max_fraction >= self.secondary_threshold - 1e-12)
        self.episode_steps = np.where(active, self.episode_steps + 1, self.episode_steps)
        return transitions

    def end_episodes(self, env_ids: Sequence[int] | np.ndarray) -> dict[str, Any]:
        """Accumulate and reset finished episodes (env_ids with no episode steps are ignored)."""
        ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= self.num_envs):
            raise ValueError(f"env_ids out of range [0, {self.num_envs}): {ids.tolist()}")
        finished = 0
        for idx in ids.tolist():
            if self.episode_steps[idx] <= 0:
                continue
            finished += 1
            self.episodes += 1
            if self.success_33[idx]:
                self.successes_33 += 1
            if self.reached_75[idx]:
                self.reached_75_episodes += 1
            for stage_i, name in enumerate(self.stage_names):
                if self.max_stage_idx[idx] >= stage_i:
                    self.stage_reach_episodes[name] += 1
            max_frac = float(self.max_fraction[idx])
            max_held = float(self.max_held_s[idx])
            self.max_fraction_sum += max_frac
            self.max_held_s_sum += max_held
            self._episode_max_fraction.append(max_frac)
            self._episode_max_held_s.append(max_held)
            self.stage_idx[idx] = 0
            self.max_stage_idx[idx] = 0
            self.max_fraction[idx] = 0.0
            self.held_steps[idx] = 0
            self.max_held_s[idx] = 0.0
            self.episode_steps[idx] = 0
            self.seen_start[idx] = False
            self.start_ok[idx] = False
            self.success_33[idx] = False
            self.reached_75[idx] = False
        return {"episodes_finished": finished}

    def snapshot(self) -> dict[str, Any]:
        """Metrics summary (rates are None until at least one episode finished)."""
        done = self.episodes

        def rate(count: int) -> float | None:
            return None if done == 0 else float(count) / float(done)

        return {
            "episodes_completed": int(done),
            "successes_33": int(self.successes_33),
            "success_rate_33": rate(self.successes_33),
            "reached_75_episodes": int(self.reached_75_episodes),
            "success_rate_75": rate(self.reached_75_episodes),
            "per_stage_reach_rate": {
                name: rate(self.stage_reach_episodes[name]) for name in self.stage_names
            },
            "per_stage_reach_episodes": {
                name: int(self.stage_reach_episodes[name]) for name in self.stage_names
            },
            "stage_transition_counts": dict(self.stage_transition_counts),
            "mean_max_joint_fraction": None if done == 0 else self.max_fraction_sum / done,
            "mean_max_held_s": None if done == 0 else self.max_held_s_sum / done,
            "max_held_s": max(self._episode_max_held_s) if self._episode_max_held_s else None,
            "open_threshold": self.open_threshold,
            "secondary_open_threshold": self.secondary_threshold,
            "hold_time_s": self.hold_time_s,
            "control_dt": self.control_dt,
            "hold_steps_needed": int(self.hold_steps_needed),
        }


def build_metrics_payload(
    *,
    status: str,
    task: str,
    iteration: int,
    total_iterations: int,
    wall_clock_s: float,
    iterations_per_sec: float | None,
    tracker_snapshot: Mapping[str, Any],
    buffer_stage_counts: Mapping[str, int],
    default_reset_count: int,
    resets_total: int,
    reward_weights_ready: bool,
    leg_models: str | None,
    checkpoint_dir: str | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the per-epoch result JSON (all counts reset per epoch by the caller)."""
    resets = int(resets_total)
    payload: dict[str, Any] = {
        "schema": "cerberus.articulated_open_teacher.metrics/1",
        "status": status,
        "label": "NOT RUN" if status == "DRY_RUN" else status,
        "task": str(task),
        "iteration": int(iteration),
        "total_iterations": int(total_iterations),
        "wall_clock_s": float(wall_clock_s),
        "iterations_per_sec": None if iterations_per_sec is None else float(iterations_per_sec),
        "teacher_reward_weights_ready": bool(reward_weights_ready),
        "frozen_leg_models": None if leg_models is None else str(leg_models),
        "checkpoint_dir": checkpoint_dir,
        "stage_resets": {
            "resets_total": resets,
            "default_reset_count": int(default_reset_count),
            "default_reset_fraction": None if resets == 0 else float(default_reset_count) / resets,
            "buffer_stage_counts": {str(k): int(v) for k, v in buffer_stage_counts.items()},
        },
        **dict(tracker_snapshot),
    }
    if extra:
        payload.update(dict(extra))
    return payload


__all__ = ["TeacherMetricsTracker", "build_metrics_payload"]
