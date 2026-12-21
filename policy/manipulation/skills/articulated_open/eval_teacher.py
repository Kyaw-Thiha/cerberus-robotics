"""Pure helpers for ``scripts/eval_teacher.py``: checkpoint rule, training-curve CSV and eval report/step log.

No torch/isaaclab imports; CPU-testable.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CHECKPOINT_RE = re.compile(r"^model_(\d+)\.pt$")
EPOCH_RE = re.compile(r"^epoch_(\d+)\.json$")
STEP_LOG_FIELDS = (
    "env_id",
    "step",
    "arm_joint_1",
    "arm_joint_2",
    "arm_joint_3",
    "arm_joint_4",
    "arm_joint_5",
    "arm_joint_6",
    "ee_handle_distance",
    "opening_fraction",
    "opening_m",
    "gripper_cmd",
)
FREE_BASE_STEP_LOG_FIELDS = (
    "root_x",
    "root_y",
    "root_z",
    "base_tilt_deg",
    "cmd_base_vx",
    "cmd_base_vy",
    "cmd_base_wz",
    "fallen",
)


def step_log_fieldnames(*, base_free: bool) -> tuple[str, ...]:
    """Per-step CSV columns: free-base diagnostics are appended only for a free base."""
    return STEP_LOG_FIELDS + (FREE_BASE_STEP_LOG_FIELDS if bool(base_free) else ())


def list_checkpoint_iterations(run_dir: str | Path) -> list[int]:
    """Iteration numbers of ``model_<iteration>.pt`` checkpoints in ``run_dir``."""
    root = Path(run_dir)
    if not root.is_dir():
        return []
    out: list[int] = []
    for path in root.iterdir():
        match = CHECKPOINT_RE.match(path.name)
        if match and path.is_file():
            out.append(int(match.group(1)))
    return sorted(out)


def load_epoch_scores(results_dir: str | Path, metric: str = "success_rate_33") -> dict[int, float]:
    """Per-epoch scores from ``results/epoch_<iteration>.json`` (one value per epoch, not cumulative)."""
    root = Path(results_dir)
    out: dict[int, float] = {}
    if not root.is_dir():
        return out
    for path in sorted(root.iterdir()):
        match = EPOCH_RE.match(path.name)
        if not match:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        value = payload.get(metric) if isinstance(payload, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        out[int(match.group(1))] = float(value)
    return dict(sorted(out.items()))


def select_checkpoints(
    epoch_scores: Mapping[int, float],
    checkpoint_iterations: Sequence[int],
    *,
    final_window_frac: float = 0.2,
    score_metric: str = "success_rate_33",
) -> dict[str, Any]:
    """Last checkpoint + best checkpoint in the final window (per-epoch score, never cumulative mean)."""
    if not (0.0 < float(final_window_frac) <= 1.0):
        raise ValueError(f"final_window_frac must be in (0, 1], got {final_window_frac!r}")
    ckpts = sorted({int(i) for i in checkpoint_iterations})
    scores = {int(k): float(v) for k, v in epoch_scores.items()}
    if not ckpts:
        return {
            "rule": "last + best in final window (per-epoch score, never cumulative mean)",
            "score_metric": score_metric,
            "last_iteration": None,
            "best_final_window_iteration": None,
            "final_window": {"frac": float(final_window_frac), "start_iteration": None},
            "best_score": None,
            "last_score": None,
        }
    last_iter = ckpts[-1]
    latest_seen = max([last_iter, *scores.keys()])
    start_iter = latest_seen * (1.0 - float(final_window_frac))
    epoch_iters = sorted(scores)

    def score_at(iteration: int) -> float | None:
        eligible = [e for e in epoch_iters if e <= iteration]
        return None if not eligible else scores[eligible[-1]]

    candidates = [i for i in ckpts if i >= start_iter and score_at(i) is not None]
    if candidates:
        best_iter = max(candidates, key=lambda i: (score_at(i), i))
        best_score = score_at(best_iter)
    else:
        best_iter, best_score = last_iter, score_at(last_iter)
    return {
        "rule": "last + best in final window (per-epoch score, never cumulative mean)",
        "score_metric": score_metric,
        "last_iteration": int(last_iter),
        "best_final_window_iteration": int(best_iter),
        "final_window": {
            "frac": float(final_window_frac),
            "start_iteration": float(start_iter),
        },
        "best_score": best_score,
        "last_score": score_at(last_iter),
    }


def is_training_curve_tag(tag: str) -> bool:
    """Scalar tags exported to the training-curve CSV."""
    if tag.startswith(("Episode_Termination/", "Episode_Reward/")):
        return True
    return any(
        needle in tag.lower()
        for needle in ("episode_length", "mean_std", "action_std")
    )


def training_curve_rows(
    scalars: Mapping[str, Sequence[tuple[int, float]]], *, every: int = 10
) -> tuple[list[str], list[dict[str, Any]]]:
    """Rows sampled every ``every`` iterations for the selected scalar tags (last value <= step)."""
    if int(every) <= 0:
        raise ValueError(f"every must be > 0, got {every!r}")
    tags = sorted(tag for tag in scalars if is_training_curve_tag(tag))
    series = {
        tag: sorted((int(s), float(v)) for s, v in scalars[tag])
        for tag in tags
        if scalars[tag]
    }
    tags = sorted(series)
    if not tags:
        return ["iteration"], []
    steps = sorted({s for tag in tags for s, _ in series[tag] if s % int(every) == 0})
    fieldnames = ["iteration", *tags]
    rows: list[dict[str, Any]] = []
    for step in steps:
        row: dict[str, Any] = {"iteration": step}
        for tag in tags:
            values = [v for s, v in series[tag] if s <= step]
            if values:
                row[tag] = values[-1]
        rows.append(row)
    return fieldnames, rows


def write_training_curves_csv(
    scalars: Mapping[str, Sequence[tuple[int, float]]],
    out_path: str | Path,
    *,
    every: int = 10,
) -> Path:
    """Write the training-curve CSV sampled every ``every`` iterations."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames, rows = training_curve_rows(scalars, every=every)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out


def write_step_log_csv(
    rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    *,
    base_free: bool = False,
) -> Path:
    """Write the per-step log for the 3 logged episodes; free base appends base diagnostics."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(step_log_fieldnames(base_free=base_free)), extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out


def build_eval_report(
    *,
    mode: str,
    checkpoint: str,
    tracker_snapshot: Mapping[str, Any],
    num_envs: int,
    steps: int,
    seed: int,
    initial_opening_fraction: float,
    mean_opened_fraction: float,
    mean_episode_max_fraction: float,
    ee_at_handle_step_fraction: float,
    final_ee_handle_distance: float,
    per_term_reward_means: Mapping[str, float],
    recipe_label: str = "",
    closed_start_atol: float = 1e-6,
) -> dict[str, Any]:
    """Assemble the deterministic/stochastic eval report requested by CARD_drawer item 6."""
    if mode not in ("deterministic", "stochastic"):
        raise ValueError(f"mode must be 'deterministic' or 'stochastic', got {mode!r}")
    snap = dict(tracker_snapshot)
    return {
        "schema": "cerberus.articulated_open_teacher.eval_teacher/1",
        "status": "MEASURED_EVAL",
        "mode": mode,
        "deterministic": mode == "deterministic",
        "policy_stochastic": mode == "stochastic",
        "checkpoint": str(checkpoint),
        "num_envs": int(num_envs),
        "steps": int(steps),
        "seed": int(seed),
        "recipe_label": str(recipe_label),
        "initial_opening_fraction": float(initial_opening_fraction),
        "closed_drawer_start": bool(abs(float(initial_opening_fraction)) <= float(closed_start_atol)),
        "predicate_33": {
            "reached_and_held_1s": snap.get("successes_33"),
            "episodes_completed": snap.get("episodes_completed"),
            "successes_33": snap.get("successes_33"),
            "success_rate_33": snap.get("success_rate_33"),
            "reached_75_episodes": snap.get("reached_75_episodes"),
            "success_rate_75": snap.get("success_rate_75"),
            "open_threshold": snap.get("open_threshold"),
            "hold_time_s": snap.get("hold_time_s"),
            "per_stage_reach_rate": snap.get("per_stage_reach_rate"),
        },
        "mean_opened_fraction": float(mean_opened_fraction),
        "mean_episode_max_fraction": float(mean_episode_max_fraction),
        "ee_at_handle_step_fraction": float(ee_at_handle_step_fraction),
        "final_ee_handle_distance": float(final_ee_handle_distance),
        "per_term_reward_means": {
            str(k): float(v) for k, v in sorted(per_term_reward_means.items())
        },
    }


__all__ = [
    "CHECKPOINT_RE",
    "EPOCH_RE",
    "FREE_BASE_STEP_LOG_FIELDS",
    "STEP_LOG_FIELDS",
    "build_eval_report",
    "is_training_curve_tag",
    "list_checkpoint_iterations",
    "load_epoch_scores",
    "select_checkpoints",
    "step_log_fieldnames",
    "training_curve_rows",
    "write_step_log_csv",
    "write_training_curves_csv",
]
