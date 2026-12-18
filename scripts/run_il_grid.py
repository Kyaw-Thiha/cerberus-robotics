#!/usr/bin/env python3
"""Box D pick_place IL grid driver: (bc, act, diffusion_policy) x (25, 50, 100, 200 demos).

For every planned cell:
1. creates/reuses a subset of the first N demos of the converted LeRobot dataset;
2. builds the training command through policy/manipulation/algorithms (no homemade training loop);
3. trains unless the checkpoint already exists (resumable);
4. evaluates closed-loop through policy/manipulation/eval/harness.py with the kitchen env runner
   policy/manipulation/eval/sim_runner.py (lazy imports; measured closed-loop on Box D);
5. writes one JSON per cell (harness filename, resumable) and uploads nothing (the coordinator does).

Budget planning is pure and unit-tested with a fake cell-cost model: `--budget-hours` + `--drop-order`
apply the default handoff order (drop the 200-demo column, then BC, only then reduce eval episodes in steps
down to the 20-episode floor). Heavy imports (pyarrow/subprocess inside training) stay lazy.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.algorithms.base import get_algorithm
from policy.manipulation.datasets.schema import (
    ManifestError,
    load_manifest,
    load_manifest_for_dataset,
)
from policy.manipulation.eval import harness
from policy.manipulation.eval.sim_runner import sim_runner

DEFAULT_CONFIG = "configs/pick_place_il_grid.yaml"


# ---------------------------------------------------------------------------------------------------------
# Config + pure planner
# ---------------------------------------------------------------------------------------------------------
def load_grid_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with Path(path).open() as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{path} must contain a YAML mapping")
    validate_grid_config(cfg)
    return dict(cfg)


def validate_grid_config(cfg: Mapping[str, Any]) -> None:
    algorithms = cfg.get("algorithms")
    if not isinstance(algorithms, list) or not algorithms or any(not isinstance(a, str) or not a for a in algorithms):
        raise ValueError(f"algorithms must be a non-empty list of names, got {algorithms!r}")
    demos = cfg.get("demos")
    if (
        isinstance(demos, (str, bytes))
        or not isinstance(demos, list)
        or not demos
        or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in demos)
    ):
        raise ValueError(f"demos must be a non-empty list of positive ints, got {demos!r}")
    ev = cfg.get("eval")
    if not isinstance(ev, Mapping):
        raise ValueError("grid config is missing the 'eval' mapping")
    min_eps = int(ev.get("min_episodes", 0))
    if min_eps < 20:
        raise ValueError("eval.min_episodes must be >= 20")
    if int(ev.get("episodes", 0)) < min_eps:
        raise ValueError("eval.episodes must be >= eval.min_episodes")
    if int(ev.get("parallel_envs", 0)) < 8:
        raise ValueError("eval.parallel_envs must be >= 8")
    if not isinstance(cfg.get("drop_order"), list) or not cfg["drop_order"]:
        raise ValueError("drop_order must be a non-empty list")
    parse_drop_order(cfg["drop_order"])
    if not isinstance(cfg.get("cost_model"), Mapping):
        raise ValueError("grid config is missing the 'cost_model' mapping")
    if not isinstance(cfg.get("checkpoints"), Mapping):
        raise ValueError("grid config is missing the 'checkpoints' mapping")
    train_overrides = cfg.get("train_overrides")
    if train_overrides is not None and not isinstance(train_overrides, Mapping):
        raise ValueError("grid config 'train_overrides' must be a mapping")


def parse_drop_order(spec: str | Sequence[Any]) -> list[dict[str, Any]]:
    """Parse drop-order rules from a comma string or YAML list; validate kinds/values."""
    tokens: list[str] = []
    if isinstance(spec, str):
        tokens = [t.strip() for t in spec.split(",") if t.strip()]
    elif isinstance(spec, Sequence) and not isinstance(spec, (bytes, bytearray)):
        for item in spec:
            if isinstance(item, str):
                tokens.extend(t.strip() for t in item.split(",") if t.strip())
            elif isinstance(item, Mapping) and len(item) == 1:
                key, value = next(iter(item.items()))
                tokens.append(f"{key}:{value}")
            else:
                raise ValueError(f"invalid drop_order entry {item!r}")
    else:
        raise ValueError("drop_order must be a string or a list of rules")
    rules: list[dict[str, Any]] = []
    for token in tokens:
        kind, sep, value = token.partition(":")
        kind = kind.strip()
        value = value.strip()
        if not sep or not kind or not value:
            raise ValueError(f"invalid drop_order rule {token!r}; expected kind:value")
        if kind == "demo_count":
            try:
                num = int(value)
            except ValueError as exc:
                raise ValueError(f"demo_count drop rule needs an int, got {value!r}") from exc
            if num < 1:
                raise ValueError("demo_count drop rule must be >= 1")
            rules.append({"kind": "demo_count", "value": num})
        elif kind == "algorithm":
            rules.append({"kind": "algorithm", "value": value})
        elif kind == "eval_episodes":
            if value not in ("reduce", "min"):
                raise ValueError(f"eval_episodes drop rule must be 'reduce' or 'min', got {value!r}")
            rules.append({"kind": "eval_episodes", "value": value})
        else:
            raise ValueError(f"unknown drop_order kind {kind!r}; expected demo_count|algorithm|eval_episodes")
    return rules


def default_cell_cost(
    cfg: Mapping[str, Any],
    algorithm: str,
    n_demos: int,
    n_eval_episodes: int,
) -> float:
    """INFERRED cost model from config: train base + per-demo + eval episodes (hours)."""
    cm = cfg["cost_model"]
    base = float(cm.get("train_hours_base", {}).get(algorithm, 0.0))
    per_demo = float(cm.get("train_hours_per_demo", {}).get(algorithm, 0.0))
    per_eval = float(cm.get("eval_hours_per_episode", {}).get(algorithm, 0.0))
    return base + per_demo * int(n_demos) + per_eval * int(n_eval_episodes)


def _cell_dict(algorithm: str, n_demos: int, n_eval_episodes: int, cost: float) -> dict[str, Any]:
    return {
        "algorithm": algorithm,
        "n_demos": int(n_demos),
        "n_eval_episodes": int(n_eval_episodes),
        "estimated_hours": round(float(cost), 6),
    }


def plan_cells(
    algorithms: Sequence[str],
    demo_counts: Sequence[int],
    eval_episodes: int,
    *,
    cfg: Mapping[str, Any] | None = None,
    budget_hours: float | None = None,
    drop_order: str | Sequence[Any] | None = None,
    cost_fn: Callable[[str, int, int], float] | None = None,
    min_eval_episodes: int | None = None,
    eval_step: int | None = None,
) -> dict[str, Any]:
    """Pure deterministic planner for the IL grid with budget-driven drop order.

    Drop rules are applied in order only while the estimated total exceeds ``budget_hours``:
    ``demo_count:N`` removes the N-demo column, ``algorithm:NAME`` removes an algorithm,
    ``eval_episodes:reduce`` lowers eval episodes in steps down to ``min_eval_episodes`` (>= 20) and
    never below it. If all rules are exhausted and the budget is still exceeded, remaining cells are
    kept in (n_demos, algorithm) ascending order until the budget would be exceeded; the rest are
    dropped with reason ``budget_exhausted``.
    """
    if cfg is None:
        cfg = load_grid_config()
    min_eps = int(cfg["eval"]["min_episodes"] if min_eval_episodes is None else min_eval_episodes)
    if min_eps < 20:
        raise ValueError("min_eval_episodes must be >= 20")
    if isinstance(eval_episodes, bool) or not isinstance(eval_episodes, int) or eval_episodes < min_eps:
        raise ValueError(f"eval_episodes must be an int >= {min_eps}, got {eval_episodes!r}")
    step = int(cfg.get("eval_episodes_step", 5) if eval_step is None else eval_step)
    if step < 1:
        raise ValueError(f"eval_episodes_step must be >= 1, got {step!r}")
    algorithms = sorted({str(a) for a in algorithms})
    demo_list = sorted({int(d) for d in demo_counts})
    if not algorithms or not demo_list:
        raise ValueError("algorithms and demo_counts must be non-empty")
    if any(d < 1 for d in demo_list):
        raise ValueError(f"demo_counts must be positive, got {demo_list!r}")
    if cost_fn is None:
        def cost_fn(a: str, d: int, e: int) -> float:
            return default_cell_cost(cfg, a, d, e)
    rules = parse_drop_order(drop_order if drop_order is not None else cfg["drop_order"])

    current_eval = int(eval_episodes)
    cells = [
        _cell_dict(a, d, current_eval, cost_fn(a, d, current_eval))
        for a in algorithms
        for d in demo_list
    ]
    dropped: list[dict[str, Any]] = []
    adjustments: list[dict[str, Any]] = []

    def total(items: Sequence[Mapping[str, Any]]) -> float:
        return float(sum(float(item["estimated_hours"]) for item in items))

    if budget_hours is not None:
        if not math.isfinite(float(budget_hours)) or float(budget_hours) <= 0:
            raise ValueError(f"budget_hours must be > 0, got {budget_hours!r}")
        budget = float(budget_hours)
        for rule in rules:
            if total(cells) <= budget:
                break
            kind, value = rule["kind"], rule["value"]
            if kind == "demo_count":
                kept, removed = [], []
                for cell in cells:
                    (removed if cell["n_demos"] == value else kept).append(cell)
                if removed:
                    for cell in removed:
                        dropped.append({**cell, "reason": f"drop_order:demo_count={value}"})
                    cells = kept
            elif kind == "algorithm":
                kept, removed = [], []
                for cell in cells:
                    (removed if cell["algorithm"] == value else kept).append(cell)
                if removed:
                    for cell in removed:
                        dropped.append({**cell, "reason": f"drop_order:algorithm={value}"})
                    cells = kept
            elif kind == "eval_episodes":
                while total(cells) > budget and current_eval > min_eps:
                    new_eval = max(min_eps, current_eval - step) if value == "reduce" else min_eps
                    if new_eval == current_eval:
                        break
                    changes = []
                    for cell in cells:
                        old_hours = cell["estimated_hours"]
                        new_hours = cost_fn(cell["algorithm"], cell["n_demos"], new_eval)
                        changes.append(
                            {
                                "algorithm": cell["algorithm"],
                                "n_demos": cell["n_demos"],
                                "old_eval_episodes": current_eval,
                                "new_eval_episodes": new_eval,
                                "hours_delta": round(new_hours - old_hours, 6),
                            }
                        )
                        cell["n_eval_episodes"] = new_eval
                        cell["estimated_hours"] = round(float(new_hours), 6)
                    adjustments.append({"rule": "eval_episodes", "changes": changes})
                    current_eval = new_eval
                    if value == "min":
                        break
            else:  # pragma: no cover - parse_drop_order already validates
                raise ValueError(f"unknown drop rule {rule!r}")

        if total(cells) > budget:
            # All drop rules exhausted: keep cells in (n_demos, algorithm) ascending order while they fit.
            ordered = sorted(cells, key=lambda c: (c["n_demos"], c["algorithm"]))
            kept_fit: list[dict[str, Any]] = []
            used = 0.0
            for cell in ordered:
                cost = float(cell["estimated_hours"])
                if used + cost <= budget + 1e-12:
                    kept_fit.append(cell)
                    used += cost
                else:
                    dropped.append({**cell, "reason": "budget_exhausted"})
            cells = sorted(kept_fit, key=lambda c: (c["algorithm"], c["n_demos"]))

    planned_hours = round(total(cells), 6)
    return {
        "budget_hours": None if budget_hours is None else float(budget_hours),
        "planned_hours": planned_hours,
        "planned_cells": len(cells),
        "eval_episodes": current_eval,
        "min_eval_episodes": min_eps,
        "drop_order": rules,
        "cells": cells,
        "dropped": dropped,
        "adjustments": adjustments,
        "within_budget": True if budget_hours is None else planned_hours <= float(budget_hours) + 1e-12,
    }


# ---------------------------------------------------------------------------------------------------------
# LeRobot subset of the first N demos (pure plan + lazy pyarrow writer)
# ---------------------------------------------------------------------------------------------------------
def subset_plan(
    info: Mapping[str, Any],
    episode_rows: Sequence[Mapping[str, Any]],
    n_demos: int,
) -> dict[str, Any]:
    """Pure plan for slicing the first N episodes of a LeRobot v3 dataset metadata table."""
    if isinstance(n_demos, bool) or not isinstance(n_demos, int) or n_demos < 1:
        raise ValueError(f"n_demos must be a positive int, got {n_demos!r}")
    total = info.get("total_episodes")
    if isinstance(total, bool) or not isinstance(total, int) or total < n_demos:
        raise ValueError(f"dataset has total_episodes={total!r}; cannot take first {n_demos}")
    selected = []
    lengths = []
    for row in episode_rows:
        idx = row.get("episode_index")
        length = row.get("length")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ValueError(f"episode row has invalid episode_index {idx!r}")
        if not isinstance(length, bool) and isinstance(length, int) and length >= 0:
            lengths.append((idx, length))
        if idx < n_demos:
            selected.append(dict(row))
    selected_idx = sorted(int(r["episode_index"]) for r in selected)
    if selected_idx != list(range(n_demos)):
        raise ValueError(
            f"episode metadata does not contain first {n_demos} episode indices 0..{n_demos - 1}; got {selected_idx}"
        )
    length_map = dict(lengths)
    missing_lengths = [i for i in range(n_demos) if i not in length_map]
    if missing_lengths:
        raise ValueError(f"episode metadata lacks 'length' for episode indices {missing_lengths}")
    total_frames = int(sum(length_map[i] for i in range(n_demos)))
    new_info = dict(info)
    new_info["total_episodes"] = n_demos
    new_info["total_frames"] = total_frames
    new_info["splits"] = {"train": f"0:{n_demos}"}
    selected_sorted = sorted(selected, key=lambda r: int(r["episode_index"]))
    return {
        "n_demos": n_demos,
        "episode_indices": selected_idx,
        "episodes": selected_sorted,
        "total_frames": total_frames,
        "info": new_info,
    }


def _feature_stats(array: np.ndarray) -> dict[str, Any]:
    a = np.asarray(array, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    stats: dict[str, Any] = {
        "min": a.min(axis=0),
        "max": a.max(axis=0),
        "mean": a.mean(axis=0),
        "std": a.std(axis=0),
        "count": np.array([a.shape[0]], dtype=np.float64),
    }
    for q in (0.01, 0.10, 0.50, 0.90, 0.99):
        stats[f"q{round(q * 100):02d}"] = np.quantile(a, q, axis=0)
    return stats


def _numeric_column(values: Any) -> np.ndarray | None:
    """Convert a parquet column to float64 numpy; return None for non-numeric columns."""
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return None


def write_lerobot_subset(
    source_dir: str | Path,
    n_demos: int,
    dest_dir: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Write a LeRobot v3 subset of the first ``n_demos`` episodes (pyarrow imported lazily).

    Handles the layout written by docs/arena_spike/q4/post/hdf5_to_lerobot.py: meta/info.json,
    meta/tasks.parquet, meta/stats.json, meta/episodes/chunk-000/file-000.parquet,
    data/chunk-000/file-000.parquet. UNTESTED on CPU (pyarrow absent here; NOT RUN).
    """
    src = Path(source_dir)
    dest = Path(dest_dir)
    if (dest / "meta" / "info.json").is_file() and not force:
        existing = json.loads((dest / "meta" / "info.json").read_text())
        if int(existing.get("total_episodes", 0)) == int(n_demos):
            return {"root": str(dest), "episodes": int(n_demos), "reused": True}
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to slice a LeRobot dataset on the box; it is absent in the CPU env (NOT RUN)"
        ) from exc
    info = json.loads((src / "meta" / "info.json").read_text())
    ep_files = sorted(src.glob("meta/episodes/chunk-*/file-*.parquet"))
    data_files = sorted(src.glob("data/chunk-*/file-*.parquet"))
    if not ep_files or not data_files:
        raise ValueError(f"{src} is not a LeRobot v3 layout (missing data or meta/episodes parquet)")
    ep_tables = [pq.read_table(p) for p in ep_files]
    ep_table = pa.concat_tables(ep_tables)
    episode_rows = ep_table.to_pylist()
    plan = subset_plan(info, episode_rows, n_demos)
    selected_table = ep_table.filter(pc.less(ep_table["episode_index"], n_demos))
    # Recompute cumulative dataset indices for the subset.
    lengths = selected_table["length"].to_pylist()
    offsets = np.cumsum([0, *lengths])[:-1].tolist()
    ends = np.cumsum(lengths).tolist()
    selected_table = selected_table.set_column(
        selected_table.schema.get_field_index("dataset_from_index"),
        "dataset_from_index",
        pa.array(offsets, type=pa.int64()),
    ).set_column(
        selected_table.schema.get_field_index("dataset_to_index"),
        "dataset_to_index",
        pa.array(ends, type=pa.int64()),
    )
    data_tables = [pq.read_table(p) for p in data_files]
    data_table = pa.concat_tables(data_tables)
    data_table = data_table.filter(pc.less(data_table["episode_index"], n_demos))
    if data_table.num_rows != plan["total_frames"]:
        raise ValueError(
            f"selected data rows {data_table.num_rows} != planned total_frames {plan['total_frames']}"
        )
    # contiguous global index 0..M-1
    data_table = data_table.set_column(
        data_table.schema.get_field_index("index"), "index", pa.array(range(data_table.num_rows), type=pa.int64())
    )
    (dest / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (dest / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(data_table, dest / "data" / "chunk-000" / "file-000.parquet", compression="snappy")
    pq.write_table(
        selected_table, dest / "meta" / "episodes" / "chunk-000" / "file-000.parquet", compression="snappy"
    )
    tasks_src = src / "meta" / "tasks.parquet"
    if tasks_src.is_file():
        import shutil

        shutil.copyfile(tasks_src, dest / "meta" / "tasks.parquet")
    # Recompute global stats from the selected rows.
    stats: dict[str, Any] = {}
    for name in data_table.column_names:
        arr = _numeric_column(data_table[name].to_pylist())
        if arr is None or arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr[:, None]
        for stat_name, stat_value in _feature_stats(arr).items():
            stats[f"{name}/{stat_name}"] = np.asarray(stat_value).tolist()
    (dest / "meta" / "info.json").write_text(json.dumps(plan["info"], indent=4) + "\n")
    (dest / "meta" / "stats.json").write_text(json.dumps(stats, indent=4) + "\n")
    return {
        "root": str(dest),
        "episodes": n_demos,
        "frames": plan["total_frames"],
        "reused": False,
    }


# ---------------------------------------------------------------------------------------------------------
# Cell execution (train command via algorithms + eval via harness/sim_runner)
# ---------------------------------------------------------------------------------------------------------
def _resolve_manifest(cfg: Mapping[str, Any], converted_dir: Path):
    manifest_path = cfg.get("manifest_path")
    if manifest_path:
        p = Path(manifest_path)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        if p.is_file():
            return load_manifest(p)
    try:
        return load_manifest_for_dataset(converted_dir)
    except ManifestError as exc:
        raise ManifestError(
            f"no dataset manifest beside converted dataset {converted_dir} and manifest_path {manifest_path!r}"
        ) from exc


def resolve_checkpoint_path(train_out: Path, checkpoint_rel: str | Path) -> Path:
    """Resolve a configured checkpoint path relative to ``train_out``.

    A relative path may be an exact path or a glob (e.g. ``**/model_epoch_200.pth``) for trainers
    whose run directory has a timestamp. Glob matches are sorted; the most recently modified match wins.
    """
    rel = str(checkpoint_rel)
    candidate = train_out / rel
    if not any(ch in rel for ch in "*?["):
        return candidate
    matches = [p for p in train_out.glob(rel) if p.exists()]
    if not matches:
        return candidate
    return max(matches, key=lambda p: (p.stat().st_mtime_ns, str(p)))


def make_grid_runner(
    cfg: Mapping[str, Any],
    *,
    work_dir: str | Path,
    converted_dataset_dir: str | Path,
    manifest: Any = None,
    run_command: Callable[[list[str]], Any] | None = None,
    eval_runner: Callable[[dict[str, Any]], Mapping[str, Any] | None] | None = None,
    subset_writer: Callable[[Path, int, Path], Mapping[str, Any]] | None = None,
) -> Callable[[dict[str, Any]], Mapping[str, Any] | None]:
    """Build the harness runner callable: subset -> train command (via algorithms) -> eval -> result."""
    converted = Path(converted_dataset_dir)
    work = Path(work_dir)
    if manifest is None:
        manifest = _resolve_manifest(cfg, converted)
    manifest_dict = manifest.to_dict() if hasattr(manifest, "to_dict") else dict(manifest)
    cmd_runner = run_command or (lambda argv: subprocess.run(argv, check=True))
    eval_fn = eval_runner or (lambda cell: sim_runner(cell, config=cfg))
    writer = subset_writer or (
        lambda src, n, dest: write_lerobot_subset(src, n, dest)
    )
    checkpoints = dict(cfg.get("checkpoints", {}))
    train_overrides = cfg.get("train_overrides", {}) or {}

    def runner(cell: dict[str, Any]) -> Mapping[str, Any] | None:
        algorithm = str(cell["algorithm"])
        n_demos = int(cell["n_demos"])
        subset_dir = work / "datasets" / f"{cfg['data_source']}_n{n_demos}"
        if not (subset_dir / "meta" / "info.json").is_file():
            subset_dir.parent.mkdir(parents=True, exist_ok=True)
            writer(converted, n_demos, subset_dir)
        train_out = work / "train" / algorithm / f"n{n_demos}"
        checkpoint_rel = checkpoints.get(algorithm)
        if not checkpoint_rel:
            raise ValueError(f"no checkpoint path configured for algorithm {algorithm!r}")
        checkpoint_path = resolve_checkpoint_path(train_out, checkpoint_rel)
        overrides = dict(train_overrides.get(algorithm, {}) or {})
        algo_cfg: dict[str, Any] = {"manifest": manifest_dict}
        algo_cfg.update(overrides)
        algo = get_algorithm(algorithm)
        argv = algo.build_train_command(subset_dir, train_out, algo_cfg)
        if not checkpoint_path.exists():
            # Do not pre-create train_out: lerobot-train (0.4.1-3 / 0.7.x) raises FileExistsError
            # when output_dir already exists and resume is false. Trainers create their own dirs.
            cmd_runner(argv)
            checkpoint_path = resolve_checkpoint_path(train_out, checkpoint_rel)
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"{algorithm} training finished but checkpoint {train_out / str(checkpoint_rel)} was not found"
                )
        eval_cell = dict(cell)
        eval_cell["checkpoint_path"] = str(checkpoint_path)
        eval_cell["subset_dataset_dir"] = str(subset_dir)
        eval_cell["train_command"] = argv
        return eval_fn(eval_cell)

    return runner


def execute_plan(
    cfg: Mapping[str, Any],
    plan: Mapping[str, Any],
    *,
    work_dir: str | Path,
    results_dir: str | Path,
    converted_dataset_dir: str | Path,
    runner: Callable[[dict[str, Any]], Mapping[str, Any] | None] | None = None,
    manifest: Any = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute planned cells through the harness (resumable one JSON per cell); writes plan.json."""
    work = Path(work_dir)
    results = Path(results_dir)
    results.mkdir(parents=True, exist_ok=True)
    grid_runner = runner or make_grid_runner(
        cfg,
        work_dir=work,
        converted_dataset_dir=converted_dataset_dir,
        manifest=manifest,
    )
    config_hash_input = {
        "evals": cfg.get("eval", {}),
        "train_overrides": cfg.get("train_overrides", {}),
    }
    rows: list[dict[str, Any]] = []
    for cell in plan["cells"]:
        row_list = harness.run_grid(
            algorithms=[cell["algorithm"]],
            demo_counts=[cell["n_demos"]],
            eval_episodes=int(cell["n_eval_episodes"]),
            data_source=str(cfg["data_source"]),
            runner=grid_runner,
            results_dir=results,
            config=config_hash_input,
            force=force,
        )
        rows.extend(row_list)
    plan_doc = {
        **plan,
        "work_dir": str(work),
        "results_dir": str(results),
        "converted_dataset_dir": str(converted_dataset_dir),
        "rows": rows,
        "upload": "none (coordinator uploads)",
    }
    (results / "plan.json").write_text(json.dumps(plan_doc, indent=2, sort_keys=True) + "\n")
    return plan_doc


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Merge CLI manifest/eval overrides into the grid config (pure; re-validates)."""
    out = dict(cfg)
    out["eval"] = dict(cfg.get("eval", {}))
    if getattr(args, "manifest_path", None):
        out["manifest_path"] = str(args.manifest_path)
    eval_config = getattr(args, "eval_config", None)
    if eval_config:
        path = Path(eval_config)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        overrides = yaml.safe_load(path.read_text()) or {}
        if not isinstance(overrides, Mapping):
            raise ValueError(f"eval config {path} must contain a mapping")
        ev = overrides.get("eval", overrides)
        if not isinstance(ev, Mapping):
            raise ValueError(f"eval config {path} 'eval' entry must be a mapping")
        out["eval"].update(dict(ev))
    if getattr(args, "plate_center", None) is not None:
        out["eval"]["plate_center"] = [float(v) for v in args.plate_center]
    if getattr(args, "plate_half_extents", None) is not None:
        out["eval"]["plate_half_extents"] = [float(v) for v in args.plate_half_extents]
    if getattr(args, "parallel_envs", None) is not None:
        out["eval"]["parallel_envs"] = int(args.parallel_envs)
    validate_grid_config(out)
    return out


# ---------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--converted-dataset-dir", default=None)
    p.add_argument("--manifest-path", default=None, help="override dataset manifest path")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--eval-config", default=None, help="YAML file merged into cfg['eval'] (plate/task facts)")
    p.add_argument("--plate-center", nargs=3, type=float, default=None, metavar=("X", "Y", "Z"))
    p.add_argument("--plate-half-extents", nargs=2, type=float, default=None, metavar=("HX", "HY"))
    p.add_argument("--parallel-envs", type=int, default=None)
    p.add_argument("--algorithms", nargs="*", default=None)
    p.add_argument("--demo-counts", nargs="*", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--min-eval-episodes", type=int, default=None)
    p.add_argument("--eval-step", type=int, default=None)
    p.add_argument("--budget-hours", type=float, default=None)
    p.add_argument("--drop-order", default=None, help="comma rules, e.g. demo_count:200,algorithm:bc,eval_episodes:reduce")
    p.add_argument("--force", action="store_true", help="re-run cells even if a result JSON exists")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit (no files written)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = _REPO_ROOT / cfg_path
    try:
        cfg = load_grid_config(cfg_path)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        cfg = apply_cli_overrides(cfg, args)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2
    algorithms = args.algorithms if args.algorithms is not None else list(cfg["algorithms"])
    demos = args.demo_counts if args.demo_counts is not None else list(cfg["demos"])
    eval_episodes = int(args.eval_episodes if args.eval_episodes is not None else cfg["eval"]["episodes"])
    min_eval = int(args.min_eval_episodes if args.min_eval_episodes is not None else cfg["eval"]["min_episodes"])
    try:
        plan = plan_cells(
            algorithms,
            demos,
            eval_episodes,
            cfg=cfg,
            budget_hours=args.budget_hours,
            drop_order=args.drop_order,
            min_eval_episodes=min_eval,
            eval_step=args.eval_step,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out_root = Path(args.output_dir) if args.output_dir else (_REPO_ROOT / cfg["output_dir"])
    converted = Path(args.converted_dataset_dir) if args.converted_dataset_dir else (_REPO_ROOT / cfg["converted_dataset_dir"])
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    try:
        doc = execute_plan(
            cfg,
            plan,
            work_dir=out_root,
            results_dir=out_root / "results",
            converted_dataset_dir=converted,
            force=args.force,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(doc['rows'])} cell results to {out_root / 'results'} (upload: none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
