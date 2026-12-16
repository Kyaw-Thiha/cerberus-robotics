#!/usr/bin/env python3
"""Pure comparison/sanity checks for the Box A JEPLO reproduction training log.

Reads scalar training curves from a JSON/CSV summary or a TensorBoard events file (tensorboard imported
lazily, only for ``events.out.tfevents*``), compares them with a Phase 0 reference at the same iteration,
and applies the fallback learning-curve sanity rule: reward and episode length rising, tracking error
falling (or its tracking reward rising), and no NaNs.

CPU-only; no simulator/torch imports. Example::

    python scripts/box_a/repro_compare.py --current output_curve.json --reference reference_curve.json \\
        --iteration 50 --out outputs/s18_status/box_a/step3_repro_compare.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REWARD_KEYS = ("Train/mean_teacher_reward", "Train/mean_reward", "Train/mean_student_reward")
EPISODE_KEYS = (
    "Train/mean_teacher_episode_length",
    "Train/mean_episode_length",
    "Train/mean_student_episode_length",
)
TRACKING_ERROR_KEYS = (
    "tracking_error",
    "Train/tracking_error",
    "velocity_tracking_error",
    "eval/velocity_tracking_error",
)
TRACKING_REWARD_KEY_MARKERS = ("track_lin_vel_xy_exp",)
ITERATION_KEYS = ("iteration", "iterations", "iter", "step", "global_step", "Step")


class CurveFormatError(ValueError):
    """Raised when a training log cannot be normalized into iterations + metric series."""


def _as_float(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _normalize_columns(columns: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    keys = list(columns)
    iter_key = next((k for k in ITERATION_KEYS if k in columns), None)
    if iter_key is None:
        raise CurveFormatError(f"no iteration column among {ITERATION_KEYS} in {keys}")
    iterations = [_as_float(v) for v in columns[iter_key]]
    metrics: dict[str, list[float]] = {}
    for key in keys:
        if key == iter_key:
            continue
        values = [_as_float(v) for v in columns[key]]
        if len(values) != len(iterations):
            raise CurveFormatError(f"metric {key!r} has {len(values)} rows, iterations has {len(iterations)}")
        metrics[str(key)] = values
    return {"iterations": iterations, "metrics": metrics}


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, Mapping):
        if "iterations" in data and "metrics" in data and isinstance(data["metrics"], Mapping):
            iterations = [_as_float(v) for v in data["iterations"]]
            metrics = {
                str(k): [_as_float(v) for v in vals] for k, vals in data["metrics"].items()
            }
            for key, values in metrics.items():
                if len(values) != len(iterations):
                    raise CurveFormatError(f"metric {key!r} length {len(values)} != iterations {len(iterations)}")
            return {"iterations": iterations, "metrics": metrics}
        if all(isinstance(v, Sequence) and not isinstance(v, (str, bytes)) for v in data.values()):
            if any(k in data for k in ITERATION_KEYS):
                return _normalize_columns(data)
            n = len(next(iter(data.values()))) if data else 0
            if all(len(v) == n for v in data.values()):
                return {
                    "iterations": [float(i) for i in range(n)],
                    "metrics": {str(k): [_as_float(v) for v in vals] for k, vals in data.items()},
                }
    if isinstance(data, list) and data and isinstance(data[0], Mapping):
        columns: dict[str, list[Any]] = {}
        for row in data:
            if not isinstance(row, Mapping):
                raise CurveFormatError("JSON record list must contain only mappings")
            for key, value in row.items():
                columns.setdefault(str(key), []).append(value)
        return _normalize_columns(columns)
    raise CurveFormatError(f"{path}: unsupported JSON curve structure")


def _load_csv(path: Path) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise CurveFormatError(f"{path}: empty CSV")
        columns: dict[str, list[Any]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in reader.fieldnames:
                columns[name].append(row.get(name))
    return _normalize_columns(columns)


def _load_tfevents(path: Path, tags: Sequence[str] | None = None) -> dict[str, Any]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except ImportError as exc:  # pragma: no cover - optional tensorboard dependency
        raise CurveFormatError(
            "reading tfevents needs the optional tensorboard package; export JSON/CSV instead"
        ) from exc
    accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0})
    accumulator.Reload()
    available = list(accumulator.Tags().get("scalars", []))
    if tags is None:
        # rsl-rl 5.5.1 also writes ``<tag>/time`` scalars whose x-axis is wall-clock seconds, not the
        # iteration; mixing them into the union step grid padded every real metric with NaNs.
        selected = [tag for tag in available if not tag.endswith("/time")]
    else:
        selected = [tag for tag in tags if tag in available]
    if not selected:
        raise CurveFormatError(f"{path}: no requested scalar tags found (available: {available})")
    series: dict[str, dict[str, list[float]]] = {}
    by_tag: dict[str, dict[int, float]] = {}
    for tag in selected:
        events = [(int(event.step), float(event.value)) for event in accumulator.Scalars(tag)]
        by_tag[tag] = {step: value for step, value in events}
        series[tag] = {"steps": [float(step) for step, _ in events], "values": [value for _, value in events]}
    iterations = sorted({step for values in by_tag.values() for step in values})
    metrics = {
        tag: [values.get(step, float("nan")) for step in iterations] for tag, values in by_tag.items()
    }
    return {
        "iterations": [float(step) for step in iterations],
        "metrics": metrics,
        # Padding NaNs above only align ragged tags on the display/comparison grid; the real event
        # values are kept per tag so non-finite counts never include padding.
        "series": series,
    }


def load_training_curve(path: str | Path, tags: Sequence[str] | None = None) -> dict[str, Any]:
    """Load a training curve into ``{"iterations": [...], "metrics": {tag: [...]}}``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"training curve not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".json":
        curve = _load_json(p)
    elif suffix == ".csv":
        curve = _load_csv(p)
    elif "tfevents" in p.name or suffix in ("", ".events"):
        curve = _load_tfevents(p, tags)
    else:
        raise CurveFormatError(f"{p}: unsupported curve format (use .json, .csv or a tfevents file)")
    curve["path"] = str(p)
    return curve


def _find_key(metrics: Mapping[str, Sequence[float]], preferred: Sequence[str]) -> str | None:
    for key in preferred:
        if key in metrics:
            return key
    lowered = {key.lower(): key for key in metrics}
    for key in preferred:
        if key.lower() in lowered:
            return lowered[key.lower()]
    return None


def _find_tracking_error_key(metrics: Mapping[str, Sequence[float]]) -> str | None:
    key = _find_key(metrics, TRACKING_ERROR_KEYS)
    if key is not None:
        return key
    for name in metrics:
        lower = name.lower()
        if "tracking_error" in lower or ("vel_error" in lower and "reward" not in lower):
            return name
    return None


def _find_tracking_reward_key(metrics: Mapping[str, Sequence[float]]) -> str | None:
    for name in metrics:
        lower = name.lower()
        if any(marker in lower for marker in TRACKING_REWARD_KEY_MARKERS):
            return name
    return None


def _trend(iterations: Sequence[float], values: Sequence[float]) -> dict[str, Any]:
    pairs = [
        (float(x), float(y))
        for x, y in zip(iterations, values, strict=True)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if len(pairs) < 2:
        return {
            "n": len(pairs),
            "direction": "insufficient_data",
            "slope_per_iteration": None,
            "first": pairs[0][1] if pairs else None,
            "last": pairs[-1][1] if pairs else None,
        }
    xs = np.asarray([p[0] for p in pairs], dtype=float)
    ys = np.asarray([p[1] for p in pairs], dtype=float)
    x_mean = float(xs.mean())
    var = float(((xs - x_mean) ** 2).sum())
    slope = float(((xs - x_mean) * (ys - ys.mean())).sum() / var) if var > 0.0 else 0.0
    if abs(slope) < 1e-12:
        direction = "flat"
    else:
        direction = "rising" if slope > 0.0 else "falling"
    return {
        "n": len(pairs),
        "direction": direction,
        "slope_per_iteration": slope,
        "first": float(ys[0]),
        "last": float(ys[-1]),
    }


def _nonfinite_summary(curve: Mapping[str, Any]) -> dict[str, Any]:
    total = 0
    nonfinite = 0
    by_metric: dict[str, int] = {}
    series = curve.get("series")
    if isinstance(series, Mapping) and series:
        # tfevents: count only real event values (never ragged-grid padding).
        items = [(name, entry.get("values", [])) for name, entry in series.items() if isinstance(entry, Mapping)]
    else:
        items = list(curve.get("metrics", {}).items())
    for name, values in items:
        bad = 0
        for value in values:
            total += 1
            try:
                ok = math.isfinite(float(value))
            except (TypeError, ValueError):
                ok = False
            if not ok:
                bad += 1
        if bad:
            by_metric[name] = bad
        nonfinite += bad
    return {"total_values": total, "nonfinite_values": nonfinite, "by_metric": by_metric}


def sanity_check(curve: Mapping[str, Any]) -> dict[str, Any]:
    """Fallback sanity rule: no NaNs, reward/episode length rising, tracking error falling."""
    iterations = list(curve.get("iterations", []))
    metrics = curve.get("metrics", {})
    if not metrics or not iterations:
        return {"pass": False, "error": "curve has no iterations/metrics"}
    finite = _nonfinite_summary(curve)
    checks: dict[str, Any] = {
        "no_nans": {
            "pass": finite["nonfinite_values"] == 0,
            **finite,
        }
    }

    reward_key = _find_key(metrics, REWARD_KEYS)
    if reward_key is None:
        checks["reward_rising"] = {"pass": False, "status": "not_found", "metric": None}
    else:
        trend = _trend(iterations, metrics[reward_key])
        checks["reward_rising"] = {
            "pass": trend["direction"] == "rising",
            "metric": reward_key,
            **trend,
        }

    episode_key = _find_key(metrics, EPISODE_KEYS)
    if episode_key is None:
        checks["episode_length_rising"] = {"pass": False, "status": "not_found", "metric": None}
    else:
        trend = _trend(iterations, metrics[episode_key])
        checks["episode_length_rising"] = {
            "pass": trend["direction"] == "rising",
            "metric": episode_key,
            **trend,
        }

    tracking_error_key = _find_tracking_error_key(metrics)
    tracking_reward_key = _find_tracking_reward_key(metrics)
    if tracking_error_key is not None:
        trend = _trend(iterations, metrics[tracking_error_key])
        checks["tracking_error_falling"] = {
            "pass": trend["direction"] == "falling",
            "source": "tracking_error",
            "metric": tracking_error_key,
            **trend,
        }
    elif tracking_reward_key is not None:
        trend = _trend(iterations, metrics[tracking_reward_key])
        checks["tracking_error_falling"] = {
            "pass": trend["direction"] == "rising",
            "source": "tracking_reward_proxy",
            "metric": tracking_reward_key,
            **trend,
        }
    else:
        checks["tracking_error_falling"] = {
            "pass": None,
            "status": "not_available",
            "metric": None,
            "note": "no tracking error or tracking reward scalar in the curve",
        }

    required = ["no_nans", "reward_rising", "episode_length_rising"]
    overall = all(bool(checks[name]["pass"]) for name in required)
    tracking = checks["tracking_error_falling"]
    if tracking["pass"] is not None:
        overall = overall and bool(tracking["pass"])
    return {
        "pass": overall,
        "checks": checks,
        "tracking_error_available": tracking["pass"] is not None,
        "iterations": {"count": len(iterations), "min": min(iterations), "max": max(iterations)},
        "metrics_found": sorted(metrics),
    }


def _value_at(curve: Mapping[str, Any], metric: str, iteration: float) -> dict[str, Any]:
    iterations = curve["iterations"]
    values = curve["metrics"][metric]
    finite = [
        (float(x), float(y))
        for x, y in zip(iterations, values, strict=True)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if not finite:
        return {"value": None, "nearest_iteration": None, "gap": None}
    nearest_x, nearest_y = min(finite, key=lambda pair: abs(pair[0] - float(iteration)))
    return {
        "value": nearest_y,
        "nearest_iteration": nearest_x,
        "gap": abs(nearest_x - float(iteration)),
    }


def compare_to_reference(
    current: Mapping[str, Any],
    reference: Mapping[str, Any],
    iteration: float,
    *,
    metrics: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare current vs reference scalar values at the same (nearest) iteration."""
    cur_metrics = current.get("metrics", {})
    ref_metrics = reference.get("metrics", {})
    if metrics is not None:
        names = [name for name in metrics if name in cur_metrics and name in ref_metrics]
    else:
        names = sorted(set(cur_metrics) & set(ref_metrics))
    rows: dict[str, Any] = {}
    for name in names:
        cur = _value_at(current, name, iteration)
        ref = _value_at(reference, name, iteration)
        delta = rel = None
        if cur["value"] is not None and ref["value"] is not None:
            delta = cur["value"] - ref["value"]
            if abs(ref["value"]) > 1e-12:
                rel = delta / ref["value"]
        rows[name] = {"current": cur, "reference": ref, "delta": delta, "relative_delta": rel}
    return {
        "requested_iteration": float(iteration),
        "common_metrics": names,
        "missing_in_current": sorted(set(ref_metrics) - set(cur_metrics)),
        "missing_in_reference": sorted(set(cur_metrics) - set(ref_metrics)),
        "rows": rows,
    }


def build_report(
    current: Mapping[str, Any],
    *,
    reference: Mapping[str, Any] | None = None,
    iteration: float | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "cerberus.box_a.repro_compare/1",
        "label": "MEASURED from the supplied training log files (comparison/sanity is CPU analysis)",
        "current": {"path": current.get("path")},
        "reference": {"path": reference.get("path")} if reference is not None else None,
        "sanity": sanity_check(current),
        "comparison": None,
    }
    if reference is not None and iteration is not None:
        report["comparison"] = compare_to_reference(current, reference, iteration)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", required=True, help="current training curve (.json, .csv, tfevents)")
    parser.add_argument("--reference", default=None, help="optional Phase 0 reference curve")
    parser.add_argument("--iteration", type=float, default=None, help="iteration for reference comparison")
    parser.add_argument("--out", default=None, help="write JSON report to this path")
    args = parser.parse_args(argv)
    if args.reference and args.iteration is None:
        parser.error("--reference requires --iteration")
    current = load_training_curve(args.current)
    reference = load_training_curve(args.reference) if args.reference else None
    report = build_report(current, reference=reference, iteration=args.iteration)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["sanity"].get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
