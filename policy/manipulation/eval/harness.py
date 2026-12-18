"""Eval harness: injected runner grid, Wilson interval, resumable per-cell JSON results.

The real GPU runner is injected as a callable ``runner(cell) -> dict | None``:
- returning a mapping with ``successes`` (and optionally ``config_hash``) marks the cell ``MEASURED``;
- returning ``None`` (or no runner) leaves the cell ``NOT RUN``.

Each cell is one JSON file under ``results_dir``; a second ``run_grid`` skips cells whose file exists
(resumable).  Pure python (no torch/isaaclab); the predicate is injected by the caller if needed.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from policy.manipulation.datasets.schema import DATA_SOURCES

_CONFIG_PATH = Path(__file__).with_name("config.yaml")
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class CellResultError(ValueError):
    """Raised when a runner returns an invalid cell result."""


def _load_config() -> dict[str, Any]:
    with _CONFIG_PATH.open() as f:
        return yaml.safe_load(f) or {}


def _default_wilson_z() -> float:
    return float(_load_config()["wilson_z_95"])


def wilson_interval(k: int, n: int, *, z: float | None = None) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes out of ``n`` trials (default 95%, z from config).

    Pure. ``n == 0`` returns ``(0.0, 1.0)`` (no information). Rejects k < 0, n < 0, k > n.
    """
    if isinstance(k, bool) or not isinstance(k, int) or isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"k and n must be ints, got k={k!r}, n={n!r}")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid counts: k={k}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    z_value = _default_wilson_z() if z is None else float(z)
    p = k / n
    z2 = z_value * z_value
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z_value * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)) ** 0.5) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def count_successes(
    predicate: Callable[[Mapping[str, Any]], bool],
    trajectories: Sequence[Mapping[str, Any]],
) -> int:
    """Inject a small ``predicate(traj) -> bool`` protocol and count successful trajectories.

    A convenient bridge from the skill success predicates (e.g.
    ``policy.manipulation.skills.pick_place.success:pick_place_strict``) into a runner.
    """
    total = 0
    for traj in trajectories:
        result = predicate(traj)
        if not isinstance(result, bool):
            raise TypeError(f"predicate must return bool, got {type(result).__name__}")
        total += int(result)
    return total


def _safe_name(value: str) -> str:
    return _SAFE.sub("_", str(value)).strip("_") or "x"


def cell_filename(
    algorithm: str,
    data_source: str,
    n_demos: int,
    n_eval_episodes: int,
) -> str:
    template = _load_config().get(
        "cell_filename", "{algorithm}__{data_source}__n{n_demos}__e{n_eval_episodes}.json"
    )
    name = template.format(
        algorithm=_safe_name(algorithm),
        data_source=_safe_name(data_source),
        n_demos=int(n_demos),
        n_eval_episodes=int(n_eval_episodes),
    )
    if not name.endswith(".json"):
        name += ".json"
    return name


def hash_config(obj: Any) -> str:
    """Deterministic short sha256 hex digest of a JSON-serializable config object."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _cell_config_hash(
    algorithm: str,
    data_source: str,
    config: Mapping[str, Any] | None,
) -> str | None:
    if config is None:
        return None
    if isinstance(config, Mapping) and algorithm in config:
        payload: Any = {"algorithm": algorithm, "data_source": data_source, "config": config[algorithm]}
    else:
        payload = {"algorithm": algorithm, "data_source": data_source, "config": config}
    return hash_config(payload)


def _validate_data_source(data_source: str) -> None:
    if data_source not in DATA_SOURCES:
        raise ValueError(f"unknown data_source {data_source!r}; expected one of {list(DATA_SOURCES)}")


def _make_row(
    *,
    algorithm: str,
    data_source: str,
    n_demos: int,
    n_eval_episodes: int,
    runner_result: Mapping[str, Any] | None,
    fallback_config_hash: str | None,
) -> dict[str, Any]:
    if runner_result is None or runner_result.get("label") == "NOT RUN":
        row = {
            "algorithm": algorithm,
            "n_demos": n_demos,
            "n_eval_episodes": n_eval_episodes,
            "successes": None,
            "success_rate": None,
            "wilson_ci_95": None,
            "data_source": data_source,
            "label": "NOT RUN",
            "config_hash": None,
        }
        if isinstance(runner_result, Mapping) and runner_result.get("error"):
            row["error"] = str(runner_result["error"])
        return row
    if not isinstance(runner_result, Mapping):
        raise CellResultError(f"runner result must be a mapping or None, got {type(runner_result).__name__}")
    successes = runner_result.get("successes")
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise CellResultError(f"runner result 'successes' must be an int, got {successes!r}")
    if successes < 0 or successes > n_eval_episodes:
        raise CellResultError(
            f"runner result successes={successes} out of range for n_eval_episodes={n_eval_episodes}"
        )
    label = runner_result.get("label", "MEASURED")
    if label not in ("MEASURED", "NOT RUN"):
        raise CellResultError(f"runner result label must be MEASURED or NOT RUN, got {label!r}")
    if label == "NOT RUN":
        return {
            "algorithm": algorithm,
            "n_demos": n_demos,
            "n_eval_episodes": n_eval_episodes,
            "successes": None,
            "success_rate": None,
            "wilson_ci_95": None,
            "data_source": data_source,
            "label": "NOT RUN",
            "config_hash": None,
        }
    low, high = wilson_interval(successes, n_eval_episodes)
    config_hash = runner_result.get("config_hash", fallback_config_hash)
    if config_hash is not None:
        config_hash = str(config_hash)
    return {
        "algorithm": algorithm,
        "n_demos": n_demos,
        "n_eval_episodes": n_eval_episodes,
        "successes": successes,
        "success_rate": successes / n_eval_episodes,
        "wilson_ci_95": [low, high],
        "data_source": data_source,
        "label": "MEASURED",
        "config_hash": config_hash,
    }


def run_grid(
    algorithms: Sequence[str],
    demo_counts: Sequence[int],
    eval_episodes: int,
    data_source: str,
    runner: Callable[[dict[str, Any]], Mapping[str, Any] | None] | None,
    *,
    results_dir: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Run the algorithms x demo_counts grid on one data_source with an injected ``runner``.

    ``runner(cell)`` receives the cell dict and returns ``{"successes": int, ...}`` or ``None``.
    One JSON file per cell under ``results_dir``; existing files are loaded and skipped unless
    ``force=True`` (resumable). Deterministic output order: algorithms as given, demo_counts as given.
    """
    _validate_data_source(data_source)
    if not algorithms:
        raise ValueError("algorithms must be a non-empty list")
    if isinstance(demo_counts, (str, bytes)) or not demo_counts:
        raise ValueError("demo_counts must be a non-empty sequence of ints")
    demo_list = list(demo_counts)
    for n_demos in demo_list:
        if isinstance(n_demos, bool) or not isinstance(n_demos, int) or n_demos < 1:
            raise ValueError(f"demo_counts must be positive ints, got {n_demos!r}")
    if isinstance(eval_episodes, bool) or not isinstance(eval_episodes, int) or eval_episodes < 1:
        raise ValueError(f"eval_episodes must be a positive int, got {eval_episodes!r}")

    out_dir = Path(results_dir) if results_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for algorithm in algorithms:
        for n_demos in demo_list:
            path = (
                out_dir / cell_filename(algorithm, data_source, n_demos, eval_episodes)
                if out_dir is not None
                else None
            )
            if path is not None and path.is_file() and not force:
                rows.append(json.loads(path.read_text()))
                continue
            fallback_hash = _cell_config_hash(algorithm, data_source, config)
            cell = {
                "algorithm": algorithm,
                "n_demos": n_demos,
                "n_eval_episodes": eval_episodes,
                "data_source": data_source,
                "config_hash": fallback_hash,
            }
            try:
                result = runner(cell) if runner is not None else None
            except Exception as exc:  # noqa: BLE001 - per-cell NOT RUN instead of aborting the grid
                result = {"label": "NOT RUN", "error": f"{type(exc).__name__}: {exc}"}
            row = _make_row(
                algorithm=algorithm,
                data_source=data_source,
                n_demos=n_demos,
                n_eval_episodes=eval_episodes,
                runner_result=result,
                fallback_config_hash=fallback_hash,
            )
            if path is not None:
                path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
            rows.append(row)
    return rows
