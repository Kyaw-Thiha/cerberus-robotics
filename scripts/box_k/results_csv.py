#!/usr/bin/env python3
"""Append one evaluation row to the S20 results CSV with a Wilson 95% interval.

Schema: cell_id, skill, algo, obs_variant, data_source, n_demos, steps, seed, base_mode,
interface, leg_policy, n_eval, successes, wilson_lo, wilson_hi, expert_successes, env_id, scene,
dataset_id, predicate_version, commit, pretrained_backbone_loaded, deviations.
The box has no git: pass the package tag (for example s20-pkg-1) as --commit.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
DEFAULT_CSV = "outputs/s20_status/il/results.csv"

FIELDS: tuple[str, ...] = (
    "cell_id", "skill", "algo", "obs_variant", "data_source", "n_demos", "steps", "seed",
    "base_mode", "interface", "leg_policy", "n_eval", "successes", "wilson_lo", "wilson_hi",
    "expert_successes", "env_id", "scene", "dataset_id", "predicate_version", "commit",
    "pretrained_backbone_loaded", "deviations",
)


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    from policy.manipulation.eval.harness import wilson_interval as harness_wilson

    return harness_wilson(int(successes), int(n))


def build_row(values: dict[str, Any]) -> dict[str, Any]:
    """Validate counts and assemble a row in the fixed schema order with Wilson bounds."""
    n_eval = int(values["n_eval"])
    successes = int(values["successes"])
    if n_eval < 0 or successes < 0 or successes > n_eval:
        raise ValueError(f"invalid counts: successes={successes} n_eval={n_eval}")
    lo, hi = wilson_interval(successes, n_eval)
    row = {field: values.get(field, "") for field in FIELDS}
    row["n_eval"] = n_eval
    row["successes"] = successes
    row["wilson_lo"] = f"{lo:.6f}"
    row["wilson_hi"] = f"{hi:.6f}"
    if str(row.get("cell_id", "")).strip() == "":
        raise ValueError("cell_id is required")
    return row


def append_row(csv_path: str | Path, values: dict[str, Any]) -> dict[str, Any]:
    """Append one row to the CSV, writing the header when the file is new or empty."""
    path = Path(csv_path)
    row = build_row(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_header = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(FIELDS))
        if not has_header:
            writer.writeheader()
        writer.writerow(row)
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--cell-id", required=True)
    for field in FIELDS:
        if field in ("cell_id", "wilson_lo", "wilson_hi", "successes", "n_eval"):
            continue
        ap.add_argument(f"--{field.replace('_', '-')}", dest=field, default="")
    ap.add_argument("--successes", type=int, required=True)
    ap.add_argument("--n-eval", dest="n_eval", type=int, required=True)
    ap.add_argument("--json", action="store_true", help="print the appended row as JSON")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    values = vars(args).copy()
    csv_path = values.pop("csv")
    as_json = values.pop("json")
    row = append_row(csv_path, values)
    if as_json:
        print(json.dumps(row, sort_keys=True))
    else:
        print(f"appended {row['cell_id']} ({row['successes']}/{row['n_eval']}) to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
