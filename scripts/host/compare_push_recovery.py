#!/usr/bin/env python3
"""Put two push-recovery sweeps side by side: with and without the arm payload.

Both sweeps must come from the same route (same cells, same seed) for the comparison to mean anything, so this
refuses a pair whose (magnitude, terrain level, trials) grid differs, and prints the cells in the first file's
order. It also writes the markdown table used in the report.

    python scripts/host/compare_push_recovery.py --a no_payload.csv --b with_payload.csv \
        --label-a "arm off" --label-b "arm 1.624 kg" --out comparison.md
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def read_summary(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    needed = {"magnitude_n", "terrain_level", "trials", "successes", "success_rate"}
    if not rows or not needed <= set(rows[0]):
        raise SystemExit(f"{path}: expected columns {sorted(needed)}")
    for row in rows:
        row["magnitude_n"] = float(row["magnitude_n"])
        row["terrain_level"] = row["terrain_level"]
        row["trials"] = int(row["trials"])
        row["successes"] = int(row["successes"])
        row["success_rate"] = float(row["success_rate"])
    return rows


def _key(row: dict) -> tuple:
    return (row["magnitude_n"], str(row["terrain_level"]), row["trials"])


def compare(a_rows: list[dict], b_rows: list[dict], label_a: str, label_b: str) -> str:
    if [_key(r) for r in a_rows] != [_key(r) for r in b_rows]:
        raise SystemExit("the two sweeps do not share the same (magnitude, terrain level, trials) grid")

    lines = [
        f"| push (N) | terrain level | N per cell | {label_a} | {label_b} | delta |",
        "|---|---|---|---|---|---|",
    ]
    total_a = total_b = total_n = 0
    for ra, rb in zip(a_rows, b_rows):
        delta = rb["success_rate"] - ra["success_rate"]
        lines.append(
            f"| {ra['magnitude_n']:.0f} | {ra['terrain_level']} | {ra['trials']} | "
            f"{ra['successes']}/{ra['trials']} ({ra['success_rate']:.1%}) | "
            f"{rb['successes']}/{rb['trials']} ({rb['success_rate']:.1%}) | {delta:+.1%} |"
        )
        total_a += ra["successes"]
        total_b += rb["successes"]
        total_n += ra["trials"]
    lines.append(
        f"| **all** | | **{total_n}** | **{total_a} ({total_a / total_n:.1%})** | "
        f"**{total_b} ({total_b / total_n:.1%})** | {total_b / total_n - total_a / total_n:+.1%} |"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", required=True, type=Path, help="summary CSV without the payload")
    parser.add_argument("--b", required=True, type=Path, help="summary CSV with the payload")
    parser.add_argument("--label-a", default="arm off")
    parser.add_argument("--label-b", default="arm on")
    parser.add_argument("--out", type=Path, default=None, help="write the markdown table here")
    args = parser.parse_args(argv)

    table = compare(read_summary(args.a), read_summary(args.b), args.label_a, args.label_b)
    print(table)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table + "\n")
        print(f"\n[compare] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
