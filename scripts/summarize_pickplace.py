#!/usr/bin/env python3
"""Turn one pick-and-place summary.json into the item-3 table: success rate, and each failure's cause.

A failure is attributed to the first gate that failed, in the order the script itself checks them, so the cause and the
verdict cannot disagree:

* ``no_lift``      the object never rose ``--lift-m`` above the surface (grasp or arm reach),
* ``not_placed``   it lifted but did not end inside the place tolerance, on the surface, with the gripper released,
* ``not_stowed``   lift and place were fine but the arm did not return to the stow pose (0.10 rad),
* ``magic_grasp``  flagged by the script: the object was attached without a real contact (a bug, reported separately).

Usage: python3 scripts/summarize_pickplace.py --summary OUT/pickplace/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def cause(row: dict) -> str:
    if row.get("success"):
        return "ok"
    if row.get("magic_grasp"):
        return "magic_grasp"
    if not row.get("lifted"):
        return "no_lift"
    if not row.get("placed"):
        return "not_placed"
    if not row.get("stowed"):
        return "not_stowed"
    return "unknown"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def report(summary: dict) -> str:
    attempts = summary.get("attempts") or []
    ok = sum(1 for r in attempts if r.get("success"))
    lines = [f"attempts: {len(attempts)}  successes: {ok}  rate: {summary.get('success_rate', '')}",
             "", "| # | object xy | lifted m | place err m | stow err rad | magic | verdict | cause |",
             "|---|---|---|---|---|---|---|---|"]
    for row in attempts:
        lines.append(
            f"| {row.get('attempt', 0) + 1} | {row.get('object_xy')} | {row.get('lifted_m')} | "
            f"{row.get('place_error_m')} | {row.get('stow_error_rad')} | {row.get('magic_grasp')} | "
            f"{'PASS' if row.get('success') else 'fail'} | {cause(row)} |")
    tally: dict[str, int] = {}
    for row in attempts:
        tally[cause(row)] = tally.get(cause(row), 0) + 1
    lines += ["", "causes: " + json.dumps(tally, sort_keys=True)]
    if summary.get("criteria"):
        lines.append("criteria: " + json.dumps(summary["criteria"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    text = report(load(Path(args.summary)))
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
