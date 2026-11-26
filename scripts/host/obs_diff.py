#!/usr/bin/env python3
"""Diff two observation dumps term by term, so "why does the checkpoint not walk in the pipeline" has a table.

Item 2 of session 10: play the checkpoint in its own training env; if it walks there, the pipeline adapter is wrong,
and the next step is to dump the observation vector from both for the same state and compare. This tool is that
comparison, offline and testable, so the 10-minute VM window produces an answer instead of a one-off script.

Both files are JSON in this shape (anything missing is reported, not assumed)::

    {"source": "training-env", "obs_dim": 235,
     "joint_names": ["FR_hip_joint", ...],
     "action": {"dim": 12, "scale": [0.25, ...], "offset": [0.0, ...]},
     "terms": [{"name": "joint_pos", "size": 12, "values": [...]}, ...]}

Checks, in the order a wrong adapter shows up: total dimension; term presence; term size; joint-name order; action
dimension and scale; then per-term value differences for the terms both sides share (max abs, mean abs, and the
first index that differs).

Usage::

    python3 scripts/host/obs_diff.py --a training.json --b pipeline.json [--json diff.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

VALUE_TOL = 1e-4
SCALE_TOL = 1e-6


def _terms(dump: dict[str, Any]) -> dict[str, dict]:
    return {str(term.get("name")): term for term in dump.get("terms") or []}


def diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Term-by-term comparison of dump ``a`` (training env) against dump ``b`` (pipeline)."""
    problems: list[str] = []
    ta, tb = _terms(a), _terms(b)
    only_a = sorted(set(ta) - set(tb))
    only_b = sorted(set(tb) - set(ta))
    if only_a:
        problems.append(f"terms only in {a.get('source', 'a')}: {only_a}")
    if only_b:
        problems.append(f"terms only in {b.get('source', 'b')}: {only_b}")

    total_a = a.get("obs_dim") or sum(int(t.get("size", 0)) for t in ta.values())
    total_b = b.get("obs_dim") or sum(int(t.get("size", 0)) for t in tb.values())
    if int(total_a) != int(total_b):
        problems.append(f"observation dimension {total_a} != {total_b}")

    rows = []
    for name in sorted(set(ta) & set(tb)):
        left, right = ta[name], tb[name]
        size_a, size_b = int(left.get("size", 0)), int(right.get("size", 0))
        row: dict[str, Any] = {"name": name, "size_a": size_a, "size_b": size_b}
        if size_a != size_b:
            problems.append(f"term {name}: size {size_a} != {size_b}")
            row["status"] = "size"
            rows.append(row)
            continue
        va = [float(v) for v in left.get("values") or []]
        vb = [float(v) for v in right.get("values") or []]
        if len(va) == len(vb) and va:
            deltas = [abs(x - y) for x, y in zip(va, vb, strict=True)]
            row["max_abs_diff"] = round(max(deltas), 6)
            row["mean_abs_diff"] = round(sum(deltas) / len(deltas), 6)
            first = next((i for i, d in enumerate(deltas) if d > VALUE_TOL), None)
            row["first_diff_index"] = first
            row["status"] = "values differ" if first is not None else "match"
            if first is not None:
                row["values_a_at_first"] = va[first]
                row["values_b_at_first"] = vb[first]
        else:
            row["status"] = "values not recorded"
        rows.append(row)

    names_a = [str(n) for n in a.get("joint_names") or []]
    names_b = [str(n) for n in b.get("joint_names") or []]
    joint_order = {"training": names_a, "pipeline": names_b, "match": names_a == names_b}
    if names_a and names_b and names_a != names_b:
        joint_order["first_mismatch"] = next(
            (i for i, (x, y) in enumerate(zip(names_a, names_b, strict=False)) if x != y), None)
        problems.append(f"joint order differs from index {joint_order['first_mismatch']}")

    act_a = a.get("action") or {}
    act_b = b.get("action") or {}
    action = {"dim_a": act_a.get("dim"), "dim_b": act_b.get("dim")}
    if act_a.get("dim") is not None and act_b.get("dim") is not None and act_a["dim"] != act_b["dim"]:
        problems.append(f"action dimension {act_a['dim']} != {act_b['dim']}")
    sa = [float(v) for v in act_a.get("scale") or []]
    sb = [float(v) for v in act_b.get("scale") or []]
    if sa and sb:
        action["scale_diff"] = round(max(abs(x - y) for x, y in zip(sa, sb, strict=False)), 6)
        if action["scale_diff"] > SCALE_TOL:
            problems.append(f"action scale differs by up to {action['scale_diff']}")

    differing = [row["name"] for row in rows if row.get("status") in ("values differ", "size")]
    if differing:
        problems.append(f"term values differ: {differing}")
    return {
        "a": a.get("source", "a"), "b": b.get("source", "b"),
        "obs_dim": [int(total_a), int(total_b)],
        "problems": problems, "passed": not problems,
        "terms": rows,
        "terms_differing": differing,
        "joint_order": joint_order,
        "action": action,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="training-environment dump")
    parser.add_argument("--b", required=True, help="pipeline dump")
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)
    a = json.loads(Path(args.a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.b).read_text(encoding="utf-8"))
    report = diff(a, b)
    text = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    print(f"obs {report['obs_dim'][0]} vs {report['obs_dim'][1]}; "
          f"{len(report['terms_differing'])} term(s) differ; joint order "
          f"{'matches' if report['joint_order']['match'] else 'DIFFERS'}")
    for problem in report["problems"]:
        print(f"  problem: {problem}")
    for row in report["terms"]:
        if row.get("status") not in ("match", None):
            print(f"  {row['name']}: {row['status']} (max |d| {row.get('max_abs_diff')})")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
