#!/usr/bin/env python3
"""Aggregate the 1d A/B runs: penetrations and falls with and without the limiter, plus the limiter activations.

Reads each run's ``tour.json`` and ``penetration_audit.json`` (produced by ``scripts/host/s9_limiter_ab.sh`` plus
``scripts/host/penetration_audit.py``) and prints a table: N, successes, falls, penetrating steps, runs with any
penetration, mean/min net displacement. No claim beyond the counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_run(run_dir: Path) -> dict | None:
    tour = run_dir / "tour.json"
    if not tour.is_file():
        return None
    try:
        summary = json.loads(tour.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    audit_path = run_dir / "penetration_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else None
    return {"summary": summary, "audit": audit}


def aggregate(root: Path) -> dict:
    out = {}
    for mode in ("off", "on"):
        runs = []
        for run_dir in sorted(root.glob(f"{mode}_seed*")):
            data = load_run(run_dir)
            if data:
                runs.append(data)
        if not runs:
            out[mode] = {"runs": 0}
            continue
        nets = [float(r["summary"].get("net_displacement_m", 0.0)) for r in runs]
        falls = [bool(r["summary"].get("fallen")) for r in runs]
        reached = [all(not s.get("missed") for s in r["summary"].get("stops", [])) for r in runs]
        pen_runs = [bool((r["audit"] or {}).get("penetrating_steps")) for r in runs]
        pen_steps = [int((r["audit"] or {}).get("penetrating_steps", 0)) for r in runs]
        out[mode] = {
            "runs": len(runs),
            "reached_all_stops": int(sum(reached)),
            "falls": int(sum(falls)),
            "runs_with_penetration": int(sum(pen_runs)),
            "penetrating_steps_total": int(sum(pen_steps)),
            "net_mean_m": round(float(np.mean(nets)), 2),
            "net_min_m": round(float(np.min(nets)), 2),
            "audited_runs": int(sum(1 for r in runs if r["audit"] is not None)),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    table = aggregate(Path(args.root))
    text = json.dumps(table, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
