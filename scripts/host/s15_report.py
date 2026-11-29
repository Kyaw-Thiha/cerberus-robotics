#!/usr/bin/env python3
"""Session 15: the folder's results card, built from the recorded runs (never from memory).

    python3 scripts/host/s15_report.py --root outputs/scratch/s15/vm --folder outputs/videos/<date>_s15

Reads every ``<root>/tour_*/tour.json`` (stops reached within the gate's 0.3 m, falls, net displacement and path
length), turns them into rows and draws ``results.png`` with the repo's results-card renderer. Also prints the table
so the session notes can quote exact numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def row_for(run_dir: Path) -> dict | None:
    if "smoke" in run_dir.name or "probe" in run_dir.name:
        return None  # the smoke/preview runs are not results
    meta = run_dir / "tour.json"
    if not meta.is_file():
        return None
    data = json.loads(meta.read_text())
    stops = data.get("stops") or []
    total = len(stops) or 1
    reached = sum(1 for stop in stops if not stop.get("missed"))
    net = float(data.get("net_displacement_m") or 0.0)
    path = float(data.get("path_length_m") or 0.0)
    return {
        "policy": run_dir.name.replace("tour_", "").replace("_", " ").upper(),
        "success_rate": round(reached / total, 3),
        "falls": 1 if data.get("fallen") else 0,
        "path_efficiency": round(net / path, 3) if path else 0.0,
        "n": 1,
        "seeds": str(data.get("seed", 0)),
        "stops_reached": f"{reached}/{total}",
        "net_m": round(net, 2),
        "path_m": round(path, 2),
        "duration_s": round(float(data.get("duration_s") or 0.0), 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root)
    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)

    rows = [row for run in sorted(root.glob("tour_*")) if (row := row_for(run))]
    if not rows:
        print(f"[s15-report] no tour.json under {root}")
        return 1
    rows.sort(key=lambda r: r["policy"])
    for row in rows:
        print(f"[s15-report] {row['policy']:<16} stops {row['stops_reached']:>4}  net {row['net_m']:6.2f} m  "
              f"path {row['path_m']:6.2f} m  eff {row['path_efficiency']:.2f}  falls {row['falls']}  "
              f"{row['duration_s']} s")

    out_json = Path(args.json_out) if args.json_out else root / "results_rows.json"
    out_json.write_text(json.dumps({"rows": rows}, indent=2) + "\n")

    sys.path.insert(0, str(REPO))
    from scripts.render_results import render

    png = render(rows, folder / "results.png", title="House tours in simulation (one run each, physics)")
    print(f"[s15-report] wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
