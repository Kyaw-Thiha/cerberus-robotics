#!/usr/bin/env python3
"""Aggregate a limiter A/B run: N seeds with the safety limiter on and off, as one results-card line.

Reads the run directories ``<mode>_seed<k>/`` written by a tour loop (``s9_limiter_ab.sh`` / ``s10_tour.sh`` style):
``tour.npz`` for falls, motion and the standing share, ``tour.json`` for the stops, and ``penetration_audit.json``
for wall penetration when the audit has been run. Penetration is never guessed: without the audit file the field is
``null`` and the summary says so, because the crude "pose centre in a blocked cell" proxy understates a 0.6 m body.

Usage::

    python3 scripts/host/limiter_ab_summary.py --root outputs/scratch/limiter_ab --json ab.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_REPO_ROOT, _REPO_ROOT / "scripts" / "host"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import clip_qa

RUN_DIR = re.compile(r"^(?P<mode>[a-z]+)_seed(?P<seed>\d+)$")


def summarise_run(run_dir: Path) -> dict:
    """One run's numbers, from that run's own files."""
    out: dict = {"run": str(run_dir), "mode": run_dir.name.split("_seed")[0]}
    with np.load(run_dir / "tour.npz", allow_pickle=False) as data:
        log = {key: data[key] for key in data.files}
    motion = clip_qa.log_motion_checks(log)
    fallen = np.asarray(log.get("fallen", np.zeros(1)), dtype=bool)
    out.update({
        "steps": motion["steps"],
        "duration_s": motion["duration_s"],
        "net_m": motion["net_displacement_m"],
        "moving_fraction": motion["moving_fraction"],
        "stationary_fraction": motion["stationary_fraction"],
        "fallen": bool(fallen.any()),
        "fall_steps": int(fallen.sum()),
        "stopped_short": bool(motion["net_displacement_m"] < clip_qa.MOTION_MIN_NET_M),
    })
    summary = run_dir / "tour.json"
    if summary.is_file():
        tour = json.loads(summary.read_text(encoding="utf-8"))
        stops = tour.get("stops") or []
        out["stops"] = len(stops)
        out["stops_reached"] = int(sum(1 for stop in stops if not stop.get("missed", True)))
    audit = run_dir / "penetration_audit.json"
    if audit.is_file():
        pen = json.loads(audit.read_text(encoding="utf-8"))
        out["penetration_steps"] = int(pen.get("penetrating_steps", 0))
        out["penetration_share"] = float(pen.get("share", 0.0))
        out["penetration_max_depth_m"] = pen.get("max_depth_m")
    else:
        out["penetration_steps"] = None
        out["penetration_share"] = None
        out["penetration_max_depth_m"] = None
    return out


def aggregate(root: Path) -> dict:
    runs = []
    for child in sorted(root.iterdir()) if root.is_dir() else []:
        if child.is_dir() and RUN_DIR.match(child.name) and (child / "tour.npz").is_file():
            runs.append(summarise_run(child))
    modes: dict[str, dict] = {}
    for mode in sorted({run["mode"] for run in runs}):
        group = [run for run in runs if run["mode"] == mode]
        audited = [run for run in group if run["penetration_steps"] is not None]
        modes[mode] = {
            "runs": len(group),
            "falls": sum(1 for run in group if run["fallen"]),
            "penetrating_runs": (sum(1 for run in audited if run["penetration_steps"] > 0) if audited else None),
            "penetration_steps": (sum(int(run["penetration_steps"]) for run in audited) if audited else None),
            "penetration_steps_total": (sum(int(run["steps"]) for run in audited) if audited else None),
            "penetration_share": (round(sum(int(run["penetration_steps"]) for run in audited)
                                        / max(1, sum(int(run["steps"]) for run in audited)), 5) if audited else None),
            "worst_penetration_m": (max((run["penetration_max_depth_m"] or 0.0) for run in audited)
                                    if audited else None),
            "mean_net_m": round(float(np.mean([run["net_m"] for run in group])), 2),
            "mean_duration_s": round(float(np.mean([run["duration_s"] for run in group])), 1),
            "mean_stationary_fraction": round(float(np.mean([run["stationary_fraction"] for run in group])), 3),
            "mean_stops_reached": round(float(np.mean([run.get("stops_reached", 0) for run in group])), 2),
            "unaudited_runs": len(group) - len(audited),
        }
    return {"root": str(root), "runs": len(runs), "modes": modes, "per_run": runs}


def one_line(report: dict) -> str:
    """The line for the results card: falls and wall penetration per mode, no adjectives."""
    parts = []
    for mode, stats in report["modes"].items():
        if stats["penetration_steps"] is None:
            pen = "penetration not audited"
        else:
            pen = (f"{stats['penetrating_runs']}/{stats['runs']} runs through walls, "
                   f"{stats['penetration_share'] * 100:.2f} % of steps, worst {stats['worst_penetration_m']} m")
        parts.append(f"limiter {mode}: {stats['falls']} falls in {stats['runs']} runs, {pen}")
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="directory holding <mode>_seed<k>/ run dirs")
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)
    report = aggregate(Path(args.root))
    report["line"] = one_line(report)
    text = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    print(report["line"])
    if not report["runs"]:
        print(f"limiter_ab_summary: no <mode>_seed<k>/tour.npz under {args.root}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
