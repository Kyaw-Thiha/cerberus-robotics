#!/usr/bin/env python3
"""Build the session-16 track-C tables from the collected run artifacts (item 11).

Reads the run tree copied from the VM (``--root``) and the harness runs (``--harness``), and prints markdown tables:
planner integration (harness vs simulator, per route), the per-link penetration gate, the rotation drift grid and the
command-speed sweep. Numbers come from the artifacts, never re-typed: a missing artifact is reported as missing.

    python3 scripts/host/s16_report.py --root outputs/scratch/s16c/vm --harness outputs/scratch/s16c/harness \
        --footprint-radius 0.30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.eval.planner_vs_sim import compare, harness_metrics, sim_metrics, table

ROUTES = [("house", "tour_s16"), ("r1", "tour_s16_r1"), ("r2", "tour_s16_r2"), ("r3", "tour_s16_r3")]


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def planner_table(root: Path, harness: Path, footprint_radius: float) -> str:
    rows = []
    for name, run in ROUTES:
        run_dir = root / run
        tour = _load(run_dir / "tour.json")
        npz = run_dir / "tour.npz"
        if not tour or not npz.is_file():
            rows.append((name, {}, {"reached": "missing", "fallen": "-", "duration_s": "-", "stops": "-",
                                    "heading_rate_jitter_rad_s2": "-", "min_clearance_m": "-"}, ["no run"]))
            continue
        sim = sim_metrics(npz, footprint_radius)
        sim["reached"] = f"{sum(1 for r in tour.get('reached', []) if r)}/{len(tour.get('reached', []))}"
        hpath = harness / f"{name}_real" / "commands.npz"
        h = harness_metrics(hpath) if hpath.is_file() else {"duration_s": "-", "stops": "-",
                                                            "heading_rate_jitter_rad_s2": "-"}
        sim["fallen"] = "yes" if tour.get("fallen") else "no"
        rows.append((name, h, sim, compare(h, sim) if hpath.is_file() else ["no harness run"]))
    # the s15-style baseline (old chain) on the same house route
    base_dir = root / "tour_baseline"
    tour = _load(base_dir / "tour.json")
    npz = base_dir / "tour.npz"
    if tour and npz.is_file():
        sim = sim_metrics(npz, footprint_radius)
        sim["reached"] = f"{sum(1 for r in tour.get('reached', []) if r)}/{len(tour.get('reached', []))}"
        sim["fallen"] = "yes" if tour.get("fallen") else "no"
        rows.append(("house (s15 chain)", {}, sim, ["baseline: circle planner + slewed follower"]))
    return table(rows)


def penetration_table(root: Path) -> str:
    header = ("| run | frames | worst link | worst depth m | frames > gate | door frames with overlap | gate |")
    lines = [header, "|---|---|---|---|---|---|---|"]
    found = False
    for run_dir in sorted(root.glob("tour_*")) + [root / "push"]:
        data = _load(run_dir / "link_penetration.json")
        if not data:
            continue
        found = True
        worst_link, worst = "-", 0.0
        for link, entry in data.get("links", {}).items():
            if entry.get("depth_m", 0.0) > worst:
                worst, worst_link = float(entry["depth_m"]), link
        door = data.get("door") or {}
        lines.append(f"| {run_dir.name} | {data.get('frames_audited')} | {worst_link} | {worst:.3f} | "
                     f"{sum(1 for e in data.get('links', {}).values() if e.get('contact_frames'))} | "
                     f"{door.get('crossings_with_overlap', '-')} | {'PASS' if data.get('pass') else 'FAIL'} |")
    if not found:
        lines.append("| no per-link audit artifacts found | - | - | - | - | - | - |")
    return "\n".join(lines) + "\n"


def rotation_table(root: Path) -> str:
    header = ("| policy | rate rad/s | mean drift m/rev | max drift m/rev | final drift m | peak roll deg | "
              "peak pitch deg | fell |")
    lines = [header, "|---|---|---|---|---|---|---|---|"]
    for policy in ("adapted", "released", "slow"):
        data = _load(root / "rot" / policy / f"rotation_{policy}.json")
        if not data:
            lines.append(f"| {policy} | missing | - | - | - | - | - | - |")
            continue
        for rate, cell in sorted(data["cells"].items(), key=lambda kv: float(kv[0])):
            lines.append(f"| {policy} | {rate} | {cell.get('mean_drift_m')} | {cell.get('max_drift_m')} | "
                         f"{cell.get('final_drift_m')} | {cell.get('peak_roll_deg')} | "
                         f"{cell.get('peak_pitch_deg')} | {cell.get('fell')} |")
    return "\n".join(lines) + "\n"


def sweep_table(root: Path) -> str:
    header = ("| policy | yaw rad/s | speed m/s | achieved m/s | tracking error | achieved yaw | fell "
              "| roll p99 deg/s |")
    lines = [header, "|---|---|---|---|---|---|---|---|"]
    for policy in ("adapted", "released", "slow"):
        data = _load(root / f"sweep_{policy}" / "sweep.json")
        if not data:
            lines.append(f"| {policy} | missing | - | - | - | - | - | - |")
            continue
        cells = [c for c in data.get("cells", {}).values() if c.get("mode") == "step"]
        for cell in sorted(cells, key=lambda c: (float(c.get("yaw_rate_target_rad_s") or 0),
                                                 float(c.get("speed") or 0))):
            lines.append(f"| {policy} | {cell.get('yaw_rate_target_rad_s', 0)} | {cell.get('speed')} | "
                         f"{cell.get('achieved_m_s')} | {cell.get('tracking_error_m_s')} | "
                         f"{cell.get('achieved_yaw_rate_rad_s', '-')} | {cell.get('fell')} | "
                         f"{cell.get('roll_rate_p99_deg_s')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--footprint-radius", type=float, default=0.30)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    root, harness = Path(args.root), Path(args.harness)
    text = ("## Planner integration (item 1)\n\n" + planner_table(root, harness, args.footprint_radius) +
            "\n## Per-link penetration (item 3)\n\n" + penetration_table(root) +
            "\n## In-place rotation drift (item 4a)\n\n" + rotation_table(root) +
            "\n## Command-speed sweep (item 4b)\n\n" + sweep_table(root))
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
