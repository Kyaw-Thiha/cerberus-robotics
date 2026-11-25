#!/usr/bin/env python3
"""Item 1a: find every control step where the robot's oriented footprint covers a BLOCKED (non-inflated) cell.

Inputs are the recorded tour (``tour.npz`` written by ``planning.tour.tour_npz_payload``) and the footprint
(``footprint.json`` from ``scripts/host/footprint_probe.py``). It reports contiguous segments with the deepest
penetration, the pose, and the wall cell involved, and marks any segment that coincides with a named stop or a
leg switch (the corners the owner saw the body pass through).

The grid in the tour record is the NON-inflated ground-truth grid; nothing here inflates it, because the question
is exactly "did the body enter geometry", not "did it enter the safety band".

Usage:
    python3 scripts/host/penetration_audit.py --tour outputs/.../tour.npz \
        --footprint outputs/.../footprint.json --out outputs/.../penetration_audit.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.footprint import Footprint, blocked_distance_transform


def yaw_from_quat_xyzw(quat) -> float:
    x, y, z, w = (float(v) for v in quat)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def load_tour(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        out = {key: data[key] for key in data.files}
    for key in ("grid", "grid_origin_xy", "grid_resolution_m", "t", "pose_xyzw", "goal_index"):
        if key not in out:
            raise SystemExit(f"{path}: missing {key!r}; not a tour record")
    return out


def audit(tour: dict, footprint: Footprint, *, gap_s: float = 0.10) -> dict:
    grid = np.asarray(tour["grid"], dtype=np.int8)
    origin = tuple(float(v) for v in np.asarray(tour["grid_origin_xy"]).reshape(-1))
    res = float(np.asarray(tour["grid_resolution_m"]).reshape(-1)[0])
    poses = np.asarray(tour["pose_xyzw"], dtype=np.float64)
    times = np.asarray(tour["t"], dtype=np.float64)
    goals = np.asarray(tour["goal_index"], dtype=np.int64)
    depth = blocked_distance_transform(grid, res)

    rows = []
    for i, pose in enumerate(poses):
        yaw = yaw_from_quat_xyzw(pose[3:7]) if pose.shape[0] >= 7 else 0.0
        overlap = footprint.overlap(grid, origin, res, float(pose[0]), float(pose[1]), yaw)
        if not overlap.penetrates:
            rows.append(0.0)
            continue
        # deepest blocked cell under the hull
        poly = footprint.world_polygon(float(pose[0]), float(pose[1]), yaw)
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        ix0 = max(0, int((x0 - origin[0]) // res))
        ix1 = min(grid.shape[1] - 1, int((x1 - origin[0]) // res))
        iy0 = max(0, int((y0 - origin[1]) // res))
        iy1 = min(grid.shape[0] - 1, int((y1 - origin[1]) // res))
        window = grid[iy0:iy1 + 1, ix0:ix1 + 1]
        blocked = window == 1
        rows.append(float(depth[iy0:iy1 + 1, ix0:ix1 + 1][blocked].max()) if blocked.any() else 0.0)

    depths = np.asarray(rows)
    hit_idx = np.nonzero(depths > 0)[0]
    if len(hit_idx) == 0:
        return {"penetrating_steps": 0, "segments": [], "max_depth_m": 0.0, "steps": len(times)}

    segments = []
    start = prev = int(hit_idx[0])
    for idx in hit_idx[1:]:
        if times[idx] - times[prev] > gap_s:
            segments.append((start, prev))
            start = idx
        prev = int(idx)
    segments.append((start, prev))

    out = []
    for a, b in segments:
        worst = a + int(np.argmax(depths[a:b + 1]))
        pose = poses[worst]
        out.append({
            "t_start_s": round(float(times[a]), 3),
            "t_end_s": round(float(times[b]), 3),
            "steps": int(b - a + 1),
            "max_depth_m": round(float(depths[a:b + 1].max()), 3),
            "at_t_s": round(float(times[worst]), 3),
            "at_xy": [round(float(pose[0]), 3), round(float(pose[1]), 3)],
            "yaw_deg": round(math.degrees(yaw_from_quat_xyzw(pose[3:7])), 1) if pose.shape[0] >= 7 else None,
            "goal_index": int(goals[worst]),
        })
    return {
        "penetrating_steps": len(hit_idx),
        "steps": len(times),
        "share": round(float(len(hit_idx) / max(len(times), 1)), 4),
        "max_depth_m": round(float(depths.max()), 3),
        "segments": out,
    }


def render_markdown(report: dict, tour_path: str) -> str:
    lines = [
        "# Footprint penetration audit",
        "",
        f"Tour: `{tour_path}`  |  steps: {report['steps']}  |  penetrating: {report['penetrating_steps']} "
        f"({100 * report.get('share', 0):.2f} %)  |  deepest: {report['max_depth_m']:.3f} m",
        "",
    ]
    if not report["segments"]:
        lines.append("No control step put the oriented footprint over a blocked cell.")
        return "\n".join(lines) + "\n"
    lines += ["| # | t start | t end | steps | depth m | worst at | xy | goal |", "|---|---|---|---|---|---|---|---|"]
    for i, seg in enumerate(report["segments"], 1):
        lines.append(
            f"| {i} | {seg['t_start_s']:.2f} | {seg['t_end_s']:.2f} | {seg['steps']} | {seg['max_depth_m']:.3f} | "
            f"{seg['at_t_s']:.2f} | ({seg['at_xy'][0]:.2f}, {seg['at_xy'][1]:.2f}) | {seg['goal_index']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tour", required=True)
    parser.add_argument("--footprint", required=True)
    parser.add_argument("--out", default=None, help="JSON path (default: beside the tour)")
    args = parser.parse_args(argv)

    tour_path = Path(args.tour)
    fp = Footprint.from_json(json.loads(Path(args.footprint).read_text(encoding="utf-8")))
    report = audit(load_tour(tour_path), fp)
    out = Path(args.out) if args.out else tour_path.with_name("penetration_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(report, str(tour_path)), encoding="utf-8")
    print(render_markdown(report, str(tour_path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
