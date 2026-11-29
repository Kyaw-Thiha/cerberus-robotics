#!/usr/bin/env python3
"""Replay a recorded tour's poses through the chase camera and measure visibility OFFLINE.

    python3 scripts/host/replay_camera.py --tour R/tour.npz --occupancy O.npz [--fps 25] [--doorway-hold]

The render gate measures the same thing on the encoded clip, but each render costs 15 minutes of GPU. This tool runs
the camera policy over the EXACT trajectory a tour recorded (``pose_xyzw`` at 50 Hz) and reports the gate's numbers --
share of frames where the whole robot is in frame and unoccluded, and every hidden gap -- so the camera can be
iterated in seconds. It is a measurement of the camera policy, not of the render: it cannot invent a pose the policy
would not choose, and it uses the same ``frame_visibility`` the gate uses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from common.cerberus_eval import camera_rig as cr
from common.cerberus_eval import robot_visibility as rv


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tour", required=True)
    parser.add_argument("--occupancy", required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--doorway-hold", action="store_true")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    from planning.occupancy import inflate, load_npz

    tour = np.load(args.tour, allow_pickle=True)
    occ = load_npz(args.occupancy)
    occ.inflated = inflate(occ.grid, occ.config.robot_radius_m, occ.resolution_m)

    t = np.asarray(tour["t"], dtype=float)
    pose = np.asarray(tour["pose_xyzw"], dtype=float)
    step = max(1, round(1.0 / (args.fps * float(np.median(np.diff(t))))))
    policy = cr.ChasePolicy(occupancy=occ, hfov_deg=38.59068547066244, width=960, height=1080,
                            doorway_hold=args.doorway_hold)
    blocked = rv.grid_blocked_lookup(occ.grid, occ.origin_xy, occ.resolution_m)

    rows = []
    for index in range(0, len(t), step):
        x, y, z, qx, qy, qz, qw = pose[index]
        yaw = quat_to_yaw(qx, qy, qz, qw)
        base_pos = np.array([x, y, z], dtype=float)
        base_quat = (float(qw), float(qx), float(qy), float(qz))
        eye, aim, info = policy.step(base_pos=base_pos, base_quat_wxyz=base_quat, yaw=yaw, dt=1.0 / args.fps)
        R, _pitch = cr.look_at(np.asarray(eye, dtype=float), np.asarray(aim, dtype=float))
        vis = rv.frame_visibility(base_pos, base_quat, eye, cr.quat_from_matrix(R), hfov_deg=38.59068547066244,
                                  width=960, height=1080, margin=0.05, blocked=blocked)
        rows.append({"t": float(t[index]), "visible": bool(vis["visible"]),
                     "inside_share": float(vis["inside_share"]),
                     "occluded_centre": bool(vis["occluded_centre"]),
                     "occluded_head": bool(vis["occluded_head"]),
                     "candidate": info.get("candidate")})

    visible = [r for r in rows if r["visible"]]
    gaps = []
    start = None
    for i, row in enumerate(rows):
        if not row["visible"] and start is None:
            start = i
        elif row["visible"] and start is not None:
            gaps.append((rows[start]["t"], rows[i - 1]["t"]))
            start = None
    if start is not None:
        gaps.append((rows[start]["t"], rows[-1]["t"]))
    longest = max((b - a for a, b in gaps), default=0.0)
    summary = {"frames": len(rows), "visible_share": round(len(visible) / max(len(rows), 1), 4),
               "longest_gap_s": round(longest, 2), "gaps_s": [round(b - a, 2) for a, b in gaps],
               "doorway_events": sum(1 for e in policy.log if str(e.get("event", "")).startswith("doorway"))}
    print("[replay] " + json.dumps(summary))
    target = Path(args.json) if args.json else None
    if target:
        target.write_text(json.dumps({**summary, "frames_detail": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
