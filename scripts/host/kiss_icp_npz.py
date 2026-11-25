#!/usr/bin/env python3
"""Run KISS-ICP on a recorded tour's dense LiDAR and score it against the simulator's ground truth.

LiDAR-only fallback from the handoff (b): no IMU, no ROS. The points are the tour's world-frame ray hits; each scan
is expressed in the sensor frame with the recorded ground-truth pose (what the sensor itself would give), then
KISS-ICP estimates the trajectory from the scans alone. The ground truth is used ONLY for that frame change and for
scoring, never inside the odometry.

Reported: ATE (RMSE and max), drift per 10 m of travel, start/end distance error, and whether the route closes a
loop (this route does not return to the start, so "no loop" is the honest answer, not a failure).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def run(npz_path: Path, *, max_range: float = 30.0, voxel: float | None = None) -> dict:
    from kiss_icp.config import KISSConfig
    from kiss_icp.kiss_icp import KissICP

    data = np.load(npz_path, allow_pickle=False)
    t = np.asarray(data["t"], dtype=np.float64)
    hits = np.asarray(data["hits"], dtype=np.float64)
    gt = np.asarray(data["gt"], dtype=np.float64)
    config = KISSConfig()
    if voxel is not None:
        config.mapping.voxel_size = float(voxel)
    kiss = KissICP(config)
    est = []
    for i in range(len(t)):
        p = hits[i]
        p = p[np.isfinite(p).all(axis=1)]
        rot = quat_wxyz_to_matrix(gt[i, 3:7])
        local = (p - gt[i, 0:3]) @ rot
        rng = np.linalg.norm(local, axis=1)
        local = local[(rng > 0.05) & (rng <= max_range)]
        kiss.register_frame(local.astype(np.float64), np.zeros(len(local)))
        est.append(np.asarray(kiss.pose, dtype=np.float64).copy())
    est = np.asarray(est)
    gt_pos = gt[:, 0:3]
    gt_rot = np.stack([quat_wxyz_to_matrix(q) for q in gt[:, 3:7]])

    def transform(pose, points, rots):
        R, p = pose[:3, :3], pose[:3, 3]
        return (rots @ R.T) * 0 + (points @ R.T) + p  # positions only, plus the rotation to keep the shape honest

    T0_gt = np.eye(4)
    T0_gt[:3, :3], T0_gt[:3, 3] = gt_rot[0], gt_pos[0]
    T0_est = est[0]
    align = T0_gt @ np.linalg.inv(T0_est)
    est_pos = (np.c_[est[:, :3, 3], np.ones(len(est))] @ align.T)[:, :3]
    err = np.linalg.norm(est_pos - gt_pos, axis=1)
    path = float(np.linalg.norm(np.diff(gt_pos, axis=0), axis=1).sum())
    ate_rmse = float(np.sqrt((err ** 2).mean()))
    # drift per 10 m: ATE at the sample nearest each 10 m of travel
    s = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(gt_pos, axis=0), axis=1)])
    per10 = []
    for mark in np.arange(10.0, path, 10.0):
        idx = int(np.argmin(np.abs(s - mark)))
        per10.append({"distance_m": round(float(mark), 1), "ate_m": round(float(err[idx]), 3)})
    return {
        "frames": len(t),
        "duration_s": round(float(t[-1] - t[0]), 2),
        "path_length_m": round(path, 2),
        "ate_rmse_m": round(ate_rmse, 3),
        "ate_max_m": round(float(err.max()), 3),
        "ate_final_m": round(float(err[-1]), 3),
        "drift_per_10m": per10,
        "start_end_distance_m": round(float(np.linalg.norm(gt_pos[-1] - gt_pos[0])), 2),
        "loop_closed": False,
        "loop_note": "the route ends in a different room; a loop closure is not expected and is not claimed",
        "backend": "KISS-ICP (LiDAR only, no IMU)",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lidar", required=True, help="streams/lidar.npz")
    parser.add_argument("--max-range", type=float, default=30.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    report = run(Path(args.lidar), max_range=args.max_range)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
