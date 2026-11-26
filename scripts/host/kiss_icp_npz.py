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
    scored = align_and_score(gt, est)
    report = {key: value for key, value in scored.items() if not key.endswith("_array")}
    report.update({
        "frames": len(t),
        "duration_s": round(float(t[-1] - t[0]), 2),
        "backend": "KISS-ICP (LiDAR only, no IMU)",
    })
    report["_trajectories"] = {key: scored[key] for key in scored if key.endswith("_array")}
    report["_trajectories"]["t"] = t
    return report


def align_and_score(gt: np.ndarray, est: np.ndarray) -> dict:
    """Align the estimated poses to the ground truth at the first pose, then score (pure numpy, no KISS-ICP).

    The estimate starts in its own frame (KISS-ICP's first pose is the origin), so the comparison is made after the
    rigid alignment that puts the first estimate on the first ground-truth pose. Reported: ATE RMSE / max / final,
    drift at each 10 m of travel, and the aligned trajectories themselves (the 06 clip draws them).
    """
    gt = np.asarray(gt, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)
    if gt.ndim != 2 or gt.shape[1] < 7 or est.ndim != 3 or est.shape[1:] != (4, 4):
        raise ValueError(f"need gt (N,>=7) and est (N,4,4); got {gt.shape} and {est.shape}")
    if len(gt) != len(est):
        raise ValueError(f"gt and est lengths differ: {len(gt)} vs {len(est)}")
    gt_pos = gt[:, 0:3]
    gt_rot = np.stack([quat_wxyz_to_matrix(q) for q in gt[:, 3:7]])
    T0_gt = np.eye(4)
    T0_gt[:3, :3], T0_gt[:3, 3] = gt_rot[0], gt_pos[0]
    align = T0_gt @ np.linalg.inv(est[0])
    est_pos = (np.c_[est[:, :3, 3], np.ones(len(est))] @ align.T)[:, :3]
    err = np.linalg.norm(est_pos - gt_pos, axis=1)
    path = float(np.linalg.norm(np.diff(gt_pos, axis=0), axis=1).sum())
    ate_rmse = float(np.sqrt((err ** 2).mean()))
    s = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(gt_pos, axis=0), axis=1)])
    per10 = []
    for mark in np.arange(10.0, path, 10.0):
        idx = int(np.argmin(np.abs(s - mark)))
        per10.append({"distance_m": round(float(mark), 1), "ate_m": round(float(err[idx]), 3)})
    return {
        "path_length_m": round(path, 2),
        "ate_rmse_m": round(ate_rmse, 3),
        "ate_max_m": round(float(err.max()), 3),
        "ate_final_m": round(float(err[-1]), 3),
        "drift_per_10m": per10,
        "start_end_distance_m": round(float(np.linalg.norm(gt_pos[-1] - gt_pos[0])), 2),
        "loop_closed": False,
        "loop_note": "the route ends in a different room; a loop closure is not expected and is not claimed",
        "gt_pos_array": gt_pos,
        "est_pos_array": est_pos,
        "err_array": err,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lidar", required=True, help="streams/lidar.npz")
    parser.add_argument("--max-range", type=float, default=30.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--trajectories-out", default=None,
                        help="npz with t, gt_pos, est_pos, err for the 06 map-overlay clip")
    args = parser.parse_args(argv)
    report = run(Path(args.lidar), max_range=args.max_range)
    trajectories = report.pop("_trajectories", None)
    if args.trajectories_out and trajectories is not None:
        np.savez_compressed(args.trajectories_out, **trajectories)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
