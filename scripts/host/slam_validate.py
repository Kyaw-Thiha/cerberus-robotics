#!/usr/bin/env python3
"""LiDAR/IMU SLAM check on a recorded tour: the stream's format, then a real ATE against simulator ground truth.

Why this exists: the session-11 fallback (``icp_odometry_npz.py``) read the ground-truth quaternion as ``wxyz`` while
the simulator writes ``xyzw`` and assumed a 0.20 m LiDAR mount the simulator records as 0.35 m; both were wrong, so
its 4.55 m "ATE" measured a frame bug, not SLAM. This script states the format it found, converts each world-frame
scan exactly the way a real LiDAR would report it (sensor frame, using the simulator's extrinsic and pose -- the one
piece of ground truth the conversion cannot avoid), and estimates the *motion* with KISS-ICP (optionally KISS-SLAM)
alone. ATE is then measured in world after aligning the estimate with the ground truth by the FIRST pose only.

Stream format (``streams/lidar.npz`` from ``scripts/house_tour.py``):
  ``t``      (N,) float64 seconds of sim time
  ``hits``   (N, beams, 3) float32 WORLD-frame ray hits, ``inf`` where a ray missed
  ``gt``     (N, 13) float32 base pose ``pos(3) quat_xyzw(4) lin_vel_w(3) ang_vel_w(3)``
  ``extrinsics`` JSON string; ``lidar.pos`` is the mount offset in the base frame

Usage::

    ~/.venvs/s13slam/bin/python scripts/host/slam_validate.py --lidar streams/lidar.npz --out slam.json
    ... --method kiss-slam --with-loop-closure
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# The simulator's LiDAR (RayCasterCfg in house_tour.py) is mounted on the base at this offset; the recorded
# extrinsics carry the same number, and the fallback's 0.20 m was the frame bug this script exists to catch.
SENSOR_OFFSET_Z = 0.35
# A real 32-beam LiDAR cannot see through walls; the simulator reports `inf` for a missing ray and the recorded
# max_distance is 30 m. KISS-ICP's own default (100 m) is a KITTI setting and performs worse on this house.
MAX_RANGE_M = 30.0
VOXEL_M = 0.10
# Sensor-frame band kept for scan matching: floor plane at -0.35 m below the sensor, ceiling above ~1.6 m.
Z_MIN_M, Z_MAX_M = -0.40, 1.60
MIN_POINTS = 40


def quat_xyzw_to_rot(quat_xyzw: np.ndarray) -> np.ndarray:
    """Rotation matrix for a quaternion in the simulator's (x, y, z, w) order."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    norm = w * w + x * x + y * y + z * z
    if norm <= 0:
        return np.eye(3)
    s = 2.0 / norm
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def yaw_deg(rot: np.ndarray) -> float:
    return float(math.degrees(math.atan2(rot[1, 0], rot[0, 0])))


def is_default_pose(row: np.ndarray) -> bool:
    """True for the recorder's final "robot back at the sim default" sample (xy at origin, identity rotation).

    The last recorded frame of a tour is written after the robot is reset: its pose is the default, so using it as a
    LiDAR pose would place a real scan at the origin and show up as metres of fake "drift".
    """
    return (abs(row[0]) < 1e-6 and abs(row[1]) < 1e-6 and abs(row[5]) < 1e-6 and abs(row[6]) > 0.99
            and abs(row[3]) < 1e-6)


def load_stream(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    missing = [k for k in ("t", "hits", "gt") if k not in data.files]
    if missing:
        raise SystemExit(f"{path}: missing arrays {missing}")
    extrinsics = json.loads(str(data["extrinsics"])) if "extrinsics" in data.files else {}
    return {"t": data["t"], "hits": data["hits"], "gt": data["gt"], "extrinsics": extrinsics}


def offset_from_extrinsics(extrinsics: dict) -> np.ndarray:
    pos = (extrinsics.get("lidar") or {}).get("pos") or [0.0, 0.0, SENSOR_OFFSET_Z]
    return np.asarray(pos, dtype=np.float64)


def sensor_frame_scan(hits: np.ndarray, pose: np.ndarray, offset: np.ndarray,
                      *, max_range: float = MAX_RANGE_M) -> np.ndarray:
    """World-frame hits of one scan -> sensor-frame points, the way a real LiDAR reports them.

    Drops rays that missed (`inf`/NaN), points within 0.3 m of the sensor (its own body) and beyond ``max_range``.
    """
    pts = np.asarray(hits, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    rot = quat_xyzw_to_rot(pose[3:7])
    origin = np.asarray(pose[0:3], dtype=np.float64) + rot @ offset
    local = (pts - origin) @ rot
    radius = np.linalg.norm(local, axis=1)
    return local[(radius > 0.3) & (radius < max_range)]


def band_filter(points: np.ndarray) -> np.ndarray:
    return points[(points[:, 2] >= Z_MIN_M) & (points[:, 2] <= Z_MAX_M)]


def sweep_scan(points: np.ndarray, period_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Order one scan the way a spinning LiDAR delivers it and stamp every point with its time.

    The simulator reports no per-point time, so it is derived from the azimuth (its pattern is a fixed azimuth
    sweep of 32 beams). One-degree bins keep the bin count fixed, so a last-bit numeric difference cannot re-scale
    every timestamp; the 32 beams that share an azimuth get a fraction of a bin step, as a sensor firing the rings
    in sequence would. The times are strictly increasing, which is what KISS-ICP's deskew needs.
    """
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    bins = np.round(np.degrees(azimuth)).astype(np.int64) % 360
    order = np.lexsort((np.arange(len(points)), bins))
    points = np.ascontiguousarray(points[order])
    bins = bins[order]
    counts = np.maximum(np.bincount(bins, minlength=360), 1)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    inner = np.arange(len(bins)) - starts[bins]
    times = (bins + inner / counts[bins]) / 360.0 * period_s
    return points, times.astype(np.float64)


def format_report(stream: dict, keep: list[int]) -> dict:
    """What the stream actually contains, before any SLAM number is believed."""
    t, hits, gt = stream["t"], stream["hits"], stream["gt"]
    offset = offset_from_extrinsics(stream["extrinsics"])
    finite = np.isfinite(hits[keep]).all(axis=2)
    counts = finite.sum(axis=1)
    kept = [i for i in keep if counts[i] >= MIN_POINTS]
    quats = gt[keep, 3:7]
    # which slot is w? the simulator is Isaac Lab 3.x (xyzw); a quaternion with |w| in slot 3 confirms it
    w_slot_last = float(np.mean(np.abs(quats[:, 3]) > 0.7))
    dt = np.diff(t[keep]) if len(keep) > 1 else np.array([0.0])
    return {
        "frames": len(t),
        "frames_used": len(kept),
        "dropped_default_pose_frames": [i for i in range(len(t)) if i not in set(keep)],
        "beams": int(hits.shape[1]),
        "points_per_scan_min_median_max": [int(counts.min()), int(np.median(counts)), int(counts.max())],
        "rays_missing_per_scan_median": int(np.median(hits.shape[1] - counts)),
        "time_start_s": float(t[keep][0]), "time_end_s": float(t[keep][-1]),
        "lidar_rate_hz": round(1.0 / float(np.median(dt[dt > 0])), 3) if np.any(dt > 0) else None,
        "units": "metres (base pose z ~= 0.317 m above the floor plane; hits span the room in metres)",
        "lidar_frame": "world frame as recorded; converted here to the sensor frame with the recorded extrinsic",
        "lidar_mount_offset_m": offset.tolist(),
        "per_point_time": "derived from azimuth over one scan period (the npz has no per-point time field)",
        "quat_order": "xyzw (Isaac Lab 3.x): |w| in the last slot for "
                      f"{w_slot_last * 100:.0f} % of kept frames",
        "band_filter_sensor_z_m": [Z_MIN_M, Z_MAX_M],
        "min_range_m": 0.3,
        "max_range_m": MAX_RANGE_M,
        "gt_path_length_m": float(np.sum(np.linalg.norm(np.diff(gt[keep, :2], axis=0), axis=1))),
        "imu": "imu.npz (t, rows=[lin_acc_b, ang_vel_b], gt); not used by the LiDAR-only methods here",
    }


def align_first_pose(est_xy: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Estimate (first-scan frame) -> world plane, using only the FIRST ground-truth pose (standard ATE alignment)."""
    rot0 = quat_xyzw_to_rot(gt[0, 3:7])
    planar = np.array([[rot0[0, 0], rot0[0, 1]], [rot0[1, 0], rot0[1, 1]]])
    return est_xy @ planar.T + gt[0, :2].astype(np.float64)


def trajectory_errors(est_xy: np.ndarray, gt_xy: np.ndarray) -> dict:
    err = np.linalg.norm(est_xy - gt_xy, axis=1)
    path = float(np.sum(np.linalg.norm(np.diff(gt_xy, axis=0), axis=1)))
    return {
        "ate_rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "ate_max_m": float(err.max()),
        "ate_final_m": float(err[-1]),
        "path_length_m": path,
        "drift_per_10m_m": float(err[-1] / path * 10.0) if path > 1e-6 else 0.0,
        "drift_by_quartile_m": np.percentile(err, [25, 50, 75, 100]).round(4).tolist(),
    }


def _kiss_config(max_range: float, voxel: float):
    from kiss_icp.config.parser import load_config

    config = load_config(None)
    config.data.max_range = max_range
    config.data.deskew = True
    config.mapping.voxel_size = voxel
    return config


def run_kiss_icp(scans: list[tuple[np.ndarray, np.ndarray]], max_range: float, voxel: float) -> np.ndarray:
    from kiss_icp.kiss_icp import KissICP

    pipeline = KissICP(_kiss_config(max_range, voxel))
    poses: list[np.ndarray] = []
    for points, times in scans:
        pipeline.register_frame(points, times)
        poses.append(pipeline.last_pose.copy())
    return np.asarray(poses)


def run_kiss_slam(scans: list[tuple[np.ndarray, np.ndarray]], max_range: float, voxel: float,
                  out_dir: Path) -> tuple[np.ndarray, dict]:
    from kiss_slam.config import KissSLAMConfig
    from kiss_slam.slam import KissSLAM

    config = KissSLAMConfig()
    config.out_dir = str(out_dir)
    config.odometry.preprocessing.max_range = max_range
    config.odometry.preprocessing.deskew = True
    config.odometry.mapping.voxel_size = voxel
    slam = KissSLAM(config)
    for points, times in scans:
        slam.process_scan(points, times)
    poses = np.asarray(slam.poses)
    try:
        closures = slam.get_closures()
    except Exception as exc:  # noqa: BLE001 - a missing closure list is reported, never assumed
        return poses, {"loop_closures": None, "note": f"closure list unavailable ({type(exc).__name__})"}
    n = len(closures) if closures is not None else 0
    return poses, {"loop_closures": int(n) if n else 0,
                   "note": "KISS-SLAM reported closures" if n else "no loop closure detected"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lidar", required=True)
    parser.add_argument("--out", required=True, help="JSON report (trajectory npz lands beside it)")
    parser.add_argument("--method", default="kiss-icp", choices=["kiss-icp", "kiss-slam", "both"])
    parser.add_argument("--max-frames", type=int, default=0, help="0 = every recorded scan")
    parser.add_argument("--max-range", type=float, default=MAX_RANGE_M)
    parser.add_argument("--voxel", type=float, default=VOXEL_M)
    args = parser.parse_args(argv)

    stream = load_stream(Path(args.lidar))
    gt = stream["gt"]
    keep = [i for i in range(len(gt)) if not is_default_pose(gt[i])]
    if args.max_frames:
        keep = keep[: args.max_frames]
    report = format_report(stream, keep)

    offset = offset_from_extrinsics(stream["extrinsics"])
    dt = np.diff(stream["t"][keep])
    period = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 0.1
    scans: list[tuple[np.ndarray, np.ndarray]] = []
    for i in keep:
        points = sensor_frame_scan(stream["hits"][i], gt[i], offset, max_range=args.max_range)
        points = band_filter(points)
        if len(points) < MIN_POINTS:
            continue  # a scan this empty cannot be registered; the gap is in the report, not smoothed over
        scans.append(sweep_scan(points, period))
    used_gt = np.asarray([gt[i] for i in keep])[: len(scans)]
    report["scans_registered"] = len(scans)

    results: dict[str, dict] = {}
    methods = ["kiss-icp", "kiss-slam"] if args.method == "both" else [args.method]
    for method in methods:
        out_dir = Path(args.out).with_suffix("")
        if method == "kiss-icp":
            poses = run_kiss_icp(scans, args.max_range, args.voxel)
            extra = {"loop_closures": None, "note": "KISS-ICP has no loop closure"}
        else:
            poses, extra = run_kiss_slam(scans, args.max_range, args.voxel, out_dir)
        world = align_first_pose(poses[:, :2, 3], used_gt)
        metrics = trajectory_errors(world, used_gt[:, :2].astype(np.float64))
        metrics.update(extra)
        metrics.update({"frames": len(scans), "method": method,
                        "trajectory": "estimate in world after first-pose alignment; motion is LiDAR-only"})
        results[method] = metrics
        np.savez_compressed(str(Path(args.out).with_suffix("")) + f"_{method}_trajectory.npz",
                            est=poses.astype(np.float64), gt=used_gt[:, :3].astype(np.float64),
                            est_pos=world.astype(np.float64),
                            gt_pos=used_gt[:, :2].astype(np.float64), t=stream["t"][keep][: len(scans)])

    report["slam"] = results
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
