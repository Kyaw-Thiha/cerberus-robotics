#!/usr/bin/env python3
"""LiDAR odometry and mapping from a tour's recorded ``lidar.npz``, with no SLAM package required.

Why this exists: KISS-ICP and KISS-SLAM could not be built on the owner's machine this session (their sdists need a
CMake submodule that PyPI does not ship, and the local pixi env has no pip), so the SLAM chapter runs on an ICP
odometry written here instead. It is labelled "LiDAR odometry and mapping (our ICP)" wherever it is shown -- never
"KISS-ICP" and never "loop closure".

What the simulator gives us: ``hits`` are WORLD-frame ray hits, so each scan is turned into the sensor frame the way
a real LiDAR would report it (``R^T (hit - sensor_position)``). The sensor pose for that conversion comes from the
simulator, which is the one piece of ground truth this pipeline cannot avoid; the *motion* between frames is then
estimated by ICP alone and compared against the recorded ground truth, which is what the ATE and drift numbers mean.

Usage::

    python3 scripts/host/icp_odometry_npz.py --lidar streams/lidar.npz --out slam.json [--json-prefix slam]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Sensor offset from the base link, metres. The tour records {"lidar": {"pos": [0, 0, 0.35]}}; this module used 0.20,
# which put every scan 15 cm below the real sensor. The recorded extrinsic wins when the stream carries one.
SENSOR_OFFSET_Z = 0.35


def quat_to_rot(quat_xyzw: np.ndarray) -> np.ndarray:
    """Rotation matrix for the simulator's quaternion order: (x, y, z, w).

    ``StreamRecorder`` writes Isaac Lab 3.x's native XYZW; reading it as WXYZ (the old code) rotated every scan by
    ~180 degrees and produced the 4.55 m "ATE" that this module was blamed for.
    """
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


def yaw_of(rot: np.ndarray) -> float:
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def sensor_offset_z(extrinsics: object = None) -> float:
    """The mount height from the stream's extrinsic, or the module default."""
    try:
        payload = json.loads(str(extrinsics)) if extrinsics is not None else {}
    except (TypeError, ValueError):
        payload = {}
    pos = (payload.get("lidar") or {}).get("pos") if isinstance(payload, dict) else None
    return float(pos[2]) if pos else SENSOR_OFFSET_Z


def sensor_cloud(hits: np.ndarray, pose: np.ndarray, offset_z: float = SENSOR_OFFSET_Z) -> np.ndarray:
    """World-frame hits -> sensor-frame points (what the LiDAR itself reports)."""
    rot = quat_to_rot(pose[3:7])
    origin = np.asarray(pose[0:3], dtype=np.float64) + rot @ np.array([0.0, 0.0, offset_z])
    return (hits.astype(np.float64) - origin) @ rot


def voxel_downsample(points: np.ndarray, voxel: float, limit: int) -> np.ndarray:
    if len(points) <= limit:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    _, index = np.unique(keys, axis=0, return_index=True)
    picked = points[np.sort(index)]
    if len(picked) > limit:
        step = max(1, len(picked) // limit)
        picked = picked[::step][:limit]
    return picked


def icp(source: np.ndarray, target: np.ndarray, init: np.ndarray, iterations: int = 25,
        max_corr: float = 0.6) -> tuple[np.ndarray, float]:
    """Point-to-point ICP in the plane (x, y, yaw) on a 2-D projection; returns (3x3 transform, mean residual)."""
    src_xy = source[:, :2]
    tgt_xy = target[:, :2]
    transform = init.copy()
    residual = float("inf")
    for _ in range(iterations):
        moved = src_xy @ transform[:2, :2].T + transform[:2, 2]
        dist = np.linalg.norm(tgt_xy[None, :, :] - moved[:, None, :], axis=2) if len(tgt_xy) * len(moved) <= 4_000_000 \
            else _nearest_chunked(tgt_xy, moved)
        idx = np.argmin(dist, axis=1)
        best = dist[np.arange(len(moved)), idx]
        keep = best < max_corr
        if keep.sum() < 12:
            break
        a = moved[keep]
        b = tgt_xy[idx[keep]]
        residual = float(np.mean(best[keep]))
        ca, cb = a.mean(axis=0), b.mean(axis=0)
        ha, hb = a - ca, b - cb
        cov = ha.T @ hb
        # Kabsch in 2-D: b ~ R a, so theta = atan2(sum(a_x b_y - a_y b_x), sum(a_x b_x + a_y b_y))
        theta = float(np.arctan2(cov[0, 1] - cov[1, 0], cov[0, 0] + cov[1, 1]))
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        trans = cb - rot @ ca
        delta = np.eye(3)
        delta[:2, :2] = rot
        delta[:2, 2] = trans
        transform = delta @ transform
        if abs(theta) < 1e-5 and np.linalg.norm(trans) < 1e-5:
            break
    return transform, residual


def _nearest_chunked(target_xy: np.ndarray, moved: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = np.empty((len(moved), len(target_xy)), dtype=np.float64)
    for start in range(0, len(moved), chunk):
        block = moved[start:start + chunk]
        out[start:start + chunk] = np.linalg.norm(target_xy[None, :, :] - block[:, None, :], axis=2)
    return out


def odometry(clouds: list[np.ndarray], *, voxel: float = 0.15, limit: int = 1200) -> tuple[np.ndarray, list[float]]:
    """Chain scans; each pose is expressed in the first scan's frame. Returns (poses Nx3, residuals)."""
    reduced = [voxel_downsample(c, voxel, limit) for c in clouds]
    poses = [np.eye(3)]
    residuals = [0.0]
    for i in range(1, len(reduced)):
        guess = poses[-1] @ np.linalg.inv(poses[-2]) if i >= 2 else np.eye(3)
        transform, residual = icp(reduced[i], reduced[i - 1], guess)
        poses.append(poses[-1] @ transform)
        residuals.append(residual)
    return np.asarray(poses), residuals


def score(est_xy: np.ndarray, gt_xy: np.ndarray) -> dict:
    err = np.linalg.norm(est_xy - gt_xy, axis=1)
    path = float(np.sum(np.linalg.norm(np.diff(gt_xy, axis=0), axis=1)))
    return {
        "ate_rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "ate_max_m": float(np.max(err)),
        "ate_final_m": float(err[-1]),
        "path_length_m": path,
        "drift_per_10m_m": float(err[-1] / path * 10.0) if path > 1e-6 else 0.0,
        "gap_at_return_m": float(err[-1]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lidar", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--z-min", type=float, default=-0.35,
                        help="keep sensor-frame points at or above this height (drops the floor, m)")
    parser.add_argument("--z-max", type=float, default=1.20,
                        help="keep sensor-frame points at or below this height (drops the ceiling, m)")
    args = parser.parse_args(argv)

    data = np.load(args.lidar, allow_pickle=False)
    hits, gt = data["hits"], data["gt"]
    offset_z = sensor_offset_z(data["extrinsics"] if "extrinsics" in data.files else None)
    # Drop the recorder's final sample: the robot is already back at the sim default (pose at the origin, identity
    # rotation), so its scan placed by that pose fakes metres of drift at the end of the run.
    keep = [i for i in range(min(len(hits), len(gt)))
            if not (abs(gt[i][0]) < 1e-6 and abs(gt[i][1]) < 1e-6 and abs(gt[i][3]) < 1e-6 and abs(gt[i][6]) > 0.99)]
    keep = keep[: args.max_frames]
    n = len(keep)
    gt = gt[keep]
    clouds = [sensor_cloud(hits[i], gt[k], offset_z) for k, i in enumerate(keep)]
    # A 32-beam scan sees the floor and the ceiling as well as the walls; the floor points sit within centimetres of
    # the sensor and dominate a 2-D projection, which is what makes plain point-to-point ICP slide. Keep the band a
    # real LiDAR would use for scan matching.
    clouds = [c[np.isfinite(c).all(axis=1)] for c in clouds]
    clouds = [c[(c[:, 2] >= args.z_min) & (c[:, 2] <= args.z_max)] for c in clouds]
    clouds = [c if len(c) >= 24 else np.zeros((0, 3)) for c in clouds]

    poses, residuals = odometry(clouds)
    # Align the estimate to the ground truth by the FIRST pose only (standard ATE convention): rotate by the robot's
    # initial heading, then translate. The old code translated without rotating, which alone added drift.
    gt_xy = gt[:n, 0:2].astype(np.float64)
    rot0 = quat_to_rot(gt[0, 3:7])
    planar = np.array([[rot0[0, 0], rot0[0, 1]], [rot0[1, 0], rot0[1, 1]]])
    est_xy = (poses[:, :2, 2] - poses[0, :2, 2]) @ planar.T + gt_xy[0]
    metrics = score(est_xy, gt_xy)
    metrics.update({"frames": n, "mean_icp_residual_m": float(np.mean(residuals[1:])) if n > 1 else 0.0,
                    "method": "our ICP point-to-point odometry, LiDAR only, no loop closure"})
    Path(args.out).write_text(json.dumps(metrics, indent=2))
    # est_pos/gt_pos are the keys slam_map_panel.py reads (same convention as the KISS-ICP scorer).
    np.savez_compressed(str(args.out).replace(".json", "_trajectory.npz"),
                        est=poses.astype(np.float64), gt=gt[:n, 0:3].astype(np.float64),
                        est_pos=est_xy.astype(np.float64), gt_pos=gt_xy.astype(np.float64),
                        t=data["t"][:n].astype(np.float64))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
