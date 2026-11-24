#!/usr/bin/env python3
"""APE/RPE between a SLAM trajectory and the tour's ground truth (evo is not installed in these images).

Inputs are .npz or TUM text files with columns ``t x y z [qx qy qz qw]`` (TUM default). Two equal-length time series
are associated by nearest stamp (``--max-dt``), rigidly aligned with the Umeyama SE(3) solution (no scale: both
trajectories are metric) and scored:

* APE (m): RMSE and max of the translation error after alignment;
* drift per 10 m: relative translation error over consecutive 10 m segments (RPE, translation only);
* the alignment (R, t) is reported so a wrong frame is visible instead of hidden in one number.

No GPU, no ROS. Usage::

    python3 scripts/host/trajectory_ape.py --estimate slam.npz --truth tour.npz --out ape.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_series(path: Path, *, estimate: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(times, xyz) from npz (t, pose_xyzw or positions) or a whitespace table."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as data:
            if "t" in data and "pose_xyzw" in data:
                return np.asarray(data["t"], float), np.asarray(data["pose_xyzw"], float)[:, :3]
            if "t" in data and "pos" in data:
                return np.asarray(data["t"], float), np.asarray(data["pos"], float)[:, :3]
            if "t" in data and "xyz" in data:
                return np.asarray(data["t"], float), np.asarray(data["xyz"], float)[:, :3]
        raise SystemExit(f"{path}: no t + pose_xyzw/pos/xyz arrays")
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    table = np.asarray(rows, dtype=float)
    if table.ndim != 2 or table.shape[1] < 4:
        raise SystemExit(f"{path}: expected 't x y z [...]' rows")
    return table[:, 0], table[:, 1:4]


def associate(t_est: np.ndarray, t_truth: np.ndarray, max_dt: float) -> np.ndarray:
    """Index pairs (est, truth) by nearest stamp within ``max_dt``, one truth per estimate."""
    order = np.argsort(t_truth)
    t_sorted = t_truth[order]
    idx = np.searchsorted(t_sorted, t_est)
    pairs = []
    for i, k in enumerate(idx):
        candidates = [j for j in (k - 1, k) if 0 <= j < len(t_sorted)]
        if not candidates:
            continue
        best = min(candidates, key=lambda j: abs(t_sorted[j] - t_est[i]))
        if abs(t_sorted[best] - t_est[i]) <= max_dt:
            pairs.append((i, int(order[best])))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = False):
    """Rigid transform mapping src onto dst (Umeyama 1991); returns R, t, s."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    u, sig, vt = np.linalg.svd(cov)
    d = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1, -1] = -1
    r = u @ d @ vt
    scale = (sig * np.diag(d)).sum() / (s0**2).sum() * len(src) if with_scale else 1.0
    t = mu_d - scale * r @ mu_s
    return r, t, scale


def ape(estimate: np.ndarray, truth: np.ndarray) -> dict:
    r, t, _ = umeyama(estimate, truth)
    aligned = (r @ estimate.T).T + t
    err = np.linalg.norm(aligned - truth, axis=1)
    return {
        "rmse_m": round(float(np.sqrt((err**2).mean())), 4),
        "max_m": round(float(err.max()), 4),
        "mean_m": round(float(err.mean()), 4),
        "aligned": aligned,
        "rotation": r.round(6).tolist(),
        "translation": t.round(6).tolist(),
    }


def rpe(estimate: np.ndarray, truth: np.ndarray, segment_m: float = 10.0) -> dict:
    """Translation drift over paths of ``segment_m`` metres (RPE without rotation)."""
    r, t, _ = umeyama(estimate, truth)
    aligned = (r @ estimate.T).T + t
    steps = np.linalg.norm(np.diff(truth, axis=0), axis=1)
    travel = np.concatenate([[0.0], np.cumsum(steps)])
    errors = []
    start = 0
    while start < len(truth) - 1:
        end = int(np.searchsorted(travel, travel[start] + segment_m))
        if end >= len(truth):
            break
        errors.append(float(np.linalg.norm((aligned[end] - aligned[start]) - (truth[end] - truth[start]))))
        start = end
    return {"segments": len(errors), "segment_m": segment_m,
            "drift_mean_m": round(float(np.mean(errors)), 4) if errors else None,
            "drift_max_m": round(float(np.max(errors)), 4) if errors else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimate", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-dt", type=float, default=0.05)
    parser.add_argument("--segment-m", type=float, default=10.0)
    args = parser.parse_args(argv)

    t_est, est = load_series(Path(args.estimate), estimate=True)
    t_truth, truth = load_series(Path(args.truth))
    pairs = associate(t_est, t_truth, args.max_dt)
    if len(pairs) < 10:
        print(f"trajectory_ape: only {len(pairs)} associated poses (need >=10); check stamps and frames",
              file=sys.stderr)
        return 2
    a = ape(est[pairs[:, 0]], truth[pairs[:, 1]])
    report = {"estimate": args.estimate, "truth": args.truth, "pairs": len(pairs),
              "ape": {k: v for k, v in a.items() if k != "aligned"},
              "rpe": rpe(est[pairs[:, 0]], truth[pairs[:, 1]], args.segment_m)}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
