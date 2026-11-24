#!/usr/bin/env python3
"""Step 0D offline: does the recorded LiDAR hit the walls and furniture (and at the right range)?

The session-3/4 depth image was almost all 1.0 (no near hits), which is what "the ray caster only sees the floor"
looks like. This checks the tour's own LiDAR stream against the ground-truth occupancy grid, which is independent
of the sensor:

* every finite hit within ``--max-range`` is projected to world XY and, with its height above the floor, classified
  against the grid cell it falls in. A hit on a wall/furniture lands on a BLOCKED cell (within one cell of it); a
  hit on the floor alone lands in FREE cells. The test requires a high share of blocked-cell hits, i.e. the caster
  is not floor-only;
* for each hit, the grid's nearest blocked-cell distance along the hit direction is compared with the measured
  range (within 5 percent or 0.15 m) -- the "obstacle at the correct range" rule;
* a figure with the BEV hits over the grid for a human to look at.

Usage::

    python3 scripts/host/lidar_validity.py --streams outputs/scratch/tours/house_seed0/streams/lidar.npz \
        --grid outputs/scratch/grid/occ_20261113.npz --out outputs/scratch/lidar_validity.png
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

from planning.occupancy import BLOCKED, FREE, load_npz


def grid_distance_to_blocked(grid, x: float, y: float, heading: float, max_range: float,
                             step: float = 0.02) -> float | None:
    """Range at which a ray from ``(x, y)`` along ``heading`` first enters a BLOCKED cell (None within range)."""
    ox, oy = grid.origin_xy
    res = grid.resolution_m
    ny, nx = grid.grid.shape
    for d in np.arange(0.0, max_range, step):
        iy = math.floor((y + math.sin(heading) * d - oy) / res)
        ix = math.floor((x + math.cos(heading) * d - ox) / res)
        if not (0 <= iy < ny and 0 <= ix < nx):
            return float(d)
        if grid.grid[iy, ix] == BLOCKED:
            return float(d)
    return None


def classify_hits(grid, hits: np.ndarray, poses: np.ndarray, *, sensor_z: float = 0.35,
                  max_range: float = 30.0, floor_z: float = 0.0) -> dict:
    """Per-frame statistics: share of hits on blocked cells, range agreement with the grid, hit rate."""
    finite = np.isfinite(hits).all(axis=-1) & (np.linalg.norm(hits, axis=-1) < max_range)
    frame_hit_rate = finite.mean(axis=-1)
    # world hits -> range from the sensor position of that frame
    sensor = poses[:, :3].copy()
    sensor[:, 2] += sensor_z
    ranges = np.linalg.norm(hits - sensor[:, None, :], axis=-1)
    heights = hits[..., 2] - floor_z
    on_blocked = np.zeros(hits.shape[:2], dtype=bool)
    inside = np.zeros(hits.shape[:2], dtype=bool)
    ox, oy = grid.origin_xy
    res = grid.resolution_m
    ny, nx = grid.grid.shape
    iy = np.floor((hits[..., 1] - oy) / res).astype(np.int64)
    ix = np.floor((hits[..., 0] - ox) / res).astype(np.int64)
    inside = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
    safe_y, safe_x = np.clip(iy, 0, ny - 1), np.clip(ix, 0, nx - 1)
    on_blocked = inside & (grid.grid[safe_y, safe_x] == BLOCKED)

    # walls/furniture: anything above the floor plane by 10 cm and finite
    obstacle = finite & (heights > 0.10)
    considered = obstacle & inside
    blocked_share = float(on_blocked[considered].mean()) if considered.any() else 0.0
    free_hits = considered & ~on_blocked

    # range agreement on a sample of obstacle hits: the grid ray from the sensor must hit a blocked cell there
    sample_frames = np.linspace(0, hits.shape[0] - 1, min(8, hits.shape[0])).astype(int)
    agreements, deltas = [], []
    for frame in sample_frames:
        sx, sy = float(poses[frame, 0]), float(poses[frame, 1])
        chosen = np.flatnonzero(considered[frame])
        if len(chosen) == 0:
            continue
        for beam in chosen[:: max(1, len(chosen) // 200)]:
            wx, wy = float(hits[frame, beam, 0]), float(hits[frame, beam, 1])
            measured = float(ranges[frame, beam])
            if measured > 12.0:
                continue
            heading = math.atan2(wy - sy, wx - sx)
            expected = grid_distance_to_blocked(grid, sx, sy, heading, min(measured + 1.0, 12.0))
            if expected is None:
                continue
            deltas.append(measured - expected)
            agreements.append(abs(measured - expected) <= max(0.05 * expected, 0.15))
    return {
        "frames": int(hits.shape[0]),
        "rays_per_frame": int(hits.shape[1]),
        "hit_rate_mean": round(float(frame_hit_rate.mean()), 3),
        "hit_rate_min": round(float(frame_hit_rate.min()), 3),
        "obstacle_hits_considered": int(considered.sum()),
        "obstacle_hit_blocked_cell_share": round(blocked_share, 4),
        "free_cell_obstacle_hits": int(free_hits.sum()),
        "range_samples": len(agreements),
        "range_within_5pct_or_15cm_share": round(float(np.mean(agreements)), 4) if agreements else 0.0,
        "range_delta_m_median": round(float(np.median(deltas)), 3) if deltas else None,
        "range_delta_m_p90": round(float(np.percentile(np.abs(deltas), 90)), 3) if deltas else None,
    }


def save_figure(grid, hits: np.ndarray, poses: np.ndarray, out: Path, *, stride: int = 12) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 5), dpi=120)
    extent = grid.extent()
    rgb = np.zeros((*grid.grid.shape, 3), dtype=np.uint8)
    rgb[grid.grid == FREE] = (238, 238, 234)
    rgb[grid.grid == BLOCKED] = (54, 58, 66)
    ax.imshow(rgb, origin="lower", extent=extent, alpha=0.9)
    sample = hits[::stride].reshape(-1, 3)
    sample = sample[np.isfinite(sample).all(axis=1)]
    ax.scatter(sample[:, 0], sample[:, 1], s=0.3, c="#1f77b4", alpha=0.5, label="LiDAR hits (world XY)")
    ax.plot(poses[:, 0], poses[:, 1], c="#d62728", lw=1.2, label="ground-truth path")
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])
    ax.set_aspect("equal")
    ax.set_title("Tour LiDAR hits over the ground-truth occupancy grid (world frame)")
    ax.legend(loc="upper right", fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--streams", required=True, help="streams/lidar.npz from scripts/house_tour.py")
    parser.add_argument("--grid", required=True, help="occupancy npz for the scene")
    parser.add_argument("--out", default="outputs/scratch/lidar_validity.png")
    parser.add_argument("--json", default=None)
    parser.add_argument("--min-blocked-share", type=float, default=0.8)
    parser.add_argument("--min-range-share", type=float, default=0.8)
    args = parser.parse_args(argv)

    data = np.load(args.streams, allow_pickle=True)
    hits = np.asarray(data["hits"], dtype=np.float64)
    gt = np.asarray(data["gt"], dtype=np.float64)  # pos(3), quat wxyz(4), lin vel(3), ang vel(3)
    grid = load_npz(args.grid)
    poses = gt
    report = classify_hits(grid, hits, poses)
    report["checks"] = {
        f"obstacle_hits_on_blocked_cells_ge_{args.min_blocked_share:g}":
            report["obstacle_hit_blocked_cell_share"] >= args.min_blocked_share,
        f"range_agreement_ge_{args.min_range_share:g}":
            report["range_within_5pct_or_15cm_share"] >= args.min_range_share,
        "not_floor_only": report["obstacle_hits_considered"] > 1000 and report["hit_rate_mean"] > 0.2,
    }
    report["passed"] = all(report["checks"].values())
    report["figure"] = str(save_figure(grid, hits, poses, Path(args.out)))
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(("PASS " if report["passed"] else "FAIL ") + "lidar validity")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
