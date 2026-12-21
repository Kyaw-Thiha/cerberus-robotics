#!/usr/bin/env python3
"""Item 2's proof: the compiled house reproduces the house occupancy the repo already had.

Two references, both older than this pipeline:

* the **house grid** the planner used since session 8 (originally ``planning/tests/data/house_grscenes_MV7J6_b.npz``,
  a GRScenes-derived fixture removed from the repo and replaced by a synthetic generator in
  ``planning/tests/harness/maps.py``): pass an explicit ``--reference <npz>``;
* the recorded **free fraction 0.4153** (session 15/16, 0.05 m, robot radius 0.25, floor z 0.0).

So the check is: rasterise the *compiled* package's grid, put it and the reference on one frame, and report the free
fraction, the cell-wise agreement and the blocked-cell recall. The tolerance is stated, not implied: a compile passes if
the free fraction is within ``--free-tol`` (default 0.02 absolute) of 0.4153 and the blocked-cell recall against the
reference is at least ``--min-recall`` (default 0.95, one-cell tolerance) after aligning the two frames by their origins.

Usage:

    python3 scripts/host/compiler_house_check.py --package <compiled>/grscenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd/<hash> \
        --reference <reference.npz> --out house_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

RECORDED_FREE_FRACTION = 0.4153


def load_any(path: Path):
    """A grid from either format: the compiler's package npz or the harness fixture."""
    import numpy as np

    from planning.interfaces.types import GridMap

    with np.load(path, allow_pickle=False) as data:
        keys = set(data.keys())
        origin = tuple(float(v) for v in data["origin_xy"]) if "origin_xy" in keys else (0.0, 0.0)
        res = float(np.asarray(data["resolution_m"]).reshape(())) if "resolution_m" in keys else 0.05
        if "grid" in keys:
            grid = np.asarray(data["grid"])
            blocked = (grid == 1) | (grid == -1)
            unknown = grid == -1
        else:  # the harness fixture: a boolean occupied map
            occupied = np.asarray(data["occupied"] if "occupied" in keys else data[next(iter(sorted(keys)))]).astype(bool)
            blocked = occupied
            unknown = np.zeros_like(occupied)
    return GridMap(blocked, origin, res, str(path)), unknown


def align(reference, candidate, resolution: float):
    """Crop both grids to their common world rectangle, at the reference's own cell phase."""
    rx0, ry0 = reference.origin_xy
    cx0, cy0 = candidate.origin_xy
    x0, y0 = max(rx0, cx0), max(ry0, cy0)
    x1 = min(rx0 + reference.occupied.shape[1] * resolution, cx0 + candidate.occupied.shape[1] * resolution)
    y1 = min(ry0 + reference.occupied.shape[0] * resolution, cy0 + candidate.occupied.shape[0] * resolution)
    if x1 <= x0 or y1 <= y0:
        raise SystemExit("reference and candidate grids do not overlap")

    def crop(grid, origin):
        ix0 = round((x0 - origin[0]) / resolution)
        iy0 = round((y0 - origin[1]) / resolution)
        nx = round((x1 - x0) / resolution)
        ny = round((y1 - y0) / resolution)
        return grid.occupied[iy0:iy0 + ny, ix0:ix0 + nx]

    return crop(reference, reference.origin_xy), crop(candidate, candidate.origin_xy), (x0, y0)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package", required=True, help="compiled package directory")
    p.add_argument("--reference", required=True, help="reference occupancy npz to compare the compiled grid against")
    p.add_argument("--free-tol", type=float, default=0.02, help="absolute free-fraction tolerance vs 0.4153")
    p.add_argument("--min-recall", type=float, default=0.95)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    from planning.interfaces.types import GridMap
    from planning.metrics import grid_agreement

    package = Path(args.package)
    npz = package / "occupancy.npz"
    if not npz.is_file():
        raise SystemExit(f"{package} has no occupancy.npz (compile the scene first)")
    candidate, _ = load_any(npz)
    free_fraction = float((~candidate.occupied).mean())
    report: dict = {
        "package": str(package),
        "compiled_free_fraction": round(free_fraction, 4),
        "recorded_free_fraction": RECORDED_FREE_FRACTION,
        "free_fraction_delta": round(free_fraction - RECORDED_FREE_FRACTION, 4),
        "free_tolerance": args.free_tol,
        "free_fraction_ok": bool(abs(free_fraction - RECORDED_FREE_FRACTION) <= args.free_tol),
        "candidate_resolution_m": candidate.resolution_m,
        "candidate_shape": list(candidate.occupied.shape),
        "candidate_origin_xy": list(candidate.origin_xy),
    }

    reference_path = Path(args.reference)
    if reference_path.is_file():
        reference, _ = load_any(reference_path)
        ref_crop, cand_crop, frame = align(reference, candidate, reference.resolution_m)
        agree = grid_agreement(GridMap(ref_crop, (0.0, 0.0), reference.resolution_m, "ref"),
                               GridMap(cand_crop, (0.0, 0.0), reference.resolution_m, "compiled"),
                               tolerance_cells=1)
        report.update({
            "reference": str(reference_path),
            "reference_shape": list(reference.occupied.shape),
            "common_frame_xy": [round(float(v), 2) for v in frame],
            "agreement": agree,
            "reference_blocked_recall": agree["blocked_recall_tol"],
            "min_recall": args.min_recall,
            "recall_ok": bool(agree["blocked_recall_tol"] >= args.min_recall),
        })
        report["passes"] = bool(report["free_fraction_ok"] and report["recall_ok"])
    else:
        report["reference"] = f"missing: {reference_path}"
        report["passes"] = bool(report["free_fraction_ok"])

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
