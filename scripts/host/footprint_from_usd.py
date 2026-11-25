#!/usr/bin/env python3
"""Footprint of the fused Go2 + ARX5 from its USD asset, with no Kit app (pxr only).

Opens the asset at its default joint pose (which is the stowed pose in the canonical asset), unions the world
bounding box of every geometry prim, projects it to XY and writes the convex hull as ``footprint.json``.

This exists because the in-sim footprint probe needs a full Kit launch, and a launch can fail for reasons that have
nothing to do with the footprint. The USD is the same asset Isaac spawns, so the numbers are comparable; the
in-sim probe remains the authoritative check when it runs.

Usage:
  python3 scripts/host/footprint_from_usd.py --usd data/assets/go2_arx5/go2_arx5.usd \
      --out outputs/scratch/s9/footprint.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from planning.footprint import Footprint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--margin", type=float, default=0.10)
    args = parser.parse_args(argv)

    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(args.usd)
    if not stage:
        raise SystemExit(f"cannot open {args.usd}")
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    pts: list[list[float]] = []
    prims = 0
    biggest: list[tuple[float, str]] = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        mn, mx = box.GetMin(), box.GetMax()
        prims += 1
        biggest.append((float(np.prod([(mx[i] - mn[i]) for i in range(3)])), str(prim.GetPath())))
        for px in (mn[0] * mpu, mx[0] * mpu):
            for py in (mn[1] * mpu, mx[1] * mpu):
                pts.append([float(px), float(py)])
    # instances/prototypes are not visited by PrimRange, so also take the aggregate bound of the default prim
    default = stage.GetDefaultPrim()
    if default and default.IsValid():
        box = cache.ComputeWorldBound(default).ComputeAlignedRange()
        if not box.IsEmpty():
            mn, mx = box.GetMin(), box.GetMax()
            for px in (mn[0] * mpu, mx[0] * mpu):
                for py in (mn[1] * mpu, mx[1] * mpu):
                    pts.append([float(px), float(py)])
    if len(pts) < 3:
        raise SystemExit("no geometry bounds found")
    fp = Footprint.from_points(np.asarray(pts), margin_m=args.margin)
    arr = np.asarray(pts)
    payload = {
        **fp.to_dict(),
        "source": f"{args.usd} (default joint pose), world bounds of {prims} geometry prims, metres",
        "prims": prims,
        "aabb": [float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())],
        "meters_per_unit": mpu,
        "largest_prims": [name for _v, name in sorted(biggest, reverse=True)[:8]],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[footprint] radius {fp.radius_m:.3f} m, aabb {payload['aabb']}, {prims} prims -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
