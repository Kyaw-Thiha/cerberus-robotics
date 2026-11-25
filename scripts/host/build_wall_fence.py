#!/usr/bin/env python3
"""Build a wall collider fence from the occupancy grid: the planner's walls become the physics walls.

Session 6/9 measurements: the scene's own collision prims do not cover the wall meshes the renderer draws (physical
approaches went THROUGH), and overriding 504 instanced wall meshes with mesh colliders broke the stage's floor
collision outright. The occupancy grid, however, IS the planner's ground truth. This script extrudes its
blocked/free boundary into a static triangle mesh (one quad per boundary edge, 1.2 m tall, invisible to the
renderer) and wraps it above the doors-open scene. Planning and collision then share one source of truth, and the
cooking cost is a few thousand triangles instead of twenty million.

Usage:
  python3 scripts/host/build_wall_fence.py --grid <scene>/occupancy.npz --out-dir <scene>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.occupancy import BLOCKED, load_npz

FENCE_HEIGHT_M = 1.2


def boundary_quads(grid, origin_xy, resolution_m: float, floor_z: float, height_m: float = FENCE_HEIGHT_M):
    """Points (N,3) and triangle indices (M,3) of vertical quads on every blocked/free cell edge."""
    blocked = np.asarray(grid) == BLOCKED
    ny, nx = blocked.shape
    points: list[list[float]] = []
    tris: list[list[int]] = []

    half = 0.03  # a ZERO-thickness mesh makes PhysX eject bodies that penetrate it; 6 cm of wall fixes that

    def quad(x0, y0, x1, y1):
        base = len(points)
        z0, z1 = floor_z, floor_z + height_m
        dx, dy = x1 - x0, y1 - y0
        norm = (dx * dx + dy * dy) ** 0.5 or 1.0
        nx, ny = -dy / norm * half, dx / norm * half
        # eight corners of a thin box around the boundary edge
        for zz in (z0, z1):
            for ox, oy in ((-nx, -ny), (nx, ny)):
                points.extend([[x0 + ox, y0 + oy, zz], [x1 + ox, y1 + oy, zz]])
        # faces: two long sides, two ends, top and bottom
        for a, b, c, d in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
            tris.extend([[base + a, base + b, base + c], [base + a, base + c, base + d]])

    res = float(resolution_m)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    for iy in range(ny):
        for ix in range(nx):
            if not blocked[iy, ix]:
                continue
            x0, y0 = ox + ix * res, oy + iy * res
            x1, y1 = x0 + res, y0 + res
            if iy == 0 or not blocked[iy - 1, ix]:
                quad(x0, y0, x1, y0)
            if iy == ny - 1 or not blocked[iy + 1, ix]:
                quad(x0, y1, x1, y1)
            if ix == 0 or not blocked[iy, ix - 1]:
                quad(x0, y0, x0, y1)
            if ix == nx - 1 or not blocked[iy, ix + 1]:
                quad(x1, y0, x1, y1)
    return np.asarray(points, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def write_usd(path: Path, points: np.ndarray, tris: np.ndarray) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/World/WallFence")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([3] * len(tris))
    mesh.CreateFaceVertexIndicesAttr([int(i) for t in tris for i in t])
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])
    UsdGeom.Imageable(mesh.GetPrim()).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    mesh.GetPrim().CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set("none")
    stage.GetRootLayer().Save()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--height", type=float, default=FENCE_HEIGHT_M)
    parser.add_argument("--base-usd", default=None, help="wrapper to sublayer UNDER the fence (default: doors-open)")
    args = parser.parse_args(argv)

    from pxr import UsdGeom

    grid = load_npz(Path(args.grid))
    points, tris = boundary_quads(grid.grid, grid.origin_xy, grid.resolution_m, grid.floor_z, args.height)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.grid).parent
    fence = out_dir / "wall_fence.usd"
    write_usd(fence, points, tris)

    base = Path(args.base_usd) if args.base_usd else out_dir / "scene_doors_open.usd"
    if base.is_file():
        from pxr import Usd as _Usd

        src = _Usd.Stage.Open(str(base))
        wrapper_path = out_dir / "scene_fence.usd"
        if wrapper_path.exists():
            wrapper_path.unlink()
        wrapper = _Usd.Stage.CreateNew(str(wrapper_path))
        UsdGeom.SetStageMetersPerUnit(wrapper, UsdGeom.GetStageMetersPerUnit(src))
        UsdGeom.SetStageUpAxis(wrapper, UsdGeom.GetStageUpAxis(src))
        wrapper.GetRootLayer().subLayerPaths = [str(fence), str(base)]
        default_prim = src.GetDefaultPrim()
        if default_prim and default_prim.IsValid():
            wrapper.GetRootLayer().defaultPrim = default_prim.GetName()
        wrapper.GetRootLayer().Save()
        print(f"[fence] {len(points)} points, {len(tris)} triangles -> {fence}; wrapper {wrapper_path}")
    else:
        print(f"[fence] {len(points)} points, {len(tris)} triangles -> {fence} (no wrapper: {base} missing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
