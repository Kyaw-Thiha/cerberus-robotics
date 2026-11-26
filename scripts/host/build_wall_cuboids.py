#!/usr/bin/env python3
"""Build wall colliders as static CUBOID primitives from the non-inflated occupancy grid.

Why boxes and not the session-9 triangle fence: the grid-derived triangle mesh made PhysX eject the robot at
315 m/s at one open-floor point (identical across reboots and fence thicknesses). The scene's 33 furniture prims are
plain static cuboids with ``CollisionAPI`` and no rigid body, and they never eject anything -- so the walls are built
the same way: merge runs of blocked cells into maximal rectangles, make one ``UsdGeom.Cube`` per rectangle, no
rigid body, invisible to the renderer, bottom 3 cm above the floor so nothing is coplanar with it, contact offset
2 cm.

Two deliberate choices, both measurable:

* **Minimum thickness 0.10 m.** The house grid is 5 cm cells, so a one-cell wall would be a 5 cm slab -- thin enough
  for a fast body to tunnel between the contact offsets. Each rectangle is widened symmetrically to 0.10 m in any
  direction where it is thinner, intruding at most 2.5 cm into the free cell beside it (the planner's own 5 cm grid
  is coarser than that), which narrows a 0.90 m doorway to about 0.85 m.
* **Every blocked cell, walls and furniture footprints alike.** The grid does not label one from the other; boxes
  over furniture cells are static and duplicate the scene's own prims harmlessly, and leaving them out would leave
  gaps the planner believes are closed.

Usage::

    python3 scripts/host/build_wall_cuboids.py --grid <scene>/occupancy.npz --out-dir <scene>
    python3 scripts/host/build_wall_cuboids.py --check <scene>/wall_cuboids.usd
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.occupancy import BLOCKED, load_npz

WALL_HEIGHT_M = 2.0
BOTTOM_Z_M = 0.03
MIN_THICKNESS_M = 0.10
CONTACT_OFFSET_M = 0.02
REST_OFFSET_M = 0.0


def rectangles_from_grid(grid: np.ndarray, origin_xy, resolution_m: float, *,
                         min_thickness_m: float = 0.0) -> list[tuple[float, float, float, float]]:
    """Maximal rectangles (x0, y0, x1, y1) covering every blocked cell, in metres.

    Row runs first (maximal horizontal runs of blocked cells), then identical runs stacked in the next row grow the
    rectangle upward. That is O(cells) and gives a small set of boxes for long straight walls.
    """
    blocked = np.asarray(grid) == BLOCKED
    ny, nx = blocked.shape
    res = float(resolution_m)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    open_rects: dict[tuple[int, int], list[int]] = {}   # (ix0, ix1) -> [iy_start, iy_end_exclusive]
    done: list[tuple[int, int, int, int]] = []          # ix0, ix1, iy0, iy1
    for iy in range(ny):
        runs: list[tuple[int, int]] = []
        ix = 0
        while ix < nx:
            if not blocked[iy, ix]:
                ix += 1
                continue
            start = ix
            while ix < nx and blocked[iy, ix]:
                ix += 1
            runs.append((start, ix))
        next_open: dict[tuple[int, int], list[int]] = {}
        for run in runs:
            if run in open_rects:
                start_row = open_rects[run][0]
                next_open[run] = [start_row, iy + 1]
            else:
                next_open[run] = [iy, iy + 1]
        for run, span in open_rects.items():
            if run not in next_open:
                done.append((run[0], run[1], span[0], span[1]))
        open_rects = next_open
    for run, span in open_rects.items():
        done.append((run[0], run[1], span[0], span[1]))

    out: list[tuple[float, float, float, float]] = []
    for ix0, ix1, iy0, iy1 in done:
        x0, y0 = ox + ix0 * res, oy + iy0 * res
        x1, y1 = ox + ix1 * res, oy + iy1 * res
        if min_thickness_m > 0:
            grow_x = max(0.0, min_thickness_m - (x1 - x0)) / 2.0
            grow_y = max(0.0, min_thickness_m - (y1 - y0)) / 2.0
            x0, x1, y0, y1 = x0 - grow_x, x1 + grow_x, y0 - grow_y, y1 + grow_y
        out.append((round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)))
    return out


def write_usd(path: Path, rectangles: list[tuple[float, float, float, float]], *,
              bottom_z: float = BOTTOM_Z_M, height: float = WALL_HEIGHT_M,
              contact_offset: float = CONTACT_OFFSET_M, rest_offset: float = REST_OFFSET_M) -> int:
    """One invisible static Cube per rectangle, with CollisionAPI and no rigid body. Returns the prim count."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    holder = UsdGeom.Xform.Define(stage, "/World/WallCuboids")
    for index, (x0, y0, x1, y1) in enumerate(rectangles):
        prim = UsdGeom.Cube.Define(stage, f"/World/WallCuboids/wall_{index:04d}").GetPrim()
        cube = UsdGeom.Cube(prim)
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2.0, (y0 + y1) / 2.0, bottom_z + height / 2.0))
        xform.AddScaleOp().Set(Gf.Vec3f(float(x1 - x0), float(y1 - y0), float(height)))
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(prim)
        # PhysX contact/rest offsets: a 2 cm contact offset stops a fast body before its surface is reached
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(contact_offset))
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(rest_offset))
    stage.GetRootLayer().Save()
    assert holder  # the parent xform exists even when there are no rectangles
    return len(rectangles)


def check_usd(path: Path, *, bottom_z: float = BOTTOM_Z_M, height: float = WALL_HEIGHT_M,
              contact_offset: float = CONTACT_OFFSET_M) -> dict:
    """Re-read the layer and verify it is what the physics needs: cubes, collidable, static, correctly placed."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    cubes, problems = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Cube):
            continue
        cube = UsdGeom.Cube(prim)
        bbox = UsdGeom.BBoxCache(0.0, [UsdGeom.Tokens.default_])
        world = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        zmin, zmax = float(world.GetMin()[2]), float(world.GetMax()[2])
        entry = {
            "path": prim.GetPath().pathString,
            "size": float(cube.GetSizeAttr().Get() or 0.0),
            "collision": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
            "rigid_body": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
            "contact_offset": prim.GetAttribute("physxCollision:contactOffset").Get(),
            "z_min": round(zmin, 4), "z_max": round(zmax, 4),
        }
        if not entry["collision"]:
            problems.append(f"{entry['path']}: no CollisionAPI")
        if entry["rigid_body"]:
            problems.append(f"{entry['path']}: has a rigid body (walls must be static)")
        if abs(zmin - bottom_z) > 1e-3:
            problems.append(f"{entry['path']}: bottom {zmin:.4f} != {bottom_z}")
        if abs((zmax - zmin) - height) > 1e-3:
            problems.append(f"{entry['path']}: height {zmax - zmin:.4f} != {height}")
        if entry["contact_offset"] is None or abs(float(entry["contact_offset"]) - contact_offset) > 1e-6:
            problems.append(f"{entry['path']}: contact offset {entry['contact_offset']} != {contact_offset}")
        cubes.append(entry)
    return {"path": str(path), "cubes": len(cubes), "problems": problems, "passed": bool(cubes) and not problems,
            "sample": cubes[:3]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default=None, help="occupancy npz (non-inflated grid)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--check", default=None, help="verify an existing wall_cuboids.usd instead of writing one")
    parser.add_argument("--height", type=float, default=WALL_HEIGHT_M)
    parser.add_argument("--bottom", type=float, default=BOTTOM_Z_M)
    parser.add_argument("--min-thickness", type=float, default=MIN_THICKNESS_M)
    parser.add_argument("--contact-offset", type=float, default=CONTACT_OFFSET_M)
    parser.add_argument("--base-usd", default=None, help="scene layer to sublayer UNDER the cuboids")
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args(argv)

    if args.check:
        report = check_usd(Path(args.check), bottom_z=args.bottom, height=args.height,
                           contact_offset=args.contact_offset)
        text = json.dumps(report, indent=2) + "\n"
        if args.json_out:
            Path(args.json_out).write_text(text, encoding="utf-8")
        print(text)
        return 0 if report["passed"] else 1
    if not args.grid:
        parser.error("give --grid to build or --check to verify")

    from pxr import Usd, UsdGeom

    grid = load_npz(Path(args.grid))
    rectangles = rectangles_from_grid(grid.grid, grid.origin_xy, grid.resolution_m,
                                      min_thickness_m=args.min_thickness)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.grid).parent
    target = out_dir / "wall_cuboids.usd"
    count = write_usd(target, rectangles, bottom_z=args.bottom, height=args.height,
                      contact_offset=args.contact_offset)
    report = {"usd": str(target), "cubes": count, "rectangles": len(rectangles),
              "grid_resolution_m": grid.resolution_m, "bottom_z": args.bottom, "height": args.height,
              "min_thickness_m": args.min_thickness, "contact_offset": args.contact_offset,
              "check": check_usd(target, bottom_z=args.bottom, height=args.height,
                                 contact_offset=args.contact_offset)}

    base = Path(args.base_usd) if args.base_usd else out_dir / "scene_doors_open.usd"
    if base.is_file():
        src = Usd.Stage.Open(str(base))
        wrapper_path = out_dir / "scene_cuboids.usd"
        if wrapper_path.exists():
            wrapper_path.unlink()
        wrapper = Usd.Stage.CreateNew(str(wrapper_path))
        UsdGeom.SetStageMetersPerUnit(wrapper, UsdGeom.GetStageMetersPerUnit(src))
        UsdGeom.SetStageUpAxis(wrapper, UsdGeom.GetStageUpAxis(src))
        wrapper.GetRootLayer().subLayerPaths = [str(target), str(base)]
        default_prim = src.GetDefaultPrim()
        if default_prim and default_prim.IsValid():
            wrapper.GetRootLayer().defaultPrim = default_prim.GetName()
        wrapper.GetRootLayer().Save()
        report["wrapper"] = str(wrapper_path)
    else:
        report["wrapper"] = None
        report["wrapper_note"] = f"no base layer at {base}: cuboids written alone"
    text = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["check"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
