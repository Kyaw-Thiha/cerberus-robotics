#!/usr/bin/env python3
"""Give every WALL visual mesh a triangle-mesh collider, in a layer above the scene (scene-prep step).

Session 6 measured that the navigation variant let 4 of 6 physical wall approaches go THROUGH the wall: the
collision prims it ships do not cover the wall meshes the renderer draws. This script makes the drawn wall the
collided wall:

* select every prim that is a ``UsdGeom.Mesh``, is active, and is wall or door/window STRUCTURE (``wall``, ``jamb``,
  ``frame``, ``casing``) - the doors-open layer deactivates door panels, so those must not be re-collided, and jambs
  must be, because the grid-derived cuboids missed thin jambs (session 16 item 3);
* write ``wall_colliders.usda``: for each, ``over`` with ``PhysicsCollisionAPI`` + ``PhysicsMeshCollisionAPI`` and
  ``physics:approximation = "none"`` (exact triangle mesh, no convex hull approximation);
* write ``scene_walls_colliders.usd``: a wrapper that sublayers that override ABOVE the input stage, ready for
  ``CERBERUS_SCENE_USD_OVERRIDE`` (same mechanism as the materials preview and the doors override).

``--check`` re-opens the composed wrapper and fails (exit 1) if any selected wall mesh lacks the collision APIs, so
the regression is testable without physics.

Run it BEFORE the occupancy grid, scan proxies and the render, so the planner, the sensors and PhysX see one scene.

Usage:
  python3 scripts/host/author_wall_colliders.py --usd <scene>/scene_doors_open.usd --apply
  python3 scripts/host/author_wall_colliders.py --usd <scene>/scene_walls_colliders.usd --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_worlds.wall_structure import is_wall_structure_mesh


def is_wall_mesh(path: str, type_name: str, *, active: bool = True) -> bool:
    """The selection rule (shared with the penetration audit so the collided wall and the measured wall agree):
    walls and door/window jambs, frames and casings; door panels and glass are excluded."""
    return is_wall_structure_mesh(path, type_name, active=active)


def select_wall_meshes(stage) -> list:

    chosen = []
    for prim in stage.Traverse():
        if is_wall_mesh(str(prim.GetPath()), str(prim.GetTypeName()), active=bool(prim.IsActive())):
            chosen.append(prim)
    return chosen


def apply_colliders(stage, paths) -> int:
    """Author the collision APIs as overrides on ``stage`` (which is the new layer's own stage)."""
    from pxr import Sdf, UsdPhysics

    count = 0
    for path in paths:
        over = stage.OverridePrim(path)
        UsdPhysics.CollisionAPI.Apply(over)
        UsdPhysics.MeshCollisionAPI.Apply(over)
        attr = over.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token)
        attr.Set("none")
        count += 1
    stage.GetRootLayer().Save()
    return count


def check_layer(wrapper_path: Path) -> list[str]:
    """Problems found by re-opening the composed stage; empty means every wall mesh is a collider."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(wrapper_path))
    if not stage:
        return [f"cannot open {wrapper_path}"]
    problems = []
    selected = select_wall_meshes(stage)
    for prim in selected:
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            problems.append(f"no PhysicsCollisionAPI: {prim.GetPath()}")
        if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            problems.append(f"no PhysicsMeshCollisionAPI: {prim.GetPath()}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--json", default=None, help="report path")
    args = parser.parse_args(argv)

    from pxr import Sdf, Usd

    src = Path(args.usd).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else src.parent

    if args.check:
        problems = check_layer(src)
        print(json.dumps({"checked": str(src), "problems": problems[:20], "count": len(problems)}, indent=2))
        return 0 if not problems else 1

    stage = Usd.Stage.Open(str(src))
    if not stage:
        print(f"cannot open {src}", file=sys.stderr)
        return 2
    walls = select_wall_meshes(stage)
    report = {"source": str(src), "wall_meshes": len(walls),
              "paths": [str(p.GetPath()) for p in walls[:20]]}
    print(json.dumps(report, indent=2))
    if not args.apply:
        return 0 if walls else 2

    layer_path = out_dir / "wall_colliders.usda"
    layer = Sdf.Layer.CreateNew(str(layer_path))
    layer.Save()
    layer_stage = Usd.Stage.Open(str(layer_path))
    count = apply_colliders(layer_stage, [prim.GetPath() for prim in walls])

    wrapper_path = out_dir / "scene_walls_colliders.usd"
    if wrapper_path.exists():
        wrapper_path.unlink()
    from pxr import UsdGeom

    wrapper_stage = Usd.Stage.CreateNew(str(wrapper_path))
    UsdGeom.SetStageMetersPerUnit(wrapper_stage, UsdGeom.GetStageMetersPerUnit(stage))
    UsdGeom.SetStageUpAxis(wrapper_stage, UsdGeom.GetStageUpAxis(stage))  # without this the stage reads Y-up
    wrapper_stage.GetRootLayer().subLayerPaths = [str(layer_path), str(src)]
    default_prim = stage.GetDefaultPrim()
    if default_prim and default_prim.IsValid():
        wrapper_stage.GetRootLayer().defaultPrim = default_prim.GetName()
    wrapper_stage.GetRootLayer().Save()
    report.update({"applied": count, "layer": str(layer_path), "wrapper": str(wrapper_path)})

    problems = check_layer(wrapper_path)
    report["check_problems"] = problems[:20]
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "paths"}, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
