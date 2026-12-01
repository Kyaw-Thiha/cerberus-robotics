#!/usr/bin/env python3
"""Which visible meshes sit next to a point in the scene, and which of them carry a collider?

Session 17 item 2 needs the question "is the wall the camera draws the wall physics collides?" answered per prim
instead of by eye. The two sets are produced by two different rules:

* the collider author (``scripts/host/author_wall_colliders.py``) collides meshes that match
  ``common.cerberus_worlds.wall_structure.is_wall_structure_mesh`` (a path that contains ``wall``, or a door/window
  jamb/frame/casing/threshold), with exact triangle colliders (``approximation = "none"``);
* the renderer draws every active mesh, whatever it is called.

So a mesh drawn next to the robot that the rule does not match is a wall the robot can pass through. This prints, for
every mesh whose world bounding box comes within ``--radius`` of ``--xy``: the prim path, its type, whether the wall
rule selects it, whether it carries ``PhysicsCollisionAPI``, and its world-space z extent in metres.

    python3 scripts/host/scene_prims_near.py --usd <scene>/scene_walls_colliders.usd --xy -5.36,0.164 --radius 1.2

Runs inside the Isaac container (needs ``pxr``). Read-only: it opens the stage and prints, and writes JSON with
``--json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", required=True, help="composed scene USD (the one the simulator opens)")
    parser.add_argument("--xy", required=True, help="x,y in the scene frame")
    parser.add_argument("--radius", type=float, default=1.2, help="only meshes whose bbox comes this close to xy")
    parser.add_argument("--json", default=None, help="write the full list here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from pxr import Usd, UsdGeom, UsdPhysics

    from common.cerberus_worlds.wall_structure import is_wall_structure_mesh

    x, y = (float(v) for v in args.xy.split(","))
    stage = Usd.Stage.Open(args.usd)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        lo, hi = box.GetMin(), box.GetMax()
        dx = max(lo[0] - x, 0.0, x - hi[0])
        dy = max(lo[1] - y, 0.0, y - hi[1])
        if math.hypot(dx, dy) > args.radius:
            continue
        collided = bool(prim.HasAPI(UsdPhysics.CollisionAPI))
        active = bool(prim.IsActive())
        selected = is_wall_structure_mesh(str(prim.GetPath()), str(prim.GetTypeName()), active=active)
        rows.append({"path": str(prim.GetPath()), "type": str(prim.GetTypeName()), "active": active,
                     "wall_rule_selects": selected, "has_collision_api": collided,
                     "z_min_m": round(float(lo[2]), 3), "z_max_m": round(float(hi[2]), 3),
                     "xy_gap_m": round(math.hypot(dx, dy), 3)})
    rows.sort(key=lambda r: r["xy_gap_m"])
    misses = [r for r in rows if r["active"] and not r["has_collision_api"]]
    print(f"{len(rows)} mesh prim(s) within {args.radius} m of ({x}, {y}); "
          f"{len(misses)} of them ACTIVE and WITHOUT a collider")
    print(f"{'xy gap':>7} {'z range m':>15}  {'rule':>5} {'collide':>7}  path")
    for r in rows:
        print(f"{r['xy_gap_m']:7.3f} {r['z_min_m']:7.3f}-{r['z_max_m']:6.3f}  "
              f"{r['wall_rule_selects']!s:>5} {r['has_collision_api']!s:>7}  {r['path']}")
    if args.json:
        Path(args.json).write_text(json.dumps({"usd": args.usd, "xy": [x, y], "radius_m": args.radius,
                                               "meshes": rows}, indent=1) + "\n")
    return 1 if misses else 0


if __name__ == "__main__":
    raise SystemExit(main())
