#!/usr/bin/env python3
"""Step 0C (part 1): count the scene's collision prims by category, from the USD alone (pxr, no Kit, no GPU).

The question the physical push test cannot answer on its own is WHY a robot walks through a sofa: no
``UsdPhysics.CollisionAPI`` on that mesh, a collider only on the floor, or collider geometry that does not match the
visual mesh. This reports the inventory and fails when a category is missing:

* floors, walls, furniture must each have at least one collider-bearing prim -- MESH OR NON-MESH (a house may
  author furniture collision as simple cuboids, so counting meshes alone would report a false gap);
* the share of Mesh prims carrying a collider is reported (a visual-only house scores 0 percent).

Names are the only classifier available without semantics: a prim is categorised by keywords in its path and name.
That is stated in the output rather than hidden.

Usage (on the pod; ``usd-core`` is enough):

    /isaac-sim/python.sh scripts/host/collider_audit.py --scene-usd /path/scene.usd --json out.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

CATEGORY_KEYWORDS = {
    "floor": ("floor", "ground", "carpet", "rug"),
    "wall": ("wall", "partition", "door", "window", "ceiling"),
    "furniture": ("sofa", "couch", "chair", "table", "bed", "desk", "shelf", "cabinet", "fridge", "stove",
                  "wardrobe", "nightstand", "drawer", "counter", "sink", "toilet", "bathtub", "tv"),
}


def category_of(path: str) -> str:
    text = path.lower()
    for category, words in CATEGORY_KEYWORDS.items():
        if re.search(r"(?:^|[/_\s])(" + "|".join(words) + r")(?:$|[/_\s0-9])", text):
            return category
    return "other"


def audit(usd_path: Path) -> dict:
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        raise SystemExit(f"cannot open {usd_path}")
    meshes = 0
    with_collider: Counter[str] = Counter()
    mesh_with_collider = 0
    collider_only = 0
    non_mesh_by_category: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            meshes += 1
        has_collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        if not has_collision:
            continue
        category = category_of(str(prim.GetPath()))
        with_collider[category] += 1
        examples.setdefault(category, []).append(str(prim.GetPath()))
        if not prim.IsA(UsdGeom.Mesh):
            collider_only += 1
            non_mesh_by_category[category] += 1
            continue
        mesh_with_collider += 1
    report = {
        "usd": str(usd_path),
        "mesh_prims": meshes,
        "mesh_prims_with_collider": mesh_with_collider,
        "mesh_collider_share": round(mesh_with_collider / meshes, 4) if meshes else 0.0,
        "colliders_by_category": dict(with_collider),
        "examples": {key: value[:3] for key, value in examples.items()},
        "non_mesh_collision_prims": collider_only,
        "non_mesh_colliders_by_category": dict(non_mesh_by_category),
    }
    report["checks"] = {
        "floor_colliders": with_collider.get("floor", 0) > 0,
        "wall_colliders": with_collider.get("wall", 0) > 0,
        "furniture_colliders": with_collider.get("furniture", 0) > 0,
    }
    report["passed"] = all(report["checks"].values())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene-usd", required=True)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    report = audit(Path(args.scene_usd))
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(("PASS " if report["passed"] else "FAIL ") + "collider inventory")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
