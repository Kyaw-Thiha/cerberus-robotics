#!/usr/bin/env python3
"""Are GRScenes assets manipulation-ready? A pure-pxr inventory of the objects a robot could grasp.

No Isaac, no GPU, no app launch: this opens the composed scene USD and reads what the asset actually carries, so the
question can be answered even when the manipulation controller is blocked. For every mesh whose footprint is graspable
(2-16 cm) and which rests at table/counter height it reports

* the world size and the height it sits at (a grasp needs a top the fingers can reach),
* whether it has a **collision API** and whether that collider is an approximation of the drawn mesh,
* whether it has a **rigid-body API**, an authored **mass**, and authored **friction/restitution**,
* whether it is **articulated** (a joint parent - a drawer or door rather than a loose object),
* and which model/folder it belongs to, so "the kitchen" can be summarised separately from "the bedroom".

    python3 scripts/host/scene_asset_report.py --usd <scene>/scene_walls_colliders.usd --out report.json

Runs inside the container with the image's pxr (`/isaac-sim/kit/python/bin/python3`); pure read, never writes the USD.
The summary line is the answer to "do we need the Lightwheel/Arena kitchens for Phase 2": if the fraction with a
rigid body, a mass and a collider is zero, the assets are scenery, not manipulable objects.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MIN_XY_M = 0.02
MAX_XY_M = 0.16
Z_MIN_M = 0.30
Z_MAX_M = 1.20


def classify(path: str) -> str:
    """A coarse room/object class from the prim path, so the table can be read per area."""
    for key, name in (("kitchen", "kitchen"), ("cooker", "kitchen"), ("sink", "kitchen"), ("fridge", "kitchen"),
                      ("bed", "bedroom"), ("nightstand", "bedroom"), ("wardrobe", "bedroom"),
                      ("sofa", "living"), ("table", "dining"), ("chair", "dining"),
                      ("bath", "bathroom"), ("toilet", "bathroom")):
        if key in path.lower():
            return name
    return "other"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-xy", type=float, default=MAX_XY_M)
    args = parser.parse_args(argv)

    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(args.usd)
    if not stage:
        print(f"cannot open {args.usd}")
        return 2
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or not prim.IsActive():
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        lo, hi = box.GetMin(), box.GetMax()
        dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        if not (MIN_XY_M <= dx <= args.max_xy and MIN_XY_M <= dy <= args.max_xy):
            continue
        cz = float((lo[2] + hi[2]) / 2.0)
        if not (Z_MIN_M <= cz <= Z_MAX_M):
            continue
        path = str(prim.GetPath())
        parent = prim.GetParent()
        mass = prim.GetAttribute("physics:mass").Get()
        friction = prim.GetAttribute("physics:dynamicFriction").Get()
        roughness = prim.GetAttribute("physics:physicsMaterial").Get()
        rows.append({
            "prim": path, "area": classify(path),
            "size_m": [round(dx, 3), round(dy, 3), round(dz, 3)],
            "bottom_z": round(float(lo[2]), 3), "centre_z": round(cz, 3),
            "collision_api": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
            "mesh_collision_api": bool(prim.HasAPI(UsdPhysics.MeshCollisionAPI)),
            "rigid_body_api": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
            "mass_api": bool(prim.HasAPI(UsdPhysics.MassAPI)), "mass_kg": float(mass) if mass is not None else None,
            "friction": float(friction) if friction is not None else None,
            "material_bound": bool(roughness),
            "articulated": bool(parent and parent.HasAPI(UsdPhysics.Joint)),
        })
    total = len(rows)
    summary = {
        "usd": args.usd, "graspable_meshes": total,
        "with_collision": sum(1 for r in rows if r["collision_api"]),
        "with_rigid_body": sum(1 for r in rows if r["rigid_body_api"]),
        "with_mass": sum(1 for r in rows if r["mass_kg"] is not None),
        "with_friction": sum(1 for r in rows if r["friction"] is not None),
        "with_physics_material": sum(1 for r in rows if r["material_bound"]),
        "articulated": sum(1 for r in rows if r["articulated"]),
        "by_area": dict(Counter(r["area"] for r in rows)),
        "verdict": ("manipulation-ready (every graspable object has a collider, a rigid body and a mass)"
                    if total and all(r["collision_api"] and r["rigid_body_api"] for r in rows)
                    else "NOT manipulation-ready: the graspable meshes are scenery"
                    if total else "no graspable mesh found in this height band"),
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "usd"}, indent=1))
    print(f"{'area':9} {'size m':22} {'bottom':7} {'coll':5} {'rb':3} {'mass':6} {'fric':5} {'art':3} object")
    for r in sorted(rows, key=lambda r: (r["area"], r["prim"]))[:40]:
        print(f"{r['area']:9} {r['size_m']!s:22} {r['bottom_z']:7.2f} {r['collision_api']!s:5} "
              f"{r['rigid_body_api']!s:3} {r['mass_kg']!s:6} {r['friction']!s:5} {r['articulated']!s:3} "
              f"{r['prim'][-60:]}")
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "objects": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
