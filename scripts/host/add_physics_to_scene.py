#!/usr/bin/env python3
"""Add physics to scene objects that only have a render mesh (the GRScenes household answer, in code).

Session 17 item 3c measured the gap: 187 graspable-size meshes at counter height in the household scene, and **none of
them had a collision API, a rigid body, a mass, friction or a joint**. This script is the "could a small script add it?"
answer made concrete: for each object it writes the four things a PhysX rigid body needs and nothing else.

    python3 scripts/host/add_physics_to_scene.py --scene IN.usd --out OUT.usd --object /Root/.../bowl_01 \
        --mass 0.35 --shape convex --static-friction 0.6 --dynamic-friction 0.5

    # every mesh under a prim, one call, default masses by size
    python3 scripts/host/add_physics_to_scene.py --scene IN.usd --out OUT.usd --under /Root/Kitchen --all-meshes

What it does NOT do, deliberately: it does not invent joint limits or mass distributions for drawers and doors. An
articulated prop needs a joint axis, a limit and an anchor that matches the visible hinge; guessing those is how a door
ends up flying off. `--report-articulation` lists what a scene actually has so that is a measurement, not an assumption.
"""
from __future__ import annotations

import argparse
import sys


def _pxr():
    """The USD modules this script needs; PhysxSchema is optional (it ships with Isaac Sim, not with plain USD)."""
    try:
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
    except ImportError as exc:  # pragma: no cover - only runs inside a USD-capable interpreter
        raise SystemExit(f"add_physics_to_scene: pxr is required ({exc})") from exc
    try:
        from pxr import PhysxSchema
    except ImportError:  # plain USD: the sleep-threshold tweak is skipped, the four required APIs are not
        PhysxSchema = None
    return Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics


def mesh_world_bounds(prim, usd_geom, gf):
    """Axis-aligned bounds of a mesh in world units, or None when the mesh has no points."""
    bbox_cache = usd_geom.BBoxCache(0, [usd_geom.Tokens.default_])
    box = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
    lo, hi = box.GetMin(), box.GetMax()
    if not all(abs(v) < 1e9 for v in list(lo) + list(hi)):
        return None
    return lo, hi


def default_mass(size_m: float) -> float:
    """A plausible mass from the largest dimension: a 10 cm prop ~0.3 kg, a 40 cm prop ~2 kg (linear in size^2)."""
    size = max(size_m, 0.02)
    return round(min(max(3.0 * size * size, 0.05), 8.0), 3)


def add_rigid_body(stage, prim, mass, shape, static_friction, dynamic_friction, restitution):
    _gf, physx_schema, _usd, _usd_geom, UsdPhysics = _pxr()

    # 1. collision. 'convex' (convexHull) keeps a cup's shape; 'box' is cheaper and matches a counter appliance better.
    if not prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(prim)
    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(prim) if shape == "convex" else None
    if mesh_collision is not None:
        mesh_collision.CreateApproximationAttr().Set(UsdPhysics.Tokens.convexHull)
    # 2. rigid body so PhysX simulates it at all
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(prim)
    # 3. mass: an explicit mass rather than a guessed density, so the number in the report is the number in the sim
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr().Set(float(mass))
    # 4. friction and restitution on the material a contact uses
    material = UsdPhysics.MaterialAPI.Apply(prim)
    material.CreateStaticFrictionAttr().Set(float(static_friction))
    material.CreateDynamicFrictionAttr().Set(float(dynamic_friction))
    material.CreateRestitutionAttr().Set(float(restitution))
    # PhysX needs to know the object may move, and a sleep threshold keeps idle props from jittering on a counter
    if physx_schema is not None:
        physx_api = physx_schema.PhysxRigidBodyAPI.Apply(prim)
        physx_api.CreateSleepThresholdAttr().Set(0.0)
    return prim.GetPath().pathString


def report_articulation(stage, usd_geom, UsdPhysics) -> dict:
    """What the scene really has: rigid bodies, collisions, masses, friction, joints, articulations."""
    counts = {"meshes": 0, "collision": 0, "rigid_body": 0, "mass": 0, "friction": 0, "joints": 0, "articulations": 0}
    for prim in stage.Traverse():
        if prim.IsA(usd_geom.Mesh):
            counts["meshes"] += 1
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            counts["collision"] += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            counts["rigid_body"] += 1
        if prim.HasAPI(UsdPhysics.MassAPI):
            counts["mass"] += 1
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            counts["friction"] += 1
        if prim.IsA(UsdPhysics.Joint):
            counts["joints"] += 1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            counts["articulations"] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="source USD")
    parser.add_argument("--out", help="destination USD (default: in place)")
    parser.add_argument("--object", action="append", default=[], help="prim path to give physics (repeatable)")
    parser.add_argument("--under", default=None, help="give physics to every mesh under this prim path")
    parser.add_argument("--all-meshes", action="store_true", help="with --under, take every mesh (else direct children)")
    parser.add_argument("--mass", type=float, default=None, help="fixed mass kg (default: from the object's size)")
    parser.add_argument("--shape", default="convex", choices=("convex", "box", "none"))
    parser.add_argument("--static-friction", type=float, default=0.6)
    parser.add_argument("--dynamic-friction", type=float, default=0.5)
    parser.add_argument("--restitution", type=float, default=0.0)
    parser.add_argument("--report-articulation", action="store_true", help="count physics API usage and exit")
    args = parser.parse_args(argv)

    Gf, _physx, Usd, UsdGeom, UsdPhysics = _pxr()
    stage = Usd.Stage.Open(args.scene)
    if stage is None:
        raise SystemExit(f"add_physics_to_scene: cannot open {args.scene}")

    if args.report_articulation:
        counts = report_articulation(stage, UsdGeom, UsdPhysics)
        for key, value in counts.items():
            print(f"{key}: {value}")
        return 0

    targets = list(args.object)
    if args.under:
        root = stage.GetPrimAtPath(args.under)
        if not root:
            raise SystemExit(f"add_physics_to_scene: no prim at {args.under}")
        scope = Usd.PrimRange(root) if args.all_meshes else root.GetChildren()
        targets += [p.GetPath().pathString for p in scope if p.IsA(UsdGeom.Mesh)]

    done = []
    for path in targets:
        prim = stage.GetPrimAtPath(path)
        if not prim:
            print(f"skip {path}: no such prim")
            continue
        mass = args.mass
        if mass is None:
            bounds = mesh_world_bounds(prim, UsdGeom, Gf)
            size = float(max(bounds[1] - bounds[0])) if bounds else 0.1
            mass = default_mass(size)
        done.append(add_rigid_body(stage, prim, mass, args.shape, args.static_friction, args.dynamic_friction,
                                   args.restitution))
        print(f"physics: {path} mass={mass} kg shape={args.shape}")

    out = args.out or args.scene
    stage.GetRootLayer().Save() if out == args.scene else stage.Export(out)
    print(f"wrote {out} ({len(done)} prims)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
