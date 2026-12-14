"""Collider shape choice and the pxr geometry reads it needs.

Approximations are UsdPhysics.MeshCollisionAPI tokens so PhysX cooks at load time; no external convex-decomposition
library is needed. The decision uses the bounding box and the mesh-volume-to-bound ratio, with a per-category hint
from ``configs/physics/physics_catalog.yaml`` taking precedence (a cup is a cup even when its mesh is thick).
"""

from __future__ import annotations

from dataclasses import dataclass

APPROXIMATIONS = ("box", "convexHull", "convexDecomposition")


@dataclass(frozen=True)
class ShapeDecision:
    approximation: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"approximation": self.approximation, "reason": self.reason}


def decide_shape(
    category: str,
    dims: tuple[float, float, float],
    fill_ratio: float,
    rules: dict,
    catalog: dict,
) -> ShapeDecision:
    """Pick box / convexHull / convexDecomposition deterministically.

    ``dims`` are metres (world bounding box), ``fill_ratio`` is mesh volume / bounding-box volume in [0, 1].
    """
    hint = (catalog.get("categories", {}).get(category, {}) or {}).get("collider_hint")
    if hint in APPROXIMATIONS:
        return ShapeDecision(str(hint), f"category hint in physics_catalog.yaml ({category})")
    box_fill = float(rules.get("box_fill_ratio", 0.55))
    box_max = float(rules.get("box_max_extent_m", 0.35))
    convex_fill = float(rules.get("convex_fill_ratio", 0.25))
    largest = max(dims) if dims else 0.0
    if fill_ratio >= box_fill and largest <= box_max:
        return ShapeDecision("box", f"fills {fill_ratio:.2f} of its bbox and is <= {box_max:g} m")
    if fill_ratio >= convex_fill:
        return ShapeDecision("convexHull", f"fills {fill_ratio:.2f} of its bbox (compact)")
    return ShapeDecision(
        "convexDecomposition", f"fills only {fill_ratio:.2f} of its bbox (thin, hollow or handled)"
    )


def mesh_world_geometry(prim, time=None) -> dict | None:
    """World-space points, topology and bbox of one mesh prim. None when the prim is not a mesh or has no points."""
    from pxr import (  # local: the shape rules stay importable without usd-core
        Gf,
        Usd,
        UsdGeom,
    )

    if time is None:
        time = Usd.TimeCode.Default()
    if not prim.IsA(UsdGeom.Mesh):
        return None
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get(time)
    counts = mesh.GetFaceVertexCountsAttr().Get(time)
    indices = mesh.GetFaceVertexIndicesAttr().Get(time)
    if not points or not counts or not indices:
        return None
    xform: Gf.Matrix4d = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
    world = [xform.Transform(Gf.Vec3d(p)) for p in points]
    lo = [min(p[i] for p in world) for i in range(3)]
    hi = [max(p[i] for p in world) for i in range(3)]
    return {
        "points": [(p[0], p[1], p[2]) for p in world],
        "counts": list(counts),
        "indices": list(indices),
        "bbox_min": tuple(lo),
        "bbox_max": tuple(hi),
        "dims": tuple(hi[i] - lo[i] for i in range(3)),
    }


def world_bbox(prim, time=None) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """World-space bbox of any imageable prim (meshes included)."""
    from pxr import Usd, UsdGeom

    if time is None:
        time = Usd.TimeCode.Default()
    try:
        bound = UsdGeom.Imageable(prim).ComputeWorldBound(time, UsdGeom.Tokens.default_)
    except Exception:  # noqa: BLE001 - a prim without geometry has no bound
        return None
    if not bound or bound.GetBox().IsEmpty():
        return None
    box = bound.GetBox()
    lo = box.GetMin()
    hi = box.GetMax()
    return (tuple(lo), tuple(hi))


def mesh_descendants(prim, limit: int = 64) -> list:
    """Mesh prims under ``prim`` (instance proxies traversed); the prim itself when it is a mesh."""
    from pxr import Usd, UsdGeom

    meshes: list[Usd.Prim] = []
    if prim.IsA(UsdGeom.Mesh):
        meshes.append(prim)
    predicate = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    for child in Usd.PrimRange(prim, predicate):
        if child == prim or not child.IsA(UsdGeom.Mesh):
            continue
        meshes.append(child)
        if len(meshes) >= limit:
            break
    return meshes
