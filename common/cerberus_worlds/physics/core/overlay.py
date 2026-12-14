"""Write ``physics_overlay.usda``: over specs on existing prim paths, source files untouched.

The overlay is added as a stronger sublayer by the loader (and by the CPU validator). It contains:

* one over spec per target root: ``PhysicsRigidBodyAPI`` + ``PhysicsMassAPI`` and an assigned mass;
* one over spec per collider mesh: ``PhysicsCollisionAPI`` + ``PhysicsMeshCollisionAPI`` with an approximation token;
* a material prim per category with friction/restitution, bound to the colliders;
* ``instanceable = false`` over specs on any instance root that a target sits under, because an instance proxy cannot
  be edited and its colliders would otherwise be authored into the shared prototype.

Everything here obeys one rule: the source scene and model files are never modified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from . import mass as mass_mod
from . import shapes as shapes_mod
from .targets import Target

MATERIAL_ROOT = "/CerberusPhysics/Materials"


@dataclass
class Binding:
    target: Target
    mass: dict
    shape: dict
    collider_paths: list[str]
    body_path: str
    existing_body: bool
    material_path: str
    instance_roots_cleared: list[str]
    mesh_volume_m3: float
    dims_m: tuple[float, float, float]
    fill_ratio: float

    def as_dict(self) -> dict:
        return {
            **self.target.as_dict(),
            "mass": self.mass,
            "shape": self.shape,
            "colliders": self.collider_paths,
            "body_path": self.body_path,
            "existing_body": self.existing_body,
            "material": self.material_path,
            "instance_roots_cleared": self.instance_roots_cleared,
            "mesh_volume_m3": round(self.mesh_volume_m3, 9),
            "dims_m": [round(v, 4) for v in self.dims_m],
            "fill_ratio": round(self.fill_ratio, 4),
        }


@dataclass
class Plan:
    bindings: list[Binding] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    collider_total: int = 0
    captured_total: int = 0

    def as_dict(self) -> dict:
        return {
            "bindings": [b.as_dict() for b in self.bindings],
            "skipped": self.skipped,
            "collider_total": self.collider_total,
            "captured_total": self.captured_total,
        }


def _instance_root_of(stage: Usd.Stage, prim: Usd.Prim) -> str | None:
    """Nearest ancestor (or the prim itself) that is instanceable; None when the prim is editable as-is."""
    current = prim
    while current and current.IsValid():
        if current.IsInstanceable():
            return str(current.GetPath())
        current = current.GetParent()
    return None


def _ancestor_has_rigid_body(prim: Usd.Prim) -> str | None:
    parent = prim.GetParent()
    while parent and parent.IsValid():
        if parent.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(parent.GetPath())
        parent = parent.GetParent()
    return None


def plan_scene(
    stage: Usd.Stage,
    targets: list[Target],
    catalog: dict,
    manipulation: dict,
) -> Plan:
    """Decide, per target, whether it is bindable and with what numbers. Pure read: no layer is modified."""
    plan = Plan()
    payload_clamp = float(manipulation.get("payload", {}).get("max_object_mass_kg", 2.0))
    band = manipulation.get("size_band", {}) or {}
    min_extent = float(band.get("min_extent_m", 0.02))
    max_extent = float(band.get("max_extent_m", 0.6))
    budget = int((manipulation.get("collider_budget", {}) or {}).get("max_colliders_per_scene", 6000))
    shape_rules = (manipulation.get("shapes", {}) or {})

    for target in targets:
        if target.kind != "rigid":
            plan.skipped.append({**target.as_dict(), "reason": f"kind={target.kind}: counted, not bound"})
            continue
        prim = stage.GetPrimAtPath(target.prim_path)
        if not prim or not prim.IsValid():
            plan.skipped.append({**target.as_dict(), "reason": "prim not found on the composed stage"})
            continue
        existing = _ancestor_has_rigid_body(prim)
        if existing:
            plan.skipped.append(
                {**target.as_dict(), "reason": f"inside existing rigid body {existing} (nested bodies are illegal)"}
            )
            continue
        body_prim = prim
        existing_body = bool(prim.HasAPI(UsdPhysics.RigidBodyAPI))
        shipped_bodies = [
            child
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))
            if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if not existing_body and len(shipped_bodies) == 1:
            body_prim = shipped_bodies[0]
            existing_body = True
        elif not existing_body and len(shipped_bodies) > 1:
            plan.skipped.append(
                {
                    **target.as_dict(),
                    "reason": (
                        f"{len(shipped_bodies)} shipped rigid bodies under this target "
                        "(articulated-looking); refusing to guess which one to bind"
                    ),
                }
            )
            continue
        meshes = shapes_mod.mesh_descendants(body_prim)
        if not meshes:
            plan.skipped.append({**target.as_dict(), "reason": "no mesh descendant to carry a collider"})
            continue
        if plan.collider_total + len(meshes) > budget:
            plan.skipped.append(
                {
                    **target.as_dict(),
                    "reason": f"collider budget {budget} reached ({plan.collider_total} authored)",
                }
            )
            continue

        volumes = 0.0
        lo = [float("inf")] * 3
        hi = [float("-inf")] * 3
        usable_meshes = []
        for mesh_prim in meshes:
            geometry = shapes_mod.mesh_world_geometry(mesh_prim)
            if not geometry:
                continue
            usable_meshes.append(mesh_prim)
            volumes += mass_mod.volume_from_polygons(
                geometry["points"], geometry["counts"], geometry["indices"]
            ) * float(stage.GetMetadata("metersPerUnit") or 1.0) ** 3
            for axis in range(3):
                lo[axis] = min(lo[axis], geometry["bbox_min"][axis])
                hi[axis] = max(hi[axis], geometry["bbox_max"][axis])
        if not usable_meshes:
            plan.skipped.append({**target.as_dict(), "reason": "mesh prims carry no point data"})
            continue
        dims = tuple((hi[i] - lo[i]) * float(stage.GetMetadata("metersPerUnit") or 1.0) for i in range(3))
        largest = max(dims) if dims else 0.0
        if largest < min_extent:
            plan.skipped.append(
                {**target.as_dict(), "reason": f"largest extent {largest:.3f} m < size band {min_extent:g} m"}
            )
            continue
        if largest > max_extent:
            plan.skipped.append(
                {**target.as_dict(), "reason": f"largest extent {largest:.3f} m > size band {max_extent:g} m"}
            )
            continue
        bbox_volume = max(1e-12, dims[0] * dims[1] * dims[2])
        fill = volumes / bbox_volume
        decision = shapes_mod.decide_shape(target.category, dims, fill, shape_rules, catalog)
        mass_info = mass_mod.estimate_mass(volumes, target.category, catalog, payload_clamp)
        instance_root = _instance_root_of(stage, prim)
        plan.bindings.append(
            Binding(
                target=target,
                mass=mass_info,
                shape=decision.as_dict(),
                collider_paths=[str(p.GetPath()) for p in usable_meshes],
                body_path=str(body_prim.GetPath()),
                existing_body=existing_body,
                material_path=f"{MATERIAL_ROOT}/{target.category}",
                instance_roots_cleared=[instance_root] if instance_root else [],
                mesh_volume_m3=volumes,
                dims_m=tuple(float(v) for v in dims),
                fill_ratio=fill,
            )
        )
        plan.collider_total += len(usable_meshes)
        plan.captured_total += 1
    return plan


def scene_root_layer(scene_path: str | Path) -> Sdf.Layer:
    layer = Sdf.Layer.FindOrOpen(str(scene_path))
    if layer is None:
        raise RuntimeError(f"cannot open scene layer {scene_path}")
    return layer


def open_with_overlay(scene_path: str | Path, overlay_path: str | Path) -> Usd.Stage:
    """Compose ``overlay`` over ``scene``, in memory (no file is written).

    The overlay has to be stronger than the scene's ROOT layer, not merely its strongest sublayer: the scene root
    layer authors explicit ``apiSchemas`` lists (e.g. ``[SemanticsAPI]``) on the very meshes we need to give colliders
    to, and an explicit list in a stronger layer erases weaker prepends. So the composition root is an anonymous
    layer whose subLayers are ``[overlay, scene]`` (strongest first). Loaders must do the same.
    """
    root = Sdf.Layer.CreateAnonymous("cerberus_physics_binding.usda")
    root.subLayerPaths = [str(Path(overlay_path).resolve()), str(Path(scene_path).resolve())]
    stage = Usd.Stage.Open(root)
    if stage is None:
        raise RuntimeError(f"cannot compose {scene_path} + {overlay_path}")
    return stage


def write_overlay(
    out_path: str | Path,
    scene_path: str | Path,
    plan: Plan,
    catalog: dict,
) -> dict:
    """Author the overlay and return a summary of what was written.

    Two passes: first the ``instanceable = false`` specs, saved, so the second pass sees real prims instead of instance
    proxies; then the bodies, colliders and materials, authored through USD APIs with the overlay layer as edit target.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(out_path))
    if layer is None:
        raise RuntimeError(f"cannot create overlay layer {out_path}")

    instance_roots = sorted({path for b in plan.bindings for path in b.instance_roots_cleared})
    for prim_path in instance_roots:
        spec = Sdf.CreatePrimInLayer(layer, prim_path)
        spec.specifier = Sdf.SpecifierOver
        spec.SetInfo("instanceable", False)
    layer.Save()

    stage = open_with_overlay(scene_path, out_path)
    stage.SetEditTarget(Usd.EditTarget(layer))

    materials: dict[str, UsdShade.Material] = {}
    categories = sorted({b.target.category for b in plan.bindings})
    UsdGeom.Scope.Define(stage, "/CerberusPhysics")
    UsdGeom.Scope.Define(stage, MATERIAL_ROOT)
    defaults = catalog.get("defaults", {}) or {}
    for category in categories:
        entry = catalog.get("categories", {}).get(category, {}) or {}
        static = float(entry.get("static_friction", defaults.get("static_friction", 0.6)))
        dynamic = float(entry.get("dynamic_friction", defaults.get("dynamic_friction", 0.5)))
        restitution = float(entry.get("restitution", defaults.get("restitution", 0.05)))
        material = UsdShade.Material.Define(stage, f"{MATERIAL_ROOT}/{category}")
        UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        material.GetPrim().CreateAttribute("physics:staticFriction", Sdf.ValueTypeNames.Float).Set(static)
        material.GetPrim().CreateAttribute("physics:dynamicFriction", Sdf.ValueTypeNames.Float).Set(dynamic)
        material.GetPrim().CreateAttribute("physics:restitution", Sdf.ValueTypeNames.Float).Set(restitution)
        materials[category] = material

    for binding in plan.bindings:
        prim = stage.GetPrimAtPath(binding.body_path)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"body {binding.body_path} disappeared after clearing instancing")
        if not binding.existing_body:
            UsdPhysics.RigidBodyAPI.Apply(prim)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr().Set(float(binding.mass["mass_kg"]))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = UsdPhysics.RigidBodyAPI(prim)
            api.CreateKinematicEnabledAttr().Set(False)
            api.CreateRigidBodyEnabledAttr().Set(True)
        material = materials[binding.target.category]
        for collider_path in binding.collider_paths:
            collider = stage.GetPrimAtPath(collider_path)
            if not collider or not collider.IsValid():
                raise RuntimeError(f"collider {collider_path} disappeared")
            UsdPhysics.CollisionAPI.Apply(collider)
            mesh_api = UsdPhysics.MeshCollisionAPI.Apply(collider)
            mesh_api.CreateApproximationAttr().Set(binding.shape["approximation"])
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(material)

    layer.Save()
    return {
        "overlay": str(out_path),
        "bindings": len(plan.bindings),
        "colliders": plan.collider_total,
        "materials": sorted(materials),
        "instance_roots_cleared": len(instance_roots),
        "bytes": out_path.stat().st_size,
    }
