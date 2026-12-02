"""Mass overlay for interaction-variant pickables: the one thing the dataset does not author.

The shipped `interaction` stage gives every pickable a body and a PhysX collider but no `MassAPI`, so PhysX derives mass
from collider volume with its default density. This module writes a stronger overlay that assigns each pickable's mass
from `volume x density`, with the density from ``configs/physics/physics_catalog.yaml`` and the clamp derived from the
embodiment's own gripper effort (``configs/physics/manipulation.yaml`` says how).

Every number here is ASSIGNED, not measured: nobody weighed these objects. The report says so per row.

Volume is the sum of the collider meshes' closed-mesh volumes with the world transform applied (so accumulated scale is
honoured) times ``metersPerUnit`` cubed (so a stage authored in centimetres is not 10^6 too heavy). The alternative — the
shape's convex-decomposition volume — is what PhysX would cook; the mesh volume is the honest proxy and the overlay
assigns a mass anyway.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from pxr import Sdf, Usd, UsdPhysics

from common.cerberus_description import go2_arx5_spec

from .core import mass as mass_mod
from .core import shapes as shapes_mod

G = 9.80665


@dataclass
class MassRow:
    prim_path: str
    body_path: str
    category: str
    volume_m3: float
    density_kg_m3: float
    mass_unclamped_kg: float
    mass_kg: float
    clamped: bool
    colliders: int

    def as_dict(self) -> dict:
        return {
            "prim_path": self.prim_path,
            "body_path": self.body_path,
            "category": self.category,
            "volume_m3": round(self.volume_m3, 9),
            "density_kg_m3": self.density_kg_m3,
            "mass_unclamped_kg": round(self.mass_unclamped_kg, 6),
            "mass_kg": round(self.mass_kg, 6),
            "clamped": self.clamped,
            "colliders": self.colliders,
            "assigned": True,
        }


def derive_payload_kg(catalog: dict, manipulation: dict, embodiment=go2_arx5_spec) -> dict:
    """Clamp from the embodiment's gripper effort and the assigned friction, with a safety factor.

    The embodiment module carries no payload constant. What it does carry is ``GRIPPER_ACTUATOR_GAINS.effort_limit``
    (50 N, marked PROVISIONAL upstream). A parallel-jaw friction grip holds ``2 * mu * F``; dividing by the safety
    factor in config gives the clamp. Replace with a datasheet number when one exists.
    """
    effort = float(embodiment.GRIPPER_ACTUATOR_GAINS.effort_limit)
    mu = float((catalog.get("defaults") or {}).get("static_friction", 0.6))
    safety = float((manipulation.get("payload") or {}).get("grip_safety_factor", 2.5))
    hold_n = 2.0 * mu * effort
    limit = hold_n / G / safety
    return {
        "payload_limit_kg": round(limit, 4),
        "derivation": "2 * static_friction * gripper_effort / g / grip_safety_factor",
        "gripper_effort_n": effort,
        "friction": mu,
        "grip_safety_factor": safety,
        "hold_force_n": round(hold_n, 3),
        "source": "common/cerberus_description/go2_arx5_spec.py GRIPPER_ACTUATOR_GAINS.effort_limit (PROVISIONAL upstream)",
        "assigned": True,
    }


def _body_prim(stage: Usd.Stage, prim: Usd.Prim) -> Usd.Prim | None:
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return prim
    bodies = [
        child
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))
        if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    return bodies[0] if len(bodies) == 1 else None


def collect_rows(stage: Usd.Stage, interactive: dict, catalog: dict, payload: dict) -> tuple[list[MassRow], list[dict]]:
    mpu = float(stage.GetMetadata("metersPerUnit") or 1.0)
    rows: list[MassRow] = []
    skipped: list[dict] = []
    for prim_path in interactive.get("pickable", []):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            skipped.append({"prim_path": prim_path, "reason": "prim not found on the composed stage"})
            continue
        body = _body_prim(stage, prim)
        if body is None:
            skipped.append({"prim_path": prim_path, "reason": "no single rigid body to carry a mass"})
            continue
        meshes = shapes_mod.mesh_descendants(body)
        if not meshes:
            skipped.append({"prim_path": prim_path, "reason": "body has no mesh collider"})
            continue
        volume = 0.0
        for mesh in meshes:
            geometry = shapes_mod.mesh_world_geometry(mesh)
            if not geometry:
                continue
            volume += mass_mod.volume_from_polygons(
                geometry["points"], geometry["counts"], geometry["indices"]
            )
        volume *= mpu ** 3
        category = _category_from_path(prim_path)
        info = mass_mod.estimate_mass(volume, category, catalog, payload["payload_limit_kg"])
        rows.append(
            MassRow(
                prim_path=str(prim.GetPath()),
                body_path=str(body.GetPath()),
                category=category,
                volume_m3=volume,
                density_kg_m3=info["density_kg_m3"],
                mass_unclamped_kg=info["mass_unclamped_kg"],
                mass_kg=info["mass_kg"],
                clamped=info["clamped"],
                colliders=len(meshes),
            )
        )
    return rows, skipped


def _category_from_path(path: str) -> str:
    from .adapters.grscenes import category_from_path

    return category_from_path(path)


def summarise(rows: list[MassRow]) -> dict:
    by_category: dict[str, dict] = {}
    for row in rows:
        bucket = by_category.setdefault(row.category, {"masses": [], "clamped": 0})
        bucket["masses"].append(row.mass_kg)
        bucket["clamped"] += int(row.clamped)
    table = {}
    for category, bucket in sorted(by_category.items()):
        masses = sorted(bucket["masses"])
        table[category] = {
            "count": len(masses),
            "lightest_kg": round(masses[0], 4),
            "median_kg": round(statistics.median(masses), 4),
            "heaviest_kg": round(masses[-1], 4),
            "over_clamp": bucket["clamped"],
        }
    all_masses = sorted(row.mass_kg for row in rows)
    return {
        "objects": len(rows),
        "by_category": table,
        "overall": {
            "lightest_kg": round(all_masses[0], 4) if all_masses else None,
            "median_kg": round(statistics.median(all_masses), 4) if all_masses else None,
            "heaviest_kg": round(all_masses[-1], 4) if all_masses else None,
        },
        "clamped_objects": sum(1 for row in rows if row.clamped),
        "assigned": True,
    }


def write_mass_overlay(path: str | Path, scene_path: str | Path, rows: list[MassRow]) -> dict:
    """Write ``physics_mass_overlay.usda``: over specs on the body prims only, source untouched."""
    from .core.overlay import open_with_overlay

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(path))
    if layer is None:
        raise RuntimeError(f"cannot create {path}")
    layer.Save()
    stage = open_with_overlay(scene_path, path)
    stage.SetEditTarget(Usd.EditTarget(layer))
    written = 0
    for row in rows:
        body = stage.GetPrimAtPath(row.body_path)
        if not body or not body.IsValid():
            raise RuntimeError(f"body {row.body_path} not on the composed stage")
        mass_api = UsdPhysics.MassAPI.Apply(body)
        mass_api.CreateMassAttr().Set(float(row.mass_kg))
        written += 1
    layer.Save()
    return {
        "overlay": str(path),
        "bodies_with_mass": written,
        "bytes": path.stat().st_size,
        "layer_relative_to_scene_root": True,
    }


def run(scene: str, interactive_path: str, out_overlay: str, out_json: str,
        catalog_path: str, manipulation_path: str) -> dict:
    catalog = yaml.safe_load(Path(catalog_path).read_text(encoding="utf-8")) or {}
    manipulation = yaml.safe_load(Path(manipulation_path).read_text(encoding="utf-8")) or {}
    payload = derive_payload_kg(catalog, manipulation)
    interactive = json.loads(Path(interactive_path).read_text(encoding="utf-8"))
    stage = Usd.Stage.Open(scene)
    if stage is None:
        raise RuntimeError(f"cannot open {scene}")
    rows, skipped = collect_rows(stage, interactive, catalog, payload)
    write = write_mass_overlay(out_overlay, scene, rows)
    report = {
        "scene": scene,
        "variant": "interaction",
        "scene_meters_per_unit": stage.GetMetadata("metersPerUnit"),
        "payload": payload,
        "overlay": write,
        "summary": summarise(rows),
        "rows": [row.as_dict() for row in rows],
        "skipped": skipped,
        "note": "Masses are ASSIGNED (category density x mesh collider volume), not measured.",
    }
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", required=True)
    parser.add_argument("--interactive", required=True)
    parser.add_argument("--out-overlay", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--catalog", default="configs/physics/physics_catalog.yaml")
    parser.add_argument("--manipulation", default="configs/physics/manipulation.yaml")
    args = parser.parse_args(argv)
    report = run(args.scene, args.interactive, args.out_overlay, args.out_json, args.catalog, args.manipulation)
    print(json.dumps({"objects": report["summary"]["objects"], "over_clamp": report["summary"]["clamped_objects"],
                      "payload_kg": report["payload"]["payload_limit_kg"], "overlay": report["overlay"]["overlay"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
