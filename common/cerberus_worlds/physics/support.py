"""Geometric support surfaces: which horizontal tops the pickables actually rest on, and can the arm reach them.

The first version of the recipe fell back to a plane inferred from object bottoms because named furniture did not sit
under the objects. This module removes the name heuristic: it finds every mesh with a substantial upward-facing area,
groups it by its top plane, and assigns each pickable to the plane it rests on. The report lists every candidate (height,
extent, how many pickables, how many reachable from a feasible stand pose), so the chosen surface can be checked.

Reach comes from ``configs/physics/manipulation.yaml`` (the embodiment module has no reach constant). The stand pose is
geometric; whether it is collision-free and whether objects settle there needs the GPU session.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom

from .core import shapes as shapes_mod
from .adapters.grscenes import category_from_path


def _face_stats(points, counts, indices) -> dict:
    """Upward-facing area, total area, top z and xy extent of the upward faces (world coordinates)."""
    upward_area = 0.0
    total_area = 0.0
    top_z = None
    lo = [float("inf"), float("inf")]
    hi = [float("-inf"), float("-inf")]
    offset = 0
    for count in counts:
        count = int(count)
        if count < 3:
            offset += count
            continue
        a = points[indices[offset]]
        for k in range(1, count - 1):
            b = points[indices[offset + k]]
            c = points[indices[offset + k + 1]]
            ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            norm = math.sqrt(nx * nx + ny * ny + nz * nz)
            if norm <= 1e-12:
                continue
            area = 0.5 * norm
            total_area += area
            if nz / norm > 0.9:  # upward-facing
                upward_area += area
                for p in (a, b, c):
                    top_z = p[2] if top_z is None else max(top_z, p[2])
                    for axis in range(2):
                        lo[axis] = min(lo[axis], p[axis])
                        hi[axis] = max(hi[axis], p[axis])
        offset += count
    return {
        "upward_area": upward_area,
        "total_area": total_area,
        "top_z": top_z,
        "xy_min": lo,
        "xy_max": hi,
    }


def _overlap(a: dict, b: dict, tol: float = 0.03) -> float:
    lo = [max(a["xy_min"][i], b["xy_min"][i]) for i in range(2)]
    hi = [min(a["xy_max"][i], b["xy_max"][i]) for i in range(2)]
    if any(hi[i] <= lo[i] + tol for i in range(2)):
        return 0.0
    inter = (hi[0] - lo[0]) * (hi[1] - lo[1])
    smaller = min(
        (a["xy_max"][0] - a["xy_min"][0]) * (a["xy_max"][1] - a["xy_min"][1]),
        (b["xy_max"][0] - b["xy_min"][0]) * (b["xy_max"][1] - b["xy_min"][1]),
    )
    return inter / max(smaller, 1e-9)


def _pickable_boxes(stage: Usd.Stage, interactive: dict, mpu: float) -> list[dict]:
    from pxr import UsdPhysics

    boxes = []
    for path in interactive.get("pickable", []):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            continue
        body = prim if prim.HasAPI(UsdPhysics.RigidBodyAPI) else None
        if body is None:
            candidates = [
                child
                for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))
                if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if len(candidates) != 1:
                continue
            body = candidates[0]
        lo = [float("inf")] * 3
        hi = [float("-inf")] * 3
        found = False
        for mesh in shapes_mod.mesh_descendants(body):
            geometry = shapes_mod.mesh_world_geometry(mesh)
            if not geometry:
                continue
            found = True
            for axis in range(3):
                lo[axis] = min(lo[axis], float(geometry["bbox_min"][axis]) * mpu)
                hi[axis] = max(hi[axis], float(geometry["bbox_max"][axis]) * mpu)
        if not found:
            continue
        boxes.append(
            {
                "prim_path": path,
                "body_path": str(body.GetPath()),
                "category": category_from_path(path),
                "bbox_min": lo,
                "bbox_max": hi,
                "centre": [0.5 * (lo[i] + hi[i]) for i in range(3)],
                "bottom_z": lo[2],
            }
        )
    return boxes


def _near(surface: dict, boxes: list[dict], radius: float) -> bool:
    for box in boxes:
        cx, cy = box["centre"][0], box["centre"][1]
        dx = max(surface["xy_min"][0] - cx, 0.0, cx - surface["xy_max"][0])
        dy = max(surface["xy_min"][1] - cy, 0.0, cy - surface["xy_max"][1])
        if math.hypot(dx, dy) <= radius:
            return True
    return False


def candidate_surfaces(stage: Usd.Stage, boxes: list[dict], rules: dict | None = None) -> list[dict]:
    rules = rules or {}
    near_radius_m = float(rules.get("near_radius_m", 1.5))
    min_upward = float(rules.get("min_upward_fraction", 0.35))
    min_area = float(rules.get("min_area_m2", 0.10))
    max_area = float(rules.get("max_area_m2", 4.0))
    mpu = float(stage.GetMetadata("metersPerUnit") or 1.0)
    found = []
    predicate = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    for prim in Usd.PrimRange.Stage(stage, predicate):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        geometry = shapes_mod.mesh_world_geometry(prim)
        if not geometry:
            continue
        stats = _face_stats(geometry["points"], geometry["counts"], geometry["indices"])
        if stats["top_z"] is None or stats["total_area"] <= 0.0:
            continue
        top_z = stats["top_z"] * mpu
        width = (stats["xy_max"][0] - stats["xy_min"][0]) * mpu
        depth = (stats["xy_max"][1] - stats["xy_min"][1]) * mpu
        area = width * depth
        if stats["upward_area"] / stats["total_area"] < min_upward:
            continue
        if not (0.15 <= top_z <= 1.40) or not (min_area <= area <= max_area):
            continue
        surface = {
            "prim_path": str(prim.GetPath()),
            "top_z": top_z,
            "xy_min": [stats["xy_min"][0] * mpu, stats["xy_min"][1] * mpu],
            "xy_max": [stats["xy_max"][0] * mpu, stats["xy_max"][1] * mpu],
            "extent_m": [round(width, 3), round(depth, 3)],
            "area_m2": round(area, 3),
            "upward_fraction": round(stats["upward_area"] / stats["total_area"], 2),
        }
        if _near(surface, boxes, near_radius_m):
            found.append(surface)
    found.sort(key=lambda s: (-s["area_m2"], s["prim_path"]))
    kept: list[dict] = []
    for surface in found:
        duplicate = any(abs(surface["top_z"] - other["top_z"]) < 0.015 and _overlap(surface, other) > 0.6
                        for other in kept)
        if not duplicate:
            kept.append(surface)
    return kept


def _stand_pose(surface: dict, boxes: list[dict], clearance: float) -> dict:
    """Stand outside the edge nearest the pickables' centroid, facing the surface centre."""
    assigned = [b for b in boxes if _rests_on(b, surface)]
    if assigned:
        cx = sum(b["centre"][0] for b in assigned) / len(assigned)
        cy = sum(b["centre"][1] for b in assigned) / len(assigned)
    else:
        cx = 0.5 * (surface["xy_min"][0] + surface["xy_max"][0])
        cy = 0.5 * (surface["xy_min"][1] + surface["xy_max"][1])
    distances = {
        "-x": cx - surface["xy_min"][0],
        "+x": surface["xy_max"][0] - cx,
        "-y": cy - surface["xy_min"][1],
        "+y": surface["xy_max"][1] - cy,
    }
    side = min(distances, key=distances.get)
    if side == "-x":
        x, y, yaw = surface["xy_min"][0] - clearance, cy, math.pi / 2
    elif side == "+x":
        x, y, yaw = surface["xy_max"][0] + clearance, cy, -math.pi / 2
    elif side == "-y":
        x, y, yaw = cx, surface["xy_min"][1] - clearance, 0.0
    else:
        x, y, yaw = cx, surface["xy_max"][1] + clearance, math.pi
    return {
        "position": [round(x, 3), round(y, 3), 0.0],
        "yaw_rad": round(yaw, 4),
        "clearance_m": clearance,
        "facing": "surface centre",
        "nearest_edge": side,
    }


def _rests_on(box: dict, surface: dict, below: float = 0.06, above: float = 0.05) -> bool:
    if not (surface["top_z"] - below <= box["bottom_z"] <= surface["top_z"] + above):
        return False
    cx, cy = box["centre"][0], box["centre"][1]
    return (
        surface["xy_min"][0] - 0.03 <= cx <= surface["xy_max"][0] + 0.03
        and surface["xy_min"][1] - 0.03 <= cy <= surface["xy_max"][1] + 0.03
    )


def analyse(stage: Usd.Stage, interactive: dict, manipulation: dict) -> dict:
    mpu = float(stage.GetMetadata("metersPerUnit") or 1.0)
    arm = manipulation.get("arm") or {}
    reach = float(arm.get("reach_m", 0.65))
    clearance = float(arm.get("stand_clearance_m", 0.45))
    base_z = float(arm.get("base_z_m", 0.33))
    min_pick = int((manipulation.get("recipe") or {}).get("min_pickables_on_surface", 5))
    boxes = _pickable_boxes(stage, interactive, mpu)
    surfaces = candidate_surfaces(stage, boxes, manipulation.get("support") or {})
    rows = []
    for surface in surfaces:
        assigned = [b for b in boxes if _rests_on(b, surface)]
        pose = _stand_pose(surface, boxes, clearance)
        reachable = []
        for box in assigned:
            horizontal = math.hypot(box["centre"][0] - pose["position"][0], box["centre"][1] - pose["position"][1])
            box["reach_distance_m"] = round(horizontal, 3)
            box["reachable"] = horizontal <= reach and box["bbox_max"][2] <= base_z + reach
            if box["reachable"]:
                reachable.append(box)
        rows.append(
            {
                **surface,
                "pickables_on_surface": len(assigned),
                "pickables_reachable": len(reachable),
                "stand": pose,
                "pickables": [
                    {
                        "prim_path": b["prim_path"],
                        "body_path": b["body_path"],
                        "category": b["category"],
                        "centre": [round(v, 3) for v in b["centre"]],
                        "reach_distance_m": b["reach_distance_m"],
                    }
                    for b in sorted(reachable, key=lambda b: b["reach_distance_m"])
                ],
            }
        )
    rows.sort(key=lambda r: (-r["pickables_reachable"], -r["pickables_on_surface"], -r["area_m2"]))
    return {
        "pickables": len(boxes),
        "candidates": len(rows),
        "qualifying": [r for r in rows if r["pickables_reachable"] >= min_pick],
        "rows": rows,
        "reach_m": reach,
        "stand_clearance_m": clearance,
        "base_z_m": base_z,
    }


def build_recipe(scene_id: str, scene_usd: str, mass_overlay: str, analysis: dict,
                 manipulation: dict, masses: dict[str, float] | None = None) -> dict | None:
    qualifying = analysis["qualifying"]
    if not qualifying:
        return None
    best = qualifying[0]
    masses = masses or {}
    camera_cfg = manipulation.get("recipe") or {}
    back = float(camera_cfg.get("camera_back_m", 2.2))
    up = float(camera_cfg.get("camera_up_m", 1.5))
    centre = [
        round(0.5 * (best["xy_min"][0] + best["xy_max"][0]), 3),
        round(0.5 * (best["xy_min"][1] + best["xy_max"][1]), 3),
        round(best["top_z"], 3),
    ]
    pickables = []
    for entry in best["pickables"]:
        item = dict(entry)
        item["mass_kg"] = masses.get(entry["prim_path"])
        item["support_z_m"] = round(best["top_z"], 3)
        pickables.append(item)
    return {
        "schema_version": 2,
        "scene_id": scene_id,
        "variant": "interaction",
        "scene_usd": scene_usd,
        "physics_overlay": mass_overlay,
        "robot": "go2_arx5_fixed_base_ok",
        "arm_reach_m": analysis["reach_m"],
        "support": {
            "prim_path": best["prim_path"],
            "inferred_from_object_bottoms": False,
            "top_z_m": round(best["top_z"], 3),
            "extent_m": best["extent_m"],
            "area_m2": best["area_m2"],
            "pickables_on_surface": best["pickables_on_surface"],
            "pickables_reachable": best["pickables_reachable"],
            "why": (
                "geometric: upward-facing mesh top; chosen by reachable pickable count, then on-surface count, then area"
            ),
        },
        "stand": best["stand"],
        "camera": {
            "back_m": back,
            "up_m": up,
            "position": [round(best["stand"]["position"][0], 3),
                         round(best["stand"]["position"][1] - back, 3), up],
            "look_at": centre,
        },
        "pickables": pickables[:12],
        "needs_gpu_confirmation": [
            "the stand pose is collision-free and the base is not inside furniture",
            "the shipped PhysX colliders cook at load (convexDecomposition + mesh merge)",
            "objects rest where the recipe says on the assigned masses (drop test)",
        ],
        "notes": [
            "Masses are ASSIGNED (category density x mesh collider volume), not measured.",
            "Arm reach comes from configs/physics/manipulation.yaml, not from this file.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", required=True)
    parser.add_argument("--interactive", required=True)
    parser.add_argument("--mass-json", default=None, help="mass_overlay report for per-object masses")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-recipe", default=None)
    parser.add_argument("--scene-id", default=None)
    parser.add_argument("--scene-usd-relative", default=None)
    parser.add_argument("--mass-overlay-relative", default=None)
    parser.add_argument("--manipulation", default="configs/physics/manipulation.yaml")
    args = parser.parse_args(argv)

    manipulation = yaml.safe_load(Path(args.manipulation).read_text(encoding="utf-8")) or {}
    interactive = json.loads(Path(args.interactive).read_text(encoding="utf-8"))
    stage = Usd.Stage.Open(args.scene)
    analysis = analyse(stage, interactive, manipulation)
    Path(args.out_json).write_text(json.dumps(analysis, indent=2, default=str) + "\n", encoding="utf-8")
    summary = {
        "pickables": analysis["pickables"],
        "candidates": analysis["candidates"],
        "qualifying": len(analysis["qualifying"]),
        "best": analysis["rows"][0]["prim_path"] if analysis["rows"] else None,
        "best_reachable": analysis["rows"][0]["pickables_reachable"] if analysis["rows"] else None,
    }
    if args.out_recipe:
        masses = {}
        if args.mass_json:
            mass_report = json.loads(Path(args.mass_json).read_text(encoding="utf-8"))
            masses = {row["prim_path"]: row["mass_kg"] for row in mass_report.get("rows", [])}
        scene_id = args.scene_id or Path(args.scene).parent.name
        recipe = build_recipe(
            scene_id,
            args.scene_usd_relative or args.scene,
            args.mass_overlay_relative or "physics_mass_overlay.usda",
            analysis,
            manipulation,
            masses,
        )
        if recipe:
            Path(args.out_recipe).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_recipe).write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
            summary["recipe"] = args.out_recipe
        else:
            summary["recipe"] = None
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
