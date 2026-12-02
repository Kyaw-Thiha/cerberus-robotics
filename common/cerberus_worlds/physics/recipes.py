"""Manipulation scene recipes: a stand pose next to a horizontal support surface with reachable pickables.

Everything here is derived by querying the composed stage (object positions, support tops, extents) and the arm reach
from ``configs/physics/manipulation.yaml``. Nothing is hardcoded per scene. The reach test is a sphere check, an
assignment rather than an IK proof: the GPU session is where a recipe is confirmed or corrected.
"""

from __future__ import annotations

import math

from pxr import Usd

from .core import shapes as shapes_mod

SUPPORT_TAGS = (
    "table",
    "counter",
    "desk",
    "shelf",
    "cabinet",
    "island",
    "worktop",
    "sink",
    "nightstand",
    "dresser",
    "tvstand",
    "teatable",
    "chestofdrawers",
    "sidetable",
    "bar",
)


def _world_bbox(prim: Usd.Prim, mpu: float):
    bound = shapes_mod.world_bbox(prim)
    if not bound:
        return None
    lo, hi = bound
    return (
        tuple(float(v) * mpu for v in lo),
        tuple(float(v) * mpu for v in hi),
    )


def _binding_bbox(stage: Usd.Stage, binding, mpu: float):
    """World bbox from the bound collider geometry (Imageable bounds can be empty under some purposes)."""
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    found = False
    for path in binding.collider_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        geometry = shapes_mod.mesh_world_geometry(prim)
        if not geometry:
            continue
        found = True
        for axis in range(3):
            lo[axis] = min(lo[axis], float(geometry["bbox_min"][axis]) * mpu)
            hi[axis] = max(hi[axis], float(geometry["bbox_max"][axis]) * mpu)
    if not found:
        return None
    return (tuple(lo), tuple(hi))


def support_surfaces(stage: Usd.Stage) -> list[dict]:
    """Horizontal, table-like surfaces found by name and geometry (a shelf is not a 3 m wall)."""
    mpu = float(stage.GetMetadata("metersPerUnit") or 1.0)
    found = []
    predicate = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    for prim in Usd.PrimRange.Stage(stage, predicate):
        parts = [part.lower() for part in str(prim.GetPath()).split("/") if part]
        if any(bad in part for part in parts for bad in ("wall", "floor", "ceiling", "ground", "roof")):
            continue
        if not any(tag in part for part in parts for tag in SUPPORT_TAGS):
            continue
        bbox = _world_bbox(prim, mpu)
        if not bbox:
            continue
        lo, hi = bbox
        dims = tuple(hi[i] - lo[i] for i in range(3))
        area = dims[0] * dims[1]
        # A support is a horizontal plane at a plausible hand height: not a wall (too tall), not a rug (too low),
        # not a 10 cm coaster (too small). The bbox top of a table with legs is still the tabletop.
        if not (0.15 <= area <= 4.0) or dims[2] > 1.2 or not (0.20 <= hi[2] <= 1.25):
            continue
        found.append(
            {
                "prim_path": str(prim.GetPath()),
                "bbox_min": lo,
                "bbox_max": hi,
                "top_z": hi[2],
                "area_m2": area,
                "dims_m": dims,
            }
        )
    # A large table contains smaller children with the same name prefix; keep the largest per overlapping area.
    found.sort(key=lambda s: (-s["area_m2"], s["prim_path"]))
    kept: list[dict] = []
    for surface in found:
        duplicate = False
        for other in kept:
            if _overlap_fraction(surface, other) > 0.8:
                duplicate = True
                break
        if not duplicate:
            kept.append(surface)
    return kept[:40]


def _overlap_fraction(a: dict, b: dict) -> float:
    lo = [max(a["bbox_min"][i], b["bbox_min"][i]) for i in range(2)]
    hi = [min(a["bbox_max"][i], b["bbox_max"][i]) for i in range(2)]
    if any(hi[i] <= lo[i] for i in range(2)):
        return 0.0
    inter = (hi[0] - lo[0]) * (hi[1] - lo[1])
    smaller = min(
        (a["bbox_max"][0] - a["bbox_min"][0]) * (a["bbox_max"][1] - a["bbox_min"][1]),
        (b["bbox_max"][0] - b["bbox_min"][0]) * (b["bbox_max"][1] - b["bbox_min"][1]),
    )
    return inter / max(smaller, 1e-9)


def _supports_object(obj: dict, surface: dict, lift_m: float = 0.05) -> bool:
    if not (surface["top_z"] - 0.06 <= obj["bottom_z"] <= surface["top_z"] + lift_m):
        return False
    cx = 0.5 * (obj["bbox_min"][0] + obj["bbox_max"][0])
    cy = 0.5 * (obj["bbox_min"][1] + obj["bbox_max"][1])
    return (
        surface["bbox_min"][0] - 0.02 <= cx <= surface["bbox_max"][0] + 0.02
        and surface["bbox_min"][1] - 0.02 <= cy <= surface["bbox_max"][1] + 0.02
    )


def _stand_pose(surface: dict, clearance: float) -> dict:
    """Base pose at the midpoint of the longer edge nearest the origin side, facing the surface centre."""
    lo, hi = surface["bbox_min"], surface["bbox_max"]
    centre = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]))
    width_x = hi[0] - lo[0]
    width_y = hi[1] - lo[1]
    if width_x >= width_y:
        # stand on the -y side of a table whose long axis is x
        x = centre[0]
        y = lo[1] - clearance
        yaw = 0.0  # facing +y
    else:
        x = lo[0] - clearance
        y = centre[1]
        yaw = math.pi / 2.0  # facing +x
    return {
        "position": [round(x, 3), round(y, 3), 0.0],
        "yaw_rad": round(yaw, 4),
        "clearance_m": clearance,
        "faces": "support centre",
    }


def analyse_scene(stage: Usd.Stage, bindings, manipulation: dict) -> dict:
    """Assign pickables to support surfaces, test reach, and pick the best support for a recipe."""
    mpu = float(stage.GetMetadata("metersPerUnit") or 1.0)
    arm = manipulation.get("arm", {}) or {}
    reach = float(arm.get("reach_m", 0.65))
    clearance = float(arm.get("stand_clearance_m", 0.75))
    base_z = float(arm.get("base_z_m", 0.33))
    min_pick = int((manipulation.get("recipe", {}) or {}).get("min_pickables_on_surface", 5))

    surfaces = support_surfaces(stage)
    objects = []
    for binding in bindings:
        bbox = _binding_bbox(stage, binding, mpu)
        if not bbox:
            continue
        lo, hi = bbox
        objects.append(
            {
                "prim_path": binding.target.prim_path,
                "body_path": binding.body_path,
                "category": binding.target.category,
                "mass_kg": binding.mass["mass_kg"],
                "bbox_min": lo,
                "bbox_max": hi,
                "bottom_z": lo[2],
                "centre": [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])],
            }
        )

    assignments: dict[str, list[dict]] = {}
    for surface in surfaces:
        assigned = []
        pose = _stand_pose(surface, clearance)
        for obj in objects:
            if not _supports_object(obj, surface):
                continue
            dx = obj["centre"][0] - pose["position"][0]
            dy = obj["centre"][1] - pose["position"][1]
            horizontal = math.hypot(dx, dy)
            obj["reach_distance_m"] = round(horizontal, 3)
            obj["reachable"] = horizontal <= reach and obj["bbox_max"][2] <= base_z + reach
            assigned.append(obj)
        assignments[surface["prim_path"]] = assigned

    best = None
    for surface in surfaces:
        assigned = assignments[surface["prim_path"]]
        reachable = [o for o in assigned if o.get("reachable")]
        score = (len(reachable), len(assigned), surface["area_m2"])
        if best is None or score > best[0]:
            best = (score, surface, reachable, assigned)

    result = {
        "surfaces": len(surfaces),
        "objects": len(objects),
        "on_any_surface": sum(1 for o in objects if any(_supports_object(o, s) for s in surfaces)),
        "best": None,
    }
    # Fallback when no named furniture matches: cluster pickables that rest on a common plane. The support is then
    # inferred from the objects' own bottoms (named "inferred"), and the recipe says so.
    if best is None or len(best[2]) < min_pick:
        clusters: list[list[dict]] = []
        for obj in sorted(objects, key=lambda o: (round(o["bottom_z"], 2), o["centre"][0], o["centre"][1])):
            for cluster in clusters:
                head = cluster[0]
                same_plane = abs(head["bottom_z"] - obj["bottom_z"]) <= 0.02
                near = math.hypot(head["centre"][0] - obj["centre"][0], head["centre"][1] - obj["centre"][1]) <= 1.2
                if same_plane and near:
                    cluster.append(obj)
                    break
            else:
                clusters.append([obj])
        for cluster in clusters:
            if len(cluster) < min_pick:
                continue
            z = min(o["bottom_z"] for o in cluster)
            lo = [min(o["bbox_min"][i] for o in cluster) for i in range(3)]
            hi = [max(o["bbox_max"][i] for o in cluster) for i in range(3)]
            surface = {
                "prim_path": "inferred:plane_at_z",
                "bbox_min": tuple(lo),
                "bbox_max": tuple(hi),
                "top_z": z,
                "area_m2": (hi[0] - lo[0]) * (hi[1] - lo[1]),
                "dims_m": tuple(hi[i] - lo[i] for i in range(3)),
                "inferred": True,
            }
            pose = _stand_pose(surface, clearance)
            reachable = []
            for obj in cluster:
                horizontal = math.hypot(obj["centre"][0] - pose["position"][0], obj["centre"][1] - pose["position"][1])
                obj["reach_distance_m"] = round(horizontal, 3)
                obj["reachable"] = horizontal <= reach and obj["bbox_max"][2] <= base_z + reach
                if obj["reachable"]:
                    reachable.append(obj)
            if len(reachable) >= min_pick:
                camera = {
                    "back_m": float((manipulation.get("recipe", {}) or {}).get("camera_back_m", 2.2)),
                    "up_m": float((manipulation.get("recipe", {}) or {}).get("camera_up_m", 1.5)),
                    "position": [
                        round(pose["position"][0], 3),
                        round(pose["position"][1] - float((manipulation.get("recipe", {}) or {}).get("camera_back_m", 2.2)), 3),
                        float((manipulation.get("recipe", {}) or {}).get("camera_up_m", 1.5)),
                    ],
                    "look_at": [
                        round(0.5 * (lo[0] + hi[0]), 3),
                        round(0.5 * (lo[1] + hi[1]), 3),
                        round(z, 3),
                    ],
                }
                result["best"] = {
                    "support": surface,
                    "stand": pose,
                    "camera": camera,
                    "reach_m": reach,
                    "pickables": [
                        {
                            "prim_path": o["prim_path"],
                            "body_path": o["body_path"],
                            "category": o["category"],
                            "mass_kg": o["mass_kg"],
                            "centre": [round(v, 3) for v in o["centre"]],
                            "reach_distance_m": o["reach_distance_m"],
                        }
                        for o in sorted(reachable, key=lambda o: o["reach_distance_m"])
                    ],
                    "assigned_on_surface": len(cluster),
                    "reachable_on_surface": len(reachable),
                    "inferred": True,
                }
                break
    if best and len(best[2]) >= min_pick:
        _, surface, reachable, assigned = best
        pose = _stand_pose(surface, clearance)
        camera = {
            "back_m": float((manipulation.get("recipe", {}) or {}).get("camera_back_m", 2.2)),
            "up_m": float((manipulation.get("recipe", {}) or {}).get("camera_up_m", 1.5)),
            "position": [
                round(pose["position"][0], 3),
                round(pose["position"][1] - float((manipulation.get("recipe", {}) or {}).get("camera_back_m", 2.2)), 3),
                float((manipulation.get("recipe", {}) or {}).get("camera_up_m", 1.5)),
            ],
            "look_at": [
                round(0.5 * (surface["bbox_min"][0] + surface["bbox_max"][0]), 3),
                round(0.5 * (surface["bbox_min"][1] + surface["bbox_max"][1]), 3),
                round(surface["top_z"], 3),
            ],
        }
        result["best"] = {
            "support": surface,
            "stand": pose,
            "camera": camera,
            "reach_m": reach,
            "pickables": [
                {
                    "prim_path": o["prim_path"],
                    "body_path": o["body_path"],
                    "category": o["category"],
                    "mass_kg": o["mass_kg"],
                    "centre": [round(v, 3) for v in o["centre"]],
                    "reach_distance_m": o["reach_distance_m"],
                }
                for o in sorted(reachable, key=lambda o: o["reach_distance_m"])
            ],
            "assigned_on_surface": len(assigned),
            "reachable_on_surface": len(reachable),
        }
    return result


def build_recipe(
    scene_id: str,
    variant: str,
    scene_usd: str,
    overlay_path: str,
    analysis: dict,
    manipulation: dict,
) -> dict | None:
    best = analysis.get("best")
    if not best:
        return None
    min_pick = int((manipulation.get("recipe", {}) or {}).get("min_pickables_on_surface", 5))
    return {
        "schema_version": 1,
        "scene_id": scene_id,
        "variant": variant,
        "scene_usd": scene_usd,
        "physics_overlay": overlay_path,
        "robot": "go2_arx5_fixed_base_ok",
        "arm_reach_m": best["reach_m"],
        "support": {
            "prim_path": best["support"]["prim_path"],
            "inferred_from_object_bottoms": bool(best["support"].get("inferred")),
            "top_z_m": round(best["support"]["top_z"], 3),
            "area_m2": round(best["support"]["area_m2"], 3),
            "why": (
                f"horizontal surface with {best['reachable_on_surface']} reachable pickable(s) "
                f"(>= {min_pick}); chosen by reachable count, then area"
            ),
        },
        "stand": best["stand"],
        "camera": best["camera"],
        "pickables": best["pickables"][:10],
        "notes": [
            "Masses are ASSIGNED (category density x mesh volume), not measured.",
            "The stand pose is geometric (no IK solve); confirm or correct it in the GPU session.",
            "Arm reach comes from configs/physics/manipulation.yaml, not from this file.",
        ],
    }
