#!/usr/bin/env python3
"""Verify a manipulation recipe against the geometry: stand pose clearance, support surface, pickable reach.

Track V's item 3 asks three things about ``configs/scenes/manip_<scene>.yaml`` that Track P computed on geometry and did
not confirm in a simulator:

1. **is the stand pose collision-free?** Two independent sources, both in the compiled package: the planner's own
   occupancy grid (the pose must sit in free space, and so must every cell the footprint's rectangle covers) and the
   compiled ``collision_proxy.usd`` (no box may intersect the rectangle in the robot's height band). A pose that is free
   in the grid but inside a proxy box, or the reverse, is reported as such rather than averaged away.
2. **is the support surface where the recipe says?** The recipe names a prim, a top height and an extent. This opens the
   USD and measures them, instead of trusting the recorded numbers.
3. **are the pickables where the recipe says, and how many are in reach?** Each pickable's world box is measured, and
   ``reachable`` is recomputed with the rule the recipe used (horizontal distance from the stand pose <= arm reach, and
   the object's top no higher than base height + reach).

The height-band and reach rules are read from the configs (``configs/physics/manipulation.yaml`` for reach/base/band and
``configs/planning/default.yaml`` for the footprint); nothing here hardcodes the robot.

Usage:
    # package-only checks (occupancy + collision proxy): runs on any CPU, no scene assets needed
    python3 scripts/host/s17v_stand_pose.py --recipe configs/scenes/manip_MWF4...yaml \
        --package /path/to/compiled/grscenes/MWF4.../<profile_hash> --stage package --out out.json

    # geometry checks (support surface + pickables): needs the scene's referenced models on disk
    python3 scripts/host/s17v_stand_pose.py --recipe ... --scene /data/scenes/grscenes/commercial/scenes/MWF4..._usd/start_result_interaction.usd \
        --stage geometry --out out.json

    python3 scripts/host/s17v_stand_pose.py --self-test     # synthetic USD, no dataset
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- config


def _load_yaml(path: Path | str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def robot_rules(manipulation: Path | str, planning: Path | str) -> dict:
    """Footprint and reach from configs, never from constants in this file."""
    manip = _load_yaml(manipulation)
    plan = _load_yaml(planning)
    arm = manip.get("arm") or {}
    footprint = plan.get("footprint") or {}
    return {
        "length_m": float(footprint["length_m"]),
        "width_m": float(footprint["width_m"]),
        "reach_m": float(arm.get("reach_m", 0.65)),
        "base_z_m": float(arm.get("base_z_m", 0.33)),
        "clearance_m": float(arm.get("stand_clearance_m", 0.45)),
        "band_low_m": float(arm.get("collision_band_low_m", 0.0)),
        "band_high_m": float(arm.get("collision_band_high_m", 0.80)),
        "rest_below_m": float((manip.get("support") or {}).get("rest_below_m", 0.06)),
        "rest_above_m": float((manip.get("support") or {}).get("rest_above_m", 0.05)),
    }


# ----------------------------------------------------------------------------- geometry helpers


def _corners(x: float, y: float, yaw: float, length: float, width: float, margin: float = 0.0) -> list[tuple[float, float]]:
    """The four corners of the oriented footprint rectangle, inflated by ``margin`` on every side."""
    hl, hw = length / 2 + margin, width / 2 + margin
    cos, sin = math.cos(yaw), math.sin(yaw)
    pts = []
    for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
        pts.append((x + dx * cos - dy * sin, y + dx * sin + dy * cos))
    return pts


def _rect_hits_aabb(rect: list[tuple[float, float]], xmin: float, xmax: float, ymin: float, ymax: float) -> bool:
    """Separating-axis test between a convex quad and an axis-aligned box (2D)."""
    axes: list[tuple[float, float]] = [(1.0, 0.0), (0.0, 1.0)]
    for i in range(4):
        ax, ay = rect[i]
        bx, by = rect[(i + 1) % 4]
        nx, ny = -(by - ay), bx - ax
        norm = math.hypot(nx, ny)
        if norm > 1e-12:
            axes.append((nx / norm, ny / norm))
    box = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    for nx, ny in axes:
        ra = [nx * px + ny * py for px, py in rect]
        rb = [nx * px + ny * py for px, py in box]
        if max(ra) < min(rb) - 1e-9 or max(rb) < min(ra) - 1e-9:
            return False
    return True


def proxy_boxes(usd_path: Path) -> list[dict]:
    """World AABBs of every Cube in the compiled collision proxy (each box is a unit cube with a transform)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    out = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Cube):
            continue
        cube = UsdGeom.Cube(prim)
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        half = 0.5 * float(cube.GetSizeAttr().Get() or 1.0)
        pts = [matrix.Transform((x, y, z)) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
        xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
        out.append({
            "path": str(prim.GetPath()),
            "xmin": min(xs), "xmax": max(xs),
            "ymin": min(ys), "ymax": max(ys),
            "zmin": min(zs), "zmax": max(zs),
        })
    return out


def prim_world_box(usd_path: Path, prim_path: str, meters_per_unit: float | None = None) -> dict | None:
    """World bbox of ``prim_path`` including descendants, in metres."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None
    mpu = meters_per_unit if meters_per_unit is not None else float(stage.GetMetadata("metersPerUnit") or 1.0)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return {"prim_path": prim_path, "empty": True}
    lo, hi = rng.GetMin(), rng.GetMax()
    return {
        "prim_path": prim_path,
        "empty": False,
        "min": [float(lo[i]) * mpu for i in range(3)],
        "max": [float(hi[i]) * mpu for i in range(3)],
    }


# ----------------------------------------------------------------------------- checks


def check_pose_package(recipe: dict, rules: dict, package: Path) -> dict:
    """Is the stand pose free in the planner's grid and clear of the compiled collision proxy?"""
    import numpy as np

    x, y = float(recipe["stand"]["position"][0]), float(recipe["stand"]["position"][1])
    yaw = float(recipe["stand"].get("yaw_rad", 0.0))
    occ = np.load(package / "occupancy.npz")
    grid, inflated = occ["grid"], occ["inflated"]
    origin = occ["origin_xy"]
    res = float(occ["resolution_m"])
    floor_z = float(occ["floor_z"])

    def cell_free(gx: float, gy: float, use_inflated: bool) -> bool | None:
        ix = int(math.floor((gx - origin[0]) / res))
        iy = int(math.floor((gy - origin[1]) / res))
        arr = inflated if use_inflated else grid
        if iy < 0 or ix < 0 or iy >= arr.shape[0] or ix >= arr.shape[1]:
            return None  # outside the grid: say so instead of calling it free
        return not bool(arr[iy, ix])

    # sample the footprint rectangle on a 5 cm lattice plus its corners; the margin is the planner's own inflation
    samples = []
    steps_x = max(2, int(math.ceil(rules["length_m"] / res)) + 1)
    steps_y = max(2, int(math.ceil(rules["width_m"] / res)) + 1)
    for i in range(steps_x):
        for j in range(steps_y):
            lx = -rules["length_m"] / 2 + rules["length_m"] * i / (steps_x - 1)
            ly = -rules["width_m"] / 2 + rules["width_m"] * j / (steps_y - 1)
            px = x + lx * math.cos(yaw) - ly * math.sin(yaw)
            py = y + lx * math.sin(yaw) + ly * math.cos(yaw)
            samples.append((px, py))
    free_plain = [cell_free(px, py, False) for px, py in samples]
    free_inflated = [cell_free(px, py, True) for px, py in samples]
    outside = sum(1 for v in free_plain if v is None)

    boxes = proxy_boxes(package / "collision_proxy.usd")
    rect = _corners(x, y, yaw, rules["length_m"], rules["width_m"])
    band_low, band_high = floor_z + rules["band_low_m"], floor_z + rules["band_high_m"]
    hits = []
    nearest = None
    for box in boxes:
        if box["zmax"] < band_low or box["zmin"] > band_high:
            continue
        if _rect_hits_aabb(rect, box["xmin"], box["xmax"], box["ymin"], box["ymax"]):
            hits.append(box)
            continue
        dx = max(box["xmin"] - max(p[0] for p in rect), min(p[0] for p in rect) - box["xmax"], 0.0)
        dy = max(box["ymin"] - max(p[1] for p in rect), min(p[1] for p in rect) - box["ymax"], 0.0)
        dist = math.hypot(dx, dy)
        if nearest is None or dist < nearest[0]:
            nearest = (dist, box["path"])
    return {
        "pose": {"x": x, "y": y, "yaw_rad": yaw},
        "grid": {
            "resolution_m": res,
            "origin_xy": [float(origin[0]), float(origin[1])],
            "cells_sampled": len(samples),
            "free_plain": sum(1 for v in free_plain if v is True),
            "free_inflated": sum(1 for v in free_inflated if v is True),
            "outside_grid": outside,
            "pose_cell_free_plain": cell_free(x, y, False),
            "pose_cell_free_inflated": cell_free(x, y, True),
        },
        "collision_proxy": {
            "boxes": len(boxes),
            "boxes_in_height_band": sum(1 for b in boxes if not (b["zmax"] < band_low or b["zmin"] > band_high)),
            "intersecting_boxes": hits[:10],
            "n_intersecting": len(hits),
            "nearest_box_m": round(nearest[0], 3) if nearest else None,
            "nearest_box": nearest[1] if nearest else None,
            "band_m": [round(band_low, 3), round(band_high, 3)],
        },
    }


def check_geometry(recipe: dict, rules: dict, scene_usd: Path, interactive: Path | None = None) -> dict:
    """Where the support surface and the pickables really are, and how many are in reach of the stand pose."""
    support = recipe.get("support") or {}
    stand = recipe["stand"]
    sx, sy = float(stand["position"][0]), float(stand["position"][1])

    surface = prim_world_box(scene_usd, support["prim_path"]) if support.get("prim_path") else None
    measured_surface = None
    if surface and not surface.get("empty"):
        lo, hi = surface["min"], surface["max"]
        measured_surface = {
            "top_z_m": round(hi[2], 3),
            "extent_m": [round(hi[0] - lo[0], 3), round(hi[1] - lo[1], 3)],
            "centre": [round((lo[0] + hi[0]) / 2, 3), round((lo[1] + hi[1]) / 2, 3)],
            "area_m2": round((hi[0] - lo[0]) * (hi[1] - lo[1]), 4),
            "xy_min": [lo[0], lo[1]], "xy_max": [hi[0], hi[1]],
        }

    pick_rows, missing = [], []
    for entry in recipe.get("pickables", []):
        box = prim_world_box(scene_usd, entry["prim_path"]) or prim_world_box(scene_usd, entry.get("body_path", ""))
        if not box or box.get("empty"):
            missing.append(entry["prim_path"])
            continue
        lo, hi = box["min"], box["max"]
        centre = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]
        horizontal = math.hypot(centre[0] - sx, centre[1] - sy)
        on_surface = None
        if measured_surface:
            in_xy = (measured_surface["xy_min"][0] - 0.03 <= centre[0] <= measured_surface["xy_max"][0] + 0.03
                     and measured_surface["xy_min"][1] - 0.03 <= centre[1] <= measured_surface["xy_max"][1] + 0.03)
            near_top = (measured_surface["top_z_m"] - rules["rest_below_m"] <= lo[2]
                        <= measured_surface["top_z_m"] + rules["rest_above_m"])
            on_surface = bool(in_xy and near_top)
        pick_rows.append({
            "prim_path": entry["prim_path"],
            "category": entry.get("category"),
            "measured_centre": [round(v, 3) for v in centre],
            "recipe_centre": entry.get("centre"),
            "centre_delta_m": round(math.dist(centre, entry["centre"]), 4) if entry.get("centre") else None,
            "bottom_z_m": round(lo[2], 3),
            "top_z_m": round(hi[2], 3),
            "horizontal_from_stand_m": round(horizontal, 3),
            "recipe_reach_distance_m": entry.get("reach_distance_m"),
            "on_surface": on_surface,
            "reachable": bool(horizontal <= rules["reach_m"] and hi[2] <= rules["base_z_m"] + rules["reach_m"]),
            "recipe_mass_kg": entry.get("mass_kg"),
        })

    # the recipe lists only the pickables it chose; the surface's own count ("18 on surface") needs every pickable in
    # the scene's interactive list, measured the same way.
    all_rows = None
    if interactive is not None and measured_surface:
        try:
            listed = json.loads(Path(interactive).read_text(encoding="utf-8")).get("pickable", [])
        except (OSError, ValueError):
            listed = []
        all_rows = {"listed": len(listed), "measured": 0, "on_surface": 0, "reachable": 0, "unmeasurable": 0}
        for path in sorted(listed):
            box = prim_world_box(scene_usd, path)
            if not box or box.get("empty"):
                all_rows["unmeasurable"] += 1
                continue
            all_rows["measured"] += 1
            lo, hi = box["min"], box["max"]
            cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
            in_xy = (measured_surface["xy_min"][0] - 0.03 <= cx <= measured_surface["xy_max"][0] + 0.03
                     and measured_surface["xy_min"][1] - 0.03 <= cy <= measured_surface["xy_max"][1] + 0.03)
            near_top = (measured_surface["top_z_m"] - rules["rest_below_m"] <= lo[2]
                        <= measured_surface["top_z_m"] + rules["rest_above_m"])
            if in_xy and near_top:
                all_rows["on_surface"] += 1
                if math.hypot(cx - sx, cy - sy) <= rules["reach_m"] and hi[2] <= rules["base_z_m"] + rules["reach_m"]:
                    all_rows["reachable"] += 1

    return {
        "scene_usd": str(scene_usd),
        "all_pickables": all_rows,
        "measured_surface": measured_surface,
        "recipe_surface": {k: support.get(k) for k in ("prim_path", "top_z_m", "extent_m", "pickables_on_surface",
                                                       "pickables_reachable")},
        "surface_top_delta_m": (round(measured_surface["top_z_m"] - float(support["top_z_m"]), 3)
                                if measured_surface and support.get("top_z_m") is not None else None),
        "pickables_measured": len(pick_rows),
        "pickables_missing": missing,
        "on_surface_measured": sum(1 for r in pick_rows if r["on_surface"]),
        "reachable_measured": sum(1 for r in pick_rows if r["reachable"]),
        "pickables": pick_rows,
        "reach_rule": {"horizontal_le_m": rules["reach_m"], "top_le_m": round(rules["base_z_m"] + rules["reach_m"], 3)},
    }


# ----------------------------------------------------------------------------- self-test


def self_test() -> int:
    """Build a tiny USD (one tabletop, three objects) and prove the geometry and pose checks measure it."""
    from pxr import Gf, Usd, UsdGeom

    failures = 0
    with __import__("tempfile").TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stage = Usd.Stage.CreateNew(str(tmp / "scene.usd"))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/Root")
        stage.SetDefaultPrim(root.GetPrim())

        def cube(path: str, centre: tuple[float, float, float], size: tuple[float, float, float]) -> None:
            prim = UsdGeom.Cube.Define(stage, path)
            prim.CreateSizeAttr(1.0)
            UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*centre))
            UsdGeom.Xformable(prim).AddScaleOp().Set(Gf.Vec3f(*size))

        cube("/Root/table", (0.0, 0.0, 0.324), (0.4, 0.9, 0.648))     # top at 0.648 m
        cube("/Root/cup_a", (0.0, 0.10, 0.70), (0.08, 0.08, 0.10))
        cube("/Root/cup_b", (0.0, -0.10, 0.70), (0.08, 0.08, 0.10))
        cube("/Root/far", (5.0, 0.0, 0.70), (0.08, 0.08, 0.10))
        stage.GetRootLayer().Save()

        recipe = {
            "scene_id": "synthetic",
            "stand": {"position": [0.0, -0.5, 0.0], "yaw_rad": 0.0},
            "arm": {"reach_m": 0.65, "base_z_m": 0.33},
            "support": {"prim_path": "/Root/table", "top_z_m": 0.648,
                        "pickables_on_surface": 2, "pickables_reachable": 2},
            "pickables": [
                {"prim_path": "/Root/cup_a", "category": "cup", "centre": [0.0, 0.10, 0.70]},
                {"prim_path": "/Root/cup_b", "category": "cup", "centre": [0.0, -0.10, 0.70]},
                {"prim_path": "/Root/far", "category": "cup", "centre": [5.0, 0.0, 0.70]},
            ],
        }
        rules = {"length_m": 0.604, "width_m": 0.324, "reach_m": 0.65, "base_z_m": 0.33,
                 "band_low_m": 0.0, "band_high_m": 0.80, "rest_below_m": 0.06, "rest_above_m": 0.05}
        geo = check_geometry(recipe, rules, tmp / "scene.usd")
        print(f"self-test geometry: surface top={geo['measured_surface']['top_z_m']} "
              f"extent={geo['measured_surface']['extent_m']} on_surface={geo['on_surface_measured']} "
              f"reachable={geo['reachable_measured']}")
        failures += 0 if (abs(geo["measured_surface"]["top_z_m"] - 0.648) < 0.01
                          and geo["on_surface_measured"] == 2 and geo["reachable_measured"] == 2) else 1

        # a footprint over the table must collide with the proxy box that represents it
        proxy = Usd.Stage.CreateNew(str(tmp / "collision_proxy.usd"))
        UsdGeom.SetStageMetersPerUnit(proxy, 1.0)
        pbox = UsdGeom.Cube.Define(proxy, "/CollisionProxy/box_0")
        pbox.CreateSizeAttr(1.0)
        UsdGeom.Xformable(pbox).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.324))
        UsdGeom.Xformable(pbox).AddScaleOp().Set(Gf.Vec3f(0.4, 0.9, 0.648))
        proxy.GetRootLayer().Save()

        import numpy as np
        occ = {"grid": np.zeros((60, 60), dtype=np.int8), "inflated": np.zeros((60, 60), dtype=bool),
               "origin_xy": np.array([-1.5, -1.5]), "resolution_m": np.float64(0.05), "floor_z": np.float64(0.0)}
        np.savez(tmp / "occupancy.npz", **occ)
        pkg = tmp
        # a pose far enough back that the oriented footprint clears the table box (this is the "clear" case)
        clear_recipe = {"stand": {"position": [0.0, -0.75, 0.0], "yaw_rad": 0.0}}
        free = check_pose_package(clear_recipe, rules, pkg)
        print(f"self-test pose(clear): intersects={free['collision_proxy']['n_intersecting']} "
              f"nearest={free['collision_proxy']['nearest_box_m']} free_cells={free['grid']['free_plain']}")
        failures += 0 if free["collision_proxy"]["n_intersecting"] == 0 else 1

        on_table = {"stand": {"position": [0.0, -0.30, 0.0], "yaw_rad": 0.0}}
        hit = check_pose_package(on_table, rules, pkg)
        print(f"self-test pose(on table): intersects={hit['collision_proxy']['n_intersecting']} (expect >0)")
        failures += 0 if hit["collision_proxy"]["n_intersecting"] > 0 else 1

        blocked = dict(occ)
        blocked["grid"] = np.ones((60, 60), dtype=np.int8)
        blocked["inflated"] = np.ones((60, 60), dtype=bool)
        np.savez(tmp / "occupancy.npz", **blocked)
        walled = check_pose_package(clear_recipe, rules, pkg)
        print(f"self-test pose(blocked grid): free_plain={walled['grid']['free_plain']} (expect 0)")
        failures += 0 if walled["grid"]["free_plain"] == 0 else 1
    print("self-test:", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--recipe", default="configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml")
    parser.add_argument("--manipulation", default="configs/physics/manipulation.yaml")
    parser.add_argument("--planning", default="configs/planning/default.yaml")
    parser.add_argument("--package", default=None, help="compiled package directory (occupancy.npz + collision_proxy)")
    parser.add_argument("--scene", default=None, help="start_result_interaction.usd (needs its models on disk)")
    parser.add_argument("--interactive", default=None, help="interactive_obj_list.json: count every pickable, not just the recipe's")
    parser.add_argument("--stage", choices=["package", "geometry", "all"], default="all")
    parser.add_argument("--out", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    recipe = _load_yaml(args.recipe)
    rules = robot_rules(args.manipulation, args.planning)
    result: dict = {"recipe": str(args.recipe), "scene_id": recipe.get("scene_id"), "rules": rules}
    if args.stage in ("package", "all"):
        if not args.package:
            parser.error("--stage package needs --package")
        result["pose"] = check_pose_package(recipe, rules, Path(args.package))
    if args.stage in ("geometry", "all"):
        if not args.scene:
            parser.error("--stage geometry needs --scene")
        result["geometry"] = check_geometry(recipe, rules, Path(args.scene),
                                            Path(args.interactive) if args.interactive else None)

    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    print(text if not args.out else json.dumps({k: v for k, v in result.items() if k != "geometry"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
