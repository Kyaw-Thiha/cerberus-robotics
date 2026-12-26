"""CPU layout check for demo scenes: on surface, inside area, no overlaps, a grasp exists."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from policy.manipulation.demo_collection import scenes
from policy.manipulation.go2_arx5_stack import layout as layout_mod
from policy.manipulation.skills.object_lift import grasp_chooser as chooser

NOMINAL_HEIGHT_M = 0.38
ROBOT_BASE_RADIUS_M = 0.25
Z_TOL_M = 0.002


def _heading_pose(skill: str, lay: dict[str, Any]) -> tuple[np.ndarray, float, np.ndarray]:
    base = np.asarray(lay["robot_pos"], dtype=float)
    obj = np.asarray(lay["object_pos"], dtype=float)
    yaw = float(lay["robot_yaw"])
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx, dy = obj[0] - base[0], obj[1] - base[1]
    obj_heading = np.array([c * dx - s * dy, s * dx + c * dy, obj[2] - NOMINAL_HEIGHT_M])
    return obj_heading, yaw, base


def _boxes_overlap(ax: float, ay: float, ahx: float, ahy: float, bx: float, by: float, bhx: float, bhy: float) -> bool:
    return abs(ax - bx) < ahx + bhx - 1e-12 and abs(ay - by) < ahy + bhy - 1e-12


def check_scene(skill: str, lay: dict[str, Any]) -> dict[str, Any]:
    """Return per-rule booleans for one layout."""
    spec = scenes.OBJECT_SPECS[lay["object"]]
    size = np.asarray(spec["size_m"], dtype=float)
    obj = np.asarray(lay["object_pos"], dtype=float)
    base = np.asarray(lay["robot_pos"], dtype=float)
    support_z = float(lay["support_z"])
    height = float(spec["height_m"])
    on_surface = abs(float(obj[2]) - (support_z + height / 2.0)) <= Z_TOL_M

    inside = True
    no_overlap = True
    if skill == "floor_pick":
        d = float(lay["grasp_distance_m"])
        ang = float(lay["grasp_angle_deg"])
        inside = (
            scenes.FLOOR_DISTANCE_RANGE_M[0] - 1e-9 <= d <= scenes.FLOOR_DISTANCE_RANGE_M[1] + 1e-9
            and scenes.FLOOR_ANGLE_RANGE_DEG[0] - 1e-9 <= ang <= scenes.FLOOR_ANGLE_RANGE_DEG[1] + 1e-9
        )
        no_overlap = float(np.hypot(obj[0] - base[0], obj[1] - base[1])) > ROBOT_BASE_RADIUS_M
    else:
        local_x = float(obj[0] - base[0])
        local_y = float(obj[1] - base[1])
        if skill == "counter_pick":
            inside = (
                layout_mod.CUBE_X_RANGE[0] - 1e-9 <= local_x <= layout_mod.CUBE_X_RANGE[1] + 1e-9
                and layout_mod.CUBE_Y_RANGE[0] - 1e-9 <= local_y <= layout_mod.CUBE_Y_RANGE[1] + 1e-9
            )
        else:
            inside = (
                scenes.PICK_PLACE_OBJECT_X_RANGE[0] - 1e-9 <= local_x <= scenes.PICK_PLACE_OBJECT_X_RANGE[1] + 1e-9
                and scenes.PICK_PLACE_OBJECT_Y_RANGE[0] - 1e-9 <= local_y <= scenes.PICK_PLACE_OBJECT_Y_RANGE[1] + 1e-9
            )
        # Object footprint must sit over the table top and should not overlap the robot base.
        table_x = (layout_mod.TABLE_FRONT_X, layout_mod.TABLE_FRONT_X + layout_mod.TABLE_DEPTH_X)
        no_overlap = (
            float(obj[2]) - height / 2.0 >= support_z - Z_TOL_M
            and table_x[0] <= local_x - size[0] / 2.0 + 1e-9
            and local_x + size[0] / 2.0 <= table_x[1] + 1e-9
            and abs(local_y) + size[1] / 2.0 <= layout_mod.TABLE_WIDTH_Y / 2.0 + 1e-9
        )
        if skill == "pick_place":
            plate = np.asarray(lay["plate_pos"], dtype=float)
            plate_size = np.asarray(lay["plate_size"], dtype=float)
            px, py = float(plate[0] - base[0]), float(plate[1] - base[1])
            if _boxes_overlap(
                local_x, local_y, size[0] / 2.0, size[1] / 2.0,
                px, py, plate_size[0] / 2.0, plate_size[1] / 2.0,
            ):
                no_overlap = False

    obj_heading, robot_yaw, _base = _heading_pose(skill, lay)
    support_heading = support_z - NOMINAL_HEIGHT_M
    scene = chooser.scene_geometry(
        obj_heading,
        float(lay["object_yaw"]) - robot_yaw,
        size,
        object_shape=spec["shape"],
        support_z=support_heading,
        nominal_height=NOMINAL_HEIGHT_M,
        include_table=(skill != "floor_pick"),
    )
    choice = chooser.choose_grasp(skill, scene)
    grasp_ok = choice.best is not None
    return {
        "on_surface": bool(on_surface),
        "inside_area": bool(inside),
        "no_overlaps": bool(no_overlap),
        "grasp_exists": bool(grasp_ok),
        "valid": bool(on_surface and inside and no_overlap and grasp_ok),
        "rejected": choice.rejected_reasons(),
    }


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def check_skill(skill: str, layouts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [check_scene(skill, lay) for lay in layouts]
    n = len(rows)
    counts = {key: sum(1 for r in rows if r[key]) for key in ("on_surface", "inside_area", "no_overlaps", "grasp_exists", "valid")}
    lo, hi = wilson_interval(counts["grasp_exists"], n)
    rejection_totals: dict[str, int] = {}
    cell_counts: dict[str, dict[str, int]] = {}
    for lay, row in zip(layouts, rows):
        for reason, count in row["rejected"].items():
            rejection_totals[reason] = rejection_totals.get(reason, 0) + int(count)
        cell = scenes.layout_cell(skill, lay)
        key = f"{cell[0]},{cell[1]}"
        bucket = cell_counts.setdefault(key, {"n": 0, "valid": 0})
        bucket["n"] += 1
        bucket["valid"] += 1 if row["valid"] else 0
    for bucket in cell_counts.values():
        bucket["rate"] = bucket["valid"] / bucket["n"] if bucket["n"] else 0.0
    return {
        "skill": skill,
        "n": n,
        "counts": counts,
        "grasp_exists_share": counts["grasp_exists"] / n if n else 0.0,
        "grasp_exists_wilson95": [lo, hi],
        "valid_share": counts["valid"] / n if n else 0.0,
        "rejection_totals": rejection_totals,
        "cell_map": cell_counts,
        "failures": [{"seed": lay.get("seed"), **row} for lay, row in zip(layouts, rows) if not row["valid"]][:10],
    }


def check_first_200(skill: str, seed_list: str = "demos") -> dict[str, Any]:
    seeds = list(scenes.seed_list(seed_list)[:200])
    layouts = [scenes.sample_layout(skill, seed) for seed in seeds]
    return check_skill(skill, layouts)
