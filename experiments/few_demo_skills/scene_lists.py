"""Skill scene lists: 5x5 area cells and layout samplers for the variety generator."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from policy.manipulation.demo_collection import scenes, variety
from policy.manipulation.go2_arx5_stack import layout as layout_mod

GRID_ROWS = 5
GRID_COLS = 5


def _bins(lo: float, hi: float, n: int) -> list[tuple[float, float]]:
    edges = np.linspace(float(lo), float(hi), n + 1)
    return [(float(edges[i]), float(edges[i + 1])) for i in range(n)]


def area_cells(skill: str) -> list[dict[str, Any]]:
    """The 25 grid cells covering the skill's test area, row-major."""
    cells = []
    if skill == "floor_pick":
        dist_bins = _bins(*scenes.FLOOR_DISTANCE_RANGE_M, GRID_ROWS)
        angle_bins = _bins(*scenes.FLOOR_ANGLE_RANGE_DEG, GRID_COLS)
        for row, (d0, d1) in enumerate(dist_bins):
            for col, (a0, a1) in enumerate(angle_bins):
                cells.append({"skill": skill, "row": row, "col": col, "distance_m": [d0, d1], "angle_deg": [a0, a1]})
    elif skill == "counter_pick":
        x_bins = _bins(*layout_mod.CUBE_X_RANGE, GRID_ROWS)
        y_bins = _bins(*layout_mod.CUBE_Y_RANGE, GRID_COLS)
        for row, (x0, x1) in enumerate(x_bins):
            for col, (y0, y1) in enumerate(y_bins):
                cells.append({"skill": skill, "row": row, "col": col, "local_x_m": [x0, x1], "local_y_m": [y0, y1]})
    elif skill == "pick_place":
        x_bins = _bins(*scenes.PICK_PLACE_OBJECT_X_RANGE, GRID_ROWS)
        y_bins = _bins(*scenes.PICK_PLACE_OBJECT_Y_RANGE, GRID_COLS)
        for row, (x0, x1) in enumerate(x_bins):
            for col, (y0, y1) in enumerate(y_bins):
                cells.append({"skill": skill, "row": row, "col": col, "local_x_m": [x0, x1], "local_y_m": [y0, y1]})
    else:
        raise ValueError(f"unknown skill {skill!r}")
    return cells


def _nominal_robot(skill: str) -> tuple[list[float], float]:
    if skill == "floor_pick":
        return [0.0, 0.0], 0.0
    if skill == "counter_pick":
        return [float(scenes.COUNTER_ROBOT_XY[0]), float(scenes.COUNTER_ROBOT_XY[1])], 0.0
    return [0.0, 0.0], 0.0


def sample_cell_layout(skill: str, cell: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """One layout inside ``cell`` with robot start, object angle and simulator-only variety."""
    nominal_xy, nominal_yaw = _nominal_robot(skill)
    robot_xy, robot_yaw = variety.robot_start_offset(rng, nominal_xy, nominal_yaw)
    object_name = scenes.ALL_SKILL_OBJECTS[skill]
    spec = scenes.OBJECT_SPECS[object_name]
    height = float(spec["height_m"])
    object_yaw = float(rng.uniform(-0.3, 0.3))
    if skill == "floor_pick":
        d = float(rng.uniform(*cell["distance_m"]))
        angle = math.radians(float(rng.uniform(*cell["angle_deg"])))
        heading = robot_yaw + angle
        obj = [robot_xy[0] + d * math.cos(heading), robot_xy[1] + d * math.sin(heading), height / 2.0]
        out = {
            "skill": skill, "scene_id": "floor_variety", "support_z": 0.0,
            "object": object_name, "object_pos": obj, "object_yaw": object_yaw,
            "robot_pos": [robot_xy[0], robot_xy[1], 0.0], "robot_yaw": robot_yaw,
            "grasp_distance_m": d, "grasp_angle_deg": math.degrees(angle),
        }
    else:
        lx = float(rng.uniform(*cell["local_x_m"]))
        ly = float(rng.uniform(*cell["local_y_m"]))
        c, s = math.cos(robot_yaw), math.sin(robot_yaw)
        obj_x = robot_xy[0] + c * lx - s * ly
        obj_y = robot_xy[1] + s * lx + c * ly
        obj_z = layout_mod.TABLE_TOP_Z + height / 2.0 + layout_mod.CUBE_REST_MARGIN_M
        if skill == "counter_pick":
            object_yaw += math.pi / 2.0
        out = {
            "skill": skill, "scene_id": f"{skill}_variety", "support_z": layout_mod.TABLE_TOP_Z,
            "object": object_name, "object_pos": [obj_x, obj_y, obj_z],
            "object_yaw": object_yaw, "robot_pos": [robot_xy[0], robot_xy[1], 0.0],
            "robot_yaw": robot_yaw, "grasp_distance_m": math.hypot(lx, ly),
            "grasp_angle_deg": math.degrees(math.atan2(ly, lx)),
        }
        if skill == "pick_place":
            plate_xy = scenes.PICK_PLACE_PLATE_XY
            out["plate_pos"] = [plate_xy[0], plate_xy[1], layout_mod.TABLE_TOP_Z + scenes.PICK_PLACE_PLATE_SIZE_M[2] / 2.0]
            out["plate_size"] = list(scenes.PICK_PLACE_PLATE_SIZE_M)
    out["cell"] = [cell["row"], cell["col"]]
    return out


def scene_sets(skill: str, seed: int = 20261226) -> dict[str, Any]:
    """Nested 25/50/100/200 variety scene sets for ``skill``."""
    cells = area_cells(skill)
    return variety.generate_scenes(skill, cells, lambda cell, rng: sample_cell_layout(skill, cell, rng), seed=seed)


__all__ = ["area_cells", "sample_cell_layout", "scene_sets", "GRID_ROWS", "GRID_COLS"]
