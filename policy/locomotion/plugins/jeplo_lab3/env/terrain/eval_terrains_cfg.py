"""Deterministic terrain scene for the S24 terrain test: one tile per cell at once.

All tiles use a 0.03 m horizontal grid (training itself uses 0.08 m) and the training
slope threshold 0.5 (Isaac's TerrainGenerator copies both into every sub-terrain). Stairs
(5 up, 2.4 m flat top, 5 down, 0.30 m deep, 6 m wide) and the single 6 m wide box are
small height fields of our own; rough tiles are JEPLO's discrete grid at training
difficulty 0.2 and 0.8. All tile goals are placed 1000 m away so no waypoint is reached.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

TILE_SIZE = (9.0, 9.0)
GRID_SCALE = 0.03
VERTICAL_SCALE = 0.005
SLOPE_THRESHOLD = 0.5
STEP_DEPTH_M = 0.30
STEP_PX = 10
NUM_STEPS = 5
TOP_LEN_M = 2.4
TOP_PX = 80
STAIR_WIDTH_M = 6.0
STAIR_WIDTH_PX = 200
STAIRS_START_M = -2.7
STAIRS_TOP_START_M = -1.2
STAIRS_TOP_END_M = 1.2
STAIRS_END_M = 2.7
BOX_LENGTH_M = 1.5
BOX_WIDTH_M = 6.0
PLATFORM_LEN_M = 2.5
NUM_GOALS = 8
GOAL_FAR_M = 1000.0
SEED_BASE = 2401

STAIR_LEVELS_CM = (5, 10, 15, 20)
BOX_LEVELS_CM = (10, 20, 30, 40)
ROUGH_DIFFICULTIES = (("easy", 0.2), ("hard", 0.8))
STAIR_MODES = ("up", "down", "diag")


def tile_specs() -> list[dict]:
    """One spec per tile type of the test table (stairs x4, box x4, rough x2)."""
    out = []
    for level in STAIR_LEVELS_CM:
        out.append(
            {
                "name": f"stairs_{level:02d}",
                "kind": "stairs",
                "height_m": level / 100.0,
                "horizontal_scale": GRID_SCALE,
                "seed": SEED_BASE + level,
            }
        )
    for level in BOX_LEVELS_CM:
        out.append(
            {
                "name": f"box_{level:02d}",
                "kind": "box",
                "height_m": level / 100.0,
                "horizontal_scale": GRID_SCALE,
                "seed": SEED_BASE + 100 + level,
            }
        )
    for label, difficulty in ROUGH_DIFFICULTIES:
        out.append(
            {
                "name": f"rough_{label}",
                "kind": "rough",
                "difficulty": difficulty,
                "horizontal_scale": GRID_SCALE,
                "seed": SEED_BASE + 200 + int(round(difficulty * 10)),
            }
        )
    return out


def cell_specs() -> list[dict]:
    """The 18 test cells: 12 stairs (4 levels x up/down/diag), 4 box, 2 rough."""
    out = []
    for level in STAIR_LEVELS_CM:
        for mode in STAIR_MODES:
            out.append(
                {
                    "name": f"stairs_{level:02d}_{mode}",
                    "tile": f"stairs_{level:02d}",
                    "kind": "stairs",
                    "mode": mode,
                    "level_m": level / 100.0,
                }
            )
    for level in BOX_LEVELS_CM:
        out.append(
            {
                "name": f"box_{level:02d}",
                "tile": f"box_{level:02d}",
                "kind": "box",
                "mode": "straight",
                "level_m": level / 100.0,
            }
        )
    for label, difficulty in ROUGH_DIFFICULTIES:
        out.append(
            {
                "name": f"rough_{label}",
                "tile": f"rough_{label}",
                "kind": "rough",
                "mode": "straight",
                "difficulty": difficulty,
            }
        )
    return out


def tile_spec(name: str) -> dict:
    for spec in tile_specs():
        if spec["name"] == name:
            return spec
    raise KeyError(f"unknown test tile {name!r}")


def cell_spec(name: str) -> dict:
    for spec in cell_specs():
        if spec["name"] == name:
            return spec
    raise KeyError(f"unknown test cell {name!r}")


def stairs_geometry() -> dict[str, float]:
    """Stairs geometry in tile-centre coordinates (x along travel, y sideways)."""
    return {
        "start": STAIRS_START_M,
        "top_start": STAIRS_TOP_START_M,
        "top_end": STAIRS_TOP_END_M,
        "end": STAIRS_END_M,
        "step_depth": STEP_DEPTH_M,
        "top_len": TOP_LEN_M,
        "width": STAIR_WIDTH_M,
    }


def box_geometry() -> dict[str, float]:
    return {
        "start": -0.5 * BOX_LENGTH_M,
        "end": 0.5 * BOX_LENGTH_M,
        "length": BOX_LENGTH_M,
        "width": BOX_WIDTH_M,
    }


def ground_height_m(cell: dict, x: float, y: float) -> float:
    """Analytic ground height (m) under a tile-centre point for the fake-env tests."""
    kind = cell["kind"]
    if kind == "box":
        if abs(y) <= 0.5 * BOX_WIDTH_M and abs(x) <= 0.5 * BOX_LENGTH_M:
            return float(cell["level_m"])
        return 0.0
    if kind == "stairs":
        if abs(y) > 0.5 * STAIR_WIDTH_M:
            return 0.0
        level = float(cell["level_m"])
        if x < STAIRS_START_M or x >= STAIRS_END_M:
            return 0.0
        if x < STAIRS_TOP_START_M:
            return float(np.ceil((x - STAIRS_START_M) / STEP_DEPTH_M)) * level
        if x <= STAIRS_TOP_END_M:
            return NUM_STEPS * level
        return float(NUM_STEPS - np.ceil((x - STAIRS_TOP_END_M) / STEP_DEPTH_M)) * level
    return 0.0


def cell_layout(cell: dict, speed_mps: float, time_factor: float, dt: float = 0.02) -> dict:
    """Start pose, finish line and path length in tile-centre coords; same for every body."""
    kind = cell["kind"]
    if kind == "stairs":
        finish_up = STAIRS_TOP_START_M + 0.8
        finish_down = STAIRS_END_M + 0.8
        if cell["mode"] == "up":
            sx, sy, yaw = STAIRS_START_M - 1.0, 0.0, 0.0
            finish, start_z = (finish_up, 0.0), 0.0
        elif cell["mode"] == "down":
            sx, sy, yaw = STAIRS_TOP_END_M - 1.0, 0.0, 0.0
            finish, start_z = (finish_down, 0.0), NUM_STEPS * float(cell["level_m"])
        else:
            sx, sy, yaw = STAIRS_START_M - 1.0, -1.6, 0.25 * np.pi
            finish, start_z = (finish_up, -1.6 + (finish_up - (STAIRS_START_M - 1.0))), 0.0
        dx, dy = float(np.cos(yaw)), float(np.sin(yaw))
        path = ((finish[0] - sx) * dx + (finish[1] - sy) * dy) / (dx * dx + dy * dy)
    elif kind == "box":
        span = box_geometry()
        sx, sy, yaw = span["start"] - 1.0, 0.0, 0.0
        dx, dy = 1.0, 0.0
        finish = (span["end"] + 0.8, 0.0)
        start_z = 0.0
        path = finish[0] - sx
    else:
        sx, sy, yaw = -3.0, 0.0, 0.0
        dx, dy = 1.0, 0.0
        finish = (3.0, 0.0)
        start_z = 0.0
        path = 6.0
    return {
        "start_x_m": float(sx),
        "start_y_m": float(sy),
        "start_yaw_rad": float(yaw),
        "start_z_m": float(start_z),
        "finish_x_m": float(finish[0]),
        "finish_y_m": float(finish[1]),
        "finish_dir_x": float(dx),
        "finish_dir_y": float(dy),
        "path_length_m": float(path),
        "steps": int(np.ceil(path / float(speed_mps) * float(time_factor) / float(dt) - 1e-9)),
    }


def _jep():
    from isaaclab.utils import configclass

    from .parkour_sub_terrains_cfg import (
        ExtremeParkourDiscreteGridTerrainCfg,
    )
    from . import parkour_sub_terrians
    from .parkour_terrain_generator_cfg import ParkourSubTerrainBaseCfg, ParkourTerrainGeneratorCfg
    from .utils import convert_height_field_to_mesh, parkour_field_to_mesh

    return SimpleNamespace(
        configclass=configclass,
        parkour_terrians=parkour_sub_terrians,
        ExtremeParkourDiscreteGridTerrainCfg=ExtremeParkourDiscreteGridTerrainCfg,
        ParkourSubTerrainBaseCfg=ParkourSubTerrainBaseCfg,
        ParkourTerrainGeneratorCfg=ParkourTerrainGeneratorCfg,
        parkour_field_to_mesh=parkour_field_to_mesh,
        convert_height_field_to_mesh=convert_height_field_to_mesh,
    )


def _far_goals(num_goals: int) -> np.ndarray:
    goals = np.zeros((num_goals, 2))
    goals[:, 0] = GOAL_FAR_M
    return goals


def _with_far_goals(result: tuple) -> tuple:
    heights, _goals, _goal_heights, _goal_y_shift, x_edge_mask = result
    return heights, _far_goals(NUM_GOALS), np.zeros(NUM_GOALS), np.zeros(NUM_GOALS), x_edge_mask


def _stairs_field(cfg, height_m: float) -> tuple:
    """Inner height-field function: 5 up steps, 2.4 m flat top, 5 down steps, 6 m wide."""
    h = cfg.horizontal_scale
    width_px = int(cfg.size[0] / h)
    length_px = int(cfg.size[1] / h)
    heights = np.zeros((width_px, length_px), dtype=np.int16)
    height_px = round(height_m / cfg.vertical_scale)
    step_px = round(STEP_DEPTH_M / h)
    top_px = round(TOP_LEN_M / h)
    total_px = 2 * NUM_STEPS * step_px + top_px
    x = max(0, (width_px - total_px) // 2)
    wide_px = round(STAIR_WIDTH_M / h)
    y0 = max(0, (length_px - wide_px) // 2)
    y1 = min(length_px, y0 + wide_px)
    current = 0
    for _ in range(NUM_STEPS):
        current += height_px
        heights[x : x + step_px, y0:y1] = current
        x += step_px
    heights[x : x + top_px, y0:y1] = current
    x += top_px
    for _ in range(NUM_STEPS):
        current -= height_px
        heights[x : x + step_px, y0:y1] = current
        x += step_px
    return heights, _far_goals(NUM_GOALS), np.zeros(NUM_GOALS), np.zeros(NUM_GOALS), None


def _box_field(cfg, height_m: float) -> tuple:
    """Inner height-field function: one 6 m wide box to climb, cross and step down."""
    h = cfg.horizontal_scale
    width_px = int(cfg.size[0] / h)
    length_px = int(cfg.size[1] / h)
    heights = np.zeros((width_px, length_px), dtype=np.int16)
    height_px = round(height_m / cfg.vertical_scale)
    box_px = round(BOX_LENGTH_M / h)
    wide_px = round(BOX_WIDTH_M / h)
    x0 = max(0, width_px // 2 - box_px // 2)
    y0 = max(0, length_px // 2 - wide_px // 2)
    heights[x0 : x0 + box_px, y0 : y0 + wide_px] = height_px
    return heights, _far_goals(NUM_GOALS), np.zeros(NUM_GOALS), np.zeros(NUM_GOALS), None


def _raw_inner(spec: dict, cfg, difficulty: float, jep):
    kind = spec["kind"]
    if kind == "stairs":
        return _stairs_field(cfg, spec["height_m"])
    if kind == "box":
        return _box_field(cfg, spec["height_m"])
    np.random.seed(int(spec["seed"]))
    result = jep.parkour_terrians.parkour_discrete_obstacles_terrain.__wrapped__(
        float(difficulty), cfg, NUM_GOALS
    )
    return _with_far_goals(result)


def _decorated_tile_function(spec: dict, jep):
    @jep.parkour_field_to_mesh
    def tile_function(difficulty, cfg, num_goals):
        heights, goals, goal_heights, goal_y_shift, x_edge_mask = _raw_inner(
            spec, cfg, difficulty, jep
        )
        return heights, goals, goal_heights, goal_y_shift, x_edge_mask

    return tile_function


def _common_fields() -> dict:
    return {
        "proportion": 1.0,
        "size": TILE_SIZE,
        "horizontal_scale": GRID_SCALE,
        "vertical_scale": VERTICAL_SCALE,
        "border_width": 0.0,
        "slope_threshold": SLOPE_THRESHOLD,
        "platform_len": PLATFORM_LEN_M,
        "platform_height": 0.0,
    }


def _sub_cfg(spec: dict, jep):
    common = _common_fields()
    if spec["kind"] == "rough":
        cfg = jep.ExtremeParkourDiscreteGridTerrainCfg(
            **common,
            pad_width=0.1,
            pad_height=0.0,
            apply_roughness=False,
            noise_range=(0.01, 0.03),
            grid_cell_size=(0.5, 0.5),
            grid_height_range=(0.0, 0.2),
            box_height_range=(0.0, 0.4),
            height_difficulty_power=1.0,
            add_boxes=False,
            goal_clearance=(0.35, 0.5),
            goal_y_shift_range=0.8,
            zigzag_y_range=(0.8, 1.2),
            num_obstacle_rows=3,
            obstacle_row_spacing=2.0,
        )
    else:
        cfg = jep.ParkourSubTerrainBaseCfg(**common)
    cfg.function = _decorated_tile_function(spec, jep)
    return cfg


def height_field_pixels(tile_name: str) -> tuple[np.ndarray, dict]:
    """Full int16 height field the mesh wrapper builds for one tile, and its spec."""
    spec = tile_spec(tile_name)
    h = spec["horizontal_scale"]
    jep = _jep()
    cfg = _sub_cfg(spec, jep)
    width_pixels = int(TILE_SIZE[0] / h) + 1
    border_pixels = int(cfg.border_width / h) + 1
    cfg.size = ((width_pixels - 2 * border_pixels) * h, (width_pixels - 2 * border_pixels) * h)
    z, *_ = _raw_inner(spec, cfg, float(spec.get("difficulty", 0.0)), jep)
    heights = np.zeros((width_pixels, width_pixels), dtype=np.int16)
    heights[border_pixels:-border_pixels, border_pixels:-border_pixels] = z
    return heights, spec


def height_field_m(tile_name: str) -> np.ndarray:
    heights, spec = height_field_pixels(tile_name)
    return heights.astype(np.float64) * float(spec.get("vertical_scale", VERTICAL_SCALE))


def mesh_for_tile(tile_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Real height-field mesh (vertices, triangles) using JEPLO's mesh conversion."""
    heights, spec = height_field_pixels(tile_name)
    jep = _jep()
    vertices, triangles = jep.convert_height_field_to_mesh(
        heights,
        spec["horizontal_scale"],
        VERTICAL_SCALE,
        SLOPE_THRESHOLD,
        terrain_size=TILE_SIZE,
    )
    vertices = vertices - np.array([0.5 * TILE_SIZE[0], 0.5 * TILE_SIZE[1], 0.0], dtype=vertices.dtype)
    return vertices, triangles


def make_generator_cfg():
    """One scene with all 18 cells as columns (JEPLO's generator uses a column per sub-terrain)."""
    jep = _jep()
    cells = cell_specs()
    sub = {}
    for cell in cells:
        spec = tile_spec(cell["tile"])
        cfg = _sub_cfg(spec, jep)
        cfg.proportion = 1.0 / len(cells)
        sub[cell["name"]] = cfg
    return jep.ParkourTerrainGeneratorCfg(
        size=TILE_SIZE,
        border_width=20.0,
        sub_terrain_border_width=0.0,
        num_rows=2,
        num_cols=len(cells),
        horizontal_scale=GRID_SCALE,
        vertical_scale=VERTICAL_SCALE,
        slope_threshold=SLOPE_THRESHOLD,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        curriculum=True,
        sub_terrains=sub,
        num_goals=NUM_GOALS,
    )


def triangle_count() -> dict:
    """Triangles of the generated 36-tile scene (2 rows x 18 columns)."""
    n = int(TILE_SIZE[0] / GRID_SCALE) + 1
    per_tile = 2 * (n - 1) * (n - 1)
    return {"rows": 2, "cols": len(cell_specs()), "triangles": 2 * len(cell_specs()) * per_tile}
