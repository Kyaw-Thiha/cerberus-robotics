"""Layout sampling for the floor_pick and counter_pick demo and test scenes (pure numpy).

Objects and robot start poses come from fixed seeds. Demo and test seed lists are separate and
disjoint; the 25/50/100/200 demo sets are nested prefixes of one shuffled list per skill.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from policy.manipulation.go2_arx5_stack import layout

# YCB files lie down (height along y, thickness along z): upright_quat_xyzw stands them up.
# Pick objects not used by drawer, pick_place or place. Both come from Arena's YCB library
# (third_party/IsaacLab-Arena/isaaclab_arena/assets/object_library.py, ISAAC_NUCLEUS_DIR paths)
# and fit the 0.088 m gripper opening across their narrow side. Dimensions are in the upright
# frame; the runner prints the simulator's spawned bbox and flags >5 mm differences.
OBJECT_SPECS: dict[str, dict[str, Any]] = {
    "tomato_soup_can": {
        "usd_path": "{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/005_tomato_soup_can.usd",
        "height_m": 0.101,
        "size_m": (0.068, 0.068, 0.101),
        "shape": "cylinder",
        "grasp_width_m": 0.068,  # can diameter
        "upright_quat_xyzw": (-0.70710678, 0.0, 0.0, 0.70710678),
        "mass_kg": 0.35,
        "grasp_yaw_mode": "radial",  # symmetric round object: hand yaw points along base->object
    },
    "sugar_box": {
        "usd_path": "{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/004_sugar_box.usd",
        "height_m": 0.1763,
        "size_m": (0.0451, 0.0927, 0.1763),  # measured mesh bounds (nominal YCB box: 38 x 89 x 175 mm)
        "shape": "box",
        "grasp_width_m": 0.0451,  # thickness, grasped upright across the narrow side
        "upright_quat_xyzw": (-0.5, -0.5, 0.5, 0.5),  # narrow side along x, as the expert expects
        "mass_kg": 0.51,
        "grasp_yaw_mode": "narrow_side",  # align finger closing axis (TCP y) with the narrow box side
    },
}
OBJECT_SPECS["cracker_box"] = {
    "usd_path": "{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/003_cracker_box.usd",
    "height_m": 0.210,
    "size_m": (0.060, 0.158, 0.210),  # YCB cracker box ~60 x 158 x 210 mm; upright rotation still a guess
    "shape": "box",
    "grasp_width_m": 0.060,
    "upright_quat_xyzw": (-0.70710678, 0.0, 0.0, 0.70710678),
    "mass_kg": 0.4,
    "grasp_yaw_mode": "narrow_side",
}
OBJECT_SPECS["dex_cube"] = {
    "usd_path": "{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
    "scale": layout.CUBE_SIZE / 0.06,  # the mesh is a 6 cm cube
    "height_m": layout.CUBE_SIZE,
    "size_m": (layout.CUBE_SIZE,) * 3,
    "shape": "box",
    "grasp_width_m": layout.CUBE_SIZE,
    "upright_quat_xyzw": (-0.70710678, 0.0, 0.0, 0.70710678),
    "mass_kg": layout.CUBE_MASS_KG,
    "grasp_yaw_mode": "radial",
}
SKILL_OBJECTS: dict[str, str] = {
    "floor_pick": "tomato_soup_can",
    "counter_pick": "sugar_box",
}
PICK_PLACE_SKILL = "pick_place"
# Counter pick fallback when no side grasp exists for the sugar box at counter height.
COUNTER_FALLBACK_OBJECT = "cracker_box"
ALL_SKILL_OBJECTS: dict[str, str] = {**SKILL_OBJECTS, PICK_PLACE_SKILL: "dex_cube"}
SKILLS: tuple[str, ...] = tuple(ALL_SKILL_OBJECTS)

# Objects/entities already used by the other skills; tests assert the new objects are not among them.
EXCLUDED_ASSETS: dict[str, tuple[str, ...]] = {
    "drawer": ("isaac_lab_cabinet_drawer", "drawer_top_joint", "chestofdrawers"),
    "pick_place": ("dex_cube", "go2_arx5_plate"),
    "place": ("dex_cube", "go2_arx5_plate", "bowl_ycb_robolab", "sweet_potato"),
}

# Separate, disjoint seed pools. Demo sets are nested prefixes of one shuffled demo list.
DEMO_SEEDS: tuple[int, ...] = tuple(range(10000, 10200))
TEST_SEEDS: tuple[int, ...] = tuple(range(20000, 20100))
VARIANT_PICK_SEEDS: tuple[int, ...] = tuple(range(30000, 30020))
COUNTED_SEEDS: tuple[int, ...] = tuple(range(40000, 40050))
SMOKE_SEEDS: tuple[int, ...] = tuple(range(90000, 90050))
SEED_LISTS: dict[str, tuple[int, ...]] = {
    "demos": DEMO_SEEDS,
    "tests": TEST_SEEDS,
    "variant_pick": VARIANT_PICK_SEEDS,
    "counted": COUNTED_SEEDS,
    "demos_smoke": SMOKE_SEEDS,
}
DEMO_SUBSET_SIZES: tuple[int, ...] = (25, 50, 100, 200)
DEMO_SHUFFLE_SEED = 20261224

# Floor pick: standing base centre to object, in the base heading frame.
FLOOR_DISTANCE_RANGE_M = (0.35, 0.75)
FLOOR_ANGLE_RANGE_DEG = (-45.0, 45.0)
FLOOR_ROBOT_XY_JITTER_M = 0.08
FLOOR_ROBOT_YAW_JITTER_RAD = 0.25
# Counter pick: reuse the pick_place Lightwheel kitchen, its 0.30 m riser and reach envelope.
COUNTER_SCENE_ID = "lightwheel:1:1"
COUNTER_ROBOT_XY = (1.5, -2.6)  # kitchen floor position used by the pick_place env
COUNTER_ROBOT_XY_JITTER_M = 0.05
# Pick and place: the same 0.30 m riser as the counter, cube and plate on its top surface.
PICK_PLACE_PLATE_XY = (0.36, -0.10)
PICK_PLACE_PLATE_SIZE_M = (0.10, 0.10, 0.01)
PICK_PLACE_OBJECT_X_RANGE = (0.32, 0.42)
PICK_PLACE_OBJECT_Y_RANGE = (0.04, 0.12)


def object_quat_xyzw(object_name: str, yaw: float) -> tuple[float, float, float, float]:
    """World orientation of an upright object turned by ``yaw`` about the vertical."""
    x, y, z, w = OBJECT_SPECS[object_name]["upright_quat_xyzw"]
    s, c = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


def _rng(skill: str, seed: int) -> np.random.Generator:
    if skill not in ALL_SKILL_OBJECTS:
        raise ValueError(f"unknown skill {skill!r}; expected one of {list(SKILLS)}")
    offset = {"floor_pick": 101, "counter_pick": 202, "pick_place": 303}[skill]
    return np.random.default_rng(int(seed) * 1000 + offset)


def _drawer_demo():
    from policy.manipulation.skills.articulated_open import drawer_demo

    return drawer_demo


def sample_layout(skill: str, seed: int) -> dict[str, Any]:
    """One object + robot start layout for ``skill`` drawn from ``seed``."""
    if skill == "drawer":
        return _drawer_demo().sample_layout(seed)
    rng = _rng(skill, seed)
    object_name = ALL_SKILL_OBJECTS[skill]
    spec = OBJECT_SPECS[object_name]
    height = float(spec["height_m"])
    object_yaw = float(rng.uniform(-0.3, 0.3))
    if skill == "floor_pick":
        robot_x = float(rng.uniform(-FLOOR_ROBOT_XY_JITTER_M, FLOOR_ROBOT_XY_JITTER_M))
        robot_y = float(rng.uniform(-FLOOR_ROBOT_XY_JITTER_M, FLOOR_ROBOT_XY_JITTER_M))
        robot_yaw = float(rng.uniform(-FLOOR_ROBOT_YAW_JITTER_RAD, FLOOR_ROBOT_YAW_JITTER_RAD))
        distance = float(rng.uniform(*FLOOR_DISTANCE_RANGE_M))
        angle = math.radians(float(rng.uniform(*FLOOR_ANGLE_RANGE_DEG)))
        heading = robot_yaw + angle
        object_pos = [
            robot_x + distance * math.cos(heading),
            robot_y + distance * math.sin(heading),
            height / 2.0,
        ]
        return {
            "skill": skill,
            "seed": int(seed),
            "scene_id": "floor_open",
            "support_z": 0.0,
            "object": object_name,
            "object_pos": object_pos,
            "object_yaw": object_yaw,
            "robot_pos": [robot_x, robot_y, 0.0],
            "robot_yaw": robot_yaw,
            "grasp_distance_m": distance,
            "grasp_angle_deg": math.degrees(angle),
        }
    if skill == PICK_PLACE_SKILL:
        object_x = float(rng.uniform(*PICK_PLACE_OBJECT_X_RANGE))
        object_y = float(rng.uniform(*PICK_PLACE_OBJECT_Y_RANGE))
        plate_x, plate_y = PICK_PLACE_PLATE_XY
        plate_z = layout.TABLE_TOP_Z + PICK_PLACE_PLATE_SIZE_M[2] / 2.0
        object_pos = [object_x, object_y, layout.TABLE_TOP_Z + height / 2.0 + layout.CUBE_REST_MARGIN_M]
        return {
            "skill": skill,
            "seed": int(seed),
            "scene_id": "pick_place_table",
            "support_z": layout.TABLE_TOP_Z,
            "object": object_name,
            "object_pos": object_pos,
            "object_yaw": object_yaw,
            "robot_pos": [0.0, 0.0, 0.0],
            "robot_yaw": 0.0,
            "plate_pos": [plate_x, plate_y, plate_z],
            "plate_size": list(PICK_PLACE_PLATE_SIZE_M),
            "grasp_distance_m": math.hypot(object_x, object_y),
            "grasp_angle_deg": math.degrees(math.atan2(object_y, object_x)),
        }
    robot_x = COUNTER_ROBOT_XY[0] + float(rng.uniform(-COUNTER_ROBOT_XY_JITTER_M, COUNTER_ROBOT_XY_JITTER_M))
    robot_y = COUNTER_ROBOT_XY[1] + float(rng.uniform(-COUNTER_ROBOT_XY_JITTER_M, COUNTER_ROBOT_XY_JITTER_M))
    # Wide side towards the robot, so that the hand reaches forward and closes on the narrow side.
    object_yaw += math.pi / 2.0
    local_x = float(rng.uniform(*layout.CUBE_X_RANGE))
    local_y = float(rng.uniform(*layout.CUBE_Y_RANGE))
    object_pos = [
        robot_x + local_x,
        robot_y + local_y,
        layout.TABLE_TOP_Z + height / 2.0 + layout.CUBE_REST_MARGIN_M,
    ]
    return {
        "skill": skill,
        "seed": int(seed),
        "scene_id": COUNTER_SCENE_ID,
        "support_z": layout.TABLE_TOP_Z,
        "object": object_name,
        "object_pos": object_pos,
        "object_yaw": object_yaw,
        "robot_pos": [robot_x, robot_y, 0.0],
        "robot_yaw": 0.0,
        "grasp_distance_m": math.hypot(local_x, local_y),
        "grasp_angle_deg": math.degrees(math.atan2(local_y, local_x)),
    }


def shuffled_demo_seeds(skill: str) -> tuple[int, ...]:
    """The full demo list in one deterministic order whose first 25 cover all 25 area cells."""
    rng = np.random.default_rng(DEMO_SHUFFLE_SEED + {"floor_pick": 0, "counter_pick": 1, "pick_place": 2, "drawer": 3}[skill])
    order = [int(i) for i in rng.permutation(len(DEMO_SEEDS))]
    # First pick one seed per grid cell so the 25-demo prefix touches the whole area.
    picked: list[int] = []
    seen: set[tuple[int, int]] = set()
    for i in order:
        cell = layout_cell(skill, sample_layout(skill, int(DEMO_SEEDS[i])))
        if cell not in seen:
            seen.add(cell)
            picked.append(i)
        if len(picked) == 25:
            break
    rest = [i for i in order if i not in set(picked)]
    return tuple(int(DEMO_SEEDS[i]) for i in picked + rest)


def layout_cell(skill: str, layout: dict[str, Any]) -> tuple[int, int]:
    """(row, col) in the 5x5 area grid for a sampled layout (row-major bounds)."""
    if skill == "drawer":
        return _drawer_demo().layout_cell(layout)
    if skill == "floor_pick":
        u = (float(layout["grasp_distance_m"]) - FLOOR_DISTANCE_RANGE_M[0]) / (
            FLOOR_DISTANCE_RANGE_M[1] - FLOOR_DISTANCE_RANGE_M[0]
        )
        v = (float(layout["grasp_angle_deg"]) - FLOOR_ANGLE_RANGE_DEG[0]) / (
            FLOOR_ANGLE_RANGE_DEG[1] - FLOOR_ANGLE_RANGE_DEG[0]
        )
    elif skill == "counter_pick":
        base = COUNTER_ROBOT_XY
        u = (float(layout["object_pos"][0]) - base[0] - layout_mod().CUBE_X_RANGE[0]) / (
            layout_mod().CUBE_X_RANGE[1] - layout_mod().CUBE_X_RANGE[0]
        )
        v = (float(layout["object_pos"][1]) - base[1] - layout_mod().CUBE_Y_RANGE[0]) / (
            layout_mod().CUBE_Y_RANGE[1] - layout_mod().CUBE_Y_RANGE[0]
        )
    elif skill == PICK_PLACE_SKILL:
        u = (float(layout["object_pos"][0]) - PICK_PLACE_OBJECT_X_RANGE[0]) / (
            PICK_PLACE_OBJECT_X_RANGE[1] - PICK_PLACE_OBJECT_X_RANGE[0]
        )
        v = (float(layout["object_pos"][1]) - PICK_PLACE_OBJECT_Y_RANGE[0]) / (
            PICK_PLACE_OBJECT_Y_RANGE[1] - PICK_PLACE_OBJECT_Y_RANGE[0]
        )
    else:
        raise ValueError(f"unknown skill {skill!r}")
    col = int(min(4, max(0, math.floor(u * 5))))
    row = int(min(4, max(0, math.floor(v * 5))))
    return row, col


def layout_mod():
    from policy.manipulation.go2_arx5_stack import layout as layout_mod

    return layout_mod


def nested_demo_subsets(skill: str) -> dict[int, tuple[int, ...]]:
    """25/50/100/200 demo seeds as nested prefixes of the shuffled list."""
    shuffled = shuffled_demo_seeds(skill)
    return {n: shuffled[:n] for n in DEMO_SUBSET_SIZES}


def seed_list(name: str) -> tuple[int, ...]:
    if name not in SEED_LISTS:
        raise ValueError(f"unknown seed list {name!r}; known: {sorted(SEED_LISTS)}")
    return SEED_LISTS[name]


def layouts_for(skill: str, seeds: Sequence[int]) -> list[dict[str, Any]]:
    return [sample_layout(skill, seed) for seed in seeds]


def validate_scene_tables() -> None:
    """Raise if a chosen object is excluded or could not fit the gripper."""
    excluded = {name for names in EXCLUDED_ASSETS.values() for name in names}
    for skill, object_name in ALL_SKILL_OBJECTS.items():
        if skill != PICK_PLACE_SKILL and object_name in excluded:
            raise ValueError(f"{skill}: object {object_name!r} is already used by another skill")
        if object_name not in OBJECT_SPECS:
            raise ValueError(f"{skill}: unknown object {object_name!r}")
    if len(set(SKILL_OBJECTS.values())) != len(SKILL_OBJECTS):
        raise ValueError("floor_pick and counter_pick must use different objects")
    if COUNTER_FALLBACK_OBJECT in excluded:
        raise ValueError(f"counter fallback {COUNTER_FALLBACK_OBJECT!r} is used by another skill")
    for name, spec in OBJECT_SPECS.items():
        if not 0.0 < float(spec["grasp_width_m"]) < 0.088:
            raise ValueError(f"object {name!r} does not fit the 0.088 m gripper opening")
