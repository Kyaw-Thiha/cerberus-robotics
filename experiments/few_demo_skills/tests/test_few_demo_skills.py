"""Study-code tests for the few-demo skill scenes and coverage helpers."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from experiments.few_demo_skills import coverage as exp_coverage
from experiments.few_demo_skills import scene_lists
from policy.manipulation.demo_collection import scenes, variety


def test_variety_sets_are_nested_and_25_cover_whole_area():
    for skill in scenes.SKILLS:
        sets = scene_lists.scene_sets(skill, seed=123)
        by_size = sets["sizes"]
        assert sorted(by_size) == [25, 50, 100, 200]
        for smaller, larger in ((25, 50), (50, 100), (100, 200)):
            assert by_size[larger][:smaller] == by_size[smaller]
        cells = {(c["row"], c["col"]) for c in scene_lists.area_cells(skill)}
        assert len(cells) == 25
        first25 = {(int(s["cell"][0]), int(s["cell"][1])) for s in by_size[25]}
        assert first25 == cells


def test_variety_ranges_and_simulator_only_weight():
    scenes_out = scene_lists.scene_sets("floor_pick", seed=7)["scenes"]
    assert len(scenes_out) == 200
    pushed = 0
    for i, scene in enumerate(scenes_out):
        sim = scene["simulator"]
        assert 0.05 <= sim["mass_kg"] <= 0.6
        assert 0.5 <= sim["friction"] <= 1.2
        assert 0.9 <= sim["light_intensity"] <= 1.1
        assert all(abs(c - b) <= 0.05 + 1e-9 for c, b in zip(sim["table_colour_rgb"], variety.TABLE_COLOUR_BASE))
        push = float(np.linalg.norm(sim["hand_push_m"]))
        if push > 0:
            pushed += 1
            assert 0.01 - 1e-9 <= push <= 0.03 + 1e-9
        else:
            assert i % 3 != 0
        assert "mass_kg" not in scene["layout"]
        assert "weight" not in scene["layout"]
    assert abs(pushed - len(scenes_out) // 3) <= 1


def test_robot_start_is_within_10cm_and_15deg():
    for skill in scenes.SKILLS:
        nominal_xy, nominal_yaw = scene_lists._nominal_robot(skill)
        for scene in scene_lists.scene_sets(skill, seed=11)["scenes"]:
            lay = scene["layout"]
            dx = lay["robot_pos"][0] - nominal_xy[0]
            dy = lay["robot_pos"][1] - nominal_xy[1]
            assert math.hypot(dx, dy) <= 0.10 + 1e-9
            dyaw = abs((lay["robot_yaw"] - nominal_yaw + math.pi) % (2 * math.pi) - math.pi)
            assert dyaw <= math.radians(15.0) + 1e-9


def test_experiment_skill_coverage_wraps_core_map():
    out = exp_coverage.skill_coverage("floor_pick", [{"cell": (0, 0), "success": False}])
    assert out["cells"][(0, 0)]["has_failure"] is True
    assert out["cells"][(4, 4)]["empty"] is True
