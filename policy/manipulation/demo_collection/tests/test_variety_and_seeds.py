import math

import numpy as np
import pytest

from experiments.few_demo_skills import coverage as exp_coverage
from experiments.few_demo_skills import scene_lists
from policy.manipulation.demo_collection import coverage, layout_check, scenes, variety


def test_variant_counted_demo_and_test_seeds_are_disjoint():
    pools = {
        "variant_pick": set(scenes.seed_list("variant_pick")),
        "counted": set(scenes.seed_list("counted")),
        "demos": set(scenes.seed_list("demos")),
        "tests": set(scenes.seed_list("tests")),
    }
    assert len(pools["variant_pick"]) == 20
    assert len(pools["counted"]) == 50
    for a in pools:
        for b in pools:
            if a < b:
                assert pools[a].isdisjoint(pools[b]), (a, b)


def test_demo_nested_subsets_and_first_25_cover_the_area():
    for skill in scenes.SKILLS:
        subsets = scenes.nested_demo_subsets(skill)
        assert sorted(subsets) == [25, 50, 100, 200]
        for smaller, larger in ((25, 50), (50, 100), (100, 200)):
            assert subsets[larger][:smaller] == subsets[smaller]
        cells = {
            scenes.layout_cell(skill, scenes.sample_layout(skill, seed))
            for seed in subsets[25]
        }
        assert len(cells) == 25, (skill, len(cells))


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


def test_keep_scene_only_when_both_bodies_solved_it():
    scenes_out = scene_lists.scene_sets("floor_pick", seed=3)["sizes"][25]
    ids = [s["scene_id"] for s in scenes_out]
    body_a = {sid: (i % 2 == 0) for i, sid in enumerate(ids)}
    body_b = {sid: (i % 3 != 0) for i, sid in enumerate(ids)}
    out = variety.filter_solved_by_both_bodies(scenes_out, {"joint": body_a, "separate": body_b})
    assert out["n_input"] == 25
    assert out["n_kept"] == sum(1 for sid in ids if body_a[sid] and body_b[sid])
    assert out["body_rates"]["joint"] == pytest.approx(13 / 25)
    assert all(body_a[s["scene_id"]] and body_b[s["scene_id"]] for s in out["kept"])


def test_coverage_map_marks_empty_and_failure_cells():
    cells = [(0, 0), (0, 1), (1, 0), (1, 1)]
    table = coverage.coverage_map(cells, [
        {"cell": (0, 0), "success": True},
        {"cell": (0, 1), "success": True},
        {"cell": (0, 1), "success": False},
    ])
    assert table[(0, 0)]["empty"] is False and table[(0, 0)]["has_failure"] is False
    assert table[(0, 1)]["has_failure"] is True and table[(0, 1)]["rate"] == pytest.approx(0.5)
    assert table[(1, 0)]["empty"] is True
    text = coverage.render_text(cells, table, 2, 2)
    assert text.splitlines()[0].startswith("ok !!")
    assert ".." in text
    out = exp_coverage.skill_coverage("floor_pick", [{"cell": (0, 0), "success": False}])
    assert out["cells"][(0, 0)]["has_failure"] is True
    assert out["cells"][(4, 4)]["empty"] is True


def test_layout_check_accepts_sampled_scenes_and_catches_bad_ones():
    for skill in scenes.SKILLS:
        layouts = [scenes.sample_layout(skill, s) for s in scenes.TEST_SEEDS[:5]]
        summary = layout_check.check_skill(skill, layouts)
        assert summary["counts"]["on_surface"] == 5
        assert summary["counts"]["inside_area"] == 5
        assert summary["counts"]["no_overlaps"] == 5
        # The checker reports a bad scene per rule.
    good = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    bad = dict(good)
    bad["object_pos"] = [good["object_pos"][0], good["object_pos"][1], good["object_pos"][2] + 0.05]
    assert layout_check.check_scene("floor_pick", bad)["on_surface"] is False
    bad = dict(good)
    bad["object_pos"] = [0.5, 0.0, good["object_pos"][2]]
    bad["grasp_distance_m"] = 0.5
    bad["grasp_angle_deg"] = 0.0
    bad["robot_pos"] = [0.0, 0.0, 0.0]
    assert layout_check.check_scene("floor_pick", bad)["inside_area"] is True
    outside = dict(bad)
    outside["grasp_distance_m"] = 0.9
    assert layout_check.check_scene("floor_pick", outside)["inside_area"] is False
    pick = scenes.sample_layout("pick_place", scenes.TEST_SEEDS[0])
    overlapped = dict(pick)
    overlapped["object_pos"] = [pick["plate_pos"][0], pick["plate_pos"][1], pick["object_pos"][2]]
    assert layout_check.check_scene("pick_place", overlapped)["no_overlaps"] is False


def test_counter_uses_one_object_for_all_scenes_and_fallback_is_not_excluded():
    from policy.manipulation.demo_collection import scenes

    objects = {scenes.sample_layout("counter_pick", seed)["object"] for seed in scenes.DEMO_SEEDS}
    assert len(objects) == 1
    assert scenes.COUNTER_FALLBACK_OBJECT not in objects or objects == {scenes.COUNTER_FALLBACK_OBJECT}
    excluded = {v for values in scenes.EXCLUDED_ASSETS.values() for v in values}
    assert scenes.COUNTER_FALLBACK_OBJECT not in excluded
    assert scenes.OBJECT_SPECS[scenes.COUNTER_FALLBACK_OBJECT]["usd_path"].endswith(".usd")
