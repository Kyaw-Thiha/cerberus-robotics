from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.demo_collection import scenes

REPO = Path(__file__).resolve().parents[4]


def test_demo_and_test_seeds_are_disjoint():
    demo = set(scenes.DEMO_SEEDS)
    tests = set(scenes.TEST_SEEDS)
    smoke = set(scenes.SMOKE_SEEDS)
    assert len(demo) == len(scenes.DEMO_SEEDS) == 200
    assert demo.isdisjoint(tests)
    assert demo.isdisjoint(smoke)
    assert tests.isdisjoint(smoke)


def test_drawn_layouts_differ_between_demo_and_test_seeds():
    for skill in scenes.SKILLS:
        demo_layouts = scenes.layouts_for(skill, scenes.DEMO_SEEDS[:10])
        test_layouts = scenes.layouts_for(skill, scenes.TEST_SEEDS[:10])
        demo_poses = [tuple(l["object_pos"]) for l in demo_layouts]
        test_poses = [tuple(l["object_pos"]) for l in test_layouts]
        assert set(demo_poses).isdisjoint(set(test_poses))
        assert len(set(demo_poses)) == len(demo_poses)


def test_nested_demo_subsets_are_prefixes_of_one_shuffled_list():
    for skill in scenes.SKILLS:
        subsets = scenes.nested_demo_subsets(skill)
        assert sorted(subsets) == [25, 50, 100, 200]
        full = scenes.shuffled_demo_seeds(skill)
        assert len(full) == 200 and set(full) == set(scenes.DEMO_SEEDS)
        for prev, count in zip((0, 25, 50, 100), (25, 50, 100, 200)):
            assert subsets[count] == full[:count]
            assert subsets[count][:prev] == (subsets[prev] if prev else ())


def test_floor_pick_objects_are_in_range_and_angle():
    for seed in scenes.TEST_SEEDS[:50]:
        lay = scenes.sample_layout("floor_pick", seed)
        assert 0.35 - 1e-9 <= lay["grasp_distance_m"] <= 0.75 + 1e-9
        assert -45.0 - 1e-9 <= lay["grasp_angle_deg"] <= 45.0 + 1e-9
        # object is exactly that far from the base centre along the heading + angle
        dx = lay["object_pos"][0] - lay["robot_pos"][0]
        dy = lay["object_pos"][1] - lay["robot_pos"][1]
        assert abs((dx * dx + dy * dy) ** 0.5 - lay["grasp_distance_m"]) < 1e-9


def test_counter_pick_reuses_pick_place_kitchen():
    for seed in scenes.TEST_SEEDS[:20]:
        lay = scenes.sample_layout("counter_pick", seed)
        assert lay["scene_id"] == scenes.COUNTER_SCENE_ID == "lightwheel:1:1"
        assert lay["robot_yaw"] == 0.0
        assert lay["support_z"] == 0.30
        assert "dex_cube" not in lay["object"]


def test_objects_not_used_by_drawer_pick_place_or_place():
    scenes.validate_scene_tables()
    excluded = {v for values in scenes.EXCLUDED_ASSETS.values() for v in values}
    for object_name in scenes.SKILL_OBJECTS.values():
        assert object_name not in excluded
    assert "dex_cube" in scenes.EXCLUDED_ASSETS["pick_place"]
    assert "go2_arx5_plate" in scenes.EXCLUDED_ASSETS["place"]


def test_object_paths_exist_in_arena_object_library_and_fit_gripper():
    library = REPO / "third_party/IsaacLab-Arena/isaaclab_arena/assets/object_library.py"
    text = library.read_text(encoding="utf-8")
    for name, spec in scenes.OBJECT_SPECS.items():
        assert spec["usd_path"] in text, f"{name} usd_path not found in object_library.py"
        assert spec["grasp_width_m"] < 0.088


def test_seed_list_lookup():
    assert scenes.seed_list("demos_smoke") == scenes.SMOKE_SEEDS
    with pytest.raises(ValueError, match="unknown seed list"):
        scenes.seed_list("nope")


def _layout_key(layout):
    def norm(value):
        if isinstance(value, (list, tuple)):
            return tuple(norm(v) for v in value)
        if isinstance(value, float):
            return round(value, 9)
        return value

    return tuple(sorted((k, norm(v)) for k, v in layout.items() if k not in ("seed", "skill")))


def test_new_seed_lists_share_no_seed_and_no_layout_with_each_other_or_older_lists():
    assert len(scenes.seed_list("dev_quick")) == 5
    assert len(scenes.seed_list("dev_hard")) == 10
    assert len(scenes.seed_list("scored")) == 50
    older = ("demos", "tests", "variant_pick", "counted", "demos_smoke")
    new = ("dev_quick", "dev_hard", "scored")
    names = list(new) + list(older)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert set(scenes.seed_list(a)).isdisjoint(scenes.seed_list(b)), (a, b)
    for skill in ("floor_pick", "counter_pick", "pick_place", "drawer"):
        seen: dict[tuple, str] = {}
        for name in names:
            for seed in scenes.seed_list(name):
                key = _layout_key(scenes.sample_layout(skill, seed))
                assert key not in seen, (skill, name, seed, seen[key])
                seen[key] = f"{name}:{seed}"


def test_objects_stand_upright_with_the_narrow_side_the_expert_grasps():
    # YCB files: height along y; the sugar box is thin along z (4.5 x 9.3 x 17.6 cm).
    def axis(quat, vec):
        x, y, z, w = quat
        t = 2.0 * np.cross([x, y, z], vec)
        return np.asarray(vec) + w * t + np.cross([x, y, z], t)

    for name in scenes.OBJECT_SPECS:
        for yaw in (0.0, 0.3):
            quat = scenes.object_quat_xyzw(name, yaw)
            assert abs(axis(quat, [0.0, 1.0, 0.0])[2]) > 0.999
    narrow = axis(scenes.object_quat_xyzw("sugar_box", 0.3), [0.0, 0.0, 1.0])
    assert abs(narrow @ [np.cos(0.3), np.sin(0.3), 0.0]) > 0.999
