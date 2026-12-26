import pytest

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


def test_keep_scene_only_when_both_bodies_solved_it():
    scenes_out = [{"scene_id": f"floor_pick:{seed}"} for seed in scenes.COUNTED_SEEDS[:25]]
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
