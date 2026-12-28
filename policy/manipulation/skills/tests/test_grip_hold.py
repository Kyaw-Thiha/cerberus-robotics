import math

import numpy as np
import pytest

from policy.manipulation.demo_collection import scenes
from policy.manipulation.skills.articulated_open import drawer_demo as dd
from policy.manipulation.skills.object_lift import expert as expert_mod
from policy.manipulation.skills.object_lift import grasp_chooser as gc
from policy.manipulation.skills.object_lift import grip_test as grip_test_mod


def test_hold_depth_measures_from_the_fingertip_end_back_to_the_contact_line():
    geo = gc.load_robot_geometry()
    level = gc.quat_to_matrix(gc.quat_from_yaw_pitch(0.0, 0.0))
    can = scenes.OBJECT_SPECS["tomato_soup_can"]
    obj = np.array([0.45, 0.0, 0.0])
    assert gc.hold_depth(level, obj, obj, 0.0, can["size_m"], "cylinder") == pytest.approx(
        geo.tip_front_m
    )
    deeper = gc.hold_depth(level, obj + np.array([0.02, 0.0, 0.0]), obj, 0.0, can["size_m"], "cylinder")
    assert deeper == pytest.approx(geo.tip_front_m + 0.02)
    box = scenes.OBJECT_SPECS["sugar_box"]
    overlap = gc.hold_depth(level, obj, obj, math.pi / 2.0, box["size_m"], "box")
    assert overlap == pytest.approx(geo.tip_front_m + 0.5 * box["size_m"][1])


def test_can_axis_crossing_depth_at_pitch_60_and_old_aim_is_not_deep():
    cfg = gc.load_chooser_config()
    expert_cfg = expert_mod.load_expert_config()
    geo = gc.load_robot_geometry()
    can = scenes.OBJECT_SPECS["tomato_soup_can"]
    support = -0.38
    obj = np.array([0.45, 0.0, support + 0.5 * can["height_m"]])
    pitch = math.radians(60.0)
    rot = gc.quat_to_matrix(gc.quat_from_yaw_pitch(0.0, pitch))
    base = obj + np.array([0.0, 0.0, (0.7 - 0.5) * can["size_m"][2]])
    scene = gc.scene_geometry(obj, 0.0, can["size_m"], object_shape="cylinder", support_z=support)
    old_depth = gc.hold_depth(rot, base, obj, 0.0, can["size_m"], "cylinder")
    shift = gc.maximum_hold_shift(scene, rot, base, cfg, geo)
    target = base + rot[:, 0] * shift
    possible = gc.hold_depth(rot, target, obj, 0.0, can["size_m"], "cylinder")
    threshold = min(float(expert_cfg["early_close_min_thickness_m"]),
                    float(expert_cfg["early_close_depth_fraction"]) * possible)
    assert old_depth == pytest.approx(geo.tip_front_m, abs=1e-3)
    assert old_depth < threshold
    assert possible >= 0.025
    assert possible >= threshold
    assert shift >= 0.019


def test_cube_shift_is_capped_by_max_grasp_distance_minus_margin():
    cfg = gc.load_chooser_config()
    cube = scenes.OBJECT_SPECS["dex_cube"]
    support = -0.08
    obj = np.array([0.415, 0.0, support + 0.5 * cube["height_m"] + 0.001])
    scene = gc.scene_geometry(
        obj, 0.0, cube["size_m"], object_shape="box", support_z=support,
        obstacles=(gc.table_obstacle(0.38),),
    )
    vcfg = expert_mod.load_variant_config("pick_place", "default")["chooser"]
    capped = gc.generate_candidates(
        "pick_place", scene, vcfg, max_grasp_distance_m=0.02
    )
    margin = float(cfg["grasp"]["grasp_distance_margin_m"])
    shifts = []
    for cand in capped:
        base = obj.copy()
        base[2] += (cand.height_frac - 0.5) * float(cube["size_m"][2])
        shifts.append(float(np.dot(cand.grasp_pos - base, cand.approach_dir)))
    assert max(shifts) <= 0.02 - margin + 1e-9
    assert max(shifts) > 0.02 - margin - 5e-4
    uncapped = gc.generate_candidates("pick_place", scene, vcfg)
    shifts_u = []
    for cand in uncapped:
        base = obj.copy()
        base[2] += (cand.height_frac - 0.5) * float(cube["size_m"][2])
        shifts_u.append(float(np.dot(cand.grasp_pos - base, cand.approach_dir)))
    assert max(shifts_u) > 0.02 - margin + 1e-3


def test_possible_depth_follows_palm_front_and_support_surface():
    cfg = gc.load_chooser_config()
    geo = gc.load_robot_geometry()
    can = scenes.OBJECT_SPECS["tomato_soup_can"]
    floor = gc.scene_geometry(
        [0.45, 0.0, -0.3295], 0.0, can["size_m"], object_shape="cylinder", support_z=-0.38,
    )
    level = gc.quat_to_matrix(gc.quat_from_yaw_pitch(0.0, 0.0))
    base = np.array([0.45, 0.0, -0.3295])
    shift = gc.maximum_hold_shift(floor, level, base, cfg, geo)
    expected = geo.palm_offset_m - cfg["grasp"]["hold_clearance_m"] - 0.5 * can["size_m"][0]
    assert shift == pytest.approx(expected, abs=5e-4)
    possible = gc.hold_depth(level, base + level[:, 0] * shift, base, 0.0, can["size_m"], "cylinder")
    assert possible == pytest.approx(geo.tip_front_m + expected, abs=5e-4)
    threshold = min(cfg["grasp"].get("early_close_min_thickness_m", 0.04), 0.7 * possible)
    assert gc.hold_depth(level, base, base, 0.0, can["size_m"], "cylinder") < threshold
    assert gc.hold_depth(level, base + level[:, 0] * expected, base, 0.0, can["size_m"], "cylinder") >= threshold

    cube = scenes.OBJECT_SPECS["dex_cube"]
    table = gc.scene_geometry(
        [0.36, 0.08, -0.06], 0.0, cube["size_m"], object_shape="box", support_z=-0.08,
        obstacles=(gc.table_obstacle(0.38),),
    )
    topdown = gc.quat_to_matrix(gc.quat_from_yaw_pitch(0.0, math.radians(90.0)))
    cube_shift = gc.maximum_hold_shift(table, topdown, np.array([0.36, 0.08, -0.06]), cfg, geo)
    assert cube_shift > 0.0
    assert 0.008 < cube_shift < 0.011


def test_drawer_grasp_offset_keeps_fingertips_off_the_drawer_front_and_is_deep():
    from policy.manipulation.skills.articulated_open import success as art_success

    cfg = dd.load_variant_config("grip_test")
    expert = dd.DrawerScriptExpert(
        dd.sample_layout(40000), cfg,
        {"open_threshold": art_success.load_strict_success()["open_threshold"], "hold_time_s": 1.0},
    )
    script = cfg["script"]
    col = dd.load_config()["collision"]
    geo = gc.load_robot_geometry()
    offset = float(script["grasp_offset_in_handle_frame_m"][2])
    front_gap = float(col["cabinet_front_x_closed_m"]) - float(col["handle_x_closed_m"])
    assert front_gap - offset - geo.tip_front_m >= float(script["min_fingertip_to_front_m"])
    diag = expert.diagnostics()
    assert diag["hold_depth_possible_m"] == pytest.approx(geo.tip_front_m + min(
        front_gap - float(script["min_fingertip_to_front_m"]) - geo.tip_front_m,
        geo.palm_offset_m - float(script["hold_clearance_m"]) - float(col["handle_half_extent_x_m"]),
    ), abs=1e-9)
    target_depth = geo.tip_front_m + offset
    assert target_depth >= 0.7 * diag["hold_depth_possible_m"]
    assert set(diag) == {"hold_depth_m", "hold_depth_possible_m", "object_slip_m", "retries", "fail_reason"}
    assert dd.variant_unavailable("grip_test", None) == ""


def test_grip_test_maker_builds_a_standing_robot_expert_with_diagnostics():
    expert_cfg = expert_mod.load_expert_config()
    can = scenes.OBJECT_SPECS["tomato_soup_can"]
    expert = grip_test_mod.make_grip_test_expert(
        expert_cfg, None, seed=3, object_yaw=0.1, object_size=can["size_m"],
        object_shape=can["shape"], support_z=-0.38, nominal_height=0.38,
        skill="floor_pick", chooser_cfg=gc.load_chooser_config(),
        layout=scenes.sample_layout("floor_pick", 60005),
    )
    assert expert.good_zone is None
    assert expert.params["lift_height_m"] == expert_cfg["grip_test"]["lift_height_m"]
    diag = expert.diagnostics()
    assert set(diag) == {"hold_depth_m", "hold_depth_possible_m", "object_slip_m", "retries", "fail_reason"}
    assert all(diag[k] is None for k in ("hold_depth_m", "hold_depth_possible_m", "object_slip_m"))
    assert expert_cfg["grip_test"]["shake_time_s"] == 2.0


def test_drawer_grip_test_mode_stands_still_while_pulling():
    from policy.manipulation.skills.articulated_open import success as art_success

    cfg = dd.load_variant_config("grip_test")
    expert = dd.DrawerScriptExpert(
        dd.sample_layout(40000), cfg,
        {"open_threshold": art_success.load_strict_success()["open_threshold"], "hold_time_s": 1.0},
    )
    assert expert.grip_test is True
    handle = np.array([0.4435, 0.0, 0.7272 - 0.38])
    handle_quat = np.array([0.5, 0.5, 0.5, 0.5])
    state = {
        "ee_pos": np.array([0.30, 0.0, 0.34]),
        "ee_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "handle_pos": handle,
        "handle_quat": handle_quat,
        "handle_pos_world": handle + np.array([0.0, 0.0, 0.38]),
        "handle_quat_world": handle_quat,
        "drawer_joint_pos": 0.05,
        "drawer_joint_lower": 0.0,
        "drawer_joint_upper": 0.4,
    }
    expert.step(state)
    expert.phase = "pull"
    expert._pull_stage = "pull"
    expert._refresh_closed_handle_world(state)
    expert._creep_ref = expert._current_relative(state, np.asarray(state["ee_pos"], dtype=float))
    cmd = expert.step(state)
    assert cmd.phase == "pull" and np.allclose(cmd.base_lin_vel, 0.0)


def test_slip_measure_uses_measured_hand_pose_and_ignores_object_rotation():
    expert = expert_mod.ObjectLiftExpert(
        expert_mod.load_expert_config(), scenes_test_params(),
        seed=0, object_yaw=0.0, yaw_mode="radial", object_size=(0.068, 0.068, 0.101),
        object_shape="cylinder", support_z=-0.38,
    )
    yaw = math.radians(30.0)
    hand_quat = np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)])
    ee = np.array([0.4, 0.0, 0.0])
    rot = gc.quat_to_matrix(hand_quat)
    local = np.array([-0.02, 0.01, 0.0])
    obj = ee + rot @ local
    state = {"ee_pos": ee, "ee_quat": hand_quat, "object_pos": obj}
    assert np.allclose(expert._local_object(state, ee, obj), local, atol=1e-12)
    # A pure rotation of the object in the hand leaves the centre vector unchanged.
    state_rot = {**state, "object_quat_world": gc.quat_from_yaw_pitch(yaw, 0.12)}
    assert np.allclose(expert._local_object(state_rot, ee, obj), local, atol=1e-12)


def test_drawer_relative_uses_measured_hand_frame_not_heading_frame():
    from policy.manipulation.skills.articulated_open import success as art_success

    cfg = dd.load_variant_config("grip_test")
    expert = dd.DrawerScriptExpert(
        dd.sample_layout(40000), cfg,
        {"open_threshold": art_success.load_strict_success()["open_threshold"], "hold_time_s": 1.0},
    )
    rel_local = np.array([0.026, 0.02, -0.01])
    for yaw_deg in (0.0, 5.0, 30.0):
        q = np.array([0.0, 0.0, math.sin(math.radians(yaw_deg) / 2.0), math.cos(math.radians(yaw_deg) / 2.0)])
        ee = np.array([0.4, 0.0, 0.0])
        state = {"ee_pos": ee, "ee_quat": q, "handle_pos": ee + dd.quat_to_matrix(q) @ rel_local,
                 "handle_quat": np.array([0.5, 0.5, 0.5, 0.5])}
        assert np.allclose(expert._current_relative(state, ee), rel_local, atol=1e-12)
    q = np.array([0.0, 0.0, math.sin(math.radians(10.0) / 2.0), math.cos(math.radians(10.0) / 2.0)])
    ee = np.array([0.4, 0.0, 0.0])
    handle_pos = ee + dd.quat_to_matrix(q) @ np.array([0.026, 0.0, 0.0])
    state = {"ee_pos": ee, "ee_quat": q, "handle_pos": handle_pos,
             "handle_quat": np.array([0.5, 0.5, 0.5, 0.5])}
    expected = gc.hold_depth(
        dd.quat_to_matrix(q), ee, handle_pos, 0.0, np.zeros(3), "cylinder",
        gc.load_robot_geometry(),
        object_axis=dd.quat_to_matrix(np.array([0.5, 0.5, 0.5, 0.5]))[:, 0],
    )
    assert expert._measure_depth(state, ee) == pytest.approx(expected, abs=1e-12)


def test_squeeze_only_keeps_total_slip_since_hold_check():
    expert = expert_mod.ObjectLiftExpert(
        expert_mod.load_expert_config(), scenes_test_params(),
        seed=0, object_yaw=0.0, yaw_mode="radial", object_size=(0.068, 0.068, 0.101),
        object_shape="cylinder", support_z=-0.38,
    )
    ee = np.array([0.4, 0.0, 0.0])
    expert.phase = "move"
    expert.frozen_grasp = ee.copy()
    expert.creep_ref_local = np.zeros(3)
    expert.hold_check_ref_local = np.zeros(3)
    expert.creep_return_phase = "move"
    handle_quat = np.array([0.0, 0.0, 0.0, 1.0])
    base_cmd = expert_mod.ExpertCommand(ee.copy(), handle_quat, -1.0, "move")
    obj = ee + np.array([0.0, 0.006, 0.0])
    state = {"ee_pos": ee, "object_pos": obj, "finger_contact": np.array([True, True]),
             "ee_quat": handle_quat}
    cmd = expert._creep_command(state, ee, obj, base_cmd, handle_quat)
    assert cmd is not None and expert.phase == "creep_squeeze" and expert.creep_regrips == 1
    assert expert.object_slip_m == pytest.approx(0.006, abs=1e-9)
    expert.phase_steps = max(1, round(float(expert.cfg["creep_squeeze_s"]) / float(expert.cfg["control_dt_s"])))
    expert._step_hold_phases(state, ee, base_cmd, True, 0.0, obj, 0.0)
    assert expert.phase == "move"
    obj2 = ee + np.array([0.0, 0.008, 0.0])
    state2 = {**state, "object_pos": obj2}
    expert._creep_command(state2, ee, obj2, base_cmd, handle_quat)
    assert expert.object_slip_m == pytest.approx(0.008, abs=1e-9)


def scenes_test_params():
    from policy.manipulation.skills.floor_pick import success as floor_success

    return floor_success.load_strict_success()


def test_slip_ignores_both_fingers_sliding_sideways_together():
    rot, tcp = np.eye(3), np.zeros(3)
    before = gc.position_between_fingers(rot, tcp, [-0.024, 0.0, 0.0], [0.012, 0.012])
    shifted = gc.position_between_fingers(rot, tcp, [-0.024, 0.003, 0.0], [0.015, 0.009])
    slipped = gc.position_between_fingers(rot, tcp, [-0.020, 0.0, 0.0], [0.012, 0.012])
    assert np.linalg.norm(shifted - before) < 1e-9
    assert np.linalg.norm(slipped - before) == pytest.approx(0.004)


def test_counter_hand_lines_up_above_the_box_before_going_down():
    from policy.manipulation.skills.counter_pick import success as counter_success

    size = scenes.OBJECT_SPECS["sugar_box"]["size_m"]
    expert = expert_mod.ObjectLiftExpert(
        expert_mod.load_expert_config(), counter_success.load_strict_success(), skill="counter_pick",
        seed=0, object_yaw=math.pi / 2.0, object_size=size, object_shape="box", support_z=-0.18,
    )
    obj = np.array([0.40, 0.12, -0.18 + 0.5 * size[2]])
    top = obj[2] + 0.5 * size[2]
    state = {"ee_pos": np.array([0.32, 0.0, 0.40]), "ee_quat": np.array([0.0, 0.0, 0.0, 1.0]), "object_pos": obj}
    assert expert._choose(obj, state["ee_pos"]), expert.rejected_reasons
    beside, _ = expert._goal(state)
    assert beside[2] == pytest.approx(top + 0.05)
    state["ee_pos"] = np.array([beside[0], beside[1], 0.40])
    lined_up, _ = expert._goal(state)
    assert lined_up[2] < top
    assert np.allclose(lined_up[:2], beside[:2])


def test_steep_hand_above_the_rim_is_not_a_deep_hold():
    can = scenes.OBJECT_SPECS["tomato_soup_can"]
    rot = gc.quat_to_matrix(gc.quat_from_yaw_pitch(0.0, math.radians(80.0)))
    obj = np.zeros(3)
    above = obj + np.array([0.017, 0.0, 0.057])
    assert gc.hold_depth(rot, above, obj, 0.0, can["size_m"], "cylinder") < 0.7 * 0.0273
    tilted = gc.quat_to_matrix(gc.quat_from_yaw_pitch(0.0, math.radians(60.0)))
    deep = obj + np.array([0.0, 0.0, 0.02]) + 0.02 * tilted[:, 0]
    assert gc.hold_depth(tilted, deep, obj, 0.0, can["size_m"], "cylinder") > 0.7 * 0.0273
