"""CPU tests for scripts/probe_p1_drawer_reward.py (geometry, reachable IK selection, criteria)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest


def _mod():
    scripts_dir = str(Path(__file__).resolve().parents[1])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("probe_p1_drawer_reward")


def _handle_quat_xyzw():
    # handle_x=(0,1,0), handle_y=(0,0,1), handle_z=(1,0,0)
    r = np.column_stack([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    from policy.manipulation.go2_arx5_stack.place_margin import quat_from_matrix

    return quat_from_matrix(r), r


def _pose_meta_all_reached(**overrides):
    names = ("ideal_grasp", "ideal_grasp_closed", "front_5cm", "away_10cm", "rotated_90deg", "grasp_offset_2cm", "grasp_offset_1cm", "grasp_offset_0cm")
    meta = {n: {"reached": True, "status": "REACHED"} for n in names}
    meta["reset"] = {"reached": False, "status": "REFERENCE"}
    for k, v in overrides.items():
        meta[k] = v
    return meta


def test_probe_ee_pose_alignment_offset_and_rotation():
    mod = _mod()
    quat, r_handle = _handle_quat_xyzw()
    handle = np.array([0.5, 0.0, 0.5])
    pos, r_ee = mod.probe_ee_pose(handle, quat)
    np.testing.assert_allclose(pos, handle, atol=1e-9)
    np.testing.assert_allclose(r_ee[:, 2], -r_handle[:, 0], atol=1e-9)
    np.testing.assert_allclose(r_ee[:, 0], -r_handle[:, 1], atol=1e-9)
    np.testing.assert_allclose(r_ee[:, 1], r_handle[:, 2], atol=1e-9)
    np.testing.assert_allclose(r_ee.T @ r_ee, np.eye(3), atol=1e-9)
    pos5, _ = mod.probe_ee_pose(handle, quat, offset_m=0.05)
    np.testing.assert_allclose(pos5 - handle, 0.05 * r_handle[:, 0], atol=1e-9)
    _, r_rot = mod.probe_ee_pose(handle, quat, rotate_about_approach_deg=90.0)
    np.testing.assert_allclose(r_rot[:, 2], r_ee[:, 2], atol=1e-9)
    np.testing.assert_allclose(r_rot[:, 0], r_ee[:, 1], atol=1e-9)
    left, right = mod.finger_world_positions(handle, r_ee, 0.015, 0.015)
    assert left[2] > handle[2] > right[2]
    left_rot, right_rot = mod.finger_world_positions(handle, r_rot, 0.015, 0.015)
    assert left_rot[2] == pytest.approx(right_rot[2])


def test_orientation_candidates_include_lab_exact_and_approach_variants():
    mod = _mod()
    quat, _ = _handle_quat_xyzw()
    cands = mod.orientation_candidates(quat)
    names = [c["name"] for c in cands]
    assert names[0] == "lab_required_pitch+0_roll+0"
    assert cands[0]["lab_exact"] is True and cands[0]["alignment_score"] == pytest.approx(1.0)
    assert any("drawer_axis" in n for n in names)
    assert any("opposite_drawer_axis" in n for n in names)
    assert any("above" in n for n in names) and any("below" in n for n in names)
    rolls = {c["roll_deg"] for c in cands}
    assert {0.0, 90.0, -90.0, 330.0}.issubset(rolls)
    pitches = {c["pitch_deg"] for c in cands if "drawer_axis" in c["label"]}
    assert pitches == {-30.0, 0.0, 30.0}
    # sorted with vertical-straddle candidates first, then descending Lab alignment score
    keys = [(bool(c["straddles_vertically"]), float(c["alignment_score"])) for c in cands]
    assert keys == sorted(keys, reverse=True)
    assert all(c["straddles_vertically"] == bool(c["r_ee_world"][2, 0] < -1e-9) for c in cands)
    # every candidate is a proper rotation
    for c in cands:
        r = c["r_ee_world"]
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-9)
        assert np.linalg.det(r) == pytest.approx(1.0)


def test_load_reachable_pose_set_missing_and_present(tmp_path):
    mod = _mod()
    missing = mod.load_reachable_pose_set(tmp_path / "nope")
    assert missing["available"] is False and "not found" in missing["error"]
    assert mod.nearest_reachable_seeds(missing, [0.4, 0.0, 0.3]) == []

    out_dir = tmp_path / "reach"
    out_dir.mkdir()
    poses = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.2, 0.2, 0.3, 0.4, 0.5, 0.6]])
    positions = np.array([[0.40, 0.0, 0.30], [0.10, 0.0, 0.10]])
    np.savez(out_dir / "reachable_pose_set.npz", poses=poses, ee_positions=positions)
    loaded = mod.load_reachable_pose_set(out_dir)
    assert loaded["available"] is True
    seeds = mod.nearest_reachable_seeds(loaded, [0.40, 0.0, 0.30], count=2)
    assert seeds[0]["source"].startswith("reachable_pose_set[")
    assert seeds[0]["position_fit_m"] == pytest.approx(0.0)
    assert np.allclose(seeds[0]["q"], poses[0])


def test_position_first_selects_highest_alignment_reachable_candidate(monkeypatch):
    mod = _mod()
    from policy.manipulation.go2_arx5_stack.place_margin import (
        load_chain,
        quat_from_matrix,
    )

    kin = load_chain()
    quat, _ = _handle_quat_xyzw()
    handle = np.array([0.4435, 0.0, 0.7272])
    base = np.array([0.0, 0.0, 0.405])
    orients = mod.orientation_candidates(quat)
    exact = orients[0]
    r_map = mod._quat_mat((-0.5, 0.5, -0.5, 0.5))
    exact_quat = quat_from_matrix(exact["r_ee_world"] @ r_map.T)
    q_now = np.array([0.1, 1.2, 0.9, 0.4, 0.2, 0.1])
    calls = {"position": 0, "exact": 0, "other": 0}

    def fake_solver(kin_arg, pos_local, quat_des, q0, iterations):
        if quat_des is None:
            calls["position"] += 1
            # nearest reachable seed has q[0]==0.9 -> best position solution
            err = 0.001 if q0[0] == 0.9 else 0.02
            return np.asarray(q0), {"converged": False, "pos_err_m": err, "iterations": 1}
        if np.allclose(quat_des, exact_quat, atol=1e-5):
            calls["exact"] += 1
            return np.zeros(6), {"converged": False, "pos_err_m": 0.08, "rot_err_rad": 0.5, "iterations": 1}
        calls["other"] += 1
        return np.asarray(q0), {"converged": True, "pos_err_m": 0.0, "rot_err_rad": 0.0, "iterations": 1}

    # Patch solve_ik used inside both functions.
    monkeypatch.setattr(
        "policy.manipulation.go2_arx5_stack.place_margin.solve_ik", fake_solver
    )
    # solve_position_first_pose imports solve_ik at call time from module; monkeypatch works.
    pose_set = {
        "available": True,
        "path": "mem",
        "poses": np.vstack([np.array([0.9, 0.2, 0.3, 0.4, 0.5, 0.6]), np.zeros((1, 6))]),
        "ee_positions": mod.pose_to_local(handle, base, np.eye(3))[None, :],
    }
    res = mod.solve_position_first_pose(
        handle,
        orients,
        base_pos_world=base,
        base_rot_world=np.eye(3),
        q_now=q_now,
        pose_set=pose_set,
        kin=kin,
        position_iterations=1,
        pose_iterations=1,
    )
    assert calls["exact"] >= 1 and calls["other"] >= 1
    assert res["accepted"] is True
    assert res["lab_exact"] is False
    assert res["lab_exact_reachable"] is False
    assert res["orientation_name"] == orients[1]["name"]
    assert res["alignment_score"] == pytest.approx(orients[1]["alignment_score"])
    assert res["position_only_min_distance_m"] == pytest.approx(0.001)
    assert any("reachable" in s for s in [res["warm_source"]] + [res["position_only_best"]["source"]])
    assert res["reachable_pose_set"]["available"] is True


def test_position_first_reports_unreachable_distance_and_saturated_joints(monkeypatch):
    mod = _mod()
    from policy.manipulation.go2_arx5_stack.place_margin import load_chain

    kin = load_chain()
    quat, _ = _handle_quat_xyzw()
    handle = np.array([1.2, 0.0, 1.0])  # far beyond ARX5 reach
    base = np.array([0.0, 0.0, 0.405])
    q_sat = np.array([0.0, 2.5, 2.7, 0.0, 0.0, 1.57])
    q_edge = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.57])

    def fake_solver(kin_arg, pos_local, quat_des, q0, iterations):
        if quat_des is None:
            return q_sat, {"converged": False, "pos_err_m": 0.35, "iterations": 1}
        return q_edge, {"converged": False, "pos_err_m": 0.40, "rot_err_rad": 1.0, "iterations": 1}

    res = mod.solve_position_first_pose(
        handle,
        mod.orientation_candidates(quat),
        base_pos_world=base,
        base_rot_world=np.eye(3),
        q_now=np.zeros(6),
        pose_set=None,
        kin=kin,
        position_iterations=1,
        pose_iterations=1,
        solve_func=fake_solver,
    )
    assert res["accepted"] is False and res["reachable_any_orientation"] is False
    assert res["position_only_min_distance_m"] == pytest.approx(0.35)
    assert "position-only min distance" in res["unreachable_reason"]
    assert "joint6" in res["saturated_joints"]["names"]
    assert res["saturated_joints"]["at_upper"][0]["joint"] == "joint6"
    assert "joint2" in res["saturated_joints"]["names"]
    assert res["position_only_best"]["saturated_joints"]["names"]


def test_real_ik_converges_for_synthetic_reachable_handle_pose():
    mod = _mod()
    from policy.manipulation.go2_arx5_stack.place_margin import (
        load_chain,
        matrix_from_quat,
        quat_from_matrix,
    )
    from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW

    kin = load_chain()
    q_known = np.array([0.2, 1.4, 0.8, 0.5, 0.4, 0.2])
    pos_local, qtcp = kin.fk(q_known)
    r_ee = matrix_from_quat(qtcp) @ mod._quat_mat(EE_FRAME_ROT_XYZW)
    h = np.column_stack([-r_ee[:, 2], -r_ee[:, 0], r_ee[:, 1]])
    handle_quat = quat_from_matrix(h)
    pos_world = pos_local + np.array([0.0, 0.0, 0.405])
    res = mod.solve_position_first_pose(
        pos_world,
        mod.orientation_candidates(handle_quat),
        base_pos_world=np.array([0.0, 0.0, 0.405]),
        base_rot_world=np.eye(3),
        q_now=q_known,
        pose_set=None,
        kin=kin,
        position_iterations=40,
        pose_iterations=60,
    )
    assert res["accepted"] is True and res["lab_exact_reachable"] is True
    assert res["pos_err_m"] <= mod.IK_POS_TOL_M and res["rot_err_rad"] <= mod.IK_ROT_TOL_RAD
    assert res["orientation_name"] == "lab_required_pitch+0_roll+0"


def test_solve_probe_targets_offsets_along_best_pose(monkeypatch):
    mod = _mod()
    from policy.manipulation.go2_arx5_stack.place_margin import load_chain

    kin = load_chain()
    quat, _ = _handle_quat_xyzw()
    handle = np.array([0.4435, 0.0, 0.7272])
    base = np.array([0.0, 0.0, 0.405])

    def fake_solver(kin_arg, pos_local, quat_des, q0, iterations):
        if quat_des is None:
            return np.zeros(6), {"converged": True, "pos_err_m": 0.0, "iterations": 1}
        return np.asarray(q0), {"converged": True, "pos_err_m": 0.0, "rot_err_rad": 0.0, "iterations": 1}

    targets = mod.solve_probe_targets(
        handle_pos=handle,
        handle_quat=quat,
        base_pos=base,
        base_rot=np.eye(3),
        q_now=np.zeros(6),
        pose_set=None,
        kin=kin,
        position_iterations=1,
        pose_iterations=1,
        solve_func=fake_solver,
    )
    assert set(targets) == {
        "ideal_grasp", "ideal_grasp_closed", "front_5cm", "away_10cm", "rotated_90deg",
        "grasp_offset_2cm", "grasp_offset_1cm", "grasp_offset_0cm",
    }
    best = targets["ideal_grasp"]
    back = -mod._normalize(best["r_ee_world"][:, 2])
    np.testing.assert_allclose(targets["front_5cm"]["target_pos_world"] - handle, 0.05 * back, atol=1e-9)
    np.testing.assert_allclose(targets["away_10cm"]["target_pos_world"] - handle, 0.10 * back, atol=1e-9)
    np.testing.assert_allclose(targets["grasp_offset_2cm"]["target_pos_world"] - handle, 0.02 * back, atol=1e-9)
    np.testing.assert_allclose(targets["grasp_offset_1cm"]["target_pos_world"] - handle, 0.01 * back, atol=1e-9)
    np.testing.assert_allclose(targets["grasp_offset_0cm"]["target_pos_world"], handle, atol=1e-9)
    rot = targets["rotated_90deg"]
    assert rot["orientation_name"].endswith("_rotated_90deg")
    assert abs(mod.rotation_error_rad(rot["r_ee_world"], best["r_ee_world"]) - np.pi / 2) < 1e-6


def test_evaluate_probe_criteria_requires_reached_and_ignores_velocity_terms():
    mod = _mod()

    def _pose(weighted):
        return {k: {"raw": v, "weighted": v, "weight": 1.0} for k, v in weighted.items()}

    ideal_open = {
        "approach_ee_handle": 2.0, "align_ee_handle": 0.1875, "approach_gripper_handle": 0.0589,
        "align_grasp_around_handle": 0.125, "grasp_handle": 0.0,
        "open_drawer_bonus": 0.0, "multi_stage_open_drawer": 0.0,
        "joint_vel": -350.0, "joint_vel_limits": -427.0,
    }
    ideal_closed = {
        **ideal_open, "approach_gripper_handle": 0.0, "align_grasp_around_handle": 0.0,
        "grasp_handle": 0.044,
    }
    rotated = {
        **ideal_open, "align_grasp_around_handle": 0.0,
        "approach_gripper_handle": 0.0, "align_ee_handle": -0.0625,
    }
    results = {
        "ideal_grasp": _pose(ideal_open),
        "ideal_grasp_closed": _pose(ideal_closed),
        "front_5cm": _pose({**ideal_open, "approach_ee_handle": 1.99, "align_ee_handle": 0.1875, "align_grasp_around_handle": 0.125}),
        "away_10cm": _pose({**ideal_open, "approach_ee_handle": 1.96, "align_ee_handle": 0.1875, "align_grasp_around_handle": 0.125}),
        "rotated_90deg": _pose(rotated),
        "grasp_offset_2cm": _pose({**ideal_open, "approach_ee_handle": 1.5}),
        "grasp_offset_1cm": _pose({**ideal_open, "approach_ee_handle": 1.9}),
        "grasp_offset_0cm": _pose({**ideal_open, "approach_ee_handle": 2.0}),
    }
    metric = _pose_meta_all_reached()
    out = mod.evaluate_probe_criteria(results, metric)
    assert out["passed"] is True and all(out["checks"].values())
    assert out["velocity_terms_excluded_from_criteria"] == ["joint_vel", "joint_vel_limits"]
    assert out["drawer_state_terms_expected_zero_at_closed_drawer"] == [
        "open_drawer_bonus", "multi_stage_open_drawer"
    ]

    # NOT_REACHED ideal fails even if reward numbers look good.
    not_reached = _pose_meta_all_reached(ideal_grasp={"reached": False, "status": "NOT_REACHED"})
    failed = mod.evaluate_probe_criteria(results, not_reached)
    assert failed["passed"] is False
    assert failed["checks"]["ideal_pose_reached_within_3cm"] is False
    assert failed["checks"]["all_grasp_and_approach_terms_gt0_at_ideal_open"] is False

    # Closed variant missing grasp_handle positive fails.
    no_closed = _pose_meta_all_reached(ideal_grasp_closed={"reached": False, "status": "NOT_REACHED"})
    assert mod.evaluate_probe_criteria(results, no_closed)["checks"]["grasp_handle_fires_at_ideal_closed"] is False

    # Velocity penalties do not change pass/fail.
    velocity_only = {k: dict(v) for k, v in results.items()}
    for pose in velocity_only.values():
        for term in ("joint_vel", "joint_vel_limits"):
            if term in pose:
                pose[term] = {"raw": 1e6, "weighted": -1e6, "weight": 1.0}
    assert mod.evaluate_probe_criteria(velocity_only, metric)["passed"] is True


def test_arm_base_world_uses_root_frame_not_double_counted_mount():
    mod = _mod()
    root = np.array([0.0, 0.0, 0.335])
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    pos, rot = mod.arm_base_world(root, quat)
    # load_chain already includes arm_mount_joint (+0.07 z); the solver frame is the Go2 root.
    np.testing.assert_allclose(pos, root)
    np.testing.assert_allclose(rot, np.eye(3))


def test_real_geometry_reachable_vertical_straddle_configuration():
    mod = _mod()
    from policy.manipulation.go2_arx5_stack.place_margin import load_chain

    kin = load_chain()
    root = np.array([0.0, 0.0, 0.335])
    handle_world = np.array([0.4435, 0.0, 0.7272])
    handle_quat = np.array([0.5, 0.5, 0.5, 0.5])
    res = mod.solve_position_first_pose(
        handle_world,
        mod.orientation_candidates(handle_quat),
        base_pos_world=root,
        base_rot_world=np.eye(3),
        q_now=np.zeros(6),
        pose_set=None,
        kin=kin,
        position_iterations=80,
        pose_iterations=120,
        max_extra_candidates_after_accept=12,
    )
    assert res["accepted"] is True
    assert res["straddles_vertically"] is True
    assert res["orientation_name"].startswith("opposite_drawer_axis_pitch+0_roll+")
    assert res["soft_margin_rad"] > 0.0
    tcp_world = kin.fk(res["q"])[0] + root
    assert np.linalg.norm(tcp_world - handle_world) <= mod.IK_POS_TOL_M
    r_ee = res["r_ee_world"]
    left = tcp_world - mod.GRIPPER_OPEN_PROBE_Q * r_ee[:, 0]
    right = tcp_world + mod.GRIPPER_OPEN_PROBE_Q * r_ee[:, 0]
    assert left[2] > handle_world[2] > right[2]

def test_parser_preflight_and_stateless_headers(tmp_path):
    mod = _mod()
    parser = mod.build_parser()
    out = tmp_path / "sub" / "probe.json"
    args = parser.parse_args(["--out", str(out)])
    mod.validate_args(args)
    mod.preflight_probe(args)
    assert out.parent.is_dir()
    assert args.reachable_pose_set.endswith("reachable_pose_set")
    with pytest.raises(ValueError, match="out"):
        mod.validate_args(parser.parse_args(["--out", " "]))
    assert mod.STATUS_LABEL == "UNTESTED_IN_SIMULATOR"
    assert mod.REACH_DISTANCE_LIMIT_M == 0.03
