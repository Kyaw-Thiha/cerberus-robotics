"""CPU tests for the drawer teacher-path recorder and LiDAR box check helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from policy.manipulation.skills.articulated_open import drawer_demo as dd
from policy.manipulation.skills.articulated_open import drawer_lidar_check as lc
from policy.manipulation.skills.articulated_open import drawer_teacher_path as tp

REPO = Path(__file__).resolve().parents[5]


def test_teacher_output_is_reported_with_file_and_line_and_recorded_relative_to_handle():
    assert tp.TEACHER_OUTPUT["dim"] == 10
    assert tp.TEACHER_OUTPUT["hand_poses"] is False
    fields = " ".join(tp.TEACHER_OUTPUT["fields"])
    assert "joint1..joint6" in fields and "absolute targets" in fields
    src = tp.TEACHER_OUTPUT["source"]
    act_file, act_lines = src["action_split"].split(":")
    cfg_file, cfg_lines = src["action_cfg"].split(":")
    assert Path(act_file).is_file() and Path(cfg_file).is_file()
    act_text = (REPO / act_file).read_text(encoding="utf-8").splitlines()
    lo, hi = (int(v) for v in act_lines.split("-"))
    assert "split_teacher_action" in "\n".join(act_text[lo - 1:hi]) or "actions[:, :ARM_GRIPPER_ACTION_DIM]" in "\n".join(act_text[lo - 1:hi])
    cfg_text = (REPO / cfg_file).read_text(encoding="utf-8").splitlines()
    lo, hi = (int(v) for v in cfg_lines.split("-"))
    block = "\n".join(cfg_text[lo - 1:hi])
    assert "JointPositionActionCfg" in block and "BinaryJointPositionActionCfg" in block


def test_hand_path_relative_to_handle_is_frame_invariant_and_round_trips(tmp_path):
    handle_pos = np.array([0.44, 0.0, 0.73])
    handle_quat = np.array([0.5, 0.5, 0.5, 0.5])
    hand_pos = handle_pos + np.array([[0.0, 0.0, 0.0], [-0.03, 0.0, 0.0], [-0.06, 0.0, 0.0]])
    hand_quat = np.tile(handle_quat, (3, 1))
    rel = tp.hand_path_in_handle_frame(hand_pos, hand_quat, handle_pos, handle_quat)
    assert rel["hand_pos_in_handle"].shape == (3, 3)
    assert rel["hand_quat_in_handle"].shape == (3, 4)
    # Apply a rigid transform to both sides: relative path must be unchanged.
    yaw = math.radians(35.0)
    qy = dd.quat_from_yaw(yaw)
    ry = dd.quat_to_matrix(qy)
    shift = np.array([1.2, -0.4, 0.3])
    path = tp.save_hand_path(
        tmp_path / "path.npz",
        hand_pos @ ry.T + shift,
        np.stack([dd.quat_mul(qy, q) for q in hand_quat]),
        [-1.0, -1.0, 1.0],
        ry @ handle_pos + shift,
        dd.quat_mul(qy, handle_quat),
        0.02,
        meta={"checkpoint": "x.pt", "success": True},
    )
    loaded = dd._load_teacher_path(path)
    np.testing.assert_allclose(loaded["hand_pos_in_handle"], rel["hand_pos_in_handle"], atol=1e-9)
    np.testing.assert_allclose(loaded["hand_quat_in_handle"], rel["hand_quat_in_handle"], atol=1e-9)
    assert loaded["control_dt_s"] == pytest.approx(0.02)
    np.testing.assert_allclose(loaded["gripper"], [-1.0, -1.0, 1.0])


def test_teacher_path_dry_run_plan_and_cli(monkeypatch, tmp_path):
    out = tmp_path / "teacher_hand_path.npz"
    args = SimpleNamespace(
        checkpoint="model_98.pt", out=str(out), steps=600, seed=42, device="cuda:0", dry_run=True
    )
    plan = tp.build_plan(args)
    assert plan["status"] == "DRY_RUN" and plan["teacher_output"]["dim"] == 10
    assert plan["out"] == str(out)


def test_lidar_check_pure_helpers():
    a = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [np.inf, 0.0, 0.0]])
    b = np.array([[1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    assert lc.max_abs_diff(np.array([1.0, 2.0]), np.array([1.0, 2.5])) == pytest.approx(0.5)
    moved = lc.changed_hits(a, b, min_delta_m=0.01)
    assert moved["n_valid"] == 3
    assert moved["n_changed"] == 2  # one moved hit and one new finite hit
    assert moved["fraction"] == pytest.approx(2.0 / 3.0)
    assert moved["max_shift_m"] == pytest.approx(0.5)
    hscan = lc.summarize_height_scan(
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.7], [0.2, 0.0, 0.01], [np.nan, 0.0, 0.0]]), 0.0
    )
    assert hscan["n_cells"] == 4 and hscan["n_finite"] == 3
    assert hscan["n_above_ground"] == 1
    assert hscan["max_height_m"] == pytest.approx(0.7)
    phase = lc.summarize_phase([False, True, False, False], [0.0, 50.0, 2.0, 4.0])
    assert phase["n_steps"] == 4 and phase["falls"] == 1
    assert phase["fall_rate"] == pytest.approx(0.25)
    assert phase["max_tilt_deg"] == pytest.approx(50.0)
    assert phase["mean_tilt_deg"] == pytest.approx(14.0)


def test_lidar_check_config_and_dry_run(capsys):
    cfg = dd.load_config()
    assert cfg["lidar"]["mode_env_var"] == "CERBERUS_DRAWER_LIDAR"
    assert cfg["lidar"]["default_mode"] == "multi_mesh"
    args = SimpleNamespace(
        body="go2_arx5_joint_body_v4", checkpoint="", out="/tmp/x.json", rate_envs=4,
        rate_steps=50, seed=42, device="cuda:0", dry_run=True, enable_cameras=True,
    )
    plan = lc.build_plan(args)
    assert plan["status"] == "DRY_RUN"
    assert plan["lidar_target_list"]["static"][0] == "/World/ground"
    assert plan["lidar_target_list"]["tracked"] == [
        "{ENV_REGEX_NS}/Cabinet/drawer_top", "{ENV_REGEX_NS}/Cabinet/drawer_handle_top",
    ]
    rc = lc.main(["--dry-run", "--out", "/tmp/x.json"])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["schema"] == "cerberus.articulated_open.drawer_lidar_check/1"


def test_lidar_decision_switches_to_ground_only_on_bad_sensor():
    good_cmp = {"max_hit_diff_m": 0.001, "max_depth_diff": 0.002}
    good_cab = {"n_rays": 891, "rays_hitting_cabinet": 850}
    good_move = {"n_changed": 12}
    limits = dd.load_config()["lidar"]["body_check"]
    phase = {"falls": 0, "max_base_drift_m": 0.01, "height_error_m": 0.02, "mean_height_m": 0.38}
    good_bodies = {
        body: {
            "multi_mesh": {"stand": dict(phase), "crouch": dict(phase)},
            "ground_only": {"stand": dict(phase), "crouch": dict(phase)},
        }
        for body in ("go2_arx5_joint_body_v5", "go2_arx5_separate_body_practice")
    }
    base = dict(
        comparison=good_cmp, cabinet_hits=good_cab, drawer_open_hits=good_move,
        body_checks=good_bodies, limits=limits,
        fallback_used=False, fallback_reason="", mode_requested="multi_mesh", mode_current="multi_mesh",
    )
    ok = lc.lidar_decision(**base)
    assert ok["lidar_mode"] == "multi_mesh" and ok["use_ground_only"] is False
    assert ok["checks"]["cabinet_rays_ok"] is True and ok["checks"]["both_bodies_ok"] is True
    bad_body = {
        body: {
            "multi_mesh": {"stand": {**phase, "falls": 1}, "crouch": dict(phase)},
            "ground_only": {"stand": dict(phase), "crouch": dict(phase)},
        }
        for body in good_bodies
    }
    drift_body = {
        body: {
            "multi_mesh": {"stand": {**phase, "max_base_drift_m": 0.20}, "crouch": dict(phase)},
            "ground_only": {"stand": dict(phase), "crouch": dict(phase)},
        }
        for body in good_bodies
    }
    for kwargs in (
        {"cabinet_hits": {"n_rays": 891, "rays_hitting_cabinet": 599}},
        {"cabinet_hits": {"n_rays": 890, "rays_hitting_cabinet": 850}},
        {"drawer_open_hits": {"n_changed": 0}},
        {"body_checks": bad_body},
        {"body_checks": drift_body},
        {"body_checks": None},
        {"fallback_used": True, "fallback_reason": "build failed", "mode_current": "ground_only"},
    ):
        args = dict(base)
        args.update(kwargs)
        out = lc.lidar_decision(**args)
        assert out["lidar_mode"] == "ground_only" and out["use_ground_only"] is True, kwargs
        assert out["reasons"], kwargs
    cmp_bad = lc.lidar_decision(**{**base, "comparison": {**good_cmp, "max_hit_diff_m": 0.05}})
    assert cmp_bad["lidar_mode"] == "ground_only" and cmp_bad["checks"]["comparison_ok"] is False
    req = lc.lidar_decision(**{**base, "mode_requested": "ground_only"})
    assert req["use_ground_only"] is True and "requested" in " ".join(req["reasons"])


def test_target_mesh_poses_reads_first_env_slots_and_skips_dummy_meshes():
    sensor = SimpleNamespace(
        _raycast_targets_cfg=[
            SimpleNamespace(prim_expr="/World/ground"),
            SimpleNamespace(prim_expr="/World/envs/env_.*/Cabinet/sektion"),
        ],
        _num_meshes_per_env={"/World/ground": 1, "/World/envs/env_.*/Cabinet/sektion": 2},
        _mesh_positions_w=np.array([[0.0, 0.0, 0.0, 0.8, 0.0, 0.4, 1.0e9, 1.0e9, 1.0e9]]),
        _mesh_orientations_w=np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]),
    )
    poses = lc.target_mesh_poses(sensor)
    assert poses["/World/ground"] == [
        {"position_m": [0.0, 0.0, 0.0], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]}
    ]
    assert len(poses["/World/envs/env_.*/Cabinet/sektion"]) == 1
    assert poses["/World/envs/env_.*/Cabinet/sektion"][0]["position_m"] == [0.8, 0.0, 0.4]
    assert lc.target_mesh_poses(SimpleNamespace()) == {}


def test_body_phase_summary_and_pose_delta():
    roots = np.array([
        [[0.0, 0.0, 0.38], [1.0, 0.0, 0.38]],
        [[0.03, 0.04, 0.36], [1.01, 0.0, 0.39]],
    ])
    summary = lc.summarize_body_phase(roots, [False, False, True, False], [1.0, 2.0, 3.0, 4.0], 0.38)
    assert summary["falls"] == 1
    assert summary["max_base_drift_m"] == pytest.approx(0.05)
    assert summary["height_error_m"] == pytest.approx(0.02)
    assert summary["mean_height_m"] == pytest.approx((0.38 + 0.38 + 0.36 + 0.39) / 4.0)
    delta = lc.pose_delta(
        {"position_m": [0.0, 0.0, 0.0], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]},
        {"position_m": [0.03, 0.04, 0.0], "orientation_xyzw": [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]},
    )
    assert delta["translation_m"] == pytest.approx(0.05)
    assert delta["rotation_deg"] == pytest.approx(90.0)


def test_teacher_recorder_converts_ee_frame_quaternions_to_eef_link():
    q_ee = np.array([0.5, 0.5, 0.5, 0.5])
    q_eef = dd.ee_frame_to_eef_link_quat(q_ee)
    np.testing.assert_allclose(dd.quat_mul(q_eef, dd.EE_FRAME_ROT_XYZW), q_ee, atol=1e-9)
    src = Path(tp.__file__).read_text(encoding="utf-8")
    assert "ee_frame_to_eef_link_quat" in src
    assert "target_quat_w" in src
