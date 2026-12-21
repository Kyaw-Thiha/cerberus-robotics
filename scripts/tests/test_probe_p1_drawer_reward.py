"""CPU tests for scripts/probe_p1_drawer_reward.py pure pose/finger/criteria helpers."""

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


def test_probe_ee_pose_alignment_offset_and_rotation():
    mod = _mod()
    quat, r_handle = _handle_quat_xyzw()
    handle = np.array([0.5, 0.0, 0.5])
    pos, r_ee = mod.probe_ee_pose(handle, quat)
    np.testing.assert_allclose(pos, handle, atol=1e-9)
    np.testing.assert_allclose(r_ee[:, 2], -r_handle[:, 0], atol=1e-9)  # EE z = -handle_x
    np.testing.assert_allclose(r_ee[:, 0], -r_handle[:, 1], atol=1e-9)  # EE x = -handle_y (down)
    np.testing.assert_allclose(r_ee[:, 1], r_handle[:, 2], atol=1e-9)  # EE y = handle_z
    np.testing.assert_allclose(r_ee.T @ r_ee, np.eye(3), atol=1e-9)
    pos5, _ = mod.probe_ee_pose(handle, quat, offset_m=0.05)
    np.testing.assert_allclose(pos5 - handle, 0.05 * r_handle[:, 0], atol=1e-9)
    _, r_rot = mod.probe_ee_pose(handle, quat, rotate_about_approach_deg=90.0)
    np.testing.assert_allclose(r_rot[:, 2], r_ee[:, 2], atol=1e-9)
    np.testing.assert_allclose(r_rot[:, 0], r_ee[:, 1], atol=1e-9)
    # finger pads from ARX5 travel: left above handle, right below at the ideal grasp
    left, right = mod.finger_world_positions(handle, r_ee, 0.015, 0.015)
    assert left[2] > handle[2] > right[2]
    # 90 deg roll about the approach axis makes the finger-separation axis horizontal
    left_rot, right_rot = mod.finger_world_positions(handle, r_rot, 0.015, 0.015)
    assert left_rot[2] == pytest.approx(right_rot[2])


def test_evaluate_probe_criteria_pass_and_fail():
    mod = _mod()

    def _pose(weighted):
        return {k: {"raw": v, "weighted": v, "weight": 1.0} for k, v in weighted.items()}

    ideal = {
        "approach_ee_handle": 2.0, "align_ee_handle": 1.0, "approach_gripper_handle": 0.29,
        "align_grasp_around_handle": 0.125, "grasp_handle": 0.029,
        "open_drawer_bonus": 5.0, "multi_stage_open_drawer": 2.5,
    }
    rotated = {
        **ideal, "align_grasp_around_handle": 0.0,
        "approach_gripper_handle": 0.0, "align_ee_handle": 0.5,
    }
    results = {
        "ideal_grasp": _pose(ideal),
        "front_5cm": _pose({**ideal, "approach_ee_handle": 1.92, "align_ee_handle": 1.0, "align_grasp_around_handle": 0.125}),
        "away_10cm": _pose({**ideal, "approach_ee_handle": 1.96, "align_ee_handle": 1.0, "align_grasp_around_handle": 0.125}),
        "rotated_90deg": _pose(rotated),
    }
    # Make 5cm > 10cm: 5cm is closer so larger approach; 1.99 > 1.96
    results["front_5cm"]["approach_ee_handle"]["weighted"] = 1.99
    out = mod.evaluate_probe_criteria(results)
    assert out["passed"] is True and all(out["checks"].values())
    results["rotated_90deg"]["align_ee_handle"]["weighted"] = 1.0
    fail = mod.evaluate_probe_criteria(results)
    assert fail["checks"]["grasp_terms_lower_at_rotated_90deg"] is False
    assert fail["passed"] is False


def test_probe_ik_solves_aligned_handle_pose():
    mod = _mod()
    from policy.manipulation.go2_arx5_stack.place_margin import quat_from_matrix

    # handle_x=-x (out of cabinet toward the robot), handle_y=+z (vertical), handle_z=+y.
    r = np.column_stack([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    quat = quat_from_matrix(r)
    handle = np.array([0.27145884, 0.11684635, 0.22691523])
    pos, r_ee = mod.probe_ee_pose(handle, quat)
    q0 = np.array([0.9056, 1.1371, 0.0959, 1.0411, 0.9057, 1.57])
    q, info = mod.solve_probe_arm_q(
        pos, r_ee, base_pos_world=np.zeros(3), base_rot_world=np.eye(3), q0=q0
    )
    assert q.shape == (6,)
    assert info["converged"] and info["pos_err_m"] <= 5e-3, info
    assert np.isfinite(q).all()


def test_parser_and_preflight(tmp_path):
    mod = _mod()
    parser = mod.build_parser()
    out = tmp_path / "sub" / "probe.json"
    args = parser.parse_args(["--out", str(out)])
    mod.validate_args(args)
    mod.preflight_probe(args)
    assert out.parent.is_dir()
    with pytest.raises(ValueError, match="out"):
        mod.validate_args(parser.parse_args(["--out", " "]))
    text = Path(mod.__file__).read_text(encoding="utf-8")
    assert "USTESTED" not in text
    assert mod.STATUS_LABEL == "UNTESTED_IN_SIMULATOR"
