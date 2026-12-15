"""Pure-numpy tests for ARX5 forward kinematics and geometric Jacobian."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "arm_kinematics.py"
_spec = importlib.util.spec_from_file_location("_arm_kinematics_under_test", _PATH)
kin = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = kin
_spec.loader.exec_module(kin)


def _T(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = kin.rpy_to_matrix(*rpy)
    t[:3, 3] = xyz
    return t


def _R(axis, angle):
    t = np.eye(4)
    t[:3, :3] = kin.axis_angle_matrix(np.asarray(axis, dtype=float), angle)
    return t


def test_fk_zero_pose_matches_hand_computation():
    """Direct hand chain multiply with the fused URDF numbers, independent of forward_kinematics."""
    t = np.eye(4)
    # arm_mount_joint (base -> base_link) at spec GO2_ARX5_MOUNT_XYZ
    t = t @ _T((0.0, 0.0, 0.07), (0.0, 0.0, 0.0))
    # joint1 base_link -> link1
    t = t @ _T((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0)) @ _R((0.0, 0.0, 1.0), 0.0)
    # joint2 link1 -> link2
    t = t @ _T((0.02, 0.0, 0.04), (0.0, 0.0, 0.0)) @ _R((0.0, 1.0, 0.0), 0.0)
    # joint3 link2 -> link3 (origin rpy 3.1416 about x)
    t = t @ _T((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0)) @ _R((0.0, 1.0, 0.0), 0.0)
    # joint4 link3 -> link4
    t = t @ _T((0.245, 0.0, -0.056), (0.0, 0.0, 0.0)) @ _R((0.0, 1.0, 0.0), 0.0)
    # joint5 link4 -> link5
    t = t @ _T((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0)) @ _R((0.0, 0.0, 1.0), 0.0)
    # joint6 link5 -> link6 (origin rpy -3.1416 about x)
    t = t @ _T((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0)) @ _R((1.0, 0.0, 0.0), 0.0)
    # tcp_fixed_joint link6 -> eef_link at spec GO2_ARX5_TCP_OFFSET_XYZ
    t = t @ _T((0.1502, 0.0, 0.0), (0.0, 0.0, 0.0))
    expected_pos = t[:3, 3]
    expected_rot = t[:3, :3]

    q_zero = {name: 0.0 for name in kin.JOINT_NAMES}
    pos, rot = kin.forward_kinematics(q_zero)
    np.testing.assert_allclose(pos, expected_pos, atol=1e-12)
    np.testing.assert_allclose(rot, expected_rot, atol=1e-12)
    # approximate closed-form sanity of the same chain (mount adds 0.07 z)
    np.testing.assert_allclose(pos, np.array([0.2479, -0.00050041, 0.2265]), atol=2e-5)

    pos_arm, _ = kin.forward_kinematics(q_zero, frame=kin.FRAME_ARM_BASE)
    np.testing.assert_allclose(pos_arm, expected_pos - np.array([0.0, 0.0, 0.07]), atol=1e-12)


def test_fk_accepts_name_mapping_and_sequence_equally():
    q_vec = kin.sampled_q_for_tests(3)
    q_map = {name: float(v) for name, v in zip(kin.JOINT_NAMES, q_vec, strict=True)}
    pos_vec, rot_vec = kin.forward_kinematics(q_vec)
    pos_map, rot_map = kin.forward_kinematics(dict(reversed(list(q_map.items()))))
    np.testing.assert_allclose(pos_vec, pos_map, atol=1e-14)
    np.testing.assert_allclose(rot_vec, rot_map, atol=1e-14)


def test_fk_rejects_missing_or_unknown_joint_names():
    q_map = {name: 0.0 for name in kin.JOINT_NAMES}
    q_map.pop("joint6")
    with pytest.raises(ValueError, match="missing"):
        kin.forward_kinematics(q_map)
    q_map["not_a_joint"] = 0.0
    with pytest.raises(ValueError, match="unknown"):
        kin.forward_kinematics(q_map)


def test_jacobian_matches_finite_differences():
    for seed in range(3):
        q = kin.sampled_q_for_tests(seed)
        jac = kin.geometric_jacobian(q)
        eps = 1e-7
        pos0, rot0 = kin.forward_kinematics(q)
        for k in range(kin.N_DOF):
            qp = q.copy()
            qp[k] += eps
            qm = q.copy()
            qm[k] -= eps
            pp, rp = kin.forward_kinematics(qp)
            pm, rm = kin.forward_kinematics(qm)
            dp = (pp - pm) / (2.0 * eps)
            # angular velocity from R_p @ R_m.T skew, central difference
            dr = (rp - rm) / (2.0 * eps) @ rot0.T
            skew = 0.5 * (dr - dr.T)
            omega = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
            np.testing.assert_allclose(jac[0:3, k], dp, atol=1e-5)
            np.testing.assert_allclose(jac[3:6, k], omega, atol=1e-5)


def test_jacobian_batch_matches_single():
    qs = np.stack([kin.sampled_q_for_tests(s) for s in range(4)])
    jac_batch = kin.geometric_jacobian(qs)
    pos_batch, rot_batch = kin.forward_kinematics(qs)
    assert jac_batch.shape == (4, 6, kin.N_DOF)
    assert pos_batch.shape == (4, 3)
    assert rot_batch.shape == (4, 3, 3)
    for i in range(4):
        pos, rot = kin.forward_kinematics(qs[i])
        np.testing.assert_allclose(pos_batch[i], pos, atol=1e-12)
        np.testing.assert_allclose(rot_batch[i], rot, atol=1e-12)
        np.testing.assert_allclose(jac_batch[i], kin.geometric_jacobian(qs[i]), atol=1e-12)


def test_manipulability_matches_definition_and_batch():
    q = kin.sampled_q_for_tests(7)
    jac = kin.geometric_jacobian(q)
    expected = math.sqrt(max(float(np.linalg.det(jac @ jac.T)), 0.0))
    got = kin.yoshikawa_manipulability(jac)
    assert isinstance(got, float)
    assert got == pytest.approx(expected, abs=1e-12)
    assert got > 0.0

    jac_batch = kin.geometric_jacobian(np.stack([q, q + 0.05]))
    vals = kin.yoshikawa_manipulability(jac_batch)
    assert vals.shape == (2,)
    np.testing.assert_allclose(vals, [got, kin.yoshikawa_manipulability(jac_batch[1])], atol=1e-12)


def test_zero_pose_manipulability_is_finite_and_low():
    # The 3.1416 URDF rpy constants make the zero pose very close to (but not exactly) a
    # joint3/joint4 axis alignment; the manipulability is finite and much smaller than a generic pose.
    q_zero = np.zeros(kin.N_DOF)
    m_zero = kin.yoshikawa_manipulability(kin.geometric_jacobian(q_zero))
    assert np.isfinite(m_zero)
    assert 0.0 <= m_zero < 1e-2
    assert kin.yoshikawa_manipulability(kin.geometric_jacobian(kin.sampled_q_for_tests(0))) > 1e-4


def test_limits_and_validation():
    lo, hi = kin.workspace_limits()
    assert lo.shape == hi.shape == (kin.N_DOF,)
    assert np.all(lo <= hi)
    q = kin.sampled_q_for_tests(1)
    assert kin.validate_within_limits(q)
    q_bad = q.copy()
    q_bad[0] = hi[0] + 1.0
    assert not kin.validate_within_limits(q_bad)
    assert kin.validate_within_limits(q_bad, tol=2.0)


def test_embedded_chain_matches_fused_urdf_when_present():
    urdf = kin.default_chain_urdf_path()
    if not urdf.is_file():
        pytest.skip("fused URDF not present in this checkout (data/ is gitignored)")
    parsed = kin.load_chain_from_urdf(urdf)
    assert len(parsed) == len(kin.CHAIN)
    for got, want in zip(parsed, kin.CHAIN, strict=True):
        assert got.name == want.name
        assert got.kind == want.kind
        assert got.parent == want.parent
        assert got.child == want.child
        np.testing.assert_allclose(got.origin_xyz, want.origin_xyz, atol=1e-12)
        np.testing.assert_allclose(got.origin_rpy, want.origin_rpy, atol=1e-12)
        if got.kind == "revolute":
            np.testing.assert_allclose(got.axis, want.axis, atol=1e-12)
