"""Q4 q4_kin: FK, Jacobian and DLS IK against independent arithmetic (no Isaac, no torch)."""

from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

_Q4 = Path(__file__).resolve().parents[1]
_REPO = _Q4.parents[2]
for _p in (str(_Q4), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q4_kin as kin

URDF = _REPO / "data" / "assets" / "go2_arx5" / "go2_arx5.urdf"

# Expected FK at q = 0 in the Go2 `base` frame (MEASURED against the sim: the E4 trace's first row has
# eef_z = 0.5615 with the robot root at z 0.335, layout.py:36 -> 0.2265 base-relative).
ZERO_POSE_XYZ = (0.2479, -0.0005, 0.2265)


def _rot(axis, angle):
    """Rodrigues rotation, written here so it shares no code with the module under test."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _rpy(r, p, y):
    return _rot((0, 0, 1), y) @ _rot((0, 1, 0), p) @ _rot((1, 0, 0), r)


def independent_fk(q):
    """Compose the URDF chain with an independent parser: returns the eef_link position in the base frame."""
    root = ET.parse(URDF).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    order = []
    link = kin.TCP_LINK
    while link != kin.BASE_LINK:
        joint = joints[link]
        order.append(joint)
        link = joint.find("parent").get("link")
    order.reverse()
    t = np.eye(4)
    k = 0
    for joint in order:
        origin = joint.find("origin")
        xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
        m = np.eye(4)
        m[:3, :3] = _rpy(*rpy)
        m[:3, 3] = xyz
        t = t @ m
        if joint.get("type") == "revolute":
            axis = [float(v) for v in joint.find("axis").get("xyz").split()]
            r = np.eye(4)
            r[:3, :3] = _rot(axis, q[k])
            t = t @ r
            k += 1
    return t[:3, 3], t[:3, :3]


def test_chain_matches_the_spec_joint_order():
    chain = kin.load_chain()
    assert chain.dof_names == kin.ARM_JOINT_NAMES
    assert chain.n == 6
    lower, upper = chain.limits()
    assert list(lower) == [-10.0, 0.0, 0.0, -1.57079632679, -1.67, -1.57]
    assert list(upper) == [10.0, 3.14, 3.14, 1.57079632679, 1.67, 1.57]


def test_fk_at_zero_matches_the_measured_stow_pose():
    chain = kin.load_chain()
    pos, quat = chain.fk([0.0] * 6)
    assert pos == pytest.approx(ZERO_POSE_XYZ, abs=2e-4)
    assert quat == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)
    # and the independent parser agrees with the module at the same pose
    ref_pos, ref_rot = independent_fk([0.0] * 6)
    assert pos == pytest.approx(ref_pos, abs=1e-9)
    assert kin.matrix_from_quat(quat) == pytest.approx(ref_rot, abs=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2, 7])
def test_fk_matches_an_independent_computation_at_random_poses(seed):
    rng = np.random.default_rng(seed)
    chain = kin.load_chain()
    lower, upper = chain.limits()
    q = rng.uniform(np.maximum(lower, -1.5), np.minimum(upper, 3.0))
    pos, quat = chain.fk(q)
    ref_pos, ref_rot = independent_fk(q)
    assert pos == pytest.approx(ref_pos, abs=1e-9)
    assert kin.matrix_from_quat(quat) == pytest.approx(ref_rot, abs=1e-9)


def test_quaternion_helpers_round_trip():
    rng = np.random.default_rng(3)
    for _ in range(10):
        axis = rng.normal(size=3)
        angle = rng.uniform(-math.pi, math.pi)
        q = kin.quat_from_angle_axis(angle, axis)
        rot = kin.matrix_from_quat(q)
        # quaternion sign is not observable: compare the rotations, not the components
        assert kin.matrix_from_quat(kin.quat_from_matrix(rot)) == pytest.approx(rot, abs=1e-9)
        aa = kin.axis_angle_from_quat(q)
        unit = np.asarray(axis) / np.linalg.norm(axis)
        assert abs(np.linalg.norm(aa) - abs(angle)) <= 1e-9
        assert aa / np.linalg.norm(aa) == pytest.approx(unit * np.sign(angle), abs=1e-9)
        assert np.linalg.norm(kin.orientation_error(q, q)) == pytest.approx(0.0, abs=1e-9)


def test_orientation_error_is_the_shortest_arc():
    q = kin.quat_from_angle_axis(0.3, (0, 0, 1))
    # w < 0 representation of the same rotation must give the same (positive-angle) error
    neg = (-q[0], -q[1], -q[2], -q[3])
    assert np.linalg.norm(kin.orientation_error(q, neg)) == pytest.approx(0.0, abs=1e-9)
    assert np.linalg.norm(kin.orientation_error(neg, q)) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("seed", [0, 4])
def test_jacobian_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    chain = kin.load_chain()
    q = rng.uniform(-0.8, 1.4, size=6)
    jac = chain.jacobian(q)
    eps = 1e-6
    pos0, quat0 = chain.fk(q)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        pos1, quat1 = chain.fk(q + dq)
        assert (pos1 - pos0) / eps == pytest.approx(jac[0:3, i], abs=1e-5)
        assert kin.orientation_error(quat1, quat0) / eps == pytest.approx(jac[3:6, i], abs=1e-5)


def test_dls_step_matches_the_lab_formula():
    chain = kin.load_chain()
    q = np.array([0.2, 0.9, 1.1, -0.4, 0.3, 0.1])
    jac = chain.jacobian(q)
    err = np.array([0.01, -0.02, 0.005, 0.02, -0.01, 0.03])
    lam = 0.01
    expected = jac.T @ np.linalg.solve(jac @ jac.T + (lam**2) * np.eye(6), err)
    assert kin.dls_delta(q, jac, err, lam) == pytest.approx(expected, abs=1e-12)


def test_ik_converges_on_a_reachable_grasp_pose_and_respects_limits():
    chain = kin.load_chain()
    target = (0.34, 0.10, -0.01)  # the E4 cube pose in the base frame (world 1.8461,-2.4927,0.324 minus base 1.5,-2.6,0.335)
    quat = kin.quat_from_angle_axis(math.pi / 2.0, (0, 1, 0))
    q, info = kin.solve_ik(chain, target, quat, q0=np.zeros(6))
    assert info["converged"], info
    pos, got = chain.fk(q)
    assert pos == pytest.approx(target, abs=1e-4)
    assert np.linalg.norm(kin.orientation_error(quat, got)) <= 2e-3
    lower, upper = chain.limits()
    assert np.all(np.asarray(q) >= lower - 1e-9)
    assert np.all(np.asarray(q) <= upper + 1e-9)


def test_ik_reports_failure_for_an_unreachable_target():
    chain = kin.load_chain()
    q, info = kin.solve_ik(chain, (5.0, 0.0, 0.0), None, q0=np.zeros(6), iterations=40)
    assert not info["converged"]
    assert info["pos_err_m"] > 1.0


def test_lift_trajectory_is_monotone_and_reaches_the_height():
    chain = kin.load_chain()
    q_grasp, _ = kin.solve_ik(chain, (0.34, 0.10, 0.01), None, q0=np.zeros(6))
    z0 = chain.fk(q_grasp)[0][2]
    traj = kin.lift_trajectory(chain, q_grasp, 0.10, steps=20)
    zs = [chain.fk(q)[0][2] for q in traj]
    assert zs[0] == pytest.approx(z0, abs=1e-9)
    assert all(zs[i + 1] >= zs[i] - 1e-9 for i in range(len(zs) - 1))
    assert zs[-1] - z0 == pytest.approx(0.10, abs=1e-3)


def test_check_against_live_flags_a_model_mismatch():
    chain = kin.load_chain()
    q = [0.0] * 6
    pos, quat = chain.fk(q)
    ok = kin.check_against_live(chain, q, pos, quat)
    assert ok["ok"] and ok["delta_norm_m"] < 1e-6
    bad = kin.check_against_live(chain, q, [pos[0] + 0.003, pos[1], pos[2]], quat)
    assert not bad["ok"]
    assert bad["delta_norm_m"] == pytest.approx(0.003, abs=1e-6)
    # a stale joint state is caught even when the observed pose is self-consistent
    stale = kin.check_against_live(chain, [0.2, 0.4, 0.6, 0.0, 0.0, 0.0], pos, quat)
    assert not stale["ok"]
