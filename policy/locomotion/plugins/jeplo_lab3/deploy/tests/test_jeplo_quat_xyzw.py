"""CPU tests for Lab 3.0 XYZW quaternion helpers (hand-computed known rotations)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]  # policy/locomotion/plugins/jeplo_lab3
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from deploy import quat

S = math.sqrt(0.5)


def _q_axis_angle_xyzw(axis, angle_rad):
    ax = np.asarray(axis, dtype=float)
    ax = ax / np.linalg.norm(ax)
    return tuple((np.sin(angle_rad / 2.0) * ax).tolist() + [math.cos(angle_rad / 2.0)])


def test_identity():
    q = (0.0, 0.0, 0.0, 1.0)
    np.testing.assert_allclose(quat.projected_gravity_xyzw(q), [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(
        quat.quat_rotate_inverse_xyzw(q, (1.0, 2.0, 3.0)), [1.0, 2.0, 3.0], atol=1e-12
    )


def test_90_about_x():
    q = _q_axis_angle_xyzw((1, 0, 0), math.pi / 2)
    assert q == pytest.approx((S, 0.0, 0.0, S))
    # R_x(90): body y -> world z, body z -> world -y; gravity R^T(0,0,-1) = (0,-1,0)
    np.testing.assert_allclose(quat.projected_gravity_xyzw(q), [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        quat.quat_rotate_inverse_xyzw(q, (0.0, 1.0, 0.0)), [0.0, 0.0, -1.0], atol=1e-12
    )


def test_90_about_y():
    q = _q_axis_angle_xyzw((0, 1, 0), math.pi / 2)
    assert q == pytest.approx((0.0, S, 0.0, S))
    # R_y(90): body z -> world +x; gravity expressed in body = (1,0,0)
    np.testing.assert_allclose(quat.projected_gravity_xyzw(q), [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        quat.quat_rotate_inverse_xyzw(q, (0.0, 0.0, 1.0)), [-1.0, 0.0, 0.0], atol=1e-12
    )


def test_90_about_z_and_yaw_30():
    qz = _q_axis_angle_xyzw((0, 0, 1), math.pi / 2)
    assert qz == pytest.approx((0.0, 0.0, S, S))
    # z rotations leave world gravity on body z
    np.testing.assert_allclose(quat.projected_gravity_xyzw(qz), [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(
        quat.quat_rotate_inverse_xyzw(qz, (1.0, 0.0, 0.0)), [0.0, -1.0, 0.0], atol=1e-12
    )

    q30 = _q_axis_angle_xyzw((0, 0, 1), math.radians(30.0))
    assert q30 == pytest.approx((0.0, 0.0, math.sin(math.radians(15.0)), math.cos(math.radians(15.0))))
    np.testing.assert_allclose(quat.projected_gravity_xyzw(q30), [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(
        quat.quat_rotate_inverse_xyzw(q30, (1.0, 0.0, 0.0)),
        [math.sqrt(3.0) / 2.0, -0.5, 0.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        quat.quat_rotate_inverse_xyzw(q30, (0.0, 1.0, 0.0)),
        [0.5, math.sqrt(3.0) / 2.0, 0.0],
        atol=1e-12,
    )


def test_composed_rotation_xyzw():
    # q = q_z(90) * q_x(90) = (0.5, 0.5, 0.5, 0.5) -> R = [[0,0,1],[1,0,0],[0,1,0]]
    q = (0.5, 0.5, 0.5, 0.5)
    np.testing.assert_allclose(quat.projected_gravity_xyzw(q), [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        quat.quat_rotate_inverse_xyzw(q, (1.0, 0.0, 0.0)), [0.0, 0.0, 1.0], atol=1e-12
    )


def test_wxyz_fed_into_xyzw_function_gives_different_wrong_answer():
    q_x90_xyzw = (S, 0.0, 0.0, S)
    right = quat.projected_gravity_xyzw(q_x90_xyzw)
    np.testing.assert_allclose(right, [0.0, -1.0, 0.0], atol=1e-12)
    # the same rotation in WXYZ is (w,x,y,z) = (S,S,0,0); treating those numbers as XYZW gives 180 deg about
    # the (1,1,0) axis and an upside-down gravity (0,0,1) instead of (0,-1,0)
    q_x90_wxyz = quat.xyzw_to_wxyz(q_x90_xyzw)
    assert q_x90_wxyz == pytest.approx((S, S, 0.0, 0.0))
    wrong_as_xyzw = quat.projected_gravity_xyzw(q_x90_wxyz)
    np.testing.assert_allclose(wrong_as_xyzw, [0.0, 0.0, 1.0], atol=1e-12)
    assert np.max(np.abs(wrong_as_xyzw - right)) > 0.9
    # and converting WXYZ -> XYZW gives back the right answer
    np.testing.assert_allclose(
        quat.projected_gravity_xyzw(quat.wxyz_to_xyzw(q_x90_wxyz)), right, atol=1e-12
    )


def test_order_conversion_round_trip_and_shapes():
    q_xyzw = (0.1, -0.2, 0.3, 0.9)
    assert quat.xyzw_to_wxyz(q_xyzw) == pytest.approx((0.9, 0.1, -0.2, 0.3))
    assert quat.wxyz_to_xyzw((0.9, 0.1, -0.2, 0.3)) == pytest.approx(q_xyzw)
    batch = np.array([[0.0, 0.0, 0.0, 1.0], [S, 0.0, 0.0, S]])
    w = quat.xyzw_to_wxyz(batch)
    assert w.shape == (2, 4)
    np.testing.assert_allclose(w[1], [S, S, 0.0, 0.0])
    np.testing.assert_allclose(quat.wxyz_to_xyzw(w), batch)
    with pytest.raises(ValueError):
        quat.xyzw_to_wxyz((1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        quat.quat_rotate_inverse_xyzw((0.0, 0.0, 0.0, 1.0), (1.0, 2.0))
    # batched rotate inverse broadcasts
    grads = quat.projected_gravity_xyzw(batch)
    assert grads.shape == (2, 3)
    np.testing.assert_allclose(grads[1], [0.0, -1.0, 0.0], atol=1e-12)
