"""CPU tests for place_margin: FK sanity, synthetic margin math, determinism (no Isaac/torch)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_JOINT_LIMITS_RAD,
)
from policy.manipulation.go2_arx5_stack import layout
from policy.manipulation.go2_arx5_stack import place_margin as pm

try:
    _URDF = pm.resolve_urdf_path()
except FileNotFoundError:
    _URDF = None

pytestmark = pytest.mark.skipif(
    _URDF is None, reason="ARX5 URDF asset not present in this checkout"
)

# MEASURED stow pose of the TCP in the Go2 `base` frame (q = 0): world eef z 0.5615 minus base 0.335.
ZERO_POSE_XYZ = (0.2479, -0.0005, 0.2265)


@pytest.fixture(scope="module")
def kin():
    return pm.load_chain(_URDF)


def test_chain_matches_spec_joint_order_and_limits(kin):
    assert kin.dof_names == ARX5_ARM_JOINTS
    assert kin.n == 6
    for i, name in enumerate(kin.dof_names):
        lower, upper = ARX5_JOINT_LIMITS_RAD[name]
        assert kin.hard_lower[i] == pytest.approx(lower)
        assert kin.hard_upper[i] == pytest.approx(upper)


def test_fk_at_zero_matches_measured_stow_pose(kin):
    pos, quat = kin.fk([0.0] * 6)
    assert pos == pytest.approx(ZERO_POSE_XYZ, abs=2e-4)
    assert quat == pytest.approx((0.0, 0.0, 0.0, 1.0), abs=1e-6)


@pytest.mark.parametrize("seed", [0, 3])
def test_jacobian_matches_finite_differences(kin, seed):
    rng = np.random.default_rng(seed)
    q = rng.uniform(np.maximum(kin.hard_lower, -0.8), np.minimum(kin.hard_upper, 1.4))
    jac = kin.jacobian(q)
    eps = 1e-6
    pos0, quat0 = kin.fk(q)
    for i in range(kin.n):
        dq = np.zeros(kin.n)
        dq[i] = eps
        pos1, quat1 = kin.fk(q + dq)
        assert (pos1 - pos0) / eps == pytest.approx(jac[0:3, i], abs=1e-5)
        assert pm.orientation_error(quat1, quat0) / eps == pytest.approx(
            jac[3:6, i], abs=1e-5
        )


def test_dls_step_matches_lab_formula(kin):
    q = np.array([0.2, 0.9, 1.1, -0.4, 0.3, 0.1])
    jac = kin.jacobian(q)
    err = np.array([0.01, -0.02, 0.005, 0.02, -0.01, 0.03])
    lam = 0.01
    expected = jac.T @ np.linalg.solve(
        jac @ jac.T + (lam**2) * np.eye(6), err
    )
    assert pm.dls_delta(jac, err, lam) == pytest.approx(expected, abs=1e-12)


def test_soft_limit_factor_gives_measured_joint6_margin(kin):
    lower, upper = pm.soft_limits(kin, pm.DEFAULT_SOFT_LIMIT_FACTOR)
    # Hard joint6 limits are +-1.57 rad and the stock Lab Go2 factor is 0.9 -> soft +-1.413 rad.
    assert lower[5] == pytest.approx(-1.413, abs=1e-4)
    assert upper[5] == pytest.approx(1.413, abs=1e-4)
    q_at_hard_limit = np.zeros(6)
    q_at_hard_limit[5] = -1.57
    assert pm.joint6_margin(q_at_hard_limit, lower, upper) == pytest.approx(
        -0.157, abs=2e-4
    )


def test_margin_function_on_synthetic_trajectories():
    lower = [-1.0, -2.0, -2.0, -1.0, -1.0, -1.0]
    upper = [1.0, 2.0, 2.0, 1.0, 1.0, 1.0]
    trajectory = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.2],
    ]
    assert pm.joint_margins(trajectory[0], lower, upper) == pytest.approx(
        [1.0, 2.0, 2.0, 1.0, 1.0, 1.0]
    )
    assert pm.joint6_margin(trajectory[1], lower, upper) == pytest.approx(0.5)
    assert pm.joint6_margin(trajectory[3], lower, upper) == pytest.approx(-0.2)
    assert pm.min_margin_over(trajectory, lower, upper) == pytest.approx(-0.2)
    assert pm.min_margin_over([], lower, upper) is None
    with pytest.raises(ValueError):
        pm.joint_margins([0.0, 0.0], lower, upper)


def test_waypoint_simulation_is_deterministic(kin):
    pick = (
        layout.CUBE_2_DEFAULT_POS[0],
        layout.CUBE_2_DEFAULT_POS[1],
        layout.CUBE_2_DEFAULT_POS[2] - layout.ROBOT_BASE_Z,
    )
    place = (
        layout.CUBE_1_DEFAULT_POS[0],
        layout.CUBE_1_DEFAULT_POS[1],
        layout.CUBE_1_DEFAULT_POS[2] - layout.ROBOT_BASE_Z,
    )
    q_des = pm.grasp_orientation_quat(0.0, 0.0)
    r1 = pm.simulate_waypoints(kin, pick, place, q_des)
    r2 = pm.simulate_waypoints(kin, pick, place, q_des)
    assert r1.joint6_trajectory == r2.joint6_trajectory
    assert r1.joint6_margins == r2.joint6_margins
    assert r1.min_joint6_margin_plate_rad == r2.min_joint6_margin_plate_rad
    assert r1.steps == len(r1.joint6_trajectory) > 0
    assert r1.plate_approach_reached
    assert r1.min_joint6_margin_plate_rad is not None
    assert math.isfinite(r1.min_joint6_margin_plate_rad)
    assert r1.final_q == r2.final_q
