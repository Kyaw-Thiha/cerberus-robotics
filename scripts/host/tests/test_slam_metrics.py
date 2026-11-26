"""SLAM scoring is pure numpy and must agree with an exactly known trajectory.

The 06 clip needs three things from this module: the ATE numbers on screen, and the two aligned trajectories it
draws. KISS-ICP itself is not needed to test any of it, which is the point of splitting it out: the scoring runs on
the owner's machine without the simulator.
"""

from __future__ import annotations

import numpy as np
import pytest

import kiss_icp_npz as scorer


def yaw_quat(deg: float) -> list[float]:
    half = np.radians(deg) / 2.0
    return [float(np.cos(half)), 0.0, 0.0, float(np.sin(half))]


def straight_gt(n: int = 60, *, speed: float = 0.5, yaw_deg: float = 0.0) -> np.ndarray:
    gt = np.zeros((n, 7))
    for i in range(n):
        gt[i, 0] = speed * i
        gt[i, 1] = 0.1 * i * (yaw_deg != 0.0)
        gt[i, 2] = 0.4
        gt[i, 3:7] = yaw_quat(yaw_deg)
    return gt


def poses_from_positions(positions: np.ndarray) -> np.ndarray:
    est = np.tile(np.eye(4), (len(positions), 1, 1))
    est[:, :3, 3] = positions
    return est


def test_an_exact_estimate_scores_zero():
    gt = straight_gt()
    report = scorer.align_and_score(gt, poses_from_positions(gt[:, :3]))
    assert report["ate_rmse_m"] == 0.0 and report["ate_max_m"] == 0.0
    assert report["path_length_m"] == pytest.approx(0.5 * 59, abs=0.01)
    assert report["gt_pos_array"].shape == (len(gt), 3)


def test_a_scaled_trajectory_has_the_expected_drift():
    gt = straight_gt(n=201)          # 100 m of travel
    est = poses_from_positions(gt[:, :3] * 0.9)   # 10 % short after the first-pose alignment
    report = scorer.align_and_score(gt.copy(), est)
    assert report["ate_final_m"] == pytest.approx(10.0, abs=0.05)
    assert [entry["distance_m"] for entry in report["drift_per_10m"]] == [10.0, 20.0, 30.0, 40.0, 50.0,
                                                                         60.0, 70.0, 80.0, 90.0]
    assert report["loop_closed"] is False and "not claimed" in report["loop_note"]


def test_the_first_pose_is_aligned_away():
    gt = straight_gt(n=20)
    offset = np.tile(np.eye(4), (len(gt), 1, 1))
    offset[:, :3, 3] = gt[:, :3] + np.array([5.0, -3.0, 1.0])   # a constant offset in the estimator's own frame
    report = scorer.align_and_score(gt, offset)
    assert report["ate_rmse_m"] < 1e-9, "a constant offset must vanish in the first-pose alignment"


def test_bad_shapes_are_refused():
    with pytest.raises(ValueError):
        scorer.align_and_score(np.zeros((3, 7)), np.zeros((4, 4, 4)))
    with pytest.raises(ValueError):
        scorer.align_and_score(np.zeros((3, 7)), np.zeros((2, 4, 4)))
