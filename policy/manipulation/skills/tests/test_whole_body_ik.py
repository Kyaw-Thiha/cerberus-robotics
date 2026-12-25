import math

import numpy as np
import pytest

from policy.manipulation.skills.object_lift import expert as expert_mod
from policy.manipulation.skills.object_lift import whole_body_ik as wb


def _pitch_deg(dist):
    return expert_mod.grasp_pitch_deg(dist, expert_mod.load_expert_config())


def _quat(pitch_deg):
    half = math.radians(pitch_deg) / 2.0
    return [0.0, math.sin(half), 0.0, math.cos(half)]


def _dense_path(dist, angle_deg, pitch_deg=None):
    """Expert-like hand path: 6 points down 10 cm to the grasp, then 5 more up 20 cm."""
    if pitch_deg is None:
        pitch_deg = _pitch_deg(dist)
    a = math.radians(angle_deg)
    x, y = dist * math.cos(a), dist * math.sin(a)
    z = 0.0505 - 0.38
    zs = list(np.linspace(z + 0.10, z, 6)) + list(np.linspace(z, z + 0.20, 6))[1:]
    return [[x, y, zz] for zz in zs], _quat(pitch_deg)


def test_whole_body_ik_pathwise_coverage_and_smoothness():
    solved = 0
    total = 0
    pos_errs = []
    smooths = []
    max_step = float(wb.load_config()["max_joint_step_rad"])
    for dist in (0.35, 0.55, 0.75):
        for angle in (-45.0, 0.0, 45.0):
            path, quat = _dense_path(dist, angle)
            sol = wb.solve_hand_path(path, quat, payload_kg=0.3)
            total += 1
            if sol.solved:
                solved += 1
                pos_errs.append(sol.pos_error_m)
                smooths.append(sol.smoothness_rad)
    assert total == 9
    assert solved >= 5, f"only {solved}/9 paths solved"
    assert max(pos_errs) <= 0.01
    assert max(smooths) <= max_step + 1e-9


def test_coarse_three_point_path_is_rejected_by_joint_step_limit():
    a = math.radians(0.0)
    x, y = 0.45 * math.cos(a), 0.45 * math.sin(a)
    z = 0.0505 - 0.38
    sol = wb.solve_hand_path([[x, y, z + 0.10], [x, y, z], [x, y, z + 0.20]], _quat(_pitch_deg(0.45)), payload_kg=0.3)
    assert sol.solved is False
    assert "neighbour joint step" in sol.reason


def test_pitch_table_by_distance_and_far_corner_with_45_deg():
    cfg = expert_mod.load_expert_config()
    assert expert_mod.grasp_pitch_deg(0.35, cfg) == 60.0
    assert expert_mod.grasp_pitch_deg(0.75, cfg) == 45.0
    path, quat = _dense_path(0.75, 0.0)
    sol = wb.solve_hand_path(path, quat, payload_kg=0.3)
    assert sol.solved is True, sol.reason


def test_whole_body_ik_validation():
    with pytest.raises(ValueError, match="hand_quat"):
        wb.solve_hand_path([[0.4, 0.0, -0.3]], [0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="hand_pos"):
        wb.solve_hand_path([[0.4, 0.0]], [0.0, 0.0, 0.0, 1.0])
