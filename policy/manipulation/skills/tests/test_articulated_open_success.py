import numpy as np
import pytest

from policy.manipulation.skills.articulated_open import success as art_success

PARAMS = art_success.load_strict_success()
DT = 0.1


def _traj(series, task="drawer", lower=0.0, upper=1.0):
    return {
        "joint_pos": np.asarray(series, dtype=float),
        "joint_lower": lower,
        "joint_upper": upper,
        "dt": DT,
        "task": task,
    }


def test_33pct_for_half_second_then_falls_fails():
    series = [0.0] * 3 + [0.35] * 5 + [0.0] * 10  # 0.5 s at 33%+ then falls
    res = art_success.articulated_open_success(_traj(series), PARAMS)
    assert res.held_s == pytest.approx(0.5)
    assert res.reached_primary is True
    assert res.success is False


def test_33pct_for_one_second_passes():
    series = [0.0] * 3 + [0.35] * 10 + [0.0] * 3  # 1.0 s at 33%+
    res = art_success.articulated_open_success(_traj(series), PARAMS)
    assert res.held_s == pytest.approx(1.0)
    assert res.success is True
    assert res.reached_75 is False


def test_75pct_secondary_flag():
    series = [0.0] * 2 + [0.80] * 10
    res = art_success.articulated_open_success(_traj(series), PARAMS)
    assert res.success is True
    assert res.reached_75 is True
    assert res.max_fraction == pytest.approx(0.80)


def test_close_variant_threshold_and_hold():
    closed = [1.0] * 2 + [0.05] * 10
    res = art_success.articulated_open_success(_traj(closed, task="close_drawer"), PARAMS)
    assert res.mode == "close"
    assert res.success is True

    stopped_high = [1.0] * 2 + [0.15] * 10  # 15% > 10%
    res = art_success.articulated_open_success(_traj(stopped_high, task="close_drawer"), PARAMS)
    assert res.success is False
    assert res.reached_primary is False

    too_short = [1.0] * 2 + [0.05] * 5 + [1.0] * 5  # 0.5 s only
    res = art_success.articulated_open_success(_traj(too_short, task="close_drawer"), PARAMS)
    assert res.success is False


def test_different_task_names_share_predicate():
    for task in ("drawer", "cabinet_door", "room_door"):
        series = [0.0] * 10 + [0.5] * 10
        assert art_success.articulated_open_success(_traj(series, task=task), PARAMS).success


def test_validation_errors():
    with pytest.raises(ValueError, match="missing required keys"):
        art_success.articulated_open_success({"joint_pos": [0.0, 1.0]}, PARAMS)
    with pytest.raises(ValueError, match="joint_upper"):
        art_success.articulated_open_success(_traj([0.0, 0.5], lower=1.0, upper=1.0), PARAMS)
    with pytest.raises(ValueError, match="dt"):
        t = _traj([0.0, 0.5])
        t["dt"] = -0.1
        art_success.articulated_open_success(t, PARAMS)
