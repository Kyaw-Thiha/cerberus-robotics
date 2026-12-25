"""Pure CPU tests for the S25 halfway change rule."""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.box import box_jobs

RULE_PATH = Path(__file__).resolve().parents[1] / "change_rule_s25.yaml"


def _rule():
    return box_jobs.load_change_rule(RULE_PATH)


def _values(normal=0.95, floor=0.90, speed_up=0.40, speed_down=0.40):
    return {
        "standing_normal": {"reached_rate": normal},
        "standing_floor": {"reached_rate": floor},
        "stairs_10_up": {"speed_on_steps": {"median_all_mps": speed_up,
                                           "median_mps": speed_up}},
        "stairs_10_down": {"speed_on_steps": {"median_all_mps": speed_down,
                                             "median_mps": speed_down}},
    }


def test_s25_change_rule_no_change_when_all_clear():
    decision = box_jobs.evaluate_change_rule(
        _rule(), _values(), baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert decision["config"] == "joint_body_v4"
    assert decision["changed"] is False and decision["rule_applied"] is None


def test_s25_change_rule_hard40_first_for_normal_or_floor():
    rule = _rule()
    for values in (_values(normal=0.85), _values(floor=0.70)):
        decision = box_jobs.evaluate_change_rule(
            rule, values, baseline_low_position_m=None,
            terrain_start_mean=None, terrain_end_mean=None)
        assert decision["config"] == "joint_body_v4_hard40"
        assert decision["rule_applied"] == "hard40" and decision["changed"] is True


def test_s25_change_rule_speed15_for_average_10cm_speed():
    rule = _rule()
    # average of up and down is 0.34 < 0.35
    decision = box_jobs.evaluate_change_rule(
        rule, _values(speed_up=0.40, speed_down=0.28), baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert decision["config"] == "joint_body_v4_speed15"
    assert decision["rule_applied"] == "speed15"
    assert decision["verdicts"]["speed15"]["average_speed_mps"] == 0.34
    # average exactly 0.35 does not trigger ("below")
    ok = box_jobs.evaluate_change_rule(
        rule, _values(speed_up=0.35, speed_down=0.35), baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert ok["config"] == "joint_body_v4" and ok["changed"] is False


def test_s25_change_rule_hard40_wins_over_speed15_and_missing_disables_only_its_rule():
    rule = _rule()
    both = box_jobs.evaluate_change_rule(
        rule, _values(normal=0.80, speed_down=0.20), baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert both["rule_applied"] == "hard40"
    # hard numbers missing: hard rule disabled, speed rule still applies
    values = _values(speed_down=0.20)
    values["standing_normal"] = {}
    values["standing_floor"] = {}
    speed = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert speed["rule_applied"] == "speed15"
    assert speed["verdicts"]["hard40"]["applies"] is False
    assert speed["verdicts"]["hard40"]["note"]
    # speed numbers missing: speed rule disabled, hard rule still applies
    values = _values(normal=0.80)
    values["stairs_10_up"] = {}
    values["stairs_10_down"] = {}
    hard = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert hard["rule_applied"] == "hard40"
    assert hard["verdicts"]["speed15"]["applies"] is False
    assert hard["verdicts"]["speed15"]["note"]
    # both missing: no change (missing numbers disable only their rule)
    none = box_jobs.evaluate_change_rule(
        rule, {"standing_normal": {}, "standing_floor": {}}, baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert none["config"] == "joint_body_v4" and none["changed"] is False


def test_s25_change_rule_reads_speed_kwarg_and_missing_floor_does_not_block_speed():
    rule = _rule()
    values = {"standing_normal": {"reached_rate": 0.95}, "standing_floor": {}}
    decision = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=None, terrain_start_mean=None,
        terrain_end_mean=None, step_speeds_mps={"stairs_10_up": 0.30, "stairs_10_down": 0.32})
    assert decision["rule_applied"] == "speed15"
    assert decision["verdicts"]["speed15"]["average_speed_mps"] == 0.31


def test_s25_change_rule_speed_uses_median_all_including_refusing_robots():
    rule = _rule()
    values = {
        "standing_normal": {"reached_rate": 0.95},
        "standing_floor": {"reached_rate": 0.90},
        # Refusing robots are excluded from median_mps (0.42) but count as 0 in median_all_mps (0.22).
        "stairs_10_up": {"speed_on_steps": {"median_all_mps": 0.22, "median_mps": 0.42}},
        "stairs_10_down": {"speed_on_steps": {"median_all_mps": 0.24, "median_mps": 0.44}},
    }
    decision = box_jobs.evaluate_change_rule(
        rule, values, baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert decision["rule_applied"] == "speed15"
    assert decision["config"] == "joint_body_v4_speed15"
    assert decision["verdicts"]["speed15"]["average_speed_mps"] == pytest.approx(0.23)
    assert decision["verdicts"]["speed15"]["speeds_mps"] == {
        "stairs_10_up": 0.22, "stairs_10_down": 0.24}
    # median_mps alone is not accepted: missing median_all_mps disables the speed rule.
    legacy = {
        "standing_normal": {"reached_rate": 0.95}, "standing_floor": {"reached_rate": 0.90},
        "stairs_10_up": {"speed_on_steps": {"median_mps": 0.10}},
        "stairs_10_down": {"speed_on_steps": {"median_mps": 0.10}},
    }
    none = box_jobs.evaluate_change_rule(
        rule, legacy, baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None)
    assert none["rule_applied"] is None
    assert none["verdicts"]["speed15"]["applies"] is False
