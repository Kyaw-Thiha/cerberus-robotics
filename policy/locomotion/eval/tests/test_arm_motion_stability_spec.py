"""Tests for the arm-motion stability acceptance gate (pure python, no sim)."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "arm_motion_stability_spec.py"
_spec = importlib.util.spec_from_file_location("_arm_motion_stability_spec_under_test", _PATH)
mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mod
_spec.loader.exec_module(mod)


def _baseline(**overrides):
    base = {
        "eval_protocol": "same-eval-v2",
        "velocity_tracking_error": 0.20,
        "push_recovery_curve": {"0": 0.90, "120": 0.85, "200": 0.70},
    }
    base.update(overrides)
    return base


def _measured(**overrides):
    meas = {
        "eval_protocol": "same-eval-v2",
        "no_fall": {"rate": 0.96, "env_episodes": 4096, "random_arm_motion": True,
                    "commands_in_capability_range": True},
        "velocity_tracking_error": 0.24,   # 20% worse than 0.20 -> passes
        "push_recovery_curve": {"0": 0.92, "120": 0.86, "200": 0.68},
        "arm_stowed_v1": {"no_fall_rate": 0.90, "velocity_tracking_error": 0.22, "env_episodes": 4096},
        "joint_target_interface": {"env_episodes": 256, "arm_joint_targets_commanded_directly": True,
                                   "no_fall_rate": 0.95, "velocity_tracking_error": 0.25},
    }
    meas.update(overrides)
    return meas


def test_spec_yaml_matches_task_gate():
    spec = mod.load_spec()
    assert spec["adversarial_gate"] == "NOT RUN"
    a = spec["criteria"]["a_no_fall"]
    assert a["min_rate"] == 0.95 and a["min_env_episodes"] == 4096
    b = spec["criteria"]["b_velocity_tracking"]
    assert b["max_worse_fraction"] == 0.25 and b["same_eval_required"] is True
    c = spec["criteria"]["c_push_recovery_curve"]
    assert c["mode"] == "rerun_and_report"
    d = spec["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]
    assert d["mode"] == "report_only_arm_blind_comparison"
    e = spec["criteria"]["e_joint_target_interface"]
    assert e["min_env_episodes"] == 256 and e["requires_direct_arm_joint_targets"] is True


def test_pass_with_valid_numbers_and_adversarial_not_run():
    out = mod.verdict(_measured(), _baseline())
    assert out["pass"] is True
    assert out["adversarial_gate"] == "NOT RUN"
    assert out["criteria"]["a_no_fall"]["pass"] is True
    assert out["criteria"]["b_velocity_tracking"]["pass"] is True
    assert out["criteria"]["b_velocity_tracking"]["worse_fraction"] == pytest.approx(0.2)
    assert out["criteria"]["c_push_recovery_curve"]["comparison"]["rows"]
    assert out["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]["pass"] is True
    assert out["criteria"]["e_joint_target_interface"]["pass"] is True


def test_baseline_absent_or_incomplete_raises():
    for bad in (None, {}, [], {"eval_protocol": "same-eval-v2"}):
        with pytest.raises(mod.BaselineRequiredError):
            mod.verdict(_measured(), bad)
    with pytest.raises(mod.BaselineRequiredError):
        mod.verdict(_measured(), _baseline(velocity_tracking_error=0.0))
    with pytest.raises(mod.BaselineRequiredError):
        mod.verdict(_measured(), _baseline(push_recovery_curve={}))
    with pytest.raises(mod.BaselineRequiredError):
        mod.verdict(_measured(), _baseline(eval_protocol="other-eval"))


def test_baseline_cannot_be_moved_by_different_eval_protocol():
    with pytest.raises(mod.BaselineRequiredError, match="same eval"):
        mod.verdict(_measured(eval_protocol="redefined-v3"), _baseline())


def test_a_no_fall_rate_and_episode_count():
    m = _measured()
    m["no_fall"]["rate"] = 0.949
    assert mod.verdict(m, _baseline())["criteria"]["a_no_fall"]["pass"] is False
    m = _measured()
    m["no_fall"]["env_episodes"] = 4095
    assert mod.verdict(m, _baseline())["criteria"]["a_no_fall"]["pass"] is False
    m = _measured()
    m["no_fall"]["random_arm_motion"] = False
    assert mod.verdict(m, _baseline())["criteria"]["a_no_fall"]["pass"] is False
    m = _measured()
    m["no_fall"]["commands_in_capability_range"] = False
    assert mod.verdict(m, _baseline())["criteria"]["a_no_fall"]["pass"] is False


def test_b_velocity_tracking_25_percent_boundary():
    base = _baseline(velocity_tracking_error=0.20)  # 25% worse = 0.25
    assert mod.verdict(_measured(velocity_tracking_error=0.25), base)["criteria"]["b_velocity_tracking"]["pass"] is True
    out = mod.verdict(_measured(velocity_tracking_error=0.2501), base)
    assert out["criteria"]["b_velocity_tracking"]["pass"] is False
    assert out["pass"] is False
    # better than baseline is always fine
    assert mod.verdict(_measured(velocity_tracking_error=0.10), base)["criteria"]["b_velocity_tracking"]["pass"] is True


def test_c_curve_must_be_present_and_is_reported_beside_baseline():
    m = _measured(push_recovery_curve={})
    out = mod.verdict(m, _baseline())
    assert out["criteria"]["c_push_recovery_curve"]["pass"] is False
    assert out["criteria"]["c_push_recovery_curve"]["comparison"] is None
    m2 = _measured(push_recovery_curve={"0": 0.92, "240": 0.5})
    out2 = mod.verdict(m2, _baseline())
    comp = out2["criteria"]["c_push_recovery_curve"]["comparison"]
    assert comp["shared_keys"] == ["0"]
    assert comp["measured_only"] == ["240"]
    assert comp["baseline_only"] == ["120", "200"]


def test_d_arm_blind_comparison_required():
    m = _measured(arm_stowed_v1={})
    out = mod.verdict(m, _baseline())
    assert out["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]["pass"] is False
    assert out["pass"] is False


def test_e_joint_target_interface_requires_256_and_direct_targets():
    m = _measured()
    m["joint_target_interface"]["env_episodes"] = 255
    assert mod.verdict(m, _baseline())["criteria"]["e_joint_target_interface"]["pass"] is False
    m = _measured()
    m["joint_target_interface"]["arm_joint_targets_commanded_directly"] = False
    assert mod.verdict(m, _baseline())["criteria"]["e_joint_target_interface"]["pass"] is False
    m = _measured()
    m["joint_target_interface"]["arm_joint_targets_commanded_directly"] = True
    assert mod.verdict(m, _baseline())["criteria"]["e_joint_target_interface"]["pass"] is True


def test_missing_measured_fields_raise():
    m = _measured()
    del m["no_fall"]
    with pytest.raises(ValueError, match="missing"):
        mod.verdict(m, _baseline())
    m2 = copy.deepcopy(_measured())
    m2["joint_target_interface"] = "bad"
    with pytest.raises(ValueError):
        mod.verdict(m2, _baseline())
