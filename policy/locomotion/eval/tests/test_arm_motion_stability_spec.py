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


def test_b_same_eval_v1_baseline_compares_against_it_and_reports_phase0_beside():
    base = _baseline(velocity_tracking_error=0.122, label="MEASURED-on-earlier-version Phase 0")
    # v2 0.3249 is ~2.66x Phase 0 (fail) but only ~1.02x same-eval v1 0.3186 (pass)
    v1_same_eval = {
        "eval_protocol": "same-eval-v2",
        "velocity_tracking_error": 0.3185579449442576,
        "label": "MEASURED",
    }
    out = mod.verdict(_measured(velocity_tracking_error=0.32489992678949087), base, same_eval_v1_baseline=v1_same_eval)
    b = out["criteria"]["b_velocity_tracking"]
    assert b["pass"] is True
    assert b["baseline_error"] == pytest.approx(0.3185579449442576)
    assert b["baseline_provenance"] == mod.SAME_EVAL_V1_PROVENANCE
    assert "measured after v2, post-hoc" in b["baseline_provenance"]
    comps = b["comparisons"]
    assert comps["same_eval_v1"]["pass"] is True
    assert comps["phase0_recorded"]["pass"] is False
    # both numbers are emitted; Phase 0 never silently replaced
    assert comps["phase0_recorded"]["baseline_error"] == pytest.approx(0.122)
    assert comps["phase0_recorded"]["baseline_provenance"] == "MEASURED-on-earlier-version Phase 0"
    assert comps["phase0_recorded"]["ratio"] == pytest.approx(0.32489992678949087 / 0.122)
    assert comps["same_eval_v1"]["ratio"] == pytest.approx(0.32489992678949087 / 0.3185579449442576)


def test_b_same_eval_v1_baseline_25_percent_bound_and_protocol():
    base = _baseline(velocity_tracking_error=0.20)
    same = {"eval_protocol": "same-eval-v2", "velocity_tracking_error": 0.20}
    assert mod.verdict(_measured(velocity_tracking_error=0.25), base, same_eval_v1_baseline=same)[
        "criteria"
    ]["b_velocity_tracking"]["pass"] is True
    assert mod.verdict(_measured(velocity_tracking_error=0.2501), base, same_eval_v1_baseline=same)[
        "criteria"
    ]["b_velocity_tracking"]["pass"] is False
    # wrong protocol refuses (anti-gate-moving)
    with pytest.raises(mod.BaselineRequiredError, match="same eval"):
        mod.verdict(
            _measured(),
            base,
            same_eval_v1_baseline={"eval_protocol": "other", "velocity_tracking_error": 0.2},
        )
    with pytest.raises(mod.BaselineRequiredError):
        mod.verdict(_measured(), base, same_eval_v1_baseline={"eval_protocol": "same-eval-v2"})
    # without same-eval baseline: phase0 comparison is the active one, comparisons still present
    out = mod.verdict(_measured(velocity_tracking_error=0.24), base)
    b = out["criteria"]["b_velocity_tracking"]
    assert b["pass"] is True
    assert b["comparisons"]["same_eval_v1"] is None
    assert b["comparisons"]["phase0_recorded"]["baseline_error"] == pytest.approx(0.20)


def test_extract_same_eval_v1_accepts_full_eval_json_shapes():
    full = {
        "eval_protocol": "same-eval-v2",
        "velocity_tracking_error": 0.31,
        "measured": {"arm_stowed_v1": {"velocity_tracking_error": 0.31}},
    }
    assert mod.extract_same_eval_v1_velocity_error(full, eval_protocol="same-eval-v2") == pytest.approx(0.31)
    nested = {
        "eval_protocol": "same-eval-v2",
        "measured": {"arm_stowed_v1": {"velocity_tracking_error": 0.27}},
    }
    assert mod.extract_same_eval_v1_velocity_error(nested, eval_protocol="same-eval-v2") == pytest.approx(0.27)
    with pytest.raises(mod.BaselineRequiredError):
        mod.extract_same_eval_v1_velocity_error({"velocity_tracking_error": 0.0})
    with pytest.raises(mod.BaselineRequiredError):
        mod.extract_same_eval_v1_velocity_error("not-a-mapping")
