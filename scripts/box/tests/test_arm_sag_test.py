"""CPU tests for scripts/box/arm_sag_test.py (dry run uses fakes with real Lab 3.0 signatures)."""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_REPO = Path(__file__).resolve().parents[3]
_SCRIPT = Path(__file__).resolve().parents[1] / "arm_sag_test.py"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load():
    spec = importlib.util.spec_from_file_location("arm_sag_test_under_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dry_run_writes_report_and_meets_goal(tmp_path, monkeypatch):
    mod = _load()
    out = tmp_path / "arm_sag.json"
    code = mod.main(["--dry-run", "--out", str(out)])
    assert code == 0
    report = json.loads(out.read_text())
    assert report["schema"] == "cerberus.arm_sag_test.v1"
    assert report["mode"] == "dry_run"
    assert report["source"] == "CPU_STATIC_FAKE"
    assert report["poses"]["count"] == 64
    assert report["poses"]["by_family"] == {"normal": 22, "low": 21, "floor_pick": 21}
    assert len(report["results"]) == 8
    assert report["goal"]["pass"] is True
    assert report["dry_run_checks"]["effort_writes_off"] == 0
    assert report["dry_run_checks"]["effort_writer_calls"] > 0
    assert report["dry_run_checks"]["position_writer_calls"] > 0
    assert report["dry_run_checks"]["off_stale_asserted"] is True
    assert "scripts/box/arm_sag_test.py" in report["box_command"]
    assert "kit_retry.sh" in report["box_command"]
    assert "vm_container.sh" in report["box_command"]
    assert report["base_tilt_method"].startswith("two 64-env fixed-base robot groups")
    for key, case in report["results"].items():
        assert len(case["per_joint"]) == 6
        assert case["torque_share"]["max"] < 0.8
        assert case["shaking"]["joint_speed_rms_rad_s_max"] <= 0.05
        if key.endswith("_off"):
            assert case["effort_writes_this_case"] == 0
            assert case["effort_target_max_abs"] == 0.0
            assert case["hand_offset_cm"]["by_family"]["low"]["hand_cm_max"] > 10.0
        else:
            assert case["effort_writes_this_case"] > 0
            assert case["effort_target_max_abs"] > 0.0
    on_level_0kg = report["results"]["tilt0deg_0kg_on"]
    assert on_level_0kg["hand_offset_cm"]["by_family"]["low"]["hand_cm_max"] < 1.0
    on_level_0p3 = report["results"]["tilt0deg_0.3kg_on"]
    assert on_level_0p3["hand_offset_cm"]["by_family"]["low"]["hand_cm_max"] > 1.0
    # The switch is restored after every case.
    from common.cerberus_description import go2_arx5_spec as spec

    assert spec.ARM_GRAVITY_COMPENSATION.arm_gravity_compensation == "on"


def test_goal_evaluation_checks_hand_torque_and_shaking():
    mod = _load()

    def case(hand, torque, shaking):
        return {
            "hand_offset_cm": {"by_family": {"low": {"hand_cm_max": hand}}},
            "torque_share": {"max": torque},
            "shaking": {"joint_speed_rms_rad_s_max": shaking},
        }

    good = {"tilt0deg_0kg_on": case(0.2, 0.6, 0.01)}
    assert mod.evaluate_goal(good)["pass"] is True

    bad_hand = {"tilt0deg_0kg_on": case(1.2, 0.6, 0.01)}
    res = mod.evaluate_goal(bad_hand)
    assert res["hand_ok"] is False and res["pass"] is False

    bad_torque = {"tilt0deg_0kg_on": case(0.2, 0.85, 0.01)}
    res = mod.evaluate_goal(bad_torque)
    assert res["torque_ok"] is False and res["pass"] is False

    bad_shaking = {"tilt0deg_0kg_on": case(0.2, 0.6, 0.08)}
    res = mod.evaluate_goal(bad_shaking)
    assert res["shaking_ok"] is False and res["pass"] is False


def test_dry_run_fakes_keep_lab3_keyword_only_signatures():
    mod = _load()
    pos_sig = inspect.signature(mod._DryTargetCommand.set_position_index)
    eff_sig = inspect.signature(mod._DryTargetCommand.set_effort_index)
    for sig, name in ((pos_sig, "set_position_index"), (eff_sig, "set_effort_index")):
        assert sig.parameters[name if False else "self"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        for param in ("value", "joint_ids", "env_ids", "full_data"):
            assert sig.parameters[param].kind is inspect.Parameter.KEYWORD_ONLY
    # The fake actuator exposes the Lab 3.0 collection attributes the helper reads.
    engine = mod.DryRunEngine(2, list(range(6)))
    assert hasattr(engine.actuators, "target_command")
    assert hasattr(engine.actuators, "applied_effort")
    assert hasattr(engine.data, "joint_pos") and hasattr(engine.data, "root_quat_w")


def test_record_case_measures_joint_gap_hand_offset_and_shaking():
    mod = _load()
    q_target = torch.zeros((2, 6), dtype=torch.float64)
    q_target[:, 1] = 1.0
    steps, n = 4, 2
    hist_pos = q_target.unsqueeze(0).repeat(steps, 1, 1)
    hist_pos[..., 1] -= 0.05  # target - real = +0.05 rad
    hist_vel = torch.zeros((steps, n, 6), dtype=torch.float64)
    hist_vel[..., 1] = 0.2
    hist_effort = torch.zeros((steps, n, 6), dtype=torch.float64)
    names = ["normal", "low"]
    case = mod._record_case(hist_pos, hist_vel, hist_effort, q_target, names)
    for row in case["per_joint"]:
        assert row["joint"] in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    joint2 = case["per_joint"][1]
    assert joint2["gap_median_deg"] == pytest.approx(2.864789, abs=1e-3)
    assert joint2["speed_rms_rad_s_max"] == pytest.approx(0.2, abs=1e-6)
    assert case["hand_offset_cm"]["by_family"]["low"]["hand_cm_max"] > 0.0
    assert case["shaking"]["joint_speed_rms_rad_s_max"] == pytest.approx(0.2 / (6 ** 0.5), abs=1e-6)


def test_pose_loading_is_deterministic_and_matches_counts():
    mod = _load()
    normal = _REPO / mod.DEFAULT_NORMAL
    pool = _REPO / mod.DEFAULT_POOL
    q1, names1 = mod.load_poses(normal, pool)
    q2, names2 = mod.load_poses(normal, pool)
    assert q1.shape == (64, 6)
    assert names1 == names2
    assert torch.equal(q1, q2)
    assert names1.count("normal") == 22
    assert names1.count("low") == 21
    assert names1.count("floor_pick") == 21


def test_dry_engine_does_not_clear_effort_and_off_guard_catches_stale():
    mod = _load()
    engine = mod.DryRunEngine(2, arm_joint_ids=list(range(6)))
    q = torch.zeros((2, 6), dtype=torch.float64)
    with pytest.raises(AssertionError, match="select"):
        engine.zero_effort_targets()
    engine.select(0.0)
    with mod._config_switch("on"):
        engine.zero_effort_targets()
        engine.reset_state(q, 0.0, 0.0, switch_on=True)
        engine.step(q, switch_on=True)
    assert float(engine.effort_target().abs().max()) > 0.0
    # Off switch alone must not clear the actuator buffer; reset_state must not clear it either.
    with mod._config_switch("off"):
        engine.reset_state(q, 0.0, 0.0, switch_on=False)
        assert float(engine.effort_target().abs().max()) > 0.0
        engine.step(q, switch_on=False)
        assert float(engine.effort_target().abs().max()) > 0.0
    engine.zero_effort_targets()
    assert float(engine.effort_target().abs().max()) == 0.0
    # If a case skips the zero write, the off-case assertion must fail on the stale buffer.
    with mod._config_switch("on"):
        engine.reset_state(q, 0.0, 0.0, switch_on=True)
        engine.step(q, switch_on=True)
    engine.zero_effort_targets = lambda: None
    with pytest.raises(AssertionError, match="nonzero effort target"):
        mod._run_case(engine, q, ["normal", "low"], 0.0, 0.0, "off", 1, 1)
