"""CPU tests for arm_eval_core (capability commands, baseline refusal, curve CSV, payload assembly)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS = Path(__file__).resolve().parent
_EVAL = _TESTS.parent
_REPO = _EVAL.parents[2]
_CAP_DIR = _REPO / "configs" / "capabilities"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load("_arm_eval_core_for_test", _EVAL / "arm_eval_core.py")
gate = _load("_arm_gate_for_core_test", _EVAL / "arm_motion_stability_spec.py")


def test_capability_loader_and_sampler_bounds():
    cap = core.load_capability(_CAP_DIR / "jeplo_adapted.yaml")
    assert cap["min_nonzero_speed"] == 0.5
    cmds = core.sample_capability_commands(256, cap, seed=7)
    assert cmds.shape == (256, 3)
    min_s = cap["min_nonzero_speed"]
    max_vx = cap["max_speed"]["vx"]
    max_wz = cap["max_speed"]["wz"]
    assert np.all(cmds[:, 1] == 0.0)  # vy max is 0 in the capability config
    for i in range(len(cmds)):
        vx, vy, wz = cmds[i]
        if vx != 0.0:
            assert min_s <= abs(vx) <= max_vx + 1e-12
            if vx < 0:
                assert cap["backward_allowed"]
        if wz != 0.0:
            assert min_s <= abs(wz) <= max_wz + 1e-12
        if abs(vx) > 0:
            assert abs(wz) <= cap["yaw_rate_drive_max"] + 1e-12
        else:
            assert abs(wz) <= cap["yaw_rate_inplace_max"] + 1e-12
    # deterministic given seed, different across seeds, includes stop and nonzero
    np.testing.assert_array_equal(cmds, core.sample_capability_commands(256, cap, seed=7))
    assert not np.array_equal(cmds, core.sample_capability_commands(256, cap, seed=8))
    assert np.any(np.all(cmds == 0.0, axis=1)) or np.any(cmds[:, 0] == 0.0)
    assert np.any(cmds[:, 0] != 0.0)


def test_capability_backward_disallowed():
    cap = core.load_capability(_CAP_DIR / "ppo.yaml")
    assert not cap["backward_allowed"]
    cmds = core.sample_capability_commands(200, cap, seed=3)
    assert np.all(cmds[:, 0] >= 0.0)
    assert cap["max_speed"]["vy"] == 0.0
    assert np.all(cmds[:, 1] == 0.0)


def test_capability_bad_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: bad\n")
    with pytest.raises(ValueError, match="missing capability key"):
        core.load_capability(bad)


def _baseline(**overrides):
    base = {
        "eval_protocol": "same-eval-v2",
        "velocity_tracking_error": 0.2,
        "push_recovery_curve": {"0N@levelflat": 0.9},
    }
    base.update(overrides)
    return base


def test_load_baseline_requires_file_fields_and_same_protocol(tmp_path):
    good = tmp_path / "baseline.json"
    good.write_text(json.dumps(_baseline()))
    loaded = core.load_baseline_json(good, "same-eval-v2")
    assert loaded["velocity_tracking_error"] == 0.2
    with pytest.raises(core._gate().BaselineRequiredError):
        core.load_baseline_json(tmp_path / "missing.json", "same-eval-v2")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"eval_protocol": "same-eval-v2"}))
    with pytest.raises(core._gate().BaselineRequiredError):
        core.load_baseline_json(bad, "same-eval-v2")
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps(_baseline(eval_protocol="other")))
    with pytest.raises(core._gate().BaselineRequiredError, match="same eval"):
        core.load_baseline_json(wrong, "same-eval-v2")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    with pytest.raises(core._gate().BaselineRequiredError, match="unreadable"):
        core.load_baseline_json(broken, "same-eval-v2")


def test_load_push_recovery_csv(tmp_path):
    csv_path = tmp_path / "curve.csv"
    csv_path.write_text(
        "magnitude_n,terrain_level,trials,successes,success_rate\n"
        "0,flat,10,9,0.9\n40,flat,10,8,0.8\n"
    )
    curve = core.load_push_recovery_curve_csv(csv_path)
    assert curve == {"0N@levelflat": 0.9, "40N@levelflat": 0.8}
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="expected columns"):
        core.load_push_recovery_curve_csv(bad)


def test_assemble_measured_payload_feeds_verdict():
    measured = core.assemble_measured_payload(
        eval_protocol="same-eval-v2",
        no_fall={"rate": 0.96, "env_episodes": 4096, "random_arm_motion": True, "commands_in_capability_range": True},
        velocity_tracking_error=0.24,
        push_recovery_curve={"0N@levelflat": 0.92},
        arm_stowed_v1={"no_fall_rate": 0.9, "velocity_tracking_error": 0.22, "env_episodes": 4096},
        joint_target_interface={
            "env_episodes": 256,
            "arm_joint_targets_commanded_directly": True,
            "no_fall_rate": 0.95,
            "velocity_tracking_error": 0.25,
        },
    )
    out = gate.verdict(measured, _baseline())
    assert out["pass"] is True
    assert out["adversarial_gate"] == "NOT RUN"
    # missing pieces -> present defaults, gate fails cleanly (not an exception for jt)
    partial = core.assemble_measured_payload(
        eval_protocol="same-eval-v2",
        no_fall={"rate": 0.96, "env_episodes": 4096, "random_arm_motion": True, "commands_in_capability_range": True},
        velocity_tracking_error=0.24,
        push_recovery_curve=None,
        arm_stowed_v1=None,
        joint_target_interface=None,
    )
    out2 = gate.verdict(partial, _baseline())
    assert out2["pass"] is False
    assert out2["criteria"]["c_push_recovery_curve"]["pass"] is False
    assert out2["criteria"]["d_arm_stowed_v1_under_random_arm_motion"]["pass"] is False
    assert out2["criteria"]["e_joint_target_interface"]["pass"] is False


def test_push_recovery_hook_command_reuses_existing_script():
    cmd = core.push_recovery_hook_command(
        "ckpt.pt", task="T", output_csv="out.csv", terrain_levels="0,4,8"
    )
    assert cmd[0] == "python"
    assert cmd[1] == "policy/locomotion/eval/push_recovery_eval.py"
    assert "--checkpoint" in cmd and "ckpt.pt" in cmd
    assert "--terrain_levels" in cmd and "0,4,8" in cmd
    assert "out.csv" in cmd
