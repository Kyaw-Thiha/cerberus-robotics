"""CPU tests for step 3c env sanity checker + flat-vs-arm-aware overhead."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "check_env_sanity.py"
_spec = importlib.util.spec_from_file_location("_check_env_sanity_under_test", _PATH)
cs = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cs
_spec.loader.exec_module(cs)


def _report(role: str, *, mean_s: float, num_envs: int = 16, ok: bool = True, **overrides):
    exp = cs.EXPECTED[role]
    sanity = {
        "joint_stiffness_max_after_reset": 0.0,
        "contact_slots": 19,
        "arm_contact_slots": 2,
        "delta_mass_absmax": 0.4,
        "delta_mass_nonzero": True,
        "priv_width": exp["priv_width"],
        "policy_obs_dim": exp["policy_obs_dim"],
        "arm_occlusion_mask": exp["arm_occlusion_mask"],
        "arm_interface": "ik" if role != "joint_targets" else "joint_targets",
    }
    sanity.update(overrides.pop("sanity", {}))
    checks = {
        "joint_stiffness_max_zero": True,
        "contact_slots_19": True,
        "arm_contact_slots_2": True,
        "delta_mass_nonzero": True,
        "policy_obs_shape": True,
        "depth_shape": True,
        "obs_finite_all_steps": True,
        "obs_shape_all_steps": True,
    }
    checks.update(overrides.pop("checks", {}))
    rep = {
        "schema": "cerberus.jeplo_lab3_env_smoke/1",
        "task": f"task-{role}",
        "num_envs": num_envs,
        "steps": 200,
        "ok": ok,
        "error": None,
        "failures": [] if ok else ["boom"],
        "sanity": sanity,
        "checks": checks,
        "step_time_s": {"mean": mean_s},
    }
    rep.update(overrides)
    return rep


def test_check_report_passes_and_fails_expected_conditions():
    good = cs.check_report(_report("arm_aware", mean_s=0.5), "arm_aware")
    assert good["pass"] is True
    assert good["per_env_step_s"] == pytest.approx(0.5 / 16)
    assert good["env_steps_per_second"] == pytest.approx(32.0)

    bad = cs.check_report(
        _report("arm_aware", mean_s=0.5, sanity={"joint_stiffness_max_after_reset": 25.0}, checks={"contact_slots_19": False}),
        "arm_aware",
    )
    assert bad["pass"] is False
    assert any("joint_stiffness" in f for f in bad["failures"])
    assert any("contact_slots" in f for f in bad["failures"])
    with pytest.raises(ValueError):
        cs.check_report({}, "bogus")


def test_overhead_ratio_normalizes_by_num_envs():
    flat = _report("flat", mean_s=0.3, num_envs=16)
    arm = _report("arm_aware", mean_s=0.6, num_envs=16)
    oh = cs.compute_overhead(flat, arm, _report("arm_aware", mean_s=8.0, num_envs=256))
    assert oh["overhead_ratio"] == pytest.approx(2.0)
    assert oh["flat_mean_step_s"] == pytest.approx(0.3)
    assert oh["arm_aware_256_env_steps_per_second"] == pytest.approx(32.0)
    # different env counts still compare per-env-step cost
    flat4 = _report("flat", mean_s=0.1, num_envs=4)
    arm4 = _report("arm_aware", mean_s=0.3, num_envs=4)
    assert cs.compute_overhead(flat4, arm4)["overhead_ratio"] == pytest.approx(3.0)
    assert cs.compute_overhead(None, arm)["overhead_ratio"] is None


def test_cli_and_pass_fail_summary(tmp_path):
    flat = tmp_path / "flat.json"; flat.write_text(json.dumps(_report("flat", mean_s=0.3)), encoding="utf-8")
    arm = tmp_path / "arm.json"; arm.write_text(json.dumps(_report("arm_aware", mean_s=0.6)), encoding="utf-8")
    jt = tmp_path / "jt.json"; jt.write_text(json.dumps(_report("joint_targets", mean_s=0.7)), encoding="utf-8")
    out = tmp_path / "sanity.json"; oh = tmp_path / "overhead.json"
    rc = cs.main(["--flat", str(flat), "--arm-aware", str(arm), "--joint-targets", str(jt),
                  "--out", str(out), "--overhead-out", str(oh)])
    assert rc == 0
    assert json.loads(out.read_text())["pass"] is True
    assert json.loads(oh.read_text())["overhead_ratio"] == pytest.approx(2.0)
    # A bad joint-targets report fails the summary.
    jt.write_text(json.dumps(_report("joint_targets", mean_s=0.7, sanity={"contct": 1, "contact_slots": 18})), encoding="utf-8")
    rc2 = cs.main(["--flat", str(flat), "--arm-aware", str(arm), "--joint-targets", str(jt), "--out", str(out)])
    assert rc2 == 1
    assert json.loads(out.read_text())["pass"] is False


def test_main_writes_failure_json_when_input_report_missing(tmp_path):
    """SF-7: a missing required report must not crash with a traceback."""
    flat = _report("flat", mean_s=0.3)
    flat_path = tmp_path / "flat.json"
    flat_path.write_text(json.dumps(flat), encoding="utf-8")
    out = tmp_path / "step3c_env_sanity.json"
    overhead = tmp_path / "step3b_env_overhead.json"
    rc = cs.main([
        "--flat", str(flat_path),
        "--arm-aware", str(tmp_path / "missing_arm.json"),
        "--joint-targets", str(tmp_path / "missing_jt.json"),
        "--arm-aware-256", str(tmp_path / "missing_256.json"),
        "--out", str(out),
        "--overhead-out", str(overhead),
    ])
    assert rc == 1
    summary = json.loads(out.read_text())
    assert summary["pass"] is False
    for role, name in (("arm_aware", "missing_arm.json"), ("joint_targets", "missing_jt.json"), ("flat", "flat.json")):
        row = summary["roles"][role]
        if role == "flat":
            assert row["pass"] is True
        else:
            assert row["pass"] is False
            assert any(name in f for f in row["failures"])
    assert overhead.is_file()
