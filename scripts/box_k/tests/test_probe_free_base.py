"""CPU tests for scripts/box_k/probe_free_base.py dry-run plan and model validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box_k import probe_free_base as probe


def test_probe_dry_run_plan_is_cpu_only_and_defaults_to_free_base_zero_command(tmp_path, capsys):
    out = tmp_path / "probe.json"
    rc = probe.main([
        "--dry-run",
        "--leg_models", str(tmp_path / "onnx"),
        "--out", str(out),
    ])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["probe"] == "free_base_drawer"
    assert plan["status"] == "DRY_RUN"
    assert plan["num_envs"] == 1
    assert plan["steps"] == 300
    assert plan["seed"] == 42
    assert plan["free_base"] is True
    assert plan["hold_base_velocity_zero"] is True
    assert plan["base_velocity_command"] == [0.0, 0.0, 0.0]
    assert plan["teacher_config"].endswith("eval_free_base.yaml")
    assert plan["fall_definition"] == {"max_tilt_deg": 45.0, "max_drop_m": 0.15}
    assert "root_pos_xyz" in plan["per_step_fields"]
    assert "commanded_base_velocity" in plan["per_step_fields"]
    assert "base_tilt_deg" in plan["per_step_fields"]
    assert "first_fall_step" in plan["summary_fields"]
    assert not out.exists()


def test_probe_leg_models_validation(tmp_path):
    assert not probe._leg_models_ok(None)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "policy.onnx").write_text("x", encoding="utf-8")
    assert not probe._leg_models_ok(str(bad))
    (bad / "sensor_estimator.onnx").write_text("x", encoding="utf-8")
    assert probe._leg_models_ok(str(bad))
    assert probe._leg_models_ok(str(bad / "policy.onnx"))
