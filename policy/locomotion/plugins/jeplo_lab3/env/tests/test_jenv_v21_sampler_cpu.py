"""CPU tests for the v2.1 widened-sampler switch and arm-aware env wiring (no simulator)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]
_SAMPLER = _REPO / "policy/locomotion/tasks/arm_aware_v2/widened_sampler.py"
_ARM_AWARE = _ENV / "tasks/go2_loco_arm_aware.py"


def _load_sampler():
    spec = importlib.util.spec_from_file_location("_v21_sampler_env_test", _SAMPLER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sampler_switch_and_config_override_helpers(tmp_path):
    ws = _load_sampler()
    assert ws.sampler_enabled({}) is False
    for value in ("v21", "V2.1", "arm_aware_v2_1", "1", "true", "yes", "on"):
        assert ws.sampler_enabled({"CERBERUS_ARM_SAMPLER": value}) is True
    assert ws.sampler_enabled({"CERBERUS_ARM_SAMPLER": "off"}) is False
    default = ws.resolve_config_path(None, environ={})
    assert default == _REPO / "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2_1.yaml"
    override = tmp_path / "runtime.yaml"
    assert ws.resolve_config_path(None, environ={"CERBERUS_V21_SAMPLER_CONFIG": str(override)}) == override
    rel = ws.resolve_config_path("policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2_1.yaml", environ={})
    assert rel == default


def test_arm_aware_env_has_v21_sampler_wiring():
    src = _ARM_AWARE.read_text(encoding="utf-8")
    for needle in (
        "arm_sampler: bool = False",
        "widened_sampler.sampler_enabled()",
        "self.arm_interface = \"joint_targets\"",
        "widened_sampler.resolve_config_path(",
        "widened_sampler.load_config(sampler_path)",
        "widened_sampler.validate_config(sampler_cfg)",
        "widened_sampler.WidenedArmSampler(",
        "self._v21_sampler.reset(",
        "self._v21_sampler.step(self._v21_time_s)",
        "self._apply_v21_base_command(out[\"base_vel_cmd\"])",
        "self._apply_v21_ee_pushes(out[\"ee_push_active\"], out[\"ee_push_force_n\"])",
        "composer.set_forces_and_torques_index(",
        "self._cmd_lin_vel[carry, 0] = cmd[carry, 0]",
        "self.arm_goal_q.copy_(goal)",
    ):
        assert needle in src, needle
    # The default v2 pose-resampling events stay intact for non-sampler training/eval.
    assert "self.events.arm_pose_goal_reset = EventTerm(" in src
    assert "self.events.arm_pose_goal_interval = EventTerm(" in src
