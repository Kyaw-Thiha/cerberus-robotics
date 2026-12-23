"""Stage specs and StageClock tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_config_for_stages", "config.py")
stages = _load("_wbv1_stages_under_test", "stages.py")


def _cfg():
    return config.load_config("joint_body_v1")


def test_stage_specs_match_contract():
    cfg = _cfg()
    assert stages.STAGES == ("short", "slow", "reach", "full")
    short = stages.stage_spec(cfg, "short")
    assert short["standing_share"] == 1.0
    assert short["standing_families"] == {"reachable": 1.0}
    assert short["payload_probability"] == 0.5
    assert short["pushes"] is False and short["hand_forces"] is False
    slow = stages.stage_spec(cfg, "slow")
    assert slow["standing_share"] == 0.5 and slow["speed_max_mps"] == 0.5
    assert slow["standing_families"] == {"reachable": 1.0}
    reach = stages.stage_spec(cfg, "reach")
    assert reach["standing_families"] == {"reachable": 0.4, "low": 0.3, "high": 0.3}
    assert reach["moving_families"] == {"reachable": 0.9, "stowed": 0.1}
    full = stages.stage_spec(cfg, "full")
    assert full["speed_max_mps"] == 1.0 and full["pushes"] is True and full["hand_forces"] is True
    with pytest.raises(ValueError):
        stages.stage_spec(cfg, "unknown")


def test_quick_test_rates_advance_only_when_all_three_pass():
    clock = stages.StageClock(_cfg())
    assert clock.stage == "short"
    assert clock.observe_quick_test([0.95, 0.90, 0.91]) is True
    assert clock.stage == "slow"
    assert clock.observe_quick_test([0.95, 0.89, 0.95]) is False
    assert clock.stage == "slow"
    assert clock.observe_quick_test({"a": 0.9, "b": 0.91, "c": 0.99}) is True
    assert clock.stage == "reach"
    with pytest.raises(ValueError):
        clock.observe_quick_test([0.9, 0.9])


def test_stage_advances_after_time_limit_and_full_stays():
    cfg = _cfg()
    clock = stages.StageClock(cfg, stage="short")
    max_s = float(cfg["stages"]["max_stage_time_h"]) * 3600.0
    assert clock.step(max_s - 1.0) is False
    assert clock.stage == "short"
    assert clock.step(1.0) is True
    assert clock.stage == "slow"
    assert clock.elapsed_stage_s == 0.0
    clock = stages.StageClock(cfg, stage="full", elapsed_stage_s=max_s - 1.0)
    assert clock.step(2.0) is False
    assert clock.stage == "full"


def test_disturbances_gate_full_stage_after_two_thirds_budget():
    cfg = _cfg()
    budget = 3000.0
    assert stages.disturbances_allowed(cfg, "short", 3000.0, budget) is False
    assert stages.disturbances_allowed(cfg, "reach", 3000.0, budget) is False
    assert stages.disturbances_allowed(cfg, "full", 1999.0, budget) is False
    assert stages.disturbances_allowed(cfg, "full", 2000.0, budget) is True
    assert stages.disturbances_allowed(cfg, "full", 1.0, None) is False
    clock = stages.StageClock(cfg, stage="full", elapsed_total_s=1999.0, time_budget_s=budget)
    assert clock.disturbances_allowed() is False
    clock.step(1.0)
    assert clock.disturbances_allowed() is True


def test_stage_clock_serialises_round_trip():
    cfg = _cfg()
    clock = stages.StageClock(cfg, stage="reach", elapsed_stage_s=12.5, elapsed_total_s=100.0, time_budget_s=600.0)
    data = clock.to_dict()
    assert data == {
        "stage": "reach",
        "elapsed_stage_s": 12.5,
        "elapsed_total_s": 100.0,
        "time_budget_s": 600.0,
    }
    restored = stages.StageClock.from_dict(cfg, data)
    assert restored.to_dict() == data
    assert restored.stage == "reach"
    with pytest.raises(ValueError):
        stages.StageClock(cfg, stage="bogus")
