"""CPU tests for the Play-v2 harness arm joint index resolution (by name only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_EVAL = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


harness = _load("_play_v2_harness_under_test", _EVAL / "play_v2_harness.py")


def _interleaved_joint_names() -> list[str]:
    return [
        "FR_hip_joint", "FL_hip_joint", "RR_hip_joint", "RL_hip_joint",
        "FR_thigh_joint", "FL_thigh_joint", "RR_thigh_joint", "RL_thigh_joint",
        "joint1",
        "FR_calf_joint", "FL_calf_joint", "RR_calf_joint", "RL_calf_joint",
        "joint2", "joint3", "joint4", "joint5", "joint6",
        "joint7", "joint8",
    ]


def test_resolve_arm_joint_indices_from_interleaved_joint_names():
    robot = SimpleNamespace(joint_names=_interleaved_joint_names())
    assert harness.resolve_arm_joint_indices(robot) == (8, 13, 14, 15, 16, 17)


def test_resolve_arm_joint_indices_aborts_on_mismatch_or_missing_name():
    names = _interleaved_joint_names()
    names[8], names[13] = names[13], names[8]  # joint2 at 8, joint1 at 13 -> wrong order
    with pytest.raises(RuntimeError, match="!= expected"):
        harness.resolve_arm_joint_indices(SimpleNamespace(joint_names=names))
    missing = [n for n in _interleaved_joint_names() if n != "joint4"]
    with pytest.raises(RuntimeError, match="missing arm joints"):
        harness.resolve_arm_joint_indices(SimpleNamespace(joint_names=missing))
    with pytest.raises(RuntimeError, match="unavailable"):
        harness.resolve_arm_joint_indices(SimpleNamespace(joint_names=[]))
