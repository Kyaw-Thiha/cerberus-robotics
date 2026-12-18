"""CPU tests for env/register.py (fake gym, no gymnasium/isaaclab/torch)."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
_ENV = _TESTS.parent
_REPO = Path(__file__).resolve().parents[6]


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_task_ids_exact_and_unique():
    saved = dict(sys.modules)
    try:
        sys.modules["gymnasium"] = types.ModuleType("gymnasium")
        _install_env_pkgs()
        registry = _load_file(
            "policy.locomotion.core.platforms.registry",
            _REPO / "policy/locomotion/core/platforms/registry.py",
        )
        sys.modules["policy.locomotion.core.platforms.registry"] = registry
        reg = _load_file("_jenv_register_under_test", _ENV / "register.py")
        assert reg.TRAIN_TASK_ID_V1 == "Isaac-Go2-Arx5-JeploLab3-v1"
        assert reg.PLAY_TASK_ID_V1 == "Isaac-Go2-Arx5-JeploLab3-Play-v1"
        assert reg.TRAIN_TASK_ID_ARM_AWARE_V2 == "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2"
        assert reg.PLAY_TASK_ID_ARM_AWARE_V2 == "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2"
        assert (
            reg.TRAIN_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS
            == "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets"
        )
        assert (
            reg.PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS
            == "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2-JointTargets"
        )
        assert len(reg.TASK_IDS) == 6 == len(set(reg.TASK_IDS))
        assert reg.TRAIN_TASK_ID_V1.endswith("-JeploLab3-v1")
        assert reg.TRAIN_TASK_ID_ARM_AWARE_V2.endswith("-JeploLab3-ArmAware-v2")
        # no collision with existing task id literals elsewhere in the repo (excluding vendored third_party)
        existing = set()
        for path in list((_REPO / "policy/locomotion").rglob("*.py")):
            if path == (_ENV / "register.py") or "plugins/jeplo_lab3/env" in str(path) or "/tests/" in str(path):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value.startswith("Isaac-")
                    and node.value.count("-") >= 3
                ):
                    existing.add(node.value)
        assert set(reg.TASK_IDS).isdisjoint(existing), sorted(set(reg.TASK_IDS) & existing)
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


def _install_env_pkgs():
    for name in (
        "policy",
        "policy.locomotion",
        "policy.locomotion.core",
        "policy.locomotion.core.platforms",
        "policy.locomotion.tasks",
        "policy.locomotion.plugins",
        "policy.locomotion.plugins.jeplo_lab3",
        "policy.locomotion.plugins.jeplo_lab3.env",
    ):
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod


def test_register_all_fake_gym_play_suffix_idempotent_and_duplicate_check():
    class FakeGym:
        def __init__(self):
            self.registered = {}

        def register(self, **kwargs):
            self.registered[kwargs["id"]] = kwargs

    saved = dict(sys.modules)
    try:
        sys.modules["gymnasium"] = types.ModuleType("gymnasium")
        _install_env_pkgs()
        registry = _load_file(
            "policy.locomotion.core.platforms.registry",
            _REPO / "policy/locomotion/core/platforms/registry.py",
        )
        sys.modules["policy.locomotion.core.platforms.registry"] = registry
        reg = _load_file("_jenv_register_under_test2", _ENV / "register.py")
        reg.reset_registration_for_tests()
        fake_gym = FakeGym()
        dummy_agent = object()
        reg.register_all(gym_module=fake_gym, agent_cfg=dummy_agent)
        assert set(fake_gym.registered) == set(reg.TASK_IDS)
        v1 = fake_gym.registered[reg.TRAIN_TASK_ID_V1]
        v1_play = fake_gym.registered[reg.PLAY_TASK_ID_V1]
        v2 = fake_gym.registered[reg.TRAIN_TASK_ID_ARM_AWARE_V2]
        v2_play = fake_gym.registered[reg.PLAY_TASK_ID_ARM_AWARE_V2]
        jt = fake_gym.registered[reg.TRAIN_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS]
        jt_play = fake_gym.registered[reg.PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS]
        assert v1["entry_point"] == reg.ENV_ENTRY_POINT_V1
        assert v2["entry_point"] == reg.ENV_ENTRY_POINT_ARM_AWARE_V2
        assert v1["entry_point"] != v2["entry_point"]
        assert v1["kwargs"]["env_cfg_entry_point"] == reg.ENV_CFG_ENTRY_POINT_V1
        assert v1_play["kwargs"]["env_cfg_entry_point"] == reg.ENV_CFG_ENTRY_POINT_V1 + "_PLAY"
        assert v2["kwargs"]["env_cfg_entry_point"] == reg.ENV_CFG_ENTRY_POINT_ARM_AWARE_V2
        assert v2_play["kwargs"]["env_cfg_entry_point"] == reg.ENV_CFG_ENTRY_POINT_ARM_AWARE_V2 + "_PLAY"
        assert jt["entry_point"] == reg.ENV_ENTRY_POINT_ARM_AWARE_V2
        assert jt["kwargs"]["env_cfg_entry_point"] == reg.ENV_CFG_ENTRY_POINT_ARM_AWARE_V2_JOINT_TARGETS
        assert (
            jt_play["kwargs"]["env_cfg_entry_point"]
            == reg.ENV_CFG_ENTRY_POINT_ARM_AWARE_V2_JOINT_TARGETS + "_PLAY"
        )
        for spec in fake_gym.registered.values():
            assert spec["disable_env_checker"] is True
            assert spec["kwargs"]["rsl_rl_cfg_entry_point"] is dummy_agent
        # idempotent
        reg.register_all(gym_module=fake_gym, agent_cfg=dummy_agent)
        assert len(fake_gym.registered) == 6
        # duplicate rejected by registry helper
        with pytest.raises(ValueError, match="already registered"):
            registry.register_task(reg.TRAIN_TASK_ID_V1, "x:Y", dummy_agent, gym_module=fake_gym)
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


def test_register_entry_point_classes_exist_in_source():
    v1_cfg = (_ENV / "tasks/go2_loco_env_cfg.py").read_text(encoding="utf-8")
    arm_cfg = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    v1_env = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    assert "class Go2LocoEnvCfg(" in v1_cfg
    assert "class Go2LocoEnvCfg_PLAY(" in v1_cfg
    assert "class Go2LocoEnv(" in v1_env
    assert "class ArmAwareEnvCfg(" in arm_cfg
    assert "class ArmAwareEnvCfg_PLAY(" in arm_cfg
    assert "class Go2LocoArmAwareEnv(" in arm_cfg
    assert "class ArmAwareJointTargetsEnvCfg(" in arm_cfg
    assert "class ArmAwareJointTargetsEnvCfg_PLAY(" in arm_cfg


def test_register_without_agent_cfg_allowed():
    saved = dict(sys.modules)
    try:
        sys.modules["gymnasium"] = types.ModuleType("gymnasium")
        _install_env_pkgs()
        _load_file(
            "policy.locomotion.core.platforms.registry",
            _REPO / "policy/locomotion/core/platforms/registry.py",
        )
        reg = _load_file("_jenv_register_under_test3", _ENV / "register.py")
        reg.reset_registration_for_tests()
        specs = reg.task_specs(None)
        assert len(specs) == 6 and all(s[4] is None for s in specs)
    finally:
        sys.modules.clear()
        sys.modules.update(saved)
