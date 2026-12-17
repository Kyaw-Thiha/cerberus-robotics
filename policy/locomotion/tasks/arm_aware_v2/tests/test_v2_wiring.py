"""CPU tests for the arm-aware v2 simulator-facing wiring (no torch / isaaclab / gymnasium).

Covers: config YAML contract, AST/compile checks, joint-name literals against go2_arx5_spec, task-id
uniqueness, registration through policy/locomotion/core/platforms/registry.py (with a fake gym), and
the throughput JSON logger.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS = Path(__file__).resolve().parent
_V2 = _TESTS.parent
_REPO = _V2.parents[3]


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load_file("_v2_config_for_test", _V2 / "config.py")
throughput_logging = _load_file("_v2_throughput_logging_for_test", _V2 / "throughput_logging.py")
from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    GO2_LEG_JOINTS,
    GRIPPER_JOINT_NAMES,
)

ALL_JOINTS = set(ARX5_ARM_JOINTS) | set(GO2_LEG_JOINTS) | set(GRIPPER_JOINT_NAMES)


def test_config_contract_and_new_keys():
    cfg = config.load_config()
    config.validate_config(cfg)
    dims = config.layout_dimensions(cfg)
    assert dims == {
        "base_v1_dim": 235,
        "arm_extra_dim": 17,
        "frame_dim": 252,
        "history_length": 5,
        "total_dim": 1260,
    }
    assert cfg["observation"]["history_order"] == "time"
    assert cfg["reachable_pose_set"]["npz_path"].endswith("reachable_pose_set.npz")
    assert cfg["action"]["arm_ik_scale"] > 0
    assert cfg["action"]["arm_max_command_step_m"] > 0
    assert cfg["training"]["throughput_json"].endswith("throughput.json")
    assert cfg["eval"]["capability_config"] == "configs/capabilities/jeplo_adapted.yaml"


def test_config_rejects_bad_joint_or_layout():
    import copy

    cfg = copy.deepcopy(config.load_config())
    cfg["observation"]["arm_joint_names"] = ["joint1", "joint2", "joint3", "joint4", "joint5", "bogus"]
    with pytest.raises(ValueError, match="arm_joint_names"):
        config.validate_config(cfg)
    cfg = copy.deepcopy(config.load_config())
    cfg["action"]["joints"] = list(reversed(cfg["action"]["joints"]))
    with pytest.raises(ValueError, match="action.joints"):
        config.validate_config(cfg)
    cfg = copy.deepcopy(config.load_config())
    cfg["observation"]["total_dim"] = 1000
    with pytest.raises(ValueError, match="total obs dim mismatch"):
        config.validate_config(cfg)


def test_training_values_apply_to_agent_cfg_and_lr_note():
    cfg = config.load_config()
    agent = SimpleNamespace(
        seed=0,
        num_steps_per_env=0,
        max_iterations=0,
        experiment_name="",
        actor=SimpleNamespace(hidden_dims=[], activation="", obs_normalization=True),
        critic=SimpleNamespace(hidden_dims=[], activation="", obs_normalization=True),
        algorithm=SimpleNamespace(
            learning_rate=0.0,
            schedule="adaptive",
            gamma=0.0,
            lam=0.0,
            clip_param=0.0,
            entropy_coef=0.0,
            num_learning_epochs=0,
            num_mini_batches=0,
            max_grad_norm=0.0,
        ),
    )
    note = config.apply_training_to_agent_cfg(agent, cfg)
    t = cfg["training"]
    assert agent.seed == t["seed"]
    assert agent.num_steps_per_env == t["num_steps_per_env"] == 24
    assert agent.max_iterations == t["max_updates"] == 3000
    assert agent.experiment_name == cfg["meta"]["name"]
    assert agent.actor.hidden_dims == t["actor_hidden_dims"] == [512, 256, 128]
    assert agent.critic.hidden_dims == [512, 256, 128]
    assert agent.actor.activation == agent.critic.activation == "elu"
    assert agent.algorithm.learning_rate == t["lr_initial"] == 3.0e-4
    assert agent.algorithm.schedule == "fixed"
    assert "NOT APPLIED" in note and "lr_final" in note
    assert agent.algorithm.gamma == t["gamma"]
    assert agent.algorithm.num_learning_epochs == t["num_learning_epochs"]


def test_new_python_files_compile():
    files = [
        _V2 / "config.py",
        _V2 / "torch_ops.py",
        _V2 / "env_terms.py",
        _V2 / "env_runtime.py",
        _V2 / "env_cfg.py",
        _V2 / "agent_cfg.py",
        _V2 / "register.py",
        _V2 / "throughput_logging.py",
        _V2 / "train_v2.py",
        _V2 / "gpu_contact_check.py",
        _REPO / "policy/locomotion/eval/arm_eval_core.py",
        _REPO / "policy/locomotion/eval/arm_motion_stability_eval.py",
    ]
    for path in files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_every_joint_string_literal_exists_in_spec():
    files = [
        _V2 / "config.py",
        _V2 / "torch_ops.py",
        _V2 / "env_terms.py",
        _V2 / "env_runtime.py",
        _V2 / "env_cfg.py",
        _V2 / "agent_cfg.py",
        _V2 / "register.py",
        _V2 / "throughput_logging.py",
        _V2 / "train_v2.py",
        _V2 / "gpu_contact_check.py",
        _REPO / "policy/locomotion/eval/arm_eval_core.py",
        _REPO / "policy/locomotion/eval/arm_motion_stability_eval.py",
    ]
    found = set()
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if value in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6") or value.endswith("_joint"):
                    found.add(value)
    unknown = found - ALL_JOINTS
    assert not unknown, f"joint literals not in go2_arx5_spec: {sorted(unknown)}"


def test_task_ids_unique_and_exact():
    ids = {config.TRAIN_TASK_ID, config.PLAY_TASK_ID}
    assert config.TRAIN_TASK_ID == "Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-v2"
    assert config.PLAY_TASK_ID == "Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2"
    assert len(ids) == 2
    existing = set()
    for path in (_REPO / "policy/locomotion/core/platforms").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.startswith("Isaac-")
                and path.name not in ("config.py", "register.py")
            ):
                existing.add(node.value)
    assert ids.isdisjoint(existing), f"v2 task ids collide with existing ids: {sorted(ids & existing)}"
    # every existing platform task id string is unique as written too
    assert len(existing) >= 4


def test_register_all_uses_registry_helper_and_play_suffix():
    class FakeGym:
        def __init__(self):
            self.registered = {}

        def register(self, **kwargs):
            self.registered[kwargs["id"]] = kwargs

    fake_gym = FakeGym()
    saved = dict(sys.modules)
    try:
        for name in (
            "policy",
            "policy.locomotion",
            "policy.locomotion.core",
            "policy.locomotion.core.platforms",
            "policy.locomotion.tasks",
            "policy.locomotion.tasks.arm_aware_v2",
        ):
            mod = types.ModuleType(name)
            mod.__path__ = []
            sys.modules[name] = mod
        sys.modules["gymnasium"] = types.ModuleType("gymnasium")
        registry = _load_file(
            "policy.locomotion.core.platforms.registry",
            _REPO / "policy/locomotion/core/platforms/registry.py",
        )
        sys.modules["policy.locomotion.core.platforms.registry"] = registry
        cfg_mod = _load_file(
            "policy.locomotion.tasks.arm_aware_v2.config",
            _V2 / "config.py",
        )
        sys.modules["policy.locomotion.tasks.arm_aware_v2.config"] = cfg_mod
        reg_mod = _load_file(
            "policy.locomotion.tasks.arm_aware_v2.register",
            _V2 / "register.py",
        )
        dummy_agent = object()
        reg_mod.register_all(gym_module=fake_gym, agent_cfg=dummy_agent)
        assert set(fake_gym.registered) == set(reg_mod.TASK_IDS) == {config.TRAIN_TASK_ID, config.PLAY_TASK_ID}
        train_spec = fake_gym.registered[config.TRAIN_TASK_ID]
        play_spec = fake_gym.registered[config.PLAY_TASK_ID]
        assert train_spec["entry_point"] == reg_mod.ENV_ENTRY_POINT
        assert play_spec["entry_point"] == reg_mod.ENV_ENTRY_POINT
        assert train_spec["kwargs"]["env_cfg_entry_point"] == reg_mod.ENV_CFG_ENTRY_POINT
        assert play_spec["kwargs"]["env_cfg_entry_point"] == reg_mod.ENV_CFG_ENTRY_POINT + "_PLAY"
        assert train_spec["kwargs"]["rsl_rl_cfg_entry_point"] is dummy_agent
        assert all(spec["disable_env_checker"] is True for spec in fake_gym.registered.values())
        # idempotent second call
        reg_mod.register_all(gym_module=fake_gym, agent_cfg=dummy_agent)
        assert len(fake_gym.registered) == 2
        # registry helper rejects duplicates
        with pytest.raises(ValueError, match="already registered"):
            registry.register_task(config.TRAIN_TASK_ID, "x:Y", dummy_agent, gym_module=fake_gym)
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


def test_env_cfg_ast_has_required_terms_and_lazy_torch():
    env_cfg_src = (_V2 / "env_cfg.py").read_text(encoding="utf-8")
    tree = ast.parse(env_cfg_src)
    calls = set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            names.add(getattr(func, "id", getattr(func, "attr", "")))
            if getattr(func, "id", "") == "DifferentialInverseKinematicsActionCfg" or getattr(func, "attr", "") == "DifferentialInverseKinematicsActionCfg":
                kw = {k.arg: k.value for k in node.keywords}
                calls.add(("dik", tuple(sorted(kw))))
    assert "DifferentialInverseKinematicsActionCfg" in names or any(c[0] == "dik" for c in calls)
    for term in ("arm_joint_pos", "arm_joint_vel", "dcpc", "manipulability_penalty", "base_tilt_penalty"):
        assert term in env_cfg_src
    assert "use_relative_mode=True" in env_cfg_src
    assert 'ik_method="dls"' in env_cfg_src
    assert "configs/arm_aware_v2.yaml" in env_cfg_src
    # torch/isaaclab lazy contract for CPU modules
    for path in (_V2 / "torch_ops.py", _V2 / "env_terms.py", _V2 / "config.py", _V2 / "throughput_logging.py"):
        src = path.read_text(encoding="utf-8")
        mod = ast.parse(src)
        top_imports = []
        for node in mod.body:
            if isinstance(node, ast.Import):
                top_imports += [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.append(node.module.split(".")[0])
        assert "torch" not in top_imports, f"{path} imports torch at top level"
        assert "isaaclab" not in top_imports, f"{path} imports isaaclab at top level"
        assert "gymnasium" not in top_imports, f"{path} imports gymnasium at top level"


def test_throughput_logger_window_and_atomic_json(tmp_path):
    now = {"t": 100.0}
    path = tmp_path / "sub" / "throughput.json"
    logger = throughput_logging.ThroughputLogger(path, window_s=5.0, num_envs=16, clock=lambda: now["t"])
    assert logger.update(16) is None
    now["t"] = 103.0
    assert logger.update(16) is None
    now["t"] = 105.0
    payload = logger.update(16)
    assert payload is not None and logger.written
    assert payload["num_envs"] == 16
    assert payload["env_steps"] == 48
    assert payload["env_steps_per_second"] == pytest.approx(48.0 / 5.0)
    assert payload["label"] == "MEASURED"
    assert path.is_file()
    import json

    loaded = json.loads(path.read_text())
    assert loaded["env_steps_per_second"] == pytest.approx(9.6)
    # late updates do not rewrite
    now["t"] = 200.0
    assert logger.update(16) is None
    with pytest.raises(ValueError):
        throughput_logging.ThroughputLogger(path, window_s=0.0, num_envs=1)
    with pytest.raises(ValueError):
        throughput_logging.ThroughputLogger(path, window_s=1.0, num_envs=0)


def test_gpu_contact_check_disables_cameras_by_default():
    source = (_V2 / "gpu_contact_check.py").read_text(encoding="utf-8")
    values = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "set_defaults":
            for kw in node.keywords:
                if kw.arg == "enable_cameras":
                    values.append(ast.literal_eval(kw.value))
    assert values == [False]


def test_gpu_contact_hook_pure_reject_mask():
    contact_hook = _load_file("_gpu_contact_hook_for_test", _V2 / "gpu_contact_check.py")
    import numpy as np

    got = contact_hook.contact_reject_mask([0.0, 0.5, 1.0, 1.01, 5.0], 1.0)
    assert got.dtype == bool
    np.testing.assert_array_equal(got, [True, True, True, False, False])
    with pytest.raises(ValueError):
        contact_hook.contact_reject_mask([float("nan")], 1.0)
    with pytest.raises(ValueError):
        contact_hook.contact_reject_mask([0.0], -1.0)


class _StubSimulationApp:
    def __init__(self, *, fail_close: bool = False):
        self.close_calls = 0
        self.fail_close = fail_close

    def close(self):
        self.close_calls += 1
        if self.fail_close:
            raise RuntimeError("close failed")


class _FlushSpy:
    def __init__(self):
        self.parts = []
        self.flushes = 0

    def write(self, text):
        self.parts.append(text)
        return len(text)

    def flush(self):
        self.flushes += 1

    @property
    def text(self):
        return "".join(self.parts)


def test_gpu_contact_guard_success_and_crash(tmp_path, monkeypatch):
    contact_hook = _load_file("_gpu_contact_guard_for_test", _V2 / "gpu_contact_check.py")
    import json

    app = _StubSimulationApp(fail_close=True)
    exits = []
    assert contact_hook.run_with_simulation_app(app, lambda: 5, crash_path=None, exit_fn=exits.append) == 5
    assert app.close_calls == 1 and exits == []

    out_spy, err_spy = _FlushSpy(), _FlushSpy()
    monkeypatch.setattr(sys, "stdout", out_spy)
    monkeypatch.setattr(sys, "stderr", err_spy)
    app_crash = _StubSimulationApp()
    exits_crash = []
    crash_path = tmp_path / "reachable" / "crash.json"

    def boom():
        raise ValueError("hook-boom")

    with pytest.raises(ValueError, match="hook-boom"):
        contact_hook.run_with_simulation_app(
            app_crash, boom, crash_path=crash_path, exit_fn=exits_crash.append
        )
    assert exits_crash == [3]
    assert app_crash.close_calls == 1
    assert out_spy.flushes >= 1 and err_spy.flushes >= 1
    assert "Traceback (most recent call last)" in err_spy.text
    assert "ValueError: hook-boom" in err_spy.text
    payload = json.loads(crash_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "cerberus.crash/1"
    assert payload["context"] == "gpu_contact_check"
    assert payload["status"] == "crashed"
    assert payload["exit_code"] == 3
    assert payload["error_type"] == "ValueError"
    assert payload["error"] == "hook-boom"
    assert "ValueError: hook-boom" in payload["traceback"]
