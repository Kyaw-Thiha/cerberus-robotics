"""CPU contract tests shared by all six algorithm adapters (pure python)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from policy.manipulation.algorithms.base import (
    _reset_for_tests,
    available_algorithms,
    get_algorithm,
)
from policy.manipulation.algorithms.dagger_student.adapter import build_distillation_cfg
from policy.manipulation.datasets.schema import REQUIRED_FIELDS, ManifestError

ROOT = Path(__file__).resolve().parents[4]
ADAPTERS = ("act", "diffusion_policy", "bc", "groot", "ppo_teacher", "dagger_student")


def tiny_manifest(**overrides):
    data = {
        "data_source": "scripted",
        "skill": "pick_place",
        "task": "go2_arx5_stack",
        "n_episodes": 1,
        "camera_keys": [],
        "image_shape": [],
        "fps": 20,
        "action_dim": 7,
        "obs_dim": 8,
        "success_only": True,
        "predicate_version": "pick_place_strict_v1",
        "created_with": "test",
    }
    data.update(overrides)
    return data


@pytest.fixture(autouse=True)
def _clean_registry():
    _reset_for_tests()
    yield
    _reset_for_tests()


def test_registry_contains_all_six_adapters():
    assert available_algorithms() == sorted(ADAPTERS)


@pytest.mark.parametrize("name", ADAPTERS)
def test_get_algorithm_returns_instance(name):
    algo = get_algorithm(name)
    assert algo.name == name
    described = algo.describe()
    assert described["name"] == name
    assert described["status"] == "UNVERIFIED"
    assert described["required_dataset_fields"] == list(REQUIRED_FIELDS)


@pytest.mark.parametrize("bad", ["", "unknown", "ppo", None])
def test_registry_has_no_silent_default(bad):
    with pytest.raises(ValueError):
        get_algorithm(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ADAPTERS)
def test_required_dataset_fields_present(name, tmp_path):
    algo = get_algorithm(name)
    manifest = tiny_manifest()
    for field in algo.required_dataset_fields():
        assert field in manifest
    cmd = algo.build_train_command(tmp_path / "ds", tmp_path / "out", {"manifest": manifest})
    assert isinstance(cmd, list) and all(isinstance(token, str) for token in cmd)


@pytest.mark.parametrize("name", ADAPTERS)
def test_build_train_command_is_deterministic_with_paths(name, tmp_path):
    algo = get_algorithm(name)
    manifest = tiny_manifest()
    dataset_path = tmp_path / "synthetic_dataset"
    out_dir = tmp_path / "run_out"
    cfg = {"manifest": manifest}
    cmd1 = algo.build_train_command(dataset_path, out_dir, cfg)
    cmd2 = algo.build_train_command(dataset_path, out_dir, cfg)
    assert cmd1 == cmd2
    joined = " ".join(cmd1)
    assert str(dataset_path) in joined
    assert str(out_dir) in joined
    assert cmd1[0] in {"lerobot-train", "python", "py", "uv"}


@pytest.mark.parametrize("name", ADAPTERS)
def test_refuses_manifest_without_data_source(name, tmp_path):
    algo = get_algorithm(name)
    bad = tiny_manifest()
    del bad["data_source"]
    with pytest.raises(ManifestError, match="data_source|missing required field"):
        algo.build_train_command(tmp_path / "ds", tmp_path / "out", {"manifest": bad})


@pytest.mark.parametrize("name", ADAPTERS)
def test_refuses_when_no_manifest_at_all(name, tmp_path):
    algo = get_algorithm(name)
    empty = tmp_path / "no_manifest_here"
    empty.mkdir()
    with pytest.raises(ManifestError, match="no manifest"):
        algo.build_train_command(empty, tmp_path / "out")


def test_lazy_imports_for_all_adapters():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from policy.manipulation.algorithms.base import available_algorithms, get_algorithm\n"
        "for name in available_algorithms():\n"
        "    algo = get_algorithm(name)\n"
        "    algo.describe()\n"
        "    algo.build_eval_policy('/tmp/ckpt')\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('torch', 'lerobot', 'isaaclab', 'isaaclab_arena', 'isaacsim', 'h5py', 'rsl_rl', 'robomimic', 'gr00t')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


@pytest.mark.parametrize("name", ADAPTERS)
def test_train_executes_through_injected_runner(name, tmp_path):
    algo = get_algorithm(name)
    calls = []

    def fake_run(argv, check):
        calls.append((argv, check))
        return "ok"

    result = algo.train(
        tmp_path / "ds",
        tmp_path / "out",
        {"manifest": tiny_manifest()},
        run=fake_run,
    )
    assert result == "ok"
    assert len(calls) == 1
    assert calls[0][0] == algo.build_train_command(tmp_path / "ds", tmp_path / "out", {"manifest": tiny_manifest()})
    assert calls[0][1] is True


def test_le_robot_adapters_use_module_command_with_policy_types(tmp_path):
    manifest = {"manifest": tiny_manifest()}
    act_cmd = get_algorithm("act").build_train_command(tmp_path / "d", tmp_path / "o", manifest)
    diff_cmd = get_algorithm("diffusion_policy").build_train_command(tmp_path / "d", tmp_path / "o", manifest)
    assert act_cmd[:3] == ["python", "-m", "lerobot.scripts.lerobot_train"]
    assert "--policy.type=act" in act_cmd
    assert diff_cmd[:3] == ["python", "-m", "lerobot.scripts.lerobot_train"]
    assert "--policy.type=diffusion" in diff_cmd


def test_lerobot_configs_use_071_trackio_flag(tmp_path):
    manifest = {"manifest": tiny_manifest()}
    for name in ("act", "diffusion_policy"):
        cmd = get_algorithm(name).build_train_command(tmp_path / "d", tmp_path / "o", manifest)
        assert "--trackio.enable=false" in cmd
        assert "--wandb.enable=false" not in cmd
        assert "--steps=100000" in cmd  # reduced schedule is a grid-config train_overrides option


def test_bc_uses_robomimic_workflow(tmp_path):
    cmd = get_algorithm("bc").build_train_command(tmp_path / "d", tmp_path / "o", {"manifest": tiny_manifest()})
    joined = " ".join(cmd)
    assert "scripts/imitation_learning/robomimic/train.py" in joined
    assert "--algo bc" in joined


def test_groot_flags_from_arena_docs(tmp_path):
    cmd = get_algorithm("groot").build_train_command(tmp_path / "d", tmp_path / "o", {"manifest": tiny_manifest()})
    joined = " ".join(cmd)
    assert "gr00t/experiment/launch_finetune.py" in joined
    assert "--base-model-path=nvidia/GR00T-N1.6-3B" in joined
    assert "--embodiment-tag=NEW_EMBODIMENT" in joined
    assert "--no-tune-llm" in joined
    assert "--tune-diffusion-model" in joined
    assert get_algorithm("groot").describe()["hardware_fit"] == "NOT RUN"


def test_dagger_distillation_cfg_builder_matches_rsl_rl_schema():
    cfg = build_distillation_cfg()
    assert cfg["student"]["hidden_dims"] == [512, 256, 128]
    assert cfg["teacher"]["activation"] == "elu"
    assert cfg["algorithm"]["class_name"] == "Distillation"
    assert cfg["policy"]["class_name"] == "StudentTeacher"
    assert cfg["obs_groups"] == {"student": ["policy"], "teacher": ["policy"]}
    for key in ("num_learning_epochs", "learning_rate", "gradient_length"):
        assert key in cfg["algorithm"]
    # isaaclab_rl 3.0 RslRlMLPModelCfg defaults + rsl_rl 5.5.1 resolve_class: model and
    # distribution class_name strings are rsl_rl class names, not configclass names.
    assert cfg["student"]["class_name"] == "MLPModel"
    assert cfg["teacher"]["class_name"] == "MLPModel"
    assert cfg["student"]["distribution_cfg"]["class_name"] == "GaussianDistribution"
    assert cfg["teacher"]["distribution_cfg"]["class_name"] == "GaussianDistribution"
    ref = ROOT.parent / "cerberus-robotics" / "data" / "ref" / "rsl_rl_5.5.1" / "rsl_rl"
    if ref.is_dir():
        assert "class MLPModel" in (ref / "models" / "mlp_model.py").read_text()
        assert "class GaussianDistribution" in (ref / "modules" / "distribution.py").read_text()


def test_teacher_and_student_configs_target_registered_rsl_rl_task():
    import yaml

    from policy.manipulation.algorithms.ppo_teacher import PpoTeacherAlgorithm
    from policy.manipulation.skills.articulated_open import register

    tasks = {
        task_id: {"env_cfg_entry_point": cfg_entry, "rsl_rl_cfg_entry_point": agent_entry}
        for task_id, _entry, cfg_entry, agent_entry in register.TASKS
    }
    cfg = PpoTeacherAlgorithm()._default_cfg
    assert cfg["task"] in tasks
    assert "rsl_rl_cfg_entry_point" in tasks[cfg["task"]]
    dagger_cfg = yaml.safe_load(
        (ROOT / "policy/manipulation/algorithms/dagger_student/config.yaml").read_text()
    )
    assert dagger_cfg["task"] == register.TASK_ID_DRAWER
    assert "rsl_rl_cfg_entry_point" in tasks[dagger_cfg["task"]]


def test_teacher_and_student_train_commands_omit_headless_flag(tmp_path):
    manifest = {
        "data_source": "scripted",
        "skill": "pick_place",
        "task": "go2_arx5_stack",
        "n_episodes": 1,
        "camera_keys": [],
        "image_shape": [],
        "fps": 20,
        "action_dim": 7,
        "obs_dim": 8,
        "success_only": True,
        "predicate_version": "pick_place_strict_v1",
        "created_with": "test",
    }
    for name in ("ppo_teacher", "dagger_student"):
        cmd = get_algorithm(name).build_train_command(
            tmp_path / "ds", tmp_path / "out", {"manifest": manifest}
        )
        assert "--headless" not in cmd, name  # Lab 3.0 train.py launcher has no --headless flag


def test_lerobot_policy_loader_supports_clone_without_make_policy_from_pretrained(monkeypatch):
    import types

    from policy.manipulation.algorithms.base import load_lerobot_policy

    calls = {}

    class FakeConfig:
        type = "act"

        @classmethod
        def from_pretrained(cls, path):
            calls["cfg_path"] = path
            return cls()

    class FakePolicy:
        @classmethod
        def from_pretrained(cls, path, config=None):
            calls["policy_path"] = path
            assert config is not None
            return cls()

        def eval(self):
            calls["eval"] = True
            return self

        def select_action(self, observation):
            return ("action", observation)

    def module(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    module("lerobot")
    module("lerobot.configs")
    module("lerobot.configs.policies", PreTrainedConfig=FakeConfig)
    module("lerobot.policies")
    module("lerobot.policies.factory", get_policy_class=lambda name: FakePolicy)
    act = load_lerobot_policy("/ckpt/pretrained_model")
    assert act({"observation.state": [0.0]}) == ("action", {"observation.state": [0.0]})
    assert calls == {"cfg_path": "/ckpt/pretrained_model", "policy_path": "/ckpt/pretrained_model", "eval": True}


def test_lerobot_policy_loader_wraps_processors_and_reset(monkeypatch):
    import types

    from policy.manipulation.algorithms.base import load_lerobot_policy

    events = []

    class FakeConfig:
        type = "act"

        @classmethod
        def from_pretrained(cls, path):
            return cls()

    class FakePolicy:
        @classmethod
        def from_pretrained(cls, path, config=None):
            return cls()

        def eval(self):
            return self

        def select_action(self, observation):
            events.append(("select", observation))
            return "raw"

        def reset(self):
            events.append(("reset",))

    def module(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    def load_processors(path):
        assert path == "/ckpt/p"
        return (lambda obs: {**obs, "pre": True}), lambda out: f"post({out})"

    module("lerobot")
    module("lerobot.configs")
    module("lerobot.configs.policies", PreTrainedConfig=FakeConfig)
    module("lerobot.policies")
    module("lerobot.policies.factory", get_policy_class=lambda name: FakePolicy)
    module(
        "lerobot.processor",
        load_pretrained_policy_processors=load_processors,
        policy_output_to_transition=lambda out: f"transition({out})",
        transition_to_policy_action=lambda tr: f"action({tr})",
    )
    act = load_lerobot_policy("/ckpt/p")
    assert act({"observation.state": [1.0]}) == "post(action(transition(raw)))"
    assert events[0] == ("select", {"observation.state": [1.0], "pre": True})
    act.reset()
    assert events[-1] == ("reset",)


def test_lazy_eval_policy_forwards_reset_only_after_load():
    from policy.manipulation.algorithms._lazy import LazyEvalPolicy

    calls = []

    class Loaded:
        def __call__(self, obs):
            return obs

        def reset(self):
            calls.append("reset")

    lazy = LazyEvalPolicy("ckpt", lambda path: Loaded())
    lazy.reset()  # nothing loaded yet -> no-op
    assert calls == []
    lazy({"x": 1})
    lazy.reset()
    assert calls == ["reset"]
