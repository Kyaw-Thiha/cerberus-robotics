"""CPU tests for the eval-only ACT temporal-ensembling option (fake ACT policy, no torch/lerobot needed)."""

from __future__ import annotations

import contextlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from policy.manipulation.eval import policy_loader
from scripts import eval_pick_place_vision as eval_cli


class FakeTemporalEnsembler:
    """Stateful stand-in for ACTTemporalEnsembler with the same constructor/update/reset API."""

    def __init__(self, temporal_ensemble_coeff: float, chunk_size: int) -> None:
        self.coeff = float(temporal_ensemble_coeff)
        self.chunk_size = int(chunk_size)
        self.state: np.ndarray | None = None
        self.updates = 0
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self.state = None

    def update(self, actions: np.ndarray) -> np.ndarray:
        self.updates += 1
        first = np.asarray(actions[0, 0], dtype=np.float32).copy()
        self.state = first if self.state is None else 0.5 * self.state + 0.5 * first
        return self.state[None, :].copy()


class FakeActPolicy:
    last_loaded: dict | None = None

    def __init__(self, config: SimpleNamespace) -> None:
        self.config = config
        self.predict_calls = 0
        self.select_action_calls = 0
        self.eval_called = False
        if getattr(config, "temporal_ensemble_coeff", None) is not None:
            self.temporal_ensembler = FakeTemporalEnsembler(
                config.temporal_ensemble_coeff, config.chunk_size
            )

    @classmethod
    def from_pretrained(cls, checkpoint, config=None):
        # Snapshot what the wrapper applied before constructing the policy/ensembler.
        cls.last_loaded = {
            "temporal_ensemble_coeff": config.temporal_ensemble_coeff,
            "n_action_steps": config.n_action_steps,
        }
        return cls(config)

    def eval(self):
        self.eval_called = True
        return self

    def predict_action_chunk(self, processed):
        self.predict_calls += 1
        values = np.asarray(processed["x"], dtype=np.float32)
        batch = values.shape[0]
        out = np.zeros((batch, self.config.chunk_size, 7), dtype=np.float32)
        for b in range(batch):
            v = float(values[b, 0])
            for t in range(self.config.chunk_size):
                out[b, t, 0] = v * 10.0 + t
                out[b, t, 1] = v
        return out

    def select_action(self, processed):
        self.select_action_calls += 1
        return self.predict_action_chunk(processed)[:, 0, :]


class FakePreTrainedConfig:
    @classmethod
    def from_pretrained(cls, path):
        return SimpleNamespace(
            type="act", n_obs_steps=1, n_action_steps=40, chunk_size=4, temporal_ensemble_coeff=None
        )


def _install_fake_backends(monkeypatch, *, with_lerobot: bool = False) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: contextlib.nullcontext()
    fake_torch.is_tensor = lambda value: False
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    if not with_lerobot:
        return
    lerobot = types.ModuleType("lerobot")
    configs = types.ModuleType("lerobot.configs")
    policies_cfg = types.ModuleType("lerobot.configs.policies")
    policies_cfg.PreTrainedConfig = FakePreTrainedConfig
    policies = types.ModuleType("lerobot.policies")
    factory = types.ModuleType("lerobot.policies.factory")
    factory.get_policy_class = lambda name: FakeActPolicy
    processor = types.ModuleType("lerobot.processor")
    processor.load_pretrained_policy_processors = lambda path: (lambda x: x, lambda x: x)
    lerobot.configs = configs
    lerobot.policies = policies
    lerobot.processor = processor
    configs.policies = policies_cfg
    policies.factory = factory
    for name, module in {
        "lerobot": lerobot,
        "lerobot.configs": configs,
        "lerobot.configs.policies": policies_cfg,
        "lerobot.policies": policies,
        "lerobot.policies.factory": factory,
        "lerobot.processor": processor,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _inject_fake(wrapper: policy_loader.LeRobotEvalPolicy, policy: FakeActPolicy) -> None:
    wrapper._loaded = True
    wrapper._policy = policy
    wrapper._policy_type = "act"
    wrapper._n_obs_steps = 1
    wrapper._n_action_steps = int(policy.config.n_action_steps)
    wrapper._preprocess = lambda obs: {"x": obs["x"]}
    wrapper._postprocess_action = lambda raw: np.asarray(raw, dtype=np.float32)


def test_temporal_coeff_validation():
    assert policy_loader.validate_temporal_ensemble_coeff(None) is None
    assert policy_loader.validate_temporal_ensemble_coeff(0.01) == 0.01
    for bad in (float("nan"), float("inf"), True, "0.01"):
        with pytest.raises(ValueError):
            policy_loader.validate_temporal_ensemble_coeff(bad)


def test_flag_off_keeps_existing_chunk_and_select_action(monkeypatch):
    _install_fake_backends(monkeypatch)
    wrapper = policy_loader.LeRobotEvalPolicy("unused-ckpt", "vision")
    config = SimpleNamespace(type="act", n_obs_steps=1, n_action_steps=2, chunk_size=4,
                             temporal_ensemble_coeff=None)
    policy = FakeActPolicy(config)
    _inject_fake(wrapper, policy)
    obs = {"x": np.array([[1.0], [2.0]], dtype=np.float32)}

    chunk = wrapper.predict_action_chunk(obs)
    assert chunk.shape == (2, 2, 7)
    assert chunk[0, :, 0] == pytest.approx([10.0, 11.0])
    assert chunk[1, :, 0] == pytest.approx([20.0, 21.0])
    action = wrapper.select_action(obs)
    assert action.shape == (2, 7)
    assert action[:, 0] == pytest.approx([10.0, 20.0])
    assert policy.select_action_calls == 1
    assert not hasattr(policy, "temporal_ensembler")
    assert wrapper._temporal_ensemblers == {}


def test_flag_on_sets_config_before_load_and_resets_per_slot(monkeypatch, tmp_path):
    _install_fake_backends(monkeypatch, with_lerobot=True)
    wrapper = policy_loader.LeRobotEvalPolicy(
        tmp_path / "ckpt" / "pretrained_model", "vision", temporal_ensemble_coeff=0.01
    )
    wrapper._ensure_loaded()
    assert FakeActPolicy.last_loaded == {"temporal_ensemble_coeff": 0.01, "n_action_steps": 1}
    policy = wrapper._policy
    assert policy.config.temporal_ensemble_coeff == 0.01
    assert policy.config.n_action_steps == 1
    assert policy.config.chunk_size == 4
    assert wrapper._n_action_steps == 1
    assert hasattr(policy, "temporal_ensembler")
    wrapper._preprocess = lambda obs: {"x": obs["x"]}
    wrapper._postprocess_action = lambda raw: np.asarray(raw, dtype=np.float32)

    obs1 = {"x": np.array([[1.0], [2.0]], dtype=np.float32)}
    obs2 = {"x": np.array([[3.0], [4.0]], dtype=np.float32)}

    out1 = wrapper.predict_action_chunk(obs1)
    assert out1.shape == (2, 1, 7)
    assert out1[0, 0, 0] == pytest.approx(10.0)
    assert out1[1, 0, 0] == pytest.approx(20.0)
    assert len(wrapper._temporal_ensemblers) == 2
    assert wrapper._temporal_ensemblers[0] is not wrapper._temporal_ensemblers[1]

    out2 = wrapper.predict_action_chunk(obs2)
    assert out2[0, 0, 0] == pytest.approx(20.0)  # 0.5*10 + 0.5*30
    assert out2[1, 0, 0] == pytest.approx(30.0)  # 0.5*20 + 0.5*40
    assert wrapper._temporal_ensemblers[0].updates == 2
    assert wrapper._temporal_ensemblers[1].updates == 2
    assert policy.temporal_ensembler.updates == 0  # the shared policy ensembler is not used

    wrapper.reset_slots([0], [9999])
    assert wrapper._temporal_ensemblers[0].reset_calls == 1
    assert wrapper._temporal_ensemblers[1].reset_calls == 0

    out3 = wrapper.predict_action_chunk(obs2)
    assert out3[0, 0, 0] == pytest.approx(30.0)  # slot 0 restarts from obs2
    assert out3[1, 0, 0] == pytest.approx(35.0)  # slot 1 keeps its blended state
    assert wrapper._temporal_ensemblers[0].updates == 3
    assert wrapper._temporal_ensemblers[1].updates == 3

    action = wrapper.select_action(obs1)
    assert action.shape == (2, 7)


def test_cli_temporal_flag_requires_learned_policy_and_finite_coeff():
    with pytest.raises(eval_cli.EvalCliError, match="only supported"):
        eval_cli.main([
            "--dataset", "missing", "--policy", "scripted_expert", "--temporal-ensemble-coeff", "0.01",
        ])
    with pytest.raises(eval_cli.EvalCliError, match="finite"):
        eval_cli.main([
            "--dataset", "missing", "--policy", "learned", "--temporal-ensemble-coeff", "nan",
        ])


def test_eval_n_action_steps_is_explicit_config_and_changes_policy_calls():
    import math

    from policy.manipulation.eval import rollout

    assert policy_loader.default_eval_n_action_steps() == 40
    with pytest.raises(policy_loader.PolicyLoadError, match="n_action_steps"):
        policy_loader.validate_n_action_steps(0)
    with pytest.raises(policy_loader.PolicyLoadError, match="chunk_size"):
        policy_loader.validate_n_action_steps(5, chunk_size=4)

    class TinyEnv:
        num_envs = 1

        def __init__(self):
            self.step_count = 0

        def _obs(self):
            b = 1
            return {
                "joint_pos": np.zeros((b, 20), dtype=np.float32),
                "gripper_pos": np.zeros((b, 2), dtype=np.float32),
                "eef_pos": np.zeros((b, 3), dtype=np.float32),
                "eef_quat": np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (b, 1)),
                "cube_pose": np.zeros((b, 7), dtype=np.float32),
                "plate_pose": np.zeros((b, 7), dtype=np.float32),
                "cube_pos": np.zeros((b, 3), dtype=np.float32),
                "cube_vel": np.zeros((b, 3), dtype=np.float32),
                "eef_pos": np.zeros((b, 3), dtype=np.float32),
                "gripper_closed": np.zeros(b, dtype=bool),
                "gripper_contact": np.zeros(b, dtype=bool),
                "plate_center": np.zeros((b, 3), dtype=np.float32),
                "plate_half_extents": np.full((b, 2), 0.05, dtype=np.float32),
                "done": np.zeros(b, dtype=bool),
            }

        def reset_slots(self, slots, seeds):
            self.step_count = 0
            return self._obs()

        def step(self, actions):
            self.step_count += 1
            obs = self._obs()
            obs["done"] = np.full(1, self.step_count >= 10, dtype=bool)
            return obs

    class ChunkPolicy:
        def __init__(self, n):
            self.n = n
            self.calls = 0

        def __call__(self, obs):
            self.calls += 1
            return np.zeros((1, self.n, 7), dtype=np.float32)

    calls = {}
    for n in (2, 5):
        policy = ChunkPolicy(n)
        rollout.run_rollout(TinyEnv(), policy, [1], max_episode_steps=10, obs_variant="privileged")
        calls[n] = policy.calls
        assert policy.calls == math.ceil(10 / n)
    assert calls[2] > calls[5]
