"""CPU-torch tests for the whole-body two-head PPO, runner, restart, smoke and CLI helpers."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn


def _install_stubs():
    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = types.ModuleType("rsl_rl")
        utils = types.ModuleType("rsl_rl.utils")
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}[name.lower()]()
        utils.resolve_optimizer = lambda name: torch.optim.Adam
        utils.reduce_gradients_in_buckets = lambda *args, **kwargs: None
        env_mod = types.ModuleType("rsl_rl.env")
        env_mod.VecEnv = type("VecEnv", (), {})
        runners = types.ModuleType("rsl_rl.runners")

        class OnPolicyRunner:
            @staticmethod
            def _configure_multi_gpu(runner_obj):
                runner_obj.is_distributed = False
                runner_obj.gpu_world_size = 1
                runner_obj.gpu_global_rank = 0

        runners.OnPolicyRunner = OnPolicyRunner
        logger_mod = types.ModuleType("rsl_rl.utils.logger")
        logger_mod.Logger = type("Logger", (), {})
        rsl.utils = utils
        rsl.env = env_mod
        rsl.runners = runners
        sys.modules.update(
            {
                "rsl_rl": rsl,
                "rsl_rl.utils": utils,
                "rsl_rl.env": env_mod,
                "rsl_rl.runners": runners,
                "rsl_rl.utils.logger": logger_mod,
            }
        )
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = types.ModuleType("lejepa")
        univ = types.ModuleType("lejepa.univariate")

        class EppsPulley(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        univ.EppsPulley = EppsPulley
        mult = types.ModuleType("lejepa.multivariate")

        class SlicingUnivariateTest(nn.Module):
            def __init__(self, univariate_test=None, num_slices=512, **kwargs):
                super().__init__()
                self.univariate_test = univariate_test if univariate_test is not None else EppsPulley()
                self.register_buffer("global_step", torch.tensor(0.0))

            def forward(self, x):
                return torch.zeros((), device=x.device)

        mult.SlicingUnivariateTest = SlicingUnivariateTest
        lej.univariate = univ
        lej.multivariate = mult
        sys.modules.update(
            {"lejepa": lej, "lejepa.univariate": univ, "lejepa.multivariate": mult}
        )


_install_stubs()

from policy.locomotion.jeplo_layout.whole_body_layout import (
    joint_body_layout,
)
from policy.locomotion.plugins.jeplo_lab3.rl import (
    train_whole_body as train,
)
from policy.locomotion.plugins.jeplo_lab3.rl import (
    whole_body_runner as wb_runner,
)
from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_algorithm import (
    WholeBodyPPO,
    WholeBodyRolloutStorage,
)
from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_policy import (
    WholeBodyActorCritic,
    WholeBodySharedMLP,
)
from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_runner import (
    WholeBodyRunner,
)


class FakeWholeBodyEnv:
    """Unwrapped toy whole-body env: 18 actions, two reward heads, depth, stages, quick test."""

    def __init__(self, num_envs: int, layout, seed: int = 0, depth_shape=(2, 25, 60)):
        self.num_envs = int(num_envs)
        self.num_actions = 18
        self.layout = layout
        self.obs_dim = layout.total_obs_dim
        self.depth_shape = tuple(depth_shape)
        self.device = torch.device("cpu")
        self.cfg = types.SimpleNamespace(num_envs=self.num_envs)
        self.common_step_counter = 0
        self._gen = torch.Generator().manual_seed(seed)
        self._obs = torch.randn(self.num_envs, self.obs_dim, generator=self._gen) * 0.2
        self._depth = torch.zeros(self.num_envs, *self.depth_shape)
        self.stage_calls = []
        self.quick_test_groups = torch.full((self.num_envs,), -1, dtype=torch.long)
        self._in_quick_test = False
        self.done_every = 0
        self.fall = torch.zeros(self.num_envs, dtype=torch.bool)
        self.extra_log = {"reward/pose": 0.5}
        self.hand_pos_err = 0.11
        self.hand_rot_err = 0.3
        self.step_fail_after = 0
        self._step_calls = 0

    def _obs_dict(self, include_depth=True):
        out = {"policy": self._obs.clone()}
        if include_depth:
            out["depth"] = self._depth.clone()
        return out

    def get_observations(self):
        return self._obs_dict()

    def step(self, actions):
        actions = actions.detach().to("cpu")
        self._step_calls += 1
        if self.step_fail_after and self._step_calls >= self.step_fail_after:
            raise RuntimeError("injected env failure")
        self.hand_pos_err *= 0.995
        self.common_step_counter += 1
        noise = torch.randn(self.num_envs, self.obs_dim, generator=self._gen) * 0.005
        if not self._in_quick_test:
            self._obs = 0.95 * self._obs + 0.02 * noise
        heads = torch.stack([0.1 * torch.ones(self.num_envs), 0.05 * torch.ones(self.num_envs)], dim=-1)
        dones = torch.zeros(self.num_envs)
        if self.done_every and self.common_step_counter % self.done_every == 0:
            dones[:] = 1.0
            self._obs[:] = torch.randn(self.num_envs, self.obs_dim, generator=self._gen) * 0.2
        extras = {
            "reward_heads": heads,
            "time_outs": dones.clone(),
            "log": dict(self.extra_log),
        }
        return self._obs_dict(), heads.sum(dim=-1), dones, extras

    def set_stage(self, name, disturb):
        self.stage_calls.append((name, bool(disturb)))

    def begin_quick_test(self, n_per_group):
        self._in_quick_test = True
        n = min(int(n_per_group), self.num_envs // 3)
        groups = torch.full((self.num_envs,), -1, dtype=torch.long)
        groups[:n] = 0
        groups[n : 2 * n] = 1
        groups[2 * n : 3 * n] = 2
        self.quick_test_groups = groups

    def end_quick_test(self):
        self._in_quick_test = False
        self.quick_test_groups = torch.full((self.num_envs,), -1, dtype=torch.long)

    def fall_mask(self):
        return self.fall.clone()

    def hand_error(self):
        pos = torch.full((self.num_envs,), float(self.hand_pos_err))
        rot = torch.full((self.num_envs,), float(self.hand_rot_err))
        return pos, rot

    def hand_state(self):
        return torch.zeros(self.num_envs, 3), torch.zeros(self.num_envs, 4)


class EnvWrapper:
    """Only exposes step, get_observations, num_envs, device, unwrapped (as the real wrapper)."""

    def __init__(self, unwrapped):
        self._unwrapped = unwrapped
        self.num_envs = unwrapped.num_envs
        self.device = unwrapped.device

    @property
    def unwrapped(self):
        return self._unwrapped

    def get_observations(self):
        return self._unwrapped.get_observations()

    def step(self, actions):
        return self._unwrapped.step(actions)


def _task_cfg(network: str) -> dict:
    return {
        "name": f"test_{network}",
        "switches": {
            "network": network,
            "terrain_sensor": "lidar" if network == "jeplo_cts" else "none",
        },
        "observation": {"history_length": 10 if network == "jeplo_cts" else 5, "nominal_base_height_m": 0.38},
        "stages": {
            "order": ["short", "slow", "reach", "full"],
            "advance_no_fall_rate": 0.90,
            "max_stage_time_h": 1.2,
            "full_disturbance_start_fraction": 2.0 / 3.0,
        },
    }


def _train_cfg(network: str) -> dict:
    name = "joint_body_v1" if network == "jeplo_cts" else "joint_body_debug"
    cfg = train.load_training_config(name)
    cfg["training"].update(
        {
            "num_envs": 8,
            "num_steps_per_env": 4,
            "iterations": 3,
            "save_interval": 100,
            "export_onnx_on_save": False,
        }
    )
    cfg["algorithm"].update(
        {
            "num_learning_epochs": 2,
            "num_mini_batches": 2,
            "critic_only_updates": 2,
            "schedule": "fixed",
        }
    )
    if network == "jeplo_cts":
        cfg["policy"].update(
            {"actor_hidden_dims": [32, 16], "critic_trunk_dims": [32, 16], "critic_branch_dims": [16]}
        )
    cfg["estimator"].update({"sigreg_num_slices": 32, "num_learning_epochs": 1, "num_mini_batches": 1})
    cfg["run"]["quick_test_minutes"] = 100000
    cfg["_smoke"] = True
    return cfg


def _make_runner(tmp_path, network, *, stage="short", env=None, seed=0, time_budget_s=None, max_minutes=None):
    task_cfg = _task_cfg(network)
    layout = joint_body_layout(history_length=task_cfg["observation"]["history_length"])
    if env is None:
        raw = FakeWholeBodyEnv(8, layout, seed=seed)
        raw.done_every = 4
        env = EnvWrapper(raw)
    runner = WholeBodyRunner(
        env,
        _train_cfg(network),
        task_cfg,
        log_dir=str(tmp_path / "log"),
        device="cpu",
        stage=stage,
        time_budget_s=time_budget_s,
        max_minutes=max_minutes,
    )
    return runner, env, layout, task_cfg


def _fill_rollout(alg, obs_dim, hf_dim, steps, seed=0):
    gen = torch.Generator().manual_seed(seed)
    obs = torch.randn(alg.num_envs, obs_dim, generator=gen) * 0.2
    hf = torch.randn(alg.num_envs, hf_dim, generator=gen)
    for _ in range(steps):
        with torch.no_grad():
            alg.act(obs, hf)
            alg.transition.rewards = torch.stack(
                [torch.full((alg.num_envs,), 0.2), torch.full((alg.num_envs,), 0.1)], dim=-1
            )
            alg.transition.dones = torch.zeros(alg.num_envs)
            alg.storage.add_transitions(alg.transition)
            alg.transition.clear()
    with torch.no_grad():
        alg.compute_returns(obs, hf)


def test_unknown_kwargs_raise():
    with pytest.raises(TypeError):
        WholeBodyActorCritic(bogus=1)
    with pytest.raises(TypeError):
        WholeBodySharedMLP(bogus=1)
    layout = joint_body_layout()
    policy = WholeBodyActorCritic(layout=layout, actor_hidden_dims=(8,), critic_trunk_dims=(8,), critic_branch_dims=(8,))
    storage = WholeBodyRolloutStorage(4, 4, 1, [layout.total_obs_dim], [1], [18])
    with pytest.raises(TypeError):
        WholeBodyPPO(policy, storage, num_envs=4, bogus=1)


def test_value_heads_receive_only_their_own_reward():
    storage = WholeBodyRolloutStorage(4, 4, 3, [5], [2], [2], num_heads=2, device="cpu")
    gen = torch.Generator().manual_seed(0)
    rewards = torch.randn(3, 4, 2, generator=gen)

    def returns_for(reward_tensor, values_tensor, last_values):
        storage.rewards[:] = reward_tensor
        storage.values[:] = values_tensor
        storage.dones.zero_()
        storage.compute_returns(last_values, 0.99, 0.95, normalize_advantage=False)
        return storage.returns.clone()

    zeros = torch.zeros(3, 4, 2)
    baseline = returns_for(rewards, zeros, torch.zeros(4, 2))
    one_zero = rewards.clone()
    one_zero[..., 1] = 0.0
    out = returns_for(one_zero, zeros, torch.zeros(4, 2))
    assert torch.all(out[..., 1] == 0.0)
    assert torch.equal(out[..., 0], baseline[..., 0])

    values = torch.randn(3, 4, 2, generator=gen) * 0.3
    last_values = torch.randn(4, 2, generator=gen) * 0.3
    base_v = returns_for(rewards, values, last_values)
    changed_head1 = rewards.clone()
    changed_head1[..., 1] += 5.0
    out_v = returns_for(changed_head1, values, last_values)
    assert torch.allclose(out_v[..., 0], base_v[..., 0], atol=1e-6)
    assert not torch.allclose(out_v[..., 1], base_v[..., 1])


def test_critic_only_first_ten_updates_then_actor_and_encoders_change_lr_fixed():
    layout = joint_body_layout()
    policy = WholeBodyActorCritic(
        layout=layout,
        actor_hidden_dims=(32, 16),
        critic_trunk_dims=(32, 16),
        critic_branch_dims=(16,),
    )
    storage = WholeBodyRolloutStorage(
        num_envs=8,
        teacher_num_envs=6,
        num_transitions_per_env=2,
        obs_shape=[layout.total_obs_dim],
        high_feature_shape=[512],
        actions_shape=[18],
        device="cpu",
    )
    alg = WholeBodyPPO(
        policy,
        storage,
        num_envs=8,
        num_learning_epochs=1,
        num_mini_batches=2,
        student_env_ratio=0.25,
        warmup_iters=(0, 0),
        schedule="adaptive",
        desired_kl=100.0,
        critic_only_updates=10,
        learning_rate=3e-4,
        student_encoder_learning_rate=2e-4,
    )
    watched = ("actor.", "proprio_hist_encoder.", "height_map_encoder.", "priv_encoder.", "student_encoder.")
    before = {
        key: value.clone()
        for key, value in policy.state_dict().items()
        if key.startswith(watched) or key == "std"
    }
    critic_before = {key: value.clone() for key, value in policy.state_dict().items() if key.startswith("critic")}
    initial_lr = alg.optimizer.param_groups[0]["lr"]
    for i in range(10):
        _fill_rollout(alg, layout.total_obs_dim, 512, 2, seed=i)
        metrics = alg.update()
        assert metrics["critic_only"] == 1.0
        assert alg.learning_rate == pytest.approx(initial_lr)
        assert alg.optimizer.param_groups[0]["lr"] == pytest.approx(initial_lr)
    after_ten = policy.state_dict()
    for key, value in before.items():
        assert torch.equal(value, after_ten[key]), f"{key} changed during critic-only update"
    assert any(not torch.equal(critic_before[k], after_ten[k]) for k in critic_before)

    _fill_rollout(alg, layout.total_obs_dim, 512, 2, seed=11)
    metrics = alg.update()
    assert metrics["critic_only"] == 0.0
    after = policy.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("actor."))
    assert not torch.equal(before["std"], after["std"])
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("proprio_hist_encoder."))
    assert not torch.equal(
        before["student_encoder.proprio_encoder.0.weight"], after["student_encoder.proprio_encoder.0.weight"]
    )


def test_wrapper_methods_resolved_once_and_missing_raises(tmp_path):
    layout = joint_body_layout(history_length=5)
    raw = FakeWholeBodyEnv(8, layout)
    wrapper = EnvWrapper(raw)
    runner = WholeBodyRunner(wrapper, _train_cfg("shared_mlp"), _task_cfg("shared_mlp"), log_dir=str(tmp_path))
    assert runner._unwrapped is raw

    missing = FakeWholeBodyEnv(8, layout)
    missing.fall_mask = None
    with pytest.raises(AttributeError, match="fall_mask"):
        WholeBodyRunner(
            EnvWrapper(missing), _train_cfg("shared_mlp"), _task_cfg("shared_mlp"), log_dir=str(tmp_path)
        )

    no_depth = FakeWholeBodyEnv(8, joint_body_layout())
    no_depth._obs_dict = lambda include_depth=False: {"policy": no_depth._obs.clone()}
    no_depth.get_observations = lambda: {"policy": no_depth._obs.clone()}
    with pytest.raises(RuntimeError, match="depth"):
        WholeBodyRunner(EnvWrapper(no_depth), _train_cfg("jeplo_cts"), _task_cfg("jeplo_cts"), log_dir=str(tmp_path))


@pytest.mark.parametrize("network", ["jeplo_cts", "shared_mlp"])
def test_onnx_export_deep_copies_and_restores_train_mode(tmp_path, monkeypatch, network):
    runner, _, _, _ = _make_runner(tmp_path, network, stage="short")
    runner.policy.train()
    captured = {}

    def fake_export(model, args, path, **kwargs):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"onnx")
        captured["model"] = model

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    runner.export_policy_onnx(str(tmp_path / "exported"))
    exported_model = captured["model"]
    live_ids = {id(p) for p in runner.policy.parameters()}
    exported_ids = {id(p) for p in exported_model.parameters()}
    assert live_ids.isdisjoint(exported_ids)
    assert exported_model.training is False
    assert runner.policy.training is True
    assert all(p.device.type == "cpu" for p in exported_model.parameters())


class RecordingClock:
    def __init__(self, stage="short"):
        self.stage = stage
        self.dts = []
        self.observed = []

    def step(self, dt_s):
        self.dts.append(float(dt_s))
        return False

    def observe_quick_test(self, rates):
        self.observed.append(list(rates))
        return False

    def disturbances_allowed(self):
        return False

    def to_dict(self):
        return {
            "stage": self.stage,
            "elapsed_stage_s": 0.0,
            "elapsed_total_s": sum(self.dts),
            "time_budget_s": None,
        }


def test_short_run_never_changes_stage_and_long_steps_clock_once_per_update(tmp_path):
    clock = RecordingClock("short")
    runner, _, _, _ = _make_runner(tmp_path / "s", "shared_mlp", stage="short")
    runner.stage_clock = clock
    runner.stage_log = [{"stage": "short"}]
    runner.learn(3)
    runner.quick_test()
    assert len(clock.dts) == 0
    assert len(clock.observed) == 0
    assert runner.stage_clock.stage == "short"

    clock_long = RecordingClock("slow")
    long_runner, _, _, _ = _make_runner(tmp_path / "l", "shared_mlp", stage="long")
    long_runner.stage_clock = clock_long
    long_runner.stage_log = [{"stage": "slow"}]
    long_runner.learn(2)
    assert len(clock_long.dts) == 2
    assert all(dt >= 0.0 for dt in clock_long.dts)
    long_runner.quick_test()
    assert len(clock_long.observed) == 1


@pytest.mark.parametrize("network", ["jeplo_cts", "shared_mlp"])
def test_mock_rollout_three_updates_two_stages_quick_test_metrics_save_reload_continue(
    tmp_path, monkeypatch, network
):
    monkeypatch.setattr(wb_runner, "QUICK_TEST_DURATION_S", 0.1)
    monkeypatch.setattr(wb_runner, "QUICK_TEST_ERROR_WINDOW_S", 0.04)
    runner, env, layout, task_cfg = _make_runner(tmp_path, network, stage="long")
    est_before = (
        {k: v.clone() for k, v in runner._estimator.state_dict().items()}
        if runner._estimator is not None
        else None
    )

    runner.learn(1)
    record = runner.quick_test()
    assert all(len(group) > 0 for group in [record["groups"]])
    assert record["rates"] == [1.0, 1.0, 1.0]
    for group in record["groups"]:
        assert group["median_pos_error_m"] is not None
        assert group["median_rot_error_rad"] == pytest.approx(0.3)
    runner.learn(2)

    assert runner.alg.updates_done == 3
    assert runner.current_learning_iteration == 3
    assert all(torch.isfinite(torch.tensor(float(v))) for v in runner.last_loss_dict.values())
    assert env.unwrapped.stage_calls[0] == ("slow", False)
    assert ("reach", False) in env.unwrapped.stage_calls
    stages = [entry["stage"] for entry in runner.stage_log]
    assert stages[0] == "slow" and "reach" in stages

    quick_jsonl = Path(runner.log_dir) / "quick_tests.jsonl"
    lines = [json.loads(line) for line in quick_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and lines[0]["groups"][0]["n"] == 2
    for group in lines[0]["groups"]:
        assert 0.0 <= group["wilson_low"] <= group["no_fall_rate"] <= group["wilson_high"] <= 1.0
        assert "median_pos_error_m" in group and "median_rot_error_rad" in group

    metrics_lines = [
        json.loads(line)
        for line in (Path(runner.log_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metrics_lines) == 3
    for record in metrics_lines:
        for key in (
            "wall_time_s",
            "stage",
            "disturb",
            "learning_rate",
            "losses",
            "mean_episode_length",
            "no_fall_share",
            "mean_reward_loco",
            "mean_reward_hand",
            "median_hand_pos_error_m",
            "median_hand_rot_error_rad",
            "extras_log",
        ):
            assert key in record, key
        assert "reward/pose" in record["extras_log"]
        assert record["mean_episode_length"] > 0
        assert 0.0 <= record["no_fall_share"] <= 1.0
        assert record["mean_reward_loco"] > record["mean_reward_hand"]
    if est_before is not None:
        for key, value in est_before.items():
            assert torch.equal(value, runner._estimator.state_dict()[key]), f"estimator changed: {key}"

    ckpt = runner.last_checkpoint
    assert ckpt and Path(ckpt).is_file()
    info_path = Path(ckpt).with_suffix(".info.yaml")
    info_text = info_path.read_text(encoding="utf-8")
    for needle in ("robot: go2_arx5", "rate_hz: 50", "licence: GPL-3.0", "config_hash:", "joint1"):
        assert needle in info_text

    reloaded, _, _, _ = _make_runner(tmp_path / "reload", network, stage="short")
    reloaded.load(ckpt, load_optimizer=True)
    assert reloaded.current_learning_iteration == 3
    assert reloaded.alg.updates_done == 3
    reloaded.learn(1)
    assert reloaded.current_learning_iteration == 4
    assert all(torch.isfinite(torch.tensor(float(v))) for v in reloaded.last_loss_dict.values())
    for param in reloaded.policy.parameters():
        assert torch.isfinite(param).all()


def test_injected_nan_restarts_once_from_pre_first_update_checkpoint_and_divides_student_lr(tmp_path):
    runner, _, _, _ = _make_runner(tmp_path, "jeplo_cts", stage="short")
    runner.save_interval = 100
    original_update = runner.alg.update
    calls = {"n": 0}

    def patched_update():
        result = original_update()
        calls["n"] += 1
        if calls["n"] == 2:
            result = dict(result)
            result["value"] = float("nan")
        return result

    runner.alg.update = patched_update
    old_lr = float(runner.alg.optimizer.param_groups[0]["lr"])
    old_student_lr = float(runner.alg.optimizer_student_encoder.param_groups[0]["lr"])
    runner.learn(4)

    assert (Path(runner.log_dir) / "model_0.pt").is_file()
    assert runner.restart_count == 1
    assert len(runner.restart_events) == 1
    event = runner.restart_events[0]
    assert event["reason"] == "nan"
    assert Path(event["from_checkpoint"]).name == "model_0.pt"
    assert event["new_learning_rate"] == pytest.approx(old_lr / 3.0)
    assert event["new_student_encoder_learning_rate"] == pytest.approx(old_student_lr / 3.0)
    assert runner.alg.learning_rate == pytest.approx(old_lr / 3.0)
    for group in runner.alg.optimizer.param_groups:
        assert group["lr"] == pytest.approx(old_lr / 3.0)
    for group in runner.alg.optimizer_student_encoder.param_groups:
        assert group["lr"] == pytest.approx(old_student_lr / 3.0)
    assert all(torch.isfinite(p).all() for p in runner.policy.parameters())


def test_resume_stage_long_from_short_checkpoint_starts_fresh_slow_clock(tmp_path):
    short_runner, _, _, _ = _make_runner(tmp_path / "short", "shared_mlp", stage="short")
    short_runner.learn(1)
    ckpt = short_runner.last_checkpoint
    assert torch.load(ckpt, map_location="cpu", weights_only=False)["run_stage"] == "short"

    long_runner, _, _, _ = _make_runner(
        tmp_path / "long", "shared_mlp", stage="long", time_budget_s=7200.0
    )
    long_runner.load(ckpt, load_optimizer=True)
    assert long_runner.stage_clock.stage == "slow"
    assert long_runner.stage_clock.elapsed_total_s == 0.0
    assert long_runner.stage_clock.time_budget_s == 7200.0
    assert long_runner.stage_log[0]["stage"] == "slow"


def test_resume_long_from_long_checkpoint_restores_clock_and_remaining_budget(tmp_path):
    runner, _, _, _ = _make_runner(tmp_path / "a", "shared_mlp", stage="long", time_budget_s=100.0)
    runner.stage_clock.step(40.0)
    runner.stage_clock.observe_quick_test([1.0, 1.0, 1.0])  # slow -> reach
    runner._sync_stage()
    runner._save_checkpoint("model_5.pt")
    ckpt = runner.last_checkpoint
    loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert loaded["run_stage"] == "long"
    assert loaded["curriculum_state"]["stage_clock"]["elapsed_total_s"] == pytest.approx(40.0)

    resumed, _, _, _ = _make_runner(tmp_path / "b", "shared_mlp", stage="long", time_budget_s=100.0)
    resumed.load(ckpt, load_optimizer=True)
    assert resumed.stage_clock.stage == "reach"
    assert resumed.stage_clock.elapsed_total_s == pytest.approx(40.0)
    assert resumed.stage_clock.time_budget_s == pytest.approx(100.0)
    assert resumed.max_minutes == pytest.approx(1.0)

    # The queue gives a retry less time than the saved budget has left: the shorter limit wins.
    late, _, _, _ = _make_runner(tmp_path / "c", "shared_mlp", stage="long", time_budget_s=30.0)
    late.load(ckpt, load_optimizer=True)
    assert late.max_minutes == pytest.approx(0.5)
    assert late.stage_clock.time_budget_s == pytest.approx(70.0)


def test_rollback_keeps_clock_and_deadline(tmp_path):
    runner, _, _, _ = _make_runner(
        tmp_path, "shared_mlp", stage="long", time_budget_s=100.0, max_minutes=100.0 / 60.0
    )
    runner.stage_clock.step(40.0)
    runner._save_checkpoint("model_5.pt")
    runner.stage_clock.step(20.0)
    clock = runner.stage_clock
    assert runner._handle_failure(nan=True, collapse=False)
    assert runner.stage_clock is clock and clock.elapsed_total_s == pytest.approx(60.0)
    assert runner.max_minutes == pytest.approx(100.0 / 60.0)


def test_short_stage_quick_test_at_quarter_and_end_errors_in_result(tmp_path, monkeypatch):
    monkeypatch.setattr(wb_runner, "QUICK_TEST_DURATION_S", 0.1)
    monkeypatch.setattr(wb_runner, "QUICK_TEST_ERROR_WINDOW_S", 0.04)
    task_cfg = _task_cfg("shared_mlp")
    layout = joint_body_layout(history_length=5)
    raw = FakeWholeBodyEnv(8, layout)
    env = EnvWrapper(raw)
    cfg = _train_cfg("shared_mlp")
    cfg["training"]["iterations"] = 20
    cfg["run"]["max_minutes"] = 0.001  # 0.06 s wall budget
    cfg["run"]["short_gate"]["episodes"] = 6
    cfg["algorithm"]["num_learning_epochs"] = 1
    cfg["algorithm"]["num_mini_batches"] = 1
    cfg["training"]["num_steps_per_env"] = 1
    cfg["_smoke"] = False
    out_dir = tmp_path / "log"
    runner, payload = train.run_training(
        env, task_cfg, cfg, str(out_dir), "cpu", "short", init_path=None, resume_path=None
    )
    assert payload["early_error_m"] is not None
    assert payload["early_error_m"] <= 0.12
    assert payload["median_pos_error_m"] is not None
    assert payload["median_pos_error_m"] < payload["early_error_m"]
    assert payload["final_error_m"] == payload["median_pos_error_m"]
    assert payload["n"] == 6
    assert payload["no_fall_rate"] == 1.0
    assert 0.0 <= payload["no_fall_wilson_low"] <= payload["no_fall_rate"] <= payload["no_fall_wilson_high"] <= 1.0
    assert payload["short_ok"] is True
    assert payload["short_reasons"] == []
    assert payload["status"] == "OK"
    assert payload["updates_this_run"] >= 1
    assert payload["updates_total"] == payload["updates_this_run"]
    assert payload["updates_done"] == payload["updates_total"]
    assert (out_dir / "metrics.jsonl").is_file()
    lines = [json.loads(l) for l in (out_dir / "quick_tests.jsonl").read_text().splitlines()]
    kinds = [line["kind"] for line in lines]
    assert "early" in kinds and "final" in kinds
    final_line = next(line for line in lines if line["kind"] == "final")
    assert final_line["n_per_group"] == 2 and final_line["rounds"] == 3
    # gate rule: failing threshold records reasons
    bad_record = json.loads(json.dumps(final_line))
    bad_record["groups"][0]["no_fall_rate"] = 0.5
    bad_record["groups"][0]["median_pos_error_m"] = 0.2
    runner._evaluate_short_gate(bad_record)
    assert runner.gate_result["short_ok"] is False
    reasons = " ".join(runner.gate_result["short_reasons"])
    assert "no_fall_rate" in reasons and "median_pos_error" in reasons


def test_smoke_on_one_env_saves_reloads_and_exports(tmp_path, monkeypatch):
    task_cfg = _task_cfg("shared_mlp")
    layout = joint_body_layout(history_length=5)
    raw = FakeWholeBodyEnv(8, layout)
    env = EnvWrapper(raw)
    cfg = _train_cfg("shared_mlp")
    cfg["training"]["num_steps_per_env"] = 1
    cfg["algorithm"]["num_learning_epochs"] = 1
    cfg["algorithm"]["num_mini_batches"] = 1
    cfg["algorithm"]["critic_only_updates"] = 0
    cfg["smoke"] = {"num_envs": 64, "updates": 20, "probe_envs": [4096, 3072, 2048], "probe_updates": 5}
    exported = {}

    def fake_export(model, args, path, **kwargs):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"onnx")
        exported["path"] = path

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    result = train.run_smoke_on_env(env, task_cfg, cfg, str(tmp_path), "cpu")
    assert result["smoke_ok"] is True
    assert result["updates_this_run"] == 21
    assert result["updates_total"] == 21
    assert result["updates_per_hour"] > 0.0
    assert "path" in exported
    for key in (
        "smoke_ok",
        "updates_per_hour",
        "num_envs",
        "updates_done",
        "updates_this_run",
        "updates_total",
        "minutes",
        "last_checkpoint",
        "stage_log",
        "config_hash",
        "early_error_m",
        "final_error_m",
    ):
        assert key in result


def test_probe_on_one_env_writes_updates_per_hour_num_envs_and_peak_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(wb_runner, "QUICK_TEST_DURATION_S", 0.1)
    task_cfg = _task_cfg("shared_mlp")
    layout = joint_body_layout(history_length=5)
    env = EnvWrapper(FakeWholeBodyEnv(8, layout))
    cfg = _train_cfg("shared_mlp")
    cfg["training"]["num_steps_per_env"] = 1
    cfg["algorithm"]["num_learning_epochs"] = 1
    cfg["algorithm"]["num_mini_batches"] = 1
    cfg["smoke"] = {"probe_updates": 5}
    result = train.run_probe_on_env(env, task_cfg, cfg, str(tmp_path), "cpu")
    assert result["probe"] is True
    assert result["num_envs"] == 8
    assert result["updates_this_run"] == 5
    assert result["updates_total"] == 5
    assert result["updates_per_hour"] > 0.0
    assert result["peak_gpu_memory_gb"] == 0.0


def test_launch_and_run_prints_marker_and_closes_app_and_writes_crash(tmp_path, capsys):
    parser = train.build_parser()
    args = parser.parse_args(["--config", "joint_body_v1", "--stage", "long", "--smoke"])

    class FakeAppLauncher:
        instances = []

        def __init__(self, args):
            self.args = args
            self.closed = False
            self.app = types.SimpleNamespace(close=self._close)
            FakeAppLauncher.instances.append(self)

        def _close(self):
            self.closed = True

    seen = {}

    def body(args_, cfg_, task_cfg_, task_name_, log_dir_):
        seen["called"] = (args_.stage, task_name_, log_dir_)
        train.print_started(8, "cuda:0", task_name_)
        return {"ok": True}

    out = train.launch_and_run(args, {}, {}, "joint_body_v1", str(tmp_path), FakeAppLauncher, body)
    assert out == {"ok": True}
    assert seen["called"] == ("long", "joint_body_v1", str(tmp_path))
    assert FakeAppLauncher.instances[0].closed is True
    printed = capsys.readouterr().out
    assert printed.startswith("[train_whole_body] STARTED")
    assert printed.count("STARTED") == 1

    def failing_body(*_):
        raise ValueError("boom")

    exit_codes = []
    run_with_sim, _ = train._crash_helpers()
    original = train._crash_helpers

    def crash_runner(sim_app, body_fn, *, crash_path=None, exit_fn=None, context="train_whole_body"):
        return run_with_sim(sim_app, body_fn, crash_path=crash_path, exit_fn=exit_codes.append, context=context)

    try:
        train._crash_helpers = lambda: (crash_runner, None)
        with pytest.raises(ValueError):
            train.launch_and_run(args, {}, {}, "joint_body_v1", str(tmp_path / "crash"), FakeAppLauncher, failing_body)
    finally:
        train._crash_helpers = original
    crash_json = json.loads((tmp_path / "crash" / "crash.json").read_text(encoding="utf-8"))
    assert crash_json["status"] == "crashed" and crash_json["exit_code"] == 3
    assert exit_codes == [3]
    assert FakeAppLauncher.instances[-1].closed is True


def test_resolve_device_never_falls_back_silently(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        train.resolve_device("cuda:0")
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        train.resolve_device(None)
    assert train.resolve_device("cpu") == "cpu"


def test_export_error_during_training_logs_and_continues_also_in_smoke(tmp_path, monkeypatch):
    def broken_export(model, args, path, **kwargs):
        raise RuntimeError("onnx boom")

    monkeypatch.setattr(torch.onnx, "export", broken_export)
    task_cfg = _task_cfg("shared_mlp")
    layout = joint_body_layout(history_length=5)
    raw = FakeWholeBodyEnv(8, layout)
    env = EnvWrapper(raw)
    cfg = _train_cfg("shared_mlp")
    cfg["training"]["num_steps_per_env"] = 1
    cfg["training"]["export_onnx_on_save"] = True
    cfg["algorithm"]["num_learning_epochs"] = 1
    cfg["algorithm"]["num_mini_batches"] = 1
    runner, payload = train.run_training(env, task_cfg, cfg, str(tmp_path / "train"), "cpu", "short")
    assert runner.export_ok is False
    assert payload["export_ok"] is False
    assert payload["status"] == "OK"
    assert all(torch.isfinite(p).all() for p in runner.policy.parameters())

    smoke_cfg = json.loads(json.dumps(cfg))
    smoke_cfg["smoke"] = {"num_envs": 64, "updates": 2, "probe_updates": 5}
    smoke = train.run_smoke_on_env(env, task_cfg, smoke_cfg, str(tmp_path / "smoke"), "cpu")
    assert smoke["smoke_ok"] is True and smoke["export_ok"] is False


def test_failed_result_json_written_after_a_checkpoint_and_reraised(tmp_path):
    task_cfg = _task_cfg("shared_mlp")
    layout = joint_body_layout(history_length=5)
    raw = FakeWholeBodyEnv(8, layout)
    raw.step_fail_after = 3
    env = EnvWrapper(raw)
    cfg = _train_cfg("shared_mlp")
    cfg["training"]["num_steps_per_env"] = 1
    cfg["algorithm"]["num_learning_epochs"] = 1
    cfg["algorithm"]["num_mini_batches"] = 1
    result_path = tmp_path / "result.json"
    with pytest.raises(RuntimeError, match="injected env failure"):
        train.run_training(
            env, task_cfg, cfg, str(tmp_path / "log"), "cpu", "short", result_path=result_path
        )
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["status"] == "FAILED"
    assert payload["last_checkpoint"] is not None
    assert Path(payload["last_checkpoint"]).is_file()


def test_cli_parser_configs_and_result_fields():
    parser = train.build_parser()
    args = parser.parse_args(
        [
            "--config",
            "joint_body_v1",
            "--stage",
            "long",
            "--num-envs",
            "16",
            "--iterations",
            "7",
            "--max-minutes",
            "2",
            "--init",
            "init.pt",
            "--out",
            "outdir",
            "--seed",
            "3",
            "--save-interval",
            "5",
            "--quick-test-minutes",
            "1",
            "--result",
            "res.json",
            "--smoke",
            "--headless",
        ]
    )
    assert args.stage == "long" and args.num_envs == 16 and args.iterations == 7
    assert args.init == "init.pt" and args.smoke and args.headless
    cfg = train.apply_overrides(train.load_training_config("joint_body_v1"), args)
    assert cfg["training"]["num_envs"] == 16
    assert cfg["training"]["iterations"] == 7
    assert cfg["run"]["max_minutes"] == 2.0
    assert cfg["run"]["quick_test_minutes"] == 1.0
    probe_args = parser.parse_args(["--probe", "--num-envs", "4096", "--stage", "short"])
    assert probe_args.probe and probe_args.num_envs == 4096
    debug = train.load_training_config("joint_body_debug")
    assert debug["policy"]["network"] == "shared_mlp"
    task_cfg = train.load_task_config("joint_body_v1")
    assert task_cfg["observation"]["history_length"] == 10
    assert len(train.task_config_hash(task_cfg)) == 12
    payload = train.train_result(
        smoke_ok=None,
        updates_per_hour=1.0,
        num_envs=8,
        updates_this_run=2,
        updates_total=5,
        minutes=0.5,
        last_checkpoint="x.pt",
        stage_log=[],
        config_hash="abc",
    )
    assert payload["updates_this_run"] == 2 and payload["updates_total"] == 5
    assert payload["updates_done"] == 5
    assert {"smoke_ok", "updates_per_hour", "num_envs", "last_checkpoint", "stage_log", "config_hash"} <= set(payload)


def _runner_from_cfgs(tmp_path, task_cfg, train_cfg, *, stage="short", time_budget_s=None, max_minutes=None):
    layout = joint_body_layout(history_length=int(task_cfg["observation"]["history_length"]))
    raw = FakeWholeBodyEnv(8, layout, seed=0)
    raw.done_every = 4
    env = EnvWrapper(raw)
    return WholeBodyRunner(
        env,
        train_cfg,
        task_cfg,
        log_dir=str(tmp_path / "log"),
        device="cpu",
        stage=stage,
        time_budget_s=time_budget_s,
        max_minutes=max_minutes,
    )


def test_checkpoint_save_is_atomic_and_keeps_previous_on_crash(tmp_path, monkeypatch):
    task_cfg = _task_cfg("shared_mlp")
    train_cfg = _train_cfg("shared_mlp")
    runner = _runner_from_cfgs(tmp_path, task_cfg, train_cfg, stage="short")
    runner._save_checkpoint("model_1.pt", export_onnx=False)
    good = Path(runner.last_checkpoint)
    log_dir = Path(runner.log_dir)
    assert good.is_file() and good.name == "model_1.pt"
    before = good.read_bytes()

    real_save = torch.save

    def crash_during_save(obj, f, *args, **kwargs):
        Path(f).write_bytes(b"truncated")
        raise RuntimeError("crash during save")

    monkeypatch.setattr(wb_runner.torch, "save", crash_during_save)
    with pytest.raises(RuntimeError, match="crash during save"):
        runner._save_checkpoint("model_2.pt", export_onnx=False)
    assert not (log_dir / "model_2.pt").exists()
    assert not list(log_dir.glob("model_2.pt.tmp.*"))
    assert good.read_bytes() == before
    monkeypatch.setattr(wb_runner.torch, "save", real_save)
    runner._save_checkpoint("model_2.pt", export_onnx=False)
    assert (log_dir / "model_2.pt").is_file()
    assert not list(log_dir.glob("model_2.pt.tmp.*"))


def test_training_config_overlays_and_fresh_clock_flag(tmp_path):
    parser = train.build_parser()
    assert parser.parse_args(["--fresh-clock"]).fresh_clock is True
    assert parser.parse_args([]).fresh_clock is False
    v1 = train.load_training_config("joint_body_v1")
    v2 = train.load_training_config("joint_body_v2")
    assert "extends" not in v2
    assert v2["meta"]["name"] == "whole_body_joint_body_v2"
    assert v2["task_config"] == "joint_body_v2"
    assert v2["training"] == v1["training"] and v2["policy"] == v1["policy"]
    angle = train.load_training_config("joint_body_v2_angle")
    assert angle["meta"]["name"] == "whole_body_joint_body_v2_angle"
    assert angle["task_config"] == "joint_body_v2_angle"
    assert angle["algorithm"]["action_noise_reset"] == {"joint4": 0.4, "joint5": 0.4, "joint6": 0.4}
    assert "action_noise_reset" not in v2["algorithm"]
    steady = train.load_training_config("joint_body_v2_steady")
    assert steady["task_config"] == "joint_body_v2_steady"
    bad = tmp_path / "bad_training.yaml"
    bad.write_text("extends: joint_body_v1\nbogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        train.load_training_config(bad)
    bad_reset = tmp_path / "bad_reset.yaml"
    bad_reset.write_text(
        "extends: joint_body_v1\nalgorithm:\n  action_noise_reset:\n    joint4: 0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="action_noise_reset"):
        train.load_training_config(bad_reset)


def test_fresh_clock_gives_new_budget_and_full_stage_while_default_keeps_old(tmp_path):
    from policy.locomotion.tasks.whole_body_v1.stages import StageClock

    task_cfg = _task_cfg("shared_mlp")
    task_cfg["stages"]["long_start"] = "full"
    task_cfg["stages"]["full_disturbance_start_fraction"] = 0.0
    train_cfg = _train_cfg("shared_mlp")
    first = _runner_from_cfgs(
        tmp_path / "a", task_cfg, copy.deepcopy(train_cfg), stage="long",
        time_budget_s=7200.0, max_minutes=120.0,
    )
    first.alg.updates_done = 3494
    first.current_learning_iteration = 3494
    first.stage_clock = StageClock(task_cfg, stage="full", elapsed_stage_s=100.0, elapsed_total_s=7100.0, time_budget_s=7200.0)
    first.stage_log = [{"stage": "full", "started_at": "x"}]
    first._save_checkpoint("model_3494.pt")
    ckpt = first.last_checkpoint

    old = _runner_from_cfgs(
        tmp_path / "b", task_cfg, copy.deepcopy(train_cfg), stage="long",
        time_budget_s=7200.0, max_minutes=None,
    )
    old.load(ckpt, load_optimizer=True)
    assert old.stage_clock.stage == "full"
    assert old.stage_clock.elapsed_total_s == pytest.approx(7100.0)
    assert old.stage_clock.time_budget_s == pytest.approx(7200.0)
    assert old.time_budget_s == pytest.approx(100.0)
    assert old.max_minutes == pytest.approx(100.0 / 60.0)

    fresh = _runner_from_cfgs(
        tmp_path / "c", task_cfg, copy.deepcopy(train_cfg), stage="long",
        time_budget_s=7200.0, max_minutes=120.0,
    )
    fresh.load(ckpt, load_optimizer=True, fresh_clock=True)
    assert fresh.stage_clock.stage == "full"
    assert fresh.stage_clock.elapsed_stage_s == 0.0 and fresh.stage_clock.elapsed_total_s == 0.0
    assert fresh.stage_clock.time_budget_s == pytest.approx(7200.0)
    assert fresh.time_budget_s == pytest.approx(7200.0)
    assert fresh.max_minutes == pytest.approx(120.0)
    assert fresh.current_learning_iteration == 3494 and fresh.alg.updates_done == 3494
    assert len(fresh.stage_log) == 1 and fresh.stage_log[0]["stage"] == "full"
    assert fresh.resume_events == []


def test_hash_change_restarts_critic_only_and_resets_noise_only_when_hash_differs(tmp_path):
    task_one = _task_cfg("shared_mlp")
    task_one["name"] = "hash_one"
    train_cfg = _train_cfg("shared_mlp")
    train_cfg["algorithm"]["action_noise_reset"] = {"joint4": 0.4, "joint5": 0.4, "joint6": 0.4}
    first = _runner_from_cfgs(tmp_path / "a", task_one, copy.deepcopy(train_cfg), stage="short")
    first.alg.updates_done = 3
    first.current_learning_iteration = 3
    with torch.no_grad():
        first.policy.std.data.fill_(0.7)
    first._save_checkpoint("model_3.pt")
    ckpt = first.last_checkpoint

    same = _runner_from_cfgs(tmp_path / "b", copy.deepcopy(task_one), copy.deepcopy(train_cfg), stage="short")
    same.load(ckpt, load_optimizer=True)
    assert same.resume_events == []
    assert same.alg.critic_only_until == same.alg.critic_only_updates
    assert torch.allclose(same.policy.std, torch.full_like(same.policy.std, 0.7))
    assert same.alg.updates_done == 3

    task_two = copy.deepcopy(task_one)
    task_two["name"] = "hash_two"
    diff = _runner_from_cfgs(tmp_path / "c", task_two, copy.deepcopy(train_cfg), stage="short")
    diff.load(ckpt, load_optimizer=True)
    assert len(diff.resume_events) == 1
    event = diff.resume_events[0]
    assert event["from_config_hash"] != event["to_config_hash"]
    assert event["action_noise_reset"] == {"joint4": 0.4, "joint5": 0.4, "joint6": 0.4}
    assert diff.alg.critic_only_until == 3 + diff.alg.critic_only_updates
    assert diff.alg.updates_done == 3
    name_to_index = {name: i for i, name in enumerate(wb_runner.ACTION_JOINT_NAMES)}
    std = diff.policy.std.detach()
    for name in ("joint4", "joint5", "joint6"):
        assert float(std[name_to_index[name]]) == pytest.approx(0.4)
    for name in ("joint1", "joint2", "joint3"):
        assert float(std[name_to_index[name]]) == pytest.approx(0.7)
    diff.learn(2)
    assert diff.alg.updates_done == 5
    assert diff.last_loss_dict["critic_only"] == pytest.approx(1.0)
    diff.learn(1)
    assert diff.last_loss_dict["critic_only"] == pytest.approx(0.0)


@pytest.mark.skipif(not os.environ.get("CERBERUS_S22_CKPT"), reason="CERBERUS_S22_CKPT unset")
def test_s22_checkpoint_loads_under_v2_and_matches_v1_actions(tmp_path):
    ckpt = Path(os.environ["CERBERUS_S22_CKPT"])
    assert ckpt.is_file(), ckpt
    task_v1 = train.load_task_config("joint_body_v1")
    task_v2 = train.load_task_config("joint_body_v2")
    train_v1 = copy.deepcopy(train.load_training_config("joint_body_v1"))
    train_v2 = copy.deepcopy(train.load_training_config("joint_body_v2"))
    for cfg in (train_v1, train_v2):
        cfg["training"].update(
            {"num_envs": 8, "num_steps_per_env": 4, "iterations": 3, "save_interval": 100, "export_onnx_on_save": False}
        )
        cfg["algorithm"].update({"num_learning_epochs": 1, "num_mini_batches": 1})
        cfg["estimator"].update({"sigreg_num_slices": 32})
        cfg["run"]["quick_test_minutes"] = 1e9
        cfg["_smoke"] = True
    r1 = _runner_from_cfgs(tmp_path / "v1", task_v1, train_v1, stage="short")
    r2 = _runner_from_cfgs(tmp_path / "v2", task_v2, train_v2, stage="short")
    r1.load(str(ckpt), load_optimizer=True)
    r2.load(str(ckpt), load_optimizer=True)
    assert len(r2.resume_events) == 1 and r2.resume_events[0]["from_config_hash"] == "244a509f9bd6"
    assert r1.alg.updates_done == r2.alg.updates_done
    gen = torch.Generator().manual_seed(5)
    obs = torch.randn(5, r1.num_obs, generator=gen)
    high_feat = torch.randn(5, r1.high_feature_dim, generator=gen)
    with torch.no_grad():
        a1 = r1.policy.act_inference(obs)
        a2 = r2.policy.act_inference(obs)
        s1 = r1.policy.act_inference_student(obs, high_feat)
        s2 = r2.policy.act_inference_student(obs, high_feat)
    assert torch.allclose(a1, a2, atol=1e-6, rtol=0.0)
    assert torch.allclose(s1, s2, atol=1e-6, rtol=0.0)
    assert torch.allclose(r1.policy.std, r2.policy.std, atol=1e-7, rtol=0.0)


def test_loading_v2_configs_imports_no_policy_package_before_the_simulator_app():
    """Importing ``policy.locomotion`` starts Isaac Lab modules; before AppLauncher that breaks CUDA."""
    repo = Path(__file__).resolve().parents[6]
    script = repo / "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py"
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('trainer', {str(script)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "m.load_task_config('joint_body_v2_angle'); m.load_training_config('joint_body_v2_angle')\n"
        "bad = [n for n in sys.modules if n == 'policy' or n.startswith(('policy.', 'isaaclab'))]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
