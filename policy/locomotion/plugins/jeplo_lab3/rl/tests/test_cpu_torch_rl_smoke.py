"""CPU-torch smoke tests for the JEPLO CTS RL port (fake VecEnv, no simulator).

Run with the CPU torch venv (torch 2.11.0+cpu / Python 3.12):
``data/ref/venv_cpu/bin/python -m pytest policy/locomotion/plugins/jeplo_lab3/rl/tests -q``
The laptop default env has no torch: the top-level importorskip skips this module cleanly.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tensordict")
pytest.importorskip("rsl_rl")
pytest.importorskip("lejepa")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from rsl_rl.env import VecEnv
from tensordict import TensorDict

RL_DIR = Path(__file__).resolve().parents[1]


def _load_local(filename: str, name: str):
    path = RL_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


config_mod = _load_local("config.py", "_jeplo_rl_cpu_config")
checkpoint_io = _load_local("checkpoint_io.py", "_jeplo_rl_cpu_checkpoint_io")
train_mod = _load_local("train_jeplo_lab3.py", "_jeplo_rl_cpu_train")


class FakeVecEnv(VecEnv):
    """Toy Lab 3.0 / rsl-rl-lib 5.5.1 VecEnv: TensorDict observations, random dynamics."""

    def __init__(
        self,
        num_envs: int = 8,
        obs_dim: int = 144,
        depth_shape=(2, 25, 60),
        num_actions: int = 4,
        seed: int = 0,
        device: str = "cpu",
        max_episode_length: int = 20,
    ):
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.depth_shape = tuple(depth_shape)
        self.device = torch.device(device)
        self.max_episode_length = int(max_episode_length)
        self.cfg = SimpleNamespace(num_envs=self.num_envs)
        self.unwrapped = self
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        self._obs = torch.randn(self.num_envs, self.obs_dim, generator=self._gen)
        self._depth = torch.rand(self.num_envs, *self.depth_shape, generator=self._gen)
        self.step_calls = 0
        self.action_history = []
        self._w = torch.randn(self.obs_dim, self.num_actions, generator=self._gen) * 0.01
        self._a = torch.randn(self.obs_dim, generator=self._gen) * 0.001

    def _td(self):
        return TensorDict(
            {"policy": self._obs.clone(), "depth": self._depth.clone()},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def get_observations(self):
        return self._td()

    def step(self, actions: torch.Tensor):
        actions = actions.detach().to("cpu")
        self.action_history.append(actions.clone())
        self.step_calls += 1
        self.common_step_counter += 1
        noise = torch.randn(self.num_envs, self.obs_dim, generator=self._gen) * 0.01
        self._obs = 0.9 * self._obs + 0.05 * (actions @ self._w.T) + self._a + noise
        self._depth = torch.rand(self.num_envs, *self.depth_shape, generator=self._gen)
        rewards = (-(self._obs[:, 0] ** 2) + 0.1 * actions.pow(2).sum(dim=-1)).float()
        self.episode_length_buf += 1
        time_outs = (self.episode_length_buf >= self.max_episode_length).float()
        dones = time_outs.clone()
        reset = dones.bool()
        if reset.any():
            self._obs[reset] = torch.randn(
                int(reset.sum()), self.obs_dim, generator=self._gen
            )
            self._depth[reset] = torch.rand(
                int(reset.sum()), *self.depth_shape, generator=self._gen
            )
            self.episode_length_buf[reset] = 0
        extras = {"time_outs": time_outs}
        return self._td(), rewards.to(self.device), dones.to(self.device), extras


def _custom_layout(arm_aware: bool = False):
    from policy.locomotion.jeplo_layout.layout_spec import ObservationLayout

    layout = ObservationLayout(arm_aware=arm_aware, history_length=1, height_scan_dim=4)
    layout.check_consistency()
    return layout


def _smoke_config(num_steps_per_env: int = 6, save_interval: int = 10):
    cfg = config_mod.load_config()
    cfg["training"]["num_envs"] = 8
    cfg["training"]["num_steps_per_env"] = int(num_steps_per_env)
    cfg["training"]["max_total_iterations"] = 3
    cfg["training"]["save_interval"] = int(save_interval)
    cfg["training"]["seed"] = 0
    cfg["training"]["logger"] = "tensorboard"
    cfg["algorithm"].update(
        {
            "num_learning_epochs": 2,
            "num_mini_batches": 2,
            "student_env_ratio": 0.25,
            "warmup_iters": [0, 0],
            "schedule": "adaptive",
            "desired_kl": 0.01,
            "normalize_advantage_per_mini_batch": False,
        }
    )
    cfg["policy"].update(
        {
            "actor_hidden_dims": [32, 16],
            "critic_hidden_dims": [32, 16],
            "jepa_feature_dim": 512,
            "noise_std_type": "scalar",
            "noise_std_key": "std",
        }
    )
    cfg["estimator"].update(
        {
            "update_interval": 5,
            "num_mini_batches": 2,
            "num_learning_epochs": 2,
            "sigreg_num_slices": 64,
            "sigreg_coef": 0.1,
            "sigreg_knots": 17,
        }
    )
    return cfg


def _make_runner(
    tmp_path: Path,
    layout=None,
    *,
    obs_dim: int | None = None,
    num_actions: int = 4,
    num_steps_per_env: int = 6,
    save_interval: int = 10,
    log_dir: str | None = None,
    env: FakeVecEnv | None = None,
):
    from policy.locomotion.plugins.jeplo_lab3.rl.runner import OnPolicyRunnerTeacherCTS

    layout = _custom_layout(False) if layout is None else layout
    if env is None:
        env = FakeVecEnv(
            num_envs=8,
            obs_dim=layout.total_obs_dim if obs_dim is None else obs_dim,
            num_actions=num_actions,
        )
    cfg = _smoke_config(num_steps_per_env=num_steps_per_env, save_interval=save_interval)
    runner_cfg = config_mod.runner_config(cfg)
    runner_cfg["observation"] = layout.to_dict()
    runner = OnPolicyRunnerTeacherCTS(
        env,
        runner_cfg,
        log_dir=str(tmp_path / "log") if log_dir is None else log_dir,
        device="cpu",
        layout=layout,
    )
    return runner, env, runner_cfg, cfg


def _expected_policy_shapes(layout, cfg, num_actions=4):
    return checkpoint_io.expected_jeplo_policy_shapes(
        actor_input_dim=layout.teacher_actor_input_dim,
        critic_input_dim=layout.critic_input_dim,
        proprio_hist_dim=layout.proprio_hist_dim,
        height_scan_dim=layout.height_scan_dim,
        priv_dim=layout.priv_dim,
        jepa_feature_dim=layout.jepa_feature_dim,
        num_actions=num_actions,
        actor_hidden_dims=tuple(cfg["policy"]["actor_hidden_dims"]),
        critic_hidden_dims=tuple(cfg["policy"]["critic_hidden_dims"]),
        noise_std_key=cfg["policy"]["noise_std_key"],
    )


def _expected_estimator_shapes(layout, cfg, num_actions=4):
    return checkpoint_io.expected_jeplo_estimator_shapes(
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=cfg["estimator"]["num_depth_channels"],
        action_hist_dim=num_actions * cfg["estimator"]["update_interval"],
        sigreg_knots=cfg["estimator"]["sigreg_knots"],
    )


def test_policy_and_estimator_construction_and_shapes():
    from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
        ActorCriticTeacherCTS,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl.jepa_estimator_sensor_ss import (
        JepaEstimatorSensorSS,
    )

    layout = _custom_layout(False)
    cfg = _smoke_config()
    policy = ActorCriticTeacherCTS(
        num_actions=4,
        layout=layout,
        jepa_feature_dim=512,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
        init_noise_std=1.0,
    )
    expected = _expected_policy_shapes(layout, cfg)
    report = checkpoint_io.validate_state_dict(policy.state_dict(), expected)
    assert report["ok"], report

    estimator = JepaEstimatorSensorSS(
        temporal_steps=layout.history_length,
        num_one_step_obs=layout.frame_dim,
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=2,
        action_hist_dim=4 * 5,
        sigreg_num_slices=64,
    )
    est_report = checkpoint_io.validate_state_dict(
        estimator.state_dict(), _expected_estimator_shapes(layout, cfg)
    )
    assert est_report["ok"], est_report

    batch = 3
    obs = torch.randn(batch, layout.total_obs_dim)
    depth = torch.rand(batch, 2, 25, 60)
    hidden = torch.zeros(batch, estimator.get_hidden_dim())
    with torch.inference_mode():
        actions = policy.act_inference(obs)
        assert actions.shape == (batch, 4)
        feature, hidden_out = estimator(
            prop_hist=policy.extract_student_proprio_hist(obs),
            depth_stack=depth,
            hidden=hidden,
        )
        assert feature.shape == (batch, 512)
        assert hidden_out.shape == (batch, 512)
        assert torch.isfinite(actions).all()
        assert torch.isfinite(feature).all()

    # v2 arm-aware construction has the wider widths
    layout_v2 = _custom_layout(True)
    policy_v2 = ActorCriticTeacherCTS(
        num_actions=4,
        layout=layout_v2,
        jepa_feature_dim=512,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
    )
    report_v2 = checkpoint_io.validate_state_dict(
        policy_v2.state_dict(), _expected_policy_shapes(layout_v2, cfg)
    )
    assert report_v2["ok"], report_v2
    assert layout_v2.total_obs_dim == 197
    assert layout.total_obs_dim == 144


def test_record_estimator_data_clones_live_buffers(tmp_path):
    runner, _, _, _ = _make_runner(tmp_path)
    prop_hist = torch.randn(8, 45)
    depth_stack = torch.rand(8, 2, 25, 60)
    hidden = torch.randn(8, 512)
    props_before = prop_hist.clone()
    depth_before = depth_stack.clone()
    hidden_before = hidden.clone()
    runner.record_estimator_data(prop_hist=prop_hist, depth_stack=depth_stack, hidden_states=hidden)
    # mutate the caller-owned buffers in place as the learn loop does after env.step
    prop_hist.zero_()
    depth_stack.zero_()
    hidden.zero_()
    assert torch.equal(runner.estimator_transition.proprio_hist, props_before)
    assert torch.equal(runner.estimator_transition.depth_stack, depth_before)
    assert torch.equal(runner.estimator_transition.hidden_states, hidden_before)


def test_runner_learn_three_iterations_teacher_student_partition(tmp_path):
    runner, env, runner_cfg, cfg = _make_runner(tmp_path)
    assert runner.alg.student_num_envs == 2
    assert runner.alg.teacher_num_envs == 6
    assert runner.alg.student_env_idxs.tolist() == [0, 1]
    assert runner.alg.teacher_env_idxs.tolist() == [2, 3, 4, 5, 6, 7]
    assert runner.alg.student_surrogate_weight == 1.0

    before_actor = copy.deepcopy(runner.alg.policy.actor.state_dict())
    before_est = copy.deepcopy(runner._estimator.state_dict())
    result = runner.learn(3, init_at_random_ep_len=False)

    assert runner.current_learning_iteration == 3
    assert env.step_calls == 3 * runner_cfg["num_steps_per_env"] == 18
    assert runner.tot_timesteps == 3 * runner_cfg["num_steps_per_env"] * env.num_envs
    assert result["stopped_by_time"] is False
    loss_dict = result["last_loss_dict"]
    assert loss_dict is not None
    required = {
        "value",
        "surrogate",
        "entropy",
        "student_encoder",
        "student_encoder_history",
        "student_encoder_height",
        "student_encoder_privileged",
        "student_rollout_ratio",
        "student_surrogate_weight",
        "jepa_latent_pred_loss",
        "jepa_prop_latent_pred_loss",
        "jepa_sigreg_loss",
        "jepa_prop_sigreg_loss",
        "jepa_total_loss",
    }
    assert required.issubset(loss_dict.keys()), sorted(loss_dict)
    for key in required:
        value = float(loss_dict[key])
        assert not math.isnan(value), f"{key} is NaN"
        assert math.isfinite(value), f"{key} is inf"
    assert loss_dict["student_rollout_ratio"] == pytest.approx(0.25)
    assert loss_dict["student_surrogate_weight"] == pytest.approx(1.0)

    after_actor = runner.alg.policy.actor.state_dict()
    assert any(not torch.equal(before_actor[k], after_actor[k]) for k in before_actor)
    after_est = runner._estimator.state_dict()
    assert any(not torch.equal(before_est[k], after_est[k]) for k in before_est)
    # student encoder got supervision updates too
    assert runner.alg.optimizer_student_encoder.state

    # all 8 envs were passed actions (shape check) and actions are finite
    assert len(env.action_history) == 18
    assert all(a.shape == (8, 4) and torch.isfinite(a).all() for a in env.action_history)
    # final checkpoint written by learn even when save_interval > iterations
    models = sorted(Path(runner.log_dir).glob("model_*.pt"))
    assert models, f"no checkpoint in {runner.log_dir}"


def test_runner_checkpoint_save_load_roundtrip_via_checkpoint_io(tmp_path):
    runner, env, runner_cfg, cfg = _make_runner(tmp_path, save_interval=2)
    runner.learn(2)
    ckpt_path = tmp_path / "roundtrip.pt"
    runner.save(str(ckpt_path))

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert checkpoint_io.classify_checkpoint(loaded) == checkpoint_io.JEPLO_FORMAT_CTS
    policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
    estimator_sd = checkpoint_io.extract_estimator_state_dict(loaded)
    assert estimator_sd is not None
    layout = _custom_layout(False)
    assert checkpoint_io.validate_state_dict(
        policy_sd, _expected_policy_shapes(layout, cfg)
    )["ok"]
    assert checkpoint_io.validate_state_dict(
        estimator_sd, _expected_estimator_shapes(layout, cfg)
    )["ok"]

    # new runner with same architecture loads all weights + optimizer + iteration
    new_runner, _, _, _ = _make_runner(tmp_path / "new", save_interval=2)
    infos = new_runner.load(str(ckpt_path), load_optimizer=True, map_location="cpu")
    assert infos is None
    assert new_runner.current_learning_iteration == runner.current_learning_iteration == 2
    assert new_runner.tot_timesteps == runner.tot_timesteps
    for key, value in runner.alg.policy.state_dict().items():
        assert torch.equal(value, new_runner.alg.policy.state_dict()[key]), key
    for key, value in runner._estimator.state_dict().items():
        assert torch.equal(value, new_runner._estimator.state_dict()[key]), key
    assert new_runner.alg.optimizer.state_dict()["param_groups"] == (
        runner.alg.optimizer.state_dict()["param_groups"]
    )
    assert new_runner.alg.optimizer_student_encoder.state_dict()["param_groups"] == (
        runner.alg.optimizer_student_encoder.state_dict()["param_groups"]
    )
    assert new_runner._estimator.optimizer.state_dict()["param_groups"] == (
        runner._estimator.optimizer.state_dict()["param_groups"]
    )
    assert new_runner._step_counter() == runner._step_counter()


def _full_obs_columns(layout):
    return (
        layout.proprio_history_columns().columns
        + layout.height_scan_columns().columns
        + layout.privileged_columns().columns
        + layout.critic_proprio_columns().columns
    )


def _embed_full_obs(old_obs: torch.Tensor, old_layout, new_layout, fill_new_arm: float = 0.0):
    from policy.locomotion.jeplo_layout.weight_expansion import first_layer_column_map

    old_cols = _full_obs_columns(old_layout)
    new_cols = _full_obs_columns(new_layout)
    mapping = first_layer_column_map(old_cols, new_cols)
    new_obs = torch.full((old_obs.shape[0], len(new_cols)), fill_new_arm, dtype=old_obs.dtype)
    for old_index, new_index in mapping.items():
        new_obs[:, new_index] = old_obs[:, old_index]
    return new_obs


def test_synthetic_v1_checkpoint_warm_start_preserves_actor_output(tmp_path):
    from policy.locomotion.jeplo_layout.layout_spec import (
        arm_aware_layout,
        jeplo_v1_layout,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
        ActorCriticTeacherCTS,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl.jepa_estimator_sensor_ss import (
        JepaEstimatorSensorSS,
    )

    old_layout = jeplo_v1_layout()
    new_layout = arm_aware_layout()
    cfg = _smoke_config()

    # synthetic v1-style checkpoint with JEPLO key names and JEPLO split dict
    v1_policy = ActorCriticTeacherCTS(
        num_actions=4,
        layout=old_layout,
        jepa_feature_dim=512,
        actor_hidden_dims=[32, 16],
        critic_hidden_dims=[32, 16],
        init_noise_std=1.0,
    )
    v1_estimator = JepaEstimatorSensorSS(
        temporal_steps=old_layout.history_length,
        num_one_step_obs=old_layout.frame_dim,
        prop_hist_dim=old_layout.proprio_hist_dim,
        num_depth_channels=2,
        action_hist_dim=4 * 5,
        sigreg_num_slices=64,
    )
    assert checkpoint_io.validate_state_dict(
        v1_policy.state_dict(), _expected_policy_shapes(old_layout, cfg)
    )["ok"]
    assert checkpoint_io.validate_state_dict(
        v1_estimator.state_dict(), _expected_estimator_shapes(old_layout, cfg)
    )["ok"]
    ckpt_path = tmp_path / "synthetic_v1.pt"
    torch.save(
        {
            "model_state_dict": v1_policy.state_dict(),
            "optimizer_state_dict": {"state": {}, "param_groups": [{"lr": 3e-4}]},
            "student_encoder_optimizer_state_dict": {"state": {}, "param_groups": [{"lr": 2e-4}]},
            "estimator_state_dict": v1_estimator.state_dict(),
            "estimator_optimizer_state_dict": {"state": {}, "param_groups": [{"lr": 5e-4}]},
            "iter": 5,
            "completed_iterations": 6,
            "curriculum_state": {"common_step_counter": 36},
            "tot_timesteps": 36 * 8,
            "infos": None,
        },
        ckpt_path,
    )
    loaded_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert checkpoint_io.classify_checkpoint(loaded_raw) == checkpoint_io.JEPLO_FORMAT_CTS

    # old-layout inputs and old actor output (teacher actor path: current frame + teacher latent)
    torch.manual_seed(123)
    old_obs = torch.randn(4, old_layout.total_obs_dim)
    old_depth = torch.rand(4, 2, 25, 60)
    old_hidden = torch.randn(4, 512)
    with torch.inference_mode():
        old_actions = v1_policy.act_inference(old_obs)
        old_feature, old_hidden_out = v1_estimator(
            prop_hist=v1_policy.extract_student_proprio_hist(old_obs),
            depth_stack=old_depth,
            hidden=old_hidden,
        )
        old_feature = old_feature.clone()
        old_hidden_out = old_hidden_out.clone()

    # v2 arm-aware runner + synthetic v1 checkpoint -> warm start via train entry helper
    runner, _, _, runner_cfg = _make_runner(
        tmp_path / "v2", layout=new_layout, num_steps_per_env=6
    )
    report = train_mod.load_or_warm_start_checkpoint(
        runner, str(ckpt_path), new_layout, cfg, "cpu"
    )
    assert report["mode"] == "warm_start_zero_columns"
    assert set(report["expanded_policy_keys"]) == {
        "actor.0.weight",
        "critic.0.weight",
        "proprio_hist_encoder.0.weight",
        "priv_encoder.0.weight",
        "student_encoder.proprio_encoder.0.weight",
    }
    assert report["expanded_estimator_keys"] == ["prop_hist_encoder.0.weight"]
    assert report["optimizer_state_loaded"] is False
    assert report["iteration"] == 6
    assert report["completed_iterations_from_checkpoint"] == 6
    assert report["iteration_is_absolute"] is True
    assert report["reset_iteration_counters_on_warm_start"] is True
    assert report["curriculum_counters_reset"] is True
    assert report["checkpoint_common_step_counter"] == 36
    assert report["env_common_step_counter_after_warm_start"] == 0
    assert runner.current_learning_iteration == 6  # absolute iteration/logging/LR-schedule counter kept
    assert runner._step_counter() == 0  # NEW arm-aware phase curriculum/schedule counter reset
    assert runner.tot_timesteps == 0

    # new arm columns of expanded first layers are exactly zero
    actor_w = runner.alg.policy.actor[0].weight.detach()
    assert torch.all(actor_w[:, 45:62] == 0.0)
    hist_w = runner.alg.policy.proprio_hist_encoder[0].weight.detach()
    assert hist_w.shape[1] == 10 * 62
    for frame in range(10):
        assert torch.all(hist_w[:, frame * 62 + 45 : frame * 62 + 62] == 0.0)

    # actor output unchanged on old-layout inputs (new arm columns zero, and also if arm values nonzero)
    for fill in (0.0, 0.37):
        new_obs = _embed_full_obs(old_obs, old_layout, new_layout, fill_new_arm=fill)
        with torch.inference_mode():
            new_actions = runner.alg.policy.act_inference(new_obs)
        if fill == 0.0:
            assert torch.allclose(old_actions, new_actions, atol=1e-5, rtol=1e-5), (
                "actor output changed after warm start: "
                f"max diff {(old_actions - new_actions).abs().max().item()}"
            )
        else:
            # arm columns have zero weights, so even arbitrary arm inputs are inert at warm start
            assert torch.allclose(old_actions, new_actions, atol=1e-5, rtol=1e-5), (
                "new arm columns are not inert after warm start: "
                f"max diff {(old_actions - new_actions).abs().max().item()}"
            )

    # estimator feature unchanged too on old-layout inputs with zero new columns
    new_obs_zero = _embed_full_obs(old_obs, old_layout, new_layout, fill_new_arm=0.0)
    with torch.inference_mode():
        new_feature, new_hidden_out = runner._estimator(
            prop_hist=runner.alg.policy.extract_student_proprio_hist(new_obs_zero),
            depth_stack=old_depth,
            hidden=old_hidden,
        )
    assert torch.allclose(old_feature, new_feature, atol=1e-5, rtol=1e-5), (
        f"estimator feature changed: max diff {(old_feature - new_feature).abs().max().item()}"
    )
    assert torch.allclose(old_hidden_out, new_hidden_out, atol=1e-5, rtol=1e-5)

    # explicit flag false keeps the checkpoint curriculum counters (old behavior)
    runner_noreset, _, _, _ = _make_runner(
        tmp_path / "v2_noreset", layout=new_layout, num_steps_per_env=6
    )
    report_noreset = train_mod.load_or_warm_start_checkpoint(
        runner_noreset,
        str(ckpt_path),
        new_layout,
        cfg,
        "cpu",
        reset_iteration_counters_on_warm_start=False,
    )
    assert report_noreset["reset_iteration_counters_on_warm_start"] is False
    assert report_noreset["curriculum_counters_reset"] is False
    assert report_noreset["iteration"] == 6
    assert runner_noreset.current_learning_iteration == 6
    assert runner_noreset._step_counter() == 36
    assert runner_noreset.tot_timesteps == 36 * 8


def test_onnx_export_and_onnxruntime_equality(tmp_path):
    runner, _, _, cfg = _make_runner(tmp_path, save_interval=99)
    runner.train_mode()  # export_policy_onnx switches to eval internally and leaves eval
    export_dir = tmp_path / "onnx"
    runner.export_policy_onnx(str(export_dir))
    policy_path = export_dir / "policy.onnx"
    est_path = export_dir / "sensor_estimator.onnx"
    assert policy_path.is_file()
    assert est_path.is_file()
    onnx.checker.check_model(str(policy_path))
    onnx.checker.check_model(str(est_path))

    torch.manual_seed(7)
    layout = _custom_layout(False)
    policy = runner.alg.policy
    estimator = runner._estimator
    policy.eval()
    estimator.eval()

    # policy.onnx: proprio_hist (1, layout.proprio_hist_dim), high_feat (1, 512) -> actions (1, 4)
    prop_hist = torch.randn(1, layout.proprio_hist_dim)
    high_feat = torch.randn(1, 512)
    with torch.inference_mode():
        student_latent = policy.student_encoder(prop_hist, high_feat)
        current_proprio = prop_hist[..., : policy.student_proprio_dim]
        torch_actions = policy.actor(torch.cat([current_proprio, student_latent], dim=-1))
    sess = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    (ort_actions,) = sess.run(["actions"], {"proprio_hist": prop_hist.numpy(), "high_feat": high_feat.numpy()})
    assert ort_actions.shape == (1, 4)
    assert torch.allclose(torch.from_numpy(ort_actions), torch_actions, atol=1e-4, rtol=1e-4), (
        f"policy onnx mismatch max diff {(torch.from_numpy(ort_actions) - torch_actions).abs().max().item()}"
    )

    # sensor_estimator.onnx: prop_hist, depth_stack, hidden_in -> feature, hidden_out, depth_latent, prop_hist_latent
    depth_stack = torch.rand(1, 2, 25, 60)
    hidden_in = torch.randn(1, estimator.get_hidden_dim())
    with torch.inference_mode():
        prop_latent = estimator.prop_hist_encoder(prop_hist)
        depth_latent = estimator.depth_encoder(estimator.pad_depth(depth_stack))
        hidden_out = estimator.pred_gru(torch.cat([prop_latent, depth_latent], dim=-1), hidden_in)
        torch_outputs = [hidden_out, hidden_out, depth_latent, prop_latent]
    esess = ort.InferenceSession(str(est_path), providers=["CPUExecutionProvider"])
    ort_outputs = esess.run(
        ["feature", "hidden_out", "depth_latent", "prop_hist_latent"],
        {
            "prop_hist": prop_hist.numpy(),
            "depth_stack": depth_stack.numpy(),
            "hidden_in": hidden_in.numpy(),
        },
    )
    names = ["feature", "hidden_out", "depth_latent", "prop_hist_latent"]
    for name, ort_val, torch_val in zip(names, ort_outputs, torch_outputs):
        assert ort_val.shape == tuple(torch_val.shape), (name, ort_val.shape, torch_val.shape)
        assert torch.allclose(torch.from_numpy(ort_val), torch_val, atol=1e-4, rtol=1e-4), (
            f"{name} onnx mismatch max diff {(torch.from_numpy(ort_val) - torch_val).abs().max().item()}"
        )
