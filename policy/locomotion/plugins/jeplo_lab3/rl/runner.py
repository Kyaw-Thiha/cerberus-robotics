# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""OnPolicyRunnerTeacherCTS ported to Isaac Lab 3.0 + rsl-rl-lib 5.5.1.

UNTESTED IN SIMULATOR / UNTESTED WITHOUT TORCH (no torch/Isaac on the CPU-only laptop).

Differences from JEPLO's ``on_policy_runner_teacher_cts.py`` (see
docs/jeplo_lab3_port/breakage_rl.md):
* accepts Lab 3.0's ``TensorDict`` observation groups (``policy`` + ``depth``) *and* JEPLO's old
  ``(obs, extras["observations"]["depth"])`` tuple contract;
* logging uses rsl-rl-lib 5.5.1's ``Logger`` (tensorboard/wandb/neptune) instead of mandatory
  top-level ``wandb`` import, and keeps JEPLO's extra teacher/student reward buffers;
* observation offsets/dims come from ``jeplo_layout.layout_spec.ObservationLayout``;
* checkpoint loading supports JEPLO's split checkpoint dict and rsl-rl 5 split dicts via
  ``checkpoint_io``;
* ``max_minutes`` stops gracefully at the next iteration boundary and ``throughput_logger``
  receives every env step (format of arm_aware_v2/throughput_logging.py);
* ONNX test-case recording is intentionally not ported (minimum viable); ``export_policy_onnx``
  writes the same two ONNX files/names as JEPLO.
"""

from __future__ import annotations

import os
import statistics
import time
from collections import deque

import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils.logger import Logger

from policy.locomotion.jeplo_layout.layout_spec import ObservationLayout

from . import checkpoint_io
from .actor_critic_teacher_cts import ActorCriticTeacherCTS
from .jepa_estimator_sensor_ss import JepaEstimatorSensorSS
from .rollout_storage_jepa_ss import RolloutStorageJepaSS
from .rollout_storage_teacher_cts import RolloutStorageTeacherCTS
from .teacher_cts import TeacherCTS


def split_observation(obs, extras=None):
    """Split a Policy/DEPTH observation from Lab 3.0 ``TensorDict`` or JEPLO tuple form.

    Returns ``(policy_obs_tensor, depth_tensor_or_None)``. Supports:
    * Lab 3.0 ``RslRlVecEnvWrapper``: ``obs["policy"]`` and ``obs["depth"]``;
    * JEPLO ``go2_parkour.rsl_rl_wrapper``: ``obs`` tensor + ``extras["observations"]["depth"]``.
    """
    policy_obs = None
    depth = None
    if obs is not None and hasattr(obs, "keys"):
        try:
            keys = list(obs.keys())
        except Exception:  # noqa: BLE001 - exotic mapping
            keys = []
        if "policy" in keys:
            policy_obs = obs["policy"]
            if "depth" in keys:
                depth = obs["depth"]
    if policy_obs is None:
        policy_obs = obs
    if depth is None and isinstance(extras, dict):
        observations = extras.get("observations")
        if isinstance(observations, dict):
            depth = observations.get("depth")
        elif observations is not None and hasattr(observations, "keys") and "depth" in observations:
            depth = observations["depth"]
        if depth is None:
            depth = extras.get("depth")
    return policy_obs, depth


def _unpack_get_observations(output):
    if isinstance(output, tuple):
        obs = output[0]
        extras = output[1] if len(output) > 1 else {}
    else:
        obs, extras = output, {}
    return obs, extras


class OnPolicyRunnerTeacherCTS:
    """JEPLO concurrent teacher-student runner (rsl-rl-lib 5.5.1 / Lab 3.0 port)."""

    def __init__(
        self,
        env,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        layout: ObservationLayout | None = None,
        throughput_logger=None,
        max_minutes: float | None = None,
    ):
        self.cfg = train_cfg
        self.alg_cfg = dict(train_cfg.get("algorithm", {}))
        self.policy_cfg = dict(train_cfg.get("policy", {}))
        self.estimator_cfg = dict(train_cfg.get("estimator", {}))
        self.device = device
        self.env = env
        self.log_dir = log_dir
        self._throughput_logger = throughput_logger
        self.max_minutes = max_minutes

        # Reuse rsl-rl-lib 5.5.1's multi-GPU config builder (sets self.is_distributed,
        # self.gpu_world_size/ranks and self.cfg["multi_gpu"]).
        OnPolicyRunner._configure_multi_gpu(self)

        if layout is None:
            obs_cfg = train_cfg.get("observation", {})
            layout = ObservationLayout(
                arm_aware=bool(obs_cfg.get("arm_aware", False)),
                history_length=int(obs_cfg.get("history_length", 10)),
                height_scan_dim=int(obs_cfg.get("height_scan_dim", 300)),
            )
            layout.check_consistency()
        self._layout = layout

        obs_out = self.env.get_observations()
        obs_container, extras = _unpack_get_observations(obs_out)
        obs_tensor, depth_tensor = split_observation(obs_container, extras)
        num_obs = int(obs_tensor.shape[-1])
        if num_obs != layout.total_obs_dim:
            raise ValueError(
                f"Environment policy observation dim {num_obs} != ObservationLayout.total_obs_dim "
                f"{layout.total_obs_dim} ({layout.to_dict()}). Check your env's observation layout "
                "against policy/locomotion/jeplo_layout/layout_spec.py."
            )
        if depth_tensor is None:
            raise RuntimeError(
                "CTS training requires a depth observation. Expected TensorDict key 'depth' "
                "(Lab 3.0 wrapper) or extras['observations']['depth'] (JEPLO wrapper)."
            )
        self._depth_shape = tuple(int(s) for s in depth_tensor.shape[1:])
        print(f"on policy runner CTS (Lab 3.0 port): num_obs={num_obs}, depth_shape={self._depth_shape}")

        self._num_obs_hist = layout.history_length
        self._student_proprio_dim = layout.frame_dim
        self._student_proprio_hist_dim = layout.proprio_hist_dim
        self._estimator_update_interval = int(self.estimator_cfg.get("update_interval", 5))
        if self._estimator_update_interval <= 0:
            raise ValueError("estimator.update_interval must be positive")

        self._build_jepa_estimator()
        if self._depth_shape != tuple(self._estimator.get_depth_shape()):
            raise ValueError(
                f"depth observation shape {self._depth_shape} != estimator expected "
                f"{self._estimator.get_depth_shape()}"
            )

        policy_cfg = dict(self.policy_cfg)
        policy_cfg.pop("class_name", None)
        configured_jepa_dim = policy_cfg.pop("jepa_feature_dim", None)
        if configured_jepa_dim is not None and int(configured_jepa_dim) != self._sensor_latent_dim:
            raise ValueError(
                f"policy.jepa_feature_dim={configured_jepa_dim} != estimator feature dim "
                f"{self._sensor_latent_dim}"
            )
        policy_cfg.pop("student_proprio_dim", None)
        self._policy_cfg = dict(self.policy_cfg)
        self.alg_cfg.pop("class_name", None)
        policy = ActorCriticTeacherCTS(
            num_actions=self.env.num_actions,
            layout=layout,
            jepa_feature_dim=self._sensor_latent_dim,
            **policy_cfg,
        ).to(self.device)

        self.num_steps_per_env = int(self.cfg["num_steps_per_env"])
        self.save_interval = int(self.cfg["save_interval"])
        student_env_ratio = float(self.alg_cfg.get("student_env_ratio", 0.25))
        teacher_num_envs = self._get_teacher_num_envs(self.env.num_envs, student_env_ratio)
        storage = RolloutStorageTeacherCTS(
            num_envs=self.env.num_envs,
            teacher_num_envs=teacher_num_envs,
            num_transitions_per_env=self.num_steps_per_env,
            obs_shape=[num_obs],
            high_feature_shape=[self._sensor_latent_dim],
            actions_shape=[self.env.num_actions],
            device=self.device,
        )
        self.alg = TeacherCTS(
            policy,
            storage=storage,
            num_envs=self.env.num_envs,
            device=self.device,
            **self.alg_cfg,
            multi_gpu_cfg=self.cfg.get("multi_gpu"),
        )
        print(f"Using algorithm class: {TeacherCTS}")
        self._init_estimator_storage()

        self.cfg.setdefault("empirical_normalization", False)
        self.empirical_normalization = bool(self.cfg["empirical_normalization"])
        if self.empirical_normalization:
            from rsl_rl.modules import EmpiricalNormalization

            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            print(
                "[WARNING] empirical_normalization=True: JEPLO v1 checkpoints contain no normalizer state; "
                "normalizer statistics are not restorable across layout expansion."
            )
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)

        self.logger = Logger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=getattr(self.env, "cfg", None),
            num_envs=self.env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
        )
        self.disable_logs = self.logger.disable_logs
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self._internal_step_counter = 0

    # ------------------------------------------------------------------ construction helpers
    def _build_jepa_estimator(self):
        est_cfg = self.estimator_cfg
        self._estimator = JepaEstimatorSensorSS(
            temporal_steps=self._num_obs_hist,
            num_one_step_obs=self._student_proprio_dim,
            prop_hist_dim=self._student_proprio_hist_dim,
            num_depth_channels=int(est_cfg.get("num_depth_channels", 2)),
            action_hist_dim=self.env.num_actions * self._estimator_update_interval,
            activation=str(est_cfg.get("activation", "elu")),
            max_grad_norm=float(est_cfg.get("max_grad_norm", 10.0)),
            learning_rate=float(est_cfg.get("learning_rate", 5.0e-4)),
            sigreg_num_slices=int(est_cfg.get("sigreg_num_slices", 512)),
            sigreg_coef=float(est_cfg.get("sigreg_coef", 0.1)),
        ).to(self.device)
        self._sensor_latent_dim = self._estimator.get_feature_dim()
        print(f"JEPA sensor estimator latent dim: {self._sensor_latent_dim}")
        print(f"JEPA sensor estimator has {sum(p.numel() for p in self._estimator.parameters())} parameters")

    def _init_estimator_storage(self):
        self._num_mini_batches_jepa = int(self.estimator_cfg.get("num_mini_batches", 2))
        self._num_learning_epochs_jepa = int(self.estimator_cfg.get("num_learning_epochs", 5))
        self.estimator_storage = RolloutStorageJepaSS(
            num_envs=self.env.num_envs,
            num_transitions_per_env=self.num_steps_per_env // self._estimator_update_interval + 1,
            prop_hist_shape=(self._estimator.prop_hist_dim,),
            depth_stack_shape=self._estimator.get_depth_shape(),
            action_hist_shape=(self.env.num_actions * self._estimator_update_interval,),
            gru_hidden_dim=self._estimator.get_hidden_dim(),
            device=self.device,
        )
        self.estimator_transition = RolloutStorageJepaSS.Transition()

    @staticmethod
    def _get_teacher_num_envs(num_envs, student_env_ratio):
        student_num_envs = round(num_envs * student_env_ratio)
        student_num_envs = max(0, min(num_envs - 1, student_num_envs))
        return num_envs - student_num_envs

    # ------------------------------------------------------------------ learning loop
    def _step_counter(self) -> int:
        unwrapped = getattr(self.env, "unwrapped", self.env)
        value = getattr(unwrapped, "common_step_counter", None)
        if value is None:
            return int(self._internal_step_counter)
        return int(value)

    def _set_step_counter(self, value: int) -> None:
        unwrapped = getattr(self.env, "unwrapped", self.env)
        if hasattr(unwrapped, "common_step_counter"):
            unwrapped.common_step_counter = int(value)
        self._internal_step_counter = int(value)

    def _get_obs_depth(self):
        out = self.env.get_observations()
        obs_container, extras = _unpack_get_observations(out)
        obs_tensor, depth_tensor = split_observation(obs_container, extras)
        if depth_tensor is None:
            raise RuntimeError("environment returned no depth observation")
        return obs_tensor.to(self.device), depth_tensor.to(self.device)

    def _curriculum_state(self) -> dict:
        unwrapped = getattr(self.env, "unwrapped", self.env)
        getter = getattr(unwrapped, "get_curriculum_state", None)
        if callable(getter):
            return dict(getter())
        return {"common_step_counter": self._step_counter()}

    def _restore_curriculum_state(self, curriculum_state: dict) -> None:
        unwrapped = getattr(self.env, "unwrapped", self.env)
        loader = getattr(unwrapped, "load_curriculum_state", None)
        if callable(loader):
            loader(curriculum_state)
        if "common_step_counter" in curriculum_state:
            try:
                unwrapped.common_step_counter = int(curriculum_state["common_step_counter"])
            except (AttributeError, TypeError, ValueError):
                pass
        self._internal_step_counter = int(curriculum_state.get("common_step_counter", 0))

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        max_minutes = self.max_minutes if self.max_minutes is not None else self.cfg.get("max_minutes")
        self.logger.init_logging_writer()
        obs, depth_stack = self._get_obs_depth()
        self.train_mode()

        teacher_rewbuffer = deque(maxlen=100)
        teacher_lenbuffer = deque(maxlen=100)
        student_rewbuffer = deque(maxlen=100)
        student_lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        estimator_hidden = torch.zeros(self.env.num_envs, self._estimator.get_hidden_dim(), device=self.device)
        sensor_latent = torch.zeros(self.env.num_envs, self._sensor_latent_dim, device=self.device)
        est_proprio_hist = self.alg.policy.extract_student_proprio_hist(obs).clone()
        est_depth_stack = depth_stack.clone()
        est_action_hist = torch.zeros(
            self.env.num_envs, self._estimator_update_interval, self.env.num_actions, device=self.device
        )
        estimator_interval_dones = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        estimator_has_pending_transition = False

        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
            estimator_params = [self._estimator.state_dict()]
            torch.distributed.broadcast_object_list(estimator_params, src=0)
            self._estimator.load_state_dict(estimator_params[0])

        run_start = time.monotonic()
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + int(num_learning_iterations)
        stopped_by_time = False
        last_loss_dict = None

        for it in range(start_iter, tot_iter):
            if max_minutes is not None and max_minutes > 0 and (time.monotonic() - run_start) >= float(max_minutes) * 60.0:
                print(
                    f"[max_minutes] stopping gracefully before iteration {it} "
                    f"(elapsed {time.monotonic() - run_start:.1f}s >= {max_minutes} min)"
                )
                stopped_by_time = True
                break

            self.alg.set_iteration(it)
            is_schedule_boundary = it == start_iter or it in (
                self.alg.warmup_end_iteration,
                self.alg.full_cts_iteration,
            )
            is_ramp_summary = (
                self.alg.warmup_end_iteration < it < self.alg.full_cts_iteration
                and (it - self.alg.warmup_end_iteration) % 500 == 0
            )
            if is_schedule_boundary or is_ramp_summary:
                self.alg.log_rollout_schedule(it)
            start = time.time()

            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    estimator_collect = self._step_counter() % self._estimator_update_interval == 0
                    if estimator_collect:
                        if estimator_has_pending_transition:
                            self.process_estimator_step(estimator_interval_dones, est_action_hist.flatten(1))
                        estimator_interval_dones[:] = False
                        est_action_hist.zero_()

                        self.record_estimator_data(
                            prop_hist=est_proprio_hist,
                            depth_stack=est_depth_stack,
                            hidden_states=estimator_hidden,
                        )
                        estimator_feature, estimator_hidden = self._estimator(
                            prop_hist=est_proprio_hist,
                            depth_stack=est_depth_stack,
                            hidden=estimator_hidden,
                        )
                        sensor_latent = estimator_feature
                        estimator_has_pending_transition = True

                    actions = self.alg.act(obs, sensor_latent)
                    step_output = self.env.step(actions.to(self.env.device))
                    obs_td, rewards, dones, extras = step_output
                    next_obs, next_depth = split_observation(obs_td, extras)
                    if next_depth is None:
                        raise RuntimeError("environment step returned no depth observation")
                    obs = next_obs.to(self.device)
                    depth_stack = next_depth.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    obs = self.obs_normalizer(obs)
                    self._internal_step_counter += 1
                    if self._throughput_logger is not None:
                        self._throughput_logger.update(int(self.env.num_envs))

                    done_mask = dones.bool()
                    est_action_hist = torch.cat([est_action_hist[:, 1:], actions.unsqueeze(1)], dim=1)
                    estimator_interval_dones |= done_mask
                    estimator_hidden[done_mask] = 0
                    sensor_latent[done_mask] = 0
                    est_action_hist[done_mask] = 0
                    est_depth_stack[:] = depth_stack
                    est_proprio_hist[:] = self.alg.policy.extract_student_proprio_hist(obs)

                    self.alg.process_env_step(rewards, dones, extras)
                    self.logger.process_env_step(rewards, dones, extras)

                    cur_reward_sum += rewards
                    cur_episode_length += 1
                    done_ids = (dones > 0).nonzero(as_tuple=False).flatten()
                    if done_ids.numel() > 0:
                        teacher_done_mask = torch.isin(done_ids, self.alg.teacher_env_idxs)
                        teacher_done_ids = done_ids[teacher_done_mask]
                        student_done_ids = done_ids[~teacher_done_mask]
                        teacher_rewbuffer.extend(cur_reward_sum[teacher_done_ids].cpu().numpy().tolist())
                        teacher_lenbuffer.extend(cur_episode_length[teacher_done_ids].cpu().numpy().tolist())
                        student_rewbuffer.extend(cur_reward_sum[student_done_ids].cpu().numpy().tolist())
                        student_lenbuffer.extend(cur_episode_length[student_done_ids].cpu().numpy().tolist())
                        cur_reward_sum[done_ids] = 0
                        cur_episode_length[done_ids] = 0

                if estimator_has_pending_transition:
                    self.process_estimator_step(estimator_interval_dones, est_action_hist.flatten(1))
                    estimator_has_pending_transition = False
                    estimator_interval_dones[:] = False
                    est_action_hist.zero_()

                stop = time.time()
                collection_time = stop - start
                start = stop
                self.alg.compute_returns(obs, sensor_latent)

            loss_dict = self.alg.update()
            estimator_losses = self.update_estimator()
            loss_dict.update(estimator_losses)
            learn_time = time.time() - start
            last_loss_dict = dict(loss_dict)
            # JEPLO convention: checkpoint written after an update; resuming at ``it`` continues at it+1.
            self.current_learning_iteration = it + 1
            collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
            self.tot_timesteps += collection_size
            self.tot_time += collection_time + learn_time

            if self.log_dir is not None and not self.disable_logs:
                self.logger.log(
                    it=it,
                    start_it=start_iter,
                    total_it=tot_iter,
                    collect_time=collection_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    learning_rate=self.alg.learning_rate,
                    action_std=self.alg.policy.action_std,
                    rnd_weight=None,
                )
                writer = self.logger.writer
                if writer is not None and hasattr(writer, "add_scalar"):
                    if teacher_rewbuffer:
                        writer.add_scalar("Train/mean_teacher_reward", statistics.mean(teacher_rewbuffer), it)
                        writer.add_scalar(
                            "Train/mean_teacher_episode_length", statistics.mean(teacher_lenbuffer), it
                        )
                    if student_rewbuffer:
                        writer.add_scalar("Train/mean_student_reward", statistics.mean(student_rewbuffer), it)
                        writer.add_scalar(
                            "Train/mean_student_episode_length", statistics.mean(student_lenbuffer), it
                        )
            else:
                print(
                    f"[iter {it + 1}/{tot_iter}] collect={collection_time:.2f}s learn={learn_time:.2f}s "
                    + " ".join(f"{key}={value:.4f}" for key, value in loss_dict.items()),
                    flush=True,
                )

            if it % self.save_interval == 0:
                self._save_checkpoint_and_export(f"model_{it}.pt", obs, depth_stack)

        if self.current_learning_iteration > 0:
            last_completed_iteration = self.current_learning_iteration - 1
            self._save_checkpoint_and_export(f"model_{last_completed_iteration}.pt", obs, depth_stack)
        if self._throughput_logger is not None:
            elapsed = time.monotonic() - run_start
            window = float(getattr(self._throughput_logger, "window_s", 0.0))
            if not getattr(self._throughput_logger, "written", False) and elapsed >= window > 0.0:
                self._throughput_logger.finalize()
        self.logger.stop_logging_writer()
        return {"last_loss_dict": last_loss_dict, "stopped_by_time": stopped_by_time}

    # ------------------------------------------------------------------ estimator helpers
    def record_estimator_data(self, prop_hist, depth_stack, hidden_states):
        # Clone: the learn loop reuses/updates these buffers in place before the pending
        # transition is flushed into storage at the next estimator interval (a bare .detach()
        # aliases the live buffer and stores the later-step values instead of the values at
        # collection time).
        self.estimator_transition.proprio_hist = prop_hist.detach().clone()
        self.estimator_transition.depth_stack = depth_stack.detach().clone()
        self.estimator_transition.hidden_states = hidden_states.detach().clone()

    def process_estimator_step(self, dones, action_hist):
        self.estimator_transition.action_hist = action_hist.detach().clone()
        self.estimator_transition.dones = dones.detach().clone()
        self.estimator_storage.add_transitions(self.estimator_transition)
        self.estimator_transition.clear()

    def update_estimator(self):
        if self.estimator_storage.step == 0:
            return {}
        metrics = {}
        for batch in self.estimator_storage.mini_batch_generator(
            self._num_mini_batches_jepa, self._num_learning_epochs_jepa
        ):
            loss_dict = self._estimator.update(batch)
            for key, value in loss_dict.items():
                metrics.setdefault(key, []).append(value)
        self.estimator_storage.clear()
        return {f"jepa_{key}": sum(values) / len(values) for key, values in metrics.items()}

    # ------------------------------------------------------------------ checkpointing
    def _save_checkpoint_and_export(self, filename: str, obs, depth_stack):
        if self.log_dir is None or self.disable_logs:
            return
        try:
            self.save(os.path.join(self.log_dir, filename))
            if self.cfg.get("export_onnx_on_save", False):
                model_dir = os.path.join(self.log_dir, "exported")
                os.makedirs(model_dir, exist_ok=True)
                self.export_policy_onnx(model_dir)
        finally:
            self.train_mode()

    def save(self, path: str, infos=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "student_encoder_optimizer_state_dict": self.alg.optimizer_student_encoder.state_dict(),
            "estimator_state_dict": self._estimator.state_dict(),
            "estimator_optimizer_state_dict": self._estimator.optimizer.state_dict(),
            "iter": self.current_learning_iteration - 1,
            "completed_iterations": self.current_learning_iteration,
            "curriculum_state": self._curriculum_state(),
            "tot_timesteps": self.tot_timesteps,
            "infos": infos,
        }
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
        torch.save(saved_dict, path)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        loaded_dict = torch.load(path, map_location=map_location or self.device, weights_only=False)
        fmt = checkpoint_io.classify_checkpoint(loaded_dict)
        state_dict = checkpoint_io.extract_policy_state_dict(loaded_dict)
        is_cts_checkpoint = fmt == checkpoint_io.JEPLO_FORMAT_CTS or any(
            str(key).startswith("student_encoder.") for key in state_dict
        )
        if is_cts_checkpoint:
            self.alg.policy.load_state_dict(state_dict)
        else:
            missing, unexpected = self.alg.policy.load_state_dict(state_dict, strict=False)
            bad_missing = [key for key in missing if not str(key).startswith("student_encoder.")]
            if bad_missing or unexpected:
                raise RuntimeError(
                    "Checkpoint does not match the CTS teacher modules. "
                    f"Missing: {bad_missing}. Unexpected: {unexpected}."
                )
            print(
                "[INFO] Loaded teacher-only checkpoint into CTS policy; student encoder remains randomly initialized."
            )

        if self.empirical_normalization and "obs_norm_state_dict" in loaded_dict:
            self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])

        if load_optimizer and is_cts_checkpoint and "optimizer_state_dict" in loaded_dict:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            self.alg.optimizer_student_encoder.load_state_dict(loaded_dict["student_encoder_optimizer_state_dict"])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]

        estimator_sd = checkpoint_io.extract_estimator_state_dict(loaded_dict)
        if estimator_sd is not None:
            self._estimator.load_state_dict(estimator_sd)
            if (
                load_optimizer
                and is_cts_checkpoint
                and "estimator_optimizer_state_dict" in loaded_dict
            ):
                self._estimator.optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])

        if "completed_iterations" in loaded_dict:
            self.current_learning_iteration = int(loaded_dict["completed_iterations"])
        elif "iter" in loaded_dict:
            self.current_learning_iteration = int(loaded_dict["iter"]) + 1
        else:
            self.current_learning_iteration = 0
        self.alg.set_iteration(self.current_learning_iteration)

        if load_optimizer and is_cts_checkpoint:
            curriculum_state = loaded_dict.get("curriculum_state")
            if curriculum_state is None:
                print(
                    "[WARNING] Legacy checkpoint has no curriculum_state; restoring only the global "
                    "step counter from completed_iterations * num_steps_per_env."
                )
                curriculum_state = {
                    "common_step_counter": self.current_learning_iteration * self.num_steps_per_env
                }
            self._restore_curriculum_state(curriculum_state)
            default_timesteps = (
                self.current_learning_iteration
                * self.num_steps_per_env
                * self.env.num_envs
                * self.gpu_world_size
            )
            self.tot_timesteps = int(loaded_dict.get("tot_timesteps", default_timesteps))
            print(
                f"[INFO] Resuming CTS training at iteration {self.current_learning_iteration} "
                f"with environment step counter {self._step_counter()}."
            )
        return loaded_dict.get("infos")

    # ------------------------------------------------------------------ modes / inference / export
    def train_mode(self):
        self.alg.policy.train()
        self._estimator.train()
        if self.empirical_normalization:
            self.obs_normalizer.train()

    def eval_mode(self):
        self.alg.policy.eval()
        self._estimator.eval()
        if self.empirical_normalization:
            self.obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path: str):
        self.logger.git_status_repos.append(repo_file_path)

    def get_inference_policy(self, device=None):
        self.eval_mode()
        if device is not None:
            self.alg.policy.to(device)
            self._estimator.to(device)
            if self.empirical_normalization:
                self.obs_normalizer.to(device)

        class _InferencePolicy:
            def __init__(self, runner: OnPolicyRunnerTeacherCTS):
                self.policy = runner.alg.policy
                self.estimator = runner._estimator
                self.obs_normalizer = runner.obs_normalizer
                self.empirical_normalization = runner.empirical_normalization
                self.update_interval = runner._estimator_update_interval
                self.sensor_latent_dim = runner._sensor_latent_dim
                self.step_counter = 0
                self.hidden = None
                self.sensor_latent = None

            def _run_sensor_estimator(self, prop_hist, depth_stack):
                prop_hist_latent = self.estimator.prop_hist_encoder(prop_hist)
                depth_padded = self.estimator.pad_depth(depth_stack)
                depth_latent = self.estimator.depth_encoder(depth_padded)
                gru_input = torch.cat([prop_hist_latent, depth_latent], dim=-1)
                hidden_out = self.estimator.pred_gru(gru_input, self.hidden)
                feature = hidden_out.detach()
                return feature, hidden_out.detach()

            @torch.inference_mode()
            def __call__(self, obs, extras=None):
                obs_tensor, depth_stack = split_observation(obs, extras)
                if self.empirical_normalization:
                    obs_tensor = self.obs_normalizer(obs_tensor)
                B = obs_tensor.shape[0]
                dev = obs_tensor.device
                if self.hidden is None:
                    hidden_dim = self.estimator.get_hidden_dim()
                    self.hidden = torch.zeros(B, hidden_dim, device=dev)
                    self.sensor_latent = torch.zeros(B, self.sensor_latent_dim, device=dev)
                if depth_stack is None:
                    raise ValueError("Inference policy requires a depth observation.")
                prop_hist = self.policy.extract_student_proprio_hist(obs_tensor)
                depth_stack = depth_stack.to(dev)
                if self.step_counter % self.update_interval == 0:
                    feature_high, self.hidden = self._run_sensor_estimator(prop_hist, depth_stack)
                    self.sensor_latent = feature_high
                student_latent = self.policy.student_encoder(prop_hist, self.sensor_latent)
                current_proprio = prop_hist[..., : self.policy.student_proprio_dim]
                actions = self.policy.actor(torch.cat([current_proprio, student_latent], dim=-1))
                self.step_counter += 1
                return actions

            def reset(self, dones):
                if self.hidden is not None:
                    self.hidden[dones] = 0
                    self.sensor_latent[dones] = 0

        return _InferencePolicy(self)

    def export_policy_onnx(self, export_dir: str):
        """Export student policy.onnx and sensor_estimator.onnx (JEPLO names/shapes).

        Requires torch.onnx + onnxscript (5.5.1 metadata requires onnxscript>=0.5.4); not run on
        the CPU-only laptop. Default opset 20 matches JEPLO's export; configurable via
        ``cfg['onnx_opset']``.
        """
        import copy

        import torch.onnx

        os.makedirs(export_dir, exist_ok=True)
        self.eval_mode()
        policy = self.alg.policy
        estimator = self._estimator
        opset = int(self.cfg.get("onnx_opset", 20))

        class _PolicyONNX(torch.nn.Module):
            def __init__(self, policy: ActorCriticTeacherCTS):
                super().__init__()
                self.student_encoder = copy.deepcopy(policy.student_encoder)
                self.actor = copy.deepcopy(policy.actor)
                self.student_proprio_dim = policy.student_proprio_dim

            def forward(self, proprio_hist, high_feat):
                student_latent = self.student_encoder(proprio_hist, high_feat)
                current_proprio = proprio_hist[..., : self.student_proprio_dim]
                actor_obs = torch.cat([current_proprio, student_latent], dim=-1)
                return self.actor(actor_obs)

        policy_exporter = _PolicyONNX(policy).to("cpu").eval()
        dummy_proprio_hist = torch.zeros(1, policy.student_proprio_hist_dim)
        dummy_high_feat = torch.zeros(1, policy.jepa_feature_dim)
        policy_path = os.path.join(export_dir, "policy.onnx")
        torch.onnx.export(
            policy_exporter,
            (dummy_proprio_hist, dummy_high_feat),
            policy_path,
            export_params=True,
            opset_version=opset,
            input_names=["proprio_hist", "high_feat"],
            output_names=["actions"],
            dynamic_axes={},
        )
        print(
            f"Policy exported to {policy_path}: proprio_hist ({policy.student_proprio_hist_dim}), "
            f"high_feat ({policy.jepa_feature_dim}) -> actions ({self.env.num_actions})"
        )

        class _SensorEstimatorONNX(torch.nn.Module):
            def __init__(self, estimator: JepaEstimatorSensorSS):
                super().__init__()
                self.depth_encoder = copy.deepcopy(estimator.depth_encoder)
                self.prop_hist_encoder = copy.deepcopy(estimator.prop_hist_encoder)
                self.pred_gru = copy.deepcopy(estimator.pred_gru)
                self.raw_depth_shape = estimator.raw_depth_shape
                self.depth_shape = estimator.depth_shape

            def _pad_depth(self, depth):
                import torch.nn.functional as F

                pad_h = self.depth_shape[0] - self.raw_depth_shape[0]
                pad_w = self.depth_shape[1] - self.raw_depth_shape[1]
                return F.pad(depth, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))

            def forward(self, prop_hist, depth_stack, hidden_in):
                prop_hist_latent = self.prop_hist_encoder(prop_hist)
                depth_padded = self._pad_depth(depth_stack)
                depth_latent = self.depth_encoder(depth_padded)
                gru_input = torch.cat([prop_hist_latent, depth_latent], dim=-1)
                hidden_out = self.pred_gru(gru_input, hidden_in)
                return hidden_out, hidden_out, depth_latent, prop_hist_latent

        est_exporter = _SensorEstimatorONNX(estimator).to("cpu").eval()
        C_est = estimator.num_depth_channels
        H_est, W_est = estimator.raw_depth_shape
        hidden_dim = estimator.get_hidden_dim()
        dummy_prop_hist = torch.zeros(1, estimator.prop_hist_dim)
        dummy_est_depth = torch.zeros(1, C_est, H_est, W_est)
        dummy_hidden = torch.zeros(1, hidden_dim)
        est_path = os.path.join(export_dir, "sensor_estimator.onnx")
        torch.onnx.export(
            est_exporter,
            (dummy_prop_hist, dummy_est_depth, dummy_hidden),
            est_path,
            export_params=True,
            opset_version=opset,
            input_names=["prop_hist", "depth_stack", "hidden_in"],
            output_names=["feature", "hidden_out", "depth_latent", "prop_hist_latent"],
            dynamic_axes={},
        )
        print(
            f"Sensor estimator exported to {est_path}: prop_hist ({estimator.prop_hist_dim}), "
            f"depth_stack ({C_est}, {H_est}, {W_est}), hidden_in ({hidden_dim})"
        )


__all__ = ["OnPolicyRunnerTeacherCTS", "split_observation"]
