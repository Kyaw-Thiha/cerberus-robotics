# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Runner for the whole-body joint policy: stages, quick test, restarts, checkpoints, curves.

Frozen JEPA estimator runs in eval mode with no optimizer step or storage; rewards/values/returns
are (T, N, 2) in (loco, hand) order; stage timing is wall clock per update. A NaN loss or
episode-length collapse triggers at most one restart (reload last good checkpoint, divide learning
rates by 3). Env hooks live on env.unwrapped and are resolved once in __init__. UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

from policy.locomotion.jeplo_layout.whole_body_layout import (
    ESTIMATOR_FRAME_DIM,
    joint_body_layout,
)
from policy.locomotion.plugins.jeplo_lab3.env.joint_names import (
    ARM_JOINT_NAMES,
    POLICY_JOINT_NAMES,
)
from policy.locomotion.tasks.whole_body_v1.config import config_hash
from policy.locomotion.tasks.whole_body_v1.stages import StageClock, long_start

from . import checkpoint_io
from .jepa_estimator_sensor_ss import JepaEstimatorSensorSS
from .whole_body_algorithm import WholeBodyPPO, WholeBodyRolloutStorage
from .whole_body_policy import LEG_ACTIONS, NUM_ACTIONS, build_whole_body_policy
from .whole_body_warm_start import (
    detect_old_layout,
    is_whole_body_state_dict,
    warm_start_estimator_state_dict,
    warm_start_policy_state_dict,
)

STEP_DT_S = 0.02
QUICK_TEST_N_PER_GROUP = 256
QUICK_TEST_DURATION_S = 10.0
QUICK_TEST_ERROR_WINDOW_S = 2.0
QUICK_TEST_GROUPS = ("standing_reachable", "standing_low", "walking_0.5")
COLLAPSE_FRACTION = 0.25
COLLAPSE_PATIENCE = 100
ESTIMATOR_UPDATE_INTERVAL = 5
LICENSE = "GPL-3.0"
ACTION_JOINT_NAMES = POLICY_JOINT_NAMES + ARM_JOINT_NAMES
REQUIRED_UNWRAPPED_METHODS = (
    "set_stage",
    "begin_quick_test",
    "end_quick_test",
    "fall_mask",
    "hand_error",
    "hand_state",
)


def split_observation(obs, extras=None):
    """Return (policy_obs, depth_or_None) from TensorDict/dict or (obs, extras) forms."""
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
        return output[0], (output[1] if len(output) > 1 else {})
    return output, {}


def extract_estimator_prop_hist(observations, history_length: int) -> torch.Tensor:
    """First 62 columns of each history frame (the frozen v2.1 estimator input)."""
    flat = observations[..., : history_length * 77]
    frames = flat.reshape(*flat.shape[:-1], history_length, 77)
    return frames[..., :ESTIMATOR_FRAME_DIM].reshape(*flat.shape[:-1], history_length * ESTIMATOR_FRAME_DIM)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial no-fall rate."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return (low, high)


def _as_float(value) -> float:
    if hasattr(value, "detach"):
        return float(value.detach().cpu().reshape(-1)[0])
    return float(value)


class MetricsWriter:
    """Append one metrics record per update to metrics.jsonl and optional TensorBoard."""

    def __init__(self, log_dir: str | None, tensorboard: bool = True):
        self.path = None
        self._writer = None
        self._tb_step = 0
        if log_dir is None:
            return
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, "metrics.jsonl")
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(log_dir=log_dir)
            except Exception:  # noqa: BLE001 - tensorboard is optional
                self._writer = None

    def write(self, record: dict, scalars: dict | None = None) -> None:
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, default=float) + "\n")
        if self._writer is not None:
            for key, value in (scalars or {}).items():
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    self._writer.add_scalar(key, float(value), self._tb_step)
            self._writer.flush()
        self._tb_step += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class WholeBodyRunner:
    """Training runner for the joint whole-body policy."""

    def __init__(
        self,
        env,
        train_cfg: dict,
        task_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
        layout=None,
        stage: str = "short",
        time_budget_s: float | None = None,
        stage_clock=None,
        max_minutes: float | None = None,
    ):
        self.env = env
        self.cfg = dict(train_cfg)
        self.task_cfg = dict(task_cfg)
        self.alg_cfg = dict(self.cfg.get("algorithm", {}))
        self.policy_cfg = dict(self.cfg.get("policy", {}))
        self.estimator_cfg = dict(self.cfg.get("estimator", {}))
        self.device = device
        self.log_dir = log_dir
        self.max_minutes = max_minutes if max_minutes is not None else self.cfg.get("run", {}).get("max_minutes")
        self.network = str(
            self.task_cfg.get("switches", {}).get("network", self.policy_cfg.get("network", "jeplo_cts"))
        )
        self.config_hash = config_hash(self.task_cfg)
        self.run_stage = stage if stage in ("short", "long") else "short"
        self.time_budget_s = time_budget_s
        self.quick_tests = []
        self.restart_count = 0
        self.restart_events = []
        self.last_checkpoint = None
        self.last_good_checkpoint = None
        self.last_loss_dict = None
        self.early_error_m = None
        self.final_error_m = None
        self.gate_result = None
        self.export_ok = True
        self.last_quick_test = None
        self.resume_events = []
        self._early_quick_done = False
        self._final_quick_done = False
        self._best_ep_len = None
        self._collapse_updates = 0

        unwrapped = env.unwrapped
        for name in REQUIRED_UNWRAPPED_METHODS:
            if not callable(getattr(unwrapped, name, None)):
                raise AttributeError(f"env.unwrapped.{name} must be callable (whole-body env interface)")
        if not hasattr(unwrapped, "quick_test_groups"):
            raise AttributeError("env.unwrapped.quick_test_groups must exist")
        self._unwrapped = unwrapped

        obs_cfg = self.task_cfg.get("observation", {})
        history_length = int(obs_cfg.get("history_length", 10))
        if layout is None:
            layout = joint_body_layout(history_length=history_length)
        self._layout = layout
        if self.network == "jeplo_cts" and layout.history_length != 10:
            raise ValueError(
                f"jeplo_cts needs the v2.1 10-frame history (frozen estimator input {10 * 62}), "
                f"got history_length={layout.history_length}"
            )

        out = self.env.get_observations()
        obs_container, extras = _unpack_get_observations(out)
        obs_tensor, depth_tensor = split_observation(obs_container, extras)
        if self.network == "jeplo_cts" and depth_tensor is None:
            raise RuntimeError("jeplo_cts whole-body training requires a depth observation")
        num_obs = int(obs_tensor.shape[-1])
        if num_obs != layout.total_obs_dim:
            raise ValueError(
                f"environment observation dim {num_obs} != whole-body layout total_obs_dim {layout.total_obs_dim}"
            )
        self.num_obs = num_obs
        self.num_steps_per_env = int(self.cfg["training"]["num_steps_per_env"])
        self.save_interval = int(self.cfg["training"]["save_interval"])
        self.num_envs = int(self.env.num_envs)

        self.policy = build_whole_body_policy(self.network, layout, self.policy_cfg).to(self.device)
        self._build_estimator(depth_tensor)
        self.high_feature_dim = self._sensor_latent_dim if self.network == "jeplo_cts" else 1

        student_env_ratio = float(self.alg_cfg.get("student_env_ratio", 0.25))
        teacher_num_envs = self._get_teacher_num_envs(self.num_envs, student_env_ratio)
        storage = WholeBodyRolloutStorage(
            num_envs=self.num_envs,
            teacher_num_envs=teacher_num_envs,
            num_transitions_per_env=self.num_steps_per_env,
            obs_shape=[num_obs],
            high_feature_shape=[self.high_feature_dim],
            actions_shape=[NUM_ACTIONS],
            num_heads=2,
            device=self.device,
        )
        self.alg = WholeBodyPPO(
            self.policy,
            storage=storage,
            num_envs=self.num_envs,
            device=self.device,
            **self._algorithm_kwargs(),
        )
        hard_ground_mask = getattr(self._unwrapped, "hard_ground_mask", None)
        lock_getter = getattr(self._unwrapped, "arm_lock_mask", None)
        lock_mask = lock_getter() if callable(lock_getter) else lock_getter
        if hard_ground_mask is not None and hasattr(self.alg, "set_env_groups"):
            self.alg.set_env_groups(hard_ground_mask, lock_mask=lock_mask)
        if stage_clock is None:
            initial = long_start(self.task_cfg) if self.run_stage == "long" else "short"
            stage_clock = StageClock(self.task_cfg, stage=initial, time_budget_s=time_budget_s)
        self.stage_clock = stage_clock
        self.stage_log = [{"stage": self.stage_clock.stage, "started_at": datetime.now(UTC).isoformat()}]
        self._last_env_stage = None
        self.current_learning_iteration = 0
        self.tot_timesteps = 0
        self.metrics_writer = MetricsWriter(log_dir)

    def _algorithm_kwargs(self):
        keys = (
            "num_learning_epochs",
            "num_mini_batches",
            "clip_param",
            "gamma",
            "lam",
            "value_loss_coef",
            "entropy_coef",
            "learning_rate",
            "student_encoder_learning_rate",
            "student_encoder_loss_coef",
            "max_grad_norm",
            "use_clipped_value_loss",
            "schedule",
            "desired_kl",
            "student_env_ratio",
            "warmup_iters",
            "normalize_advantage_per_mini_batch",
            "normalize_advantage_per_group",
            "critic_only_updates",
        )
        return {key: self.alg_cfg[key] for key in keys if key in self.alg_cfg}

    @staticmethod
    def _get_teacher_num_envs(num_envs, student_env_ratio):
        student_num_envs = round(num_envs * student_env_ratio)
        student_num_envs = max(0, min(num_envs - 1, student_num_envs))
        return num_envs - student_num_envs

    def _build_estimator(self, depth_tensor):
        est_cfg = self.estimator_cfg
        self._estimator_interval = int(est_cfg.get("update_interval", ESTIMATOR_UPDATE_INTERVAL))
        if self.network != "jeplo_cts":
            self._estimator = None
            self._sensor_latent_dim = 0
            return
        self._estimator = JepaEstimatorSensorSS(
            temporal_steps=10,
            num_one_step_obs=ESTIMATOR_FRAME_DIM,
            prop_hist_dim=10 * ESTIMATOR_FRAME_DIM,
            num_depth_channels=int(est_cfg.get("num_depth_channels", 2)),
            action_hist_dim=LEG_ACTIONS * self._estimator_interval,
            activation=str(est_cfg.get("activation", "elu")),
            max_grad_norm=float(est_cfg.get("max_grad_norm", 10.0)),
            learning_rate=float(est_cfg.get("learning_rate", 5.0e-4)),
            sigreg_num_slices=int(est_cfg.get("sigreg_num_slices", 512)),
            sigreg_coef=float(est_cfg.get("sigreg_coef", 0.1)),
        ).to(self.device)
        self._sensor_latent_dim = self._estimator.get_feature_dim()
        # The estimator is frozen: eval mode, no optimizer step, no storage.
        self._estimator.eval()
        for param in self._estimator.parameters():
            param.requires_grad_(False)
        self._estimator.optimizer = None
        depth_shape = tuple(int(s) for s in depth_tensor.shape[1:])
        if depth_shape != tuple(self._estimator.get_depth_shape()):
            raise ValueError(
                f"depth observation shape {depth_shape} != estimator expected "
                f"{self._estimator.get_depth_shape()}"
            )

    # ------------------------------------------------------------------ observation helpers
    def _obs_depth(self):
        out = self.env.get_observations()
        obs_container, extras = _unpack_get_observations(out)
        obs_tensor, depth_tensor = split_observation(obs_container, extras)
        obs = obs_tensor.to(self.device)
        if self.network == "jeplo_cts":
            if depth_tensor is None:
                raise RuntimeError("jeplo_cts whole-body training requires a depth observation")
            return obs, depth_tensor.to(self.device)
        return obs, None

    def _step_env(self, actions):
        obs_next, rewards, dones, extras = self.env.step(actions)
        next_obs, next_depth = split_observation(obs_next, extras)
        obs = next_obs.to(self.device)
        depth = None
        if self.network == "jeplo_cts":
            if next_depth is None:
                raise RuntimeError("jeplo_cts whole-body training requires a depth observation")
            depth = next_depth.to(self.device)
        return obs, depth, rewards, dones, extras

    def _estimator_inputs(self, obs):
        return extract_estimator_prop_hist(obs, self._layout.history_length)

    def _run_estimator(self, obs, depth, hidden):
        if self._estimator is None:
            return torch.zeros(obs.shape[0], self.high_feature_dim, device=self.device), hidden
        feature, hidden_out = self._estimator(
            prop_hist=self._estimator_inputs(obs), depth_stack=depth, hidden=hidden
        )
        return feature, hidden_out

    # ------------------------------------------------------------------ stages and metrics
    def _sync_stage(self):
        stage = self.stage_clock.stage
        if stage != self.stage_log[-1]["stage"]:
            self.stage_log.append(
                {"stage": stage, "started_at": datetime.now(UTC).isoformat()}
            )
            print(f"[wb stage] entered stage {stage}", flush=True)
        disturb = bool(self.stage_clock.disturbances_allowed())
        key = (stage, disturb)
        if key != self._last_env_stage:
            self._unwrapped.set_stage(stage, disturb)
            self._last_env_stage = key

    def _hand_error_medians(self):
        pos_err, rot_err = self._unwrapped.hand_error()
        pos = pos_err.detach().cpu().float() if hasattr(pos_err, "detach") else torch.tensor(pos_err)
        rot = rot_err.detach().cpu().float() if hasattr(rot_err, "detach") else torch.tensor(rot_err)
        return float(pos.median()), float(rot.median())

    def _reset_episode_stats(self, dones, cur_len, cur_reward_heads, fell, stats, hard_mask=None):
        done_ids = (dones > 0).nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0:
            for env_id in done_ids.tolist():
                length = float(cur_len[env_id])
                no_fall = 0.0 if bool(fell[env_id]) else 1.0
                stats["lengths"].append(length)
                stats["rewards"][0].append(float(cur_reward_heads[env_id, 0]))
                stats["rewards"][1].append(float(cur_reward_heads[env_id, 1]))
                stats["no_fall"].append(no_fall)
                if hard_mask is not None:
                    group = "hard" if bool(hard_mask[env_id]) else "flat"
                    stats[f"lengths_{group}"].append(length)
                    stats[f"no_fall_{group}"].append(no_fall)
            cur_len[done_ids] = 0
            cur_reward_heads[done_ids] = 0
            fell[done_ids] = False

    def _accumulate_tensor_log(self, target: dict, values) -> None:
        if not isinstance(values, dict):
            return
        for key, value in values.items():
            if torch.is_tensor(value):
                tensor = value.detach().to(device=self.device, dtype=torch.float32).reshape(-1)[0]
            elif isinstance(value, (int, float)) or hasattr(value, "item"):
                tensor = torch.tensor(_as_float(value), device=self.device, dtype=torch.float32)
            else:
                continue
            target[key] = target.get(key, 0.0) + tensor

    def _finish_tensor_log(self, sums: dict, count: int, names: list | None = None) -> dict:
        if names is None:
            names = list(sums)
        if not names:
            return {}
        values = torch.stack([sums[key] for key in names]).to(torch.float32).cpu().tolist()
        divisor = max(int(count), 1)
        return {key: float(value) / divisor for key, value in zip(names, values)}

    def _extract_reward_heads(self, rewards, extras):
        if isinstance(extras, dict) and extras.get("reward_heads") is not None:
            return extras["reward_heads"].to(self.device).reshape(-1, 2)
        rewards = rewards.to(self.device)
        if rewards.ndim == 2 and rewards.shape[-1] == 2:
            return rewards
        raise RuntimeError("environment did not return extras['reward_heads'] of shape (N, 2)")

    def _new_rollout_state(self):
        hidden = (
            torch.zeros(self.num_envs, self._estimator.get_hidden_dim(), device=self.device)
            if self._estimator is not None
            else None
        )
        sensor_latent = torch.zeros(self.num_envs, self.high_feature_dim, device=self.device)
        return hidden, sensor_latent

    def _terrain_level_record(self) -> dict:
        getter = getattr(self._unwrapped, "terrain_level_summary", None)
        if not callable(getter):
            return {}
        return dict(getter())

    # ------------------------------------------------------------------ learn loop
    def _should_stop(self) -> bool:
        """Hook checked at the top of each update; subclasses may stop cleanly (default: run on)."""
        return False

    def _after_update(self) -> bool:
        """Hook called once per completed update; return True to stop (default: continue)."""
        return False

    def learn(self, num_updates: int):
        start_wall = time.monotonic()
        obs, depth = self._obs_depth()
        self.policy.train()
        if self._estimator is not None:
            self._estimator.eval()
        hidden, sensor_latent = self._new_rollout_state()
        cur_len = torch.zeros(self.num_envs, device=self.device)
        cur_reward_heads = torch.zeros(self.num_envs, 2, device=self.device)
        fell = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        hard_mask_raw = getattr(self._unwrapped, "hard_ground_mask", None)
        hard_mask = (
            torch.as_tensor(hard_mask_raw, device=self.device, dtype=torch.bool).reshape(-1)
            if hard_mask_raw is not None
            else None
        )
        has_hard = bool(hard_mask is not None and hard_mask.any())
        stats = {
            "lengths": deque(maxlen=100),
            "rewards": (deque(maxlen=100), deque(maxlen=100)),
            "no_fall": deque(maxlen=100),
            "lengths_flat": deque(maxlen=100),
            "lengths_hard": deque(maxlen=100),
            "no_fall_flat": deque(maxlen=100),
            "no_fall_hard": deque(maxlen=100),
        }
        updates_run = 0
        stopped_by_time = False
        quick_interval = float(self.cfg.get("run", {}).get("quick_test_minutes", 60)) * 60.0
        last_quick_test = time.monotonic()
        self._sync_stage()

        if self.last_good_checkpoint is None:
            self._save_checkpoint(f"model_{self.current_learning_iteration}.pt", export_onnx=False)

        for _ in range(int(num_updates)):
            if self._should_stop():
                break
            now = time.monotonic()
            if (
                self.max_minutes is not None
                and float(self.max_minutes) > 0
                and (now - start_wall) >= float(self.max_minutes) * 60.0
            ):
                stopped_by_time = True
                break
            if (
                self.run_stage == "short"
                and self.max_minutes
                and not self._early_quick_done
                and (now - start_wall) >= 0.25 * float(self.max_minutes) * 60.0
            ):
                record = self.quick_test(kind="early")
                self.early_error_m = record["groups"][0]["median_pos_error_m"]
                self._early_quick_done = True
                last_quick_test = time.monotonic()
                obs, depth = self._obs_depth()
                hidden, sensor_latent = self._new_rollout_state()
                cur_len.zero_()
                cur_reward_heads.zero_()
                fell.zero_()
            if (
                self.run_stage == "long"
                and quick_interval > 0
                and (now - last_quick_test) >= quick_interval
            ):
                self.quick_test(kind="periodic")
                last_quick_test = time.monotonic()
                obs, depth = self._obs_depth()
                hidden, sensor_latent = self._new_rollout_state()
                cur_len.zero_()
                cur_reward_heads.zero_()
                fell.zero_()
            self._sync_stage()
            update_start = time.monotonic()
            log_sums = {}
            log_count = 0
            group_log_sums = {}
            group_log_count = 0
            storage_group_metrics = {}
            with torch.no_grad():
                for step in range(self.num_steps_per_env):
                    if self._estimator is not None and step % self._estimator_interval == 0:
                        sensor_latent, hidden = self._run_estimator(obs, depth, hidden)
                    actions = self.alg.act(obs, sensor_latent)
                    obs, depth, rewards, dones, extras = self._step_env(actions.to(self.device))
                    dones = dones.to(self.device)
                    cur_len += 1
                    reward_heads = self._extract_reward_heads(rewards, extras)
                    cur_reward_heads += reward_heads
                    falls = torch.as_tensor(self._unwrapped.fall_mask(), dtype=torch.bool, device="cpu")
                    fell |= falls[: self.num_envs].to(self.device)
                    self._reset_episode_stats(
                dones, cur_len, cur_reward_heads, fell, stats, hard_mask if has_hard else None
            )
                    done_mask = dones.bool()
                    self.alg.process_env_step(reward_heads, dones, extras)
                    if self._estimator is not None:
                        hidden[done_mask] = 0
                        sensor_latent[done_mask] = 0
                    if isinstance(extras, dict) and isinstance(extras.get("log"), dict):
                        self._accumulate_tensor_log(log_sums, extras["log"])
                        log_count += 1
                    if isinstance(extras, dict) and isinstance(extras.get("group_reward_log"), dict):
                        self._accumulate_tensor_log(group_log_sums, extras["group_reward_log"])
                        group_log_count += 1
                    self.tot_timesteps += self.num_envs
                self.alg.compute_returns(obs, sensor_latent)
                storage_group_metrics = dict(getattr(self.alg.storage, "group_metrics", {}) or {})

            loss_dict = self.alg.update()
            self.current_learning_iteration += 1
            updates_run += 1
            update_wall = time.monotonic() - update_start
            if self.run_stage == "long":
                self.stage_clock.step(update_wall)
                self._sync_stage()
            self.last_loss_dict = dict(loss_dict)
            pos_err, rot_err = self._hand_error_medians()
            mean_len = float(sum(stats["lengths"]) / len(stats["lengths"])) if stats["lengths"] else 0.0
            no_fall_share = float(sum(stats["no_fall"]) / len(stats["no_fall"])) if stats["no_fall"] else 0.0
            mean_r_heads = [
                float(sum(stats["rewards"][i]) / len(stats["rewards"][i])) if stats["rewards"][i] else 0.0
                for i in range(2)
            ]
            extras_log = self._finish_tensor_log(log_sums, log_count)
            group_reward_log = self._finish_tensor_log(group_log_sums, group_log_count)
            mean_len_flat = (
                float(sum(stats["lengths_flat"]) / len(stats["lengths_flat"]))
                if stats["lengths_flat"]
                else 0.0
            )
            mean_len_hard = (
                float(sum(stats["lengths_hard"]) / len(stats["lengths_hard"]))
                if stats["lengths_hard"]
                else 0.0
            )
            no_fall_flat = (
                float(sum(stats["no_fall_flat"]) / len(stats["no_fall_flat"]))
                if stats["no_fall_flat"]
                else 0.0
            )
            no_fall_hard = (
                float(sum(stats["no_fall_hard"]) / len(stats["no_fall_hard"]))
                if stats["no_fall_hard"]
                else 0.0
            )
            terrain_levels = self._terrain_level_record()
            record = {
                "time": datetime.now(UTC).isoformat(),
                "wall_time_s": time.monotonic() - start_wall,
                "update": self.current_learning_iteration,
                "stage": self.stage_clock.stage,
                "disturb": bool(self.stage_clock.disturbances_allowed()),
                "learning_rate": float(self.alg.learning_rate),
                "losses": {key: float(value) for key, value in loss_dict.items()},
                "mean_episode_length": mean_len,
                "no_fall_share": no_fall_share,
                "mean_reward_loco": mean_r_heads[0],
                "mean_reward_hand": mean_r_heads[1],
                "median_hand_pos_error_m": pos_err,
                "median_hand_rot_error_rad": rot_err,
                "extras_log": extras_log,
                "group_reward_log": group_reward_log,
                "storage_group_metrics": storage_group_metrics,
            }
            if has_hard:
                record.update(
                    {
                        "mean_episode_length_flat": mean_len_flat,
                        "mean_episode_length_hard": mean_len_hard,
                        "no_fall_share_flat": no_fall_flat,
                        "no_fall_share_hard": no_fall_hard,
                        "episode_count_flat": len(stats["lengths_flat"]),
                        "episode_count_hard": len(stats["lengths_hard"]),
                    }
                )
            scalars = {
                "lr": record["learning_rate"],
                "mean_episode_length": mean_len,
                "no_fall_share": no_fall_share,
                "reward_loco": mean_r_heads[0],
                "reward_hand": mean_r_heads[1],
                "hand_pos_error_m": pos_err,
                "hand_rot_error_rad": rot_err,
            }
            if has_hard:
                for key in (
                    "mean_episode_length_flat",
                    "mean_episode_length_hard",
                    "no_fall_share_flat",
                    "no_fall_share_hard",
                    "episode_count_flat",
                    "episode_count_hard",
                ):
                    scalars[key] = record[key]
            for key, value in loss_dict.items():
                scalars[f"loss/{key}"] = float(value)
            for key, value in extras_log.items():
                scalars[f"extras_log/{key}"] = value
            for key, value in group_reward_log.items():
                scalars[f"group_reward_log/{key}"] = value
            for key, value in storage_group_metrics.items():
                scalars[f"group_metrics/{key}"] = value
            if terrain_levels:
                record["terrain_level_mean_overall"] = terrain_levels.get("mean", 0.0)
                record["terrain_level_mean_by_type"] = terrain_levels.get("by_type", {})
                record["terrain_level_mean_hard"] = terrain_levels.get("mean_hard", 0.0)
                scalars["terrain_level_mean_overall"] = record["terrain_level_mean_overall"]
                scalars["terrain_level_mean_hard"] = record["terrain_level_mean_hard"]
                for name, value in record["terrain_level_mean_by_type"].items():
                    scalars[f"terrain_level_mean/{name}"] = value
            self.metrics_writer.write(record, scalars)
            print(
                f"[wb iter {self.current_learning_iteration}] stage={self.stage_clock.stage} "
                f"updates={self.alg.updates_done} learn={update_wall:.2f}s "
                + " ".join(f"{k}={float(v):.4f}" for k, v in loss_dict.items()),
                flush=True,
            )

            nan = any(not math.isfinite(float(v)) for v in loss_dict.values()) or self._params_have_nan()
            collapse = False
            collapse_len = mean_len_flat if has_hard else mean_len
            collapse_lengths = stats["lengths_flat"] if has_hard else stats["lengths"]
            if collapse_lengths:
                if self._best_ep_len is None or collapse_len > self._best_ep_len:
                    self._best_ep_len = collapse_len
                if collapse_len < COLLAPSE_FRACTION * self._best_ep_len:
                    self._collapse_updates += 1
                else:
                    self._collapse_updates = 0
                collapse = self._collapse_updates >= COLLAPSE_PATIENCE
            if nan or collapse:
                restored = self._handle_failure(nan=nan, collapse=collapse)
                if not restored:
                    break
                obs, depth = self._obs_depth()
                hidden, sensor_latent = self._new_rollout_state()
                cur_len.zero_()
                cur_reward_heads.zero_()
                fell.zero_()
                continue

            if self.current_learning_iteration % self.save_interval == 0:
                self._save_checkpoint(f"model_{self.current_learning_iteration}.pt")

            if self._after_update():
                break

        if (
            self.run_stage == "short"
            and not self._final_quick_done
            and not self.cfg.get("_smoke", False)
        ):
            record = self.quick_test(kind="final")
            self.final_error_m = record["groups"][0]["median_pos_error_m"]
            self._evaluate_short_gate(record)
            self._final_quick_done = True
        self._save_checkpoint(f"model_{self.current_learning_iteration}.pt")
        self.metrics_writer.close()
        return {"updates_run": updates_run, "stopped_by_time": stopped_by_time}

    def _params_have_nan(self):
        for param in self.policy.parameters():
            if not torch.isfinite(param).all():
                return True
        return False

    def _handle_failure(self, nan: bool, collapse: bool):
        """Stop, reload the last good checkpoint, divide the learning rates by 3: at most once."""
        if self.restart_count >= 1 or self.last_good_checkpoint is None:
            print("[wb restart] failure with no allowed restart left; stopping", flush=True)
            return False
        old_main_lr = float(self.alg.learning_rate)
        old_student_lr = (
            float(self.alg.optimizer_student_encoder.param_groups[0]["lr"])
            if self.alg.optimizer_student_encoder is not None
            else None
        )
        event = {
            "reason": "nan" if nan else "collapse",
            "at_iteration": self.current_learning_iteration,
            "from_checkpoint": str(self.last_good_checkpoint),
            "old_learning_rate": old_main_lr,
            "old_student_encoder_learning_rate": old_student_lr,
        }
        self.load(str(self.last_good_checkpoint), load_optimizer=True, whole_body_only=True)
        new_lr = self.alg.learning_rate / 3.0
        self.alg.learning_rate = new_lr
        for group in self.alg.optimizer.param_groups:
            group["lr"] = new_lr
        if self.alg.optimizer_student_encoder is not None:
            student_lr = self.alg.optimizer_student_encoder.param_groups[0]["lr"] / 3.0
            self.alg.student_encoder_learning_rate = student_lr
            for group in self.alg.optimizer_student_encoder.param_groups:
                group["lr"] = student_lr
        event["new_learning_rate"] = float(new_lr)
        event["new_student_encoder_learning_rate"] = (
            float(self.alg.student_encoder_learning_rate) if self.alg.optimizer_student_encoder is not None else None
        )
        self.restart_count += 1
        self.restart_events.append(event)
        self._collapse_updates = 0
        print(f"[wb restart] {event}", flush=True)
        self.policy.train()
        return True

    def _evaluate_short_gate(self, record):
        gate_cfg = self.cfg.get("run", {}).get("short_gate", {})
        standing = record["groups"][0]
        n = int(standing["n"])
        rate = float(standing["no_fall_rate"])
        median_pos = standing["median_pos_error_m"]
        min_rate = float(gate_cfg.get("min_no_fall_rate", 0.90))
        max_err = float(gate_cfg.get("max_median_pos_error_m", 0.12))
        require_lower = bool(gate_cfg.get("require_final_below_early", True))
        reasons = []
        if n <= 0:
            reasons.append("no_standing_episodes")
        if rate < min_rate:
            reasons.append(f"no_fall_rate_below_{min_rate:.2f}")
        if median_pos is None:
            reasons.append("median_pos_error_missing")
        elif median_pos > max_err:
            reasons.append(f"median_pos_error_above_{max_err:.2f}")
        if require_lower:
            if self.early_error_m is None:
                reasons.append("early_error_m_missing")
            elif median_pos is not None and not median_pos < self.early_error_m:
                reasons.append("median_pos_error_not_below_early")
        self.gate_result = {
            "short_ok": len(reasons) == 0,
            "short_reasons": reasons,
            "n": n,
            "no_fall_rate": rate,
            "no_fall_wilson_low": float(standing["wilson_low"]),
            "no_fall_wilson_high": float(standing["wilson_high"]),
            "median_pos_error_m": median_pos,
            "early_error_m": self.early_error_m,
        }
        print(f"[wb short gate] {self.gate_result}", flush=True)

    # ------------------------------------------------------------------ quick test
    def quick_test(self, n_per_group: int | None = None, kind: str = "manual"):
        """10 s deterministic student policy on the env's 3 quick-test groups.

        Default n = min(256, num_envs // 3). ``kind="final"`` pools standing/reachable episodes
        up to the short_gate target (min(target, num_envs // 3) per group, repeated rounds).
        """
        gate_cfg = self.cfg.get("run", {}).get("short_gate", {})
        if n_per_group is None:
            n_per_group = min(QUICK_TEST_N_PER_GROUP, max(1, self.num_envs // 3))
        if kind == "final":
            target = int(gate_cfg.get("episodes", 1024))
            n_per_group = min(target, max(1, self.num_envs // 3))
            rounds = max(1, math.ceil(target / n_per_group))
            duration_s = float(gate_cfg.get("duration_s", QUICK_TEST_DURATION_S))
        else:
            rounds = 1
            duration_s = QUICK_TEST_DURATION_S
        steps = round(duration_s / STEP_DT_S)
        error_window_steps = round(QUICK_TEST_ERROR_WINDOW_S / STEP_DT_S)
        pooled = {g: {"n": 0, "no_fall": 0, "pos": [], "rot": []} for g in range(len(QUICK_TEST_GROUPS))}
        for _ in range(rounds):
            self._unwrapped.begin_quick_test(n_per_group)
            try:
                groups = torch.as_tensor(self._unwrapped.quick_test_groups, dtype=torch.long, device="cpu")
                obs, depth = self._obs_depth()
                num_envs = obs.shape[0]
                fallen = torch.zeros(num_envs, dtype=torch.bool, device="cpu")
                error_samples = {g: {"pos": [], "rot": []} for g in range(len(QUICK_TEST_GROUPS))}
                hidden, sensor_latent = self._new_rollout_state()
                with torch.no_grad():
                    for step in range(steps):
                        if self._estimator is not None and step % self._estimator_interval == 0:
                            sensor_latent, hidden = self._run_estimator(obs, depth, hidden)
                        actions = self.policy.act_inference_student(obs, sensor_latent)
                        obs, depth, rewards, dones, extras = self._step_env(actions.to(self.device))
                        dones = dones.to(self.device)
                        if self._estimator is not None:
                            done_mask = dones.bool()
                            hidden[done_mask] = 0
                            sensor_latent[done_mask] = 0
                        falls = torch.as_tensor(self._unwrapped.fall_mask(), dtype=torch.bool, device="cpu")
                        fallen |= falls[:num_envs]
                        if step >= steps - error_window_steps:
                            pos_err, rot_err = self._unwrapped.hand_error()
                            pos_err = (
                                pos_err.detach().cpu().float() if hasattr(pos_err, "detach") else torch.as_tensor(pos_err).float()
                            )
                            rot_err = (
                                rot_err.detach().cpu().float() if hasattr(rot_err, "detach") else torch.as_tensor(rot_err).float()
                            )
                            for group_id in range(len(QUICK_TEST_GROUPS)):
                                mask = groups[:num_envs] == group_id
                                if bool(mask.any()):
                                    error_samples[group_id]["pos"].append(pos_err[:num_envs][mask])
                                    error_samples[group_id]["rot"].append(rot_err[:num_envs][mask])
            finally:
                self._unwrapped.end_quick_test()
            for group_id in range(len(QUICK_TEST_GROUPS)):
                mask = groups[:fallen.shape[0]] == group_id
                n = int(mask.sum())
                pooled[group_id]["n"] += n
                if n > 0:
                    pooled[group_id]["no_fall"] += int((~fallen[mask]).sum())
                pooled[group_id]["pos"].extend(error_samples[group_id]["pos"])
                pooled[group_id]["rot"].extend(error_samples[group_id]["rot"])

        entries = []
        rates = []
        for group_id, group_name in enumerate(QUICK_TEST_GROUPS):
            entry_data = pooled[group_id]
            n = entry_data["n"]
            no_fall = entry_data["no_fall"]
            rate = (no_fall / n) if n > 0 else 0.0
            low, high = wilson_interval(no_fall, n)
            rates.append(rate)
            pos_list = entry_data["pos"]
            rot_list = entry_data["rot"]
            median_pos = float(torch.cat(pos_list).median()) if pos_list else None
            median_rot = float(torch.cat(rot_list).median()) if rot_list else None
            entries.append(
                {
                    "group": group_name,
                    "n": n,
                    "no_fall_rate": rate,
                    "wilson_low": low,
                    "wilson_high": high,
                    "median_pos_error_m": median_pos,
                    "median_rot_error_rad": median_rot,
                }
            )
        record = {
            "time": datetime.now(UTC).isoformat(),
            "kind": kind,
            "stage": self.stage_clock.stage,
            "steps": steps,
            "rounds": rounds,
            "n_per_group": int(n_per_group),
            "error_window_steps": error_window_steps,
            "groups": entries,
            "rates": rates,
        }
        self.quick_tests.append(record)
        self.last_quick_test = record
        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, "quick_tests.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        if self.run_stage == "long":
            self.stage_clock.observe_quick_test(rates)
            self._sync_stage()
        return record

    # ------------------------------------------------------------------ checkpointing
    def _command_fields(self):
        from policy.interfaces.body_command import HAND_POSE_BASE_VEL

        return [
            {
                "name": field.name,
                "dim": field.dim,
                "unit": field.unit,
                "frame": field.frame,
                "low": field.low,
                "high": field.high,
            }
            for field in HAND_POSE_BASE_VEL.fields
        ]

    def _robot_name(self):
        from common.cerberus_description.go2_arx5_spec import GO2_ARX5_EMBODIMENT

        return GO2_ARX5_EMBODIMENT.name

    def checkpoint_info(self):
        switches = self.task_cfg.get("switches", {})
        sensors = ["height_scan"]
        if switches.get("terrain_sensor", "lidar") == "lidar":
            sensors = ["mid360_lidar", "height_scan"]
        return {
            "robot": self._robot_name(),
            "sensors": sensors,
            "command_fields": self._command_fields(),
            "rate_hz": round(1.0 / STEP_DT_S),
            "joint_names": list(ACTION_JOINT_NAMES),
            "network": self.network,
            "config_hash": self.config_hash,
            "licence": LICENSE,
        }

    def _save_checkpoint(self, filename: str, export_onnx: bool = True):
        if self.log_dir is None:
            return None
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, filename)
        clock_state = self.stage_clock.to_dict()
        clock_state["stage_log"] = list(self.stage_log)
        curriculum_state = {"stage_clock": clock_state}
        env_state_getter = getattr(self._unwrapped, "get_curriculum_state", None)
        if callable(env_state_getter):
            try:
                env_state = env_state_getter()
            except Exception as exc:  # noqa: BLE001 - checkpoint must still save
                env_state = None
                print(f"[wb checkpoint] could not save env curriculum state: {exc}", flush=True)
            if env_state:
                curriculum_state["env"] = env_state
        saved = {
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "student_encoder_optimizer_state_dict": (
                self.alg.optimizer_student_encoder.state_dict()
                if self.alg.optimizer_student_encoder is not None
                else None
            ),
            "estimator_state_dict": self._estimator.state_dict() if self._estimator is not None else None,
            "estimator_optimizer_state_dict": None,
            "iter": self.current_learning_iteration - 1,
            "completed_iterations": self.current_learning_iteration,
            "updates_done": self.alg.updates_done,
            "curriculum_state": curriculum_state,
            "tot_timesteps": self.tot_timesteps,
            "restart_count": self.restart_count,
            "network": self.network,
            "config_hash": self.config_hash,
            "run_stage": self.run_stage,
            "infos": None,
        }
        # Write to a temp file and atomically replace so a crash keeps the previous checkpoint.
        tmp_path = path + f".tmp.{os.getpid()}"
        try:
            torch.save(saved, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        info_path = os.path.join(self.log_dir, Path(filename).stem + ".info.yaml")
        with open(info_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.checkpoint_info(), handle, sort_keys=True)
        self.last_checkpoint = path
        if not self._params_have_nan():
            self.last_good_checkpoint = path
        if (
            export_onnx
            and bool(self.cfg.get("training", {}).get("export_onnx_on_save", False))
            and self.cfg.get("training", {}).get("export_onnx", True)
        ):
            try:
                self.export_policy_onnx(os.path.join(self.log_dir, "exported"))
            except Exception as exc:  # noqa: BLE001 - export failure must not kill a paid run
                self.export_ok = False
                print(f"[WARNING] ONNX export failed during training: {exc}", flush=True)
        return path

    def save(self, path: str):
        self.log_dir = os.path.dirname(os.path.abspath(path))
        return self._save_checkpoint(os.path.basename(path))

    def _restart_after_config_change(self, old_hash: str) -> None:
        self.alg.restart_critic_only()
        reset = dict(self.alg_cfg.get("action_noise_reset") or {})
        applied = {}
        if reset:
            name_to_index = {name: i for i, name in enumerate(ACTION_JOINT_NAMES)}
            unknown = sorted(set(reset) - set(name_to_index))
            if unknown:
                raise ValueError(f"algorithm.action_noise_reset has unknown joint name(s): {unknown}")
            with torch.no_grad():
                for name, std in reset.items():
                    self.policy.std.data[name_to_index[name]] = float(std)
                    applied[name] = float(std)
        event = {
            "from_config_hash": old_hash,
            "to_config_hash": self.config_hash,
            "critic_only_updates": int(self.alg.critic_only_updates),
            "critic_only_until": int(self.alg.critic_only_until),
            "action_noise_reset": applied,
        }
        self.resume_events.append(event)
        print(
            f"[wb resume] config hash changed {old_hash} -> {self.config_hash}: "
            f"critic-only for {self.alg.critic_only_updates} update(s); action_noise_reset={applied}",
            flush=True,
        )

    def load(
        self,
        path: str,
        load_optimizer: bool = True,
        whole_body_only: bool = False,
        fresh_clock: bool = False,
    ):
        loaded = torch.load(path, map_location=self.device, weights_only=False)
        policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
        if loaded.get("network") == self.network or is_whole_body_state_dict(policy_sd):
            self.policy.load_state_dict(policy_sd, strict=True)
        else:
            self._load_external_checkpoint(policy_sd, checkpoint_io.extract_estimator_state_dict(loaded))
            return loaded.get("infos")

        if load_optimizer and loaded.get("optimizer_state_dict") is not None:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
            if (
                self.alg.optimizer_student_encoder is not None
                and loaded.get("student_encoder_optimizer_state_dict") is not None
            ):
                self.alg.optimizer_student_encoder.load_state_dict(
                    loaded["student_encoder_optimizer_state_dict"]
                )
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
        estimator_sd = loaded.get("estimator_state_dict")
        if self._estimator is not None and estimator_sd is not None:
            self._estimator.load_state_dict(estimator_sd, strict=True)
        if "completed_iterations" in loaded:
            self.current_learning_iteration = int(loaded["completed_iterations"])
        elif "iter" in loaded:
            self.current_learning_iteration = int(loaded["iter"]) + 1
        if "updates_done" in loaded:
            self.alg.updates_done = int(loaded["updates_done"])
        self.tot_timesteps = int(loaded.get("tot_timesteps", 0))
        self.restart_count = int(loaded.get("restart_count", self.restart_count))
        self.alg.set_iteration(self.current_learning_iteration)

        if whole_body_only:
            # Rollback inside a run: only the weights go back, the clock and the deadline keep running.
            self._last_env_stage = None
            self.last_good_checkpoint = path
            return loaded.get("infos")

        env_state = (loaded.get("curriculum_state") or {}).get("env")
        if env_state is not None:
            loader = getattr(self._unwrapped, "load_curriculum_state", None)
            if callable(loader):
                loader(env_state)

        ckpt_hash = loaded.get("config_hash")
        if load_optimizer and ckpt_hash is not None and ckpt_hash != self.config_hash:
            self._restart_after_config_change(str(ckpt_hash))

        if fresh_clock:
            # New run budget and stage log; weights, optimiser, estimator and counters stay loaded.
            initial = long_start(self.task_cfg) if self.run_stage == "long" else "short"
            self.stage_clock = StageClock(self.task_cfg, stage=initial, time_budget_s=self.time_budget_s)
            self.stage_log = [
                {"stage": self.stage_clock.stage, "started_at": datetime.now(UTC).isoformat()}
            ]
            self._last_env_stage = None
            self.last_good_checkpoint = path
            return loaded.get("infos")

        saved_run_stage = loaded.get("run_stage")
        clock_state = (loaded.get("curriculum_state") or {}).get("stage_clock")
        if saved_run_stage == self.run_stage == "long" and clock_state is not None:
            saved_budget = clock_state.get("time_budget_s")
            saved_elapsed = float(clock_state.get("elapsed_total_s", 0.0))
            # This process stops at the earlier of its own limit and what is left of the saved budget.
            limits = [] if saved_budget is None else [max(0.0, float(saved_budget) - saved_elapsed)]
            if self.time_budget_s is not None:
                limits.append(float(self.time_budget_s))
            remaining = min(limits) if limits else None
            restored = dict(clock_state)
            # Elapsed time stays cumulative, so the last-third disturbances start at the right moment.
            restored["time_budget_s"] = None if remaining is None else saved_elapsed + remaining
            restored.pop("stage_log", None)
            self.stage_clock = StageClock.from_dict(self.task_cfg, restored)
            self.time_budget_s = remaining
            if remaining is not None:
                self.max_minutes = remaining / 60.0
            prior_log = list(clock_state.get("stage_log", []))
            self.stage_log = prior_log or [
                {"stage": self.stage_clock.stage, "started_at": datetime.now(UTC).isoformat()}
            ]
        elif saved_run_stage == self.run_stage == "short":
            self.stage_clock = StageClock(self.task_cfg, stage="short")
            self.stage_log = [{"stage": "short", "started_at": datetime.now(UTC).isoformat()}]
        else:
            # A checkpoint from another run stage (e.g. short -> long) starts a fresh clock.
            initial = long_start(self.task_cfg) if self.run_stage == "long" else "short"
            self.stage_clock = StageClock(
                self.task_cfg, stage=initial, time_budget_s=self.time_budget_s
            )
            self.stage_log = [
                {"stage": self.stage_clock.stage, "started_at": datetime.now(UTC).isoformat()}
            ]
        self._last_env_stage = None
        self.last_good_checkpoint = path
        return loaded.get("infos")

    def _load_external_checkpoint(self, policy_sd, estimator_sd):
        old_layout = detect_old_layout(policy_sd)
        policy_state, report = warm_start_policy_state_dict(policy_sd, old_layout, self._layout, self.policy_cfg)
        self.policy.load_state_dict(policy_state, strict=True)
        if self._estimator is not None and estimator_sd is not None:
            estimator_state, _ = warm_start_estimator_state_dict(estimator_sd, old_layout, self._layout)
            self._estimator.load_state_dict(
                {key: torch.from_numpy(value).to(self.device) for key, value in estimator_state.items()},
                strict=True,
            )
        print(f"[wb warm start] {report['actor.0.weight']['status']} actor.0.weight etc.", flush=True)

    # ------------------------------------------------------------------ export
    def export_policy_onnx(self, export_dir: str):
        """Export a deep copy of the deterministic student policy to ``policy.onnx``."""
        os.makedirs(export_dir, exist_ok=True)
        was_training = self.policy.training
        self.policy.eval()
        policy_path = os.path.join(export_dir, "policy.onnx")
        opset = int(self.cfg.get("training", {}).get("onnx_opset", 20))
        try:
            layout = self._layout
            if self.network == "jeplo_cts":

                class _PolicyONNX(torch.nn.Module):
                    def __init__(self, source, num_hist, frame_dim):
                        super().__init__()
                        self.student_encoder = copy.deepcopy(source.student_encoder)
                        self.actor = copy.deepcopy(source.actor)
                        self.num_hist = num_hist
                        self.frame_dim = frame_dim

                    def forward(self, proprio_hist, high_feat):
                        latent = self.student_encoder(proprio_hist, high_feat)
                        current = proprio_hist.reshape(
                            proprio_hist.shape[0], self.num_hist, self.frame_dim
                        )[:, 0]
                        return self.actor(torch.cat([current, latent], dim=-1))

                exporter = _PolicyONNX(self.policy, layout.history_length, layout.frame_dim).to("cpu").eval()
                dummy_hist = torch.zeros(1, layout.proprio_hist_dim)
                dummy_high = torch.zeros(1, layout.jepa_feature_dim)
                torch.onnx.export(
                    exporter,
                    (dummy_hist, dummy_high),
                    policy_path,
                    export_params=True,
                    opset_version=opset,
                    input_names=["proprio_hist", "high_feat"],
                    output_names=["actions"],
                    dynamic_axes={},
                )
                print(
                    f"Policy exported to {policy_path}: proprio_hist ({layout.proprio_hist_dim}), "
                    f"high_feat ({layout.jepa_feature_dim}) -> actions ({NUM_ACTIONS})"
                )
                return policy_path

            class _SharedMLPONNX(torch.nn.Module):
                def __init__(self, source):
                    super().__init__()
                    self.trunk = copy.deepcopy(source.trunk)
                    self.actor = copy.deepcopy(source.actor)
                    self.history_dim = source.history_dim

                def forward(self, observations):
                    history = observations[..., : self.history_dim]
                    return self.actor(self.trunk(history))

            exporter = _SharedMLPONNX(self.policy).to("cpu").eval()
            dummy_obs = torch.zeros(1, layout.total_obs_dim)
            torch.onnx.export(
                exporter,
                (dummy_obs,),
                policy_path,
                export_params=True,
                opset_version=opset,
                input_names=["observations"],
                output_names=["actions"],
                dynamic_axes={},
            )
            print(
                f"Policy exported to {policy_path}: observations ({layout.total_obs_dim}) -> "
                f"actions ({NUM_ACTIONS})"
            )
            return policy_path
        finally:
            self.policy.train(was_training)
            if self._estimator is not None:
                self._estimator.eval()

    # ------------------------------------------------------------------ inference policy
    def get_inference_policy(self, device=None):
        """Deterministic student inference policy (obs, extras) -> actions."""
        self.policy.eval()
        if self._estimator is not None:
            self._estimator.eval()
        if device is not None:
            self.policy.to(device)
            if self._estimator is not None:
                self._estimator.to(device)
        runner = self

        class _InferencePolicy:
            def __init__(self):
                self.hidden = None
                self.sensor_latent = None
                self.step_counter = 0

            @torch.inference_mode()
            def __call__(self, obs, extras=None):
                obs_t, depth_t = split_observation(obs, extras)
                obs_t = obs_t.to(runner.device)
                num = obs_t.shape[0]
                if self.hidden is None:
                    hidden_dim = runner._estimator.get_hidden_dim() if runner._estimator is not None else 1
                    self.hidden = torch.zeros(num, hidden_dim, device=runner.device)
                    self.sensor_latent = torch.zeros(num, runner.high_feature_dim, device=runner.device)
                if runner._estimator is not None and self.step_counter % runner._estimator_interval == 0:
                    if depth_t is None:
                        raise RuntimeError("jeplo_cts inference requires a depth observation")
                    self.sensor_latent, self.hidden = runner._run_estimator(
                        obs_t, depth_t.to(runner.device), self.hidden
                    )
                actions = runner.policy.act_inference_student(obs_t, self.sensor_latent)
                self.step_counter += 1
                return actions

            def reset(self, dones):
                if self.hidden is not None:
                    self.hidden[dones] = 0
                    self.sensor_latent[dones] = 0

        return _InferencePolicy()


__all__ = [
    "ACTION_JOINT_NAMES",
    "QUICK_TEST_GROUPS",
    "MetricsWriter",
    "WholeBodyRunner",
    "extract_estimator_prop_hist",
    "split_observation",
    "wilson_interval",
]
