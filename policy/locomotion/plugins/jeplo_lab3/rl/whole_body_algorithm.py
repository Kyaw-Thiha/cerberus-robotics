# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
# Base portions Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION (BSD-3-Clause)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Whole-body rollout storage and PPO algorithm: two value heads, one policy.

Storage rewards/values/returns are (T, N, 2) in (loco, hand) order; GAE runs per head, head
advantages are summed and normalised, and the value loss is the mean over both heads. The first
``critic_only_updates`` (10) updates freeze actor, encoders and std; the frozen JEPA estimator is
not part of this algorithm. Teacher/student env split follows TeacherCTS. UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import torch
from torch import nn


class WholeBodyRolloutStorage:
    class Transition:
        def __init__(self):
            self.observations = None
            self.high_features = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        num_envs,
        teacher_num_envs,
        num_transitions_per_env,
        obs_shape,
        high_feature_shape,
        actions_shape,
        num_heads: int = 2,
        device="cpu",
    ):
        self.device = device
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.teacher_num_envs = teacher_num_envs
        self.student_num_envs = num_envs - teacher_num_envs
        self.num_heads = int(num_heads)

        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=device)
        self.high_features = torch.zeros(num_transitions_per_env, num_envs, *high_feature_shape, device=device)
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, self.num_heads, device=device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=device).byte()

        self.values = torch.zeros(num_transitions_per_env, num_envs, self.num_heads, device=device)
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, self.num_heads, device=device)
        self.head_advantages = torch.zeros(num_transitions_per_env, num_envs, self.num_heads, device=device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)

        self.step = 0

    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! Call clear() before adding new transitions.")
        self.observations[self.step].copy_(transition.observations)
        self.high_features[self.step].copy_(transition.high_features)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.reshape(-1, self.num_heads))
        self.dones[self.step].copy_(transition.dones.reshape(-1, 1))
        self.values[self.step].copy_(transition.values.reshape(-1, self.num_heads))
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.reshape(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        self.step += 1

    add_transition = add_transitions

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam, normalize_advantage=True):
        advantage = torch.zeros_like(self.values[0])
        last_values = last_values.reshape(self.num_envs, self.num_heads)
        for step in reversed(range(self.num_transitions_per_env)):
            next_values = last_values if step == self.num_transitions_per_env - 1 else self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        self.head_advantages = self.returns - self.values
        advantages = self.head_advantages.sum(dim=-1, keepdim=True)
        if normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.advantages = advantages

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        teacher_samples_num = self.teacher_num_envs * self.num_transitions_per_env
        student_samples_num = self.student_num_envs * self.num_transitions_per_env
        teacher_mini_batch_size = teacher_samples_num // num_mini_batches
        student_mini_batch_size = student_samples_num // num_mini_batches if self.student_num_envs > 0 else 0

        teacher_indices = torch.randperm(teacher_samples_num, requires_grad=False, device=self.device)
        if student_samples_num > 0:
            student_indices = teacher_samples_num + torch.randperm(
                student_samples_num, requires_grad=False, device=self.device
            )
        else:
            student_indices = torch.empty(0, dtype=torch.long, device=self.device)

        def flat(tensor):
            return tensor.transpose(0, 1).flatten(0, 1)

        observations = flat(self.observations)
        high_features = flat(self.high_features)
        actions = flat(self.actions)
        values = flat(self.values)
        returns = flat(self.returns)
        old_actions_log_prob = flat(self.actions_log_prob)
        advantages = flat(self.advantages)
        old_mu = flat(self.mu)
        old_sigma = flat(self.sigma)

        def samples(data, i1, i2, j1, j2):
            chunks = [data[teacher_indices[i1:i2]]]
            if student_mini_batch_size > 0:
                chunks.append(data[student_indices[j1:j2]])
            return torch.cat(chunks, dim=0).detach()

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                i1, i2 = i * teacher_mini_batch_size, (i + 1) * teacher_mini_batch_size
                j1, j2 = i * student_mini_batch_size, (i + 1) * student_mini_batch_size
                if i2 == i1 and j2 == j1:
                    continue
                yield tuple(
                    samples(data, i1, i2, j1, j2)
                    for data in (
                        observations,
                        high_features,
                        actions,
                        values,
                        advantages,
                        returns,
                        old_actions_log_prob,
                        old_mu,
                        old_sigma,
                    )
                )


class WholeBodyPPO:
    """PPO with two value heads, critic-only warmup, shallow teacher/student split."""

    def __init__(
        self,
        policy,
        storage: WholeBodyRolloutStorage,
        num_envs,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=2.0,
        entropy_coef=0.01,
        learning_rate=1e-3,
        student_encoder_learning_rate=2e-4,
        student_encoder_loss_coef=1.0,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        student_env_ratio=0.25,
        warmup_iters=(0, 0),
        normalize_advantage_per_mini_batch=False,
        critic_only_updates=10,
        device="cpu",
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"WholeBodyPPO got unexpected keyword arguments: {sorted(kwargs)}")
        self.device = device
        self.policy = policy
        self.policy.to(self.device)
        self.storage = storage
        self.transition = WholeBodyRolloutStorage.Transition()

        self.student_encoder_learning_rate = float(student_encoder_learning_rate)
        self.optimizer = torch.optim.Adam(self.policy.ppo_parameters(), lr=learning_rate)
        student_params = list(self.policy.student_encoder_parameters())
        self.optimizer_student_encoder = (
            torch.optim.Adam(student_params, lr=student_encoder_learning_rate) if student_params else None
        )

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.student_encoder_loss_coef = student_encoder_loss_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.critic_only_updates = int(critic_only_updates)
        self.critic_only_until = self.critic_only_updates
        self.updates_done = 0

        self.num_envs = num_envs
        self.target_student_num_envs = round(num_envs * student_env_ratio)
        self.target_student_num_envs = max(0, min(num_envs - 1, self.target_student_num_envs))
        self.warmup_end_iteration, self.full_cts_iteration = map(int, warmup_iters)
        if not 0 <= self.warmup_end_iteration <= self.full_cts_iteration:
            raise ValueError("warmup_iters must satisfy 0 <= teacher-only end <= full-CTS start.")
        self._all_env_ids = torch.arange(num_envs, device=self.device)
        self.set_iteration(0)

    def set_iteration(self, iteration):
        if self.storage.step != 0:
            raise RuntimeError("Cannot change the CTS environment split during a rollout.")
        if iteration < self.warmup_end_iteration:
            progress = 0.0
        elif iteration < self.full_cts_iteration:
            progress = (iteration - self.warmup_end_iteration) / (self.full_cts_iteration - self.warmup_end_iteration)
        else:
            progress = 1.0
        self.student_surrogate_weight = progress
        self.student_num_envs = round(self.target_student_num_envs * progress)
        self.teacher_num_envs = self.num_envs - self.student_num_envs
        self.student_env_idxs = self._all_env_ids[: self.student_num_envs]
        self.teacher_env_idxs = self._all_env_ids[self.student_num_envs :]
        self.storage.teacher_num_envs = self.teacher_num_envs
        self.storage.student_num_envs = self.student_num_envs

    def act(self, obs, high_features):
        ti, si = self.teacher_env_idxs, self.student_env_idxs
        teacher_actions = self.policy.act_teacher(obs[ti])
        teacher_results = (
            teacher_actions.detach(),
            self.policy.evaluate_teacher(obs[ti]).detach(),
            self.policy.get_actions_log_prob(teacher_actions).detach(),
            self.policy.action_mean.detach(),
            self.policy.action_std.detach(),
        )
        if self.student_num_envs > 0:
            student_actions = self.policy.act_student(obs[si], high_features[si])
            student_results = (
                student_actions.detach(),
                self.policy.evaluate_student(obs[si], high_features[si]).detach(),
                self.policy.get_actions_log_prob(student_actions).detach(),
                self.policy.action_mean.detach(),
                self.policy.action_std.detach(),
            )
            results = [torch.cat([a, b], dim=0) for a, b in zip(teacher_results, student_results)]
        else:
            results = list(teacher_results)

        self.transition.actions = results[0]
        self.transition.values = results[1]
        self.transition.actions_log_prob = results[2]
        self.transition.action_mean = results[3]
        self.transition.action_sigma = results[4]
        self.transition.observations = torch.cat([obs[ti], obs[si]], dim=0)
        self.transition.high_features = torch.cat([high_features[ti], high_features[si]], dim=0)

        reordered = torch.zeros_like(self.transition.actions)
        reordered[ti] = self.transition.actions[: self.teacher_num_envs]
        if self.student_num_envs > 0:
            reordered[si] = self.transition.actions[self.teacher_num_envs :]
        return reordered

    def process_env_step(self, rewards, dones, infos):
        """``rewards`` is (N, 2) in (loco, hand) order."""
        ti, si = self.teacher_env_idxs, self.student_env_idxs
        rewards = rewards.reshape(-1, 2).clone()
        self.transition.rewards = torch.cat([rewards[ti], rewards[si]], dim=0)
        self.transition.dones = torch.cat([dones[ti], dones[si]], dim=0)
        if "time_outs" in infos:
            time_outs = infos["time_outs"].to(self.device)
            reordered_time_outs = torch.cat([time_outs[ti], time_outs[si]], dim=0).float()
            self.transition.rewards = self.transition.rewards + self.gamma * self.transition.values * (
                reordered_time_outs.unsqueeze(-1)
            )
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs, high_features):
        ti, si = self.teacher_env_idxs, self.student_env_idxs
        values = [self.policy.evaluate_teacher(obs[ti]).detach()]
        if self.student_num_envs > 0:
            values.append(self.policy.evaluate_student(obs[si], high_features[si]).detach())
        last_values = torch.cat(values, dim=0).reshape(-1, 2)
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def _freeze_for_critic_only(self, freeze: bool):
        policy = self.policy
        modules = [policy.actor, *policy.encoder_modules()]
        if policy.student_encoder is not None:
            modules.append(policy.student_encoder)
        for module in modules:
            for param in module.parameters():
                param.requires_grad_(not freeze)
        policy.std.requires_grad_(not freeze)

    def restart_critic_only(self):
        """Run the critic-only phase again from the current update count without resetting it."""
        self.critic_only_until = self.updates_done + self.critic_only_updates

    def update(self):
        critic_only = self.updates_done < self.critic_only_until
        if critic_only:
            self._freeze_for_critic_only(True)
        try:
            metrics = self._run_update(critic_only)
        finally:
            if critic_only:
                self._freeze_for_critic_only(False)
        self.updates_done += 1
        return metrics

    def _run_update(self, critic_only):
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_student_encoder_loss = 0.0
        mean_student_encoder_head_losses = [0.0] * 3
        num_student_encoder_updates = 0

        teacher_samples = self.teacher_num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        student_samples = self.student_num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        data = list(self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs))
        num_updates = 0

        for (
            obs_batch,
            high_feature_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
        ) in data:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                        advantages_batch.std() + 1e-8
                    )
            teacher_log_prob, teacher_value, teacher_mu, teacher_sigma, teacher_entropy = self._evaluate_batch(
                obs_batch[:teacher_samples],
                high_feature_batch[:teacher_samples],
                actions_batch[:teacher_samples],
                is_teacher=True,
            )
            if student_samples > 0:
                student_log_prob, student_value, student_mu, student_sigma, student_entropy = self._evaluate_batch(
                    obs_batch[teacher_samples:],
                    high_feature_batch[teacher_samples:],
                    actions_batch[teacher_samples:],
                    is_teacher=False,
                )
                actions_log_prob_batch = torch.cat([teacher_log_prob, student_log_prob], dim=0)
                value_batch = torch.cat([teacher_value, student_value], dim=0)
                mu_batch = torch.cat([teacher_mu, student_mu], dim=0)
                sigma_batch = torch.cat([teacher_sigma, student_sigma], dim=0)
                entropy_batch = torch.cat([teacher_entropy, student_entropy], dim=0)
            else:
                actions_log_prob_batch = teacher_log_prob
                value_batch = teacher_value
                mu_batch = teacher_mu
                sigma_batch = teacher_sigma
                entropy_batch = teacher_entropy

            # KL is about zero while the critic-only phase runs; adapt only after it.
            if self.desired_kl is not None and self.schedule == "adaptive" and not critic_only:
                self._update_learning_rate(old_sigma_batch, old_mu_batch, sigma_batch, mu_batch)

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_losses = torch.max(surrogate, surrogate_clipped)
            surrogate_loss = surrogate_losses[:teacher_samples].mean()
            if student_samples > 0:
                surrogate_loss = (
                    surrogate_loss + self.student_surrogate_weight * surrogate_losses[teacher_samples:].mean()
                )

            # values and returns are (B, 2); the loss is the mean over batch and both heads.
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.ppo_parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            num_updates += 1

        if (
            not critic_only
            and self.student_encoder_loss_coef > 0.0
            and self.optimizer_student_encoder is not None
            and getattr(self.policy, "distills_student", False)
        ):
            for obs_batch, high_feature_batch, *_ in data:
                if self.student_surrogate_weight < 1.0 or student_samples == 0:
                    student_obs = obs_batch
                    student_high_features = high_feature_batch
                else:
                    student_obs = obs_batch[teacher_samples:]
                    student_high_features = high_feature_batch[teacher_samples:]
                student_latent = self.policy.encode_student_latent(student_obs, student_high_features)
                with torch.no_grad():
                    teacher_latent = self.policy.encode_teacher_latent(student_obs).detach()
                student_chunks = torch.split(student_latent, self.policy.teacher_latent_dims, dim=-1)
                teacher_chunks = torch.split(teacher_latent, self.policy.teacher_latent_dims, dim=-1)
                head_losses = [
                    (teacher_chunk - student_chunk).pow(2).mean()
                    for teacher_chunk, student_chunk in zip(teacher_chunks, student_chunks)
                ]
                student_encoder_loss = torch.stack(head_losses).mean()
                loss = self.student_encoder_loss_coef * student_encoder_loss

                self.optimizer_student_encoder.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.student_encoder_parameters(), self.max_grad_norm)
                self.optimizer_student_encoder.step()

                mean_student_encoder_loss += student_encoder_loss.item()
                for i, head_loss in enumerate(head_losses):
                    mean_student_encoder_head_losses[i] += head_loss.item()
                num_student_encoder_updates += 1

        num_updates = max(num_updates, 1)
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if num_student_encoder_updates > 0:
            mean_student_encoder_loss /= num_student_encoder_updates
            mean_student_encoder_head_losses = [
                loss / num_student_encoder_updates for loss in mean_student_encoder_head_losses
            ]

        self.storage.clear()
        return {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "student_encoder": mean_student_encoder_loss,
            "student_encoder_history": mean_student_encoder_head_losses[0],
            "student_encoder_height": mean_student_encoder_head_losses[1],
            "student_encoder_privileged": mean_student_encoder_head_losses[2],
            "student_rollout_ratio": self.student_num_envs / self.num_envs,
            "student_surrogate_weight": self.student_surrogate_weight,
            "critic_only": float(critic_only),
        }

    def _evaluate_batch(self, obs, high_features, actions, is_teacher):
        if is_teacher:
            self.policy.act_teacher(obs)
            value = self.policy.evaluate_teacher(obs)
        else:
            self.policy.act_student(obs, high_features)
            value = self.policy.evaluate_student(obs, high_features)
        return (
            self.policy.get_actions_log_prob(actions),
            value,
            self.policy.action_mean,
            self.policy.action_std,
            self.policy.entropy,
        )

    def _update_learning_rate(self, old_sigma_batch, old_mu_batch, sigma_batch, mu_batch):
        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                / (2.0 * torch.square(sigma_batch))
                - 0.5,
                axis=-1,
            )
            kl_mean = torch.mean(kl)
            if kl_mean > self.desired_kl * 2.0:
                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate


__all__ = ["WholeBodyPPO", "WholeBodyRolloutStorage"]
