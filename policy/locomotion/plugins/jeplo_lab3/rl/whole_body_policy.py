# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
# Base portions Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION (BSD-3-Clause)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Whole-body actor-critic: 18 actions, shared critic trunk with two value branches.

Two networks behind the same method names so the algorithm code is identical:
``WholeBodyActorCritic`` (JEPLO CTS network: current frame + 3 teacher encoders / student
encoder, shared critic trunk [512, 256] -> two [128] branches) and ``WholeBodySharedMLP``
(paper D.4 debug network: 5-frame history, shared trunk 512-256, actor 128, two critic 128
branches, no LiDAR, no privileged input). Both return values of shape (..., 2): (loco, hand).

UNTESTED IN SIMULATOR. State-dict keys for the CTS network follow the v2.1 JEPLO keys
(``actor.*``, ``proprio_hist_encoder.*``, ``height_map_encoder.*``, ``priv_encoder.*``,
``student_encoder.*``, ``std``); the critic is fresh: ``critic.*`` shared trunk and
``critic_loco.*`` / ``critic_hand.*`` branches.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from policy.locomotion.jeplo_layout.whole_body_layout import (
    WholeBodyLayout,
    joint_body_layout,
)

from .actor_critic_teacher_cts import StudentJepaEncoder

NUM_ACTIONS = 18
LEG_ACTIONS = 12
ARM_ACTIONS = 6
CRITIC_HEADS = 2
TEACHER_LATENT_DIMS = (64, 64, 64)


def _elu():
    return nn.ELU()


def _mlp(input_dim: int, hidden_dims, output_dim: int | None = None) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = int(input_dim)
    for hidden in hidden_dims:
        layers.append(nn.Linear(prev, int(hidden)))
        layers.append(_elu())
        prev = int(hidden)
    if output_dim is not None:
        layers.append(nn.Linear(prev, int(output_dim)))
    return nn.Sequential(*layers)


class _WholeBodyPolicyBase(nn.Module):
    """Distribution/action plumbing shared by both whole-body networks."""

    is_recurrent = False

    def __init__(self, num_actions: int, init_noise_std: float = 1.0):
        super().__init__()
        self.num_actions = int(num_actions)
        self.noise_std_type = "scalar"
        self.std = nn.Parameter(init_noise_std * torch.ones(self.num_actions))
        self.distribution = None
        Normal.set_default_validate_args(False)

    def reset(self, dones=None):
        pass

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        mean = self.actor(observations)
        self.distribution = Normal(mean, self.std.expand_as(mean))

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_teacher(self, observations):
        self.update_distribution(self._teacher_actor_input(observations))
        return self.distribution.sample()

    def act_student(self, observations, high_feat):
        self.update_distribution(self.get_student_actor_obs(observations, high_feat, detach_latent=True))
        return self.distribution.sample()

    def act_inference_student(self, observations, high_feat):
        return self.actor(self.get_student_actor_obs(observations, high_feat, detach_latent=True))

    def act_inference(self, observations):
        return self.actor(self._teacher_actor_input(observations))

    def evaluate(self, critic_observations, **kwargs):
        return self._evaluate_value(self._critic_input(critic_observations))

    def evaluate_teacher(self, observations):
        return self.evaluate(observations)

    def evaluate_student(self, observations, high_feat):
        return self.evaluate(observations)

    def _evaluate_value(self, features):
        shared = self.critic(features) if hasattr(self, "critic") else self.trunk(features)
        loco = self.critic_loco(shared)
        hand = self.critic_hand(shared)
        return torch.cat([loco, hand], dim=-1)

    def _teacher_actor_input(self, observations):
        raise NotImplementedError

    def _critic_input(self, observations):
        raise NotImplementedError

    def extract_student_proprio_hist(self, observations):
        raise NotImplementedError

    def get_student_actor_obs(self, observations, high_feat, detach_latent=False):
        raise NotImplementedError

    def encode_student_latent(self, observations, high_feat):
        return None

    def encode_teacher_latent(self, observations):
        return None

    def ppo_parameters(self):
        params = []
        params.extend(self.actor.parameters())
        params.extend(self.critic_parameters())
        for module in self.encoder_modules():
            params.extend(module.parameters())
        params.append(self.std)
        return params

    def critic_parameters(self):
        params = []
        if hasattr(self, "critic"):
            params.extend(self.critic.parameters())
        if hasattr(self, "trunk"):
            params.extend(self.trunk.parameters())
        params.extend(self.critic_loco.parameters())
        params.extend(self.critic_hand.parameters())
        return params

    def encoder_modules(self):
        return ()

    def student_encoder_parameters(self):
        return []


class WholeBodyActorCritic(_WholeBodyPolicyBase):
    """JEPLO CTS whole-body network: teacher encoders + student encoder over the 77-D frame."""

    distills_student = True

    def __init__(
        self,
        num_actions: int = NUM_ACTIONS,
        layout: WholeBodyLayout | None = None,
        actor_hidden_dims=(512, 256, 128),
        critic_trunk_dims=(512, 256),
        critic_branch_dims=(128,),
        jepa_feature_dim: int = 512,
        init_noise_std: float = 1.0,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"WholeBodyActorCritic got unexpected keyword arguments: {sorted(kwargs)}")
        super().__init__(num_actions=num_actions, init_noise_std=init_noise_std)
        layout = joint_body_layout() if layout is None else layout
        layout.check_consistency()
        self.layout = layout
        self.num_obs_hist = layout.history_length
        self.obs_proprio_dim = layout.frame_dim
        self.obs_proprio_hist_dim = layout.proprio_hist_dim
        self.obs_priv_dim = layout.priv_dim
        self.obs_height_scan_dim = layout.height_scan_dim
        self.obs_critic_proprio_dim = layout.critic_proprio_dim
        self.obs_proprio_range = layout.obs_proprio_range
        self.obs_proprio_hist_range = layout.obs_proprio_hist_range
        self.obs_priv_range = layout.obs_priv_range
        self.obs_height_scan_range = layout.obs_height_scan_range
        self.obs_critic_proprio_range = layout.obs_critic_proprio_range
        self.proprio_hist_encode_dim, self.height_map_encode_dim, self.priv_encode_dim = TEACHER_LATENT_DIMS
        self.teacher_latent_dims = TEACHER_LATENT_DIMS
        self.jepa_feature_dim = int(jepa_feature_dim)
        self.student_proprio_dim = layout.frame_dim
        self.student_proprio_hist_dim = layout.proprio_hist_dim

        actor_input_dim = layout.frame_dim + sum(TEACHER_LATENT_DIMS)
        self.actor = _mlp(actor_input_dim, actor_hidden_dims, num_actions)
        self.critic = _mlp(layout.critic_input_dim, critic_trunk_dims)
        branch_in = int(critic_trunk_dims[-1])
        self.critic_loco = _mlp(branch_in, critic_branch_dims, 1)
        self.critic_hand = _mlp(branch_in, critic_branch_dims, 1)

        self.proprio_hist_encoder = nn.Sequential(
            nn.Linear(layout.proprio_hist_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.proprio_hist_encode_dim),
            nn.Tanh(),
        )
        self.height_map_encoder = nn.Sequential(
            nn.Linear(layout.height_scan_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.height_map_encode_dim),
            nn.Tanh(),
        )
        self.priv_encoder = nn.Sequential(
            nn.Linear(layout.priv_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, self.priv_encode_dim),
            nn.Tanh(),
        )
        self.student_encoder = StudentJepaEncoder(
            obs_proprio_dim=self.student_proprio_dim,
            num_obs_hist=self.num_obs_hist,
            high_feature_dim=self.jepa_feature_dim,
            output_dims=TEACHER_LATENT_DIMS,
        )

    def encoder_modules(self):
        return (self.proprio_hist_encoder, self.height_map_encoder, self.priv_encoder)

    def student_encoder_parameters(self):
        return list(self.student_encoder.parameters())

    def extract_student_proprio_hist(self, observations):
        hist = observations[..., self.obs_proprio_hist_range[0] : self.obs_proprio_hist_range[1]]
        return hist.reshape(*hist.shape[:-1], self.obs_proprio_hist_dim)

    def get_student_actor_obs(self, observations, high_feat, detach_latent=False):
        student_latent = self.student_encoder(self.extract_student_proprio_hist(observations), high_feat)
        if detach_latent:
            student_latent = student_latent.detach()
        return torch.cat(
            [observations[..., self.obs_proprio_range[0] : self.obs_proprio_range[1]], student_latent],
            dim=-1,
        )

    def encode_student_latent(self, observations, high_feat):
        return self.student_encoder(self.extract_student_proprio_hist(observations), high_feat)

    def encode_teacher_latent(self, observations):
        return torch.cat(
            [
                self.proprio_hist_encoder(
                    observations[..., self.obs_proprio_hist_range[0] : self.obs_proprio_hist_range[1]]
                ),
                self.height_map_encoder(
                    observations[..., self.obs_height_scan_range[0] : self.obs_height_scan_range[1]]
                ),
                self.priv_encoder(observations[..., self.obs_priv_range[0] : self.obs_priv_range[1]]),
            ],
            dim=-1,
        )

    def _teacher_actor_input(self, observations):
        return torch.cat(
            [
                observations[..., self.obs_proprio_range[0] : self.obs_proprio_range[1]],
                self.encode_teacher_latent(observations),
            ],
            dim=-1,
        )

    def _critic_input(self, observations):
        # Same order as the JEPLO teacher critic: history, privileged, critic proprio, height scan.
        return torch.cat(
            [
                observations[..., self.obs_proprio_hist_range[0] : self.obs_proprio_hist_range[1]],
                observations[..., self.obs_priv_range[0] : self.obs_priv_range[1]],
                observations[..., self.obs_critic_proprio_range[0] : self.obs_critic_proprio_range[1]],
                observations[..., self.obs_height_scan_range[0] : self.obs_height_scan_range[1]],
            ],
            dim=-1,
        )


class WholeBodySharedMLP(_WholeBodyPolicyBase):
    """Paper D.4 debug network: 5-frame history, shared trunk, no LiDAR/privileged input."""

    distills_student = False
    HISTORY_FRAMES = 5

    def __init__(
        self,
        num_actions: int = NUM_ACTIONS,
        layout: WholeBodyLayout | None = None,
        actor_hidden_dims=(128,),
        trunk_hidden_dims=(512, 256),
        critic_branch_dims=(128,),
        init_noise_std: float = 1.0,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"WholeBodySharedMLP got unexpected keyword arguments: {sorted(kwargs)}")
        super().__init__(num_actions=num_actions, init_noise_std=init_noise_std)
        layout = joint_body_layout() if layout is None else layout
        layout.check_consistency()
        self.layout = layout
        self.num_obs_hist = self.HISTORY_FRAMES
        self.obs_proprio_dim = layout.frame_dim
        self.obs_proprio_hist_dim = layout.proprio_hist_dim
        self.obs_priv_dim = layout.priv_dim
        self.obs_height_scan_dim = layout.height_scan_dim
        self.obs_critic_proprio_dim = layout.critic_proprio_dim
        self.obs_proprio_range = layout.obs_proprio_range
        self.obs_proprio_hist_range = layout.obs_proprio_hist_range
        self.obs_priv_range = layout.obs_priv_range
        self.obs_height_scan_range = layout.obs_height_scan_range
        self.obs_critic_proprio_range = layout.obs_critic_proprio_range
        self.teacher_latent_dims = TEACHER_LATENT_DIMS
        self.jepa_feature_dim = 0
        self.history_dim = self.HISTORY_FRAMES * layout.frame_dim
        self.student_proprio_dim = self.history_dim
        self.student_proprio_hist_dim = self.history_dim
        self.student_encoder = None

        self.trunk = _mlp(self.history_dim, trunk_hidden_dims)
        trunk_out = int(trunk_hidden_dims[-1])
        self.actor = _mlp(trunk_out, actor_hidden_dims, num_actions)
        self.critic_loco = _mlp(trunk_out, critic_branch_dims, 1)
        self.critic_hand = _mlp(trunk_out, critic_branch_dims, 1)

    def extract_student_proprio_hist(self, observations):
        hist = observations[..., self.obs_proprio_hist_range[0] : self.obs_proprio_hist_range[1]]
        return hist.reshape(*hist.shape[:-1], self.obs_proprio_hist_dim)[..., : self.history_dim]

    def _teacher_actor_input(self, observations):
        return self.trunk(self.extract_student_proprio_hist(observations))

    def get_student_actor_obs(self, observations, high_feat, detach_latent=False):
        return self._teacher_actor_input(observations)

    def _critic_input(self, observations):
        return self.extract_student_proprio_hist(observations)


def build_whole_body_policy(network: str, layout: WholeBodyLayout, policy_cfg: dict | None = None):
    """Build the configured whole-body network (``jeplo_cts`` or ``shared_mlp``)."""
    policy_cfg = dict(policy_cfg or {})
    common = {"init_noise_std": float(policy_cfg.get("init_noise_std", 1.0))}
    if network == "jeplo_cts":
        return WholeBodyActorCritic(
            layout=layout,
            actor_hidden_dims=tuple(policy_cfg.get("actor_hidden_dims", (512, 256, 128))),
            critic_trunk_dims=tuple(policy_cfg.get("critic_trunk_dims", (512, 256))),
            critic_branch_dims=tuple(policy_cfg.get("critic_branch_dims", (128,))),
            jepa_feature_dim=int(policy_cfg.get("jepa_feature_dim", layout.jepa_feature_dim)),
            **common,
        )
    if network == "shared_mlp":
        return WholeBodySharedMLP(
            layout=layout,
            actor_hidden_dims=tuple(policy_cfg.get("actor_hidden_dims", (128,))),
            trunk_hidden_dims=tuple(policy_cfg.get("trunk_hidden_dims", (512, 256))),
            critic_branch_dims=tuple(policy_cfg.get("critic_branch_dims", (128,))),
            **common,
        )
    raise ValueError(f"unknown whole-body network {network!r}")


__all__ = [
    "ARM_ACTIONS",
    "CRITIC_HEADS",
    "LEG_ACTIONS",
    "NUM_ACTIONS",
    "TEACHER_LATENT_DIMS",
    "WholeBodyActorCritic",
    "WholeBodySharedMLP",
    "build_whole_body_policy",
]
