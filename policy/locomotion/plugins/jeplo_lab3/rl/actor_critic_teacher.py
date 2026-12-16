# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
# Base portions Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION (BSD-3-Clause)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""JEPLO ActorCriticTeacher ported to Lab 3.0 observation layout.

UNTESTED IN SIMULATOR / UNTESTED WITHOUT TORCH.

Same state-dict keys as JEPLO (``actor.*``, ``critic.*``, ``proprio_hist_encoder.*``,
``height_map_encoder.*``, ``priv_encoder.*``, ``std``). Observation ranges/dims come from
``policy/locomotion/jeplo_layout/layout_spec.py`` (or an ``env_cfg`` carrying the JEPLO
``obs_*`` attributes) instead of hard-coded 450/300/50/45 offsets.
"""

from __future__ import annotations

from torch import nn

from policy.locomotion.jeplo_layout.layout_spec import ObservationLayout

from .actor_critic import ActorCritic


class ActorCriticTeacher(ActorCritic):
    is_recurrent = False

    def __init__(
        self,
        num_actions,
        env_cfg=None,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation="elu",
        init_noise_std=1.0,
        layout: ObservationLayout | None = None,
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCriticTeacher.__init__ got unexpected arguments, which will be ignored: " + str(kwargs.keys()),
            )
        if layout is None:
            layout = ObservationLayout.from_env_cfg(env_cfg) if env_cfg is not None else ObservationLayout()
        layout.check_consistency()
        self.layout = layout

        # JEPLO hardcodes ELU for the teacher (actor_critic_teacher.py:49,80); keep that fidelity.
        from rsl_rl.utils import resolve_nn_activation

        activation_mod = resolve_nn_activation("elu")

        self.obs_proprio_range = layout.obs_proprio_range
        self.obs_proprio_hist_range = layout.obs_proprio_hist_range
        self.obs_priv_range = layout.obs_priv_range
        self.obs_height_scan_range = layout.obs_height_scan_range
        self.obs_critic_proprio_range = layout.obs_critic_proprio_range

        self.obs_proprio_dim = layout.obs_proprio_dim
        self.obs_proprio_hist_dim = layout.obs_proprio_hist_dim
        self.obs_priv_dim = layout.obs_priv_dim
        self.obs_height_scan_dim = layout.obs_height_scan_dim
        self.obs_critic_proprio_dim = layout.obs_critic_proprio_dim

        self.num_actions = num_actions
        self.proprio_hist_encode_dim = 64
        self.height_map_encode_dim = 64
        self.priv_encode_dim = 64

        super().__init__(
            num_actor_obs=self.obs_proprio_dim
            + self.proprio_hist_encode_dim
            + self.height_map_encode_dim
            + self.priv_encode_dim,
            num_critic_obs=self.obs_proprio_hist_dim
            + self.obs_priv_dim
            + self.obs_height_scan_dim
            + self.obs_critic_proprio_dim,
            num_actions=num_actions,
            actor_hidden_dims=list(actor_hidden_dims),
            critic_hidden_dims=list(critic_hidden_dims),
            activation="elu",
            init_noise_std=init_noise_std,
        )

        self.proprio_hist_encoder = nn.Sequential(
            nn.Linear(self.obs_proprio_hist_dim, 256),
            activation_mod,
            nn.Linear(256, 128),
            activation_mod,
            nn.Linear(128, self.proprio_hist_encode_dim),
            nn.Tanh(),
        )

        self.height_map_encoder = nn.Sequential(
            nn.Linear(self.obs_height_scan_dim, 256),
            activation_mod,
            nn.Linear(256, 128),
            activation_mod,
            nn.Linear(128, self.height_map_encode_dim),
            nn.Tanh(),
        )

        self.priv_encoder = nn.Sequential(
            nn.Linear(self.obs_priv_dim, 256),
            activation_mod,
            nn.Linear(256, 128),
            activation_mod,
            nn.Linear(128, self.priv_encode_dim),
            nn.Tanh(),
        )

    def get_policy_params(self):
        params = []
        params.extend(self.actor.parameters())
        params.extend(self.height_map_encoder.parameters())
        params.extend(self.proprio_hist_encoder.parameters())
        params.extend(self.priv_encoder.parameters())
        return params

    def reset(self, dones=None):
        pass

    def act(self, observations, masks=None, hidden_states=None):
        obs = self._teacher_actor_input(observations)
        return super().act(obs)

    def act_inference(self, observations):
        obs = self._teacher_actor_input(observations)
        return super().act_inference(obs)

    def _teacher_actor_input(self, observations):
        import torch

        return torch.cat(
            [
                observations[..., self.obs_proprio_range[0] : self.obs_proprio_range[1]],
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

    def evaluate(self, critic_observations, masks=None, hidden_states=None):
        import torch

        obs = torch.cat(
            [
                critic_observations[..., self.obs_proprio_hist_range[0] : self.obs_proprio_hist_range[1]],
                critic_observations[..., self.obs_priv_range[0] : self.obs_priv_range[1]],
                critic_observations[
                    ..., self.obs_critic_proprio_range[0] : self.obs_critic_proprio_range[1]
                ],
                critic_observations[..., self.obs_height_scan_range[0] : self.obs_height_scan_range[1]],
            ],
            dim=-1,
        )
        return super().evaluate(obs)


__all__ = ["ActorCriticTeacher"]
