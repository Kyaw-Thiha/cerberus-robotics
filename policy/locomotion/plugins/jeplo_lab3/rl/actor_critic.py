# This file is part of the JEPLO port:
# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION (BSD-3-Clause base)
# JEPLO modifications: Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# SPDX-License-Identifier: BSD-3-Clause OR GPL-3.0 (see docs/jeplo_lab3_port/breakage_rl.md)
"""JEPLO ActorCritic ported to rsl-rl-lib 5.5.1 / Lab 3.0.

UNTESTED IN SIMULATOR / UNTESTED WITHOUT TORCH (no torch on the CPU-only laptop).

State-dict keys are kept identical to JEPLO's ``ActorCritic`` so the existing v1 checkpoint
(``outputs/scratch/s12/b/jeplo/ckpt_model_16199.pt``) loads unchanged: ``actor.0.weight`` ...
``critic.6.bias``, ``std`` (or ``log_std``). rsl-rl-lib 5.5.1 removed ``ActorCritic`` from
``rsl_rl.modules`` (models are split into ``MLPModel``/``RNNModel``/``CNNModel``); we reuse only
``rsl_rl.utils.resolve_nn_activation``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    """MLP actor-critic with JEPLO's attribute/state-dict names."""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=(256, 256, 256),
        critic_hidden_dims=(256, 256, 256),
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        from rsl_rl.utils import resolve_nn_activation

        activation = resolve_nn_activation(activation)

        mlp_input_dim_a = num_actor_obs
        mlp_input_dim_c = num_critic_obs
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for layer_index in range(len(actor_hidden_dims)):
            if layer_index == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)

        critic_layers = []
        critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
        critic_layers.append(activation)
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(activation)
        self.critic = nn.Sequential(*critic_layers)

        print("ActorCritic:")
        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        self.distribution = None
        Normal.set_default_validate_args(False)

    @staticmethod
    def init_weights(sequential, scales):
        for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear)):
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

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
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)


__all__ = ["ActorCritic"]
