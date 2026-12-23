# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Derived for the whole-body joint controller task.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Event terms for the whole-body task: startup hand payload mass and the gated push.

UNTESTED IN SIMULATOR (signatures follow Lab 3.0 event manager rules).
"""

from __future__ import annotations

import torch
from isaaclab.managers import EventTermCfg, ManagerTermBase

from common.cerberus_compat.isaac_data import as_tensor


def _env_ids(env, env_ids) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    if torch.is_tensor(env_ids):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=env.device, dtype=torch.long)


def randomize_push_robot(env, env_ids, velocity_range) -> None:
    """JEPLO ``push_by_setting_velocity`` event, only while disturbances are allowed."""
    if not bool(getattr(env, "_disturbances_allowed", False)) or bool(
        getattr(env, "_quick_active", False)
    ):
        return
    from isaaclab.envs import mdp

    mdp.push_by_setting_velocity(env, env_ids, velocity_range)


class randomize_payload_mass(ManagerTermBase):
    """Startup mass event: add U(mass_range) kg to the hand body on a fraction of the envs."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from isaaclab.envs import mdp

        self._asset_cfg = cfg.params["asset_cfg"]
        self._mass_range = tuple(float(v) for v in cfg.params["mass_range"])
        self._fraction = float(cfg.params["fraction"])
        self._seed = int(cfg.params["seed"])
        self._inner_params = {
            "asset_cfg": self._asset_cfg,
            "mass_distribution_params": self._mass_range,
            "operation": "add",
            "distribution": "uniform",
            "recompute_inertia": True,
            "min_mass": 1e-6,
        }
        inner_cfg = EventTermCfg(func=mdp.randomize_rigid_body_mass, mode="startup", params=self._inner_params)
        self._inner = mdp.randomize_rigid_body_mass(cfg=inner_cfg, env=env)
        asset_data = self._inner.asset.data
        self._inner.default_mass = as_tensor(asset_data.body_mass).to(env.device).clone()
        inertia = getattr(asset_data, "body_inertia", None)
        self._inner.default_inertia = (
            as_tensor(inertia).to(env.device).clone() if inertia is not None else None
        )
        gen = torch.Generator(device="cpu").manual_seed(self._seed)
        self._selected = torch.rand(env.num_envs, generator=gen) < self._fraction
        self.payload_mass = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    def _body_index(self, asset_cfg) -> int:
        body_ids = getattr(asset_cfg, "body_ids", None)
        if body_ids is None or isinstance(body_ids, slice):
            raise RuntimeError("payload event needs exactly one hand body resolved by name")
        resolved = torch.as_tensor(body_ids).reshape(-1)
        if resolved.numel() != 1:
            raise RuntimeError(
                f"payload event expects exactly one hand body, resolved {resolved.numel()}"
            )
        names = getattr(asset_cfg, "body_names", None)
        if isinstance(names, str):
            names = (names,)
        elif names is not None:
            names = tuple(names)
        if names is not None and names != ("eef_link",):
            raise RuntimeError(f"payload event body_names must be ('eef_link',), got {names}")
        return int(resolved[0])

    def __call__(self, env, env_ids, asset_cfg, mass_range, fraction, seed) -> None:
        ids = _env_ids(env, env_ids)
        selected_mask = self._selected.to(device=ids.device)
        selected = ids[selected_mask[ids]]
        self._inner_params["asset_cfg"] = asset_cfg
        self._inner_params["mass_distribution_params"] = tuple(float(v) for v in mass_range)
        if selected.numel() == 0:
            return
        self._inner(env, selected, **self._inner_params)
        body_id = self._body_index(asset_cfg)
        masses = as_tensor(self._inner.asset.data.body_mass).to(device=env.device, dtype=torch.float32)
        default = self._inner.default_mass.to(device=env.device, dtype=torch.float32)
        self.payload_mass = (masses[:, body_id] - default[:, body_id]).clamp(min=0.0)

    def set_payload_mass(self, env, env_ids, mass_kg) -> None:
        """Set the absolute added hand-body mass (kg) for all ``env_ids`` in one mass + inertia write."""
        ids = _env_ids(env, env_ids)
        if ids.numel() == 0:
            return
        values = torch.as_tensor(mass_kg, device=ids.device, dtype=torch.float32).reshape(-1)
        if values.numel() == 1 and ids.numel() > 1:
            values = values.expand(ids.numel())
        if values.numel() != ids.numel():
            raise ValueError(f"mass_kg has {values.numel()} values for {ids.numel()} envs")
        values = values.clamp(min=0.0)
        body_id = self._body_index(self._asset_cfg)
        body_ids = torch.tensor([body_id], device=ids.device, dtype=torch.long)
        asset = self._inner.asset
        default_mass = self._inner.default_mass.to(device=ids.device, dtype=torch.float32)
        base_mass = default_mass[ids, body_id]
        masses = (base_mass + values).clamp(min=1e-6)
        asset.set_masses_index(masses=masses.unsqueeze(-1), body_ids=body_ids, env_ids=ids)
        default_inertia = getattr(self._inner, "default_inertia", None)
        if default_inertia is not None and hasattr(asset, "set_inertias_index"):
            default_inertia = default_inertia.to(device=ids.device, dtype=torch.float32)
            ratios = (masses / base_mass.clamp_min(1e-12)).unsqueeze(-1)
            # Lab expects (len(env_ids), len(body_ids), 9).
            inertias = (default_inertia[ids, body_id, :] * ratios).unsqueeze(1)
            asset.set_inertias_index(inertias=inertias, body_ids=body_ids, env_ids=ids)
        self.payload_mass[ids] = values.to(device=self.payload_mass.device, dtype=self.payload_mass.dtype)


__all__ = ["randomize_payload_mass", "randomize_push_robot"]
