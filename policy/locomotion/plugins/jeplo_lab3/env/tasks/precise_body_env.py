# This file is part of the JEPLO port glue (GPL-3.0 plugin; see plugin README.md).
"""Precise leg-policy env: arm joints and body commands replay a joint-body reference dataset.

UNTESTED IN SIMULATOR (CPU-only session; the pure reference loader/sampler has CPU tests in
``policy/locomotion/tasks/precise_body_v1/tests``). Each episode samples a window of full
transitions from the fall-free references and follows it frame by frame: arm joint targets are
applied through the PD override, body roll/pitch/height and base velocity through the env commands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from policy.locomotion.tasks.precise_body_v1 import dataset as precise_dataset

from .precise_body_env_cfg import PreciseBodyEnvCfg
from .whole_body_env import WholeBodyEnv


def _expand_shards(value: object) -> tuple[str, ...]:
    if not value:
        return ()
    parts: list[str] = []
    if isinstance(value, (str, Path)):
        branches = [str(value)]
    else:
        branches = [str(v) for v in value]
    for branch in branches:
        for item in branch.split(","):
            item = item.strip()
            if not item:
                continue
            path = Path(item)
            if path.is_dir():
                parts.extend(str(p) for p in sorted(path.glob("*.npz")))
            else:
                parts.append(str(path))
    return tuple(parts)


class PreciseBodyEnv(WholeBodyEnv):
    cfg: PreciseBodyEnvCfg
    supports_arm_replay = True

    def __init__(self, cfg: PreciseBodyEnvCfg, render_mode: str | None = None, **kwargs):
        self._ref_sampler = None
        self._ref_arm = None
        self._ref_body = None
        self._ref_base = None
        self._ref_yaw = None
        self._ref_step = None
        shards = _expand_shards(cfg.reference_shards)
        if shards:
            dataset_cfg = precise_dataset.load_dataset_config(cfg.reference_config)
            loaded = precise_dataset.load_dataset(shards, dataset_cfg)
            self._ref_sampler = precise_dataset.WindowSampler(
                loaded["episodes"],
                window_steps=int(cfg.reference_window_steps),
                seed=int(getattr(cfg, "seed", 42)),
            )
            print(
                f"[PreciseBodyEnv] loaded {loaded['n_episodes']} fall-free episodes "
                f"from {len(shards)} shards (dropped {loaded['dropped_falls']})",
                flush=True,
            )
        else:
            print(
                "[PreciseBodyEnv] WARNING no reference shards given: replay fallback holds the reset "
                "arm targets and samples body commands independently (smoke only)",
                flush=True,
            )
        super().__init__(cfg, render_mode, **kwargs)
        self._init_reference_buffers()

    def _init_reference_buffers(self) -> None:
        w = int(self.cfg.reference_window_steps)
        n = int(self.num_envs)
        self._ref_arm = torch.zeros((w, n, 6), device=self.device)
        self._ref_body = torch.zeros((w, n, 3), device=self.device)
        self._ref_base = torch.zeros((w, n, 2), device=self.device)
        self._ref_yaw = torch.zeros((w, n, 1), device=self.device)
        self._ref_step = torch.zeros(n, dtype=torch.long, device=self.device)

    def _reset_episode(self, ids: torch.Tensor) -> None:
        super()._reset_episode(ids)
        if self._ref_sampler is None or self._ref_arm is None:
            return
        w = int(self.cfg.reference_window_steps)
        for env_id in ids.tolist():
            window = self._ref_sampler.sample()
            self._ref_arm[:, env_id] = torch.as_tensor(
                window["arm_joint_pos"], dtype=torch.float32, device=self.device
            )[:w]
            body = np.stack(
                [window["body_roll"], window["body_pitch"], window["body_height"]], axis=-1
            )[:w]
            self._ref_body[:, env_id] = torch.as_tensor(body, dtype=torch.float32, device=self.device)
            self._ref_base[:, env_id] = torch.as_tensor(
                window["base_lin_vel"], dtype=torch.float32, device=self.device
            )[:w]
            self._ref_yaw[:, env_id, 0] = torch.as_tensor(
                window["base_yaw_rate"], dtype=torch.float32, device=self.device
            )[:w]
            self._ref_step[env_id] = 0

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if self._arm_driver == "replay":
            # Arm PD follows the replayed joint targets; base velocity comes from the same frame.
            if self._ref_sampler is None or self._ref_arm is None:
                self._arm_override_q.copy_(self._arm_reset_q)
                self._arm_override_mask[:] = True
            else:
                idx = self._ref_step.clamp(max=self._ref_arm.shape[0] - 1)
                env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
                self._arm_override_q.copy_(self._ref_arm[idx, env_ids])
                self._arm_override_mask[:] = True
                self._external_cmd[:, 7:9] = self._ref_base[idx, env_ids]
                self._external_cmd[:, 9] = self._ref_yaw[idx, env_ids, 0]
                self._external_mask[:] = True
        super()._pre_physics_step(actions)

    def _arm_pre_physics_step(self) -> None:
        super()._arm_pre_physics_step()
        if self._arm_driver != "replay" or self._ref_sampler is None or self._ref_body is None:
            return
        if self._body_cmd_enabled:
            idx = self._ref_step.clamp(max=self._ref_body.shape[0] - 1)
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            # Overwrite the independently sampled command with the recorded reference posture.
            self._body_cmd_current.copy_(self._ref_body[idx, env_ids])
        self._ref_step.add_(1).clamp_(max=self._ref_body.shape[0] - 1)


__all__ = ["PreciseBodyEnv"]
