# This file is part of the JEPLO port glue (GPL-3.0 plugin; see plugin README.md).
"""Precise leg-policy env: arm joints and body commands replay a joint-body reference dataset.

Episodes start in the first reference frame's arm pose (body commands ramp from neutral to the
first frame) and sample windows as long as the episode so the reference never holds early.
In play mode (no dataset) an external precise command is applied through ``set_command``
(hand target -> body pose via the training target pool) and ``set_arm_joint_targets``.
UNTESTED IN SIMULATOR (loader/sampler and play routing have CPU tests).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from policy.locomotion.tasks.precise_body_v1 import dataset as precise_dataset

from .precise_body_env_cfg import PreciseBodyEnvCfg
from .whole_body_env import WholeBodyEnv

PRECISE_PLAY_TASK_ID = "Isaac-PreciseBody-JeploLab3-Play-v1"
PRECISE_PLAY_ENV_CFG = (
    "policy.locomotion.plugins.jeplo_lab3.env.tasks.precise_body_env_cfg:PreciseBodyEnvCfg"
)
PRECISE_PLAY_ENV = "policy.locomotion.plugins.jeplo_lab3.env.tasks.precise_body_env:PreciseBodyEnv"


def register_precise_play_task() -> None:
    """Register the precise play/test gym task once (body_test builds it by name)."""
    from policy.locomotion.core.platforms.registry import register_task

    try:
        register_task(
            PRECISE_PLAY_TASK_ID,
            PRECISE_PLAY_ENV_CFG,
            None,
            entry_point=PRECISE_PLAY_ENV,
            play=True,
        )
    except ValueError as exc:
        if "already registered" not in str(exc):
            raise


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
        self._ref_ramp_step = None
        self._external_body_mask = None
        shards = _expand_shards(cfg.reference_shards)
        if shards:
            dataset_cfg = precise_dataset.load_dataset_config(cfg.reference_config)
            loaded = precise_dataset.load_dataset(shards, dataset_cfg)
            if loaded["n_episodes"] == 0:
                raise ValueError("precise reference dataset has no fall-free episodes")
            # Recordings start and stop mid-episode, so some are short; the sampler skips those.
            window = int(cfg.reference_window_steps)
            lengths = [int(ep["arm_joint_pos"].shape[0]) for ep in loaded["episodes"]]
            usable = sum(length >= window for length in lengths)
            if not usable:
                raise ValueError(f"no reference episode has {window} steps (longest {max(lengths)})")
            self._ref_sampler = precise_dataset.WindowSampler(
                loaded["episodes"],
                window_steps=int(cfg.reference_window_steps),
                seed=int(getattr(cfg, "seed", 42)),
            )
            print(
                f"[PreciseBodyEnv] loaded {loaded['n_episodes']} fall-free episodes, {usable} long enough, "
                f"from {len(shards)} shards (dropped {loaded['dropped_falls']})",
                flush=True,
            )
        else:
            print(
                "[PreciseBodyEnv] WARNING no reference shards given: play/test fallback uses the "
                "external command from set_command (hand target -> body pose) and set_arm_joint_targets",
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
        self._ref_ramp_step = torch.zeros(n, dtype=torch.long, device=self.device)
        self._external_body_mask = torch.zeros(n, dtype=torch.bool, device=self.device)
        if self._ref_sampler is None and self._body_cmd_enabled:
            # Play fallback until an external precise command arrives: level body at nominal height.
            neutral = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
            neutral[:, 2] = float(self._nominal_height)
            self._body_cmd_current.copy_(neutral)
            self._body_cmd_start.copy_(neutral)
            self._body_cmd_goal.copy_(neutral)

    def _ramp_steps(self) -> int:
        dt = float(self.step_dt)
        return max(1, int(round(float(self.cfg.reference_ramp_s) / max(dt, 1e-6))))

    def _sample_reference_window(self, env_id: int) -> None:
        window = self._ref_sampler.sample()
        w = int(self.cfg.reference_window_steps)
        self._ref_arm[:, env_id] = torch.as_tensor(
            window["arm_joint_pos"], dtype=torch.float32, device=self.device
        )[:w]
        body = np.stack([window["body_roll"], window["body_pitch"], window["body_height"]], axis=-1)
        self._ref_body[:, env_id] = torch.as_tensor(body, dtype=torch.float32, device=self.device)[:w]
        self._ref_base[:, env_id] = torch.as_tensor(
            window["base_lin_vel"], dtype=torch.float32, device=self.device
        )[:w]
        self._ref_yaw[:, env_id, 0] = torch.as_tensor(
            window["base_yaw_rate"], dtype=torch.float32, device=self.device
        )[:w]
        self._ref_step[env_id] = 0
        self._ref_ramp_step[env_id] = 0

    def _reset_episode(self, ids: torch.Tensor) -> None:
        if self._ref_sampler is not None and self._ref_arm is not None:
            for env_id in ids.tolist():
                self._sample_reference_window(env_id)
            first_arm = self._ref_arm[0, ids].to(dtype=torch.float32)
            first_pos, first_quat = self._fk_pose(first_arm)
            self._arm_reset_q[ids] = first_arm
            self._arm_reset_pos[ids] = first_pos.to(torch.float32)
            self._arm_reset_quat[ids] = first_quat.to(torch.float32)
            # Start the arm in the first reference pose (3.0.0 writers, state not only the PD target).
            robot = self._robot
            robot.write_joint_position_to_sim_index(
                position=first_arm, joint_ids=self._arm_joint_ids_t, env_ids=ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=torch.zeros_like(first_arm), joint_ids=self._arm_joint_ids_t, env_ids=ids
            )
        super()._reset_episode(ids)
        if self._ref_sampler is not None and self._body_cmd_enabled:
            first_body = self._ref_body[0, ids]
            neutral = torch.zeros_like(first_body)
            neutral[:, 2] = float(self._nominal_height)
            self._body_cmd_current[ids] = neutral
            self._body_cmd_start[ids] = neutral
            self._body_cmd_goal[ids] = first_body
            self._body_cmd_elapsed[ids] = 0.0
            self._body_cmd_wait[ids] = 1e9

    def _reset_body_commands(self, ids: torch.Tensor) -> None:
        if self._ref_sampler is None and self._body_cmd_enabled:
            # Play mode: keep the externally commanded body pose across resets.
            keep = self._external_body_mask[ids]
            if bool(keep.all()):
                return
            if bool(keep.any()):
                ids = ids[~keep]
        super()._reset_body_commands(ids)

    def _body_command_step(self, dt: float) -> None:
        if self._ref_sampler is None and self._body_cmd_enabled:
            if bool(self._external_body_mask.all()):
                return
        super()._body_command_step(dt)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if self._arm_driver == "replay" and self._ref_sampler is not None and self._ref_arm is not None:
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
            target = self._ref_body[idx, env_ids]
            ramp_steps = self._ramp_steps()
            alpha = ((self._ref_ramp_step + 1).clamp(max=ramp_steps).to(torch.float32) / ramp_steps).unsqueeze(-1)
            neutral = torch.zeros_like(target)
            neutral[:, 2] = float(self._nominal_height)
            body = neutral * (1.0 - alpha) + target * alpha
            self._body_cmd_current.copy_(body)
            self._ref_ramp_step.add_(1).clamp_(max=ramp_steps)
        self._ref_step.add_(1).clamp_(max=self._ref_body.shape[0] - 1)

    def set_command(
        self,
        hand_pos,
        hand_quat,
        base_lin_vel,
        base_yaw_rate,
        env_ids=None,
    ) -> None:
        # The precise arm/body command arrives through set_precise_command (computed once by the caller).
        super().set_command(hand_pos, hand_quat, base_lin_vel, base_yaw_rate, env_ids=env_ids)

    def set_precise_command(
        self,
        arm_joint_pos,
        body_roll,
        body_pitch,
        body_height,
        env_ids=None,
    ) -> None:
        """Apply the caller's arm joints and body pose (only rows whose command changed)."""
        if self._ref_sampler is not None or not self._body_cmd_enabled:
            return
        ids = self._env_ids(env_ids)
        n = ids.numel()
        if n == 0:
            return
        arm = torch.as_tensor(arm_joint_pos, dtype=torch.float32, device=self.device)
        if arm.ndim == 1:
            arm = arm.reshape(1, 6)
        if arm.shape[0] == 1 and n > 1:
            arm = arm.expand(n, 6)
        if arm.shape != (n, 6):
            raise ValueError(f"arm_joint_pos shape {tuple(arm.shape)} != ({n}, 6)")
        arm = arm.clamp(min=self._arm_soft_low, max=self._arm_soft_high)
        parts = []
        for value in (body_roll, body_pitch, body_height):
            t = torch.as_tensor(value, dtype=torch.float32, device=self.device).reshape(-1)
            if t.numel() == 1 and n > 1:
                t = t.expand(n)
            if t.numel() != n:
                raise ValueError(f"body command has {t.numel()} values for {n} envs")
            parts.append(t)
        body = torch.stack(parts, dim=-1)

        arm_changed = (~self._arm_override_mask[ids]) | (
            (arm - self._arm_override_q[ids]).abs().amax(dim=-1) > 1e-6
        )
        body_changed = (~self._external_body_mask[ids]) | (
            (body - self._body_cmd_current[ids]).abs().amax(dim=-1) > 1e-6
        )
        if bool(arm_changed.any()):
            rows = ids[arm_changed]
            self._arm_override_q[rows] = arm[arm_changed]
            self._arm_override_mask[rows] = True
        if bool(body_changed.any()):
            rows = ids[body_changed]
            values = body[body_changed]
            self._body_cmd_current[rows] = values
            self._body_cmd_start[rows] = values
            self._body_cmd_goal[rows] = values
            self._body_cmd_elapsed[rows] = self._body_cmd_move_duration
            self._body_cmd_timer[rows] = 0.0
            self._body_cmd_wait[rows] = 1e9
            self._body_cmd_initialized[rows] = True
            self._external_body_mask[rows] = True

    def release_command(self) -> None:
        super().release_command()
        self._external_body_mask.fill_(False)


__all__ = ["PRECISE_PLAY_TASK_ID", "PreciseBodyEnv", "register_precise_play_task"]
