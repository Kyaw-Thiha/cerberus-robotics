"""Batched base-command sampler for standing and moving episodes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch


def _ids(env_ids: torch.Tensor | Sequence[int] | None, num_envs: int, device: torch.device) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(num_envs, device=device, dtype=torch.long)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=device, dtype=torch.long)


class BaseCommandSampler:
    """Standing or moving base commands with stage speed caps, resamples and short stops."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        num_envs: int,
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> None:
        self._cfg = cfg
        self._commands = cfg["commands"]
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self._generator = generator
        self._resample_interval = float(self._commands["resample_interval_s"])
        self._stop_rate_hz = float(self._commands["stop_rate_hz"])
        self._stop_duration = tuple(float(v) for v in self._commands["stop_duration_s"])
        self._vy_scale = float(self._commands["vy_scale"])
        self._yaw_max = float(self._commands["yaw_rate_max_rad_s"])
        slow = self._commands.get("slow_practice")
        self._slow_share = 0.0 if slow is None else float(slow["share"])
        self._slow_speed = (0.0, 0.0) if slow is None else tuple(float(v) for v in slow["speed_mps"])
        self._slow_straight_share = 0.0 if slow is None else float(slow["straight_share"])

        n = self._num_envs
        self._standing = torch.ones(n, dtype=torch.bool, device=self._device)
        self._speed_max = torch.zeros(n, dtype=torch.float32, device=self._device)
        self._moving_lin_vel = torch.zeros((n, 2), dtype=torch.float32, device=self._device)
        self._moving_yaw_rate = torch.zeros((n, 1), dtype=torch.float32, device=self._device)
        self._resample_timer = torch.zeros(n, dtype=torch.float32, device=self._device)
        self._stop_remaining = torch.zeros(n, dtype=torch.float32, device=self._device)
        self._stop_event_timer = torch.full((n,), float("inf"), dtype=torch.float32, device=self._device)
        self._lin_vel = torch.zeros((n, 2), dtype=torch.float32, device=self._device)
        self._yaw_rate = torch.zeros((n, 1), dtype=torch.float32, device=self._device)
        self._refresh_outputs()

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=self._device, generator=self._generator, dtype=torch.float32)

    def _draw_moving(self, ids: torch.Tensor, speed_max: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = ids.numel()
        if self._slow_share <= 0.0:
            speed = speed_max * self._rand((n,))
            direction = self._rand((n,)) * (2.0 * math.pi)
            lin = torch.stack(
                [speed * torch.cos(direction), self._vy_scale * speed * torch.sin(direction)], dim=-1
            )
            yaw = (2.0 * self._rand((n,)) - 1.0) * self._yaw_max
            return lin, yaw.unsqueeze(-1)
        slow = self._rand((n,)) < self._slow_share
        speed = speed_max * self._rand((n,))
        lo, hi = self._slow_speed
        slow_speed = lo + (hi - lo) * self._rand((n,))
        direction = self._rand((n,)) * (2.0 * math.pi)
        cos_dir, sin_dir = torch.cos(direction), torch.sin(direction)
        # Rescale so the vy-shrunk sideways component keeps the actual speed inside the slow band.
        slow_scale = slow_speed / torch.sqrt(cos_dir * cos_dir + (self._vy_scale * sin_dir) ** 2)
        scale = torch.where(slow, slow_scale, speed)
        lin = torch.stack([scale * cos_dir, self._vy_scale * scale * sin_dir], dim=-1)
        yaw = (2.0 * self._rand((n,)) - 1.0) * self._yaw_max
        straight = self._rand((n,)) < self._slow_straight_share
        yaw = torch.where(slow & straight, torch.zeros_like(yaw), yaw)
        return lin, yaw.unsqueeze(-1)

    def _next_stop_interval(self, n: int) -> torch.Tensor:
        if self._stop_rate_hz <= 0.0 or n == 0:
            return torch.full((n,), float("inf"), dtype=torch.float32, device=self._device)
        # Exponential inter-arrival time for a Poisson process at stop_rate_hz.
        u = self._rand((n,)).clamp_min(1e-7)
        return -torch.log(u) / self._stop_rate_hz

    def _refresh_outputs(self) -> None:
        moving = ~self._standing
        active = moving & (self._stop_remaining <= 0.0)
        self._lin_vel = torch.where(active.unsqueeze(-1), self._moving_lin_vel, torch.zeros_like(self._moving_lin_vel))
        self._yaw_rate = torch.where(active.unsqueeze(-1), self._moving_yaw_rate, torch.zeros_like(self._moving_yaw_rate))

    def sample(self, env_ids: torch.Tensor | Sequence[int] | None, stage: str) -> None:
        """Choose standing/moving per episode and draw the first command for ``env_ids``."""
        if stage not in self._cfg["stages"]["order"]:
            raise ValueError(f"unknown stage {stage!r}")
        spec = self._cfg["stages"][stage]
        ids = _ids(env_ids, self._num_envs, self._device)
        n = ids.numel()
        if n == 0:
            return
        share = float(spec["standing_share"])
        if share >= 1.0:
            standing = torch.ones(n, dtype=torch.bool, device=self._device)
        elif share <= 0.0:
            standing = torch.zeros(n, dtype=torch.bool, device=self._device)
        else:
            standing = self._rand((n,)) < share
        self._standing[ids] = standing
        self._speed_max[ids] = float(spec["speed_max_mps"])
        self._resample_timer[ids] = 0.0
        self._stop_remaining[ids] = 0.0
        self._moving_lin_vel[ids] = 0.0
        self._moving_yaw_rate[ids] = 0.0
        moving_ids = ids[~standing]
        if moving_ids.numel() > 0:
            lin, yaw = self._draw_moving(moving_ids, self._speed_max[moving_ids])
            self._moving_lin_vel[moving_ids] = lin
            self._moving_yaw_rate[moving_ids] = yaw
            self._stop_event_timer[moving_ids] = self._next_stop_interval(moving_ids.numel())
        self._stop_event_timer[ids[standing]] = float("inf")
        self._refresh_outputs()

    def step(self, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance timers; returns base_lin_vel (N,2) and base_yaw_rate (N,1)."""
        if dt < 0.0:
            raise ValueError("dt must be non-negative")
        if dt == 0.0:
            return self._lin_vel, self._yaw_rate
        dt_f = float(dt)
        moving = ~self._standing

        self._resample_timer[moving] += dt_f
        due = moving & (self._resample_timer >= self._resample_interval)
        if bool(due.any()):
            count = int(due.sum())
            lin, yaw = self._draw_moving(torch.nonzero(due, as_tuple=False).squeeze(-1), self._speed_max[due])
            self._moving_lin_vel[due] = lin
            self._moving_yaw_rate[due] = yaw
            self._resample_timer[due] = self._resample_timer[due] % self._resample_interval

        stopping = self._stop_remaining > 0.0
        ended = stopping & (self._stop_remaining <= dt_f)
        if bool(stopping.any()):
            self._stop_remaining[stopping] = (self._stop_remaining[stopping] - dt_f).clamp_min(0.0)
        if bool(ended.any()):
            ended_ids = torch.nonzero(ended, as_tuple=False).squeeze(-1)
            self._stop_event_timer[ended_ids] = self._next_stop_interval(ended_ids.numel())
        waiting = moving & (self._stop_remaining <= 0.0)
        self._stop_event_timer[waiting] -= dt_f
        start_stop = waiting & (self._stop_event_timer <= 0.0)
        if bool(start_stop.any()):
            count = int(start_stop.sum())
            lo, hi = self._stop_duration
            duration = lo + (hi - lo) * self._rand((count,))
            self._stop_remaining[start_stop] = duration
            self._stop_event_timer[start_stop] = float("inf")

        self._refresh_outputs()
        return self._lin_vel, self._yaw_rate

    def current(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current base_lin_vel (N,2) and base_yaw_rate (N,1)."""
        return self._lin_vel, self._yaw_rate

    @property
    def standing_mask(self) -> torch.Tensor:
        """Boolean (N,) mask, True for standing episodes."""
        return self._standing


__all__ = ["BaseCommandSampler"]
