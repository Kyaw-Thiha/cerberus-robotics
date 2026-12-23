"""Batched payload and hand-force disturbance sampling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch


def _ids(env_ids: torch.Tensor | Sequence[int] | None, num_envs: int, device: torch.device) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(num_envs, device=device, dtype=torch.long)
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=device, dtype=torch.long)


class DisturbanceSampler:
    """Per-episode payload mass and hand-force pulses, gated by the stage clock."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        num_envs: int,
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> None:
        self._cfg = cfg
        self._dist = cfg["disturbances"]
        self._num_envs = int(num_envs)
        self._device = torch.device(device)
        self._generator = generator
        self._payload_range = tuple(float(v) for v in self._dist["payload_mass_kg"])
        self._force_prob = float(self._dist["hand_force_probability"])
        self._force_max = float(self._dist["hand_force_max_n"])
        self._force_interval = tuple(float(v) for v in self._dist["hand_force_interval_s"])
        self._force_duration = float(self._dist["hand_force_duration_s"])

        n = self._num_envs
        self._payload = torch.zeros(n, dtype=torch.float32, device=self._device)
        self._force_active = torch.zeros(n, dtype=torch.bool, device=self._device)
        self._event_timer = torch.zeros(n, dtype=torch.float32, device=self._device)
        self._pulse_remaining = torch.zeros(n, dtype=torch.float32, device=self._device)
        self._pulse_force = torch.zeros((n, 3), dtype=torch.float32, device=self._device)
        self._force = torch.zeros((n, 3), dtype=torch.float32, device=self._device)

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=self._device, generator=self._generator, dtype=torch.float32)

    def _draw_force(self, count: int) -> torch.Tensor:
        direction = torch.randn((count, 3), device=self._device, generator=self._generator, dtype=torch.float32)
        norm = torch.linalg.norm(direction, dim=-1, keepdim=True)
        direction = torch.where(norm > 1e-8, direction / norm.clamp_min(1e-8), torch.zeros_like(direction))
        direction[:, 0] = torch.where(norm.squeeze(-1) > 1e-8, direction[:, 0], torch.ones(count, device=self._device))
        magnitude = self._force_max * self._rand((count, 1))
        return direction * magnitude

    def _draw_interval(self, count: int) -> torch.Tensor:
        lo, hi = self._force_interval
        return lo + (hi - lo) * self._rand((count,))

    def sample_episode(self, env_ids: torch.Tensor | Sequence[int] | None, stage: str) -> None:
        """Sample payload mass and hand-force episode flags for ``env_ids``."""
        if stage not in self._cfg["stages"]["order"]:
            raise ValueError(f"unknown stage {stage!r}")
        spec = self._cfg["stages"][stage]
        ids = _ids(env_ids, self._num_envs, self._device)
        n = ids.numel()
        if n == 0:
            return
        payload_prob = float(spec["payload_probability"])
        lo, hi = self._payload_range
        has_payload = self._rand((n,)) < payload_prob
        mass = (lo + (hi - lo) * self._rand((n,))) * has_payload.to(torch.float32)
        self._payload[ids] = mass

        active = self._rand((n,)) < self._force_prob
        self._force_active[ids] = active
        self._event_timer[ids] = self._draw_interval(n)
        self._pulse_remaining[ids] = 0.0
        self._pulse_force[ids] = 0.0
        self._force[ids] = 0.0

    def step(self, dt: float, *, allowed: bool) -> torch.Tensor:
        """Advance hand-force timers; returns hand force (N,3) in the base frame (zero unless allowed)."""
        if dt < 0.0:
            raise ValueError("dt must be non-negative")
        if not allowed:
            self._force = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._device)
            return self._force

        dt_f = float(dt)
        active = self._force_active
        pulsing = active & (self._pulse_remaining > 0.0)
        if bool(pulsing.any()):
            self._pulse_remaining[pulsing] = (self._pulse_remaining[pulsing] - dt_f).clamp_min(0.0)
        ended = pulsing & (self._pulse_remaining <= 0.0)
        if bool(ended.any()):
            count = int(ended.sum())
            self._pulse_force[ended] = 0.0
            self._event_timer[ended] = self._draw_interval(count)

        waiting = active & (self._pulse_remaining <= 0.0)
        self._event_timer[waiting] -= dt_f
        start = waiting & (self._event_timer <= 0.0) & (~ended)
        if bool(start.any()):
            count = int(start.sum())
            self._pulse_force[start] = self._draw_force(count)
            self._pulse_remaining[start] = self._force_duration
            self._event_timer[start] = 0.0
        # Pulses that start and fit entirely in this step decay immediately.
        expired = start & (self._pulse_remaining <= dt_f)
        if bool(expired.any()):
            count = int(expired.sum())
            self._pulse_remaining[expired] = 0.0
            self._pulse_force[expired] = 0.0
            self._event_timer[expired] = self._draw_interval(count)

        self._force = torch.where(active.unsqueeze(-1), self._pulse_force, torch.zeros_like(self._pulse_force))
        # Non-finite guards are unnecessary: magnitudes are bounded by the configured maximum.
        return self._force

    def payload(self) -> torch.Tensor:
        """Payload mass per env (N,), kg."""
        return self._payload

    def hand_force(self) -> torch.Tensor:
        """Last hand force per env (N,3), base frame, N."""
        return self._force


__all__ = ["DisturbanceSampler"]
