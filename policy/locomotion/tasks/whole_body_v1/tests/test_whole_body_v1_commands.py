"""Base command sampler tests: standing share, speed caps and stop rate."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_config_for_commands", "config.py")
bc = _load("_wbv1_base_commands_under_test", "base_commands.py")


def test_standing_share_short_is_one_and_others_half():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(1)
    sampler = bc.BaseCommandSampler(cfg, 10000, "cpu", gen)
    sampler.sample(None, "short")
    assert bool(sampler.standing_mask.all())
    lin, yaw = sampler.step(0.7)
    assert torch.equal(lin, torch.zeros_like(lin)) and torch.equal(yaw, torch.zeros_like(yaw))
    for stage in ("slow", "reach", "full"):
        sampler.sample(None, stage)
        share = float(sampler.standing_mask.float().mean())
        assert abs(share - 0.5) <= 0.02, f"{stage}: standing share {share}"
        lin, yaw = sampler.step(0.5)
        assert torch.equal(lin[sampler.standing_mask], torch.zeros_like(lin[sampler.standing_mask]))
        assert torch.equal(yaw[sampler.standing_mask], torch.zeros_like(yaw[sampler.standing_mask]))


def test_speed_never_over_stage_max_and_low_speeds_occur():
    cfg = config.load_config("joint_body_v1")
    for stage in ("slow", "full"):
        gen = torch.Generator().manual_seed(3)
        sampler = bc.BaseCommandSampler(cfg, 4096, "cpu", gen)
        sampler.sample(None, stage)
        max_speed = float(cfg["stages"][stage]["speed_max_mps"])
        observed = []
        for _ in range(1500):  # 30 s at 50 Hz, crosses several 4 s resamples
            lin, yaw = sampler.step(0.02)
            speed = torch.linalg.norm(lin, dim=-1)
            assert float(speed.max()) <= max_speed + 1e-5
            assert float(lin.abs().max()) <= max_speed + 1e-5
            assert float(yaw.abs().max()) <= cfg["commands"]["yaw_rate_max_rad_s"] + 1e-5
            observed.append(speed)
        all_speed = torch.cat(observed)
        moving = ~sampler.standing_mask.repeat(len(observed))
        assert bool((all_speed[moving] < 0.5).any())
    # vy is half range: |vy| <= 0.5 * max and |vx| may reach the full max.
    gen = torch.Generator().manual_seed(4)
    sampler = bc.BaseCommandSampler(cfg, 4096, "cpu", gen)
    sampler.sample(None, "full")
    lin, _ = sampler.step(0.5)
    moving = ~sampler.standing_mask
    assert float(lin[moving, 1].abs().max()) <= 0.5 + 1e-5
    assert float(lin[moving, 0].abs().max()) <= 1.0 + 1e-5
    assert float(lin[moving, 0].abs().max()) > 0.5


def test_short_stops_occur_at_about_0_1_hz():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(5)
    n = 2048
    sampler = bc.BaseCommandSampler(cfg, n, "cpu", gen)
    sampler.sample(None, "full")
    moving = ~sampler.standing_mask
    n_moving = int(moving.sum())
    dt = 0.02
    steps = 3000  # 60 s
    prev_zero = torch.zeros(n, dtype=torch.bool)
    onsets = 0
    for _ in range(steps):
        lin, _ = sampler.step(dt)
        zero = (lin.abs().sum(dim=-1) == 0.0) & moving
        onsets += int((zero & ~prev_zero).sum())
        prev_zero = zero
    rate = onsets / (n_moving * steps * dt)
    assert 0.075 <= rate <= 0.125, f"stop onset rate {rate:.4f} Hz"
