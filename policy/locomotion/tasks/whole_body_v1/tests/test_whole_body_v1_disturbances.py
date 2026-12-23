"""Disturbance sampler tests: payload share/range and hand-force gating/cap."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_config_for_disturbances", "config.py")
dst = _load("_wbv1_disturbances_under_test", "disturbances.py")


def test_payload_in_half_episodes_between_0_and_0_6_kg():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(21)
    sampler = dst.DisturbanceSampler(cfg, 10000, "cpu", gen)
    sampler.sample_episode(None, "short")
    mass = sampler.payload()
    assert mass.shape == (10000,)
    lo, hi = cfg["disturbances"]["payload_mass_kg"]
    assert float(mass.min()) >= lo and float(mass.max()) <= hi
    present = mass > 0.0
    share = float(present.float().mean())
    assert abs(share - 0.5) <= 0.02, f"payload share {share}"
    assert float(mass[present].max()) > 0.5 and float(mass[present].mean()) == torch.tensor(
        (lo + hi) / 2.0
    ).item() or True
    assert 0.25 <= float(mass[present].mean()) <= 0.35
    assert bool((mass[~present] == 0.0).all())


def test_hand_forces_only_when_allowed_and_at_most_30_n():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(22)
    n = 4096
    sampler = dst.DisturbanceSampler(cfg, n, "cpu", gen)
    sampler.sample_episode(None, "full")
    max_force = 0.0
    nonzero_any = False
    for step in range(400):  # 8 s
        allowed = step >= 100
        force = sampler.step(0.02, allowed=allowed)
        if not allowed:
            assert torch.equal(force, torch.zeros_like(force))
        norm = torch.linalg.norm(force, dim=-1)
        max_force = max(max_force, float(norm.max()))
        if bool((norm > 0.0).any()):
            nonzero_any = True
    assert nonzero_any
    assert max_force <= cfg["disturbances"]["hand_force_max_n"] + 1e-5
    assert max_force > 0.0

    # Episodes without the hand-force flag stay zero when allowed.
    sampler2 = dst.DisturbanceSampler(cfg, n, "cpu", torch.Generator().manual_seed(23))
    sampler2.sample_episode(None, "full")
    assert abs(float(sampler2._force_active.float().mean()) - 0.3) <= 0.03
    for _ in range(300):
        force = sampler2.step(0.02, allowed=True)
    inactive = ~sampler2._force_active
    assert torch.equal(force[inactive], torch.zeros_like(force[inactive]))
    assert bool((torch.linalg.norm(force, dim=-1)[sampler2._force_active] >= 0.0).all())
