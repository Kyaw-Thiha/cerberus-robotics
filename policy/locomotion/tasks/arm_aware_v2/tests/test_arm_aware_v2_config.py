"""Checks for the committed arm_aware_v2.yaml config (pure yaml, no sim)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "arm_aware_v2.yaml"
ALLOWED_SOURCES = {"QuadArm-VLA App. D", "HIT", "ours"}


def _load():
    return yaml.safe_load(CONFIG_PATH.read_text())


def _leaf_paths(node, prefix=""):
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "sources":
                continue
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict) and v:
                out.extend(_leaf_paths(v, key))
            else:
                out.append(key)
    return out


def test_common_hyperparameters_present():
    d = _load()
    t = d["training"]
    assert t["num_envs"] == 4096
    assert t["num_steps_per_env"] == 24
    assert t["max_updates"] == 3000
    assert t["lr_initial"] == 3.0e-4
    assert t["lr_final"] == 1.0e-6
    assert t["history_length"] == 5
    assert t["actor_hidden_dims"] == [512, 256, 128]
    assert t["critic_hidden_dims"] == [512, 256, 128]
    assert t["activation"] == "elu"
    assert d["observation"]["history_length"] == 5
    assert d["observation"]["total_dim"] == 252 * 5
    assert d["box_b_cap_hours"] == 6.0
    assert d["measure_throughput_minutes"] == 5


def test_hit_constants_and_schedule_arithmetic():
    d = _load()
    assert d["hit"]["rho_critical"] == 0.10
    assert d["hit"]["rho_soft"] == 0.20
    assert d["hit"]["kappa"] == 0.3
    assert d["hit"]["lambda"] == 0.15
    # INFERRED TUNING (round-4 SHOULD-FIX 3): HIT kappa/lambda unchanged; weight scaled so max
    # per-step penalty = ~5% of max per-step JEPLO tracking reward (tracking weights 2.0 + 1.0).
    frac = d["rewards"]["manipulability_penalty_target_fraction"]
    assert frac == 0.05
    jeple_tracking_weight_sum = 2.0 + 1.0
    expected_weight = frac * jeple_tracking_weight_sum / (d["hit"]["kappa"] * d["hit"]["lambda"])
    assert d["rewards"]["manipulability_penalty_weight"] == pytest.approx(expected_weight, rel=1e-12)
    step_dt = 0.02  # JEPLO sim dt 1/200 x decimation 4
    max_penalty_per_step = d["rewards"]["manipulability_penalty_weight"] * d["hit"]["kappa"] * d["hit"]["lambda"] * step_dt
    max_tracking_per_step = jeple_tracking_weight_sum * step_dt
    assert max_penalty_per_step == pytest.approx(0.05 * max_tracking_per_step, rel=1e-12)
    assert d["base_tilt_tolerance"]["enabled"] is False
    assert d["schedule_arithmetic"]["env_steps_total"] == 3000 * 24 * 4096 == 294_912_000


def test_every_leaf_key_is_source_marked():
    d = _load()
    leaves = set(_leaf_paths(d))
    sources = d["sources"]
    assert leaves == set(sources), f"missing={sorted(leaves - set(sources))}, extra={sorted(set(sources) - leaves)}"
    bad = {k: v for k, v in sources.items() if v not in ALLOWED_SOURCES}
    assert not bad, f"source values outside {ALLOWED_SOURCES}: {bad}"
