"""V3 recipe tests: ground config, new families, level terms and mixed target mix (CPU)."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_V1_HASH = "244a509f9bd6"
_V2_HASH = "0d821a9a4372"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_v3_config", "config.py")
rw = _load("_wbv1_v3_rewards", "rewards.py")
ht = _load("_wbv1_v3_hand_targets", "hand_targets.py")


def _make_fk():
    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.stack(
            [0.55 + 0.05 * torch.sin(q[:, 0]), 0.08 * torch.sin(q[:, 1]), 0.08 * torch.sin(q[:, 2])],
            dim=-1,
        )
        quat = ht.quat_from_euler_xyz(
            0.1 * torch.sin(q[:, 3]), 0.1 * torch.sin(q[:, 4]), 0.1 * torch.sin(q[:, 5])
        )
        return pos, quat

    return fk


def _write_pool(path: Path) -> None:
    rng = np.random.default_rng(7)
    arrays = {}
    for family in ("low", "high", "floor"):
        n = 64
        pos = rng.uniform([0.3, -0.3, -0.2], [0.7, 0.3, 0.2], size=(n, 3)).astype(np.float32)
        quat = np.zeros((n, 4), dtype=np.float32)
        quat[:, 3] = 1.0
        arrays[f"{family}_pos"] = pos
        arrays[f"{family}_quat"] = quat
    np.savez(path, **arrays)


def _v3_cfg(tmp_path: Path) -> dict:
    cfg = copy.deepcopy(config.load_config("joint_body_v3"))
    pool = tmp_path / "pool.npz"
    _write_pool(pool)
    cfg["targets"]["pool_npz"] = str(pool)
    cfg["targets"]["look_pose_file"] = str(_ROOT / "tests" / "data" / "look_poses_placeholder.yaml")
    config.validate_config(cfg)
    return cfg


def test_v1_v2_hashes_unchanged_and_unknown_ground_keys_rejected():
    assert config.config_hash(config.load_config("joint_body_v1")) == _V1_HASH
    assert config.config_hash(config.load_config("joint_body_v2")) == _V2_HASH
    v1 = config.load_config("joint_body_v1")
    v2 = config.load_config("joint_body_v2")
    assert "ground" not in v1 and "ground" not in v2
    assert "look_pose_file" not in v1["targets"]
    bad = copy.deepcopy(config.load_config("joint_body_v3"))
    bad["ground"]["bogus"] = 1
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)
    bad = copy.deepcopy(config.load_config("joint_body_v3"))
    bad["ground"]["hard_share"] = 1.5
    with pytest.raises(ValueError, match="hard_share"):
        config.validate_config(bad)
    bad = copy.deepcopy(config.load_config("joint_body_v3"))
    bad["targets"]["look_pose_file"] = ""
    with pytest.raises(ValueError, match="look_pose_file"):
        config.validate_config(bad)
    bad = copy.deepcopy(config.load_config("joint_body_v3"))
    bad["targets"]["floor"]["extra"] = 1
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)


def test_v3_contract_values_and_variants():
    v3 = config.load_config("joint_body_v3")
    assert v3["ground"] == {
        "hard_share": 0.5,
        "hard_terrains": [
            "parkour_box",
            "parkour_discrete_obstacles",
            "parkour_discrete_grid",
            "parkour_pyramid_stairs",
            "parkour_inverted_pyramid_stairs",
        ],
        "flat_terrain": "parkour_flat",
        "stowed_jitter_rad": 0.10,
    }
    assert v3["targets"]["pool_npz"] == "outputs/whole_body_v3/target_pool.npz"
    assert v3["targets"]["look_pose_file"] == "policy/manipulation/skills/policy_camera.yaml"
    assert v3["stages"]["full"]["standing_families"] == {
        "reachable": 0.35,
        "low": 0.3333,
        "floor": 0.1667,
        "high": 0.15,
    }
    assert v3["stages"]["full"]["moving_families"] == {"stowed": 0.50, "look": 0.25, "reachable": 0.25}
    assert v3["stages"]["full"]["standing_share"] == 0.5
    assert v3["rewards"]["hand_position_tracking"]["wide_amplitude"] == 2.1
    assert v3["rewards"]["hand_position_tracking"]["narrow_amplitude"] == 0.3
    assert v3["rewards"]["level_body"]["off_when_standing_families"] == ["low", "high", "floor"]
    table = v3["rewards"]["tables"]["jeplo_plus_hand"]
    assert table["level_body"] == -25.0
    assert table["level_roll_hard"] == -2.5
    assert ht.FAMILIES == ("reachable", "low", "high", "stowed", "floor", "look")
    assert rw.TERM_HEAD["level_roll_hard"] == "loco"

    flat70 = config.load_config("joint_body_v3_flat70")
    hard70 = config.load_config("joint_body_v3_hard70")
    level3 = config.load_config("joint_body_v3_level3")
    pos15 = config.load_config("joint_body_v3_pos15")
    assert flat70["ground"]["hard_share"] == 0.30
    assert hard70["ground"]["hard_share"] == 0.70
    assert level3["rewards"]["tables"]["jeplo_plus_hand"]["level_body"] == -75.0
    assert pos15["rewards"]["hand_position_tracking"]["wide_amplitude"] == 3.15
    assert pos15["rewards"]["hand_position_tracking"]["narrow_amplitude"] == 0.45
    for variant in (flat70, hard70, level3, pos15):
        assert variant["targets"]["pool_npz"] == v3["targets"]["pool_npz"]


def test_v3_target_mix_over_10000_draws_and_floor_look_targets(tmp_path):
    cfg = _v3_cfg(tmp_path)
    n = 10000
    sampler = ht.HandTargetSampler(
        cfg, 0.3 * torch.randn((32, 6)), _make_fk(), n, "cpu", torch.Generator().manual_seed(21),
        default_arm_q=torch.zeros(6),
    )
    sampler.sample(None, cfg["stages"]["full"]["standing_families"])
    counts = torch.bincount(sampler.current_family(), minlength=len(ht.FAMILIES)).float() / n
    for name, weight in cfg["stages"]["full"]["standing_families"].items():
        assert abs(float(counts[ht.FAMILIES.index(name)]) - weight) < 0.025, name
    assert float(counts[ht.FAMILIES.index("stowed")]) == 0.0
    assert float(counts[ht.FAMILIES.index("look")]) == 0.0

    sampler.sample(None, cfg["stages"]["full"]["moving_families"])
    counts = torch.bincount(sampler.current_family(), minlength=len(ht.FAMILIES)).float() / n
    for name, weight in cfg["stages"]["full"]["moving_families"].items():
        assert abs(float(counts[ht.FAMILIES.index(name)]) - weight) < 0.025, name
    assert float(counts[ht.FAMILIES.index("floor")]) == 0.0


def test_floor_comes_from_pool_and_look_from_file(tmp_path):
    cfg = _v3_cfg(tmp_path)
    sampler = ht.HandTargetSampler(
        cfg, 0.3 * torch.randn((16, 6)), _make_fk(), 64, "cpu", torch.Generator().manual_seed(3),
        default_arm_q=torch.zeros(6),
    )
    sampler.sample(None, "floor")
    pos, _ = sampler.current()
    with np.load(cfg["targets"]["pool_npz"]) as data:
        floor_pos = torch.as_tensor(data["floor_pos"])
    assert bool((pos[:, None, :] == floor_pos[None, :, :]).all(dim=-1).any(dim=1).all())
    sampler.sample(None, "look")
    pos_look, _ = sampler.current()
    assert bool(torch.isfinite(pos_look).all())
    assert float(pos_look[:, 0].min()) > 0.0


def test_missing_look_pose_file_is_lazy_until_a_look_target_is_drawn(tmp_path):
    cfg = _v3_cfg(tmp_path)
    missing = tmp_path / "missing_look_poses.yaml"
    cfg["targets"]["look_pose_file"] = str(missing)
    sampler = ht.HandTargetSampler(
        cfg, 0.3 * torch.randn((16, 6)), _make_fk(), 64, "cpu", torch.Generator().manual_seed(5),
        default_arm_q=torch.zeros(6),
    )
    # Construction and non-look families (including low and floor) do not need the file.
    sampler.sample(None, "low")
    sampler.sample(None, "floor")
    sampler.sample(None, "reachable")
    with pytest.raises(FileNotFoundError, match="look pose file not found"):
        sampler.sample(None, "look")


def _reward_inputs(n: int = 8) -> dict[str, torch.Tensor]:
    return {
        "standing": torch.tensor([i % 2 == 0 for i in range(n)]),
        "base_height": torch.full((n,), 0.38),
        "base_tilt_rad": torch.full((n,), 0.4),
        "hand_pos_err": torch.full((n,), 0.05),
        "hand_rot_err": torch.full((n,), 0.1),
        "feet_contact": torch.ones((n, 4), dtype=torch.bool),
        "foot_xy_speed": torch.zeros((n, 4)),
        "arm_actions": torch.zeros((n, 6)),
        "arm_prev_actions": torch.zeros((n, 6)),
        "arm_torque": torch.zeros((n, 6)),
        "arm_acc": torch.zeros((n, 6)),
        "arm_joint_pos": torch.zeros((n, 6)),
        "arm_soft_lower": torch.full((n, 6), -1.0),
        "arm_soft_upper": torch.full((n, 6), 1.0),
        "arm_contact_forces": torch.zeros((n, 3)),
        "base_roll": torch.full((n,), 0.3),
        "base_pitch": torch.full((n,), 0.4),
        "target_family": torch.zeros(n, dtype=torch.long),
        "hard_ground": torch.zeros(n, dtype=torch.bool),
        "ground_roll": torch.zeros(n),
    }


def test_level_body_is_ten_times_v2_on_flat_and_zero_for_hard():
    v2 = config.load_config("joint_body_v2")
    v3 = config.load_config("joint_body_v3")
    inputs = _reward_inputs()
    inputs["target_family"] = torch.full((8,), ht.FAMILIES.index("reachable"), dtype=torch.long)
    rate2 = rw.added_reward_rates(inputs, v2)["level_body"]
    rate3 = rw.added_reward_rates(inputs, v3)["level_body"]
    torch.testing.assert_close(rate3, rate2)
    w2 = rw.reward_weights(v2)["level_body"] * v2["rewards"]["step_dt"]
    w3 = rw.reward_weights(v3)["level_body"] * v3["rewards"]["step_dt"]
    torch.testing.assert_close(rate3 * w3, rate2 * w2 * 10.0)
    assert v3["rewards"]["tables"]["jeplo_plus_hand"]["level_body"] == 10.0 * v2["rewards"]["tables"]["jeplo_plus_hand"]["level_body"]

    inputs["hard_ground"] = torch.ones(8, dtype=torch.bool)
    rates = rw.added_reward_rates(inputs, v3)
    assert float(rates["level_body"].abs().max()) == 0.0
    assert "level_roll_hard" in rates
    torch.testing.assert_close(rates["level_roll_hard"], inputs["base_roll"].square(), atol=1e-7, rtol=0.0)


def test_level_roll_hard_roll_only_and_aligned_slope_zero():
    v3 = config.load_config("joint_body_v3")
    inputs = _reward_inputs(4)
    inputs["hard_ground"] = torch.ones(4, dtype=torch.bool)
    inputs["base_roll"] = torch.tensor([0.0, 0.2, 0.2, -0.1])
    inputs["base_pitch"] = torch.tensor([0.6, 0.0, 0.0, 0.3])
    inputs["ground_roll"] = torch.tensor([0.0, 0.2, 0.0, 0.0])
    rate = rw.added_reward_rates(inputs, v3)["level_roll_hard"]
    expected = torch.tensor([0.0, 0.0, 0.04, 0.01])
    torch.testing.assert_close(rate, expected, atol=1e-7, rtol=0.0)
    # Pure pitch on level hard ground has zero roll penalty.
    inputs["base_pitch"] = torch.full((4,), 0.8)
    assert float(rw.added_reward_rates(inputs, v3)["level_roll_hard"][0]) == 0.0
    # Family floor is exempt from level_body while standing.
    v3_inputs = _reward_inputs(2)
    v3_inputs["standing"] = torch.ones(2, dtype=torch.bool)
    v3_inputs["target_family"] = torch.full((2,), ht.FAMILIES.index("floor"), dtype=torch.long)
    assert float(rw.added_reward_rates(v3_inputs, v3)["level_body"].abs().max()) == 0.0
