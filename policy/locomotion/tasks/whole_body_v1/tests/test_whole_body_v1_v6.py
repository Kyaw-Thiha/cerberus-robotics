"""joint_body_v6 / separate_body_v3: flat narrow+slow practice, config diffs, ledger and parity (CPU)."""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import sys
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from policy.locomotion.tasks.whole_body_v1 import base_commands, config, rewards

_ROOT = Path(__file__).resolve().parents[1]
_REPO = Path(__file__).resolve().parents[5]
_STEPS_PER_UPDATE = 24
def _s26_runs() -> Path:
    raw = os.environ.get("CERBERUS_S26_RUNS")
    if not raw:
        pytest.skip("CERBERUS_S26_RUNS is not set to the S26 runs directory")
    return Path(raw)


def _leaf_diff(left, right, prefix=""):
    """Paths where two merged configs differ."""
    out = set()
    if isinstance(left, dict) and isinstance(right, dict):
        for key in set(left) | set(right):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left or key not in right:
                out.add(path)
            else:
                out |= _leaf_diff(left[key], right[key], path)
    elif left != right:
        out.add(prefix)
    return out


def _diff_paths(left, right):
    """Top-level section paths (dotted) where two configs differ, collapsing whole dicts."""
    out = set()
    for key in set(left) | set(right):
        if key not in left or key not in right or left[key] != right[key]:
            out.add(str(key))
    return out


def test_v6_extends_v5_with_narrow_flat_walking_and_slow_practice_only():
    v5 = config.load_config("joint_body_v5")
    v6 = config.load_config("joint_body_v6")
    assert v6["name"] == "joint_body_v6"
    assert v5["rewards"]["track_lin_vel_xy_narrow"] == {"amplitude": 1.2, "width_mps": 0.25}
    assert v6["rewards"]["track_lin_vel_xy_narrow"] == {
        "amplitude": 1.2,
        "width_mps": 0.25,
        "flat_walking": True,
        "flat_walking_amplitude": 4.0,
    }
    assert "slow_practice" not in v5["commands"]
    assert v6["commands"]["slow_practice"] == {
        "share": 0.30,
        "speed_mps": [0.05, 0.30],
        "straight_share": 0.50,
    }
    # Only the two allowed sections and the name differ.
    reduced = copy.deepcopy(v6)
    reduced["name"] = v5["name"]
    reduced["commands"].pop("slow_practice")
    reduced["rewards"]["track_lin_vel_xy_narrow"].pop("flat_walking")
    reduced["rewards"]["track_lin_vel_xy_narrow"].pop("flat_walking_amplitude")
    assert reduced == v5
    # Top-level sections outside the two allowed ones are untouched.
    assert _diff_paths({k: v for k, v in v5.items() if k != "name"}, {k: v for k, v in v6.items() if k != "name"}) == {
        "commands",
        "rewards",
    }


def test_separate_body_v3_equals_v2_overrides_on_top_of_v6():
    v2 = config.load_config("separate_body_v2")
    v3 = config.load_config("separate_body_v3")
    v6 = config.load_config("joint_body_v6")
    v5 = config.load_config("joint_body_v5")
    assert v3["name"] == "separate_body_v3"
    # v3 differs from v2 only by the v6 additions and the name.
    reduced = copy.deepcopy(v3)
    reduced["name"] = v2["name"]
    reduced["commands"].pop("slow_practice")
    reduced["rewards"]["track_lin_vel_xy_narrow"].pop("flat_walking")
    reduced["rewards"]["track_lin_vel_xy_narrow"].pop("flat_walking_amplitude")
    assert _leaf_diff(reduced, v2) == set()
    # The v3 switches/body_commands/table overrides are exactly v2's.
    assert v3["switches"] == v2["switches"]
    assert v3["body_commands"] == v2["body_commands"]
    assert v3["rewards"]["body_commands"] == v2["rewards"]["body_commands"]
    assert v3["rewards"]["body_height_tracking"] == v2["rewards"]["body_height_tracking"]
    for key in v2["rewards"]["tables"]["jeplo_plus_hand"]:
        assert v3["rewards"]["tables"]["jeplo_plus_hand"][key] == v2["rewards"]["tables"]["jeplo_plus_hand"][key]
    # v3 inherits v6's slow practice and flat narrow amplitude.
    assert v3["commands"]["slow_practice"] == v6["commands"]["slow_practice"]
    assert v3["rewards"]["track_lin_vel_xy_narrow"]["flat_walking"] is True
    assert v3["rewards"]["track_lin_vel_xy_narrow"]["flat_walking_amplitude"] == 4.0
    assert v6["stages"]["long_start"] == v5["stages"]["long_start"] == "full"


def test_v6_config_validation_rejects_bad_switches():
    v6 = config.load_config("joint_body_v6")
    bad = copy.deepcopy(v6)
    bad["rewards"]["track_lin_vel_xy_narrow"]["flat_walking"] = 1
    with pytest.raises(ValueError, match="boolean"):
        config.validate_config(bad)
    bad = copy.deepcopy(v6)
    bad["rewards"]["track_lin_vel_xy_narrow"]["flat_walking_amplitude"] = 0.0
    with pytest.raises(ValueError, match="flat_walking_amplitude"):
        config.validate_config(bad)
    bad = copy.deepcopy(v6)
    bad["commands"]["slow_practice"]["share"] = 1.5
    with pytest.raises(ValueError, match="slow_practice.share"):
        config.validate_config(bad)
    bad = copy.deepcopy(v6)
    bad["commands"]["slow_practice"]["speed_mps"] = [0.3, 0.05]
    with pytest.raises(ValueError, match="speed_mps"):
        config.validate_config(bad)
    bad = copy.deepcopy(v6)
    bad["commands"]["slow_practice"]["extra"] = 1
    with pytest.raises(ValueError, match="unknown config key"):
        config.validate_config(bad)


def _load_train_module():
    name = "_wbv6_train_whole_body"
    if name in sys.modules:
        return sys.modules[name]
    path = _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py"
    mod_spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[name] = module
    mod_spec.loader.exec_module(module)
    return module


def test_plugin_training_configs_match_v5_and_separate_v2_chains():
    train_mod = _load_train_module()
    t5 = train_mod.load_training_config("joint_body_v5")
    t6 = train_mod.load_training_config("joint_body_v6")
    assert t6["meta"]["name"] == "whole_body_joint_body_v6"
    assert t6["task_config"] == "joint_body_v6"
    t6_cmp = copy.deepcopy(t6)
    t6_cmp["meta"]["name"] = t5["meta"]["name"]
    t6_cmp["task_config"] = t5["task_config"]
    assert t6_cmp == t5
    s2 = train_mod.load_training_config("separate_body_v2")
    s3 = train_mod.load_training_config("separate_body_v3")
    assert s3["meta"]["name"] == "whole_body_separate_body_v3"
    assert s3["task_config"] == "separate_body_v3"
    s3_cmp = copy.deepcopy(s3)
    s3_cmp["meta"]["name"] = s2["meta"]["name"]
    s3_cmp["task_config"] = s2["task_config"]
    assert s3_cmp == s2
    # Cards point at the new task configs and new checkpoint locations.
    for card_name, task, backend in (
        ("go2_arx5_joint_body_v6", "joint_body_v6", "JointBodyV1"),
        ("go2_arx5_separate_body_practice_v2", "separate_body_v3", "SeparateBody"),
    ):
        card = yaml.safe_load((_REPO / "policy/locomotion/bodies/cards" / f"{card_name}.yaml").read_text())
        assert card["name"] == card_name
        assert card["task_config"] == task
        assert card["backend"].endswith(backend)
        assert card["checkpoint_path"].startswith("s27/checkpoints/")
        assert card["checkpoint_available"] is False


def test_resume_checkpoints_are_full_stage_with_gravity_ramp_complete():
    runs = _s26_runs()
    expected = {
        runs / "J2/train/model_8977.pt": 100,
        runs / "J2b/train/model_1000.pt": 100,
    }
    missing = [str(p) for p in expected if not p.is_file()]
    if missing:
        pytest.skip(f"S26 checkpoint file(s) missing: {missing}")
    for path, ramp_updates in expected.items():
        loaded = torch.load(str(path), map_location="cpu", weights_only=False)
        assert loaded.get("run_stage") == "long"
        clock_state = (loaded.get("curriculum_state") or {}).get("stage_clock") or {}
        assert clock_state.get("stage") == "full", path
        env_state = (loaded.get("curriculum_state") or {}).get("env") or {}
        steps = int(env_state.get("arm_gravity_train_steps", 0))
        assert steps >= ramp_updates * _STEPS_PER_UPDATE, (path, steps)
    # v6/v3 configs start a fresh clock in the full stage, so --fresh-clock keeps the full curriculum.
    from policy.locomotion.tasks.whole_body_v1.stages import long_start

    for name in ("joint_body_v6", "separate_body_v3"):
        assert long_start(config.load_config(name)) == "full"


def test_narrow_flat_walking_only_for_nonzero_linear_walking_command():
    n = 6
    cfg5 = config.load_config("joint_body_v5")
    cfg6 = config.load_config("joint_body_v6")
    cfg5["targets"]["pool_npz"] = "x.npz"
    cfg5["targets"]["look_pose_file"] = "x.yaml"
    cfg6["targets"]["pool_npz"] = "x.npz"
    cfg6["targets"]["look_pose_file"] = "x.yaml"
    inputs = _inputs(n)
    # rows: flat walk, flat standing (walking episode but still), flat turn-only, flat short stop,
    # hard walk, hard turn-only.
    inputs["standing"] = torch.tensor([False, True, False, False, False, False])
    inputs["hard_ground"] = torch.tensor([False, False, False, False, True, True])
    inputs["command_xy"] = torch.tensor(
        [[0.2, 0.0], [0.2, 0.0], [0.0, 0.0], [0.0, 0.0], [0.2, 0.0], [0.0, 0.0]]
    )
    inputs["base_lin_vel_xy"] = torch.tensor(
        [[0.2, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.2, 0.0], [0.0, 0.0]]
    )
    jeplo = _jeplo(n)
    r5 = rewards.compute_reward_rates("jeplo_plus_hand", inputs, cfg5, jeplo_rates=jeplo)
    r6 = rewards.compute_reward_rates("jeplo_plus_hand", inputs, cfg6, jeplo_rates=jeplo)
    exponent = torch.exp(-torch.sum(torch.square(inputs["command_xy"] - inputs["base_lin_vel_xy"]), -1) / 0.25**2)
    narrow6 = r6["track_lin_vel_xy_narrow"]
    assert torch.equal(narrow6[0:1], 4.0 * exponent[0:1])
    assert torch.equal(narrow6[2:4], torch.zeros(2))
    assert torch.equal(narrow6[4:5], 1.2 * exponent[4:5])
    # Hard-ground rows keep v5's unconditional narrow rule.
    assert torch.equal(narrow6[5:6], 1.2 * exponent[5:6])
    # v5 had narrow only on hard ground.
    assert torch.equal(r5["track_lin_vel_xy_narrow"][:4], torch.zeros(4))
    assert torch.equal(r5["track_lin_vel_xy_narrow"][4:], 1.2 * exponent[4:])


def test_hard_ground_and_standing_robots_get_exact_v5_reward_bitwise():
    n = 8
    cfg5 = config.load_config("joint_body_v5")
    cfg6 = config.load_config("joint_body_v6")
    for cfg in (cfg5, cfg6):
        cfg["targets"]["pool_npz"] = "x.npz"
        cfg["targets"]["look_pose_file"] = "x.yaml"
    inputs = _inputs(n)
    inputs["standing"] = torch.tensor([False, False, False, False, True, True, True, True])
    inputs["hard_ground"] = torch.tensor([True, True, True, True, False, False, False, False])
    inputs["command_xy"] = torch.tensor(
        [[0.3, 0.0], [0.0, 0.0], [0.3, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    )
    inputs["base_lin_vel_xy"] = torch.tensor(
        [[0.3, 0.0], [0.0, 0.0], [0.25, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    )
    jeplo = _jeplo(n)
    r5 = rewards.compute_reward_rates("jeplo_plus_hand", inputs, cfg5, jeplo_rates=jeplo)
    r6 = rewards.compute_reward_rates("jeplo_plus_hand", inputs, cfg6, jeplo_rates=jeplo)
    assert set(r5) == set(r6)
    for name in r5:
        assert torch.equal(r5[name], r6[name]), name
    w5 = rewards.reward_weights(cfg5)
    w6 = rewards.reward_weights(cfg6)
    t5, h5, p5 = rewards.combine_rewards(r5, w5, rewards.TERM_HEAD, 0.02)
    t6, h6, p6 = rewards.combine_rewards(r6, w6, rewards.TERM_HEAD, 0.02)
    assert torch.equal(t5, t6) and torch.equal(h5, h6)
    for name in p5:
        assert torch.equal(p5[name], p6[name]), name


# Stepping costs from S26 training logs: group_reward_log flat means x50 (per second), last 100
# updates of J2 (joint v5) and J2b (separate v2). The flat group is half standing episodes, so the
# ledger charges 2x the logged mean as the walking-only cost (loose upper bound).
_FLAT_LOG_PER_S = {
    "joint": {
        "action_rate_l2": -0.036077,
        "action_smoothness_l2": -0.083931,
        "ang_vel_xy_l2": -0.021783,
        "base_height_l2": -0.021655,
        "feet_regulation": -0.005430,
        "foot_sliding": -0.081847,
        "hip_pos_penalty_l1": -0.016571,
        "joint_acc_l2": -0.046061,
        "joint_pos_limits": -0.000759,
        "joint_pos_penalty_l1": -0.009099,
        "joint_power": -0.001031,
        "joint_torques_l2": -0.052080,
        "level_body": -0.095096,
        "undesired_contacts": -0.013105,
    },
    "separate": {
        "action_rate_l2": -0.033329,
        "action_smoothness_l2": -0.074268,
        "ang_vel_xy_l2": -0.019290,
        "base_height_l2": 0.000000,
        "body_height_tracking": -0.096072,
        "body_roll_pitch_tracking": 1.394725,
        "feet_regulation": -0.005212,
        "foot_sliding": -0.074592,
        "hip_pos_penalty_l1": -0.021831,
        "joint_acc_l2": -0.047838,
        "joint_pos_limits": -0.028527,
        "joint_pos_penalty_l1": -0.012235,
        "joint_power": -0.001004,
        "joint_torques_l2": -0.043067,
        "level_body": 0.000000,
        "undesired_contacts": -0.004413,
    },
}
_LEDGER_MIN = {0.1: 0.05, 0.2: 0.40, 0.3: 0.80}


def _ledger_rows(name: str, cfg: dict) -> list[dict]:
    """Central cost = logged flat mean; upper bound = 2x mean (assumes standing pays no cost)."""
    narrow = cfg["rewards"]["track_lin_vel_xy_narrow"]
    amplitude = float(narrow.get("flat_walking_amplitude", narrow["amplitude"]))
    width = float(narrow["width_mps"])
    flat = _FLAT_LOG_PER_S[name]
    # Positive tracking terms (body_roll_pitch_tracking) are not stepping costs.
    central_cost = sum(-float(value) for value in flat.values() if value < 0.0)
    upper_cost = 2.0 * central_cost
    rows = []
    for speed, target in _LEDGER_MIN.items():
        track_gain = 2.0 * (1.0 - math.exp(-speed * speed / 0.5**2))
        narrow_gain = amplitude * (1.0 - math.exp(-speed * speed / width**2))
        rows.append(
            {
                "speed": speed,
                "track_gain": track_gain,
                "narrow_gain": narrow_gain,
                "central_cost": central_cost,
                "central_delta": track_gain + narrow_gain - central_cost,
                "upper_cost": upper_cost,
                "upper_delta": track_gain + narrow_gain - upper_cost,
                "target": target,
            }
        )
    return rows


@pytest.mark.parametrize("name,cfg_name", [("joint", "joint_body_v6"), ("separate", "separate_body_v3")])
def test_reward_ledger_walking_beats_standing_after_stepping_costs(name, cfg_name, capsys):
    cfg = config.load_config(cfg_name)
    narrow = cfg["rewards"]["track_lin_vel_xy_narrow"]
    assert narrow["flat_walking"] is True
    rows = _ledger_rows(name, cfg)
    # Two estimates: central = logged flat mean (walking pays ~3x standing, half the group stands),
    # upper = 2x mean (assumes standing pays nothing); upper only needs the 0.2 and 0.3 targets.
    print(f"\nreward ledger ({name}, {cfg_name}, flat straight forward, per second)")
    print(
        f"{'speed':>5} {'track':>8} {'narrow':>9} {'central':>8} {'centralD':>9} "
        f"{'upper':>8} {'upperD':>9} {'target':>7}"
    )
    for row in rows:
        print(
            f"{row['speed']:5.2f} {row['track_gain']:8.4f} {row['narrow_gain']:9.4f} "
            f"{row['central_cost']:8.4f} {row['central_delta']:9.4f} "
            f"{row['upper_cost']:8.4f} {row['upper_delta']:9.4f} {row['target']:7.2f}"
        )
        assert row["central_delta"] >= row["target"], row
        if row["speed"] > 0.1:
            assert row["upper_delta"] >= row["target"], row
    # With v5 amplitude 1.2 the central ledger fails, which is why the flat amplitude was raised.
    v5 = config.load_config("joint_body_v5")
    narrow_cfg = v5["rewards"]["track_lin_vel_xy_narrow"]
    v5_failed = False
    for speed, target in _LEDGER_MIN.items():
        gain = 2.0 * (1.0 - math.exp(-speed * speed / 0.5**2)) + float(narrow_cfg["amplitude"]) * (
            1.0 - math.exp(-speed * speed / float(narrow_cfg["width_mps"]) ** 2)
        )
        v5_failed |= gain - rows[0]["central_cost"] < target
    assert v5_failed


def _sampler_cfg(config_name: str, **stage_overrides):
    cfg = config.load_config(config_name)
    cfg["targets"]["pool_npz"] = "x.npz"
    cfg["targets"]["look_pose_file"] = "x.yaml"
    for key, value in stage_overrides.items():
        cfg["stages"]["full"][key] = value
    return cfg


def test_sampler_off_reproduces_old_sequence_for_fixed_seed():
    n = 64
    cfg5 = _sampler_cfg("joint_body_v5")
    sampler = base_commands.BaseCommandSampler(cfg5, n, "cpu", torch.Generator().manual_seed(17))
    sampler.sample(None, "full")
    lin, yaw = sampler.current()
    # Reference old draw order: standing mask, speed, direction, yaw, then the stop interval.
    gen = torch.Generator().manual_seed(17)
    standing = torch.rand((n,), generator=gen) < 0.5
    moving = ~standing
    ids = torch.nonzero(moving, as_tuple=False).squeeze(-1)
    m = ids.numel()
    speed = 1.0 * torch.rand((m,), generator=gen)
    direction = torch.rand((m,), generator=gen) * (2.0 * math.pi)
    ref_lin = torch.stack([speed * torch.cos(direction), 0.5 * speed * torch.sin(direction)], dim=-1)
    ref_yaw = (2.0 * torch.rand((m,), generator=gen) - 1.0) * 1.0
    _stop = torch.rand((m,), generator=gen)
    assert torch.equal(sampler.standing_mask, standing)
    assert torch.equal(lin[ids], ref_lin)
    assert torch.equal(yaw[ids, 0], ref_yaw)
    # v6 with slow_practice removed also takes the identical path.
    cfg6_off = _sampler_cfg("joint_body_v6")
    cfg6_off["commands"].pop("slow_practice")
    sampler6 = base_commands.BaseCommandSampler(cfg6_off, n, "cpu", torch.Generator().manual_seed(17))
    sampler6.sample(None, "full")
    lin6, yaw6 = sampler6.current()
    assert torch.equal(lin6, lin) and torch.equal(yaw6, yaw)


def test_slow_practice_shares_and_speed_band_over_10000_draws():
    n = 10000
    cfg = _sampler_cfg("joint_body_v6", standing_share=0.0, speed_max_mps=1000000.0)
    sampler = base_commands.BaseCommandSampler(cfg, n, "cpu", torch.Generator().manual_seed(3))
    sampler.sample(None, "full")
    lin, yaw = sampler.current()
    speeds = torch.linalg.norm(lin, dim=-1)
    slow_mask = speeds <= 0.30 + 1e-4
    slow_share = float(slow_mask.float().mean())
    lo, hi = 0.30 - 2.575829 * math.sqrt(0.30 * 0.70 / n), 0.30 + 2.575829 * math.sqrt(0.30 * 0.70 / n)
    assert lo <= slow_share <= hi, (slow_share, lo, hi)
    straight_share = float((slow_mask & (yaw[:, 0] == 0.0)).float().mean())
    lo_s, hi_s = 0.15 - 2.575829 * math.sqrt(0.15 * 0.85 / n), 0.15 + 2.575829 * math.sqrt(0.15 * 0.85 / n)
    assert lo_s <= straight_share <= hi_s, (straight_share, lo_s, hi_s)
    # vy_scale shrinks sideways velocity only if compensated; actual slow speed stays in [0.05, 0.30].
    assert float(speeds[slow_mask].min()) >= 0.05 - 1e-4
    assert float(speeds[slow_mask].max()) <= 0.30 + 1e-4
    assert float(speeds.min()) >= 0.05 - 1e-4
    assert bool((yaw[:, 0][slow_mask] == 0.0).any())
    assert bool((yaw[:, 0][slow_mask] != 0.0).any())


def test_slow_practice_applies_at_resampling():
    n = 64
    cfg = _sampler_cfg("joint_body_v6", standing_share=0.0, speed_max_mps=1000000.0)
    cfg["commands"]["slow_practice"]["share"] = 1.0
    cfg["commands"]["stop_rate_hz"] = 0.0
    sampler = base_commands.BaseCommandSampler(cfg, n, "cpu", torch.Generator().manual_seed(9))
    sampler.sample(None, "full")
    lin, _ = sampler.current()
    first = torch.linalg.norm(lin, dim=-1)
    assert float(first.min()) >= 0.05 - 1e-4 and float(first.max()) <= 0.30 + 1e-4
    # resample_interval_s is 4.0; step just past it so every env redraws.
    for _ in range(202):
        lin, _ = sampler.step(0.02)
    after = torch.linalg.norm(lin, dim=-1)
    assert float(after.min()) >= 0.05 - 1e-4 and float(after.max()) <= 0.30 + 1e-4
    assert not torch.equal(first, after)


def _inputs(n: int = 8) -> dict[str, torch.Tensor]:
    standing = torch.zeros(n, dtype=torch.bool)
    return {
        "standing": standing,
        "hard_ground": torch.zeros(n, dtype=torch.bool),
        "target_family": torch.zeros(n, dtype=torch.long),
        "base_height": torch.full((n,), 0.38),
        "base_tilt_rad": torch.full((n,), 0.1),
        "hand_pos_err": torch.linspace(0.02, 0.09, n),
        "hand_rot_err": torch.linspace(0.04, 0.20, n),
        "feet_contact": torch.ones((n, 4), dtype=torch.bool),
        "foot_xy_speed": torch.full((n, 4), 0.1),
        "arm_actions": torch.linspace(-0.2, 0.2, n * 6).reshape(n, 6),
        "arm_prev_actions": torch.zeros((n, 6)),
        "arm_torque": torch.full((n, 6), 2.0),
        "arm_acc": torch.full((n, 6), 3.0),
        "arm_joint_pos": torch.full((n, 6), 2.0),
        "arm_soft_lower": torch.full((n, 6), -1.0),
        "arm_soft_upper": torch.full((n, 6), 1.0),
        "arm_contact_forces": torch.zeros((n, 3)),
        "arm_in_trunk": torch.zeros(n, dtype=torch.bool),
        "command_xy": torch.zeros((n, 2)),
        "base_lin_vel_xy": torch.zeros((n, 2)),
        "command_roll": torch.zeros(n),
        "command_pitch": torch.zeros(n),
        "command_height": torch.full((n,), 0.38),
        "base_roll": torch.full((n,), 0.05),
        "base_pitch": torch.full((n,), 0.03),
    }


def _jeplo(n: int = 8) -> dict[str, torch.Tensor]:
    return {
        name: torch.linspace(0.1, 0.8, n)
        for name in (
            "track_lin_vel_xy_exp",
            "track_ang_vel_z_exp",
            "lin_vel_z_l2",
            "ang_vel_xy_l2",
            "joint_acc_l2",
            "joint_power",
            "joint_torques_l2",
            "base_height_l2",
            "action_rate_l2",
            "action_smoothness_l2",
            "undesired_contacts",
            "joint_pos_limits",
            "feet_regulation",
            "hip_pos_penalty_l1",
            "joint_pos_penalty_l1",
        )
    }


def _install_rl_stubs():
    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = __import__("types").ModuleType("rsl_rl")
        utils = __import__("types").ModuleType("rsl_rl.utils")
        nn = torch.nn
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}.get(
            str(name).lower(), nn.ELU
        )()
        rsl.utils = utils
        sys.modules.update({"rsl_rl": rsl, "rsl_rl.utils": utils})
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = __import__("types").ModuleType("lejepa")
        univ = __import__("types").ModuleType("lejepa.univariate")
        mult = __import__("types").ModuleType("lejepa.multivariate")

        class EppsPulley(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        class SlicingUnivariateTest(torch.nn.Module):
            def __init__(self, univariate_test=None, num_slices=512, **kwargs):
                super().__init__()
                self.univariate_test = univariate_test
                self.num_slices = num_slices
                self.register_buffer("global_step", torch.tensor(0.0))

            def forward(self, x):
                return torch.zeros((), device=x.device)

        univ.EppsPulley = EppsPulley
        mult.SlicingUnivariateTest = SlicingUnivariateTest
        lej.univariate = univ
        lej.multivariate = mult
        sys.modules.update({"lejepa": lej, "lejepa.univariate": univ, "lejepa.multivariate": mult})




def test_v5_and_separate_checkpoints_act_identically_under_old_and_new_cards():
    runs = _s26_runs()
    v5_ckpt = runs / "J2/train/model_8977.pt"
    sep_ckpt = runs / "J2b/train/model_1000.pt"
    missing = [str(p) for p in (v5_ckpt, sep_ckpt) if not p.is_file()]
    if missing:
        pytest.skip(f"S26 checkpoint file(s) missing: {missing}")
    _install_rl_stubs()
    from policy.locomotion.bodies.joint_body import JointBodyV1
    from policy.locomotion.bodies.separate_body import SeparateBody
    from policy.locomotion.jeplo_layout.whole_body_layout import joint_body_layout

    cards = _REPO / "policy/locomotion/bodies/cards"
    layout = joint_body_layout(history_length=10)
    gen = torch.Generator().manual_seed(7)
    obs = {
        "policy": torch.randn((2, layout.total_obs_dim), generator=gen, dtype=torch.float32),
        "depth": torch.zeros((2, 2, 25, 60), dtype=torch.float32),
    }
    command = torch.zeros((2, 10), dtype=torch.float32)
    command[:, 7:9] = torch.tensor([[0.2, 0.0], [0.1, 0.0]])

    old_joint = JointBodyV1(card_path=str(cards / "go2_arx5_joint_body_v5.yaml"), checkpoint=str(v5_ckpt), device="cpu")
    new_joint = JointBodyV1(card_path=str(cards / "go2_arx5_joint_body_v6.yaml"), checkpoint=str(v5_ckpt), device="cpu")
    old_joint._ensure_loaded()
    new_joint._ensure_loaded()
    assert old_joint.arm_gravity_compensation is True and new_joint.arm_gravity_compensation is True
    old_joint.reset()
    new_joint.reset()
    with torch.no_grad():
        targets_old = old_joint.act(obs, command)
        targets_new = new_joint.act(obs, command)
    assert targets_old.shape == targets_new.shape == (2, 18)
    assert torch.equal(targets_old, targets_new)

    old_sep = SeparateBody(
        card_path=str(cards / "go2_arx5_separate_body_practice.yaml"), checkpoint=str(sep_ckpt), device="cpu"
    )
    new_sep = SeparateBody(
        card_path=str(cards / "go2_arx5_separate_body_practice_v2.yaml"), checkpoint=str(sep_ckpt), device="cpu"
    )
    old_sep._ensure_loaded()
    new_sep._ensure_loaded()
    old_sep.reset()
    new_sep.reset()
    with torch.no_grad():
        sep_old = old_sep.act(obs, command)
        sep_new = new_sep.act(obs, command)
    assert sep_old.shape == sep_new.shape == (2, 18)
    assert torch.equal(sep_old, sep_new)
    assert torch.equal(old_sep.body_command, new_sep.body_command)
