"""V2 recipe tests: config overlays, split hand rewards, level body, target pool and stages."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = _load("_wbv1_v2_config", "config.py")
rw = _load("_wbv1_v2_rewards", "rewards.py")
ht = _load("_wbv1_v2_hand_targets", "hand_targets.py")
bc = _load("_wbv1_v2_base_commands", "base_commands.py")
stages = _load("_wbv1_v2_stages", "stages.py")
rt = _load("_wbv1_v2_reachable_targets", "reachable_targets.py")

_V1_HASH = "244a509f9bd6"
_DEBUG_HASH = "46726c8ad989"
_POOL_PATH = _REPO / "outputs" / "whole_body_v2" / "target_pool.npz"


def _make_fk():
    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.stack(
            [0.55 + 0.05 * torch.sin(q[:, 0]), 0.08 * torch.sin(q[:, 1]), 0.08 * torch.sin(q[:, 2])], dim=-1
        )
        if q.shape[1] >= 5:
            quat = ht.quat_from_euler_xyz(0.1 * torch.sin(q[:, 3]), 0.1 * torch.sin(q[:, 4]), 0.1 * torch.sin(q[:, 5]))
        else:
            quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=q.device).expand(q.shape[0], 4).clone()
        return pos, quat

    return fk


# --------------------------------------------------------------------------- config overlays


def test_v1_and_debug_config_hash_frozen():
    assert config.config_hash(config.load_config("joint_body_v1")) == _V1_HASH
    assert config.config_hash(config.load_config("joint_body_debug")) == _DEBUG_HASH
    v1 = config.load_config("joint_body_v1")
    for key in ("hand_position_tracking", "hand_angle_tracking", "level_body"):
        assert key not in v1["rewards"]
    assert "pool_npz" not in v1["targets"]
    assert "joint1_limit_deg" not in v1["targets"]["reachable"]
    assert "long_start" not in v1["stages"]


def test_v2_overlays_deep_merge_and_validate():
    v1 = config.load_config("joint_body_v1")
    v2 = config.load_config("joint_body_v2")
    assert "extends" not in v2
    assert v2["name"] == "joint_body_v2"
    assert config.config_hash(v2) != _V1_HASH
    assert v2["targets"]["pool_npz"] == "outputs/whole_body_v2/target_pool.npz"
    assert v2["targets"]["reachable"]["joint1_limit_deg"] == 77.0
    assert v2["targets"]["reachable"]["position_radius_m"] == v1["targets"]["reachable"]["position_radius_m"]
    assert v2["stages"]["long_start"] == "full"
    assert v2["stages"]["full_disturbance_start_fraction"] == 0.0
    assert v2["stages"]["full"]["standing_families"] == {"reachable": 0.45, "low": 0.40, "high": 0.15}
    assert v2["stages"]["full"]["moving_families"] == v1["stages"]["full"]["moving_families"]
    assert v2["stages"]["full"]["pushes"] is True and v2["stages"]["full"]["hand_forces"] is True
    table = v2["rewards"]["tables"]["jeplo_plus_hand"]
    assert table["hand_pose_tracking"] == 0.0
    assert table["hand_position_tracking"] == 1.0 and table["hand_angle_tracking"] == 1.0
    assert table["level_body"] == -2.5
    hp = v2["rewards"]["hand_position_tracking"]
    ha = v2["rewards"]["hand_angle_tracking"]
    assert (hp["wide_amplitude"], hp["wide_scale_m"], hp["narrow_amplitude"], hp["narrow_scale_m"]) == (
        1.4, 0.20, 0.2, 0.03,
    )
    assert (ha["wide_amplitude"], ha["wide_scale_rad"], ha["narrow_amplitude"], ha["narrow_scale_rad"]) == (
        2.2, 1.0, 0.8, 0.25,
    )
    assert v2["rewards"]["level_body"]["off_when_standing_families"] == ["low", "high"]
    # inherited sections stay from v1
    assert v2["robot"] == v1["robot"] and v2["commands"] == v1["commands"]

    angle = config.load_config("joint_body_v2_angle")
    assert angle["name"] == "joint_body_v2_angle"
    assert angle["rewards"]["hand_angle_tracking"]["wide_amplitude"] == 4.4
    assert angle["rewards"]["hand_angle_tracking"]["narrow_amplitude"] == 1.6
    assert angle["rewards"]["hand_angle_tracking"]["wide_scale_rad"] == 1.0
    steady = config.load_config("joint_body_v2_steady")
    assert steady["name"] == "joint_body_v2_steady"
    assert steady["rewards"]["hand_angle_tracking"]["wide_amplitude"] == 1.1
    assert steady["rewards"]["hand_angle_tracking"]["narrow_amplitude"] == 0.4
    assert steady["rewards"]["tables"]["jeplo_plus_hand"]["level_body"] == -1.25


def test_overlay_unknown_key_rejected_and_extends_removed(tmp_path):
    overlay = tmp_path / "bad_overlay.yaml"
    text = _ROOT.joinpath("configs", "joint_body_v2.yaml").read_text(encoding="utf-8")
    overlay.write_text(text.replace("long_start: full", "long_start: full\n  bogus_key: 1"), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config key"):
        config.load_config(overlay)
    good = tmp_path / "good_overlay.yaml"
    good.write_text("extends: joint_body_v1\nname: only_name\n", encoding="utf-8")
    merged = config.load_config(good)
    assert "extends" not in merged and merged["name"] == "only_name"
    assert config.config_hash(merged) != _V1_HASH
    with pytest.raises(FileNotFoundError):
        config.load_config("no_such_config_xyz")
    with pytest.raises(ValueError):
        config.load_config("robot_facts_go2_arx5")
    assert config.deep_merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}


# --------------------------------------------------------------------------- rewards


def _reference_inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(20261223)
    n = 10

    def r(*shape):
        return torch.randn(*shape)

    return {
        "standing": torch.tensor([True, False, True, False, True, False, True, False, True, False]),
        "base_height": 0.38 + 0.1 * r(n),
        "base_tilt_rad": torch.rand(n) * 0.6,
        "hand_pos_err": torch.rand(n) * 0.4,
        "hand_rot_err": torch.rand(n) * 1.2,
        "feet_contact": torch.rand(n, 4) > 0.5,
        "foot_xy_speed": torch.rand(n, 4) * 0.5,
        "arm_actions": r(n, 6) * 0.5,
        "arm_prev_actions": r(n, 6) * 0.5,
        "arm_torque": r(n, 6),
        "arm_acc": r(n, 6),
        "arm_joint_pos": r(n, 6) * 0.5,
        "arm_soft_lower": torch.full((n, 6), -1.0),
        "arm_soft_upper": torch.full((n, 6), 1.0),
        "arm_contact_forces": torch.rand(n, 3) * 3.0,
        "command_xy": r(n, 2) * 0.3,
        "base_lin_vel_xy": r(n, 2) * 0.3,
        "command_yaw_rate": r(n) * 0.3,
        "base_yaw_rate": r(n) * 0.3,
        "last_air_time": torch.rand(n, 4) * 0.6,
        "first_contact": torch.rand(n, 4) > 0.5,
        "gait_phase": torch.rand(n),
        "foot_contact_force": torch.rand(n, 4) * 20.0,
        "foot_height": torch.rand(n, 4) * 0.15,
        "base_roll": r(n) * 0.3,
        "base_pitch": r(n) * 0.3,
        "base_roll_rate": r(n) * 0.2,
        "base_pitch_rate": r(n) * 0.2,
        "base_lin_vel_z": r(n) * 0.3,
        "leg_joint_pos": r(n, 12) * 0.2,
        "leg_default_pos": torch.zeros(n, 12),
        "leg_soft_lower": torch.full((n, 12), -1.0),
        "leg_soft_upper": torch.full((n, 12), 1.0),
        "leg_actions": r(n, 12) * 0.3,
        "leg_prev_actions": r(n, 12) * 0.3,
        "leg_torque": r(n, 12),
        "leg_acc": r(n, 12),
        "rear_hip_torque": r(n, 2),
        "undesired_contact_forces": torch.rand(n, 4) * 8.0,
    }


_REFERENCE_ADDED = {
    "hand_pose_tracking": [0.13823751, 0.58227408, 0.35283855, 0.27099365, 0.21707273, 0.24342307, 0.52608609, 0.33477277, 0.42569906, 0.61185837],
    "feet_on_ground": [0.0] * 10,
    "base_tilt_tolerance": [1.0, 0.0, 0.94601202, 0.0, 0.30608472, 0.0, 1.0, 0.0, 1.0, 0.0],
    "arm_action_rate": [2.04543638, 3.27079511, 0.98093063, 6.0541935, 1.53984332, 1.70481932, 7.19065475, 1.58563328, 2.25529218, 5.11393166],
    "arm_torque": [11.19096088, 4.1025219, 5.7593112, 3.71093059, 3.04793334, 4.39872503, 9.38879776, 11.81442642, 3.47136474, 3.0303688],
    "arm_acc": [5.44590807, 3.2028861, 7.40211773, 9.02353001, 4.79790831, 12.98329735, 9.08909225, 7.79321814, 3.16032457, 4.10054493],
    "arm_joint_limits": [0.22864819, 0.0, 0.0, 0.0, 0.43587494, 0.0, 0.0, 0.2080127, 0.05071127, 0.0],
    "arm_contact": [1.0] * 10,
    "foot_sliding": [0.49394223, 0.55951178, 0.0, 0.3287923, 0.53338695, 0.37021792, 0.46609995, 0.50813729, 0.30259886, 0.0],
}
_REFERENCE_TOTAL = [-0.21336895, -0.21832599, -0.16271986, -0.19131082, -0.21623327, -0.2105941, -0.19906592, -0.21744485, -0.15651262, -0.15389462]
_REFERENCE_HEADS = [
    [0.00735204, -0.22072101], [-0.03634202, -0.18198396], [0.02479514, -0.18751501],
    [0.00757505, -0.19888587], [0.02116648, -0.23739976], [-0.01755675, -0.19303736],
    [-0.00850863, -0.1905573], [-0.00737779, -0.21006706], [0.03517435, -0.19168697],
    [0.02984445, -0.18373907],
]
_REFERENCE_PAPER_TOTAL = [-0.16032921, -0.40024129, -0.16950089, -0.22990285, -0.04402515, -0.57850391, -0.38437721, -0.19372916, -0.36815989, -0.43218905]


def test_v1_reward_values_match_stored_reference_numbers():
    cfg = config.load_config("joint_body_v1")
    inputs = _reference_inputs()
    added = rw.added_reward_rates(inputs, cfg)
    assert set(added) == set(_REFERENCE_ADDED)
    for name, expected in _REFERENCE_ADDED.items():
        torch.testing.assert_close(added[name], torch.tensor(expected), atol=1e-7, rtol=0.0)
    jeplo = {
        name: torch.rand(10) for name in rw.reward_weights(cfg) if name not in added
    }
    rates = rw.compute_reward_rates("jeplo_plus_hand", inputs, cfg, jeplo_rates=jeplo)
    total, heads, _ = rw.combine_rewards(rates, rw.reward_weights(cfg), rw.TERM_HEAD, cfg["rewards"]["step_dt"])
    torch.testing.assert_close(total, torch.tensor(_REFERENCE_TOTAL), atol=1e-7, rtol=0.0)
    torch.testing.assert_close(heads, torch.tensor(_REFERENCE_HEADS), atol=1e-7, rtol=0.0)
    paper_cfg = config.load_config("joint_body_debug")
    paper_rates = rw.paper_reward_rates(inputs, paper_cfg)
    ptotal, _, _ = rw.combine_rewards(
        paper_rates, rw.reward_weights(paper_cfg), rw.TERM_HEAD, paper_cfg["rewards"]["step_dt"]
    )
    torch.testing.assert_close(ptotal, torch.tensor(_REFERENCE_PAPER_TOTAL), atol=1e-7, rtol=0.0)


def _reward_inputs(n: int = 8) -> dict[str, torch.Tensor]:
    inputs = _reference_inputs()
    out = {key: value[:n].clone() if value.ndim and value.shape[0] >= n else value for key, value in inputs.items()}
    if out["leg_joint_pos"].shape[0] < n:
        for key in ("leg_joint_pos", "leg_default_pos", "leg_soft_lower", "leg_soft_upper",
                    "leg_actions", "leg_prev_actions", "leg_torque", "leg_acc"):
            base = torch.zeros(n, 12) if key != "leg_soft_lower" else torch.full((n, 12), -1.0)
            if key == "leg_soft_upper":
                base = torch.full((n, 12), 1.0)
            out[key] = base
        out["rear_hip_torque"] = torch.zeros(n, 2)
        out["undesired_contact_forces"] = torch.zeros(n, 4)
    for key in ("arm_actions", "arm_prev_actions", "arm_torque", "arm_acc", "arm_joint_pos"):
        out[key] = out[key][:n]
    out["arm_soft_lower"] = torch.full((n, 6), -1.0)
    out["arm_soft_upper"] = torch.full((n, 6), 1.0)
    out["arm_contact_forces"] = out["arm_contact_forces"][:n]
    out["target_family"] = torch.zeros(n, dtype=torch.long)
    return out


def test_level_body_off_only_for_standing_low_and_high():
    cfg = config.load_config("joint_body_v2")
    n = 8
    inputs = _reward_inputs(n)
    inputs["base_roll"] = torch.full((n,), 0.3)
    inputs["base_pitch"] = torch.full((n,), 0.4)
    inputs["standing"] = torch.tensor([True, True, True, True, False, False, False, False])
    # reachable=0, low=1, high=2, stowed=3
    inputs["target_family"] = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    rate = rw.added_reward_rates(inputs, cfg)["level_body"]
    expected_value = 0.3**2 + 0.4**2
    expected = torch.tensor(
        [expected_value, 0.0, 0.0, expected_value, expected_value, expected_value, expected_value, expected_value]
    )
    torch.testing.assert_close(rate, expected)
    assert rw.TERM_HEAD["level_body"] == "loco"
    assert "level_body" not in rw.added_reward_rates(_reward_inputs(n), config.load_config("joint_body_v1"))


def test_level_body_follows_sampler_family_after_resample():
    cfg = config.load_config("joint_body_v2")
    torch.manual_seed(3)
    poses_q = 0.3 * torch.randn((16, 6))
    sampler = ht.HandTargetSampler(
        cfg, poses_q, _make_fk(), 3, "cpu", torch.Generator().manual_seed(9), default_arm_q=torch.zeros(6)
    )
    sampler.sample(None, "reachable")
    assert sampler.current_family().tolist() == [0, 0, 0]
    inputs = _reward_inputs(3)
    inputs["base_roll"] = torch.full((3,), 0.3)
    inputs["base_pitch"] = torch.full((3,), 0.4)
    inputs["standing"] = torch.tensor([True, True, True])
    inputs["target_family"] = sampler.current_family()
    torch.testing.assert_close(rw.added_reward_rates(inputs, cfg)["level_body"], torch.full((3,), 0.25))
    # Force the next resample to draw the low family, then check the standing gate switches off.
    sampler._family_probs[:] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    sampler._wait[:] = 0.0
    sampler.step(0.02)
    assert sampler.current_family().tolist() == [1, 1, 1]
    inputs["target_family"] = sampler.current_family()
    inputs["standing"] = torch.tensor([True, False, True])
    torch.testing.assert_close(
        rw.added_reward_rates(inputs, cfg)["level_body"], torch.tensor([0.0, 0.25, 0.0])
    )


def test_hand_angle_reward_is_clearly_steeper_than_v1():
    v2 = config.load_config("joint_body_v2")
    v1 = config.load_config("joint_body_v1")
    inputs = _reward_inputs(3)
    inputs["hand_pos_err"] = torch.zeros(3)
    inputs["hand_rot_err"] = torch.deg2rad(torch.tensor([30.0, 60.0, 90.0]))
    angle = rw.added_reward_rates(inputs, v2)["hand_angle_tracking"]
    assert float(angle[0]) > float(angle[1]) > float(angle[2])
    d30_60 = float(angle[0] - angle[1])
    d60_90 = float(angle[1] - angle[2])
    assert d30_60 > 0.2 and d60_90 > 0.2
    pose = rw.added_reward_rates(inputs, v1)["hand_pose_tracking"]
    assert float(pose[0] - pose[2]) < 0.2
    assert float(angle[0] - angle[2]) > 4.0 * float(pose[0] - pose[2])
    # exact split-term values at the three angles
    expected = torch.stack(
        [2.2 * torch.exp(-inputs["hand_rot_err"] / 1.0), 0.8 * torch.exp(-inputs["hand_rot_err"] / 0.25)], dim=-1
    ).sum(dim=-1)
    torch.testing.assert_close(angle, expected, atol=1e-6, rtol=0.0)


def test_hand_position_and_angle_terms_replace_hand_pose_for_v2():
    cfg = config.load_config("joint_body_v2")
    inputs = _reward_inputs(4)
    inputs["hand_pos_err"] = torch.tensor([0.0, 0.03, 0.20, 0.5])
    inputs["hand_rot_err"] = torch.tensor([0.0, 0.25, 1.0, 2.0])
    added = rw.added_reward_rates(inputs, cfg)
    assert "hand_pose_tracking" not in added
    pos = 1.4 * torch.exp(-inputs["hand_pos_err"] / 0.20) + 0.2 * torch.exp(-inputs["hand_pos_err"] / 0.03)
    ang = 2.2 * torch.exp(-inputs["hand_rot_err"] / 1.0) + 0.8 * torch.exp(-inputs["hand_rot_err"] / 0.25)
    torch.testing.assert_close(added["hand_position_tracking"], pos)
    torch.testing.assert_close(added["hand_angle_tracking"], ang)
    weights = rw.reward_weights(cfg)
    assert weights["hand_position_tracking"] == 1.0 and weights["hand_angle_tracking"] == 1.0
    assert weights["hand_pose_tracking"] == 0.0
    assert rw.TERM_HEAD["hand_position_tracking"] == "hand" and rw.TERM_HEAD["hand_angle_tracking"] == "hand"


# --------------------------------------------------------------------------- targets / pool


def _sampler(cfg, n: int, poses_q: torch.Tensor | None = None, fk=None, seed: int = 17):
    torch.manual_seed(4)
    if poses_q is None:
        poses_q = 0.3 * torch.randn((32, 6))
    if fk is None:
        fk = _make_fk()
    return ht.HandTargetSampler(
        cfg, poses_q, fk, n, "cpu", torch.Generator().manual_seed(seed), default_arm_q=torch.zeros(poses_q.shape[1])
    )


def test_thin_keeps_all_thin_cells_and_caps_crowded_cell():
    cfg = config.load_config("joint_body_v2")
    targets = cfg["targets"]
    nominal = float(cfg["observation"]["nominal_base_height_m"])
    h_lo, h_hi = (float(v) for v in targets["low"]["height_m"])
    r_lo, r_hi = (float(v) for v in targets["radius_m"])
    p_lo, p_hi = (float(v) for v in targets["psi_deg"])
    h = h_lo + 0.5 / 12.0 * (h_hi - h_lo)
    radius = r_lo + 0.5 / 12.0 * (r_hi - r_lo)
    cell_pos, cell_counts = [], []
    for ia in range(10):
        psi = math.radians(p_lo + (ia + 0.5) / 12.0 * (p_hi - p_lo))
        cell_pos.append([radius * math.cos(psi), radius * math.sin(psi), h - nominal])
        cell_counts.append(100 if ia == 0 else 5)
    pos = torch.tensor(
        [cell_pos[cell] for cell, n in enumerate(cell_counts) for _ in range(n)], dtype=torch.float32
    )
    ids = torch.arange(pos.shape[0], dtype=torch.float32)
    quat = torch.stack([ids, torch.zeros_like(ids), torch.zeros_like(ids), torch.ones_like(ids)], dim=-1)
    body = torch.zeros((pos.shape[0], 5))
    arm = torch.zeros((pos.shape[0], 6))
    count = 50
    out_pos, out_quat, out_body, out_arm = rt._thin(pos, quat, body, arm, "low", cfg, count, seed=3)
    assert out_pos.shape[0] == out_quat.shape[0] == out_body.shape[0] == out_arm.shape[0] == count
    selected_ids = out_quat[:, 0].long().tolist()
    start = 0
    quota = math.ceil(count / len(cell_counts))
    per_cell = []
    for cell, n in enumerate(cell_counts):
        cell_ids = set(range(start, start + n))
        chosen = sum(1 for i in selected_ids if i in cell_ids)
        per_cell.append(chosen)
        if cell != 0:
            assert chosen == n, f"thin cell {cell} kept {chosen}/{n}"
        start += n
    assert max(per_cell) <= quota and per_cell[0] == quota
    assert per_cell[0] < cell_counts[0]


def test_pool_file_entries_are_valid_and_rebuild_below_tolerance():
    assert _POOL_PATH.is_file(), f"target pool missing at {_POOL_PATH}"
    cfg = config.load_config("joint_body_v2")
    assert int(cfg["targets"]["pool_npz"].split("/")[-1].split(".")[0] == "target_pool")
    with np.load(_POOL_PATH) as data:
        pool = {key: data[key] for key in data.files}
    assert int(pool["seed"]) == 20261223
    assert str(pool["config_hash"]) == config.config_hash(cfg)
    facts_sha256 = hashlib.sha256((_ROOT / "configs" / "robot_facts_go2_arx5.yaml").read_bytes()).hexdigest()
    assert str(pool["robot_facts_sha256"]) == facts_sha256
    for family in ("low", "high"):
        assert pool[f"{family}_pos"].shape == (16384, 3)
        assert pool[f"{family}_quat"].shape == (16384, 4)
        assert pool[f"{family}_body"].shape == (16384, 5)
        assert pool[f"{family}_arm"].shape == (16384, 6)
        pos = torch.as_tensor(pool[f"{family}_pos"], dtype=torch.float64)
        quat = torch.as_tensor(pool[f"{family}_quat"], dtype=torch.float64)
        torch.testing.assert_close(torch.linalg.norm(quat, dim=-1), torch.ones(16384, dtype=torch.float64))
        assert bool(rt._family_bounds_ok(pos, quat, family, cfg).all())
        assert float(pos[:, 0].min()) >= float(cfg["targets"]["x_min_m"])
    report = rt.validate_pool(pool, cfg, sample=500, seed=5)
    for family in ("low", "high"):
        assert report[family]["n"] == 500
        assert report[family]["max_pos_error_m"] < 1e-3
        assert report[family]["max_angle_error_rad"] < math.radians(0.1)


def test_target_mix_over_10000_draws_and_stage_standing_share():
    cfg = config.load_config("joint_body_v2")
    n = 10000
    sampler = _sampler(cfg, n, seed=21)
    sampler.sample(None, {"reachable": 0.45, "low": 0.40, "high": 0.15})
    counts = torch.bincount(sampler.current_family(), minlength=4).float() / n
    assert abs(float(counts[0]) - 0.45) < 0.025
    assert abs(float(counts[1]) - 0.40) < 0.025
    assert abs(float(counts[2]) - 0.15) < 0.025
    assert float(counts[3]) == 0.0
    sampler2 = _sampler(cfg, n, seed=22)
    sampler2.sample(None, {"reachable": 0.9, "stowed": 0.1})
    counts2 = torch.bincount(sampler2.current_family(), minlength=4).float() / n
    assert abs(float(counts2[0]) - 0.9) < 0.02 and abs(float(counts2[3]) - 0.1) < 0.02

    cmd = bc.BaseCommandSampler(cfg, n, "cpu", generator=torch.Generator().manual_seed(23))
    cmd.sample(None, "full")
    standing_share = float(cmd.standing_mask.float().mean())
    assert abs(standing_share - 0.5) < 0.02


def test_no_target_behind_robot_or_below_x_min_in_100000_draws_each_family():
    cfg = config.load_config("joint_body_v2")
    x_min = float(cfg["targets"]["x_min_m"])
    sampler = _sampler(cfg, 100000, seed=31)
    for family in ("reachable", "low", "high", "stowed"):
        sampler.sample(None, family)
        pos, quat = sampler.current()
        assert float(pos[:, 0].min()) >= x_min, f"{family}: {float(pos[:, 0].min())} < {x_min}"
        assert bool((pos[:, 0] > 0.0).all())
        assert bool(torch.isfinite(pos).all() and torch.isfinite(quat).all())
        torch.testing.assert_close(torch.linalg.norm(quat, dim=-1), torch.ones(100000), atol=1e-4, rtol=0.0)


def test_normal_family_pose_filter_and_x_rejection_when_key_present():
    cfg = config.load_config("joint_body_v2")

    def fk(q):
        pos = torch.stack([q[:, 1], torch.zeros_like(q[:, 1]), torch.zeros_like(q[:, 1])], dim=-1)
        quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(q.shape[0], 4).clone()
        return pos, quat

    poses = torch.tensor(
        [
            [0.0, 0.50, 0.0, 0.0, 0.0, 0.0],
            [2.0, 0.50, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.00, 0.0, 0.0, 0.0, 0.0],
            [1.2, 0.60, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    sampler = _sampler(cfg, 2000, poses_q=poses, fk=fk, seed=5)
    kept = sampler._poses_q[:, 1]
    # x must clear x_min even after the +radius shift; joint1 within 77 degrees
    assert bool((kept - float(cfg["targets"]["reachable"]["position_radius_m"]) > float(cfg["targets"]["x_min_m"])).all())
    assert len(kept) == 2 and torch.allclose(kept, torch.tensor([0.50, 0.60]))
    sampler.sample(None, "reachable")
    pos, _ = sampler.current()
    assert float(pos[:, 0].min()) > float(cfg["targets"]["x_min_m"])

    v1 = config.load_config("joint_body_v1")
    unfiltered = _sampler(v1, 8, poses_q=poses, fk=fk, seed=5)
    assert unfiltered._poses_q.shape[0] == 4 and not unfiltered._reachable_x_filter


def test_family_index_map_comes_from_hand_targets():
    assert rw.FAMILIES == ht.FAMILIES == ("reachable", "low", "high", "stowed")
    assert not hasattr(rw, "TARGET_FAMILIES")
    cfg = config.load_config("joint_body_v2")
    inputs = _reward_inputs(4)
    inputs["base_roll"] = torch.full((4,), 0.4)
    inputs["base_pitch"] = torch.zeros(4)
    inputs["standing"] = torch.ones(4, dtype=torch.bool)
    for name in ("reachable", "low", "high", "stowed"):
        inputs["target_family"] = torch.full((4,), ht.FAMILIES.index(name), dtype=torch.long)
        rate = rw.added_reward_rates(inputs, cfg)["level_body"]
        expected = 0.0 if name in ("low", "high") else 0.16
        torch.testing.assert_close(rate, torch.full((4,), expected))


def test_missing_pool_file_is_an_error_not_a_fallback(tmp_path):
    cfg = copy.deepcopy(config.load_config("joint_body_v2"))
    cfg["targets"]["pool_npz"] = str(tmp_path / "missing_pool.npz")
    with pytest.raises(FileNotFoundError, match="target pool"):
        _sampler(cfg, 4)


# --------------------------------------------------------------------------- stages


def test_v2_stage_mix_and_long_start_and_immediate_disturbances():
    v1 = config.load_config("joint_body_v1")
    v2 = config.load_config("joint_body_v2")
    assert stages.long_start(v1) == "slow"
    assert stages.long_start(v2) == "full"
    spec = stages.stage_spec(v2, "full")
    assert spec["standing_share"] == 0.5
    assert spec["standing_families"] == {"reachable": 0.45, "low": 0.40, "high": 0.15}
    assert spec["moving_families"] == {"reachable": 0.9, "stowed": 0.1}
    assert spec["speed_max_mps"] == 1.0
    assert spec["payload_probability"] == 0.5 and spec["pushes"] is True and spec["hand_forces"] is True
    assert stages.disturbances_allowed(v2, "full", 0.0, 1000.0) is True
    assert stages.disturbances_allowed(v1, "full", 0.0, 1000.0) is False
    clock = stages.StageClock(v2, stage="full", elapsed_total_s=0.0, time_budget_s=1000.0)
    assert clock.disturbances_allowed() is True


def test_pool_coverage_is_reported_against_uniform_draw():
    cfg = config.load_config("joint_body_v2")
    with np.load(_POOL_PATH) as data:
        pool = {key: data[key] for key in data.files}
    for family in ("low", "high"):
        rep = rt.coverage(pool, cfg, family)
        assert rep["pool_cells"] > 0 and rep["uniform_cells"] > 0
        assert rep["total_cells"] == 12**3
