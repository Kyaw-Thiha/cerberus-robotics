"""Hand target sampler bounds, smoothing and quaternion tests (torch, CPU)."""

from __future__ import annotations

import importlib.util
import math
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


config = _load("_wbv1_config_for_targets", "config.py")
ht = _load("_wbv1_hand_targets_under_test", "hand_targets.py")


def _make_fk():
    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = q.shape[1]
        zero = torch.zeros_like(q[:, 0])
        a = q[:, 0]
        b = q[:, 1] if n > 1 else zero
        c = q[:, 2] if n > 2 else zero
        pos = torch.stack(
            [0.55 + 0.05 * torch.sin(a), 0.08 * torch.sin(b), 0.08 * torch.sin(c)], dim=-1
        )
        if n >= 5:
            q3 = q[:, min(3, n - 1)]
            q4 = q[:, min(4, n - 1)]
            q5 = q[:, min(5, n - 1)]
            quat = ht.quat_from_euler_xyz(0.1 * torch.sin(q3), 0.1 * torch.sin(q4), 0.1 * torch.sin(q5))
        else:
            quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=q.device).expand(q.shape[0], 4).clone()
        return pos, quat

    return fk


def _sampler(cfg, generator, n_poses: int = 32, n_arm: int = 6, default_arm_q=None):
    torch.manual_seed(0)
    poses_q = 0.3 * torch.randn((n_poses, n_arm))
    fk = _make_fk()
    n = 10000
    if default_arm_q is None:
        default_arm_q = torch.zeros(n_arm)
    sampler = ht.HandTargetSampler(
        cfg, poses_q, fk, n, "cpu", generator, default_arm_q=default_arm_q
    )
    return sampler, fk, poses_q


def _angles_deg(quat: torch.Tensor) -> torch.Tensor:
    mat = ht.quat_to_matrix(quat)
    pitch = torch.asin((-mat[..., 2, 0]).clamp(-1.0, 1.0))
    roll = torch.atan2(mat[..., 2, 1], mat[..., 2, 2])
    yaw = torch.atan2(mat[..., 1, 0], mat[..., 0, 0])
    return torch.stack([roll, pitch, yaw], dim=-1) * (180.0 / math.pi)


def _assert_outside_box(pos, cfg):
    t = cfg["targets"]
    margin = float(t["body_box_margin_m"])
    lo = torch.tensor(t["body_box_min_m"]) - margin
    hi = torch.tensor(t["body_box_max_m"]) + margin
    inside = ((pos >= lo) & (pos <= hi)).all(dim=-1)
    assert not bool(inside.any())


def test_10000_samples_per_family_inside_bounds():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(123)
    sampler, fk, _ = _sampler(cfg, gen)
    nominal = cfg["observation"]["nominal_base_height_m"]
    r_lo, r_hi = cfg["targets"]["radius_m"]
    psi_max = cfg["targets"]["psi_deg"][1]

    for family in ("low", "high"):
        sampler.sample(None, family)
        pos, quat = sampler.current()
        assert pos.shape == (10000, 3) and quat.shape == (10000, 4)
        h = pos[:, 2] + nominal
        h_lo, h_hi = cfg["targets"][family]["height_m"]
        assert float(h.min()) >= h_lo - 1e-5 and float(h.max()) <= h_hi + 1e-5
        r = torch.linalg.norm(pos, dim=-1)
        assert float(r.min()) >= r_lo - 1e-4 and float(r.max()) <= r_hi + 1e-4
        psi = torch.rad2deg(torch.atan2(pos[:, 1], pos[:, 0]))
        assert float(psi.abs().max()) <= psi_max + 1e-4
        assert float(pos[:, 0].min()) > cfg["targets"]["x_min_m"]
        _assert_outside_box(pos, cfg)
        assert torch.allclose(torch.linalg.norm(quat, dim=-1), torch.ones(10000), atol=1e-5)
        axes = _angles_deg(quat)
        assert float(axes.abs().max()) <= cfg["targets"]["orientation_deg"][1] + 1e-3

    for family in ("reachable", "stowed"):
        sampler.sample(None, family)
        pos, quat = sampler.current()
        r = torch.linalg.norm(pos, dim=-1)
        assert float(r.min()) >= r_lo - 0.04 and float(r.max()) <= r_hi + 0.04
        assert float(pos[:, 0].min()) > cfg["targets"]["x_min_m"]
        _assert_outside_box(pos, cfg)
        assert torch.allclose(torch.linalg.norm(quat, dim=-1), torch.ones(10000), atol=1e-5)


def test_reachable_offset_ball_and_rotation_cap():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(7)
    fk = _make_fk()
    poses_q = torch.zeros((1, 6))
    sampler = ht.HandTargetSampler(cfg, poses_q, fk, 10000, "cpu", gen, default_arm_q=torch.zeros(6))
    base_pos, base_quat = fk(poses_q)
    sampler.sample(None, "reachable")
    pos, quat = sampler.current()
    dist = torch.linalg.norm(pos - base_pos, dim=-1)
    assert float(dist.max()) <= cfg["targets"]["reachable"]["position_radius_m"] + 1e-5
    angle = 2.0 * torch.acos((quat * base_quat).sum(dim=-1).abs().clamp(max=1.0))
    cap = math.radians(cfg["targets"]["reachable"]["rotation_radius_deg"])
    assert float(angle.max()) <= cap + 1e-4
    assert bool((dist > 0.0).any()) and bool((angle > 0.0).any())


def test_stowed_is_fk_of_robot_default_arm_pose_not_action_offset():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(9)
    fk = _make_fk()
    poses_q = torch.zeros((4, 6))
    default_q = torch.tensor([0.2, -0.1, 0.4, 0.0, 0.15, -0.2])
    offset_q = torch.tensor([cfg["robot"]["arm_offset"][n] for n in cfg["robot"]["arm_joint_names"]])
    assert not torch.allclose(default_q, offset_q)
    sampler = ht.HandTargetSampler(
        cfg, poses_q, fk, 16, "cpu", gen, default_arm_q=default_q
    )
    expected_pos, expected_quat = fk(default_q.unsqueeze(0))
    sampler.sample(None, "stowed")
    pos, quat = sampler.current()
    assert torch.allclose(pos, expected_pos.expand_as(pos), atol=1e-5)
    assert torch.allclose(quat, expected_quat.expand_as(quat), atol=1e-5)
    wrong_pos, _ = fk(offset_q.unsqueeze(0))
    assert not torch.allclose(pos, wrong_pos.expand_as(pos), atol=1e-3)


def test_smoothing_has_no_jump_per_50hz_step_and_reaches_in_one_second():
    cfg = config.load_config("joint_body_v1")
    gen = torch.Generator().manual_seed(11)
    fk = _make_fk()
    poses_q = 0.3 * torch.randn((16, 6))
    sampler = ht.HandTargetSampler(cfg, poses_q, fk, 1, "cpu", gen, default_arm_q=torch.zeros(6))
    sampler.sample(None, "reachable")
    dt = 0.02
    prev_pos, _ = sampler.current()
    prev_pos = prev_pos.clone()
    prev_goal = sampler._goal_pos.clone()
    positions, goals = [], []
    events = []
    for step_index in range(450):
        start0 = sampler._start_pos.clone()
        goal0 = sampler._goal_pos.clone()
        pos, quat = sampler.step(dt)
        bound = (goal0 - start0).norm(dim=-1) * (dt / float(cfg["targets"]["move_duration_s"])) + 1e-5
        jump = (pos - prev_pos).norm(dim=-1)
        assert bool((jump <= bound).all()), f"step {step_index}: jump {jump.tolist()} > {bound.tolist()}"
        assert torch.allclose(torch.linalg.norm(quat, dim=-1), torch.ones(1), atol=1e-5)
        if not torch.allclose(sampler._goal_pos, prev_goal, atol=1e-6):
            events.append(step_index)
            prev_goal = sampler._goal_pos.clone()
        positions.append(pos.clone())
        goals.append(sampler._goal_pos.clone())
        prev_pos = pos.clone()
    assert events, "no target resample within 9 s"
    first = events[0]
    goal_new = goals[first]
    reached = next(
        (j for j in range(first, len(positions)) if torch.allclose(positions[j], goal_new, atol=1e-4)),
        None,
    )
    assert reached is not None
    assert 49 <= reached - first <= 51


def test_slerp_takes_shortest_arc():
    q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    q1 = torch.tensor([[0.0, -math.sin(math.pi / 4), 0.0, -math.cos(math.pi / 4)]])  # -q_y90
    mid = ht.quat_slerp(q0, q1, torch.tensor([0.5]))
    expected = torch.tensor([[0.0, math.sin(math.pi / 8), 0.0, math.cos(math.pi / 8)]])
    assert torch.allclose(mid, expected, atol=1e-6)
    assert float(mid[0, 3]) > 0.0
    out = ht.quat_slerp(q0.expand(5, 4), q1.expand(5, 4), torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert torch.allclose(torch.linalg.norm(out, dim=-1), torch.ones(5), atol=1e-6)
    assert abs(abs(float((out[-1] * q1[0]).sum())) - 1.0) < 1e-6
    assert torch.allclose(ht.quat_to_matrix(out[-1]), ht.quat_to_matrix(q1[0]), atol=1e-6)
    with pytest.raises(ValueError):
        ht.HandTargetSampler(config.load_config("joint_body_v1"), torch.zeros((2, 6)), _make_fk(), 4, "cpu", None, default_arm_q=torch.zeros(6)).sample(None, "nope")
