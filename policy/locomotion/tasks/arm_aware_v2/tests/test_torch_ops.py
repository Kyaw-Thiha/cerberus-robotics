"""Torch parity tests for torch_ops (run on the GPU box; whole file skips when torch is missing).

Run specifically with: pytest policy/locomotion/tasks/arm_aware_v2/tests/test_torch_ops.py -k torch_ops
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_V2 = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


npkin = _load("_npkin_for_torch_ops", _V2 / "arm_kinematics.py")
npdcpc = _load("_npdcpc_for_torch_ops", _V2 / "dcpc.py")
nprew = _load("_nprew_for_torch_ops", _V2 / "rewards.py")
tops = _load("_torch_ops_for_test", _V2 / "torch_ops.py")


def _qs():
    rng = np.random.default_rng(0)
    lo = np.array([-1.2, 0.1, 0.1, -1.2, -1.2, -1.2])
    hi = np.array([1.2, 2.0, 2.0, 1.2, 1.2, 1.2])
    return lo + (hi - lo) * rng.random((5, 6))


def test_torch_ops_fk_jacobian_match_numpy():
    torch = pytest.importorskip("torch", reason="torch is only installed on the GPU box")
    q = _qs()
    pos_np, rot_np = npkin.forward_kinematics(q)
    jac_np = npkin.geometric_jacobian(q)
    qt = torch.as_tensor(q, dtype=torch.float32)
    pos_t, rot_t = tops.forward_kinematics(qt)
    jac_t = tops.geometric_jacobian(qt)
    assert tuple(pos_t.shape) == (5, 3)
    assert tuple(rot_t.shape) == (5, 3, 3)
    assert tuple(jac_t.shape) == (5, 6, 6)
    np.testing.assert_allclose(pos_t.detach().numpy(), pos_np, atol=2e-5)
    np.testing.assert_allclose(rot_t.detach().numpy(), rot_np, atol=2e-5)
    np.testing.assert_allclose(jac_t.detach().numpy(), jac_np, atol=2e-4)
    # single pose
    pos_s, rot_s = tops.forward_kinematics(qt[0])
    assert tuple(pos_s.shape) == (3,)
    assert tuple(rot_s.shape) == (3, 3)
    np.testing.assert_allclose(pos_s.detach().numpy(), pos_np[0], atol=2e-5)


def test_torch_ops_manipulability_dcpc_and_penalty_match_numpy():
    torch = pytest.importorskip("torch", reason="torch is only installed on the GPU box")
    q = _qs()
    goal = npkin.sampled_q_for_tests(3)
    goal_pos, _ = npkin.forward_kinematics(goal)
    cur_pos, _ = npkin.forward_kinematics(q)
    jac = npkin.geometric_jacobian(q)
    manip_np = npkin.yoshikawa_manipulability(jac)
    dcp_np = npdcpc.dcpc_message(np.broadcast_to(goal_pos, cur_pos.shape), cur_pos, jac)
    qt = torch.as_tensor(q, dtype=torch.float32)
    jac_t = tops.geometric_jacobian(qt)
    pos_t, _ = tops.forward_kinematics(qt)
    manip_t = tops.yoshikawa_manipulability(jac_t)
    dcp_t = tops.dcpc_message(
        torch.as_tensor(goal_pos, dtype=torch.float32).expand_as(pos_t), pos_t, jac_t
    )
    np.testing.assert_allclose(manip_t.detach().numpy(), manip_np, atol=2e-4)
    np.testing.assert_allclose(dcp_t.detach().numpy(), dcp_np, atol=2e-4)
    rhos = np.array([0.0, 0.08, 0.10, 0.13, 0.15, 0.18, 0.20, 0.5])
    pen_np = nprew.graded_manipulability_penalty(rhos, rho_critical=0.10, rho_soft=0.20, kappa=0.3, lam=0.15)
    pen_t = tops.graded_manipulability_penalty(
        torch.as_tensor(rhos), rho_critical=0.10, rho_soft=0.20, kappa=0.3, lam=0.15
    )
    np.testing.assert_allclose(pen_t.detach().numpy(), pen_np, atol=1e-6)


def test_torch_ops_quat_xyzw_helpers():
    torch = pytest.importorskip("torch", reason="torch is only installed on the GPU box")
    theta = np.pi / 2
    q = torch.tensor([[0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2)]], dtype=torch.float64)
    rot = tops.quat_to_matrix(q)
    expected = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    torch.testing.assert_close(rot[0], expected, atol=1e-6, rtol=0)
    v = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    inv = tops.quat_rotate_inverse(q, v)
    torch.testing.assert_close(inv, torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float64), atol=1e-6, rtol=0)
    roll, pitch, yaw = tops.euler_xyz_from_quat_xyzw(q)
    torch.testing.assert_close(roll, torch.zeros_like(roll), atol=1e-6, rtol=0)
    torch.testing.assert_close(pitch, torch.zeros_like(pitch), atol=1e-6, rtol=0)
    torch.testing.assert_close(yaw, torch.tensor([theta], dtype=torch.float64), atol=1e-6, rtol=0)


def test_torch_ops_rotation_matrix_to_axis_angle_roundtrip():
    torch = pytest.importorskip("torch", reason="torch is only installed on the GPU box")
    axis = np.array([0.3, -0.5, 0.8])
    axis = axis / np.linalg.norm(axis)
    angle = 0.7
    r_np = npkin.axis_angle_matrix(axis, angle)
    aa = tops.rotation_matrix_to_axis_angle(torch.as_tensor(r_np, dtype=torch.float64))
    expected = torch.as_tensor(axis * angle, dtype=torch.float64)
    torch.testing.assert_close(aa, expected, atol=1e-6, rtol=0)


def test_torch_ops_relative_pose_action_clips_and_scales():
    torch = pytest.importorskip("torch", reason="torch is only installed on the GPU box")
    ik_scale, max_m, max_rad = 0.5, 0.015, 0.04
    cur_pos = torch.zeros((1, 3))
    cur_rot = torch.eye(3).unsqueeze(0)
    goal_pos = torch.tensor([[0.1, 0.0, 0.0]])
    goal_rot = torch.eye(3).unsqueeze(0)
    action = tops.relative_pose_action(
        goal_pos, goal_rot, cur_pos, cur_rot, ik_scale=ik_scale, max_step_m=max_m, max_step_rad=max_rad
    )
    torch.testing.assert_close(action[:, :3], torch.tensor([[max_m / ik_scale, 0.0, 0.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(action[:, 3:], torch.zeros((1, 3)), atol=1e-6, rtol=0)
    # small error not clipped
    goal_small = torch.tensor([[0.01, 0.0, 0.0]])
    act2 = tops.relative_pose_action(
        goal_small, goal_rot, cur_pos, cur_rot, ik_scale=ik_scale, max_step_m=max_m, max_step_rad=max_rad
    )
    torch.testing.assert_close(act2[:, :3], torch.tensor([[0.01 / ik_scale, 0.0, 0.0]]), atol=1e-6, rtol=0)
    # rotation error clipped to max_step_rad
    r90 = torch.as_tensor(
        [[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float32
    )
    act3 = tops.relative_pose_action(
        cur_pos, r90, cur_pos, cur_rot, ik_scale=ik_scale, max_step_m=max_m, max_step_rad=max_rad
    )
    assert torch.linalg.norm(act3[:, 3:]).item() == pytest.approx(max_rad / ik_scale, rel=1e-5)
    assert torch.all(act3[:, 3:] >= -1e-6)
