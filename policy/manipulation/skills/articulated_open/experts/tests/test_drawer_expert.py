"""CPU tests for the scripted drawer expert: handle-frame waypoint math and phase machine (no simulator)."""

from __future__ import annotations

import numpy as np
import pytest

from policy.manipulation.skills.articulated_open.experts.drawer_expert import (
    ACTION_DIM,
    DrawerExpert,
    DrawerExpertConfig,
    DrawerObservation,
    ExpertPhase,
    desired_ee_rotation,
)


def _obs(ee, handle=(0.5, 0.0, 0.4), quat=(0.0, 0.0, 0.0, 1.0), frac=0.0, arm_q=None):
    return DrawerObservation(
        ee_pos=np.asarray(ee, dtype=float),
        arm_q=np.zeros(6) if arm_q is None else np.asarray(arm_q, dtype=float),
        handle_pos=np.asarray(handle, dtype=float),
        handle_quat_xyzw=np.asarray(quat, dtype=float),
        joint_fraction=float(frac),
        root_pos=np.zeros(3),
        root_quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
    )


def _fake_ik(pos_local, r_local, q0, iterations):
    return np.full(6, 0.2), {"converged": True, "pos_err_m": 0.0, "rot_err_rad": 0.0}


def test_committed_config_and_validation():
    cfg = DrawerExpertConfig.from_yaml()
    assert cfg.approach_offset_m == pytest.approx(0.10)
    assert cfg.pull_target_fraction == pytest.approx(0.50)
    assert cfg.drawer_axis_in_handle_frame == (0.0, 0.0, -1.0)
    with pytest.raises(ValueError, match="pull_target_fraction"):
        DrawerExpertConfig(pull_target_fraction=1.0)
    with pytest.raises(ValueError, match="approach_offset_m"):
        DrawerExpertConfig(approach_offset_m=0.0)
    with pytest.raises(ValueError, match="drawer_axis"):
        DrawerExpertConfig(drawer_axis_in_handle_frame=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="close_steps"):
        DrawerExpertConfig(close_steps=0)


def test_handle_frame_orientation_and_pregrasp_offset():
    r_identity = desired_ee_rotation((0.0, 0.0, 0.0, 1.0))
    # EE x = -handle_y = (0,-1,0); EE y = handle_z = (0,0,1); EE z = -handle_x = (-1,0,0)
    np.testing.assert_allclose(r_identity[:, 0], [0.0, -1.0, 0.0])
    np.testing.assert_allclose(r_identity[:, 1], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(r_identity[:, 2], [-1.0, 0.0, 0.0])
    np.testing.assert_allclose(r_identity.T @ r_identity, np.eye(3), atol=1e-12)
    assert np.linalg.det(r_identity) == pytest.approx(1.0)

    cfg = DrawerExpertConfig(approach_offset_m=0.10, grasp_height_m=0.01)
    expert = DrawerExpert(cfg, ik_solver=_fake_ik)
    expert.reset(_obs([0.2, 0.0, 0.5], handle=(0.5, 0.1, 0.4)))
    action, info = expert.act(_obs([0.2, 0.0, 0.5], handle=(0.5, 0.1, 0.4)), dt=0.05)
    np.testing.assert_allclose(info["outward"], [0.0, 0.0, -1.0])
    np.testing.assert_allclose(info["grasp_target"], [0.5, 0.11, 0.4])
    np.testing.assert_allclose(info["pregrasp_target"], [0.5, 0.11, 0.30])
    assert action.shape == (ACTION_DIM,)
    assert action[6] == 1.0
    np.testing.assert_allclose(action[7:], 0.0)
    np.testing.assert_allclose(action[:6], np.full(6, cfg.max_joint_step_rad))


def test_phase_sequence_pull_to_fifty_percent_release_and_done():
    cfg = DrawerExpertConfig(
        approach_offset_m=0.10,
        approach_speed_m_s=0.10,
        pull_speed_m_s=0.05,
        close_steps=2,
        release_steps=2,
        max_pull_m=0.24,
        max_joint_step_rad=0.05,
    )
    expert = DrawerExpert(cfg, ik_solver=_fake_ik)
    handle0 = np.array([0.5, 0.0, 0.4])
    outward = np.array([0.0, 0.0, -1.0])
    ee = np.array([0.2, 0.0, 0.5])
    arm_q = np.zeros(6)
    frac = 0.0
    handle = handle0.copy()
    obs = _obs(ee, handle, frac=frac, arm_q=arm_q)
    expert.reset(obs)
    phases: list[str] = []
    actions: list[np.ndarray] = []
    for _ in range(500):
        action, info = expert.act(obs, dt=0.05)
        phases.append(info["phase"])
        actions.append(action)
        if info["phase"] == ExpertPhase.PULL.value:
            pulled = max(0.0, float(np.dot(info["virtual_pos"] - handle0, outward)))
            frac = min(0.8, pulled / 0.30)
            handle = handle0 + outward * (frac * 0.30)
        ee = np.asarray(info["virtual_pos"], dtype=float)
        arm_q = action[:6].astype(float)
        obs = _obs(ee, handle, frac=frac, arm_q=arm_q)
        if info["phase"] in (ExpertPhase.DONE.value, ExpertPhase.FAILED.value):
            break
    assert phases[-1] == ExpertPhase.DONE.value, phases[-3:]
    for expected in ("approach", "close", "pull", "release", "done"):
        assert expected in phases, (expected, sorted(set(phases)))
    # Phase order is monotonic.
    order = ["pregrasp", "approach", "close", "pull", "release", "done"]
    idx = [order.index(p) for p in phases]
    assert idx == sorted(idx)
    # Gripper: open until close, closed through pull, open at release/done.
    for phase, act in zip(phases, actions):
        want = -1.0 if phase in ("close", "pull") else 1.0
        assert act[6] == want, (phase, act[6])
    # Pull stops at/above 50% of range (not beyond).
    pull_actions = [a for p, a in zip(phases, actions) if p == "pull"]
    assert pull_actions
    assert frac >= 0.50
    assert frac < 0.8
    assert expert.failed_reason is None


def test_joint_step_rate_limit_applied_per_control_step():
    cfg = DrawerExpertConfig(max_joint_step_rad=0.03)
    expert = DrawerExpert(cfg, ik_solver=lambda pos, rot, q0, it: (np.ones(6) * 2.0, {"converged": True}))
    o = _obs([0.2, 0.0, 0.5], arm_q=np.zeros(6))
    expert.reset(o)
    action, _ = expert.act(o, dt=0.05)
    np.testing.assert_allclose(action[:6], np.full(6, 0.03))
    o2 = _obs([0.2, 0.0, 0.5], arm_q=action[:6])
    action2, _ = expert.act(o2, dt=0.05)
    np.testing.assert_allclose(action2[:6], np.full(6, 0.06))


def test_pull_fails_when_opening_never_reaches_target():
    cfg = DrawerExpertConfig(
        approach_speed_m_s=1.0,
        pull_speed_m_s=0.10,
        close_steps=1,
        release_steps=1,
        max_pull_m=0.05,
        max_phase_steps=200,
    )
    expert = DrawerExpert(cfg, ik_solver=_fake_ik)
    handle = np.array([0.5, 0.0, 0.4])
    obs = _obs([0.5, 0.0, 0.30], handle, frac=0.0)
    expert.reset(obs)
    for _ in range(100):
        action, info = expert.act(obs, dt=0.05)
        obs = _obs(info["virtual_pos"], handle, frac=0.0, arm_q=action[:6])
        if info["phase"] == ExpertPhase.FAILED.value:
            break
    assert expert.phase is ExpertPhase.FAILED
    assert "max_pull_m" in (expert.failed_reason or "")
    # Failed expert holds open and reports the failure.
    action, info = expert.act(obs, dt=0.05)
    assert info["phase"] == "failed" and action[6] == 1.0


def test_real_ik_solver_returns_finite_raw_10d_action():
    cfg = DrawerExpertConfig(ik_iterations=25)
    expert = DrawerExpert(cfg)
    quat = (0.0, 0.0, 0.0, 1.0)
    obs = DrawerObservation(
        ee_pos=np.array([0.30, 0.0, 0.55]),
        arm_q=np.zeros(6),
        handle_pos=np.array([0.45, 0.0, 0.35]),
        handle_quat_xyzw=np.asarray(quat),
        joint_fraction=0.0,
        root_pos=np.array([0.0, 0.0, 0.335]),
        root_quat_xyzw=np.asarray(quat),
    )
    expert.reset(obs)
    action, info = expert.act(obs, dt=0.05)
    assert action.shape == (10,) and np.all(np.isfinite(action))
    assert set(info["ik"]) >= {"converged", "pos_err_m", "rot_err_m"} or "pos_err_m" in info["ik"]
    assert action[6] == 1.0 and np.all(action[7:] == 0.0)
