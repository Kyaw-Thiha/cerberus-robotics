"""CPU tests for the leg-bridge parity fixes: flags, DCPC/FK, rate limiter, 50 Hz scheduler,
depth delay/stack buffer, arm occlusion masking and 1051-D arm-aware observation parity."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.skills.articulated_open import leg_bridge as lb

_ROOT = Path(__file__).resolve().parents[5]
_ENV_DIR = _ROOT / "policy/locomotion/plugins/jeplo_lab3/env"
_ARM_DIR = _ROOT / "policy/locomotion/tasks/arm_aware_v2"


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _training_layout():
    return _load("_bridge_test_layout", _ENV_DIR / "layout.py")


def _training_height_math():
    pkg_name = "_bridge_test_jenv"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_ENV_DIR)]
        sys.modules[pkg_name] = pkg
        tasks = types.ModuleType(f"{pkg_name}.tasks")
        tasks.__path__ = [str(_ENV_DIR / "tasks")]
        sys.modules[tasks.__name__] = tasks
        _load(f"{pkg_name}.array_ops", _ENV_DIR / "array_ops.py")
    return _load(f"{pkg_name}.tasks.height_scan_math", _ENV_DIR / "tasks/height_scan_math.py")


def _training_arm_math():
    kin = _load("_bridge_test_arm_kinematics", _ARM_DIR / "arm_kinematics.py")
    dcpc = _load("_bridge_test_dcpc", _ARM_DIR / "dcpc.py")
    return kin, dcpc


def _sessions_factory(captured: list[np.ndarray] | None = None):
    je, _ = lb._import_deploy()
    captured = [] if captured is None else captured

    def encoder_fn(feeds):
        captured.append(np.asarray(feeds["depth_stack"], dtype=np.float32).copy())
        return {
            "feature": np.full((1, je.FEATURE_DIM), 0.25, dtype=np.float32),
            "hidden_out": feeds["hidden_in"] + 1.0,
        }

    def actor_fn(feeds):
        return {"actions": np.full((1, 12), 0.1, dtype=np.float32)}

    return je.NumpySession(encoder_fn), je.NumpySession(actor_fn), captured


def _obs_from_bridge(je, **overrides):
    kwargs = {
        "base_ang_vel": [0.0, 0.0, 0.0],
        "projected_gravity": [0.0, 0.0, -1.0],
        "command_xyz": [0.5, 0.0, 0.1],
        "leg_pos": {n: je.DEFAULT_JOINT_POS[n] for n in je.JOINT_ORDER},
        "leg_vel": {n: 0.0 for n in je.JOINT_ORDER},
        "arm_pos": {n: 0.1 for n in je.ARM_JOINT_NAMES},
        "arm_vel": {n: 0.0 for n in je.ARM_JOINT_NAMES},
        "dcpc": [0.1, 0.0, 0.0, 0.1, 0.25],
        "depth": np.full((je.DEPTH_H, je.DEPTH_W), 0.5, dtype=np.float32),
    }
    kwargs.update(overrides)
    return lb.leg_observation(**kwargs)


def test_bridge_flags_default_corrected_and_legacy_restores_old_behaviour():
    default = lb.resolve_bridge_flags()
    assert all(getattr(default, name) for name in (
        "fix_dcpc_order",
        "dcpc_goal_commanded",
        "leg_rate_50hz",
        "arm_lidar_mask",
        "arm_target_rate_limit",
        "depth_delay",
    ))
    legacy = lb.resolve_bridge_flags(legacy_bridge=True)
    assert not any(getattr(legacy, name) for name in (
        "fix_dcpc_order",
        "dcpc_goal_commanded",
        "leg_rate_50hz",
        "arm_lidar_mask",
        "arm_target_rate_limit",
        "depth_delay",
    ))
    mixed = lb.resolve_bridge_flags(True, {"fix_dcpc_order": True})
    assert mixed.fix_dcpc_order and not mixed.leg_rate_50hz
    with pytest.raises(ValueError, match="unknown bridge flag"):
        lb.resolve_bridge_flags(False, {"nope": True})


def test_dcpc_order_fix_and_legacy_swap():
    kin, dcpc = _training_arm_math()
    rng = np.random.default_rng(1)
    q_cur = np.array([0.2, 1.1, 0.9, -0.4, 0.3, 0.2])
    q_goal = q_cur + rng.normal(0.0, 0.1, size=6)
    pos_cur, _ = kin.forward_kinematics(q_cur)
    pos_goal, _ = kin.forward_kinematics(q_goal)
    jac = kin.geometric_jacobian(q_cur)
    expected = dcpc.dcpc_message(pos_goal, pos_cur, jac)

    fixed = lb.bridge_dcpc(pos_goal, pos_cur, jac, fix_order=True)
    legacy = lb.bridge_dcpc(pos_goal, pos_cur, jac, fix_order=False)
    np.testing.assert_allclose(fixed, expected, atol=1e-12)
    np.testing.assert_allclose(fixed[:3], pos_goal - pos_cur, atol=1e-12)
    np.testing.assert_allclose(legacy[:3], -(pos_goal - pos_cur), atol=1e-12)
    assert fixed[3] == pytest.approx(legacy[3], abs=1e-12)
    assert fixed[4] == pytest.approx(legacy[4], abs=1e-12)
    assert fixed[4] >= 0.0

    via_arm = lb.arm_dcpc(q_goal, q_cur, flags=lb.resolve_bridge_flags())
    np.testing.assert_allclose(via_arm, expected, atol=1e-10)
    # Legacy goal source can use the un-rate-limited raw action instead of the commanded target.
    raw_q = q_cur.copy()
    legacy_flags = lb.resolve_bridge_flags(legacy_bridge=True)
    legacy_arm = lb.arm_dcpc(q_goal, q_cur, flags=legacy_flags, raw_arm_goal_q=raw_q)
    pos_raw, _ = kin.forward_kinematics(raw_q)
    np.testing.assert_allclose(
        legacy_arm, dcpc.dcpc_message(pos_raw, pos_cur, jac), atol=1e-10
    )


def test_dcpc_and_manipulability_properties():
    kin, dcpc = _training_arm_math()
    rng = np.random.default_rng(2)
    for _ in range(5):
        q = kin.sampled_q_for_tests(int(rng.integers(1000)))
        jac = kin.geometric_jacobian(q)
        m_kin = kin.yoshikawa_manipulability(jac)
        m_dcpc = dcpc.yoshikawa_manipulability(jac)
        assert m_kin >= 0.0 and m_dcpc == pytest.approx(m_kin, rel=1e-12)
        scaled = lb.bridge_dcpc(rng.normal(size=3), rng.normal(size=3), jac)
        assert scaled.shape == (5,) and np.isfinite(scaled).all()
        assert scaled[4] == pytest.approx(m_kin, rel=1e-12)
        assert scaled[3] >= 0.0
    # Singular (zero) Jacobian -> zero manipulability; translation scaling maps delta and norm linearly.
    zero = np.zeros((6, 6))
    assert dcpc.yoshikawa_manipulability(zero) == 0.0
    j = rng.normal(size=(6, 6))
    goal, cur = rng.normal(size=(2, 3))
    msg_a = dcpc.dcpc_message(goal, cur, j)
    msg_b = dcpc.dcpc_message(cur + 2.0 * (goal - cur), cur, j)
    np.testing.assert_allclose(msg_b[:3], 2.0 * msg_a[:3], atol=1e-10)
    assert msg_b[3] == pytest.approx(2.0 * msg_a[3], rel=1e-12)
    # Batch support preserved.
    q_batch = np.stack([kin.sampled_q_for_tests(i) for i in range(3)])
    out = lb.arm_dcpc(q_batch, q_batch * 0.5)
    assert out.shape == (3, 5)


def test_arm_occlusion_mask_matches_training_geometry_and_applies_no_hit_value():
    je, _ = lb._import_deploy()
    # Reachable-set pose with a non-empty arm mask (209 pixels, MEASURED CPU geometry).
    q = np.array([-0.46, 2.31, 1.19, 0.57, -0.20, 0.04])
    arm = {name: float(v) for name, v in zip(je.ARM_JOINT_NAMES, q)}
    mask = lb.arm_occlusion_mask(arm)
    assert mask.shape == (25, 60) and mask.dtype == bool
    assert 0 < int(mask.sum()) < 25 * 60

    # Same geometry as the training-side env masker (numpy path).
    ao = _load("_bridge_test_arm_occlusion", _ENV_DIR / "sensor/arm_occlusion.py")
    masker = ao.ArmOcclusionMasker(
        enabled=True,
        vertical_fov_deg=(-4.5, 45.5),
        horizontal_fov_deg=(-60.0, 60.0),
        vertical_num_rays=25,
        horizontal_num_rays=60,
        sensor_origin_base_m=(0.275, 0.0, 0.148),
        sensor_quat_base_xyzw=(1.0, 0.0, 0.0, 0.0),
        max_range_m=2.0,
    )
    np.testing.assert_array_equal(mask, masker.mask_numpy(arm))

    depth = np.full((25, 60), 0.4, dtype=np.float32)
    out = lb.apply_arm_occlusion_mask(depth, arm)
    np.testing.assert_array_equal(out[mask], np.float32(1.0))
    np.testing.assert_array_equal(out[~mask], depth[~mask])
    np.testing.assert_array_equal(depth, np.full((25, 60), 0.4, dtype=np.float32))

    # Batch mask and application over the leading env dimension.
    batch_arm = {name: np.array([v, 0.0]) for name, v in arm.items()}
    batch_mask = lb.arm_occlusion_mask(batch_arm)
    assert batch_mask.shape == (2, 25, 60)
    np.testing.assert_array_equal(batch_mask[0], mask)
    batch_depth = np.full((2, 25, 60), 0.4, dtype=np.float32)
    out2 = lb.apply_arm_occlusion_mask(batch_depth, batch_arm)
    np.testing.assert_array_equal(out2[0][mask], np.float32(1.0))
    np.testing.assert_array_equal(out2[1], batch_depth[1])


def test_arm_target_rate_limiter_bounds_and_convergence():
    limits = np.array(lb.DEFAULT_ARM_STEP_LIMIT_RAD)
    assert limits.shape == (6,) and (limits > 0.0).all()
    limiter = lb.ArmTargetRateLimiter(limits, num_envs=2, initial=np.zeros((2, 6)))
    rng = np.random.default_rng(3)
    prev = np.zeros((2, 6))
    for _ in range(200):
        targets = rng.uniform(-3.0, 3.0, size=(2, 6))
        out = limiter.step(targets)
        step = np.abs(out - prev)
        assert (step <= limits + 1e-12).all()
        prev = out
    # Constant far target: monotone convergence, each step within the limit.
    single_limiter = lb.ArmTargetRateLimiter(limits, initial=np.zeros(6))
    goal = np.array([1.5, -1.2, 2.0, -0.8, 0.9, 1.1])
    prev = np.zeros(6)
    for i in range(100):
        out = single_limiter.step(goal)
        assert (np.abs(out - prev) <= limits + 1e-12).all()
        if i >= 20:
            np.testing.assert_allclose(out, goal, atol=1e-12)
        prev = out
    with pytest.raises(ValueError, match="max_step_rad"):
        lb.ArmTargetRateLimiter([0.1, 0.2])
    with pytest.raises(ValueError, match="batch"):
        limiter.step(np.zeros((3, 6)))


def test_leg_rate_scheduler_alternates_and_averages_50hz():
    scheduler = lb.LegRateScheduler(0.05)
    seq = [scheduler.updates_for_step() for _ in range(10)]
    assert seq[:4] == [2, 3, 2, 3]
    total_ticks = sum(seq)
    assert total_ticks == pytest.approx(round(0.5 / 0.02))
    assert scheduler.phase_s == pytest.approx(0.0, abs=1e-12)
    scheduler.reset()
    assert scheduler.updates_for_step() == 2
    fast = lb.LegRateScheduler(0.02)
    assert [fast.updates_for_step() for _ in range(3)] == [1, 1, 1]
    with pytest.raises(ValueError):
        lb.LegRateScheduler(0.0)


def test_training_depth_buffer_matches_delay_stack_semantics():
    buf = lb.TrainingDepthBuffer(1, num_stack=2, delay=1, height=2, width=2)
    np.testing.assert_array_equal(buf.stack(), np.zeros((1, 2, 2, 2)))
    d1 = np.full((1, 2, 2), 0.1, dtype=np.float32)
    d2 = np.full((1, 2, 2), 0.2, dtype=np.float32)
    d3 = np.full((1, 2, 2), 0.3, dtype=np.float32)
    buf.push(d1)
    np.testing.assert_array_equal(buf.stack(), np.zeros((1, 2, 2, 2)))
    buf.push(d2)
    stack = buf.stack()
    np.testing.assert_array_equal(stack[:, 0], np.zeros((1, 2, 2)))
    np.testing.assert_array_equal(stack[:, 1], d1)
    buf.push(d3)
    stack = buf.stack()
    np.testing.assert_array_equal(stack[:, 0], d1)
    np.testing.assert_array_equal(stack[:, 1], d2)
    buf.reset([0])
    np.testing.assert_array_equal(buf.stack(), np.zeros((1, 2, 2, 2)))


def test_bridge_flags_wire_occlusion_and_depth_delay_into_runner():
    je, _ = lb._import_deploy()
    captured: list[np.ndarray] = []

    def factory():
        enc, act, _ = _sessions_factory(captured)
        return enc, act

    # Corrected default: occlusion on (mask applied to depth before the estimator) and delay=1.
    fixed = lb.FrozenLegBridge(None, 1, sessions_factory=factory)
    assert fixed.flags.arm_lidar_mask and fixed.flags.depth_delay
    assert fixed._runners[0].arm_occlusion_mask_fn is not None
    assert fixed._runners[0].depth_delay_frames == 1
    q = np.array([-0.46, 2.31, 1.19, 0.57, -0.20, 0.04])
    obs = _obs_from_bridge(
        je,
        arm_pos={name: float(v) for name, v in zip(je.ARM_JOINT_NAMES, q)},
    )
    fixed.act(0, obs)
    stack = captured[-1]
    assert stack.shape == (1, 2, 25, 60)
    assert np.any(stack == np.float32(1.0))  # occluded pixels overwritten with no-hit value
    assert np.any(stack == np.float32(0.5))

    # Legacy behaviour restored: no mask and deploy depth delay 0.
    legacy = lb.FrozenLegBridge(None, 1, sessions_factory=factory, legacy_bridge=True)
    assert legacy._runners[0].arm_occlusion_mask_fn is None
    assert legacy._runners[0].depth_delay_frames == 0
    legacy.act(0, obs)
    stack = captured[-1]
    assert np.all(stack == np.float32(0.5))


def test_proprio_frame_matches_training_formulas():
    je, _ = lb._import_deploy()
    layout = _training_layout()
    frame_layout = layout.ARM_AWARE_V2_LAYOUT.frame
    rng = np.random.default_rng(4)
    leg_q = np.array([je.DEFAULT_JOINT_POS[n] for n in je.JOINT_ORDER]) + rng.normal(0, 0.1, 12)
    leg_qd = rng.normal(0, 0.4, 12)
    arm_q = np.array([0.1, 0.9, 0.8, -0.3, 0.2, 0.1])
    arm_qd = rng.normal(0, 0.2, 6)
    last_action = rng.normal(0, 0.5, 12)
    ang_vel = np.array([0.2, -0.1, 0.3])
    gravity = np.array([0.05, -0.02, -0.99])
    command = np.array([0.6, -0.2, 0.15])
    dcpc_vec = np.array([0.11, -0.04, 0.07, 0.14, 0.22])
    default_leg = np.array([je.DEFAULT_JOINT_POS[n] for n in je.JOINT_ORDER])

    frame = lb.proprio_frame(
        base_ang_vel=ang_vel,
        projected_gravity=gravity,
        command_xyz=command,
        leg_pos={n: float(v) for n, v in zip(je.JOINT_ORDER, leg_q)},
        leg_vel={n: float(v) for n, v in zip(je.JOINT_ORDER, leg_qd)},
        last_action=last_action,
        arm_pos={n: float(v) for n, v in zip(je.ARM_JOINT_NAMES, arm_q)},
        arm_vel={n: float(v) for n, v in zip(je.ARM_JOINT_NAMES, arm_qd)},
        dcpc=dcpc_vec,
    )
    assert frame.shape == (62,)
    # Training go2_loco_env.py:519-541 + go2_loco_arm_aware.py:205-224 term formulas.
    expected = np.concatenate(
        [
            ang_vel * 0.25,
            gravity,
            command * np.array([2.0, 2.0, 0.25]),
            leg_q - default_leg,
            leg_qd * 0.05,
            last_action * 0.1,
            arm_q,
            arm_qd,
            dcpc_vec,
        ]
    )
    np.testing.assert_allclose(frame, expected.astype(np.float32), atol=1e-6)
    pos = frame_layout.term_slice("arm_joint_pos")
    vel = frame_layout.term_slice("arm_joint_vel")
    dcpc_slice = frame_layout.term_slice("dcpc")
    np.testing.assert_allclose(frame[pos], arm_q.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(frame[vel], arm_qd.astype(np.float32), atol=1e-6)
    np.testing.assert_allclose(frame[dcpc_slice], dcpc_vec.astype(np.float32), atol=1e-6)


def test_1051_observation_parity_bridge_vs_training_side_code():
    """CPU parity of the 1051-D arm-aware observation: bridge (all fixes) vs training-side formulas."""
    je, _ = lb._import_deploy()
    layout = _training_layout()
    height_math = _training_height_math()
    kin, dcpc = _training_arm_math()
    spec = layout.ARM_AWARE_V2_LAYOUT
    rng = np.random.default_rng(5)

    n_hist = 10
    leg_q = np.array([je.DEFAULT_JOINT_POS[n] for n in je.JOINT_ORDER]) + rng.normal(0, 0.1, 12)
    leg_qd = rng.normal(0, 0.5, 12)
    arm_q = np.array([0.2, 1.1, 0.8, -0.4, 0.3, 0.1])
    arm_goal_q = arm_q + np.array([0.05, -0.04, 0.03, 0.02, -0.01, 0.04])
    arm_qd = rng.normal(0, 0.2, 6)
    ang_vel = np.array([0.15, -0.08, 0.2])
    gravity = np.array([0.02, 0.01, -0.999])
    command = np.array([0.4, 0.1, -0.2])
    last_action = rng.normal(0, 0.3, 12)
    root_z = 0.36
    hits_z = rng.normal(0.1, 0.3, 300)
    hits_z[7] = np.nan
    root_com_lin_vel_b = np.array([0.3, -0.1, 0.05])
    foot_clearance = np.array([0.02, 0.03, 0.01, 0.04])
    feet_contact = np.array([1.0, 0.0, 1.0, 0.0])
    terrain_flat = np.array([1.0, 0.0])
    contact_forces = rng.uniform(0.0, 50.0, 19)
    applied_torque = rng.uniform(-5.0, 5.0, 12)
    stiffness, damping = 25.0, 0.5
    physics_parameters = np.array([1.0, 1.0, 0.0])
    delta_mass = 0.3
    arm_contact_forces = np.array([1.5, 0.0])
    default_leg = np.array([je.DEFAULT_JOINT_POS[n] for n in je.JOINT_ORDER])

    # --- (i) training-side observation code (numpy CPU mirror of Go2LocoArmAwareEnv._get_observations
    # at go2_loco_env.py:570-648 + _proprio_frame at 519-541 + _arm_block_obs at go2_loco_arm_aware.py:205-224;
    # the torch/sim class itself is UNTESTED IN SIMULATOR here). Uses training layout/height/FK/DCPC modules.
    def training_frame(q_leg, qd_leg, q_arm, qd_arm, act, dcpc_vec):
        return np.concatenate(
            [
                ang_vel * 0.25,
                gravity,
                command * np.array([2.0, 2.0, 0.25]),
                q_leg - default_leg,
                qd_leg * 0.05,
                act * 0.1,
                q_arm,
                qd_arm,
                dcpc_vec,
            ]
        )

    pos_cur, _ = kin.forward_kinematics(arm_q)
    pos_goal, _ = kin.forward_kinematics(arm_goal_q)
    jac = kin.geometric_jacobian(arm_q)
    dcpc_vec = dcpc.dcpc_message(pos_goal, pos_cur, jac)
    cur_frame = training_frame(leg_q, leg_qd, arm_q, arm_qd, last_action, dcpc_vec)
    prev_states = [
        (
            leg_q + 0.01 * (i + 1),
            leg_qd,
            arm_q,
            arm_qd,
            last_action,
        )
        for i in range(n_hist - 1)
    ]
    prev_frames = [training_frame(*state, dcpc_vec) for state in prev_states]
    proprio_hist = np.concatenate([cur_frame] + prev_frames).astype(np.float32)
    hits_w = np.stack(
        [np.zeros((1, 300)), np.zeros((1, 300)), hits_z[None, :]], axis=-1
    )
    height = height_math.height_scan_features(
        hits_w, np.array([[0.0, 0.0, root_z]])
    )[0].astype(np.float32)
    priv = np.concatenate(
        [
            root_com_lin_vel_b,
            foot_clearance,
            feet_contact,
            terrain_flat,
            contact_forces * 0.01,
            applied_torque * 0.01,
            np.array([stiffness * 0.01]),
            np.array([damping * 0.25]),
            physics_parameters,
            np.array([delta_mass * 0.2]),
            cur_frame[45:62],
            arm_contact_forces * 0.01,
        ]
    ).astype(np.float32)
    reference = np.concatenate([proprio_hist, height, priv, cur_frame.astype(np.float32)])
    assert reference.size == spec.observation_space == 1051
    np.testing.assert_allclose(reference[spec.proprio_history_slice], proprio_hist)
    np.testing.assert_allclose(reference[spec.height_scan_slice], height)
    assert reference[spec.privileged_slice].size == 69
    assert reference[spec.critic_proprio_slice].size == 62

    # --- (ii) bridge with all fixes on.
    flags = lb.resolve_bridge_flags()
    assert flags == lb.BridgeFlags()
    bridge_dcpc_vec = lb.arm_dcpc(arm_goal_q, arm_q, flags=flags)
    bridge_frame = lb.proprio_frame(
        base_ang_vel=ang_vel,
        projected_gravity=gravity,
        command_xyz=command,
        leg_pos={n: float(v) for n, v in zip(je.JOINT_ORDER, leg_q)},
        leg_vel={n: float(v) for n, v in zip(je.JOINT_ORDER, leg_qd)},
        last_action=last_action,
        arm_pos={n: float(v) for n, v in zip(je.ARM_JOINT_NAMES, arm_q)},
        arm_vel={n: float(v) for n, v in zip(je.ARM_JOINT_NAMES, arm_qd)},
        dcpc=bridge_dcpc_vec,
    )
    bridge_history = [
        lb.proprio_frame(
            base_ang_vel=ang_vel,
            projected_gravity=gravity,
            command_xyz=command,
            leg_pos={n: float(v) for n, v in zip(je.JOINT_ORDER, s_leg)},
            leg_vel={n: float(v) for n, v in zip(je.JOINT_ORDER, s_leg_vel)},
            last_action=s_act,
            arm_pos={n: float(v) for n, v in zip(je.ARM_JOINT_NAMES, s_arm)},
            arm_vel={n: float(v) for n, v in zip(je.ARM_JOINT_NAMES, s_arm_vel)},
            dcpc=bridge_dcpc_vec,
        )
        for s_leg, s_leg_vel, s_arm, s_arm_vel, s_act in prev_states
    ]
    bridge_obs = lb.arm_aware_observation(
        frame=bridge_frame,
        history=bridge_history,
        history_length=n_hist,
        height_scan_hits_z=hits_z,
        root_z=root_z,
        root_com_lin_vel_b=root_com_lin_vel_b,
        foot_clearance=foot_clearance,
        feet_contact=feet_contact,
        terrain_flat_one_hot=terrain_flat,
        contact_forces_19=contact_forces,
        applied_torque=applied_torque,
        stiffness=stiffness,
        damping=damping,
        physics_parameters=physics_parameters,
        delta_mass=delta_mass,
        arm_contact_forces=arm_contact_forces,
    )
    assert bridge_obs.shape == (1051,) and bridge_obs.dtype == np.float32
    np.testing.assert_allclose(bridge_obs, reference, atol=1e-5, rtol=0.0)
    assert float(np.max(np.abs(bridge_obs - reference))) < 1e-5


def test_1051_observation_history_init_and_layout_slices():
    """Missing history is zero-padded at the oldest end (training _obs_buffer zero-init)."""
    layout = _training_layout()
    spec = layout.ARM_AWARE_V2_LAYOUT
    frame = np.arange(62, dtype=np.float32) * 0.01
    zeros_priv = np.zeros(3)
    common = {
        "height_scan_hits_z": np.zeros(300),
        "root_z": 0.0,
        "root_com_lin_vel_b": zeros_priv,
        "foot_clearance": np.zeros(4),
        "feet_contact": np.zeros(4),
        "terrain_flat_one_hot": np.array([1.0, 0.0]),
        "contact_forces_19": np.zeros(19),
        "applied_torque": np.zeros(12),
        "stiffness": 0.0,
        "damping": 0.0,
        "physics_parameters": zeros_priv,
        "delta_mass": 0.0,
        "arm_contact_forces": np.zeros(2),
    }
    obs = lb.arm_aware_observation(frame=frame, history=[np.full(62, 0.5)], **common)
    hist = obs[spec.proprio_history_slice].reshape(10, 62)
    np.testing.assert_allclose(hist[0], frame, atol=1e-6)
    np.testing.assert_allclose(hist[1], 0.5, atol=1e-6)
    np.testing.assert_allclose(hist[2:], 0.0, atol=1e-7)
    np.testing.assert_allclose(obs[spec.critic_proprio_slice], frame, atol=1e-6)


def test_teacher_env_wires_bridge_flags_and_fixed_dcpc_order():
    src = (
        _ROOT / "policy/manipulation/skills/articulated_open/teacher_env.py"
    ).read_text(encoding="utf-8")
    assert "legacy_bridge: bool = False" in src
    assert "bridge_flags: Mapping[str, Any] | None = None" in src
    assert "CERBERUS_LEGACY_BRIDGE" in src
    assert "bridge_dcpc(pos_goal, pos_cur, jac, fix_order=self.bridge_flags.fix_dcpc_order)" in src
    assert "dcpc_message(pos_cur, pos_goal" not in src
    assert "self._leg_scheduler = LegRateScheduler(control_dt)" in src
    assert "self._arm_rate_limiter.step(" in src
    assert "apply_arm_occlusion_mask(scan, arm_by_name)" in src
    assert "self._bleg_depth_train.stack()" in src
    assert "leg_bridge.FrozenLegBridge(" not in src  # imported symbol used directly
