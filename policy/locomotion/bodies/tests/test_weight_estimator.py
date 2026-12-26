"""CPU tests for the payload weight estimator: closed-loop PD arm, limits, fade, per-robot reset."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from common.cerberus_description.go2_arx5_spec import ARX5_ACTUATOR_GAINS, ARX5_ARM_JOINTS


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


estimator_mod = _load(
    "_weight_estimator_under_test", _REPO / "policy/locomotion/bodies/weight_estimator.py"
)
gravity = _load(
    "_weight_estimator_test_gravity", _REPO / "policy/locomotion/tasks/whole_body_v1/gravity.py"
)

LIMIT = torch.tensor([ARX5_ACTUATOR_GAINS[n].effort_limit for n in ARX5_ARM_JOINTS], dtype=torch.float32)
KP = torch.tensor([ARX5_ACTUATOR_GAINS[n].stiffness for n in ARX5_ARM_JOINTS], dtype=torch.float32)
KD = torch.tensor([ARX5_ACTUATOR_GAINS[n].damping for n in ARX5_ARM_JOINTS], dtype=torch.float32)
# Pose with a clear payload signal on several joints and room under the torque limits at 0.6 kg.
POSE = torch.tensor(
    [[0.09705376625061035, 2.4815590381622314, 2.538084030151367, 0.17675137519836426,
      -0.13268697261810303, 0.5359961986541748]],
    dtype=torch.float32,
)
QUAT = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
HOLD = torch.full((1, 2), 0.020)  # 4 cm object between the fingers
EMPTY = torch.zeros(1, 2)
OPEN = torch.full((1, 2), 0.044)


def _cfg(**overrides):
    base = {
        "enabled": True,
        "max_kg": 0.8,
        "filter_time_s": 0.35,
        "max_rate_kg_s": 0.6,
        "arm_slow_rad_s": 0.2,
        "gripper_closed_min_m": 0.002,
        "gripper_closed_below_m": 0.040,
        "gripper_open_above_m": 0.042,
    }
    base.update(overrides)
    return estimator_mod.WeightEstimatorConfig(**base)


def _help_torque(q, fingers, quat, kg, scale=1.0):
    tau = gravity.arm_point_load_torques(q, fingers, quat, 0.0)
    tau = tau + float(kg) * (
        gravity.arm_point_load_torques(q, fingers, quat, 1.0) - tau
    )
    return (scale * tau).clamp(-0.8 * LIMIT, 0.8 * LIMIT)


def _closed_loop(weight_kg: float, *, steps: int = 400, dt: float = 0.02, inertia: float = 0.3,
                 estimator=None, q_des=POSE, fingers=HOLD):
    """Simple 6-DOF PD arm whose applied torque (with help) feeds the estimator, as in the simulator."""
    est = estimator_mod.WeightEstimator(_cfg()) if estimator is None else estimator
    q = q_des.clone()
    qd = torch.zeros_like(q)
    tau_prev = _help_torque(q, fingers, QUAT, 0.0)
    history = []
    for _ in range(steps):
        kg, scale = est.update_values(
            arm_q=q, arm_vel=qd, finger_q=fingers, base_quat=QUAT, motor_torque=tau_prev, dt=dt
        )
        history.append(float(kg))
        help_tau = _help_torque(q, fingers, QUAT, float(kg), float(scale))
        tau_applied = (KP * (q_des - q) - KD * qd + help_tau).clamp(-LIMIT, LIMIT)
        tau_true = gravity.arm_point_load_torques(q, fingers, QUAT, weight_kg)
        sub = 10
        h = dt / sub
        for _ in range(sub):
            acc = (tau_applied - tau_true - 0.5 * torch.sign(qd) * qd.square()) / inertia
            qd = qd + acc * h
            q = q + qd * h
        tau_prev = tau_applied
    return est, torch.tensor(history), q, qd


def test_config_switch_off_by_default():
    cfg = estimator_mod.load_config()
    assert cfg.enabled is False
    est = estimator_mod.WeightEstimator(cfg)
    kg, scale = est.update_values(
        arm_q=POSE, arm_vel=torch.zeros_like(POSE), finger_q=HOLD, base_quat=QUAT,
        motor_torque=gravity.arm_point_load_torques(POSE, HOLD, QUAT, 0.0), dt=0.02,
    )
    assert torch.all(kg == 0.0) and torch.all(scale == 1.0)


@pytest.mark.parametrize("weight_kg", [0.1, 0.3, 0.6])
def test_closed_loop_converges_without_shaking(weight_kg):
    est, history, q, qd = _closed_loop(weight_kg)
    assert abs(history[-1] - weight_kg) < 0.02
    tail = history[-50:]
    assert max(tail) - min(tail) < 0.01
    # The arm itself settles (no shaking) and the hand does not keep drifting.
    assert float(qd.abs().max()) < 0.01
    assert float((q - POSE).abs().max()) < 0.05


def test_empty_closed_hand_stays_near_zero():
    est, history, q, qd = _closed_loop(0.0)
    assert abs(history[-1]) < 0.01
    assert max(abs(v) for v in history) < 0.01


def test_empty_gripper_never_switches_on():
    est = estimator_mod.WeightEstimator(_cfg())
    q = POSE
    tau_arm = gravity.arm_point_load_torques(q, EMPTY, QUAT, 0.0)
    tau_unit = gravity.arm_point_load_torques(q, EMPTY, QUAT, 1.0) - tau_arm
    for _ in range(300):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=EMPTY, base_quat=QUAT,
            motor_torque=tau_arm + 0.3 * tau_unit, dt=0.02,
        )
    assert float(kg) == 0.0


@pytest.mark.parametrize(
    "object_name,width_m",
    [
        ("tomato_soup_can", 0.068),  # scenes.OBJECT_SPECS grasp_width_m
        ("sugar_box", 0.038),
        ("dex_cube", 0.040),  # layout.CUBE_SIZE
        ("thin_handle", 0.016),  # drawer handle stand-in (handle width is not in the repo)
    ],
)
def test_holds_for_each_skill_object_grasp_width(object_name, width_m):
    fingers = torch.full((1, 2), width_m / 2.0)
    assert float(fingers.min()) > 0.0
    est = estimator_mod.WeightEstimator(_cfg())
    q = POSE
    tau_arm = gravity.arm_point_load_torques(q, fingers, QUAT, 0.0)
    tau_unit = gravity.arm_point_load_torques(q, fingers, QUAT, 1.0) - tau_arm
    for _ in range(600):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=fingers, base_quat=QUAT,
            motor_torque=tau_arm + 0.3 * tau_unit, dt=0.02,
        )
    assert abs(float(kg) - 0.3) < 0.01, object_name
    # Slip out and close empty: the estimate fades to zero instead of holding a stale weight.
    tau_empty = gravity.arm_point_load_torques(q, EMPTY, QUAT, 0.0)
    for _ in range(300):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=EMPTY, base_quat=QUAT,
            motor_torque=tau_empty, dt=0.02,
        )
    assert float(kg) < 0.005, object_name


def test_no_self_feeding_at_static_equilibrium():
    # Static equilibrium with total motor torque arm + payload and the help already in that torque.
    cfg = _cfg()
    est = estimator_mod.WeightEstimator(cfg)
    weight = 0.3
    q = POSE
    tau_arm = gravity.arm_point_load_torques(q, HOLD, QUAT, 0.0)
    tau_unit = gravity.arm_point_load_torques(q, HOLD, QUAT, 1.0) - tau_arm
    tau_total = tau_arm + weight * tau_unit
    for _ in range(600):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=HOLD, base_quat=QUAT,
            motor_torque=tau_total, dt=0.02,
        )
    assert abs(float(kg) - weight) < 0.005
    # Feeding the same total torque for longer must not let the estimate creep past the truth.
    for _ in range(600):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=HOLD, base_quat=QUAT,
            motor_torque=tau_total, dt=0.02,
        )
    assert abs(float(kg) - weight) < 0.005


def test_range_and_rate_limits():
    cfg = _cfg(max_kg=0.8, max_rate_kg_s=0.6)
    est = estimator_mod.WeightEstimator(cfg)
    q = POSE
    tau_arm = gravity.arm_point_load_torques(q, HOLD, QUAT, 0.0)
    tau_unit = gravity.arm_point_load_torques(q, HOLD, QUAT, 1.0) - tau_arm
    # A heavy load saturates at max_kg and moves no faster than max_rate_kg_s per step.
    tau_heavy = tau_arm + 2.5 * tau_unit
    dt = 0.02
    prev = 0.0
    for _ in range(400):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=HOLD, base_quat=QUAT,
            motor_torque=tau_heavy, dt=dt,
        )
        val = float(kg)
        assert 0.0 <= val <= cfg.max_kg + 1e-6
        assert abs(val - prev) <= cfg.max_rate_kg_s * dt + 1e-5
        prev = val
    assert abs(prev - cfg.max_kg) < 1e-3
    # A negative extra torque clips to zero.
    tau_up = tau_arm - 0.6 * tau_unit
    est2 = estimator_mod.WeightEstimator(_cfg())
    zero, _ = est2.update_values(
        arm_q=q, arm_vel=torch.zeros_like(q), finger_q=HOLD, base_quat=QUAT,
        motor_torque=tau_up, dt=dt,
    )
    assert float(zero) == 0.0


def test_fade_when_gripper_opens():
    est = estimator_mod.WeightEstimator(_cfg())
    q = POSE
    tau_arm = gravity.arm_point_load_torques(q, HOLD, QUAT, 0.0)
    tau_unit = gravity.arm_point_load_torques(q, HOLD, QUAT, 1.0) - tau_arm
    for _ in range(300):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=HOLD, base_quat=QUAT,
            motor_torque=tau_arm + 0.3 * tau_unit, dt=0.02,
        )
    assert abs(float(kg) - 0.3) < 0.01
    # Gripper opens: residual torque still reads light, but the estimate fades to zero.
    dt = 0.02
    prev = float(kg)
    for _ in range(250):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=OPEN, base_quat=QUAT,
            motor_torque=tau_arm + 0.3 * tau_unit, dt=dt,
        )
        val = float(kg)
        assert val <= prev + 1e-6
        assert prev - val <= 0.6 * dt + 1e-5
        prev = val
    assert prev < 0.005


def test_frozen_when_arm_moves_fast_or_gripper_half_open():
    est = estimator_mod.WeightEstimator(_cfg())
    q = POSE
    tau_arm = gravity.arm_point_load_torques(q, HOLD, QUAT, 0.0)
    tau_unit = gravity.arm_point_load_torques(q, HOLD, QUAT, 1.0) - tau_arm
    for _ in range(300):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=HOLD, base_quat=QUAT,
            motor_torque=tau_arm + 0.3 * tau_unit, dt=0.02,
        )
    held = float(kg)
    assert abs(held - 0.3) < 0.01
    fast = torch.full_like(q, 1.0)
    for _ in range(100):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=fast, finger_q=HOLD, base_quat=QUAT,
            motor_torque=tau_arm + 0.6 * tau_unit, dt=0.02,
        )
    assert abs(float(kg) - held) < 1e-6
    half = torch.full_like(HOLD, 0.041)
    for _ in range(100):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=half, base_quat=QUAT,
            motor_torque=tau_arm + 0.6 * tau_unit, dt=0.02,
        )
    assert abs(float(kg) - held) < 1e-6


def test_reset_clears_only_single_robots():
    cfg = _cfg()
    est = estimator_mod.WeightEstimator(cfg)
    batch = 3
    q = POSE.expand(batch, -1).contiguous()
    quat = QUAT.expand(batch, -1).contiguous()
    fingers = HOLD.expand(batch, -1).contiguous()
    tau_arm = gravity.arm_point_load_torques(q, fingers, quat, 0.0)
    tau_unit = gravity.arm_point_load_torques(q, fingers, quat, 1.0) - tau_arm
    weights = torch.tensor([0.1, 0.3, 0.6])
    motor = tau_arm + weights[:, None] * tau_unit
    for _ in range(400):
        kg, _ = est.update_values(
            arm_q=q, arm_vel=torch.zeros_like(q), finger_q=fingers, base_quat=quat,
            motor_torque=motor, dt=0.02,
        )
    assert torch.allclose(kg, weights, atol=0.01)
    before = kg.clone()
    est.reset([1])
    # Robot 1 lost its load on reset; the other two still hold theirs.
    motor_after = motor.clone()
    motor_after[1] = tau_arm[1]
    kg, _ = est.update_values(
        arm_q=q, arm_vel=torch.zeros_like(q), finger_q=fingers, base_quat=quat,
        motor_torque=motor_after, dt=0.02,
    )
    assert abs(float(kg[1])) < 1e-6
    assert torch.allclose(kg[[0, 2]], before[[0, 2]], atol=1e-6)
    est.reset()
    kg, _ = est.update_values(
        arm_q=q, arm_vel=torch.zeros_like(q), finger_q=fingers, base_quat=quat,
        motor_torque=tau_arm, dt=0.02,
    )
    assert torch.all(kg == 0.0)


def test_update_reads_robot_state_and_rejects_missing_gripper():
    data = SimpleNamespace(
        joint_pos=torch.cat([torch.zeros(2, 2), POSE.expand(2, -1), HOLD.expand(2, -1)], dim=-1),
        joint_vel=torch.zeros(2, 10),
        applied_torque=torch.zeros(2, 10),
        root_quat_w=QUAT.expand(2, -1).contiguous(),
    )
    names = ("leg1", "leg2", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8")
    robot = SimpleNamespace(data=data, joint_names=names)
    est = estimator_mod.WeightEstimator(_cfg())
    kg, scale = est.update(robot, [2, 3, 4, 5, 6, 7], 0.02)
    assert kg.shape == (2,) and scale.shape == (2,)
    bad = SimpleNamespace(data=data, joint_names=names[:8])
    with pytest.raises(ValueError, match="gripper"):
        estimator_mod.WeightEstimator(_cfg()).update(bad, [2, 3, 4, 5, 6, 7], 0.02)
