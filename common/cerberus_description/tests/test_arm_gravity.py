"""Arm gravity compensation: torque model, robot-config switch, and apply guard (CPU)."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from common.cerberus_description import go2_arx5_spec as spec
from policy.locomotion.tasks.whole_body_v1 import gravity, static_hold

_ROOT = Path(__file__).resolve().parents[3]


def _quat_xyzw(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return torch.tensor(
        [[sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
          cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]],
        dtype=torch.float64,
    )


def _pose_batch(n: int = 8):
    gen = torch.Generator().manual_seed(11)
    arm = torch.rand((n, 6), dtype=torch.float64, generator=gen) * 2.0 - 1.0
    arm[:, 1] = 0.4 + 2.0 * torch.rand((n,), dtype=torch.float64, generator=gen)
    arm[:, 2] = 0.4 + 2.0 * torch.rand((n,), dtype=torch.float64, generator=gen)
    roll = 0.4 * (2.0 * torch.rand((n,), dtype=torch.float64, generator=gen) - 1.0)
    pitch = 0.4 * (2.0 * torch.rand((n,), dtype=torch.float64, generator=gen) - 1.0)
    quat = torch.cat([_quat_xyzw(float(r), float(p), 0.0) for r, p in zip(roll, pitch)], dim=0)
    return arm, roll, pitch, quat


def test_default_switch_is_on_and_validates():
    assert spec.ARM_GRAVITY_COMPENSATION.arm_gravity_compensation == "on"
    assert spec.arm_gravity_compensation_enabled() is True
    off = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="off")
    assert spec.arm_gravity_compensation_enabled(off) is False
    with pytest.raises(ValueError, match="arm_gravity_compensation"):
        spec.arm_gravity_compensation_enabled(replace(off, arm_gravity_compensation="maybe"))
    with pytest.raises(ValueError, match="torque_share_max"):
        spec.arm_gravity_compensation_enabled(replace(off, torque_share_max=0.0))


def test_active_rule_from_body_configs_and_switch_off():
    import copy

    from policy.locomotion.tasks.whole_body_v1 import config as body_config

    for name in ("joint_body_v1", "joint_body_v2", "joint_body_v3", "joint_body_v4"):
        cfg = body_config.load_config(name)
        assert spec.arm_gravity_compensation_active(cfg) is False, name
    precise_path = (
        _ROOT / "policy/locomotion/tasks/precise_body_v1/configs/precise_body_v1.yaml"
    )
    precise = body_config.load_config(precise_path)
    assert precise["switches"]["arm_driver"] == "replay"
    assert spec.arm_gravity_compensation_active(precise) is True
    separate = body_config.load_config("separate_body_v1")
    assert separate["switches"]["arm_driver"] == "random"
    assert spec.arm_gravity_compensation_active(separate) is True
    # Joint and separate bodies with the precise (replayed) arm give the same answer.
    joint_precise = copy.deepcopy(body_config.load_config("joint_body_v3"))
    joint_precise["switches"]["arm_driver"] = "replay"
    separate_precise = copy.deepcopy(separate)
    separate_precise["switches"]["arm_driver"] = "replay"
    assert (
        spec.arm_gravity_compensation_active(joint_precise)
        is spec.arm_gravity_compensation_active(separate_precise)
        is True
    )
    off = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="off")
    for cfg in (precise, separate, joint_precise, separate_precise):
        assert spec.arm_gravity_compensation_active(cfg, cfg=off) is False
    with pytest.raises(ValueError, match="unknown arm_driver"):
        spec.arm_gravity_compensation_active("teleport")


def test_arm_torques_match_static_hold_without_payload():
    arm, roll, pitch, quat = _pose_batch(8)
    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    ours = gravity.arm_gravity_torques(arm, torch.zeros((8, 2), dtype=torch.float64), quat, cfg=cfg)
    ref = static_hold.static_hold(
        torch.full((8,), 0.31, dtype=torch.float64), roll, pitch, arm, 0.0
    )["arm_torque_nm"]
    assert torch.allclose(ours, ref, atol=1e-6, rtol=1e-6)


def test_gripper_link_masses_are_included(tmp_path: Path):
    arm, _, _, quat = _pose_batch(2)
    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    closed = gravity.arm_gravity_torques(arm, torch.zeros((2, 2), dtype=torch.float64), quat, cfg=cfg)
    asymmetric = gravity.arm_gravity_torques(
        arm, torch.tensor([[0.044, 0.0], [0.044, 0.0]], dtype=torch.float64), quat, cfg=cfg
    )
    assert float((asymmetric - closed).abs().max()) > 1e-4
    urdf_text = gravity.DEFAULT_URDF.read_text(encoding="utf-8")
    patched = re.sub(
        r'(<link name="link[78]">.*?<mass value=")[^"]+(")',
        r"\g<1>0.0\2",
        urdf_text,
        flags=re.DOTALL,
    )
    assert patched != urdf_text
    no_fingers = tmp_path / "no_fingers.urdf"
    no_fingers.write_text(patched, encoding="utf-8")
    without = gravity.arm_gravity_torques(
        arm, torch.zeros((2, 2), dtype=torch.float64), quat, cfg=cfg, urdf_path=no_fingers
    )
    assert float((closed - without).abs().max()) > 1e-3


def test_gravity_torques_are_capped_by_config_share():
    arm, _, _, quat = _pose_batch(4)
    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on", torque_share_max=0.05)
    tau = gravity.arm_gravity_torques(arm, torch.zeros((4, 2), dtype=torch.float64), quat, cfg=cfg)
    limits = torch.tensor(
        [spec.ARX5_ACTUATOR_GAINS[j].effort_limit * 0.05 for j in spec.ARX5_ARM_JOINTS],
        dtype=torch.float64,
    )
    assert bool((tau.abs() <= limits + 1e-9).all())


def test_switch_off_is_a_noop_before_touching_the_robot():
    class _RaisingRobot:
        def __getattr__(self, name):
            raise AssertionError(f"switch off touched robot.{name}")

    off = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="off")
    gravity.apply_arm_gravity_compensation(_RaisingRobot(), [0, 1, 2, 3, 4, 5], cfg=off)
    on = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    with pytest.raises(AssertionError):
        gravity.apply_arm_gravity_compensation(_RaisingRobot(), [0, 1, 2, 3, 4, 5], cfg=on)


class _TargetCommand:
    """Real Lab 3.0 ActuatorTargetCommand signature (keyword-only)."""

    def __init__(self, n: int = 3, total_joints: int = 20):
        self.calls: list[dict] = []
        self.effort = torch.zeros((n, total_joints), dtype=torch.float32)

    def set_effort_index(self, *, value, joint_ids=None, env_ids=None, full_data=False) -> None:
        value_t = torch.as_tensor(value).clone()
        self.calls.append(
            {"value": value_t, "joint_ids": joint_ids, "env_ids": env_ids, "full_data": full_data}
        )
        if env_ids is None:
            cols = torch.arange(self.effort.shape[1]) if joint_ids is None else torch.as_tensor(joint_ids)
            if value_t.shape == (self.effort.shape[0], cols.numel()):
                self.effort[:, cols] = value_t


def _fake_robot(n: int = 3):
    arm_q = torch.tensor([[0.1, 1.2, 1.3, -0.2, 0.0, 0.05]] * n, dtype=torch.float32)
    joint_pos = torch.zeros((n, 20), dtype=torch.float32)
    joint_pos[:, 12:18] = arm_q
    target = _TargetCommand(n)
    robot = SimpleNamespace(
        joint_names=[
            "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
            "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
            "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
            *spec.ARX5_ARM_JOINTS, *spec.GRIPPER_JOINT_NAMES,
        ],
        data=SimpleNamespace(
            joint_pos=joint_pos,
            root_quat_w=torch.tensor([[0.0, 0.0, 0.0, 1.0]] * n, dtype=torch.float32),
        ),
        actuators=SimpleNamespace(target_command=target),
    )
    return robot, target, arm_q


def test_apply_uses_lab3_effort_target_signature_and_matches_model():
    robot, target, arm_q = _fake_robot()
    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    ids = torch.tensor([12, 13, 14, 15, 16, 17], dtype=torch.long)
    gravity.apply_arm_gravity_compensation(robot, ids, cfg=cfg)
    assert len(target.calls) == 1
    call = target.calls[0]
    assert call["joint_ids"].tolist() == ids.tolist()
    assert call["env_ids"] is None
    expected = gravity.arm_gravity_torques(
        arm_q.double(), torch.zeros((3, 2), dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64), cfg=cfg,
    ).to(torch.float32)
    assert torch.allclose(call["value"], expected, atol=1e-5, rtol=1e-5)


def test_apply_falls_back_to_deprecated_effort_writer():
    calls = []

    class _OldRobot:
        joint_names = [*spec.ARX5_ARM_JOINTS, *spec.GRIPPER_JOINT_NAMES]
        data = SimpleNamespace(
            joint_pos=torch.zeros(2, 8),
            root_quat_w=torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2),
        )

        def set_joint_effort_target(self, target, joint_ids=None, env_ids=None):
            calls.append((torch.as_tensor(target).clone(), joint_ids, env_ids))

    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    gravity.apply_arm_gravity_compensation(_OldRobot(), [0, 1, 2, 3, 4, 5], cfg=cfg)
    assert len(calls) == 1 and calls[0][0].shape == (2, 6)


def test_switch_is_read_live_from_robot_config_for_both_bodies(monkeypatch):
    robot, target, _ = _fake_robot()
    off = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="off")
    on = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    ids = [12, 13, 14, 15, 16, 17]

    monkeypatch.setattr(spec, "ARM_GRAVITY_COMPENSATION", off)
    gravity.apply_arm_gravity_compensation(robot, ids)
    assert target.calls == []

    monkeypatch.setattr(spec, "ARM_GRAVITY_COMPENSATION", on)
    gravity.apply_arm_gravity_compensation(robot, ids)
    assert len(target.calls) == 1

    # Clear writes zero effort targets, all envs or a subset, with the Lab 3.0 signature.
    gravity.clear_arm_gravity_compensation(robot, ids)
    assert torch.count_nonzero(target.calls[-1]["value"]) == 0
    gravity.clear_arm_gravity_compensation(robot, ids, env_ids=torch.tensor([0, 2]))
    assert target.calls[-1]["env_ids"].tolist() == [0, 2]
    assert torch.count_nonzero(target.calls[-1]["value"]) == 0
    assert gravity.effort_target_values(robot, ids).shape == (3, 6)

    # Config guard: the task configs do not duplicate the switch; both env sides call one helper.
    from policy.locomotion.tasks.whole_body_v1 import config as body_config

    for name in ("joint_body_v3", "joint_body_v4", "separate_body_v1"):
        cfg = body_config.load_config(name)
        assert "arm_gravity_compensation" not in cfg.get("switches", {})
        assert "arm_gravity_compensation" not in cfg.get("robot", {})
        assert "arm_gravity" not in cfg
    wb = (_ROOT / "policy/locomotion/plugins/jeplo_lab3/env/tasks/whole_body_env.py").read_text()
    pb = (_ROOT / "policy/locomotion/plugins/jeplo_lab3/env/tasks/precise_body_env.py").read_text()
    assert "arm_gravity_compensation_active(self._arm_driver)" in wb
    assert "if self._arm_gravity_active:" in wb
    assert "arm_gravity.apply_arm_gravity_compensation(" in wb
    assert "self._arm_joint_ids_t" in wb
    assert "arm_gravity.clear_arm_gravity_compensation(" in wb
    assert "def _apply_action" not in pb  # PreciseBodyEnv inherits the whole-body hook
    assert "class PreciseBodyEnv(WholeBodyEnv)" in pb


def test_payload_and_scale_match_unclipped_point_load_model():
    arm, _, _, quat = _pose_batch(4)
    fingers = torch.zeros((4, 2), dtype=torch.float64)
    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    limits = torch.tensor(
        [spec.ARX5_ACTUATOR_GAINS[j].effort_limit for j in spec.ARX5_ARM_JOINTS], dtype=torch.float64
    ) * cfg.torque_share_max
    expected = gravity.arm_point_load_torques(arm, fingers, quat, 0.6).clamp(-limits, limits)
    tau = gravity.arm_gravity_torques(arm, fingers, quat, payload_kg=0.6, cfg=cfg)
    assert torch.allclose(tau, expected, atol=1e-6, rtol=1e-6)

    scale = torch.tensor([0.0, 0.25, 0.5, 1.0], dtype=torch.float64)
    expected_scaled = (gravity.arm_point_load_torques(arm, fingers, quat, 0.6) * scale.unsqueeze(-1)).clamp(
        -limits, limits
    )
    tau_scaled = gravity.arm_gravity_torques(
        arm, fingers, quat, payload_kg=0.6, scale=scale, cfg=cfg
    )
    assert torch.allclose(tau_scaled, expected_scaled, atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(tau_scaled[0]) == 0


def test_per_row_payload_and_invalid_values():
    arm, _, _, quat = _pose_batch(4)
    fingers = torch.zeros((4, 2), dtype=torch.float64)
    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    payloads = torch.tensor([0.0, 0.2, 0.4, 0.6], dtype=torch.float64)
    tau = gravity.arm_gravity_torques(arm, fingers, quat, payload_kg=payloads, cfg=cfg)
    for i, kg in enumerate(payloads.tolist()):
        single = gravity.arm_gravity_torques(
            arm[i : i + 1], fingers[i : i + 1], quat[i : i + 1], payload_kg=kg, cfg=cfg
        )
        assert torch.allclose(tau[i : i + 1], single, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="payload_kg"):
        gravity.arm_gravity_torques(arm, fingers, quat, payload_kg=-0.1, cfg=cfg)
    with pytest.raises(ValueError, match="scale"):
        gravity.arm_gravity_torques(arm, fingers, quat, scale=-1.0, cfg=cfg)
    with pytest.raises(ValueError, match="payload_kg"):
        gravity.arm_gravity_torques(arm, fingers, quat, payload_kg=torch.zeros(2), cfg=cfg)


def test_apply_forwards_per_robot_payload_and_scale():
    robot, target, arm_q = _fake_robot(3)
    cfg = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="on")
    ids = torch.tensor([12, 13, 14, 15, 16, 17], dtype=torch.long)
    payload = torch.tensor([0.0, 0.3, 0.6], dtype=torch.float32)
    scale = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    gravity.apply_arm_gravity_compensation(
        robot, ids, payload_kg=payload, scale=scale, cfg=cfg
    )
    value = target.calls[-1]["value"]
    expected = gravity.arm_gravity_torques(
        arm_q.double(),
        torch.zeros((3, 2), dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3, dtype=torch.float64),
        payload_kg=payload.double(),
        scale=scale.double(),
        cfg=cfg,
    ).to(torch.float32)
    assert torch.allclose(value, expected, atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(value[2]) == 0


def test_policy_arm_gravity_switch_defaults_off_and_opts_in_v5():
    from policy.locomotion.tasks.whole_body_v1 import config as body_config

    v4 = body_config.load_config("joint_body_v4")
    v5 = body_config.load_config("joint_body_v5")
    assert spec.policy_arm_gravity_compensation(v4) is False
    assert spec.policy_arm_gravity_compensation(v5) is True
    assert spec.policy_arm_gravity_compensation(
        {"switches": {"arm_driver": "random", "arm_gravity_compensation": True}}
    ) is False
    off = replace(spec.ARM_GRAVITY_COMPENSATION, arm_gravity_compensation="off")
    assert spec.policy_arm_gravity_compensation(v5, cfg=off) is False
    with pytest.raises(TypeError):
        spec.policy_arm_gravity_compensation({"switches": {"arm_gravity_compensation": "yes"}})
