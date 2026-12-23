"""CPU tests for the S19 lab recipe: Lab weights, synthetic-pose reward terms, stage skip, pinned base.

Simulator-only behaviour (offsets on real transforms, Lab ManagerBasedRLEnv construction) is
UNTESTED IN SIMULATOR and covered by scripts/probe_p1_drawer_reward.py on the GPU box."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.skills.articulated_open import env_cfg, teacher_env
from policy.manipulation.skills.articulated_open import rewards as rw
from policy.manipulation.skills.articulated_open.stages import load_stage_machine


def _quat_mat(q_xyzw) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def test_lab_arm_actuator_velocity_limit_and_soft_pos_limits_mapping():
    from dataclasses import dataclass, field

    from common.cerberus_description import go2_arx5_spec as spec

    assert env_cfg.LAB_ARM_JOINT_VELOCITY_LIMIT_RAD_S == 0.3
    assert env_cfg.LAB_SOFT_JOINT_POS_LIMIT_FACTOR == 0.9

    @dataclass
    class FakeActuator:
        joint_velocity_limit: float | None = None

    @dataclass
    class FakeRobot:
        actuators: dict = field(default_factory=dict)

        def replace(self, **changes):
            return FakeRobot(actuators=changes.get("actuators", self.actuators))

    actuators = {f"arx5_{j}": FakeActuator() for j in spec.ARX5_ARM_JOINTS}
    actuators["base_legs"] = FakeActuator()
    actuators["arx5_gripper"] = FakeActuator()
    robot = FakeRobot(actuators=actuators)
    out = env_cfg.with_arm_joint_velocity_limit(robot, 0.3)
    assert out is not robot
    for j in spec.ARX5_ARM_JOINTS:
        assert out.actuators[f"arx5_{j}"].joint_velocity_limit == 0.3
        assert robot.actuators[f"arx5_{j}"].joint_velocity_limit is None  # no shared mutation
    assert out.actuators["base_legs"].joint_velocity_limit is None
    assert out.actuators["arx5_gripper"].joint_velocity_limit is None
    # Missing arm groups is a config bug, not silently ignored.
    with pytest.raises(ValueError, match="arx5_"):
        env_cfg.with_arm_joint_velocity_limit(FakeRobot(actuators={}), 0.3)
    # Lab's implicit actuator kernel publishes velocity_limit into soft_joint_vel_limits.
    kernels = (
        Path(__file__).resolve().parents[5]
        / "data/ref/IsaacLab-v3.0.0/source/isaaclab/isaaclab/actuators/actuator_kernels.py"
    ).read_text(encoding="utf-8")
    assert "soft_velocity_limit[env_id, joint_id] = velocity_limit[env_id, batch_joint_id]" in kernels


def test_lab_reward_params_thresholds_match_franka_cabinet_source():
    assert rw.APPROACH_THRESHOLD_M == 0.20
    assert rw.GRASP_THRESHOLD_M == 0.03
    assert rw.GRIPPER_OFFSET_M == 0.044  # ARX5 open travel; Lab Franka override uses 0.04
    assert rw.GRIPPER_OPEN_M == 0.044
    assert rw.MULTI_STAGE_OPEN_M == (0.01, 0.20, 0.30)
    assert rw.SUCCESS_THRESHOLD_M == 0.30
    root = Path(__file__).resolve().parents[5]
    franka = (
        root / "data/ref/IsaacLab-v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/cabinet/config/franka/joint_pos_env_cfg.py"
    ).read_text(encoding="utf-8")
    cabinet = (
        root / "data/ref/IsaacLab-v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/cabinet/cabinet_env_cfg.py"
    ).read_text(encoding="utf-8")
    assert '["offset"] = 0.04' in franka
    assert '["open_joint_pos"] = 0.04' in franka
    assert '["panda_joint.*"]' in franka
    assert 'approach_ee_handle = RewTerm(func=mdp.approach_ee_handle, weight=2.0, params={"threshold": 0.2})' in cabinet
    assert '"threshold": 0.03' in cabinet
    assert '"success_threshold": 0.30' in cabinet
    assert 'self.scene.robot.soft_joint_pos_limit_factor = 0.9' in franka
    assert 'actuators["panda_arm"].joint_velocity_limit = 0.3' in franka


def test_drawer_camera_specs_are_224_rgb_tiled_cameras():
    specs = env_cfg.drawer_camera_specs()
    assert set(specs) == {"wrist_cam", "global_cam"}
    for spec in specs.values():
        assert spec["height"] == spec["width"] == 224
        assert spec["data_types"] == ["rgb"]
        assert spec["convention"] == "ros"
        norm = float(np.linalg.norm(spec["rot"]))
        assert norm == pytest.approx(1.0, abs=1e-6)
    assert specs["wrist_cam"]["prim_path"].endswith("/link5/wrist_cam")
    assert specs["wrist_cam"]["pos"] == pytest.approx((0.0, 0.0, 0.190026), abs=1e-4)
    assert specs["wrist_cam"]["parent_link"] == "link5"
    assert specs["global_cam"]["prim_path"] == "{ENV_REGEX_NS}/Robot/Geometry/base/front_cam"
    assert specs["global_cam"]["parent_link"] == "base"
    assert specs["global_cam"]["pos"] == pytest.approx((0.32715, -0.00003, 0.04297))
    # Global camera optical +Z points along the robot body's +X axis.
    forward = np.array([1.0, 0.0, 0.0])
    eye_q = specs["global_cam"]["rot"]
    optical_z = np.array(
        [
            2 * (eye_q[0] * eye_q[2] + eye_q[3] * eye_q[1]),
            2 * (eye_q[1] * eye_q[2] - eye_q[3] * eye_q[0]),
            1 - 2 * (eye_q[0] ** 2 + eye_q[1] ** 2),
        ]
    )
    # quaternion (x,y,z,w): R[:,2] = (2xz+2yw, 2yz-2xw, 1-2x^2-2y^2)
    np.testing.assert_allclose(optical_z, forward, atol=1e-6)


def test_fixed_room_camera_is_rejected_as_a_policy_input():
    from common.cerberus_description.sensors.arm_camera_config import validate_policy_cameras

    with pytest.raises(ValueError, match="not attached to the robot"):
        validate_policy_cameras(
            {"global_cam": {"prim_path": "{ENV_REGEX_NS}/GlobalCam", "parent_link": None}}
        )


def test_lab_reward_weights_match_reference_franka_task():
    assert env_cfg.LAB_REWARD_WEIGHTS == {
        "approach_ee_handle": 2.0,
        "align_ee_handle": 0.5,
        "approach_gripper_handle": 5.0,
        "align_grasp_around_handle": 0.125,
        "grasp_handle": 0.5,
        "open_drawer_bonus": 7.5,
        "multi_stage_open_drawer": 1.0,
        "action_rate_l2": -0.05,
        "joint_vel": -5.0,
        "joint_pos_limits": -10.0,
        "joint_vel_limits": -100.0,
    }


def test_ee_frame_rotation_maps_arx5_to_lab_ee_convention():
    # ARX5 eef frame: x = approach, y = finger travel (left +y); Lab EE: z = approach, x = finger axis.
    rot = _quat_mat(env_cfg.EE_FRAME_ROT_XYZW)
    np.testing.assert_allclose(rot[:, 0], [0.0, -1.0, 0.0])  # EE x = -ARX5 y
    np.testing.assert_allclose(rot[:, 1], [0.0, 0.0, -1.0])  # EE y = -ARX5 z
    np.testing.assert_allclose(rot[:, 2], [1.0, 0.0, 0.0])  # EE z = ARX5 x
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-9)
    assert np.linalg.det(rot) == pytest.approx(1.0)


def _pose_inputs(tcp, r_ee, handle_pos, r_handle, q_finger, drawer_pos=0.35):
    left, right = tcp - q_finger * r_ee[:, 0], tcp + q_finger * r_ee[:, 0]
    handle_z = float(handle_pos[2])
    align_grasp = rw.align_grasp_around_handle(handle_z, left[2], right[2])
    return {
        "distance": float(np.linalg.norm(handle_pos - tcp)),
        "threshold": rw.APPROACH_THRESHOLD_M,
        "ee_x": r_ee[:, 0],
        "ee_z": r_ee[:, 2],
        "handle_x": r_handle[:, 0],
        "handle_y": r_handle[:, 1],
        "handle_z": handle_z,
        "left_z": float(left[2]),
        "right_z": float(right[2]),
        "offset": rw.GRIPPER_OFFSET_M,
        "gripper_joint_pos": np.array([q_finger, q_finger]),
        "open_joint_pos": rw.GRIPPER_OPEN_M,
        "drawer_pos": float(drawer_pos),
        "align_grasp": align_grasp,
        "is_graspable": align_grasp,
        "joint_vel": np.zeros(6),
        "action": np.zeros(10),
        "prev_action": np.zeros(10),
        "joint_pos": np.zeros(6),
        "soft_lower": np.full(6, -1.0),
        "soft_upper": np.full(6, 1.0),
        "soft_velocity_limit": np.full(6, 2.0),
        "soft_ratio": 1.0,
    }


def test_lab_terms_on_synthetic_poses_ideal_gt_5cm_gt_10cm_and_rotated_drops():
    # Handle frame: handle_x=(0,1,0), handle_y=(0,0,1) (vertical), handle_z=(1,0,0).
    r_handle = np.column_stack([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    handle_pos = np.array([0.5, 0.0, 0.5])
    r_ee = np.column_stack([-r_handle[:, 1], r_handle[:, 2], -r_handle[:, 0]])
    q_f = 0.015
    poses = {
        "ideal": _pose_inputs(handle_pos, r_ee, handle_pos, r_handle, q_f),
        "front_5cm": _pose_inputs(handle_pos + 0.05 * r_handle[:, 0], r_ee, handle_pos, r_handle, q_f),
        "away_10cm": _pose_inputs(handle_pos + 0.10 * r_handle[:, 0], r_ee, handle_pos, r_handle, q_f),
        "rotated_90": _pose_inputs(
            handle_pos, r_ee @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            handle_pos, r_handle, q_f,
        ),
    }
    positive_terms = (
        "approach_ee_handle",
        "align_ee_handle",
        "approach_gripper_handle",
        "align_grasp_around_handle",
        "grasp_handle",
        "open_drawer_bonus",
        "multi_stage_open_drawer",
    )
    weighted = {}
    for pose, inputs in poses.items():
        weighted[pose] = {}
        for term in positive_terms:
            raw = float(np.asarray(rw.term_from_inputs(term, inputs)))
            weighted[pose][term] = raw * env_cfg.LAB_REWARD_WEIGHTS[term]
        for penalty, term in (
            ("action_rate_l2", "action_rate_l2"),
            ("joint_vel", "joint_vel"),
            ("joint_pos_limits", "joint_pos_limits"),
            ("joint_vel_limits", "joint_vel_limits"),
        ):
            raw = float(np.asarray(rw.term_from_inputs(term, inputs)))
            assert raw == pytest.approx(0.0), (pose, penalty)
    assert all(v > 0.0 for v in weighted["ideal"].values())
    assert (
        weighted["ideal"]["approach_ee_handle"]
        > weighted["front_5cm"]["approach_ee_handle"]
        > weighted["away_10cm"]["approach_ee_handle"]
    )
    assert (
        weighted["ideal"]["align_ee_handle"]
        >= weighted["front_5cm"]["align_ee_handle"]
        >= weighted["away_10cm"]["align_ee_handle"]
    )
    assert (
        weighted["ideal"]["align_grasp_around_handle"]
        >= weighted["front_5cm"]["align_grasp_around_handle"]
        >= weighted["away_10cm"]["align_grasp_around_handle"]
    )
    # Rotating 90 deg about the approach axis turns the finger-separation axis horizontal: grasp terms drop.
    assert weighted["rotated_90"]["align_grasp_around_handle"] < weighted["ideal"]["align_grasp_around_handle"]
    assert weighted["rotated_90"]["approach_gripper_handle"] < weighted["ideal"]["approach_gripper_handle"]
    assert weighted["rotated_90"]["align_ee_handle"] < weighted["ideal"]["align_ee_handle"]
    assert weighted["ideal"]["align_grasp_around_handle"] == pytest.approx(env_cfg.LAB_REWARD_WEIGHTS["align_grasp_around_handle"])


def test_torch_mirror_covers_lab_terms():
    torch = pytest.importorskip("torch")
    inputs = {
        "distance": np.array([0.0, 0.05]),
        "threshold": 0.2,
        "ee_x": np.array([[0.0, 0.0, -1.0]] * 2),
        "ee_z": np.array([[0.0, -1.0, 0.0]] * 2),
        "handle_x": np.array([[0.0, 1.0, 0.0]] * 2),
        "handle_y": np.array([[0.0, 0.0, 1.0]] * 2),
        "handle_z": np.array([0.5, 0.5]),
        "left_z": np.array([0.515, 0.515]),
        "right_z": np.array([0.485, 0.485]),
        "offset": rw.GRIPPER_OFFSET_M,
        "gripper_joint_pos": np.array([[0.015, 0.015], [0.015, 0.015]]),
        "open_joint_pos": rw.GRIPPER_OPEN_M,
        "drawer_pos": np.array([0.35, 0.0]),
        "align_grasp": np.array([1.0, 1.0]),
        "is_graspable": np.array([1.0, 1.0]),
        "joint_vel": np.array([[0.5, -1.0, 0.0], [0.0, 0.0, 0.0]]),
        "action": np.array([[1.0, 0.0], [0.0, 0.0]]),
        "prev_action": np.array([[0.0, 0.0], [0.0, 0.0]]),
        "joint_pos": np.array([[0.5, -0.5, 0.0], [0.0, 0.0, 0.0]]),
        "soft_lower": np.array([-1.0, -1.0, 0.0]),
        "soft_upper": np.array([1.0, 1.0, 0.0]),
        "soft_velocity_limit": np.array([0.25, 0.25, 0.25]),
        "soft_ratio": 1.0,
    }
    for term in rw.LAB_TERM_NAMES:
        np_value = np.asarray(rw.term_from_inputs(term, inputs), dtype=np.float64)
        torch_inputs = {
            k: torch.as_tensor(v, dtype=torch.float32) if isinstance(v, np.ndarray) else v
            for k, v in inputs.items()
        }
        t_value = rw.torch_term_value(term, torch_inputs).detach().cpu().numpy()
        np.testing.assert_allclose(t_value, np_value, atol=1e-6, rtol=1e-5, err_msg=term)


def _advance(machine, stage_idx, frac, at_handle, closed, push_or_hook):
    flags = teacher_env.grasp_acquired_flags(
        np.array([at_handle]), np.array([closed]), task="drawer", push_or_hook=push_or_hook
    )
    state = {
        "ee_at_handle": bool(at_handle),
        "grasp_acquired": bool(flags[0]),
        "joint_fraction": float(frac),
        "open_threshold": 0.33,
    }
    for next_idx in range(1, len(machine.stages)):
        if stage_idx == next_idx - 1 and machine.stages[next_idx].entry_condition(state):
            stage_idx = next_idx
    return stage_idx


def test_stage_skip_grasp_gate_with_push_or_hook_off_vs_on():
    machine = load_stage_machine("drawer")
    # Lab baseline (push_or_hook OFF): approach reaches grasp_handle stage, but an open gripper
    # never acquires grasp, so pull/hold stages are unreachable even with fraction >= 33%.
    stage = 0
    for _ in range(5):
        stage = _advance(machine, stage, 0.4, True, False, False)
    assert machine.stage_names[stage] == "grasp_handle"
    stage = _advance(machine, stage, 0.4, True, True, False)
    stage = _advance(machine, stage, 0.4, True, True, False)
    assert machine.stage_names[stage] == "hold_1s"
    # With push_or_hook ON, an open gripper (closed=False) still reaches pull and hold stages:
    # grasp_acquired collapses to ee_at_handle, so the physical grasp stage is not required.
    stage = 0
    for _ in range(4):
        stage = _advance(machine, stage, 0.4, True, False, True)
    assert machine.stage_names[stage] == "hold_1s"


def test_leg_support_plan_pinned_base_builds_no_leg_policy_lidar_or_jepa():
    plan = teacher_env.leg_support_plan(True, "/some/onnx/dir", has_mid360=False)
    assert plan == {
        "leg_bridge": False,
        "mid360": False,
        "jepa_encoder": False,
        "leg_models": None,
    }
    floating = teacher_env.leg_support_plan(False, "/some/onnx/dir", has_mid360=False)
    assert floating == {
        "leg_bridge": True,
        "mid360": True,
        "jepa_encoder": True,
        "leg_models": "/some/onnx/dir",
    }
    assert teacher_env.leg_support_plan(False, "/some/onnx/dir", has_mid360=True)["mid360"] is False
    assert teacher_env.leg_support_plan(False, None)["leg_bridge"] is False
    # Recipe default pins the base.
    assert env_cfg.recipe_config()["pin_base"] is True


def _class_fields(tree: ast.Module, name: str) -> set[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            out = set()
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    out.add(stmt.target.id)
                elif isinstance(stmt, ast.Assign):
                    out.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
            return out
    raise AssertionError(f"class {name} not found")


def test_env_cfg_source_wires_lab_terms_events_and_gated_extra_switches():
    source = Path(env_cfg.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert {"robot_physics_material", "cabinet_physics_material", "reset_all", "reset_robot_joints"} <= _class_fields(tree, "EventCfg")
    reward_fields = _class_fields(tree, "RewardsCfg")
    assert {
        "approach_ee_handle",
        "align_ee_handle",
        "approach_gripper_handle",
        "align_grasp_around_handle",
        "grasp_handle",
        "open_drawer_bonus",
        "multi_stage_open_drawer",
        "action_rate_l2",
        "joint_vel",
        "joint_pos_limits",
        "joint_vel_limits",
        "stage_progress",
        "hold_bonus",
        "success_hold",
    } <= reward_fields
    # Lab terms are wired in _wire_lab_rewards; stage gating and success termination are behind switches.
    assert "cabinet_mdp.open_drawer_bonus" in source
    assert "cabinet_mdp.multi_stage_open_drawer" in source
    assert "lab_mdp.joint_pos_limits" in source
    assert 'if switches["success_termination"]:' in source
    assert 'if switches["stage_gating"]:' in source
    assert 'self.terminations.success = DoneTerm(' in source
    # Stage reward wiring is the only place teacher.yaml stage weights are read.
    assert "stage_reward_weights(teacher_cfg, task)" in source


def test_every_switch_is_wired_in_env_or_teacher_source():
    env_src = Path(env_cfg.__file__).read_text(encoding="utf-8")
    teacher_src = Path(teacher_env.__file__).read_text(encoding="utf-8")
    assert 'if variant == "drawer" and switches["start_open_curriculum"]' in env_src
    assert 'if switches["success_termination"]:' in env_src
    assert 'if switches["stage_gating"]:' in env_src
    assert 'self._switches["staged_reset_buffer"]' in teacher_src
    assert 'self._switches["push_or_hook"]' in teacher_src
    assert "plan = leg_support_plan(" in teacher_src
    assert 'leg_models = plan["leg_models"]' in teacher_src
    assert 'if plan["mid360"]:' in teacher_src
