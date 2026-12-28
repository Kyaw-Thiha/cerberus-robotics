import math

import numpy as np

from policy.manipulation.demo_collection import scenes
from policy.manipulation.skills.floor_pick import success as floor_success
from policy.manipulation.skills.object_lift import expert as expert_mod


def _heading(layout):
    base = np.asarray(layout["robot_pos"], dtype=float)
    obj = np.asarray(layout["object_pos"], dtype=float)
    yaw = float(layout["robot_yaw"])
    c, s = math.cos(-yaw), math.sin(-yaw)
    dx, dy = obj[0] - base[0], obj[1] - base[1]
    return np.array([c * dx - s * dy, s * dx + c * dy, obj[2] - expert_mod.NOMINAL_BASE_HEIGHT_M])


def _state(obj, ee, contact=(False, False), quat=None, fallen=False):
    st = {
        "object_pos": np.asarray(obj, dtype=float),
        "ee_pos": np.asarray(ee, dtype=float),
        "finger_contact": np.array(contact, dtype=bool),
        "robot_fallen": bool(fallen),
    }
    if quat is not None:
        st["ee_quat"] = np.asarray(quat, dtype=float)
    return st


def test_stepping_commands_small_base_steps_until_inside_good_zone():
    cfg = expert_mod.load_expert_config()
    cfg["noise_std_m"] = 0.0
    cfg["noise_std_rad"] = 0.0
    obj = np.array([0.95, 0.0, -0.33])
    ee = expert_mod.look_pose_target("floor_pick")[0]
    expert = expert_mod.ObjectLiftExpert(cfg, floor_success.load_strict_success(), seed=0, object_yaw=0.0)
    cmd = expert.step(_state(obj, ee))
    assert cmd.phase == "step"
    # Slower than 0.2 m/s the body barely starts walking; the trained slow range ends at 0.5 m/s.
    assert 0.2 <= cmd.base_lin_vel[0] <= 0.5
    assert cmd.gripper > 0.0
    expert.reset()
    cmd = expert.step(_state(np.array([0.30, 0.0, -0.33]), ee))
    assert cmd.phase == "step" and cmd.base_lin_vel[0] < 0.0
    expert.reset()
    cmd = expert.step(_state(obj, ee))
    assert cmd.phase == "step"
    settle = expert.step(_state(np.array([0.52, 0.0, -0.33]), ee))
    assert settle.phase == "settle"
    assert np.allclose(settle.base_lin_vel, 0.0)
    settle_count = round(cfg["post_step_settle_s"] / cfg["control_dt_s"])
    for _ in range(settle_count - 1):
        settle = expert.step(_state(np.array([0.52, 0.0, -0.33]), ee))
        assert settle.phase == "settle" and np.allclose(settle.base_lin_vel, 0.0)
    entered = expert.step(_state(np.array([0.52, 0.0, -0.33]), ee))
    assert entered.phase == "approach"
    assert np.allclose(entered.base_lin_vel, 0.0)


def test_stepping_gives_up_after_max_steps_and_tries_grasp():
    cfg = expert_mod.load_expert_config()
    cfg["max_step_steps"] = 2
    obj = np.array([0.95, 0.0, -0.33])
    ee = expert_mod.look_pose_target("floor_pick")[0]
    expert = expert_mod.ObjectLiftExpert(cfg, floor_success.load_strict_success(), seed=0, object_yaw=0.0)
    phases = [expert.step(_state(obj, ee)).phase for _ in range(4)]
    assert phases[0] == "step" and phases[1] == "step" and phases[2] == "settle"
    # Carry on after the stepping limit only when a grasp exists.
    for _ in range(round(cfg["post_step_settle_s"] / cfg["control_dt_s"]) + 2):
        cmd = expert.step(_state(obj, ee))
        if cmd.done:
            break
    assert cmd.done and cmd.failure_tag == "reach"


def test_fingers_stay_clear_until_close_trigger_and_object_between():
    cfg = expert_mod.load_expert_config()
    cfg["noise_std_m"] = 0.0
    cfg["noise_std_rad"] = 0.0
    cfg["good_zone_m"] = {}
    chooser_cfg = expert_mod.chooser.load_chooser_config()
    chooser_cfg["grasp"]["fingers_between_margin_m"] = 0.0
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    expert = expert_mod.ObjectLiftExpert(
        cfg, floor_success.load_strict_success(), seed=0,
        object_yaw=layout["object_yaw"], yaw_mode="radial", skill="floor_pick",
        object_size=(0.068, 0.068, 0.10), object_shape="cylinder", support_z=-0.38,
        chooser_cfg=chooser_cfg,
    )
    obj = _heading(layout)
    ee0 = expert_mod.look_pose_target("floor_pick")[0]
    expert.step(_state(obj, ee0))
    cand = expert.candidate
    assert cand is not None
    rot = expert_mod.chooser.quat_to_matrix(cand.quat)
    obj_at_grasp = cand.grasp_pos.copy()
    lateral = rot[:, 1]
    # Within the 2 cm trigger but outside the fingertip span: must stay open.
    off = obj_at_grasp + lateral * 0.0075
    expert2 = expert_mod.ObjectLiftExpert(
        cfg, floor_success.load_strict_success(), seed=0,
        object_yaw=layout["object_yaw"], yaw_mode="radial", skill="floor_pick",
        object_size=(0.074, 0.074, 0.10), object_shape="cylinder", support_z=-0.38,
        chooser_cfg=chooser_cfg,
    )
    expert2.candidate = cand
    expert2.target_quat = cand.quat
    expert2.phase = "descend"
    expert2.path_point = cand.grasp_pos.copy()
    cmd = expert2.step(_state(obj_at_grasp, off, quat=cand.quat))
    assert cmd.phase == "descend" and cmd.gripper > 0.0
    assert not expert2._object_between_fingertips(_state(obj_at_grasp, off, quat=cand.quat), off, obj_at_grasp)
    assert expert2._object_between_fingertips(_state(obj_at_grasp, obj_at_grasp, quat=cand.quat), obj_at_grasp, obj_at_grasp)
    # At the object with the right orientation the hand enters close and closes.
    expert3 = expert_mod.ObjectLiftExpert(
        cfg, floor_success.load_strict_success(), seed=0,
        object_yaw=layout["object_yaw"], yaw_mode="radial", skill="floor_pick",
        object_size=(0.068, 0.068, 0.10), object_shape="cylinder", support_z=-0.38,
        chooser_cfg=chooser_cfg,
    )
    expert3.candidate = cand
    expert3.grasp_offset = cand.grasp_pos - obj
    expert3.target_quat = cand.quat
    expert3.phase = "descend"
    expert3.path_point = cand.grasp_pos.copy()
    expert3.step(_state(obj, cand.grasp_pos, quat=cand.quat))
    assert expert3.phase == "close"
    cmd2 = expert3.step(_state(obj, cand.grasp_pos, quat=cand.quat))
    assert cmd2.phase == "close" and cmd2.gripper < 0.0


def test_first_close_command_is_within_2cm_on_a_kinematic_sim():
    cfg = expert_mod.load_expert_config()
    cfg["noise_std_m"] = 0.0
    cfg["noise_std_rad"] = 0.0
    cfg["good_zone_m"] = {"floor_pick": [0.20, 0.95]}
    chooser_cfg = expert_mod.chooser.load_chooser_config()
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    obj = _heading(layout)
    ee = expert_mod.look_pose_target("floor_pick")[0].copy()
    expert = expert_mod.ObjectLiftExpert(
        cfg, floor_success.load_strict_success(), seed=0, object_yaw=layout["object_yaw"],
        yaw_mode="radial", skill="floor_pick",
        object_size=scenes.OBJECT_SPECS["tomato_soup_can"]["size_m"], object_shape="cylinder",
        support_z=-0.38, chooser_cfg=chooser_cfg,
    )
    first_close_dist = None
    for _ in range(2000):
        st = _state(obj, ee, contact=(False, False))
        cmd = expert.step(st)
        if first_close_dist is None and cmd.gripper < 0.0:
            first_close_dist = float(np.linalg.norm(ee - expert.candidate.grasp_pos))
        if cmd.done:
            break
        delta = cmd.hand_pos - ee
        norm = float(np.linalg.norm(delta))
        ee = ee + (delta if norm <= 0.03 else delta * (0.03 / norm))
    assert first_close_dist is not None
    assert first_close_dist <= expert_mod.chooser.load_chooser_config()["grasp"]["closing_trigger_m"] + 1e-9


def test_small_mistake_push_3cm_is_corrected_and_grasps():
    cfg = expert_mod.load_expert_config()
    cfg["noise_std_m"] = 0.0
    cfg["noise_std_rad"] = 0.0
    cfg["good_zone_m"] = {"floor_pick": [0.20, 0.95]}
    chooser_cfg = expert_mod.chooser.load_chooser_config()
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    obj = _heading(layout)
    ee = expert_mod.look_pose_target("floor_pick")[0].copy()
    expert = expert_mod.ObjectLiftExpert(
        cfg, floor_success.load_strict_success(), seed=0, object_yaw=layout["object_yaw"],
        yaw_mode="radial", skill="floor_pick",
        object_size=scenes.OBJECT_SPECS["tomato_soup_can"]["size_m"], object_shape="cylinder",
        support_z=-0.38, chooser_cfg=chooser_cfg,
    )
    pushed = False
    attached = False
    start_z = float(obj[2])
    for k in range(2500):
        st = _state(obj, ee, contact=(attached, attached))
        cmd = expert.step(st)
        if cmd.done:
            break
        if not pushed and k == 90:
            # Hand pushed 3 cm sideways on the way in; the closed-loop script must correct it.
            ee = ee + np.array([0.03, -0.01, 0.0])
            pushed = True
        delta = cmd.hand_pos - ee
        norm = float(np.linalg.norm(delta))
        ee = ee + (delta if norm <= 0.03 else delta * (0.03 / norm))
        closing = cmd.gripper < 0.0
        if closing and np.linalg.norm(ee - obj) <= 0.03:
            attached = True
            obj = ee.copy()
        if attached:
            obj = ee.copy()
    assert pushed and cmd.done and cmd.success is True
    assert float(obj[2]) - start_z >= expert.params["lift_height_m"] - 1e-6


def test_live_grasp_follows_robot_drift_3cm_and_turn_5deg():
    cfg = expert_mod.load_expert_config()
    cfg["noise_std_m"] = 0.0
    cfg["noise_std_rad"] = 0.0
    cfg["good_zone_m"] = {"floor_pick": [0.20, 0.95]}
    chooser_cfg = expert_mod.chooser.load_chooser_config()
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    obj_world = _heading(layout)
    robot_pos = np.zeros(3)
    robot_yaw = 0.0
    ee_world = expert_mod.look_pose_target("floor_pick")[0].copy()
    expert = expert_mod.ObjectLiftExpert(
        cfg, floor_success.load_strict_success(), seed=0, object_yaw=layout["object_yaw"],
        yaw_mode="radial", skill="floor_pick",
        object_size=scenes.OBJECT_SPECS["tomato_soup_can"]["size_m"], object_shape="cylinder",
        support_z=-0.38, chooser_cfg=chooser_cfg,
    )

    def rot(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    attached = False
    drifted = False
    start_z = float(obj_world[2])
    cmd = None
    for k in range(2500):
        if not drifted and k == 80:
            # Robot drifts 3 cm forward and turns 5 degrees during the approach.
            robot_pos = np.array([0.03, 0.0, 0.0])
            robot_yaw = math.radians(5.0)
            drifted = True
        r = rot(-robot_yaw)
        obj_h = r @ (obj_world - robot_pos)
        ee_h = r @ (ee_world - robot_pos)
        root_quat = np.array([0.0, 0.0, math.sin(robot_yaw / 2.0), math.cos(robot_yaw / 2.0)])
        st = _state(obj_h, ee_h, contact=(attached, attached))
        st["root_quat_world"] = root_quat
        cmd = expert.step(st)
        if cmd.done:
            break
        # Command is in the current heading frame; move the hand in world toward it.
        target_world = robot_pos + rot(robot_yaw) @ cmd.hand_pos
        delta = target_world - ee_world
        norm = float(np.linalg.norm(delta))
        ee_world = ee_world + (delta if norm <= 0.03 else delta * (0.03 / norm))
        closing = cmd.gripper < 0.0
        if closing and np.linalg.norm(ee_world - obj_world) <= 0.035:
            attached = True
        if attached:
            obj_world = ee_world.copy()
    assert drifted and cmd is not None and cmd.done and cmd.success is True
    assert float(obj_world[2]) - start_z >= expert.params["lift_height_m"] - 1e-6


def test_pick_place_shares_grasp_phases_and_between_fingertips_check():
    from policy.manipulation.skills.pick_place.experts.scripted_expert import PickPlaceExpert

    assert issubclass(PickPlaceExpert, expert_mod.ObjectLiftExpert)
    assert PickPlaceExpert._object_between_fingertips is expert_mod.ObjectLiftExpert._object_between_fingertips
    assert PickPlaceExpert.step is expert_mod.ObjectLiftExpert.step


def test_descend_closes_on_contact_only_for_a_deep_box():
    """A deep box closes on first contact; a round can slips out instead."""
    obj = np.array([0.42, 0.0, 0.0])
    for skill, contact, phase in (
        ("counter_pick", (True, False), "close"),
        ("counter_pick", (False, False), "descend"),
        ("floor_pick", (True, False), "descend"),
    ):
        spec = scenes.OBJECT_SPECS[scenes.SKILL_OBJECTS[skill]]
        expert = expert_mod.ObjectLiftExpert(
            expert_mod.load_expert_config(), floor_success.load_strict_success(), seed=0, object_yaw=0.0,
            yaw_mode=spec["grasp_yaw_mode"], skill=skill, object_size=spec["size_m"],
            object_shape=spec["shape"], support_z=-0.5 * spec["size_m"][2],
        )
        assert expert._choose(obj, obj + np.array([-0.10, 0.0, 0.10]))
        hand = expert.candidate.grasp_pos - 0.014 * expert.candidate.approach_dir
        expert._enter("descend", hand)
        expert.step(_state(obj, hand, contact=contact, quat=expert.candidate.quat))
        assert expert.phase == phase, (skill, contact)
        if phase == "close":
            np.testing.assert_allclose(expert.frozen_grasp, hand)


def test_floor_pick_steps_sideways_when_the_object_is_far_to_one_side():
    cfg = expert_mod.load_expert_config()
    expert = expert_mod.ObjectLiftExpert(cfg, floor_success.load_strict_success(), seed=0, object_yaw=0.0)
    ee = np.array([0.32, 0.0, 0.41])
    left = expert.step(_state(np.array([0.30, 0.47, -0.33]), ee))
    assert left.phase == "step" and left.base_lin_vel[1] == cfg["step_speed_m_s"] and left.base_lin_vel[0] == 0.0
    close_enough = expert.step(_state(np.array([0.45, 0.27, -0.33]), ee))
    assert close_enough.phase == "settle"
    right = expert_mod.ObjectLiftExpert(cfg, floor_success.load_strict_success(), seed=0, object_yaw=0.0).step(_state(np.array([0.49, -0.47, -0.33]), ee))
    assert right.base_lin_vel[1] < 0.0 < right.base_lin_vel[0]


def test_retry_steps_closer_again_when_the_object_was_pushed_away():
    cfg = expert_mod.load_expert_config()
    expert = expert_mod.ObjectLiftExpert(cfg, floor_success.load_strict_success(), seed=0, object_yaw=0.0)
    ee = np.array([0.40, -0.10, -0.25])
    assert expert._step_again(ee, np.array([0.48, -0.10, -0.33])) is None
    again = expert._step_again(ee, np.array([0.33, -0.51, -0.33]))
    assert again is not None and expert.phase == "step"
    assert expert.step(_state(np.array([0.33, -0.51, -0.33]), ee)).base_lin_vel[1] < 0.0


def test_first_reach_after_stepping_again_starts_at_the_hand():
    cfg = expert_mod.load_expert_config()
    cfg["noise_std_m"] = 0.0
    expert = expert_mod.ObjectLiftExpert(cfg, floor_success.load_strict_success(), seed=0, object_yaw=0.0)
    ee = np.array([0.36, 0.0, 0.25])
    near, far = np.array([0.50, 0.0, -0.33]), np.array([0.75, 0.0, -0.33])
    for _ in range(5):
        expert.step(_state(near, ee))
    assert expert._step_again(ee, far) is not None
    look = expert_mod.look_pose_target("floor_pick")[0]
    command = expert.step(_state(far, ee))
    for _ in range(200):
        command = expert.step(_state(near, look))
        if command.phase == "approach":
            break
    command = expert.step(_state(near, look))
    assert command.phase == "approach"
    assert np.linalg.norm(command.hand_pos - look) < 0.03
