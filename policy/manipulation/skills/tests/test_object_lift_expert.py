import math

import numpy as np

from policy.manipulation.demo_collection import scenes
from policy.manipulation.skills.counter_pick import success as counter_success
from policy.manipulation.skills.floor_pick import success as floor_success
from policy.manipulation.skills.object_lift import expert as expert_mod

DT = 0.02
NOMINAL = 0.38


def _quat_yaw(quat):
    x, y, z, w = (float(v) for v in quat)
    r00 = 1 - 2 * (y * y + z * z)
    r10 = 2 * (x * y + z * w)
    return math.atan2(r10, r00)


def _quat_to_matrix(quat):
    x, y, z, w = (float(v) for v in quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _layout_heading(layout):
    """Floor/counter layout in the heading frame (x forward from base, z from nominal height)."""
    base = np.asarray(layout["robot_pos"], dtype=float)
    obj = np.asarray(layout["object_pos"], dtype=float)
    yaw = float(layout["robot_yaw"])
    dx, dy = obj[0] - base[0], obj[1] - base[1]
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([c * dx - s * dy, s * dx + c * dy, obj[2] - NOMINAL], dtype=float)


class FakeSim:
    """Heading-frame fake hand/object simulator; optional first-order lag and constant bias."""

    def __init__(self, object_pos, ee_pos, *, tau_s=None, bias=None, fail_first_grasp=False,
                 drop_during_lift=False, fallen_at=None, slip_on_check=False,
                 slip_every_check=False, creep_after_lift=False):
        self.object_pos = np.asarray(object_pos, dtype=float).copy()
        self.ee_pos = np.asarray(ee_pos, dtype=float).copy()
        self.tau_s = tau_s
        self.bias = np.zeros(3) if bias is None else np.asarray(bias, dtype=float)
        self.fail_first_grasp = fail_first_grasp
        self.drop_during_lift = drop_during_lift
        self.fallen_at = fallen_at
        self.step_count = 0
        self.attached = False
        self.ever_attached = False
        self.close_attempt = 0
        self.was_closing = False
        self.dropped = False
        self.start_z = float(self.object_pos[2])
        self.min_grasp_err = float("inf")
        self.max_dist = 0.1
        self.slip_on_check = bool(slip_on_check)
        self.slip_every_check = bool(slip_every_check)
        self.creep_after_lift = bool(creep_after_lift)
        self._check_slipped_once = False
        self._in_check_slip = False
        self._creep_offset = np.zeros(3)
        self._creep_added = False
        self._attach_offset = np.zeros(3)

    def state(self):
        contact = self.attached
        return {
            "object_pos": self.object_pos.copy(),
            "ee_pos": self.ee_pos.copy(),
            "finger_contact": np.array([contact, contact], dtype=bool),
            "robot_fallen": self.fallen_at is not None and self.step_count >= self.fallen_at,
            "gripper_pos": np.array([0.0, 0.0]),
        }

    def step(self, cmd):
        self.step_count += 1
        target = cmd.hand_pos + self.bias
        if self.tau_s is None:
            delta = target - self.ee_pos
            norm = float(np.linalg.norm(delta))
            max_step = 0.03
            self.ee_pos += delta if norm <= max_step else delta * (max_step / norm)
        else:
            self.ee_pos += (target - self.ee_pos) * (1.0 - math.exp(-DT / float(self.tau_s)))
        dist = float(np.linalg.norm(self.object_pos - self.ee_pos))
        self.min_grasp_err = min(self.min_grasp_err, dist)
        closing = cmd.gripper < 0.0
        if closing and not self.was_closing:
            self.close_attempt += 1
        self.was_closing = closing
        slip = self.fail_first_grasp and self.close_attempt == 1
        if closing and not self.attached and not slip and dist <= self.max_dist:
            self.attached = True
            self.ever_attached = True
            self._attach_offset = self.object_pos - self.ee_pos
        elif not closing:
            self.attached = False
        if self.attached:
            if self.drop_during_lift and self.object_pos[2] > self.start_z + 0.14:
                self.attached = False
                self.dropped = True
            else:
                offset = self._creep_offset.copy()
                if self.creep_after_lift and not self._creep_added and cmd.phase == "lift" \
                        and self.object_pos[2] - self.start_z > 0.04:
                    self._creep_added = True
                    self._creep_offset = np.array([0.006, 0.0, 0.0])
                    offset = self._creep_offset.copy()
                in_check = cmd.phase in ("check_lift", "check_wait")
                want_slip = (self.slip_every_check or (self.slip_on_check and not self._check_slipped_once))
                if in_check and want_slip:
                    self._in_check_slip = True
                    self.object_pos = self.ee_pos + self._attach_offset + np.array([0.0, 0.005, 0.0])
                else:
                    if self._in_check_slip and not in_check:
                        self._in_check_slip = False
                        if not self.slip_every_check:
                            self._check_slipped_once = True
                    self.object_pos = self.ee_pos + self._attach_offset + offset


def _make(mod, layout, seed=0, **sim_kwargs):
    params = mod.load_strict_success()
    cfg = expert_mod.load_expert_config()
    obj = _layout_heading(layout)
    ee, _ = expert_mod.look_pose_target("floor_pick")
    sim = FakeSim(obj, ee, **sim_kwargs)
    sim.max_dist = float(params["max_grasp_distance_m"])
    skill = "floor_pick" if mod is floor_success else "counter_pick"
    spec = scenes.OBJECT_SPECS[scenes.SKILL_OBJECTS[skill]]
    expert = expert_mod.ObjectLiftExpert(
        cfg, params, seed=seed, object_yaw=layout["object_yaw"], yaw_mode=spec["grasp_yaw_mode"],
        object_size=spec["size_m"], object_shape=spec["shape"],
        support_z=float(layout["support_z"]) - NOMINAL, skill=skill,
    )
    return expert, sim


def _run(expert, sim, max_steps=3000):
    last = None
    for _ in range(max_steps):
        last = expert.step(sim.state())
        if last.done:
            return last
        sim.step(last)
    raise AssertionError("expert did not finish")


def test_floor_pick_expert_succeeds_closed_loop_with_noise():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    expert, sim = _make(floor_success, layout)
    out = _run(expert, sim)
    assert out.success is True and out.failure_tag is None
    assert sim.object_pos[2] - sim.start_z >= 0.15


def test_counter_pick_expert_succeeds():
    layout = scenes.sample_layout("counter_pick", scenes.TEST_SEEDS[0])
    expert, sim = _make(counter_success, layout)
    out = _run(expert, sim)
    assert out.success is True


def test_expert_retries_once_after_failed_grasp():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[3])
    expert, sim = _make(floor_success, layout, fail_first_grasp=True)
    out = _run(expert, sim)
    assert out.success is True
    assert out.attempts == 2


def test_expert_fails_grasp_after_two_retries():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[4])
    expert, sim = _make(floor_success, layout)
    sim.max_dist = 0.0
    out = _run(expert, sim)
    assert out.success is False
    assert out.failure_tag == "grasp"
    assert out.attempts == 3


def test_expert_fails_drop_during_lift():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[5])
    expert, sim = _make(floor_success, layout, drop_during_lift=True)
    out = _run(expert, sim)
    assert out.success is False
    assert out.failure_tag == "drop"


def test_expert_fails_fall():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[2])
    expert, sim = _make(floor_success, layout, fallen_at=3)
    out = _run(expert, sim)
    assert out.success is False
    assert out.failure_tag == "fall"


def test_expert_fails_reach_on_timeout():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[2])
    cfg = expert_mod.load_expert_config()
    cfg["max_phase_steps"] = 5
    sim = FakeSim(_layout_heading(layout), expert_mod.look_pose_target("floor_pick")[0])
    sim.max_dist = 0.09
    expert = expert_mod.ObjectLiftExpert(cfg, floor_success.load_strict_success(), seed=0)
    out = _run(expert, sim)
    assert out.success is False
    assert out.failure_tag == "reach"


def test_look_pose_height_matches_body_common_fk():
    pos, quat = expert_mod.look_pose_target("floor_pick")
    cfg = scenes.OBJECT_SPECS["tomato_soup_can"]
    del cfg
    from common.cerberus_description.sensors.arm_camera_config import load_policy_camera_config

    poses = load_policy_camera_config()["look_poses"]
    ref_pos, ref_quat = expert_mod._load_body_common().stowed_hand_pose(poses["floor_pick"])
    assert np.allclose(pos, ref_pos, atol=1e-9)
    assert np.allclose(quat, ref_quat, atol=1e-9)
    # heading-frame zero is the nominal base height: the look hand is ~0.415 m above it.
    assert 0.40 < pos[2] < 0.43


def test_hand_yaw_points_at_object_and_box_side_fits_gripper():
    obj_pos = np.array([0.45, 0.20, 0.05 - NOMINAL])
    cfg = expert_mod.load_expert_config()
    cfg["noise_std_rad"] = 0.0
    cfg["noise_std_m"] = 0.0
    expert = expert_mod.ObjectLiftExpert(
        cfg, floor_success.load_strict_success(), seed=0,
        object_yaw=0.2, yaw_mode="radial",
    )
    state = {"object_pos": obj_pos, "ee_pos": expert_mod.look_pose_target("floor_pick")[0],
             "finger_contact": np.array([False, False]), "robot_fallen": False}
    cmd = expert.step(state)
    psi = math.atan2(obj_pos[1], obj_pos[0])
    assert abs(_quat_yaw(cmd.hand_quat) - psi) < 1e-6
    assert abs(psi) > 0.1  # not yaw 0

    box = expert_mod.ObjectLiftExpert(
        cfg, counter_success.load_strict_success(), seed=0,
        object_yaw=0.2, yaw_mode="narrow_side",
    )
    cmd_box = box.step(state)
    yaw = _quat_yaw(cmd_box.hand_quat)
    tcp_y = _quat_to_matrix(cmd_box.hand_quat) @ np.array([0.0, 1.0, 0.0])
    narrow = np.array([math.cos(0.2), math.sin(0.2), 0.0])
    assert abs(abs(float(tcp_y @ narrow)) - 1.0) < 1e-6
    candidates = [0.2 + math.pi / 2.0, 0.2 - math.pi / 2.0]
    best = min(candidates, key=lambda y: abs(expert_mod._wrap_angle(y - psi)))
    assert abs(expert_mod._wrap_angle(yaw - best)) < 1e-6


def test_quaternion_noise_is_a_small_rotation_not_component_addition():
    obj_pos = np.array([0.45, 0.20, 0.05 - NOMINAL])
    state = {"object_pos": obj_pos, "ee_pos": expert_mod.look_pose_target("floor_pick")[0],
             "finger_contact": np.array([False, False]), "robot_fallen": False}
    cfg0 = expert_mod.load_expert_config()
    cfg0["noise_std_rad"] = 0.0
    clean = expert_mod.ObjectLiftExpert(cfg0, floor_success.load_strict_success(), seed=1,
                                        object_yaw=0.1, yaw_mode="radial").step(state)
    cfg1 = expert_mod.load_expert_config()
    cfg1["noise_std_rad"] = 0.05
    noisy = expert_mod.ObjectLiftExpert(cfg1, floor_success.load_strict_success(), seed=1,
                                        object_yaw=0.1, yaw_mode="radial").step(state)
    assert np.allclose(clean.hand_quat, noisy.hand_quat) is False
    assert abs(float(np.linalg.norm(noisy.hand_quat)) - 1.0) < 1e-9
    dot = abs(float(np.dot(clean.hand_quat, noisy.hand_quat)))
    angle = 2.0 * math.acos(min(1.0, dot))
    assert 0.0 < angle < 0.25


def test_first_order_lag_and_constant_bias_still_reach_grasp_within_1_cm_50_of_50():
    rng = np.random.default_rng(1234)
    reached = 0
    for idx, seed in enumerate(scenes.TEST_SEEDS[:50]):
        layout = scenes.sample_layout("floor_pick", seed)
        direction = rng.normal(size=3)
        direction = direction / np.linalg.norm(direction)
        bias = 0.025 * direction
        expert, sim = _make(floor_success, layout, seed=idx, tau_s=0.3, bias=bias)
        sim.max_dist = 0.09
        last = None
        min_descend_err = float("inf")
        obj = sim.object_pos.copy()
        for _ in range(3000):
            last = expert.step(sim.state())
            if expert.phase in ("descend", "close"):
                min_descend_err = min(min_descend_err, float(np.linalg.norm(sim.ee_pos - obj - expert.grasp_offset)))
            if last.done:
                break
            sim.step(last)
        if last is not None and last.done and min_descend_err <= 0.01:
            reached += 1
    assert reached == 50, f"reached {reached}/50"


def test_good_hold_reports_diagnostics():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    spec = scenes.OBJECT_SPECS["tomato_soup_can"]
    obj = _layout_heading(layout)
    ee, _ = expert_mod.look_pose_target("floor_pick")
    sim = FakeSim(obj, ee)
    params = floor_success.load_strict_success()
    sim.max_dist = float(params["max_grasp_distance_m"])
    expert = expert_mod.ObjectLiftExpert(
        expert_mod.load_expert_config(), params, seed=0, object_yaw=layout["object_yaw"],
        yaw_mode=spec["grasp_yaw_mode"], object_size=spec["size_m"],
        object_shape=spec["shape"], support_z=-0.38,
    )
    out = _run(expert, sim)
    assert out.success is True
    diag = expert.diagnostics()
    assert set(diag) == {
        "hold_depth_m", "hold_depth_possible_m", "object_slip_m", "retries", "fail_reason",
    }
    assert diag["hold_depth_m"] > 0.0
    assert diag["hold_depth_possible_m"] > 0.0
    assert diag["object_slip_m"] is not None and diag["object_slip_m"] <= 0.003
    assert diag["retries"] == 0 and diag["fail_reason"] is None


def test_slip_in_hold_check_leads_to_a_retry_and_then_succeeds():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    expert, sim = _make(floor_success, layout, slip_on_check=True)
    out = _run(expert, sim)
    assert out.success is True
    assert out.attempts == 2
    diag = expert.diagnostics()
    assert diag["retries"] == 1 and diag["fail_reason"] is None
    assert diag["object_slip_m"] is not None and diag["object_slip_m"] <= 0.003


def test_third_failed_hold_check_ends_with_slip_fail_reason():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    expert, sim = _make(floor_success, layout, slip_every_check=True)
    out = _run(expert, sim)
    assert out.success is False
    assert out.failure_tag == "slip"
    assert out.attempts == 3
    diag = expert.diagnostics()
    assert diag["fail_reason"] == "slip" and diag["retries"] == 2


def test_creep_triggers_one_regrip_and_then_succeeds():
    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    expert, sim = _make(floor_success, layout, creep_after_lift=True)
    phases = []
    last = None
    for _ in range(4000):
        last = expert.step(sim.state())
        phases.append(expert.phase)
        if last.done:
            break
        sim.step(last)
    assert last is not None and last.success is True
    assert expert.creep_regrips == 1
    assert "creep_down" in phases and "release" in phases and "hold_wait" in phases
    diag = expert.diagnostics()
    assert diag["fail_reason"] is None and diag["retries"] == 0
    assert diag["object_slip_m"] is not None and diag["object_slip_m"] <= 0.003


def test_grip_test_expert_lifts_shakes_and_reports_slip():
    from policy.manipulation.skills.object_lift import grip_test as grip_mod

    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    obj = _layout_heading(layout)
    ee, _ = expert_mod.look_pose_target("floor_pick")
    sim = FakeSim(obj, ee)
    sim.max_dist = 0.09
    spec = scenes.OBJECT_SPECS["tomato_soup_can"]
    expert = grip_mod.make_grip_test_expert(
        expert_mod.load_expert_config(), None, seed=0, object_yaw=layout["object_yaw"],
        object_size=spec["size_m"], object_shape=spec["shape"], support_z=-0.38,
        nominal_height=0.38, skill="floor_pick",
        chooser_cfg=expert_mod.chooser.load_chooser_config(), layout=layout,
    )
    out = _run(expert, sim, max_steps=3000)
    assert out.success is True and out.failure_tag is None
    diag = expert.diagnostics()
    assert diag["object_slip_m"] is not None and diag["object_slip_m"] <= 0.003
    assert diag["hold_depth_m"] > 0.0 and diag["fail_reason"] is None
