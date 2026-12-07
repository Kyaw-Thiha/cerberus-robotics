"""Q4 rung-1 rigid procedure on a fake env/robot/sim: the whole sequence runs on CPU (no Isaac, no torch).

The fake is kinematic: the servo moves `joint_pos` toward `joint_pos_target` (fully within one control step), and
body poses are recomputed with `q4_kin` FK in the Go2 `base` frame offset by (0, 0, 0.335). That makes the FK gate,
the target sequence and the phase counts observable without a simulator.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_Q4 = Path(__file__).resolve().parents[1]
_REPO = _Q4.parents[2]
_Q3 = _REPO / "docs" / "arena_spike" / "q3"
for _p in (str(_Q4), str(_Q3), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q4_kin as kin
import q4_rigid as rigid
import q4_trace as q4trace

BASE_Z = 0.335  # layout.ROBOT_BASE_POS z
N_JOINTS = 20
ARM_IDS = list(range(6))
GRIP_IDS = [18, 19]
BODY_NAMES = ["base", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8", "eef_link"]
JOINT_IDS = {f"joint{i}": i - 1 for i in range(1, 7)} | {"joint7": 18, "joint8": 19}
CHAIN = kin.load_chain()


class FakeRobot:
    def __init__(self, q=None, finger=0.044):
        q = list(q or [0.0] * 6)
        pos = [0.0] * N_JOINTS
        for j, v in enumerate(q):
            pos[j] = v
        for j in GRIP_IDS:
            pos[j] = finger
        self.data = SimpleNamespace(
            body_names=BODY_NAMES,
            body_pos_w=[[[0.0, 0.0, 0.0] for _ in BODY_NAMES]],
            body_quat_w=[[[0.0, 0.0, 0.0, 1.0] for _ in BODY_NAMES]],
            joint_pos=list(pos),
            joint_vel=[0.0] * N_JOINTS,
            joint_pos_target=list(pos),
            root_pos_w=[[0.0, 0.0, BASE_Z]],
        )
        self.target_writes = []
        self.teleports = []
        self.bias = (0.0, 0.0, 0.0)
        self.initial = list(pos)
        self._refresh()

    def reset_fake(self):
        """What reset_go2_arx5_to_default does: joint state and targets back to the spawn pose."""
        self.data.joint_pos[:] = self.initial
        self.data.joint_pos_target[:] = self.initial
        self.data.joint_vel[:] = [0.0] * N_JOINTS
        self._refresh()

    # -- Lab API used by q4_rigid ----------------------------------------------------------------------
    def find_joints(self, names, preserve_order=True):
        ids, resolved = [], []
        for name in names:
            ids.append(JOINT_IDS[name])
            resolved.append(name)
        return ids, resolved

    def set_joint_position_target_index(self, *, target, joint_ids=None, env_ids=None, full_data=False):
        ids = list(range(N_JOINTS)) if joint_ids is None else list(joint_ids)
        for col, jid in enumerate(ids):
            self.data.joint_pos_target[jid] = float(target[0][col])
        self.target_writes.append({"ids": ids, "values": [float(v) for v in target[0]]})

    def write_joint_position_to_sim_index(self, *, position, joint_ids=None, env_ids=None):
        ids = list(range(len(position[0]))) if joint_ids is None else list(joint_ids)
        for jid, value in zip(ids, position[0]):
            self.data.joint_pos[jid] = float(value)
        self.teleports.append({"ids": ids, "values": [float(v) for v in position[0]]})

    def write_joint_velocity_to_sim_index(self, *, velocity, joint_ids=None, env_ids=None):
        ids = list(range(len(velocity[0]))) if joint_ids is None else list(joint_ids)
        for jid, value in zip(ids, velocity[0]):
            self.data.joint_vel[jid] = float(value)

    # -- fake physics ----------------------------------------------------------------------------------
    def servo(self, rate=1.0):
        for jid in ARM_IDS + GRIP_IDS:
            self.data.joint_pos[jid] += rate * (self.data.joint_pos_target[jid] - self.data.joint_pos[jid])
        self._refresh()

    def _refresh(self):
        q = [self.data.joint_pos[j] for j in ARM_IDS]
        pos, quat = CHAIN.fk(q)
        pos = [pos[0] + self.bias[0], pos[1] + self.bias[1], pos[2] + BASE_Z + self.bias[2]]
        rot = kin.matrix_from_quat(quat)
        eef_idx = BODY_NAMES.index("eef_link")
        self.data.body_pos_w[0][eef_idx] = pos
        self.data.body_quat_w[0][eef_idx] = list(quat)
        finger = [self.data.joint_pos[j] for j in GRIP_IDS]
        for k, name in enumerate(("link7", "link8")):
            offset = (-0.0636, (0.0249 + finger[k]) * (1 if k == 0 else -1), 0.0)
            pad = [pos[i] + sum(rot[i][j] * offset[j] for j in range(3)) for i in range(3)]
            idx = BODY_NAMES.index(name)
            self.data.body_pos_w[0][idx] = pad
            self.data.body_quat_w[0][idx] = list(quat)


class FakeCube:
    def __init__(self, pos=(0.34, 0.10, 0.324), quat=(0.0, 0.0, 0.0, 1.0)):
        self.data = SimpleNamespace(root_pos_w=[list(pos)], root_quat_w=[list(quat)])


class FakeScene:
    def __init__(self, robot, cube):
        self.robot = robot
        self.cube = cube
        self.env_origins = [[0.0, 0.0, 0.0]]
        self._entities = {"robot": robot, "dex_cube": cube}
        self.updates = 0

    def __getitem__(self, key):
        return self._entities[key]

    def keys(self):
        return list(self._entities)

    def write_data_to_sim(self):
        return None

    def update(self, dt=None):
        self.updates += 1
        self.robot.servo(rate=1.0 / 5.0)


class FakeSim:
    def __init__(self):
        self.reset_calls = 0

    def step(self, render=False):
        return None

    def reset(self):
        self.reset_calls += 1


class FakeEnv:
    def __init__(self, robot, cube):
        self.cfg = SimpleNamespace(decimation=5)
        self.step_dt = 0.05
        self.physics_dt = 0.01
        self._physics_handles_decimation = False
        self._sim_step_counter = 0
        self.episode_length_buf = 0
        self.common_step_counter = 0
        self.scene = FakeScene(robot, cube)
        self.sim = FakeSim()
        self.num_envs = 1


class FakeStills:
    calls: list = []

    def __init__(self, env, out_dir, attempt, enabled=True):
        self.attempt = attempt
        FakeStills.calls.append(("__init__", attempt))

    def capture(self, label):
        FakeStills.calls.append(label)
        return {"ok": True, "path": f"stills/attempt_{self.attempt:02d}_{label}.png", "label": label}

    def summary(self):
        return {"enabled": True, "attempt": self.attempt, "captured": [], "errors": [], "ok": True}


def make_runner(tmp_path, spec=None, attempts=1, robot=None, cube=None):
    robot = robot or FakeRobot()
    cube = cube or FakeCube()
    env = FakeEnv(robot, cube)
    base = {"procedure": "rung1_rigid", "cube_start": "pad_midpoint"}
    base.update(spec or {})
    writer = q4trace.TraceWriter(tmp_path / "trace.jsonl", tmp_path / "arm_error.jsonl",
                                 tmp_path / "contact_normals.jsonl")
    FakeStills.calls = []
    runner = rigid.RigidRunner(env, base, writer, out_dir=tmp_path, attempts=attempts,
                               variant="G0", stills_factory=None,
                               reset_fn=lambda e: (e.sim.reset(), e.scene.robot.reset_fake()))
    return runner, env, robot, writer


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def phases_of(data):
    out = []
    for row in data:
        key = (row["phase"], row.get("subphase", ""))
        if not out or out[-1][0] != key:
            out.append((key, 1))
        else:
            out[-1] = (key, out[-1][1] + 1)
    return [key for key, _ in out], [count for _, count in out]


# ---------------------------------------------------------------------------------------------------------
# the sequence
# ---------------------------------------------------------------------------------------------------------
def test_attempt_phases_occur_in_order_with_the_expected_step_counts(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    report = runner.run()
    assert report["status"] == "done", report
    data = rows(tmp_path / "trace.jsonl")
    keys, counts = phases_of(data)
    assert keys == [("settle", ""), ("close", ""), ("lift", "ramp"), ("lift", "top")]
    assert counts[0] == rigid.DEFAULT_SETTLE_STEPS
    assert counts[1] == 40  # waypoints close_pause_steps
    assert counts[2] == 20  # 0.10 m at 0.10 m/s over a 0.05 s control step
    assert counts[3] == 20  # TOP_HOLD_S
    assert [row["step"] for row in data] == list(range(1, len(data) + 1))
    attempt = report["attempts"][0]
    assert attempt["status"] == "done"
    assert attempt["fk_check_grasp"]["ok"]
    assert attempt["lift"]["monotone_z"]
    assert attempt["offset"]["within_8mm_close_axis"], attempt["offset"]


def test_trace_parses_with_the_unchanged_q3_parser(tmp_path):
    import q3_arena_driver

    runner, env, robot, writer = make_runner(tmp_path)
    runner.run()
    trials = q3_arena_driver.parse_trace(tmp_path / "trace.jsonl")
    assert len(trials) == 1
    trial = trials[0]
    # the close group and the rise are measured exactly as in E4
    assert trial["close"]["sep_start_m"] > trial["close"]["sep_end_m"]
    assert "eef_rise_mm" in trial
    # the top hold counts as lift rows (subphase="top"), so stable_s reaches the 1 s HE LD needs
    assert trial["lift"]["stable_s"] >= 1.0
    assert trial["lift"]["cube_z_rise_m"] >= 0.0


def test_targets_are_absolute_and_never_derived_from_the_measured_pose(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    report = runner.run()
    planned = report["attempts"][0]["grasp"]["q"]
    # every arm target written during settle/close (the arm does not move there) is the planned configuration
    # one target write before the settle phase, then one per close step (the arm target never changes)
    settle_close_targets = [w["values"][:6] for w in robot.target_writes[: 1 + 40]]
    for values in settle_close_targets:
        assert values == pytest.approx(planned, abs=1e-12)
    # ... and it does not equal the measured pose: bias the observation and the targets must not change
    runner2, env2, robot2, _ = make_runner(tmp_path / "biased", robot=FakeRobot())
    robot2.bias = (0.0006, -0.0004, 0.0008)  # 1.1 mm: below the 2 mm FK gate
    report2 = runner2.run()
    assert report2["attempts"][0]["status"] == "done"
    for a, b in zip(robot2.target_writes[:20], robot.target_writes[:20], strict=True):
        assert a["values"][:6] == pytest.approx(b["values"][:6], abs=1e-12)


def test_lift_trajectory_rises_monotonically_and_reaches_the_height(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    report = runner.run()
    data = [r for r in rows(tmp_path / "trace.jsonl") if r.get("subphase") in ("ramp", "top")]
    zs = [r["target_pose"][2] for r in data]
    assert all(zs[i + 1] >= zs[i] - 1e-9 for i in range(len(zs) - 1))
    grasp_z = report["attempts"][0]["grasp"]["pos_des"][2]
    assert zs[-1] - grasp_z == pytest.approx(0.10, abs=1e-3)


def test_close_ramps_or_steps(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path, spec={"close_ramp_s": 0.5})
    report = runner.run()
    assert report["attempts"][0]["status"] == "done"
    close_targets = [w["values"][6] for w in robot.target_writes[1:41]]
    assert close_targets[0] == pytest.approx(0.044 - 0.044 / 10.0)  # first ramp step (10 steps over 0.5 s)
    assert close_targets[9] == pytest.approx(0.0)  # ramp complete after 0.5 s
    assert all(v == 0.0 for v in close_targets[10:])

    runner2, env2, robot2, _ = make_runner(tmp_path / "step")
    runner2.run()
    stepped = [w["values"][6] for w in robot2.target_writes[1:41]]
    assert all(v == 0.0 for v in stepped)


def test_settle_delay_adds_a_hold_phase(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path, spec={"settle_delay_s": 0.3})
    report = runner.run()
    assert report["attempts"][0]["status"] == "done"
    keys, counts = phases_of(rows(tmp_path / "trace.jsonl"))
    assert keys == [("settle", ""), ("close", ""), ("hold", ""), ("lift", "ramp"), ("lift", "top")]
    assert counts[2] == 6  # 0.3 s / 0.05 s


def test_stills_hooks_fire_three_times_per_attempt_in_order(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    runner.stills_factory = FakeStills
    runner.run()
    labels = [c for c in FakeStills.calls if c != "__init__" and isinstance(c, str)]
    assert labels == ["pregrasp", "close_end", "lift_top"]


def test_offset_vector_is_logged_at_close_start(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    runner.run()
    close_rows = [r for r in rows(tmp_path / "trace.jsonl") if r["phase"] == "close"]
    with_offset = [r for r in close_rows if "pad_cube_offset" in r]
    assert len(with_offset) == 1
    assert math.sqrt(sum(v * v for v in with_offset[0]["pad_cube_offset"])) < 0.010


def test_ik_failure_is_recorded_not_silently_run(tmp_path):
    cube = FakeCube(pos=(2.0, 2.0, 0.9))  # far outside the arm's reach
    runner, env, robot, writer = make_runner(tmp_path, cube=cube)
    report = runner.run()
    assert report["attempts"][0]["status"] == "ik_failed"
    assert report["attempts"][0]["errors"]
    assert not [r for r in rows(tmp_path / "trace.jsonl") if r["phase"] == "close"]


def test_fk_mismatch_refuses_to_run(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    robot.bias = (0.05, 0.0, 0.0)  # the model and the "sim" disagree by 50 mm
    report = runner.run()
    assert report["status"] == "not_run"
    assert "FK disagrees" in report["not_run"]
    assert not rows(tmp_path / "trace.jsonl")


def test_multiple_attempts_reset_and_restart_step_numbering(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path, attempts=2)
    report = runner.run()
    assert report["attempts_done"] == 2
    data = rows(tmp_path / "trace.jsonl")
    assert {r["attempt"] for r in data} == {0, 1}
    import q3_arena_driver

    assert len(q3_arena_driver.parse_trace(tmp_path / "trace.jsonl")) == 2


# ---------------------------------------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------------------------------------
def test_aligned_yaw_snaps_to_the_cube_faces():
    q = kin.quat_from_angle_axis(math.radians(80.0), (0, 0, 1))
    assert rigid.aligned_yaw(q, snap_quarter_turn=True) == pytest.approx(math.pi / 2.0)
    assert rigid.aligned_yaw(q, snap_quarter_turn=False) == pytest.approx(math.radians(80.0))


def test_close_phase_steps_extends_for_a_long_ramp():
    assert rigid.close_phase_steps({}, 0.05) == (40, 1)
    total, ramp = rigid.close_phase_steps({"close_ramp_s": 2.0}, 0.05)
    assert (total, ramp) == (40, 40)
    total, ramp = rigid.close_phase_steps({"close_ramp_s": 4.0}, 0.05)
    assert (total, ramp) == (80, 80)


def test_lift_schedule_scales_with_speed():
    q, _ = kin.solve_ik(CHAIN, (0.34, 0.10, 0.01), None, q0=[0.0] * 6)
    full = rigid.lift_schedule(CHAIN, q, 0.10, 1.0, 0.05)
    half = rigid.lift_schedule(CHAIN, q, 0.10, 0.5, 0.05)
    assert full["steps"] == 20 and half["steps"] == 40
    assert full["monotone_z"] and half["monotone_z"]
    assert full["z_end"] - full["z_start"] == pytest.approx(0.10, abs=1e-3)
