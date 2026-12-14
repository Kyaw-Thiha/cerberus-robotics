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
DEVICE = "cuda:0"  # what the real env reports; the write tensors must go there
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
        """Reset the joint STATE; deliberately leave the command buffer alone.

        `Articulation.reset` -> `actuators.reset` restores the targets in Lab 3.0, but the review (N7) could not
        verify that from the source and the runner must not depend on it — so the fake keeps a stale command buffer
        and `test_pre_settle_holds_a_known_open_finger_value` proves the pre-settle does not trust it.
        """
        self.data.joint_pos[:] = self.initial
        self.data.joint_vel[:] = [0.0] * N_JOINTS
        self._refresh()

    # -- Lab API used by q4_rigid ----------------------------------------------------------------------
    def find_joints(self, names, preserve_order=True):
        ids, resolved = [], []
        for name in names:
            ids.append(JOINT_IDS[name])
            resolved.append(name)
        return ids, resolved

    @staticmethod
    def _rows(obj):
        """Rows of a batched write: a plain nested list, or a tensor-like object with `.data`."""
        if hasattr(obj, "data") and not isinstance(obj, (list, tuple)):
            return obj.data
        return obj

    def set_joint_position_target_index(self, *, target, joint_ids=None, env_ids=None, full_data=False):
        ids = list(range(N_JOINTS)) if joint_ids is None else list(joint_ids)
        rows = self._rows(target)
        for col, jid in enumerate(ids):
            self.data.joint_pos_target[jid] = float(rows[0][col])
        self.target_writes.append({"ids": ids, "values": [float(v) for v in rows[0]], "raw": target})

    def write_joint_position_to_sim_index(self, *, position, joint_ids=None, env_ids=None):
        rows = self._rows(position)
        ids = list(range(len(rows[0]))) if joint_ids is None else list(joint_ids)
        for jid, value in zip(ids, rows[0]):
            self.data.joint_pos[jid] = float(value)
        self.teleports.append({"ids": ids, "values": [float(v) for v in rows[0]], "raw": position})

    def write_joint_velocity_to_sim_index(self, *, velocity, joint_ids=None, env_ids=None):
        rows = self._rows(velocity)
        ids = list(range(len(rows[0]))) if joint_ids is None else list(joint_ids)
        for jid, value in zip(ids, rows[0]):
            self.data.joint_vel[jid] = float(value)
        self.velocity_writes = getattr(self, "velocity_writes", [])
        self.velocity_writes.append({"ids": ids, "raw": velocity})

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
    """Rigid fake object. `rest_z` (when given) models the spawn drop: z falls by 1 mm per physics step."""

    def __init__(self, pos=(0.34, 0.10, 0.324), quat=(0.0, 0.0, 0.0, 1.0), rest_z=None):
        self.data = SimpleNamespace(root_pos_w=[list(pos)], root_quat_w=[list(quat)])
        self.rest_z = rest_z

    def step(self):
        if self.rest_z is not None:
            z = self.data.root_pos_w[0][2]
            if z > self.rest_z:
                self.data.root_pos_w[0][2] = max(self.rest_z, z - 0.001)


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
        self.cube.step()


class FakeSim:
    def __init__(self):
        self.reset_calls = 0
        self.render_calls = 0
        self.events = []

    def step(self, render=False):
        return None

    def render(self):
        self.render_calls += 1
        self.events.append("render")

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
        self.device = DEVICE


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


class StubTensor:
    def __init__(self, data, dtype=None, device=None):
        self.data = data
        self.dtype = dtype
        self.device = device
        self.shape = (len(data), len(data[0]))


class StubTorch:
    """Just enough of torch to prove WHAT the runner hands to the articulation."""

    float32 = "torch.float32"

    def __init__(self):
        self.calls = []
        self.seeds = []

    def tensor(self, data, dtype=None, device=None):
        self.calls.append({"data": data, "dtype": dtype, "device": device})
        return StubTensor(data, dtype, device)

    def manual_seed(self, value):
        self.seeds.append(value)


def make_runner(tmp_path, spec=None, attempts=1, robot=None, cube=None, torch_module=None):
    robot = robot or FakeRobot()
    cube = cube or FakeCube()
    env = FakeEnv(robot, cube)
    base = {"procedure": "rung1_rigid", "cube_start": "pad_midpoint"}
    base.update(spec or {})
    writer = q4trace.TraceWriter(tmp_path / "trace.jsonl", tmp_path / "arm_error.jsonl",
                                 tmp_path / "contact_normals.jsonl")
    FakeStills.calls = []
    runner = rigid.RigidRunner(env, base, writer, out_dir=tmp_path, attempts=attempts,
                               variant="G0", stills_factory=None, torch_module=torch_module,
                               reset_fn=lambda e: (e.sim.reset(), e.scene.robot.reset_fake()))
    return runner, env, robot, writer


def rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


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
    # writes: pre-settle (reset pose), one grasp write before the settle phase, then one per close step
    settle_close_targets = [w["values"][:6] for w in robot.target_writes[1: 1 + 1 + 40]]
    for values in settle_close_targets:
        assert values == pytest.approx(planned, abs=1e-12)
    # ... and it does not equal the measured pose: bias the observation and the targets must not change
    runner2, env2, robot2, _ = make_runner(tmp_path / "biased", robot=FakeRobot())
    robot2.bias = (0.0006, -0.0004, 0.0008)  # 1.1 mm: below the 2 mm FK gate
    report2 = runner2.run()
    assert report2["attempts"][0]["status"] == "done"
    for a, b in zip(robot2.target_writes[1:21], robot.target_writes[1:21], strict=True):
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
    first_close = next(i for i, w in enumerate(robot.target_writes) if w["values"][6] != 0.044)
    close_targets = [w["values"][6] for w in robot.target_writes[first_close:first_close + 40]]
    assert close_targets[0] == pytest.approx(0.044 - 0.044 / 10.0)  # first ramp step (10 steps over 0.5 s)
    assert close_targets[9] == pytest.approx(0.0)  # ramp complete after 0.5 s
    assert all(v == 0.0 for v in close_targets[10:])

    runner2, env2, robot2, _ = make_runner(tmp_path / "step")
    runner2.run()
    first_close2 = next(i for i, w in enumerate(robot2.target_writes) if w["values"][6] != 0.044)
    stepped = [w["values"][6] for w in robot2.target_writes[first_close2:first_close2 + 40]]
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


def test_plans_from_the_settled_cube_pose(tmp_path):
    """H2: the plan must use the settled cube, not the 6 mm-high spawn pose (the recorder's pre-settle)."""
    cube = FakeCube(pos=(0.34, 0.10, 0.330), rest_z=0.324)
    runner, env, robot, writer = make_runner(tmp_path, cube=cube)
    report = runner.run()
    attempt = report["attempts"][0]
    assert attempt["status"] == "done", attempt
    assert attempt["pre_settle"]["steps"] == rigid.PRE_SETTLE_STEPS
    # the plan is in the base frame: settled 0.324 world - 0.335 base = -0.011 (the spawn pose would give -0.005)
    assert attempt["grasp"]["pos_des"][2] == pytest.approx(0.324 - BASE_Z, abs=1e-6)
    assert abs(attempt["offset"]["approach_axis_mm"]) <= 8.0


def test_offset_gate_covers_the_approach_axis(tmp_path, monkeypatch):
    """H2: a 12 mm approach-axis pad offset refuses the trial instead of running it silently."""
    original = rigid.RigidRunner._pads

    def shifted_pads(self):
        pads, quats = original(self)
        rot = kin.matrix_from_quat(self._tcp()[1])
        return ([[pads[i][j] + 0.012 * rot[j][0] for j in range(3)] for i in range(len(pads))], quats)

    monkeypatch.setattr(rigid.RigidRunner, "_pads", shifted_pads)
    runner, env, robot, writer = make_runner(tmp_path)
    report = runner.run()
    attempt = report["attempts"][0]
    assert attempt["status"] == "offset_out_of_tolerance", attempt.get("offset")
    assert not attempt["offset"]["gates"]["approach_axis_ok"]
    assert not [r for r in rows(tmp_path / "trace.jsonl") if r["phase"] == "close"]
    assert report["status"] == "not_run"


def test_trace_file_appears_only_with_the_first_row(tmp_path):
    writer = q4trace.TraceWriter(tmp_path / "trace.jsonl", tmp_path / "arm_error.jsonl")
    assert not (tmp_path / "trace.jsonl").exists()
    writer.write({"attempt": 0, "step": 1, "phase": "settle"})
    assert (tmp_path / "trace.jsonl").is_file()
    assert len(rows(tmp_path / "trace.jsonl")) == 1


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
    # an empty trace must not exist at all: an empty file looks like a fresh artefact to the launcher (H4)
    assert not (tmp_path / "trace.jsonl").exists()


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


# ---------------------------------------------------------------------------------------------------------
# review C1: the writes must be float32 tensors on the env device, not lists
# ---------------------------------------------------------------------------------------------------------
def test_joint_writes_are_float32_tensors_on_the_env_device(tmp_path):
    stub = StubTorch()
    runner, env, robot, writer = make_runner(tmp_path, torch_module=stub)
    report = runner.run()
    assert report["status"] == "done"
    assert report["write_kind"] == "torch.Tensor"
    assert robot.target_writes and robot.teleports and robot.velocity_writes
    for write in robot.target_writes:
        raw = write["raw"]
        assert isinstance(raw, StubTensor), type(raw)
        assert raw.dtype == "torch.float32"
        assert raw.device == DEVICE
        assert raw.shape == (1, 8)  # 6 arm joints + 2 fingers, in one batched write
        assert write["ids"] == [0, 1, 2, 3, 4, 5, 18, 19]
    for entry in robot.teleports + robot.velocity_writes:
        raw = entry["raw"]
        assert isinstance(raw, StubTensor)
        assert raw.dtype == "torch.float32" and raw.device == DEVICE
        assert raw.shape == (1, N_JOINTS)


def test_make_write_batch_values_and_fallback(monkeypatch):
    stub = StubTorch()
    batch = rigid.make_write_batch([1, 2.5, -3], "cuda:1", torch_module=stub)
    assert stub.calls == [{"data": [[1.0, 2.5, -3.0]], "dtype": "torch.float32", "device": "cuda:1"}]
    assert isinstance(batch, StubTensor) and batch.shape == (1, 3)
    # laptop / no torch: the fake env sees a nested list and the report says so (write_kind == "list")
    monkeypatch.setattr(rigid, "_import_torch", lambda: None)
    assert rigid.make_write_batch([1, 2], "cpu") == [[1.0, 2.0]]


# ---------------------------------------------------------------------------------------------------------
# review L1: the mirrored grasp retry
# ---------------------------------------------------------------------------------------------------------
def test_plan_grasp_retries_the_mirrored_yaw_when_plus90_fails():
    cube_quat = (0.0, 0.0, 0.0, 1.0)
    eef_quat = (0.0, 0.0, 0.0, 1.0)
    plus = rigid.plan_grasp(CHAIN, (0.34, 0.10, -0.011), cube_quat, eef_quat)
    assert plus["ik"]["converged"] and plus["mirrored"] is False
    # y < 0: the +90 solve pins joint6 at its limit; the mirror is the same pair of faces and must be used
    minus = rigid.plan_grasp(CHAIN, (0.34, -0.10, -0.011), cube_quat, eef_quat)
    assert minus["ik"]["converged"], minus["ik"]
    assert minus["mirrored"] is True
    assert minus["grasp_yaw_rad"] == pytest.approx(-math.pi / 2.0)


def test_first_lift_command_for_a_y_negative_cube_is_reachable(tmp_path):
    cube = FakeCube(pos=(0.34, -0.10, 0.324))
    runner, env, robot, writer = make_runner(tmp_path, cube=cube)
    report = runner.run()
    assert report["attempts"][0]["status"] == "done", report["attempts"][0].get("errors")


# ---------------------------------------------------------------------------------------------------------
# review M2: a crash inside an attempt keeps the runner report
# ---------------------------------------------------------------------------------------------------------
def test_a_crash_inside_an_attempt_returns_the_report(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)

    def boom(dt=None):
        raise RuntimeError("physics exploded")

    env.scene.update = boom
    report = runner.run()
    assert report["status"] == "error"
    assert "physics exploded" in report["error"]
    assert "traceback" in report
    assert report["attempts_requested"] == 1
    assert report["attempts_done"] == 0


# ---------------------------------------------------------------------------------------------------------
# video capture (review driver H5)
# ---------------------------------------------------------------------------------------------------------
class FakeVideo:
    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.frames = 0
        self.stills = []
        self.closed = False
        self.added = []

    def add(self, frame):
        self.frames += 1
        self.added.append(frame)

    def close(self):
        self.closed = True


def test_video_frames_are_added_every_n_steps_and_the_writer_is_closed(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    made = {}

    def factory(index):
        video = made[index] = FakeVideo(tmp_path / f"attempt_{index:02d}.mp4", 10)

        def capture():
            env.sim.events.append("capture")
            return "frame"

        return video, capture

    runner.video_factory = factory
    runner.capture_every = 5
    report = runner.run()
    attempt = report["attempts"][0]
    assert attempt["status"] == "done"
    video = made[0]
    assert video.closed is True
    total_steps = rigid.DEFAULT_SETTLE_STEPS + 40 + 20 + 20
    assert video.frames == math.ceil(total_steps / 5)
    assert attempt["video"]["frames"] == video.frames
    assert attempt["video"]["path"].endswith("attempt_00.mp4")
    # N1: every captured frame is preceded by a sim.render(), the way every proven capture site does it
    pattern = env.sim.events
    assert pattern[:4] == ["render", "capture", "render", "capture"]
    assert pattern.count("render") == video.frames == pattern.count("capture")


def test_a_raising_camera_never_costs_the_trial(tmp_path):
    runner, env, robot, writer = make_runner(tmp_path)
    video = FakeVideo(tmp_path / "attempt_00.mp4", 10)

    def factory(index):
        def boom():
            raise RuntimeError("RTX out of memory")

        return video, boom

    runner.video_factory = factory
    runner.capture_every = 1
    report = runner.run()
    assert report["attempts"][0]["status"] == "done"
    assert video.closed
    assert report["attempts"][0]["video"]["errors"]


# ---------------------------------------------------------------------------------------------------------
# review second pass N2 / N7 / N9 / N10
# ---------------------------------------------------------------------------------------------------------
def test_a_crash_closes_the_video_writer(tmp_path):
    """N2: the per-attempt writer must be closed in a finally so the MP4 survives a crash."""
    runner, env, robot, writer = make_runner(tmp_path)
    video = FakeVideo(tmp_path / "attempt_00.mp4", 10)
    runner.video_factory = lambda index: (video, lambda: "frame")
    runner.capture_every = 1

    def boom(dt=None):
        raise RuntimeError("physics exploded")

    env.scene.update = boom
    report = runner.run()
    assert report["status"] == "error"
    assert video.closed is True


def test_pre_settle_holds_a_known_open_finger_value(tmp_path):
    """N7: a stale closed command in the buffer must not be re-applied during the pre-settle."""
    runner, env, robot, writer = make_runner(tmp_path)
    robot.data.joint_pos_target[18] = 0.0  # a stale closed command that a reset may or may not clear
    robot.data.joint_pos_target[19] = 0.0
    runner.settle_steps = 1
    report = runner.run()
    assert report["attempts"][0]["status"] == "done"
    first = robot.target_writes[0]
    assert first["values"][6:] == [0.044, 0.044]


def test_a_refused_variant_has_a_top_level_reason(tmp_path):
    """N9: report.json must carry status + reason at the top level for a fully refused variant."""
    runner, env, robot, writer = make_runner(tmp_path)
    robot.bias = (0.05, 0.0, 0.0)
    report = runner.run()
    assert report["status"] == "not_run"
    assert report["reason"].startswith("FK disagrees")
    assert report["not_run"] == report["reason"]


def test_all_refused_attempts_put_the_status_in_the_reason(tmp_path, monkeypatch):
    original = rigid.RigidRunner._pads

    def shifted(self):
        pads, quats = original(self)
        rot = kin.matrix_from_quat(self._tcp()[1])
        return ([[pads[i][j] + 0.012 * rot[j][0] for j in range(3)] for i in range(len(pads))], quats)

    monkeypatch.setattr(rigid.RigidRunner, "_pads", shifted)
    runner, env, robot, writer = make_runner(tmp_path, attempts=2)
    report = runner.run()
    assert report["status"] == "not_run"
    assert "offset_out_of_tolerance" in report["reason"]
    assert "2 attempts" in report["reason"]


def test_offset_tolerance_is_a_spec_key(tmp_path, monkeypatch):
    """N10: offset_tol_mm can be raised without editing code; it is recorded on the report."""
    original = rigid.RigidRunner._pads

    def shifted(self):
        pads, quats = original(self)
        rot = kin.matrix_from_quat(self._tcp()[1])
        return ([[pads[i][j] + 0.012 * rot[j][0] for j in range(3)] for i in range(len(pads))], quats)

    monkeypatch.setattr(rigid.RigidRunner, "_pads", shifted)
    strict, env_s, _, _ = make_runner(tmp_path / "strict")
    assert strict.run()["attempts"][0]["status"] == "offset_out_of_tolerance"

    lonely, env_l, robot_l, _ = make_runner(tmp_path / "loose", spec={"offset_tol_mm": 20.0})
    report = lonely.run()
    assert report["attempts"][0]["status"] == "done"
    assert report["offset_tol_mm"] == 20.0
    assert report["attempts"][0]["offset"]["gates"]["tol_mm"] == 20.0
