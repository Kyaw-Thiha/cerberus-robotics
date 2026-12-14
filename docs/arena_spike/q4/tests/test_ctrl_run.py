"""Q4 q4_run: exit codes (0 / 3 / 4), the artefact set, and the trace parsing with the unchanged Q3 parser.

The rigid path is driven end to end on the fake env from `test_ctrl_rigid` with an injected `build` (the real one
launches Kit); the read-back gate is the real `run_rigid` code path with a fake `q4_physics` stand-in. The pick path's
Isaac build cannot run on this laptop — its pure pieces (argv, refusal rules) are tested here and its end-to-end fake
is the driver's `q4_fake_run.py`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_Q4 = Path(__file__).resolve().parents[1]
_REPO = _Q4.parents[2]
_Q3 = _REPO / "docs" / "arena_spike" / "q3"
for _p in (str(_Q4), str(_Q3), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import q4_run


def _load_rigid_fixture():
    spec = importlib.util.spec_from_file_location("tcr_fixture", _Q4 / "tests" / "test_ctrl_rigid.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIX = _load_rigid_fixture()


class FakePhysics:
    def __init__(self, ok: bool = True):
        self.ok = ok

    def asset_for(self, spec):
        return ""

    def apply_physics_overrides(self, cfg, spec):
        return {"applied_by": "fake"}

    def install_runtime_physics(self, env, spec):
        return {"installed": True}

    def observe_physics(self, env, stage, spec):
        return {"observed_by": "fake"}

    def verify_physics(self, spec, observed):
        return {"ok": self.ok, "checks": [{"name": "fake", "ok": self.ok}],
                "failures": [] if self.ok else ["fake knob not applied"]}


def _args(tmp_path, **kw):
    ns = q4_run.build_parser().parse_args(
        ["--variant", kw.pop("variant", "G0"), "--spec-json", "{}", "--attempts", str(kw.pop("attempts", 1)),
         "--out-dir", str(tmp_path)]
    )
    return ns


def _fake_build(ok=True):
    def build(args, spec, out, physics):
        robot = FIX.FakeRobot()
        env = FIX.FakeEnv(robot, FIX.FakeCube())
        env.reset_fn = lambda e: (e.sim.reset(), e.scene.robot.reset_fake())
        return env, {"fake": "applied"}

    return build


@pytest.fixture(autouse=True)
def _stub_torch(monkeypatch):
    """The box always has torch; the laptop does not. Without this, run_rigid correctly refuses (review N5)."""
    monkeypatch.setattr(q4_run.q4_rigid, "_import_torch", lambda: FIX.StubTorch())


@pytest.fixture()
def no_exit(monkeypatch):
    codes = []
    monkeypatch.setattr(q4_run, "_EXIT_FN", lambda code: codes.append(code))
    return codes


def test_exit_0_writes_the_contract_artefacts_and_the_trace_parses(tmp_path):
    args = _args(tmp_path)
    spec = {"procedure": "rung1_rigid", "cube_start": "pad_midpoint"}
    rc = q4_run.run_rigid(args, spec, tmp_path, build=_fake_build(), physics=FakePhysics(ok=True),
                          stills_factory=None)
    assert rc == q4_run.EXIT_OK
    for name in ("trace.jsonl", "report.json", "physics_dump.json", "readback.json",
                 "contact_normals.jsonl", "arm_error.jsonl"):
        assert (tmp_path / name).is_file(), name
    assert not (tmp_path / "summary.json").exists()  # the driver derives it, never the runner
    doc = json.loads((tmp_path / "readback.json").read_text())
    assert doc["ok"] is True
    assert doc["source"] == "q4_physics"
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "done" and report["attempts_done"] == 1
    import q3_arena_driver

    trials = q3_arena_driver.parse_trace(tmp_path / "trace.jsonl")
    assert len(trials) == 1
    arm_rows = [json.loads(line) for line in (tmp_path / "arm_error.jsonl").read_text().splitlines() if line]
    assert arm_rows and "arm_joint_tracking_err_rad" in arm_rows[0]


def test_exit_3_when_the_readback_gate_fails(tmp_path):
    args = _args(tmp_path)
    spec = {"procedure": "rung1_rigid"}
    rc = q4_run.run_rigid(args, spec, tmp_path, build=_fake_build(), physics=FakePhysics(ok=False))
    assert rc == q4_run.EXIT_NOT_RUN
    doc = json.loads((tmp_path / "readback.json").read_text())
    assert doc["ok"] is False and doc["failures"] == ["fake knob not applied"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "readback_failed"
    assert not (tmp_path / "trace.jsonl").exists()


def test_exit_3_for_an_unsupported_mount_or_absolute_ik(tmp_path, no_exit):
    rc = q4_run.main(["--variant", "R3_mount0.0", "--out-dir", str(tmp_path),
                      "--spec-json", json.dumps({"procedure": "pick_pipeline", "mount_z_m": 0.0})])
    assert rc == q4_run.EXIT_NOT_RUN
    doc = json.loads((tmp_path / "readback.json").read_text())
    assert "NOT SUPPORTED: mount_z_m" in doc["reason"]

    rc = q4_run.main(["--variant", "K_absIK", "--out-dir", str(tmp_path / "abs"),
                      "--spec-json", json.dumps({"procedure": "pick_pipeline", "ik_mode": "absolute"})])
    assert rc == q4_run.EXIT_NOT_RUN
    assert "ik_mode=absolute" in json.loads((tmp_path / "abs" / "readback.json").read_text())["reason"]


def test_mount_z_equal_to_the_baked_value_is_accepted(tmp_path):
    assert q4_run.unsupported_reason({"procedure": "pick_pipeline", "mount_z_m": 0.07}) is None


def test_exit_4_when_the_build_raises(tmp_path):
    def build(args, spec, out, physics):
        raise RuntimeError("gym.make exploded")

    rc = q4_run.run_rigid(_args(tmp_path), {"procedure": "rung1_rigid"}, tmp_path, build=build,
                          physics=FakePhysics())
    assert rc == q4_run.EXIT_BUILD
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "build_failed"
    assert "gym.make exploded" in report["error"]


def test_lab_reference_is_a_documented_not_available(tmp_path):
    rc = q4_run.main(["--variant", "REF_LAB", "--out-dir", str(tmp_path),
                      "--spec-json", json.dumps({"procedure": "lab_reference"})])
    assert rc == q4_run.EXIT_NOT_RUN
    assert "NOT AVAILABLE" in json.loads((tmp_path / "readback.json").read_text())["reason"]


def test_recorder_argv_carries_every_hold_knob(tmp_path):
    args = _args(tmp_path)
    spec = {"hold": "closed_loop", "lift_speed_scale": 0.5, "settle_delay_s": 0.3, "pick_center_dz": -0.012,
            "close_pause_steps": 40, "lift_speed_m_s": 0.1, "max_episode_steps": 600}
    argv = q4_run._recorder_args(args, spec)
    for flag, value in (("--hold_mode", "closed_loop"), ("--lift_speed_scale", "0.5"),
                        ("--settle_delay_s", "0.3"), ("--pick_center_dz", "-0.012"),
                        ("--close_pause_steps", "40"), ("--trace-attempts", "1")):
        assert flag in argv
        assert argv[argv.index(flag) + 1] == value, flag
    assert argv[0] == "record"


def test_runtime_spec_drops_driver_only_keys():
    spec = {"procedure": "rung1_rigid", "trials": 10, "kind": "rung1", "label": "x", "attempts": 3,
            "hold": "as_run"}
    assert q4_run._runtime_spec(spec) == {"procedure": "rung1_rigid", "hold": "as_run"}


def test_stills_labels_follow_the_phase_boundaries():
    seq = ["above_pick", "descend_pick", "close", "close", "lift", "lift", "above_place", "open"]
    labels = []
    previous = None
    for phase in seq:
        labels += list(q4_run.stills_labels_for(previous, phase))
        previous = phase
    assert labels == ["pregrasp", "close_end", "lift_top"]


@pytest.mark.parametrize("name", ["q4_run.py", "q4_rigid.py", "q4_kin.py", "q4_trace.py", "q4_hold.py"])
def test_runner_modules_do_not_import_isaaclab_at_module_scope(name):
    import ast

    tree = ast.parse((_Q4 / name).read_text())
    top_level = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            top_level.append(node.module or "")
    banned = ("isaaclab", "isaaclab_arena", "omni", "pxr", "torch", "gymnasium")
    assert not [m for m in top_level if m.split(".")[0] in banned], (name, top_level)


# ---------------------------------------------------------------------------------------------------------
# review M6 / L5: refusals decided before any Kit launch, and the right exit code
# ---------------------------------------------------------------------------------------------------------
def test_missing_urdf_is_exit_3_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(q4_run.q4_rigid.kin, "DEFAULT_URDF", Path("/nonexistent/go2_arx5.urdf"))
    reason = q4_run.unsupported_reason({"procedure": "rung1_rigid", "asset": "patched"})
    assert reason and reason.startswith("NOT SUPPORTED: URDF missing")
    assert "/nonexistent/go2_arx5.urdf" in reason
    rc = q4_run.main(["--variant", "G0", "--out-dir", str(tmp_path),
                      "--spec-json", json.dumps({"procedure": "rung1_rigid"})])
    assert rc == q4_run.EXIT_NOT_RUN


def test_missing_asset_is_exit_3_not_run(tmp_path, monkeypatch):
    import q4_physics

    monkeypatch.setattr(q4_physics, "asset_for", lambda spec: "/nonexistent/go2_arx5_x.usd")
    reason = q4_run.unsupported_reason({"procedure": "pick_pipeline"})
    assert reason and "USD asset missing" in reason
    rc = q4_run.main(["--variant", "K1", "--out-dir", str(tmp_path),
                      "--spec-json", json.dumps({"procedure": "pick_pipeline"})])
    assert rc == q4_run.EXIT_NOT_RUN


def test_a_malformed_hold_is_exit_2(tmp_path):
    rc = q4_run.main(["--variant", "K9", "--out-dir", str(tmp_path),
                      "--spec-json", json.dumps({"procedure": "pick_pipeline", "hold": "nope"})])
    assert rc == q4_run.EXIT_BAD_SPEC == 2
    assert json.loads((tmp_path / "readback.json").read_text())["reason"].startswith("BAD SPEC:")


def test_an_unknown_asset_key_is_exit_2(tmp_path):
    rc = q4_run.main(["--variant", "G0", "--out-dir", str(tmp_path),
                      "--spec-json", json.dumps({"procedure": "rung1_rigid", "asset": "nonsense"})])
    assert rc == q4_run.EXIT_BAD_SPEC


# ---------------------------------------------------------------------------------------------------------
# review M5: the USD env vars must be set BEFORE the recorder import
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("function", ["run_pick", "_build_env_rigid"])
def test_usd_env_vars_are_set_before_the_recorder_import(function):
    import ast

    tree = ast.parse((_Q4 / "q4_run.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    env_lines = [n.lineno for n in ast.walk(fn)
                 if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Subscript) for t in n.targets)]
    import_lines = [n.lineno for n in ast.walk(fn)
                    if isinstance(n, ast.Import) and any(a.name == "scripts.arena_mimic_go2_arx5"
                                                         for a in n.names)]
    assert import_lines, f"{function} no longer imports the recorder"
    assert env_lines, f"{function} sets no os.environ keys"
    assert min(env_lines) < min(import_lines)


# ---------------------------------------------------------------------------------------------------------
# review M1: seeding for the rigid path
# ---------------------------------------------------------------------------------------------------------
def test_seed_random_and_torch_seeds_both():
    import random

    class StubTorch:
        def __init__(self):
            self.seeds = []

        def manual_seed(self, value):
            self.seeds.append(value)

    stub = StubTorch()
    out = q4_run.seed_random_and_torch(7, torch_module=stub)
    assert out == {"seed": 7, "torch": True}
    assert stub.seeds == [7]
    first = [random.random() for _ in range(3)]
    q4_run.seed_random_and_torch(7, torch_module=stub)
    assert [random.random() for _ in range(3)] == first
    assert q4_run.seed_random_and_torch(1, torch_module=None)["torch"] in (True, False)


# ---------------------------------------------------------------------------------------------------------
# review L4: the arm-error fallback and the stills sharing
# ---------------------------------------------------------------------------------------------------------
def test_arm_tracking_from_env_reads_the_articulation_directly():
    robot = FIX.FakeRobot()
    for jid, value in zip([0, 1, 2, 3, 4, 5], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]):
        robot.data.joint_pos[jid] = value
        robot.data.joint_pos_target[jid] = value - 0.01
    env = FIX.FakeEnv(robot, FIX.FakeCube())
    out = q4_run.arm_tracking_from_env(env)
    assert out["source"] == "direct"
    assert out["per_joint_rad"] == pytest.approx([0.01] * 6, abs=1e-9)
    assert out["max_abs_rad"] == pytest.approx(0.01)


def test_shared_stills_builds_one_recorder_for_the_whole_run(tmp_path):
    made = []

    class Recorder:
        def __init__(self, env, out_dir, attempt):
            self.attempt = attempt
            made.append(self)

        def capture(self, label):
            return {"ok": True, "label": label, "attempt": self.attempt}

        def summary(self):
            return {"enabled": True, "attempt": self.attempt}

    shared = q4_run.SharedStills(Recorder)
    for attempt in (0, 1, 2):
        shared(None, tmp_path, attempt).capture("pregrasp")
    assert len(made) == 1  # one rig per run (M3)
    assert made[0].attempt == 2  # the attempt only changes the filename
    assert shared.summary()["attempt"] == 2


# ---------------------------------------------------------------------------------------------------------
# review H5: the capture keys q4_video.py needs
# ---------------------------------------------------------------------------------------------------------
def test_capture_keys_reach_the_recorder(tmp_path):
    spec = {"procedure": "pick_pipeline", "capture_dir": str(tmp_path / "video"),
            "capture_width": 480, "capture_height": 270, "capture_single": True,
            "capture_every": 2, "capture_fps": 12}
    argv = q4_run._recorder_args(_args(tmp_path), spec)
    assert argv[argv.index("--capture-dir") + 1] == str(tmp_path / "video")
    assert argv[argv.index("--capture-every") + 1] == "2"
    assert argv[argv.index("--capture-fps") + 1] == "12"
    assert argv[argv.index("--capture-attempts") + 1] == "1"
    assert spec["capture_single"] is True  # applied by the _make_capture_rig patch, not a recorder flag


def test_stills_only_uses_no_video_directory(tmp_path):
    argv = q4_run._recorder_args(_args(tmp_path), {"procedure": "pick_pipeline"})
    assert argv[argv.index("--capture-dir") + 1].endswith("stills_video")
    assert argv[argv.index("--capture-attempts") + 1] == "0"


def test_report_carries_attempts_requested(tmp_path):
    args = _args(tmp_path, attempts=2)
    spec = {"procedure": "rung1_rigid", "cube_start": "pad_midpoint"}
    rc = q4_run.run_rigid(args, spec, tmp_path, build=_fake_build(), physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_OK
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["attempts_requested"] == 2
    assert report["attempts_done"] == 2


def test_exit_3_when_the_readback_observer_raises(tmp_path):
    """Review L3: an observer exception is a FAILED gate (exit 3, readback.json), not a build failure (exit 4)."""
    class RaisingPhysics(FakePhysics):
        def observe_physics(self, env, stage, spec):
            raise RuntimeError("stage traversal exploded")

    rc = q4_run.run_rigid(_args(tmp_path), {"procedure": "rung1_rigid"}, tmp_path,
                          build=_fake_build(), physics=RaisingPhysics())
    assert rc == q4_run.EXIT_NOT_RUN
    doc = json.loads((tmp_path / "readback.json").read_text())
    assert doc["ok"] is False
    assert "read-back observer raised" in doc["failures"]
    assert json.loads((tmp_path / "report.json").read_text())["status"] == "readback_failed"


def test_run_rigid_refuses_when_torch_is_missing(tmp_path, monkeypatch):
    """Review N5: no torch would mean Python-list joint writes (the C1 defect) — refuse with exit 3."""
    monkeypatch.setattr(q4_run.q4_rigid, "_import_torch", lambda: None)
    spec = {"procedure": "rung1_rigid", "cube_start": "pad_midpoint"}
    rc = q4_run.run_rigid(_args(tmp_path), spec, tmp_path, build=_fake_build(), physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_NOT_RUN
    doc = json.loads((tmp_path / "readback.json").read_text())
    assert doc["ok"] is False and doc["not_run"] is True
    assert "torch is unavailable" in doc["reason"]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "not_run" and "torch is unavailable" in report["reason"]
    assert not (tmp_path / "trace.jsonl").exists()


def test_video_factory_only_when_capture_is_requested(tmp_path):
    assert q4_run._video_factory({}, tmp_path, None, None) is None
    factory = q4_run._video_factory({"capture_dir": str(tmp_path / "v")}, tmp_path, None, None)
    assert callable(factory)  # the rig is built lazily inside, on the box


def test_run_rigid_wires_the_video_factory_into_the_runner(tmp_path, monkeypatch):
    made = []

    class FakeVideo:
        def __init__(self, path, fps):
            self.path = path
            self.fps = fps
            self.frames = 0
            self.stills = []
            made.append(self)

        def add(self, frame):
            self.frames += 1

        def close(self):
            pass

    def build3(args, spec, out, physics):
        env, applied = _fake_build()(args, spec, out, physics)
        return env, applied, None

    monkeypatch.setattr(q4_run, "_video_factory",
                        lambda spec, out, env, opts: (lambda index: (FakeVideo(out / f"attempt_{index:02d}.mp4", 10),
                                                                    lambda: "frame")))
    spec = {"procedure": "rung1_rigid", "cube_start": "pad_midpoint", "capture_dir": str(tmp_path / "v")}
    rc = q4_run.run_rigid(_args(tmp_path), spec, tmp_path, build=build3, physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_OK
    assert made and made[0].frames > 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["attempts"][0]["video"]["frames"] == made[0].frames


def test_run_rigid_keeps_the_report_when_an_attempt_crashes(tmp_path):
    """Review M2: a crash inside an attempt must leave the runner's report.json (status error), not a crash stub."""
    def build(args, spec, out, physics):
        env, applied = _fake_build()(args, spec, out, physics)

        def boom(dt=None):
            raise RuntimeError("physics exploded")

        env.scene.update = boom
        return env, applied

    rc = q4_run.run_rigid(_args(tmp_path), {"procedure": "rung1_rigid"}, tmp_path,
                          build=build, physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_BUILD
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "error"
    assert "physics exploded" in report["error"]
    assert report["attempts_requested"] == 1
    assert report["attempts_done"] == 0


# ---------------------------------------------------------------------------------------------------------
# review N3 / N14 / N6: the PICK path's wiring, with a fake recorder/gym/q3 module (the real import needs torch)
# ---------------------------------------------------------------------------------------------------------
class _FakeRec:
    """Stands in for scripts.arena_mimic_go2_arx5: the three seams run_pick patches, plus a main() that drives them."""

    def __init__(self, rows=None):
        self.TRACE_META = {}
        self.rows_written = []
        self.reports = []
        self.capture_rig_result = None
        self.gym = None  # set by the fixture: the (patched) gymnasium stand-in
        self._rows = rows or ["settle", "above_pick", "close", "close", "lift", "lift", "above_place"]
        self._trace_row = self._base_trace_row

    @staticmethod
    def _compose_env(args, mimic):
        return "fake_env", {"cfg": True}, {}

    @staticmethod
    def _base_trace_row(**kwargs):
        row = {"attempt": 0, "step": kwargs.get("step", 0), "phase": kwargs.get("phase", ""),
               "finger_m": kwargs.get("finger_m", [0.044, 0.044]), "eef_z": 0.5, "pick_z": 0.324,
               "pick_xy": [0.0, 0.0], "success": False, "pad_w": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
               "pad_q_xyzw": [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], "eef_quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
        row.update(kwargs.get("extra") or {})
        return row

    def _write_report(self, path, report):
        self.reports.append(json.loads(json.dumps(report, default=str)))
        Path(path).write_text(json.dumps(report, default=str))
        return True

    def _make_capture_rig(self, env, opts):
        raise AssertionError("run_pick must patch _make_capture_rig before main() runs")

    def main(self, argv):
        rec = self
        name, cfg, _kwargs = rec._compose_env(object(), True)
        wrapped = rec.gym.make(name, cfg=cfg)  # run_pick patched gym.make on this object
        rec.capture_rig_result = rec._make_capture_rig(wrapped.unwrapped, None)
        for i, phase in enumerate(self._rows):
            rec.rows_written.append(rec._trace_row(step=i + 1, phase=phase, finger_m=[0.044, 0.044]))
        rec._write_report(Path(argv[argv.index("--report") + 1]), {"passed": False, "metrics": {}, "progress": {}})
        return 0


class _Wrapped:
    def __init__(self, env):
        self.unwrapped = env


class _FakeGym:
    def __init__(self, env):
        self.env = env

    def make(self, *a, **k):
        return _Wrapped(self.env)


class _FakeQ3:
    def __init__(self):
        self.STATE = {}
        self.probe_installs = []

    def install_step_probe(self, env, cube_key):
        self.probe_installs.append(cube_key)  # deliberately leaves STATE["sample"] empty (the L4 case)

    def physics_dump(self, env, applied):
        return {"applied": applied, "fake": True}


@pytest.fixture()
def fake_pick_world(monkeypatch):
    import scripts as scripts_pkg

    robot = FIX.FakeRobot()
    env = FIX.FakeEnv(robot, FIX.FakeCube())
    rec = _FakeRec()
    gym = _FakeGym(env)
    rec.gym = gym
    q3 = _FakeQ3()
    monkeypatch.setitem(sys.modules, "scripts.arena_mimic_go2_arx5", rec)
    monkeypatch.setattr(scripts_pkg, "arena_mimic_go2_arx5", rec, raising=False)
    monkeypatch.setitem(sys.modules, "gymnasium", gym)
    monkeypatch.setitem(sys.modules, "q3_arena_run", q3)
    made = []

    class Recorder:
        def __init__(self, e, out_dir, attempt):
            self.attempt = attempt
            made.append(self)

        def capture(self, label):
            made[-1].labels.append(label) if hasattr(made[-1], "labels") else None
            return {"ok": True, "label": label, "attempt": self.attempt}

        def summary(self):
            return {"enabled": True, "attempt": self.attempt}

    for obj in made:
        obj.labels = []
    robot.labels = []

    def factory(e, out_dir, attempt):
        rec_ = Recorder(e, out_dir, attempt)
        rec_.labels = []
        return rec_

    monkeypatch.setattr(q4_run, "_stills_factory", lambda: q4_run.SharedStills(factory))
    return {"rec": rec, "env": env, "robot": robot, "gym": gym, "q3": q3, "made": made}


def test_pick_path_wires_the_arm_error_fallback_stills_and_diagnostics(tmp_path, fake_pick_world):
    """N3 (L4 wiring) + N14 + N6: deleting the fallback block or the diagnostics would turn this red."""
    spec = {"procedure": "pick_pipeline", "hold": "closed_loop", "pick_center_dz": -0.012}
    rc = q4_run.run_pick(_args(tmp_path), spec, tmp_path, physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_OK

    # L4 wiring: no probe sample at all, yet every trace row got a direct arm-error read
    arm_rows = [json.loads(line) for line in (tmp_path / "arm_error.jsonl").read_text().splitlines() if line]
    assert arm_rows, "arm_error.jsonl is empty"
    assert all(row.get("arm_joint_tracking_err_rad") for row in arm_rows)
    assert all(row["arm_joint_tracking_err_rad"].get("source") == "direct" for row in arm_rows)
    assert [r["arm_joint_tracking_source"] for r in fake_pick_world["rec"].rows_written] == ["direct"] * len(
        fake_pick_world["rec"].rows_written)

    # N6: the stills-only launch returns a neutral note, not an error
    assert fake_pick_world["rec"].capture_rig_result == (None, "not used (stills-only run: q4_stills owns the cameras)")
    assert "FAILED" not in str(fake_pick_world["rec"].capture_rig_result[1])

    # M3 + labels: one recorder, three labels read off the phase boundaries
    assert len(fake_pick_world["made"]) == 1
    assert fake_pick_world["made"][0].labels == ["pregrasp", "close_end", "lift_top"]

    # N14/diagnostics: the applied offset and the probe state are in the recorder's report.json
    q4_diag = fake_pick_world["rec"].reports[-1]["metrics"]["q4"]
    assert q4_diag["pick_center_dz"] == -0.012
    assert "verbatim" in q4_diag["pick_center_dz_clamp"]
    assert q4_diag["contact_probe"] == "installed"
    assert q4_diag["hold"] == "closed_loop"


def test_pick_path_gate_failure_writes_reason_and_exits_3(tmp_path, fake_pick_world, no_exit):
    # the gate lives inside gym.make, so it hard-exits (the recorder style); no trial may have run
    with pytest.raises(SystemExit):
        q4_run.run_pick(_args(tmp_path), {"procedure": "pick_pipeline"}, tmp_path, physics=FakePhysics(ok=False))
    assert no_exit == [q4_run.EXIT_NOT_RUN]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "readback_failed"
    assert report["reason"].startswith("read-back failed")
    assert not fake_pick_world["rec"].rows_written


def test_rigid_readback_document_records_the_offset_tolerance(tmp_path):
    """N10: the tolerance in force is in readback.json as well as report.json."""
    rc = q4_run.run_rigid(_args(tmp_path), {"procedure": "rung1_rigid", "offset_tol_mm": 12.0}, tmp_path,
                          build=_fake_build(), physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_OK
    doc = json.loads((tmp_path / "readback.json").read_text())
    assert doc["offset_tol_mm"] == 12.0
    assert json.loads((tmp_path / "report.json").read_text())["offset_tol_mm"] == 12.0


def test_attempt_video_prefixes_the_stills_with_the_attempt(tmp_path):
    """N4: a multi-attempt video run must not overwrite the previous attempt's stills."""
    cls = q4_run.attempt_video_class()
    for i in range(2):
        (tmp_path / f"still_{i:03d}.png").write_bytes(b"x")
    video = cls(tmp_path / "attempt_03.mp4", 10)
    video.stills = [str(tmp_path / "still_000.png"), str(tmp_path / "still_001.png")]
    video.close()
    names = sorted(p.name for p in tmp_path.glob("still_*.png"))
    assert names == ["still_03_000.png", "still_03_001.png"]
    assert sorted(Path(p).name for p in video.stills) == names


def test_rigid_build_calls_seed_random_and_torch(tmp_path, monkeypatch):
    """Review N3: deleting the seeding call site must turn a test red (the helper alone was already tested)."""
    import argparse

    import scripts as scripts_pkg

    class FakeBuildRec:
        BACKEND = "arena"
        GO2_ARX5_EMBODIMENT = object()

        class registry:
            @staticmethod
            def get_backend(name):
                class Backend:
                    def prepare_scene_env(self, scene_id):
                        return None

                    def register_embodiment(self, embodiment):
                        return None

                return Backend()

        class emb:
            @staticmethod
            def options_from_namespace(args):
                return "opts"

        @staticmethod
        def build_parser():
            class Parser:
                def parse_args(self, argv):
                    return argparse.Namespace(seed=5, capture_dir="", device="cuda:0")

            return Parser()

        @staticmethod
        def resolve_plan(args):
            return {"scene_id": "kitchen"}

        @staticmethod
        def _launch_app(args):
            return "app"

        @staticmethod
        def _purge_leaked_isaaclab_assets():
            return None

        @staticmethod
        def _compose_env(args, mimic):
            return "fake_env", {"cfg": 1}, {}

    monkeypatch.setitem(sys.modules, "scripts.arena_mimic_go2_arx5", FakeBuildRec)
    monkeypatch.setattr(scripts_pkg, "arena_mimic_go2_arx5", FakeBuildRec, raising=False)
    monkeypatch.setitem(sys.modules, "gymnasium", _FakeGym(FIX.FakeEnv(FIX.FakeRobot(), FIX.FakeCube())))
    monkeypatch.setitem(sys.modules, "q3_arena_run", _FakeQ3())
    calls = []
    monkeypatch.setattr(q4_run, "seed_random_and_torch",
                        lambda seed, torch_module=None: calls.append(seed) or {"seed": seed, "torch": True})
    env, applied, opts = q4_run._build_env_rigid(
        _args(tmp_path), {"procedure": "rung1_rigid", "asset": "patched"}, tmp_path, FakePhysics())
    assert calls == [5], "the rigid build must seed random+torch like the pick path (review M1/N3)"
    assert applied == {"applied_by": "fake"}
    assert opts == "opts"


def test_recorder_args_forward_place_offset_and_debug_closeup(tmp_path):
    spec = {"procedure": "pick_pipeline", "place_forward_offset_m": 0.04,
            "debug_closeup_camera": True, "debug_closeup_resolution": 256}
    argv = q4_run._recorder_args(_args(tmp_path), spec)
    assert argv[argv.index("--place_forward_offset_m") + 1] == "0.04"
    assert "--debug_closeup_camera" in argv
    assert argv[argv.index("--debug_closeup_resolution") + 1] == "256"
    off = q4_run._recorder_args(_args(tmp_path), {"procedure": "pick_pipeline"})
    assert "--debug_closeup_camera" not in off and "--place_forward_offset_m" not in off


def test_recorder_args_forward_spec_seed(tmp_path):
    argv = q4_run._recorder_args(_args(tmp_path), {"procedure": "pick_pipeline", "seed": 7})
    assert argv[argv.index("--seed") + 1] == "7"
    off = q4_run._recorder_args(_args(tmp_path), {"procedure": "pick_pipeline"})
    assert "--seed" not in off


def test_pick_trace_row_gets_per_pad_contact_force_from_probe_sample(tmp_path, fake_pick_world):
    q3 = fake_pick_world["q3"]
    sample = {
        "step": 1,
        "arm_joint_tracking": {"per_joint_rad": [0.0] * 6, "max_abs_rad": 0.0},
        "pad_cube_contacts": {
            "available": True,
            "pairs": [
                {"pad": "link7", "normal_force_sum_n": 12.5, "force_n": [12.5]},
                {"pad": "link8", "normal_force_sum_n": 14.0, "force_n": [14.0]},
            ],
            "total": 2,
        },
        "cube_net_force": {"available": True, "attr": "net_forces_w", "force_w": [0.0, 0.0, 26.5]},
    }
    q3.install_step_probe = lambda env, cube_key: q3.STATE.update(sample=sample)
    rc = q4_run.run_pick(_args(tmp_path), {"procedure": "pick_pipeline"}, tmp_path, physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_OK
    rows = fake_pick_world["rec"].rows_written
    assert rows, "no rows written"
    assert all(r["contact_normal_force_n"] == [12.5, 14.0] for r in rows)
    assert all(r["contact_normal_force_total_n"] == 26.5 for r in rows)
    assert all(r["contact_status"] == "ok" for r in rows)
    assert all(r["cube_net_force_w"]["force_w"] == [0.0, 0.0, 26.5] for r in rows)


def test_pick_trace_row_records_contact_failure_text(tmp_path, fake_pick_world):
    q3 = fake_pick_world["q3"]
    sample = {
        "step": 1,
        "arm_joint_tracking": None,
        "pad_cube_contacts": {"available": False, "error": "RuntimeError: boom", "pairs": []},
        "cube_net_force": {"available": False, "error": "no contact_sensor_*"},
    }
    q3.install_step_probe = lambda env, cube_key: q3.STATE.update(sample=sample)
    rc = q4_run.run_pick(_args(tmp_path), {"procedure": "pick_pipeline"}, tmp_path, physics=FakePhysics(ok=True))
    assert rc == q4_run.EXIT_OK
    rows = fake_pick_world["rec"].rows_written
    assert all(r["contact_normal_force_n"] is None for r in rows)
    assert all(r["contact_status"] == "RuntimeError: boom" for r in rows)
