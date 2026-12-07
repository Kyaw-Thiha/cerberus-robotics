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
