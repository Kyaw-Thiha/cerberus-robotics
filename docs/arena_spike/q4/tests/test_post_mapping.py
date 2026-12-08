"""Post-acceptance argument mapping: a REAL committed_config.json from the fake ladder -> recorder/step arguments.

The committed config is produced by running ``q4_ladder_driver.py --mode fake`` (the same end-to-end gate as
``test_driver_gate.py``), so the spec keys, the driver-only keys and the acceptance shape are the real ones. The
recorder argv must come from ``q4_run._recorder_args`` (imported), not from a copy: the test asserts the properties
of that output and that ``seed_argv`` hands the same runtime spec to ``q4_run.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
Q4 = REPO / "docs/arena_spike/q4"
POST = Q4 / "post"
DRIVER = Q4 / "q4_ladder_driver.py"
for _p in (REPO, Q4, Q4.parent / "q3", POST):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import q4_post_run as P
import q4_run


def committed_config(tmp_path: Path) -> Path:
    """Run the real driver in fake mode; return its committed_config.json (or raise with the log)."""
    r2_root = tmp_path / "r2"
    r2_root.mkdir(exist_ok=True)
    conf = tmp_path / "rclone.conf"
    conf.write_text(f"[r2]\ntype = alias\nremote = {r2_root}\n")
    out = tmp_path / "ladder"
    cmd = [sys.executable, str(DRIVER), "--mode", "fake", "--fake-scenario", "default",
           "--out", str(out), "--r2-target", "r2:gate/q4", "--session-start-epoch", str(time.time())]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False,
                          env=dict(os.environ, RCLONE_CONFIG=str(conf)))
    assert proc.returncode == 0, proc.stderr[-3000:]
    path = out / "committed_config.json"
    assert path.is_file(), proc.stdout[-2000:]
    return path


def test_committed_config_maps_to_the_recorder_argv(tmp_path):
    path = committed_config(tmp_path)
    doc = json.loads(path.read_text())
    assert doc["passed"] is True and doc["held"] >= 5
    spec = P.load_committed(path)
    assert spec == doc["spec"]
    # the driver-only key is stripped exactly like q4_specs.runtime_spec
    assert "trials" not in P.runtime_spec(spec)
    assert P.runtime_spec(spec) == {k: v for k, v in spec.items() if k != "trials"}

    argv = P.recorder_argv(spec, 10, "/data/post/seed")
    assert argv[0] == "record" and "--headless" in argv
    assert argv[argv.index("--num_demos") + 1] == "10"
    assert argv[argv.index("--max_attempts") + 1] == "10"
    assert argv[argv.index("--output") + 1] == "/data/post/seed/demos.hdf5"
    assert argv[argv.index("--hold_mode") + 1] == spec["hold"]
    # the same mapping q4_run builds for this spec: compare with a direct call, not with a copy of its code
    class Args:
        attempts = 10
        out_dir = "/data/post/seed"
        pick_kind = "arena"

    assert argv == q4_run._recorder_args(Args(), P.runtime_spec(spec))


def test_seed_step_runs_q4_run_with_the_same_spec(tmp_path):
    spec = P.load_committed(committed_config(tmp_path))
    cmd = P.seed_argv(spec, 10, "/data/post/seed")
    assert cmd[1].endswith("docs/arena_spike/q4/q4_run.py")
    assert cmd[cmd.index("--variant") + 1] == "POST_SEED"
    assert json.loads(cmd[cmd.index("--spec-json") + 1]) == P.runtime_spec(spec)
    assert cmd[cmd.index("--attempts") + 1] == "10"
    assert cmd[cmd.index("--out-dir") + 1] == "/data/post/seed"


def test_stills_are_off_for_demos_but_the_physics_is_untouched(tmp_path):
    spec = dict(P.load_committed(committed_config(tmp_path)))
    spec["stills"] = False
    argv = P.recorder_argv(spec, 10, "/tmp/seed")
    assert "--capture-dir" not in argv
    assert argv[argv.index("--hold_mode") + 1] == spec["hold"]
    assert P.runtime_spec(spec)["drive_stiffness"] == spec["drive_stiffness"]


def test_annotate_and_generate_arguments():
    config = {"seed_dir": "/d/seed", "annotated_dir": "/d/annotated", "generated_dir": "/d/generated",
              "generation_trials": 20, "timeout_s": 5400.0, "arena_root": "/arena"}
    ann = P.annotate_argv({}, config)
    assert ann[0] == "annotate" and ann[ann.index("--engine") + 1] == "inprocess"
    assert ann[ann.index("--input_file") + 1] == "/d/seed/demos.hdf5"
    assert ann[ann.index("--output_file") + 1] == "/d/annotated/demos.hdf5"
    assert ann[ann.index("--report") + 1].endswith("report.json")
    gen = P.generate_argv(config)
    assert gen[0] == "generate"
    assert gen[gen.index("--generation_num_trials") + 1] == "20"
    assert gen[gen.index("--min_generated") + 1] == "20"
    assert gen[gen.index("--input_file") + 1] == "/d/annotated/demos.hdf5"
    assert gen[gen.index("--arena_root") + 1] == "/arena"


def test_load_committed_refuses_a_failed_acceptance(tmp_path):
    path = tmp_path / "committed_config.json"
    path.write_text(json.dumps({"passed": False, "held": 2, "trials": 10, "spec": {"hold": "closed_loop"}}))
    try:
        P.load_committed(path)
    except SystemExit as exc:
        assert "passed" in str(exc)
    else:
        raise AssertionError("a failed acceptance must be refused")


def test_every_step_has_a_budget_estimate():
    assert set(P.EST_H) == {"seed", "annotate", "generate", "convert", "version"}
    assert P.EST_H["seed"] >= P.EST_H["convert"]


def test_launch_goes_through_the_crash_retry_without_artifact_freshness(tmp_path, monkeypatch):
    import q3_launch

    seen = {}

    def fake_launcher(cmd, **kwargs):
        seen.update(kwargs)
        seen["cmd"] = cmd
        return {"success": True, "launch_count": 1, "crash_count": 0, "rc": 0}

    monkeypatch.setattr(q3_launch, "launch_with_crash_retry", fake_launcher)

    class Args:
        data_dir = str(tmp_path)
        session_start_epoch = None
        cap_h = 2.5
        cap_usd = 2.7
        timeout_s = 60.0

    assert P.launch("seed", Args()) == 0
    assert seen["required_artifacts"] == (), "the worker's exit code is the success signal, not a stale artefact"
    assert seen["cmd"][-1] == "--worker"
    assert seen["budget"] is None
    assert (tmp_path / "seed" / "launch.json").is_file()


def test_launch_refuses_a_step_that_does_not_fit_the_cap(tmp_path):
    now = time.time()

    class Args:
        data_dir = str(tmp_path)
        session_start_epoch = now - 3 * 3600.0  # three hours into a 2.5 h cap
        cap_h = 2.5
        cap_usd = 2.7
        timeout_s = 60.0

    assert P.launch("generate", Args()) == 75
    doc = json.loads((tmp_path / "generate" / "launch.json").read_text())
    assert doc["skipped_by_budget"] is True and doc["budget"]["remaining_h"] == 0.0
