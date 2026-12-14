"""Startup-crash retry policy: crash then success, crash x3, non-crash failure, budget gate, trial counts."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q3_launch

CHILD = r'''
import json, pathlib, sys
state = pathlib.Path(sys.argv[1]); mode = sys.argv[2]
report = pathlib.Path(sys.argv[3]); trace = pathlib.Path(sys.argv[4])
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))
if mode == "crash_then_ok" and n == 0:
    print("2026-12-07T18:04:44Z [Warning] [carb.crashreporter-breakpad.plugin] [crash] A crash has occurred.")
    print("[crash] appState = 'startup'")
    print("exit code 139")
    sys.exit(1)
if mode == "always_crash":
    print("libscipy_openblas64_-fdde5778.so!blas_thread_shutdown_+0xdf")
    print("[crash] appState = 'startup'")
    sys.exit(1)
if mode == "plain_fail":
    print("ImportError: something else")
    sys.exit(1)
if mode == "clean_no_artifacts":
    print("A crash has occurred")  # a signature, but a clean exit: not a crash to retry
    sys.exit(0)
report.write_text("{}")
with trace.open("w") as fh:
    for attempt in range(3):
        for step in (1, 2, 3):
            fh.write(json.dumps({"step": step, "phase": "close", "finger_m": [0.03, 0.03],
                                 "eef_z": 0.33, "pick_z": 0.324, "pick_xy": [0.0, 0.0],
                                 "pad_w": [[0, 0.0244, 0.39], [0, -0.0244, 0.39]],
                                 "pad_q_xyzw": [[0.0, 0.7071, 0.0, 0.7071]] * 2,
                                 "eef_quat_xyzw": [0.0, 0.7071, 0.0, 0.7071]}) + "\n")
sys.exit(0)
'''


def child(tmp_path: Path, mode: str):
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    state = tmp_path / "state.txt"
    report = tmp_path / "report.json"
    trace = tmp_path / "trace.jsonl"
    cmd = [sys.executable, str(script), str(state), mode, str(report), str(trace)]
    return cmd, report, trace, state


def launch(tmp_path, mode, **kw):
    cmd, report, trace, _ = child(tmp_path, mode)
    kw.setdefault("max_launches", 3)
    kw.setdefault("sleep", lambda _s: None)
    return q3_launch.launch_with_crash_retry(
        cmd, log_path=tmp_path / "run.log", timeout=30,
        required_artifacts=(report, trace), **kw), report, trace


def test_signature_markers():
    assert q3_launch.startup_crash_signature("A crash has occurred") == "crash_reporter"
    assert q3_launch.startup_crash_signature("child exit code 139") == "exit_139"
    assert q3_launch.startup_crash_signature("[crash] appState = 'startup'") == "appstate_startup"
    assert q3_launch.startup_crash_signature("blas_thread_shutdown_") == "blas_thread_shutdown"
    assert q3_launch.startup_crash_signature("SIGSEGV") == "sigsegv"
    assert q3_launch.startup_crash_signature("ImportError: nothing") is None


def test_crash_then_success_relaunches_and_keeps_trial_counts(tmp_path):
    record, report, trace = launch(tmp_path, "crash_then_ok")
    assert record["success"] is True
    assert record["launch_count"] == 2 and record["crash_count"] == 1
    assert record["launches"][0]["signature"] == "crash_reporter"
    assert record["launches"][1]["signature"] is None
    # a relaunch is not a trial: the recorder's trace still holds exactly its 3 attempts
    import q3_arena_driver as D

    assert len(D.parse_trace(trace)) == 3
    assert (tmp_path / "launches.json").is_file()


def test_three_crashes_mark_not_run(tmp_path):
    record, report, trace = launch(tmp_path, "always_crash")
    assert record["success"] is False and record["crashed_all"] is True
    assert record["launch_count"] == 3 and record["crash_count"] == 3
    summary = q3_launch.not_run_summary("E5", {"asset": "patched"}, 3, record)
    assert summary["reason"] == "kit_startup_crash x3"
    assert summary["trials"] == 0 and summary["trials_detail"] == []


def test_non_crash_failure_is_not_retried(tmp_path):
    record, _, _ = launch(tmp_path, "plain_fail")
    assert record["launch_count"] == 1 and record["crash_count"] == 0
    assert record["crashed_all"] is False


def test_stale_artifacts_do_not_count_as_success(tmp_path):
    cmd, report, trace, _ = child(tmp_path, "always_crash")
    for p in (report, trace):
        p.write_text("stale")
        os.utime(p, (time.time() - 1000, time.time() - 1000))
    record = q3_launch.launch_with_crash_retry(
        cmd, log_path=tmp_path / "run.log", timeout=30, required_artifacts=(report, trace),
        max_launches=3, sleep=lambda _s: None)
    assert record["success"] is False and record["crashed_all"] is True
    assert record["launch_count"] == 3


def test_stale_artifacts_then_a_fresh_success_still_relaunches(tmp_path):
    cmd, report, trace, _ = child(tmp_path, "crash_then_ok")
    for p in (report, trace):
        p.write_text("stale")
        os.utime(p, (time.time() - 1000, time.time() - 1000))
    record = q3_launch.launch_with_crash_retry(
        cmd, log_path=tmp_path / "run.log", timeout=30, required_artifacts=(report, trace),
        max_launches=3, sleep=lambda _s: None)
    assert record["success"] is True and record["launch_count"] == 2


def test_clean_exit_without_artifacts_is_not_retried(tmp_path):
    record, _, _ = launch(tmp_path, "clean_no_artifacts")
    assert record["launch_count"] == 1 and record["success"] is False
    assert record["crashed_all"] is False


class _NoBudget:
    def can_start(self, _h=0.0):
        return False


def test_budget_gate_stops_the_relaunch(tmp_path):
    record, _, _ = launch(tmp_path, "always_crash", budget=_NoBudget())
    assert record["launch_count"] == 1
    assert record["retry_stopped_by_budget"] is True
    summary = q3_launch.not_run_summary("E5", {}, 3, record)
    assert "retry stopped by budget" in summary["reason"]
