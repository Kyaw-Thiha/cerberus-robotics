"""CPU tests for the S25 second-lane helper with fake J3/J3b processes and fake docker."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from scripts.box import second_lane

REPO = Path(__file__).resolve().parents[3]


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _alive(pid: int | None) -> bool:
    return second_lane._pid_alive(pid)


def _fake_j3_process() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            start_new_session=True)


def _fake_docker(tmp_path: Path, *, containers: list[str] | None = None,
                 pause_ok: bool = True, stop_works: bool = True) -> tuple[Path, Path, Path]:
    """Fake docker: ps reads a name file; pause/unpause/stop/kill logged and stateful."""
    state = tmp_path / "docker_state"
    state.mkdir(parents=True, exist_ok=True)
    names = state / "containers.txt"
    names.write_text("".join(f"{n}\n" for n in (containers or [])), encoding="utf-8")
    log = state / "docker.log"
    script = tmp_path / "fake-docker"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"STATE = Path({str(state)!r})\n"
        f"LOG = Path({str(log)!r})\n"
        f"PAUSE_OK = {bool(pause_ok)!r}\n"
        f"STOP_WORKS = {bool(stop_works)!r}\n"
        "args = sys.argv[1:]\n"
        "LOG.open('a').write(' '.join(args) + '\\n')\n"
        "names_p = STATE / 'containers.txt'\n"
        "def names():\n"
        "    return [x.strip() for x in names_p.read_text().splitlines() if x.strip()] if names_p.exists() else []\n"
        "def save(xs):\n"
        "    names_p.write_text(''.join(x + '\\n' for x in xs))\n"
        "if args[:1] == ['ps']:\n"
        "    print('\\n'.join(names()))\n"
        "elif args[:1] == ['pause']:\n"
        "    sys.exit(0 if PAUSE_OK else 1)\n"
        "elif args[:1] == ['unpause']:\n"
        "    sys.exit(0)\n"
        "elif args[:1] == ['stop']:\n"
        "    name = args[-1]\n"
        "    if STOP_WORKS:\n"
        "        save([x for x in names() if x != name])\n"
        "        sys.exit(0)\n"
        "    sys.exit(1)\n"
        "elif args[:1] == ['kill']:\n"
        "    save([x for x in names() if x != args[-1]])\n"
        "elif args[:1] == ['rm']:\n"
        "    save([x for x in names() if x != args[-1]])\n"
        "else:\n"
        "    sys.exit(2)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script, state, log


def _metrics_writer(path: Path, *, rate_alone: float, rate_both: float,
                    switch_file: Path, stop_evt: threading.Event) -> threading.Thread:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")

    def run() -> None:
        update = 0.0
        wall = 0.0
        last = time.monotonic()
        while not stop_evt.is_set():
            now = time.monotonic()
            dt = now - last
            last = now
            rate = rate_both if switch_file.exists() else rate_alone
            update += rate * dt / 3600.0
            wall += dt
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"update": update, "wall_time_s": wall}) + "\n")
            time.sleep(0.01)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def _j3b_script(tmp_path: Path, name: str = "j3b_good.py") -> Path:
    script = tmp_path / name
    script.write_text(
        "import json, pathlib, sys, time\n"
        "metrics = pathlib.Path(sys.argv[1]); mark = pathlib.Path(sys.argv[2])\n"
        "metrics.parent.mkdir(parents=True, exist_ok=True)\n"
        "with metrics.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'update': 0, 'wall_time_s': 0.0}) + '\\n')\n"
        "    fh.write(json.dumps({'update': 40, 'wall_time_s': 300.0}) + '\\n')\n"
        "    fh.flush()\n"
        "    mark.parent.mkdir(parents=True, exist_ok=True); mark.write_text('ready')\n"
        "    while True:\n"
        "        time.sleep(0.05)\n",
        encoding="utf-8",
    )
    return script


def _gpu_values():
    values = [40.0, 60.0, 50.0, 70.0, 30.0, 55.0, 45.0]
    idx = {"i": 0}

    def fn() -> dict:
        v = values[idx["i"] % len(values)]
        idx["i"] += 1
        return {"available": True, "utilization_gpu_pct": v,
                "memory_used_mb": 1000.0 + v, "memory_total_mb": 45000.0}

    return fn


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


def test_second_lane_normal_pauses_resumes_and_stops_before_j4(tmp_path, monkeypatch):
    work = tmp_path / "work"
    metrics = work / "runs" / "J3a" / "train" / "metrics.jsonl"
    j3b_metrics = work / "runs" / "J3b" / "train" / "metrics.jsonl"
    mark = tmp_path / "both_started"
    stop_evt = threading.Event()
    _metrics_writer(metrics, rate_alone=360000.0, rate_both=342000.0,
                    switch_file=mark, stop_evt=stop_evt)
    good = _j3b_script(tmp_path)
    docker, _state, dlog = _fake_docker(tmp_path, containers=["cerberus_lane2_j3b_1"])
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    j3_process = _fake_j3_process()
    runner = second_lane.SecondLaneRunner(
        work, tmp_path / "data",
        j3b_cmd=[sys.executable, str(good), str(j3b_metrics), str(mark)],
        phase_s=0.15, poll_s=0.02, startup_timeout_s=2.0, j3b_start_timeout_s=2.0,
        stop_grace_s=0.5, loss_limit=0.20, max_j3b_tries=3,
        gpu_fn=_gpu_values(), gpu_interval_s=0.02,
    )
    out: dict = {}
    th = threading.Thread(target=lambda: out.setdefault("rc", runner.run()), daemon=True)
    th.start()
    res_path = work / "results" / "second_lane.json"
    _wait_for(lambda: (json.loads(res_path.read_text()) if res_path.is_file() else {}).get("status") == "ok")
    doc = json.loads(res_path.read_text())
    assert doc["deferred"] is False
    assert doc["j3_alone_updates_per_hour"] == pytest.approx(360000.0, rel=0.10)
    assert doc["j3_both_updates_per_hour"] == pytest.approx(342000.0, rel=0.10)
    gpu_alone = doc["gpu"]["alone"]
    assert gpu_alone["n_samples"] >= 3
    assert gpu_alone["sampling_interval_s"] == pytest.approx(0.02)
    sample_utils = [s["utilization_gpu_pct"] for s in gpu_alone["samples"] if s.get("available")]
    assert gpu_alone["avg_utilization_gpu_pct"] == pytest.approx(sum(sample_utils) / len(sample_utils))
    assert gpu_alone["peak_memory_used_mb"] == pytest.approx(
        max(s["memory_used_mb"] for s in gpu_alone["samples"] if s.get("available")))
    assert doc["phases"]["alone"]["speed_detail"]["excluded_pause_intervals"] == 0

    # J3h running -> docker pause (no SIGSTOP); J3c -> unpause; J3c result -> stop before J4.
    _write_json(work / "queue_status.json", {"jobs": {"J3a": {"state": "done", "attempts": 1},
                                                      "J3h": {"state": "running", "attempts": 1}}})
    _wait_for(lambda: bool(json.loads(second_lane.state_path(work).read_text()).get("paused")))
    state = json.loads(second_lane.state_path(work).read_text())
    pid = int(state["j3b_pid"])
    assert _alive(pid)
    assert "pause cerberus_lane2_j3b_1" in dlog.read_text()
    _write_json(work / "results" / "J3h.json", {"config": "joint_body_v4"})
    _write_json(work / "queue_status.json", {"jobs": {"J3a": {"state": "done", "attempts": 1},
                                                      "J3h": {"state": "done", "attempts": 1},
                                                      "J3c": {"state": "running", "attempts": 1}}})
    _wait_for(lambda: not json.loads(second_lane.state_path(work).read_text()).get("paused"))
    assert "unpause cerberus_lane2_j3b_1" in dlog.read_text()
    _write_json(work / "results" / "J3c.json", {"ok": True})
    th.join(timeout=5.0)
    assert not th.is_alive() and out["rc"] == 0
    final = json.loads(res_path.read_text())
    assert final["status"] == "complete" and final["reason"] == "stopped_before_j4"
    assert final["deferred"] is False
    assert final["cleanup"]["clean"] is True and final["cleanup"]["left"] == []
    assert final["j3b_updates"] == 40.0
    assert final["j3b_minutes_trained"] == pytest.approx(5.0)
    assert final["j3b"]["stop_reason"] == "stopped_before_j4"
    assert "stop -t" in dlog.read_text() and "ps --format {{.Names}}" in dlog.read_text()
    assert not _alive(pid)
    assert j3_process.poll() is None  # J3 untouched
    stop_evt.set()
    j3_process.terminate()


def test_second_lane_slowdown_25_percent_stops_only_j3b(tmp_path, monkeypatch):
    work = tmp_path / "work"
    metrics = work / "runs" / "J3a" / "train" / "metrics.jsonl"
    j3b_metrics = work / "runs" / "J3b" / "train" / "metrics.jsonl"
    mark = tmp_path / "both_started"
    stop_evt = threading.Event()
    _metrics_writer(metrics, rate_alone=360000.0, rate_both=270000.0,
                    switch_file=mark, stop_evt=stop_evt)
    good = _j3b_script(tmp_path)
    docker, _state, _dlog = _fake_docker(tmp_path, containers=["cerberus_lane2_j3b_1"])
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    j3_process = _fake_j3_process()
    runner = second_lane.SecondLaneRunner(
        work, tmp_path / "data",
        j3b_cmd=[sys.executable, str(good), str(j3b_metrics), str(mark)],
        phase_s=0.15, poll_s=0.02, startup_timeout_s=2.0, j3b_start_timeout_s=2.0,
        stop_grace_s=0.5, loss_limit=0.20, max_j3b_tries=3, gpu_fn=_gpu_values(),
        gpu_interval_s=0.05,
    )
    assert runner.run() == 0
    doc = json.loads((work / "results" / "second_lane.json").read_text())
    assert doc["status"] == "slowed_down"
    assert doc["deferred"] is True
    assert "slowdown" in doc["reason"]
    assert doc["j3_speed_loss_fraction"] == pytest.approx(0.25, abs=0.10)
    assert doc["cleanup"]["clean"] is True and doc["cleanup"]["left"] == []
    assert doc["j3b_updates"] == 40.0
    assert doc["j3b_minutes_trained"] == pytest.approx(5.0)
    assert doc["j3b"]["stop_reason"] == "j3_slowdown_gt_20pct"
    assert doc["reason"] == "j3_slowdown_gt_20pct"
    state = json.loads(second_lane.state_path(work).read_text())
    assert state.get("j3b_pid") is None and state.get("stopped") is True
    assert j3_process.poll() is None  # J3 untouched
    stop_evt.set()
    j3_process.terminate()


def test_second_lane_j3_crash_stops_j3b_and_leaves_j3_alone(tmp_path, monkeypatch):
    work = tmp_path / "work"
    metrics = work / "runs" / "J3a" / "train" / "metrics.jsonl"
    j3b_metrics = work / "runs" / "J3b" / "train" / "metrics.jsonl"
    mark = tmp_path / "both_started"
    stop_evt = threading.Event()
    _metrics_writer(metrics, rate_alone=360000.0, rate_both=350000.0,
                    switch_file=mark, stop_evt=stop_evt)
    good = _j3b_script(tmp_path)
    docker, _state, _dlog = _fake_docker(tmp_path, containers=["cerberus_lane2_j3b_1"])
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    j3_process = _fake_j3_process()
    runner = second_lane.SecondLaneRunner(
        work, tmp_path / "data",
        j3b_cmd=[sys.executable, str(good), str(j3b_metrics), str(mark)],
        phase_s=0.3, poll_s=0.02, startup_timeout_s=2.0, j3b_start_timeout_s=2.0,
        stop_grace_s=0.5, loss_limit=0.20, max_j3b_tries=3, gpu_fn=_gpu_values(),
        gpu_interval_s=0.05,
    )
    out: dict = {}
    th = threading.Thread(target=lambda: out.setdefault("rc", runner.run()), daemon=True)
    th.start()
    _wait_for(lambda: mark.exists())
    _write_json(work / "results" / "J3a.json", {"status": "FAILED", "ok": False})
    _write_json(work / "queue_status.json", {"jobs": {"J3a": {"state": "failed", "attempts": 1}}})
    th.join(timeout=5.0)
    assert not th.is_alive() and out["rc"] == 0
    doc = json.loads((work / "results" / "second_lane.json").read_text())
    assert doc["status"] == "j3_crashed" and doc["deferred"] is True
    assert doc["reason"] == "j3_crashed"
    assert doc["cleanup"]["clean"] is True
    state = json.loads(second_lane.state_path(work).read_text())
    assert state.get("j3b_pid") is None and state.get("stopped") is True
    assert j3_process.poll() is None  # J3 is not signalled by the helper
    stop_evt.set()
    j3_process.terminate()


def test_second_lane_j3b_crash_loop_gives_up_after_3_tries(tmp_path, monkeypatch):
    work = tmp_path / "work"
    metrics = work / "runs" / "J3a" / "train" / "metrics.jsonl"
    stop_evt = threading.Event()
    _metrics_writer(metrics, rate_alone=360000.0, rate_both=350000.0,
                    switch_file=tmp_path / "never", stop_evt=stop_evt)
    crash = tmp_path / "j3b_crash.py"
    crash.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    docker, _state, _dlog = _fake_docker(tmp_path, containers=[])
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    j3_process = _fake_j3_process()
    runner = second_lane.SecondLaneRunner(
        work, tmp_path / "data", j3b_cmd=[sys.executable, str(crash)],
        phase_s=0.1, poll_s=0.01, startup_timeout_s=2.0, j3b_start_timeout_s=0.3,
        stop_grace_s=0.2, loss_limit=0.20, max_j3b_tries=3, gpu_fn=_gpu_values(),
        gpu_interval_s=0.05,
    )
    assert runner.run() == 0
    doc = json.loads((work / "results" / "second_lane.json").read_text())
    assert doc["status"] == "gave_up"
    assert doc["j3b"]["gave_up"] is True and doc["j3b"]["tries"] == 3
    assert doc["deferred"] is False
    assert doc["cleanup"]["clean"] is True
    assert j3_process.poll() is None  # J3 untouched
    stop_evt.set()
    j3_process.terminate()


def test_second_lane_helper_death_leaves_j3_and_stop_cleans_container(tmp_path, monkeypatch):
    work = tmp_path / "work"
    metrics = work / "runs" / "J3a" / "train" / "metrics.jsonl"
    j3b_metrics = work / "runs" / "J3b" / "train" / "metrics.jsonl"
    mark = tmp_path / "both_started"
    stop_evt = threading.Event()
    _metrics_writer(metrics, rate_alone=360000.0, rate_both=350000.0,
                    switch_file=mark, stop_evt=stop_evt)
    good = _j3b_script(tmp_path)
    docker, _state, _dlog = _fake_docker(tmp_path, containers=["cerberus_lane2_j3b_1"])
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    j3_process = _fake_j3_process()
    helper = subprocess.Popen([
        sys.executable, str(REPO / "scripts" / "box" / "second_lane.py"),
        "--work-dir", str(work), "--data-dir", str(tmp_path / "data"),
        "--j3b-cmd", f"{sys.executable} {good} {j3b_metrics} {mark}",
        "--j3b-container", "cerberus_lane2_j3b",
        "--phase-seconds", "0.15", "--poll-seconds", "0.02",
        "--startup-timeout-s", "2", "--j3b-start-timeout-s", "2",
        "--stop-grace-s", "0.5", "--loss-limit", "0.20", "--max-j3b-tries", "3",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    state_file = second_lane.state_path(work)
    _wait_for(lambda: state_file.is_file() and isinstance(
        json.loads(state_file.read_text()).get("j3b_pid"), int))
    _wait_for(lambda: mark.exists())
    state = json.loads(state_file.read_text())
    j3b_pid = int(state["j3b_pid"])
    helper.kill()
    helper.wait(timeout=2)
    assert j3_process.poll() is None
    assert _alive(j3b_pid)
    stopped = second_lane.stop_running(work, grace_s=0.5)
    assert stopped["clean"] is True and stopped["left"] == []
    assert stopped["checked"] is True
    assert not _alive(j3b_pid)
    assert j3_process.poll() is None
    doc = json.loads((work / "results" / "second_lane.json").read_text())
    assert doc["deferred"] is False
    assert doc["cleanup"]["clean"] is True and doc["cleanup"]["left"] == []
    assert doc["j3b_updates"] == 40.0
    assert doc["j3b_minutes_trained"] == pytest.approx(5.0)
    assert doc["reason"] == "stopped_by_control"
    assert doc["j3b"]["stop_reason"] == "stopped_by_control"
    assert not (tmp_path / "docker_state" / "containers.txt").read_text().strip()
    stop_evt.set()
    j3_process.terminate()


def test_second_lane_stop_uses_docker_kill_and_checks_ps(tmp_path, monkeypatch):
    work = tmp_path / "work"
    state = second_lane.state_path(work)
    j3b = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                           start_new_session=True)
    _write_json(state, {"helper_pid": 999999, "j3b_pid": j3b.pid,
                        "lane_prefix": "cerberus_lane2_j3b", "paused": False})
    docker, _dstate, dlog = _fake_docker(tmp_path, containers=["cerberus_lane2_j3b_1"],
                                         stop_works=False)
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    info = second_lane.stop_running(work, grace_s=60.0)
    assert info["clean"] is True and info["left"] == []
    log = dlog.read_text()
    assert "stop -t 60 cerberus_lane2_j3b_1" in log
    assert "kill cerberus_lane2_j3b_1" in log
    assert "ps --format {{.Names}}" in log
    assert not _alive(j3b.pid)
    doc = json.loads((work / "results" / "second_lane.json").read_text())
    assert doc["cleanup"]["clean"] is True and doc["cleanup"]["checked"] is True
    assert doc["cleanup"]["docker_stop"][0]["ok"] is False
    assert doc["cleanup"]["docker_kill"][0]["ok"] is True


def test_second_lane_pause_failure_stops_lane_not_sigstop(tmp_path, monkeypatch):
    work = tmp_path / "work"
    metrics = work / "runs" / "J3a" / "train" / "metrics.jsonl"
    j3b_metrics = work / "runs" / "J3b" / "train" / "metrics.jsonl"
    mark = tmp_path / "both_started"
    stop_evt = threading.Event()
    _metrics_writer(metrics, rate_alone=360000.0, rate_both=350000.0,
                    switch_file=mark, stop_evt=stop_evt)
    good = _j3b_script(tmp_path)
    docker, _state, dlog = _fake_docker(tmp_path, containers=["cerberus_lane2_j3b_1"],
                                         pause_ok=False)
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    runner = second_lane.SecondLaneRunner(
        work, tmp_path / "data",
        j3b_cmd=[sys.executable, str(good), str(j3b_metrics), str(mark)],
        phase_s=0.12, poll_s=0.02, startup_timeout_s=2.0, j3b_start_timeout_s=2.0,
        stop_grace_s=0.5, loss_limit=0.20, max_j3b_tries=3, gpu_fn=_gpu_values(),
        gpu_interval_s=0.05,
    )
    out: dict = {}
    th = threading.Thread(target=lambda: out.setdefault("rc", runner.run()), daemon=True)
    th.start()
    res_path = work / "results" / "second_lane.json"
    _wait_for(lambda: (json.loads(res_path.read_text()) if res_path.is_file() else {}).get("status") == "ok")
    _write_json(work / "queue_status.json", {"jobs": {"J3a": {"state": "done", "attempts": 1},
                                                      "J3h": {"state": "running", "attempts": 1}}})
    th.join(timeout=5.0)
    assert not th.is_alive() and out["rc"] == 0
    doc = json.loads(res_path.read_text())
    assert doc["status"] == "stopped" and doc["reason"] == "pause_failed"
    assert doc["deferred"] is True
    assert doc["cleanup"]["clean"] is True and doc["cleanup"]["left"] == []
    log = dlog.read_text()
    assert "pause cerberus_lane2_j3b_1" in log
    assert "stop -t" in log
    # No SIGSTOP fallback: the lane was stopped, not paused.
    state = json.loads(second_lane.state_path(work).read_text())
    assert state.get("j3b_pid") is None and state.get("stopped") is True
    stop_evt.set()


def test_phase_speed_excludes_quick_test_gap(tmp_path):
    rows = []
    wall = 0.0
    update = 0.0
    for _ in range(10):
        rows.append((update, wall))
        update += 1.0
        wall += 6.0
    rows.append((update, rows[-1][1] + 120.0))  # quick test / checkpoint pause gap
    update += 1.0
    wall = rows[-1][1] + 6.0
    for _ in range(10):
        rows.append((update, wall))
        update += 1.0
        wall += 6.0
    detail = second_lane._phase_speed_from_rows(rows, 0.0, wall)
    assert detail["raw_updates_per_hour"] < 420.0
    assert detail["speed"] == pytest.approx(600.0, rel=0.05)
    assert detail["excluded_pause_intervals"] == 1
    assert detail["excluded_pause_wall_s"] == pytest.approx(120.0)


def test_pausing_a_paused_lane_is_not_a_failure(monkeypatch):
    def fake_run(args, **_kwargs):
        text = {"pause": "Error response from daemon: container x is already paused",
                "unpause": "Error response from daemon: Container x is not paused"}[args[0]]
        return subprocess.CompletedProcess(args, 1, "", text)

    monkeypatch.setattr(second_lane, "_docker_run", fake_run)
    assert second_lane.docker_pause_names(["x"]) and second_lane.docker_unpause_names(["x"])
    monkeypatch.setattr(second_lane, "_docker_run",
                        lambda args, **_k: subprocess.CompletedProcess(args, 1, "", "no such container"))
    assert not second_lane.docker_pause_names(["x"])


def test_j3b_gets_its_own_kit_cache(tmp_path, monkeypatch):
    seen = {}

    class FakeProc:
        pid = 1

    def fake_popen(argv, **kwargs):
        seen.update(kwargs["env"])
        return FakeProc()

    monkeypatch.delenv("CERBERUS_CACHE_SUFFIX", raising=False)
    monkeypatch.setattr(second_lane.subprocess, "Popen", fake_popen)
    helper = object.__new__(second_lane.SecondLaneRunner)
    helper.lane_prefix, helper.j3b_log, helper.tries, helper.argv = "lane", tmp_path / "x.log", 0, ["true"]
    helper.j3b_started_mono, helper.now = 0.0, lambda: 0.0
    helper._update_state = lambda **_k: None
    helper.log = lambda _m: None
    helper._spawn_j3b()
    assert seen["CERBERUS_CACHE_SUFFIX"] == "-lane2"


def test_stop_helper_only_kills_a_live_second_lane_helper(tmp_path):
    script = tmp_path / "second_lane.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    old = subprocess.Popen([sys.executable, str(script)], start_new_session=True)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        time.sleep(0.5)
        assert second_lane.stop_helper(old.pid)
        assert old.wait(timeout=5) != 0
        assert not second_lane.stop_helper(other.pid) and other.poll() is None
        assert not second_lane.stop_helper(None)
    finally:
        other.kill()
        other.wait()


def _run_s26_loss_case(tmp_path: Path, monkeypatch, loss: float) -> str:
    work = tmp_path / "work"
    metrics = work / "runs" / "J2" / "train" / "metrics.jsonl"
    j2b_metrics = work / "runs" / "J2b" / "train" / "metrics.jsonl"
    mark = tmp_path / "both_started"
    stop_evt = threading.Event()
    alone = 360000.0
    _metrics_writer(metrics, rate_alone=alone, rate_both=alone * (1.0 - loss),
                    switch_file=mark, stop_evt=stop_evt)
    good = _j3b_script(tmp_path)
    docker, _state, _dlog = _fake_docker(tmp_path, containers=["cerberus_lane2_j2b_1"])
    monkeypatch.setenv("DOCKER_BIN", str(docker))
    j3_process = _fake_j3_process()
    runner = second_lane.SecondLaneRunner(
        work, tmp_path / "data",
        j3b_cmd=[sys.executable, str(good), str(j2b_metrics), str(mark)],
        phase_s=0.15, poll_s=0.02, startup_timeout_s=2.0, j3b_start_timeout_s=2.0,
        stop_grace_s=0.5, loss_limit=0.40, max_j3b_tries=3, gpu_fn=_gpu_values(),
        gpu_interval_s=0.02, halfway_pause=False,
        j3a_job="J2", j3h_job="J3", j3c_job="J4", j4_job="J5",
        metrics_path=metrics, j3b_metrics_path=j2b_metrics,
        j3b_result_path=work / "results" / "J2b.json",
    )
    out: dict = {}
    th = threading.Thread(target=lambda: out.setdefault("rc", runner.run()), daemon=True)
    th.start()
    res_path = work / "results" / "second_lane.json"
    _wait_for(lambda: res_path.is_file() and json.loads(res_path.read_text()).get("status")
              in ("ok", "slowed_down"))
    doc = json.loads(res_path.read_text())
    status = doc["status"]
    if status == "ok":
        _write_json(work / "results" / "J4.json", {"ok": True})
    th.join(timeout=5.0)
    assert not th.is_alive() and out["rc"] == 0
    stop_evt.set()
    j3_process.terminate()
    return status


def test_s26_lane_limit_keeps_lane_b_at_31_percent_loss(tmp_path, monkeypatch):
    assert _run_s26_loss_case(tmp_path, monkeypatch, 0.31) == "ok"


def test_s26_lane_limit_stops_lane_b_at_45_percent_loss(tmp_path, monkeypatch):
    work_marker = tmp_path / "work" / "results" / "second_lane.json"
    assert _run_s26_loss_case(tmp_path, monkeypatch, 0.45) == "slowed_down"
    doc = json.loads(work_marker.read_text())
    assert doc["deferred"] is True and doc["reason"] == "j3_slowdown_gt_40pct"
