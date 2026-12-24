"""Fast dry runs of the whole S24 queue with fake jobs: rule outcomes, J1/J2/J4 failures,
slow speed (fewer robots), box hour limits and runner kill/resume."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[3]
_BOX = _REPO / "scripts" / "box"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box import queue_runner as qr

FAKE_JOB = r'''
import json, os, sys, time
from pathlib import Path

work = Path(os.environ["QUEUE_WORK_DIR"])
job = os.environ["QUEUE_JOB_ID"]
run_id = os.environ["QUEUE_RUN_ID"]
scenario = json.loads((work / "scenario.json").read_text(encoding="utf-8"))
with (work / "counts.txt").open("a", encoding="utf-8") as fh:
    fh.write(job + "\n")
args = sys.argv[1:]
max_minutes = args[args.index("--max-minutes") + 1] if "--max-minutes" in args else None
out = Path(os.environ["QUEUE_RESULT_FILE"])
out.parent.mkdir(parents=True, exist_ok=True)

def finish(fields, status="MEASURED"):
    out.write_text(json.dumps({"job": job, "run_id": run_id, "status": status, **fields}) + "\n",
                   encoding="utf-8")
    sys.exit(0)

if job == "J0":
    if scenario.get("j0_hang"):
        while True:
            time.sleep(0.05)
    if scenario.get("j0_fail"):
        sys.exit(1)
    envs = int(scenario.get("j0_num_envs", 4096))
    finish({"ok": True, "queue_ok": bool(scenario.get("j0_queue_ok", True)),
            "num_envs": envs, "updates_per_hour": scenario.get("j0_uph", 650.0),
            "num_envs_lowered": envs != 4096,
            "smoke_ok": True, "body_test_ok": True, "terrain_ok": True,
            "forced_crash_retried": True, "speed_ok": True})
if job == "J1":
    if scenario.get("j1_fail"):
        sys.exit(1)
    finish({"stills_ok": True})
if job == "J2":
    if scenario.get("j2_fail"):
        sys.exit(1)
    finish({"test_ok": True, "terrain_ok": True, "flat_ok": True})
if job == "J3":
    j0 = json.loads((work / "results" / "J0.json").read_text(encoding="utf-8"))
    (work / "j3_envs.txt").write_text(str(j0.get("num_envs")), encoding="utf-8")
    (work / "j3_args.json").write_text(json.dumps({"args": args, "max_minutes": max_minutes}),
                                       encoding="utf-8")
    finish({"has_checkpoint": True, "last_checkpoint": scenario["ckpt"],
            "config": "joint_body_v3", "num_envs": j0.get("num_envs")})
if job == "J4":
    outcome = scenario.get("j4_outcome")
    if scenario.get("j4_fail"):
        out.write_text(json.dumps({
            "job": "J4", "run_id": run_id, "status": "FAILED", "ok": False,
            "measured": False, "note": "J4 not measured", "config": "joint_body_v3",
            "changed": False, "verdicts": {},
        }) + "\n", encoding="utf-8")
        sys.exit(1)
    configs = {"flat70": "joint_body_v3_flat70", "level3": "joint_body_v3_level3",
               "pos15": "joint_body_v3_pos15", "hard70": "joint_body_v3_hard70",
               "none": "joint_body_v3"}
    config = configs[outcome]
    finish({"measured": True, "config": config, "chosen_config": config,
            "changed": outcome != "none", "rule_applied": None if outcome == "none" else outcome,
            "verdicts": {name: {"applies": name == outcome}
                         for name in ("flat70", "level3", "pos15", "hard70")},
            "values": {"standing_normal": {"no_fall_rate": 0.99}}})
if job == "J5":
    (work / "j5_calls.jsonl").open("a", encoding="utf-8").write(
        json.dumps({"max_minutes": max_minutes}) + "\n")
    j4 = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    (work / "j5_config.txt").write_text(str(j4.get("config", "")), encoding="utf-8")
    j0 = json.loads((work / "results" / "J0.json").read_text(encoding="utf-8"))
    (work / "j5_envs.txt").write_text(str(j0.get("num_envs")), encoding="utf-8")
    if scenario.get("j5_slow"):
        marker = Path(scenario["j5_started"])
        if not marker.exists():
            marker.write_text(str(os.getpid()), encoding="utf-8")
            while True:
                time.sleep(0.05)
    finish({"has_checkpoint": True, "last_checkpoint": scenario["ckpt"]})
if job == "J6":
    finish({"test_ok": True, "complete": True, "last_checkpoint": scenario["ckpt"]})
if job == "J7":
    finish({"videos_ok": True, "complete": True})
if job == "J8":
    finish({"slots": {}, "precise_status": "skipped", "precise_note": "config file missing",
            "separate_ok": True})
finish({})
'''


def _fake_script(tmp_path: Path) -> str:
    path = tmp_path / "fake_job.py"
    path.write_text(textwrap.dedent(FAKE_JOB), encoding="utf-8")
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def _fake_queue(tmp_path: Path, *, timeout_override: dict[str, float] | None = None,
                retries_override: dict[str, int] | None = None) -> Path:
    raw = yaml.safe_load((_BOX / "queue_s24.yaml").read_text(encoding="utf-8"))
    script = _fake_script(tmp_path)
    for job in raw["jobs"]:
        max_arg = " --max-minutes {max_minutes}" if "{max_minutes}" in job["cmd"] else ""
        job["cmd"] = f"{script}{max_arg}"
        if timeout_override and job["id"] in timeout_override:
            job["timeout_s"] = timeout_override[job["id"]]
        if retries_override and job["id"] in retries_override:
            job["retries"] = retries_override[job["id"]]
    out = tmp_path / "queue_fake.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def _fakes(tmp_path: Path) -> dict[str, str]:
    docker_log = tmp_path / "docker.log"
    docker = tmp_path / "fake-docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"open({str(docker_log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "print('')\n", encoding="utf-8")
    docker.chmod(0o755)
    ps = tmp_path / "fake-ps"
    ps.write_text("#!/usr/bin/env python3\nprint('')\n", encoding="utf-8")
    ps.chmod(0o755)
    nvidia = tmp_path / "fake-nvidia"
    nvidia.write_text("#!/usr/bin/env python3\nprint('1920, 48000')\n", encoding="utf-8")
    nvidia.chmod(0o755)
    shader = tmp_path / "shader"
    shader.mkdir(exist_ok=True)
    return {"docker": str(docker), "docker_log": str(docker_log), "ps": str(ps),
            "nvidia": str(nvidia), "shader": str(shader)}


def _runner(tmp_path: Path, queue: Path, *, work_dir: Path, **kwargs) -> qr.QueueRunner:
    fakes = _fakes(tmp_path)
    params = {
        "work_dir": work_dir,
        "nvidia_smi": fakes["nvidia"], "ps_bin": fakes["ps"], "docker_bin": fakes["docker"],
        "disk_path": tmp_path, "min_disk_free_gb": 0.0, "shader_cache_dir": fakes["shader"],
        "status_interval_s": 0.0, "sync_interval_s": 99999.0,
        "checkpoint_sync_interval_s": 99999.0,
        "min_launch_training_s": 0.0, "min_launch_other_s": 0.0,
    }
    params.update(kwargs)
    runner = qr.QueueRunner(queue, **params)
    runner._test_docker_log = fakes["docker_log"]
    runner._upload_dir = lambda *a, **k: True
    return runner


def _setup_scenario(tmp_path: Path, **scenario) -> dict[str, object]:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    ckpt = work / "runs" / "J3" / "train" / "model_100.pt"
    base = {"ckpt": str(ckpt), "j5_started": str(tmp_path / "j5_started.txt"),
            "j4_outcome": "none"}
    base.update(scenario)
    (work / "scenario.json").write_text(json.dumps(base), encoding="utf-8")
    return base


def _counts(work: Path) -> list[str]:
    path = work / "counts.txt"
    return path.read_text().split() if path.exists() else []


def test_s24_dryrun_all_good_runs_every_job_once(tmp_path):
    _setup_scenario(tmp_path)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert _counts(work) == ["J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"]
    assert all(runner.state[j]["state"] == "done" for j in _counts(work))
    assert (work / "j5_config.txt").read_text() == "joint_body_v3"
    assert (work / "j3_envs.txt").read_text() == "4096"
    assert (work / "j5_envs.txt").read_text() == "4096"
    assert (work / "QUEUE_DONE").is_file()
    done = json.loads((work / "QUEUE_DONE").read_text(encoding="utf-8"))
    assert set(done["jobs"]) == {"J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"}


@pytest.mark.parametrize("outcome, expected_config", [
    ("flat70", "joint_body_v3_flat70"),
    ("level3", "joint_body_v3_level3"),
    ("pos15", "joint_body_v3_pos15"),
    ("hard70", "joint_body_v3_hard70"),
    ("none", "joint_body_v3"),
])
def test_s24_dryrun_each_change_rule_outcome_reaches_j5(tmp_path, outcome, expected_config):
    _setup_scenario(tmp_path, j4_outcome=outcome)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert _counts(work) == ["J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"]
    assert (work / "j5_config.txt").read_text(encoding="utf-8") == expected_config
    doc4 = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc4["measured"] is True and doc4["config"] == expected_config
    assert set(doc4["verdicts"]) == {"flat70", "level3", "pos15", "hard70"}
    assert doc4["values"]["standing_normal"]["no_fall_rate"] == pytest.approx(0.99)


def test_s24_dryrun_j1_failure_does_not_block_j2_or_training(tmp_path):
    _setup_scenario(tmp_path, j1_fail=True)
    q = _fake_queue(tmp_path, retries_override={"J1": 0})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J1"]["state"] == "failed"
    assert _counts(work) == ["J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"]
    assert all(runner.state[j]["state"] == "done"
               for j in ("J0", "J2", "J3", "J4", "J5", "J6", "J7", "J8"))


def test_s24_dryrun_j2_failure_does_not_block_j3(tmp_path):
    _setup_scenario(tmp_path, j2_fail=True)
    q = _fake_queue(tmp_path, retries_override={"J2": 0})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J2"]["state"] == "failed"
    assert _counts(work) == ["J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"]
    assert runner.state["J3"]["state"] == "done"


def test_s24_dryrun_j4_failure_leaves_no_change_and_j5_runs(tmp_path):
    _setup_scenario(tmp_path, j4_fail=True)
    q = _fake_queue(tmp_path, retries_override={"J4": 0})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J4"]["state"] == "failed"
    doc4 = json.loads((work / "results" / "J4.json").read_text(encoding="utf-8"))
    assert doc4["measured"] is False and doc4["note"] == "J4 not measured"
    assert doc4["config"] == "joint_body_v3"
    assert (work / "j5_config.txt").read_text(encoding="utf-8") == "joint_body_v3"
    assert _counts(work) == ["J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"]
    assert runner.state["J5"]["state"] == "done"


def test_s24_dryrun_slow_box_lowers_num_envs_for_j3_and_j5(tmp_path):
    _setup_scenario(tmp_path, j0_num_envs=3072, j0_uph=300.0)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert (work / "j3_envs.txt").read_text() == "3072"
    assert (work / "j5_envs.txt").read_text() == "3072"
    doc0 = json.loads((work / "results" / "J0.json").read_text(encoding="utf-8"))
    assert doc0["num_envs"] == 3072 and doc0["num_envs_lowered"] is True


def test_s24_dryrun_j0_fails_stops_all_dependents(tmp_path):
    _setup_scenario(tmp_path, j0_fail=True)
    q = _fake_queue(tmp_path, retries_override={"J0": 0})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J0"]["state"] == "failed"
    assert _counts(work) == ["J0"]
    assert (work / "QUEUE_DONE").is_file()
    for job in ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"):
        assert runner.state[job]["state"] == "skipped"


def test_s24_dryrun_j0_unproven_queue_ok_false_runs_nothing_writes_done(tmp_path):
    _setup_scenario(tmp_path, j0_queue_ok=False)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert _counts(work) == ["J0"]
    doc0 = json.loads((work / "results" / "J0.json").read_text(encoding="utf-8"))
    assert doc0["queue_ok"] is False
    for job in ("J1", "J2"):
        assert runner.state[job]["state"] == "skipped"
        assert runner.state[job]["reason"].startswith("when_false")
    for job in ("J3", "J4", "J5", "J6", "J7", "J8"):
        assert runner.state[job]["state"] == "skipped"
    assert (work / "QUEUE_DONE").is_file()


def test_s24_dryrun_j5_stop_by_box_hour_6_4_caps_max_minutes(tmp_path):
    _setup_scenario(tmp_path)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    created = "2026-12-24T00:00:00Z"
    base = qr._parse_utc(created)
    runner = _runner(tmp_path, q, work_dir=work, box_created=created,
                     clock=lambda: base + 5.0 * 3600)
    assert runner.run() == 0
    calls = [json.loads(line) for line in
             (work / "j5_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1
    # 6.4 h stop - 5.0 h now = 84 min, minus the 12 min launch margin -> 72 min.
    assert float(calls[0]["max_minutes"]) == pytest.approx(72.0, abs=0.01)
    assert runner.state["J6"]["state"] == "done"
    assert runner.state["J7"]["state"] == "done"
    assert runner.state["J8"]["state"] == "done"


def test_s24_queue_box_hour_limits_skip_late_jobs(tmp_path):
    _setup_scenario(tmp_path)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    created = "2026-12-24T00:00:00Z"
    base = qr._parse_utc(created)
    runner = _runner(tmp_path, q, work_dir=work, box_created=created,
                     clock=lambda: base + 8.05 * 3600)
    assert runner.run() == 0
    assert _counts(work) == []
    for job in ("J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"):
        assert runner.state[job]["state"] == "skipped"


def test_s24_queue_j8_start_by_box_hour_8(tmp_path):
    script = _fake_script(tmp_path)
    work = tmp_path / "work"
    work.mkdir(parents=True)
    (work / "scenario.json").write_text(json.dumps({"ckpt": str(tmp_path / "c.pt")}),
                                        encoding="utf-8")
    doc = {
        "queue": "s24-j8", "version": 1,
        "jobs": [{
            "id": "J8", "cmd": f"{script} --max-minutes {{max_minutes}}",
            "needs": [], "timeout_s": 720, "retries": 0, "launch_margin_min": 0,
            "start_by_box_hour": 8.0, "max_parallel_group": "gpu", "gpu_mem_gb": 8,
            "result": "results/J8.json", "on_fail": "continue", "optional": True,
        }],
    }
    q = tmp_path / "queue_j8.yaml"
    q.write_text(yaml.safe_dump(doc), encoding="utf-8")
    created = "2026-12-24T00:00:00Z"
    base = qr._parse_utc(created)

    # 7.9 h: 0.2 h timeout still fits before 8.1 and the start is before 8.0 -> runs.
    work_ok = tmp_path / "work_ok"
    work_ok.mkdir()
    (work_ok / "scenario.json").write_text(json.dumps({"ckpt": str(tmp_path / "c.pt")}),
                                           encoding="utf-8")
    r_ok = _runner(tmp_path, q, work_dir=work_ok, box_created=created,
                   clock=lambda: base + 7.9 * 3600)
    assert r_ok.run() == 0
    assert r_ok.state["J8"]["state"] == "done"

    # 8.0 h: start_by_box_hour blocks.
    work_late = tmp_path / "work_late"
    work_late.mkdir()
    (work_late / "scenario.json").write_text(json.dumps({"ckpt": str(tmp_path / "c.pt")}),
                                             encoding="utf-8")
    r_late = _runner(tmp_path, q, work_dir=work_late, box_created=created,
                     clock=lambda: base + 8.0 * 3600)
    assert r_late.run() == 0
    assert r_late.state["J8"]["state"] == "skipped"
    assert r_late.state["J8"]["reason"] == "box_start_by_8_hours"


def test_s24_queue_stop_all_at_box_hour_8_2(tmp_path):
    _setup_scenario(tmp_path, j0_hang=True)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    created = "2026-12-24T00:00:00Z"
    base = qr._parse_utc(created)
    now = [base]
    import threading
    runner = _runner(tmp_path, q, work_dir=work, box_created=created, clock=lambda: now[0])
    timer = threading.Timer(0.4, lambda: now.__setitem__(0, base + 8.21 * 3600))
    timer.start()
    try:
        assert runner.run() == 0
    finally:
        timer.cancel()
    assert runner.state["J0"]["state"] == "failed"
    assert runner.state["J0"]["reason"] == "box_stop_hour_8.2"
    done = json.loads((work / "QUEUE_DONE").read_text(encoding="utf-8"))
    assert done["jobs"]["J0"]["reason"] == "box_stop_hour_8.2"
    assert "DELETE THE BOX NOW" in done["message"]


def test_s24_queue_kill_and_resume_j5_keeps_remaining_minutes(tmp_path):
    scenario = _setup_scenario(tmp_path, j5_slow=True)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    fakes = _fakes(tmp_path)
    cmd = [sys.executable, str(_BOX / "queue_runner.py"), "--queue", str(q),
           "--work-dir", str(work), "--nvidia-smi", fakes["nvidia"], "--ps-bin", fakes["ps"],
           "--docker-bin", fakes["docker"], "--disk-path", str(tmp_path),
           "--min-disk-free-gb", "0", "--shader-cache-dir", fakes["shader"],
           "--status-interval-s", "0", "--sync-interval-s", "99999",
           "--checkpoint-sync-interval-s", "99999", "--box-created",
           time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())]
    env = {**os.environ, "QUEUE_RUN_ID": ""}
    proc = subprocess.Popen(cmd, cwd=str(_REPO), env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT)
    marker = Path(str(scenario["j5_started"]))
    deadline = time.time() + 20
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert marker.exists(), "J5 never started"
    time.sleep(0.4)
    pid = int(marker.read_text(encoding="utf-8"))
    proc.kill()
    proc.wait(timeout=5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    calls_before = [json.loads(line) for line in
                    (work / "j5_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls_before) == 1
    assert float(calls_before[0]["max_minutes"]) == pytest.approx(162.0, abs=0.1)
    proc2 = subprocess.Popen(cmd, cwd=str(_REPO), env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.STDOUT)
    assert proc2.wait(timeout=40) == 0
    calls_after = [json.loads(line) for line in
                   (work / "j5_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls_after) == 2
    assert float(calls_after[1]["max_minutes"]) < float(calls_after[0]["max_minutes"])
    assert _counts(work).count("J6") == 1
    status = json.loads((work / "queue_status.json").read_text(encoding="utf-8"))
    assert status["jobs"]["J5"]["state"] == "done"
    assert status["jobs"]["J5"]["attempts"] == 2
    assert (work / "QUEUE_DONE").is_file()
