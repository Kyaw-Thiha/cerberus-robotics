"""Fast dry runs of the whole S23 queue with fake jobs: normal, J3 no_go variants, J0 fail, hang,
kill/resume in J4 and a late box cut at 6.5 h."""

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
def _write_default_j3():
    out = Path(os.environ["QUEUE_RESULT_FILE"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "job": "J3", "run_id": run_id, "status": "FAILED", "go": True,
        "measured": False, "note": "J3 not measured", "config": "joint_body_v2",
    }) + "\n", encoding="utf-8")
if job == "J3" and scenario.get("j3_hang"):
    _write_default_j3()
    time.sleep(60)
    sys.exit(0)
if job == "J3" and scenario.get("j3_crash_once") and os.environ.get("QUEUE_ATTEMPT", "1") == "1":
    _write_default_j3()
    sys.exit(137)
if job in scenario.get("hang", []):
    time.sleep(60)
    sys.exit(0)
if job == "J5" and scenario.get("j5_hang"):
    time.sleep(60)
    sys.exit(0)
if job == "J0" and scenario.get("j0_fail"):
    sys.exit(1)
if job == "J4" and scenario.get("j4_slow"):
    log = work / "j4_calls.jsonl"
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"max_minutes": max_minutes}) + "\n")
    if not Path(scenario["j4_started"]).exists():
        Path(scenario["j4_started"]).write_text(str(os.getpid()), encoding="utf-8")
        while True:
            time.sleep(0.05)
if job == "J4" and scenario.get("late_cut"):
    (work / "j4_args.json").write_text(json.dumps({"max_minutes": max_minutes}), encoding="utf-8")
    Path(scenario["j4_started"]).write_text(str(os.getpid()), encoding="utf-8")
    while True:
        time.sleep(0.05)
if job in ("J2", "J4", "J4B"):
    (work / f"{job}_args.json").write_text(
        json.dumps({"max_minutes": max_minutes, "args": args}), encoding="utf-8")
if job == "J4B":
    j3_doc = json.loads((work / "results" / "J3.json").read_text(encoding="utf-8"))
    (work / "j4b_config.txt").write_text(str(j3_doc.get("config", "")), encoding="utf-8")
cfg = "joint_body_v2"
if job == "J3":
    go = bool(scenario.get("go", True))
    cfg = scenario.get("variant", "joint_body_v2") if not go else "joint_body_v2"
    fields = {"go": go, "config": cfg, "measured": True}
elif job == "J0":
    fields = {"queue_ok": True, "video_ok": bool(scenario.get("j0_video_ok", True))}
elif job == "J1":
    fields = {"s22_body_result": True}
elif job in ("J2", "J4", "J4B"):
    fields = {"has_checkpoint": True, "last_checkpoint": scenario["ckpt"]}
elif job == "J5":
    fields = {"test_ok": True, "last_checkpoint": scenario["ckpt"]}
elif job == "J6":
    fields = {"videos_ok": True}
elif job == "J7":
    fields = {"stills_ok": True}
else:
    fields = {}
doc = {"job": job, "run_id": run_id, "status": "MEASURED", **fields}
out = Path(os.environ["QUEUE_RESULT_FILE"])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(doc) + "\n", encoding="utf-8")
'''


def _fake_script(tmp_path: Path) -> str:
    path = tmp_path / "fake_job.py"
    path.write_text(textwrap.dedent(FAKE_JOB), encoding="utf-8")
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def _fake_queue(tmp_path: Path, *, timeout_override: dict[str, float] | None = None,
                retries_override: dict[str, int] | None = None) -> Path:
    raw = yaml.safe_load((_BOX / "queue_s23.yaml").read_text(encoding="utf-8"))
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
    return runner


def _setup_scenario(tmp_path: Path, **scenario) -> dict[str, object]:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    ckpt = work / "runs" / "J2" / "train" / "model_100.pt"
    base = {"ckpt": str(ckpt), "j4_started": str(tmp_path / "j4_started.txt"),
            "go": True}
    base.update(scenario)
    (work / "scenario.json").write_text(json.dumps(base), encoding="utf-8")
    return base


def _counts(work: Path) -> list[str]:
    return (work / "counts.txt").read_text().split()


@pytest.mark.parametrize("go, expected_config, skipped", [
    (True, "joint_body_v2", "J4B"),
    (False, "joint_body_v2_angle", "J4"),
    (False, "joint_body_v2_steady", "J4"),
])
def test_s23_dryrun_normal_and_j3_no_go_variants(tmp_path, go, expected_config, skipped):
    variant = expected_config if not go else "joint_body_v2"
    _setup_scenario(tmp_path, go=go, variant=variant)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert all(runner.state[j]["state"] == "done"
               for j in ("J0", "J1", "J2", "J3", "J5", "J6", "J7"))
    assert runner.state[skipped]["state"] == "skipped"
    assert runner.state[skipped]["reason"].startswith("when_false")
    expected = ["J0", "J1", "J2", "J3", "J4" if go else "J4B", "J5", "J6", "J7"]
    assert _counts(work) == expected
    doc3 = json.loads((work / "results" / "J3.json").read_text(encoding="utf-8"))
    assert doc3["config"] == expected_config
    if not go:
        assert (work / "j4b_config.txt").read_text(encoding="utf-8") == expected_config


def test_s23_dryrun_j0_fails_stops_dependents(tmp_path):
    _setup_scenario(tmp_path, j0_fail=True)
    q = _fake_queue(tmp_path, retries_override={"J0": 0})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J0"]["state"] == "failed"
    assert runner.state["J1"]["state"] == "skipped"
    assert runner.state["J1"]["reason"].startswith("when_false")
    assert runner.state["J2"]["state"] == "skipped"
    assert runner.state["J2"]["reason"].startswith("blocked_by")
    assert runner.state["J4"]["state"] == "skipped"
    assert runner.state["J4B"]["state"] == "skipped"
    assert runner.state["J5"]["state"] == "skipped"
    assert _counts(work) == ["J0"]


def test_s23_dryrun_j0_video_failure_still_runs_training(tmp_path):
    _setup_scenario(tmp_path, j0_video_ok=False)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J0"]["state"] == "done"
    assert all(runner.state[j]["state"] == "done"
               for j in ("J1", "J2", "J3", "J4", "J5", "J6", "J7"))
    assert _counts(work) == ["J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7"]


def test_s23_dryrun_j3_hang_leaves_default_go_true_then_j4_and_j5_run(tmp_path):
    _setup_scenario(tmp_path, j3_hang=True)
    q = _fake_queue(tmp_path, timeout_override={"J3": 0.2})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J3"]["state"] == "failed"
    assert runner.state["J3"]["reason"].startswith("timeout_")
    doc3 = json.loads((work / "results" / "J3.json").read_text(encoding="utf-8"))
    assert doc3["go"] is True and doc3["measured"] is False
    assert doc3["note"] == "J3 not measured"
    assert runner.state["J4"]["state"] == "done"
    assert runner.state["J5"]["state"] == "done"
    assert runner.state["J4B"]["state"] == "skipped"


def test_s23_dryrun_j3_crash_retry_still_works_with_prewritten_default(tmp_path):
    _setup_scenario(tmp_path, j3_crash_once=True)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J3"]["state"] == "done"
    assert runner.state["J3"]["attempts"] == 2
    assert runner.state["J3"]["retries"] == 1
    doc3 = json.loads((work / "results" / "J3.json").read_text(encoding="utf-8"))
    assert doc3["status"] == "MEASURED" and doc3["measured"] is True
    assert _counts(work).count("J3") == 2


def test_s23_dryrun_j5_timeout_still_runs_j6(tmp_path):
    _setup_scenario(tmp_path, j5_hang=True)
    q = _fake_queue(tmp_path, timeout_override={"J5": 0.2})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    assert runner.state["J5"]["state"] == "failed"
    assert runner.state["J5"]["reason"].startswith("timeout_")
    assert runner.state["J6"]["state"] == "done"
    assert "J6" in _counts(work)


def test_s23_dryrun_hanging_launch_is_killed(tmp_path):
    _setup_scenario(tmp_path, hang=["J0"])
    q = _fake_queue(tmp_path, timeout_override={"J0": 0.2})
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    t0 = time.monotonic()
    assert runner.run() == 0
    assert time.monotonic() - t0 < 10
    assert runner.state["J0"]["state"] == "failed"
    assert runner.state["J0"]["reason"].startswith("timeout_")
    assert runner.state["J1"]["state"] == "skipped"
    docker_log = Path(runner._test_docker_log).read_text(encoding="utf-8")
    assert "kill cerberus_q_" in docker_log


def test_s23_dryrun_late_box_training_cut_at_6_5_and_j5_runs(tmp_path):
    _setup_scenario(tmp_path, late_cut=True)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    marker = Path(json.loads((work / "scenario.json").read_text(encoding="utf-8"))["j4_started"])
    created = "2026-12-23T00:00:00Z"
    base = qr._parse_utc(created)

    def clock():
        # Jump from box hour 6.0 to just past the 6.5 h training stop when J4 starts.
        return base + (6.51 if marker.exists() else 6.0) * 3600.0

    runner = _runner(tmp_path, q, work_dir=work, box_created=created, clock=clock)
    assert runner.run() == 0
    args_doc = json.loads((work / "j4_args.json").read_text(encoding="utf-8"))
    assert float(args_doc["max_minutes"]) == pytest.approx(21.0, abs=0.01)
    assert runner.state["J4"]["state"] == "failed"
    assert runner.state["J4"]["reason"].startswith("timeout_")
    assert runner.state["J5"]["state"] == "done"
    assert runner.state["J6"]["state"] == "done"
    counts = _counts(work)
    assert "J5" in counts and "J6" in counts


def test_s23_dryrun_kill_and_resume_j4_keeps_remaining_minutes(tmp_path):
    scenario = _setup_scenario(tmp_path, j4_slow=True)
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
    env = {**os.environ, "QUEUE_TEST": "1"}
    proc = subprocess.Popen(cmd, cwd=str(_REPO), env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT)
    marker = Path(scenario["j4_started"])
    deadline = time.time() + 20
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert marker.exists(), "J4 never started"
    time.sleep(0.5)
    pid = int(marker.read_text(encoding="utf-8"))
    proc.kill()
    proc.wait(timeout=5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    calls_before = [json.loads(line) for line in
                    (work / "j4_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls_before) == 1
    assert float(calls_before[0]["max_minutes"]) == pytest.approx(177.0, abs=0.01)
    proc2 = subprocess.Popen(cmd, cwd=str(_REPO), env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.STDOUT)
    assert proc2.wait(timeout=30) == 0
    calls_after = [json.loads(line) for line in
                   (work / "j4_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls_after) == 2
    assert float(calls_after[1]["max_minutes"]) < float(calls_after[0]["max_minutes"])
    assert _counts(work).count("J5") == 1
    status = json.loads((work / "queue_status.json").read_text(encoding="utf-8"))
    assert status["jobs"]["J4"]["state"] == "done"
    assert status["jobs"]["J4"]["attempts"] == 2
    assert (work / "QUEUE_DONE").is_file()
