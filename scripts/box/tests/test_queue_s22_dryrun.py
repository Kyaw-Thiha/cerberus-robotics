"""Fast dry runs of the whole S22 queue with fake jobs: normal path, J4 short_ok false,
a hanging launch killed/retried/given up, runner killed in J5 and resumed, and J5 cut at box
hour 9.3 with J6 still running. Each test prints the job table.
"""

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
counter = work / "counts.txt"
with counter.open("a", encoding="utf-8") as fh:
    fh.write(job + "\n")
args = sys.argv[1:]
max_minutes = args[args.index("--max-minutes") + 1] if "--max-minutes" in args else None
if "--hang-smoke" in args or job in scenario.get("hang", []):
    time.sleep(60)
    sys.exit(0)
if job == "J5" and scenario.get("j5_slow") and not Path(scenario["ckpt"]).exists():
    Path(scenario["ckpt"]).parent.mkdir(parents=True, exist_ok=True)
    Path(scenario["ckpt"]).write_text("ckpt", encoding="utf-8")
    Path(scenario["j5_started"]).write_text(str(os.getpid()), encoding="utf-8")
    (work / "j5_args.txt").write_text(str(max_minutes), encoding="utf-8")
    while True:
        time.sleep(0.05)
fields = {
    "J0": {"queue_ok": True},
    "J1": {"setup_ok": True},
    "J2": {"harness_ok": bool(scenario.get("harness_ok", True))},
    "J3": {"smoke_ok": True, "num_envs": 4096, "updates_per_hour": 120.0},
    "J4": {"short_ok": bool(scenario.get("short_ok", True)),
           "last_checkpoint": scenario["ckpt"]},
    "J5": {"long_ok": True, "last_checkpoint": scenario["ckpt"],
           "resumed": Path(scenario["ckpt"]).exists()},
    "J5D": {"debug_ok": True, "last_checkpoint": scenario["ckpt"]},
    "J6": {"test_ok": True, "last_checkpoint": scenario["ckpt"]},
    "J7": {"videos_ok": True},
}
doc = {"job": job, "run_id": run_id, "status": "MEASURED",
       "max_minutes": max_minutes, **fields[job]}
out = Path(os.environ["QUEUE_RESULT_FILE"])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(doc) + "\n", encoding="utf-8")
'''


def _fake_script(tmp_path: Path) -> str:
    path = tmp_path / "fake_job.py"
    path.write_text(textwrap.dedent(FAKE_JOB), encoding="utf-8")
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def _fake_queue(tmp_path: Path, *, timeout_override: dict[str, float] | None = None,
                smoke_hang_job: str | None = None) -> Path:
    raw = __import__("yaml").safe_load((_BOX / "queue_s22.yaml").read_text(encoding="utf-8"))
    script = _fake_script(tmp_path)
    overrides = timeout_override or {}
    for job in raw["jobs"]:
        max_arg = " --max-minutes {max_minutes}" if "{max_minutes}" in job["cmd"] else ""
        job["cmd"] = f"{script} --result {{result}}{max_arg}"
        if job["id"] in overrides:
            job["timeout_s"] = overrides[job["id"]]
        if smoke_hang_job == job["id"]:
            job["smoke_cmd"] = f"{script} --hang-smoke --result {{result}}"
            job["smoke_timeout_s"] = 0.2
    out = tmp_path / "queue_fake.yaml"
    out.write_text(__import__("yaml").safe_dump(raw), encoding="utf-8")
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


def _labelled_table(scenario: str, state: dict[str, dict]) -> str:
    lines = [f"==== {scenario} ====", "job   state      attempts retries reason"]
    for jid in ("J0", "J1", "J2", "J3", "J4", "J5", "J5D", "J6", "J7"):
        st = state[jid]
        lines.append(f"{jid:5s} {st['state']:10s} {st['attempts']:8d} {st['retries']:7d} "
                     f"{st['reason'] or '-'}")
    return "\n".join(lines)


def _setup_scenario(tmp_path: Path, **scenario) -> dict[str, object]:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    ckpt = work / "runs" / "J5" / "train" / "model_100.pt"
    base = {"ckpt": str(ckpt), "short_ok": True,
            "j5_started": str(tmp_path / "j5_started.txt")}
    base.update(scenario)
    (work / "scenario.json").write_text(json.dumps(base), encoding="utf-8")
    return base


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


def test_dryrun_a_normal_path(tmp_path):
    _setup_scenario(tmp_path)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    table = _labelled_table("(a) normal path", runner.state)
    print(table)
    assert all(runner.state[j]["state"] == "done"
               for j in ("J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7"))
    assert runner.state["J5D"]["state"] == "skipped"
    assert runner.state["J5D"]["reason"].startswith("when_false")
    assert (work / "counts.txt").read_text().split() == [
        "J0", "J1", "J2", "J3", "J4", "J5", "J6", "J7"]


def test_dryrun_b_j4_fails_j5d_and_j7_run_j5_j6_do_not(tmp_path):
    _setup_scenario(tmp_path, short_ok=False)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    table = _labelled_table("(b) J4 short_ok false -> J5D and J7", runner.state)
    print(table)
    assert runner.state["J4"]["state"] == "done"
    assert runner.state["J5D"]["state"] == "done"
    assert runner.state["J7"]["state"] == "done"
    assert runner.state["J5"]["state"] == "skipped"
    assert runner.state["J5"]["reason"].startswith("when_false")
    assert runner.state["J6"]["state"] == "skipped"
    assert runner.state["J6"]["reason"].startswith("blocked_by")
    counts = (work / "counts.txt").read_text().split()
    assert "J5" not in counts and "J6" not in counts
    assert counts[-2:] == ["J5D", "J7"]


def test_dryrun_c_hanging_launch_killed_retried_then_given_up(tmp_path):
    _setup_scenario(tmp_path, hang=["J0"])
    q = _fake_queue(tmp_path, smoke_hang_job="J0")
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    t0 = time.monotonic()
    assert runner.run() == 0
    assert time.monotonic() - t0 < 10
    table = _labelled_table("(c) J0 launch hangs -> killed, retried 3x, given up", runner.state)
    print(table)
    assert runner.state["J0"]["state"] == "failed"
    assert runner.state["J0"]["retries"] == 3
    assert runner.state["J0"]["reason"].startswith("smoke_timeout")
    docker_log = Path(runner._test_docker_log).read_text(encoding="utf-8")
    assert docker_log.count("kill cerberus_q_") >= 4
    assert runner.state["J1"]["state"] == "skipped"  # missing queue_ok condition
    assert runner.state["J1"]["reason"].startswith("when_false")


def test_dryrun_d_runner_killed_in_j5_and_resumed(tmp_path):
    scenario = _setup_scenario(tmp_path, j5_slow=True)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    # First runner with fast J3/J4: make J5 slow only after earlier jobs complete by pre-seeding?
    # Run in a subprocess so SIGKILL kills the runner while J5 is running.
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
    marker = Path(scenario["j5_started"])
    deadline = time.time() + 20
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert marker.exists(), "J5 never started"
    pid = int(marker.read_text())
    proc.kill()
    proc.wait(timeout=5)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    counts_before = (work / "counts.txt").read_text().split()
    assert counts_before.count("J5") == 1
    assert counts_before[:5] == ["J0", "J1", "J2", "J3", "J4"]
    # Resume: finished jobs are not rerun and J5 continues from its own checkpoint.
    proc2 = subprocess.Popen(cmd, cwd=str(_REPO), env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.STDOUT)
    assert proc2.wait(timeout=30) == 0
    counts_after = (work / "counts.txt").read_text().split()
    for jid in ("J0", "J1", "J2", "J3", "J4", "J6", "J7"):
        assert counts_after.count(jid) == 1, (jid, counts_after)
    assert counts_after.count("J5") == 2
    doc = json.loads((work / "results" / "J5.json").read_text(encoding="utf-8"))
    assert doc["resumed"] is True
    status = json.loads((work / "queue_status.json").read_text(encoding="utf-8"))
    table = _labelled_table("(d) runner killed in J5 and resumed", status["jobs"])
    print(table)
    assert status["jobs"]["J5"]["state"] == "done"
    assert status["jobs"]["J4"]["attempts"] == 1
    assert (work / "QUEUE_DONE").is_file()


def test_dryrun_e_j5_cut_at_box_hour_9_3_and_j6_still_runs(tmp_path):
    scenario = _setup_scenario(tmp_path, j5_slow=True)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    marker = Path(scenario["j5_started"])
    created = "2026-12-23T00:00:00Z"
    base = qr._parse_utc(created)

    def clock():
        # Jump from box hour 4.8 to just past the 9.3 h J5 stop as soon as J5 starts.
        return base + (9.31 if marker.exists() else 4.8) * 3600.0

    runner = _runner(tmp_path, q, work_dir=work, box_created=created, clock=clock)
    assert runner.run() == 0
    table = _labelled_table("(e) J5 cut at box hour 9.3, J6 still runs", runner.state)
    print(table)
    assert runner.state["J5"]["state"] == "failed"
    assert runner.state["J5"]["reason"].startswith("timeout_")
    assert runner.state["J5"]["attempts"] == 1  # a timeout is not retried
    assert float((work / "j5_args.txt").read_text(encoding="utf-8")) == pytest.approx(
        min(270.0, (9.3 - 4.8) * 60.0) - 12.0, abs=0.01)
    assert runner.state["J6"]["state"] == "done"
    assert runner.state["J7"]["state"] == "done"
    counts = (work / "counts.txt").read_text().split()
    assert "J6" in counts and "J5" in counts
    assert json.loads((work / "QUEUE_DONE").read_text(encoding="utf-8"))["message"] == \
        "DELETE THE BOX NOW, it costs 1.09 USD per hour"


def test_dryrun_f_harness_gate_false_is_done_once_j5_skipped_j5d_rules_unchanged(tmp_path, capsys):
    _setup_scenario(tmp_path, harness_ok=False, short_ok=True)
    q = _fake_queue(tmp_path)
    work = tmp_path / "work"
    runner = _runner(tmp_path, q, work_dir=work)
    assert runner.run() == 0
    table = _labelled_table("(f) J2 gate harness_ok false -> done once, J5 skipped", runner.state)
    print(table)
    assert runner.state["J2"]["state"] == "done"
    assert runner.state["J2"]["attempts"] == 1 and runner.state["J2"]["retries"] == 0
    assert runner.state["J5"]["state"] == "skipped"
    assert runner.state["J5"]["reason"].startswith("when_false")
    assert runner.state["J5D"]["state"] == "skipped"
    assert runner.state["J5D"]["reason"].startswith("when_false")
    counts = (work / "counts.txt").read_text().split()
    assert counts.count("J2") == 1 and "J5" not in counts and "J5D" not in counts

    # With short_ok false, J5D still runs (its rule is only J4 finished + short_ok false).
    _setup_scenario(tmp_path / "shortfalse", harness_ok=False, short_ok=False)
    q2 = _fake_queue(tmp_path / "shortfalse")
    runner2 = _runner(tmp_path / "shortfalse", q2, work_dir=tmp_path / "shortfalse" / "work")
    assert runner2.run() == 0
    assert runner2.state["J5D"]["state"] == "done"
    assert runner2.state["J5"]["state"] == "skipped"
