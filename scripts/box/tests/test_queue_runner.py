"""CPU tests for scripts/box/queue_runner.py: fake jobs, fake nvidia-smi/ps/docker, fake clock."""

from __future__ import annotations

import json
import os
import shlex
import sys
import textwrap
import time
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box import queue_runner as qr


def _script(path: Path, body: str) -> str:
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def _fake_bin(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)
    return path


def _ok_job_cmd(tmp_path: Path, name: str, *, sleep_s: float = 0.0,
                counter: Path | None = None, extra: str = "") -> str:
    """A fake job that writes a valid result (job/run_id/status) and optional counter line."""
    count_lines = ""
    if counter is not None:
        count_lines = f"open({str(counter)!r}, 'a').write(os.environ['QUEUE_JOB_ID'] + '\\n')\n"
    return _script(tmp_path / f"{name}.py", f"""
        import json, os, sys, time
        from pathlib import Path
        {count_lines}
        time.sleep({sleep_s})
        path = Path(os.environ["QUEUE_RESULT_FILE"])
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {{
            "schema": "cerberus.box.job_result/1",
            "job": os.environ["QUEUE_JOB_ID"],
            "run_id": os.environ["QUEUE_RUN_ID"],
            "status": "MEASURED",
            "label": "MEASURED",
            {extra}
        }}
        path.write_text(json.dumps(doc) + "\\n", encoding="utf-8")
    """)


def _fakes(tmp_path: Path) -> dict[str, Path]:
    docker_log = tmp_path / "docker.log"
    docker = _fake_bin(tmp_path / "fake-docker", f"""
        import sys
        from pathlib import Path
        args = sys.argv[1:]
        with open({str(docker_log)!r}, "a", encoding="utf-8") as fh:
            fh.write(" ".join(args) + "\\n")
        if args[:1] == ["ps"]:
            print(Path({str(tmp_path / 'containers.txt')!r}).read_text() if Path({str(tmp_path / 'containers.txt')!r}).exists() else "", end="")
        elif args[:1] == ["rm"] and len(args) >= 2:
            f = Path({str(tmp_path / 'containers.txt')!r})
            if f.exists():
                f.write_text("".join(l + "\\n" for l in f.read_text().splitlines() if l.strip() and l.strip() != args[-1]))
        elif args[:1] == ["inspect"]:
            print(Path({str(tmp_path / 'inspect.txt')!r}).read_text() if Path({str(tmp_path / 'inspect.txt')!r}).exists() else "", end="")
    """)
    ps = _fake_bin(tmp_path / "fake-ps", f"""
        from pathlib import Path
        p = Path({str(tmp_path / 'ps.txt')!r})
        print(p.read_text() if p.exists() else "", end="")
    """)
    nvidia = _fake_bin(tmp_path / "fake-nvidia-smi", """
        print("1920, 48000")
    """)
    shader = tmp_path / "shader_cache"
    shader.mkdir(exist_ok=True)
    return {"docker": docker, "docker_log": docker_log, "ps": ps, "nvidia": nvidia,
            "shader": shader}


def _queue(tmp_path: Path, jobs: list[dict], sync: dict | None = None) -> Path:
    doc = {"queue": "test", "version": 1, "jobs": jobs}
    if sync is not None:
        doc["sync"] = sync
    path = tmp_path / "queue.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def _job(job_id: str, cmd: str, **extra) -> dict:
    job = {
        "id": job_id, "cmd": cmd, "needs": [], "timeout_s": 30, "retries": 0,
        "max_parallel_group": None, "gpu_mem_gb": 0, "result": f"results/{job_id}.json",
        "on_fail": "continue", "optional": False,
    }
    job.update(extra)
    return job


def _runner(tmp_path: Path, queue_path: Path, **kwargs) -> qr.QueueRunner:
    fakes = _fakes(tmp_path)
    work = tmp_path / "work"
    params = {
        "work_dir": work,
        "nvidia_smi": str(fakes["nvidia"]),
        "ps_bin": str(fakes["ps"]),
        "docker_bin": str(fakes["docker"]),
        "disk_path": tmp_path,
        "min_disk_free_gb": 0.0,
        "shader_cache_dir": fakes["shader"],
        "status_interval_s": 0.0,
        "sync_interval_s": 99999.0,
        "checkpoint_sync_interval_s": 99999.0,
        "min_launch_training_s": 0.01,
        "min_launch_other_s": 0.01,
    }
    params.update(kwargs)
    runner = qr.QueueRunner(queue_path, **params)
    runner._test_fakes = fakes
    return runner


# ---- quoted strings in when, missing results logged ------------------------------------
def test_when_quoted_strings_and_missing_result_is_false_logged(tmp_path):
    result = tmp_path / "T0.json"
    result.write_text(json.dumps({"status": "MEASURED", "ok": True, "n": 10}), encoding="utf-8")
    assert qr.evaluate_when("T0.json:status == 'MEASURED'", tmp_path) is True
    assert qr.evaluate_when("T0.json:status == \"MEASURED\"", tmp_path) is True
    assert qr.evaluate_when("T0.json:status == 'NOT_RUN'", tmp_path) is False
    assert qr.evaluate_when("T0.json:ok == true", tmp_path) is True
    assert qr.evaluate_when("T0.json:ok == false", tmp_path) is False
    assert qr.evaluate_when("T0.json:n >= 10", tmp_path) is True
    logged: list[str] = []
    assert qr.evaluate_when("missing.json:ok == true", tmp_path, log=logged.append) is False
    assert logged and "cannot read" in logged[0]
    logged.clear()
    assert qr.evaluate_when("T0.json:absent == 1", tmp_path, log=logged.append) is False
    assert logged and "missing" in logged[0]
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    logged.clear()
    assert qr.evaluate_when("bad.json:x == 1", tmp_path, log=logged.append) is False
    assert logged and "invalid json" in logged[0]


def test_when_list_all_must_hold(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"x": 1, "y": "ok"}), encoding="utf-8")
    assert qr.evaluate_when(["a.json:x == 1", "a.json:y == 'ok'"], tmp_path) is True
    assert qr.evaluate_when(["a.json:x == 1", "a.json:y == 'no'"], tmp_path) is False
    assert qr.evaluate_when([], tmp_path) is True


# ---- timeout/kill stops the named docker container -------------------------------------
def test_timeout_kills_named_docker_container(tmp_path):
    slow = _script(tmp_path / "slow.py", "import time; time.sleep(30)\n")
    q = _queue(tmp_path, [_job("J", slow, timeout_s=0.3, retries=0)])
    runner = _runner(tmp_path, q)
    t0 = time.monotonic()
    assert runner.run() == 0
    assert time.monotonic() - t0 < 10
    st = runner.state["J"]
    assert st["state"] == "failed" and st["reason"].startswith("timeout_")
    docker_log = runner._test_fakes["docker_log"].read_text(encoding="utf-8")
    assert "kill cerberus_q_" in docker_log
    assert "J" in docker_log.split("kill", 1)[1]


def test_cleanup_between_crash_retries_kills_leftovers(tmp_path):
    containers = str(tmp_path / "containers.txt")
    crash = _script(tmp_path / "crash.py", f"""
        import sys
        from pathlib import Path
        Path({containers!r}).write_text("cerberus_q_crash_leftover\\n")
        print("Segmentation fault", flush=True)
        sys.exit(139)
    """)
    q = _queue(tmp_path, [_job("C", crash, retries=3, gpu_mem_gb=1)])
    runner = _runner(tmp_path, q)
    assert runner.run() == 0
    st = runner.state["C"]
    assert st["state"] == "failed" and st["attempts"] == 4 and st["retries"] == 3
    log = runner._test_fakes["docker_log"].read_text(encoding="utf-8")
    assert log.count("kill cerberus_q_crash_leftover") == 3
    assert log.count("rm -f cerberus_q_crash_leftover") == 3


# ---- own containers are not stale; launch checks ---------------------------------------
def test_active_container_processes_not_stale_and_leftovers_block(tmp_path):
    fakes = _fakes(tmp_path)
    tmp_path.joinpath("containers.txt").write_text("cerberus_q_run_J_1\n", encoding="utf-8")
    tmp_path.joinpath("inspect.txt").write_text("4242\n", encoding="utf-8")
    tmp_path.joinpath("ps.txt").write_text(
        "4242 1 /workspace/isaaclab/isaaclab.sh -p job\n"
        "4243 4242 KitLauncher --headless\n",
        encoding="utf-8",
    )
    pf = qr.preflight_kit(
        nvidia_smi=str(fakes["nvidia"]), ps_bin=str(fakes["ps"]), docker_bin=str(fakes["docker"]),
        disk_path=tmp_path, min_disk_free_gb=1.0, shader_cache_dir=fakes["shader"],
        fresh_gpu=True, active_pids={4241}, active_containers={"cerberus_q_run_J_1"},
    )
    assert pf["checks"]["no_stale_kit"]["ok"] is True
    assert pf["checks"]["no_stale_containers"]["ok"] is True
    assert pf["ok"] is True

    tmp_path.joinpath("ps.txt").write_text("9000 1 isaac-sim app\n", encoding="utf-8")
    pf = qr.preflight_kit(
        nvidia_smi=str(fakes["nvidia"]), ps_bin=str(fakes["ps"]), docker_bin=str(fakes["docker"]),
        disk_path=tmp_path, min_disk_free_gb=1.0, shader_cache_dir=fakes["shader"],
        fresh_gpu=True, active_containers={"cerberus_q_run_J_1"},
    )
    assert pf["checks"]["no_stale_kit"]["ok"] is False and pf["ok"] is False

    tmp_path.joinpath("ps.txt").write_text("", encoding="utf-8")
    tmp_path.joinpath("containers.txt").write_text("cerberus_q_old_leftover\n", encoding="utf-8")
    pf = qr.preflight_kit(
        nvidia_smi=str(fakes["nvidia"]), ps_bin=str(fakes["ps"]), docker_bin=str(fakes["docker"]),
        disk_path=tmp_path, min_disk_free_gb=1.0, shader_cache_dir=fakes["shader"],
        fresh_gpu=True, active_containers=set(),
    )
    assert pf["checks"]["no_stale_containers"]["ok"] is False and pf["ok"] is False


def test_preflight_driver_disk_and_cold_shader_cache(tmp_path):
    fakes = _fakes(tmp_path)
    cold = tmp_path / "empty_cache"
    cold.mkdir()
    pf = qr.preflight_kit(
        nvidia_smi=str(fakes["nvidia"]), ps_bin=str(fakes["ps"]), docker_bin=str(fakes["docker"]),
        disk_path=tmp_path, min_disk_free_gb=0.0, shader_cache_dir=cold, fresh_gpu=True,
    )
    assert pf["checks"]["driver"]["ok"] is True
    assert pf["checks"]["shader_cache"]["ok"] is True
    assert "cold" in pf["checks"]["shader_cache"]["detail"]
    assert pf["checks"]["nvidia_smi"]["ok"] is True

    missing_cache = tmp_path / "absent"
    pf = qr.preflight_kit(
        nvidia_smi=str(fakes["nvidia"]), ps_bin=str(fakes["ps"]), docker_bin=str(fakes["docker"]),
        disk_path=tmp_path, min_disk_free_gb=0.0, shader_cache_dir=missing_cache, fresh_gpu=True,
    )
    assert pf["checks"]["shader_cache"]["ok"] is False

    pf = qr.preflight_kit(
        nvidia_smi=str(fakes["nvidia"]), ps_bin=str(fakes["ps"]), docker_bin=str(fakes["docker"]),
        disk_path=tmp_path, min_disk_free_gb=1e9, shader_cache_dir=cold, fresh_gpu=True,
    )
    assert pf["checks"]["disk_free"]["ok"] is False

    bad_nvidia = _fake_bin(tmp_path / "bad-nvidia", 'print("NVIDIA-SMI has failed")\n')
    pf = qr.preflight_kit(
        nvidia_smi=str(bad_nvidia), ps_bin=str(fakes["ps"]), docker_bin=str(fakes["docker"]),
        disk_path=tmp_path, min_disk_free_gb=0.0, shader_cache_dir=cold, fresh_gpu=True,
    )
    assert pf["checks"]["nvidia_smi"]["ok"] is False
    assert pf["checks"]["driver"]["ok"] is False


# ---- resume only keeps a job when its result is newer and valid ------------------------
def test_resume_skips_job_whose_valid_result_is_newer_than_start(tmp_path):
    counter = tmp_path / "count.txt"
    cmd = _ok_job_cmd(tmp_path, "job", counter=counter)
    q = _queue(tmp_path, [_job("J1", cmd)])
    work = tmp_path / "work"
    start = time.time() - 1
    result = work / "results" / "J1.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"job": "J1", "run_id": "run-1", "status": "MEASURED"}),
                      encoding="utf-8")
    (work / "queue_status.json").write_text(json.dumps({
        "run_id": "run-1", "box_start_epoch": start,
        "jobs": {"J1": {"state": "running", "attempts": 1, "retries": 0, "start_epoch": start}},
    }), encoding="utf-8")
    runner = _runner(tmp_path, q)
    assert runner.run_id == "run-1"
    assert runner.state["J1"]["state"] == "done"
    assert runner.run() == 0
    assert not counter.exists()
    assert runner.state["J1"]["state"] == "done"


@pytest.mark.parametrize("doc,age", [
    ({"job": "WRONG", "run_id": "run-1", "status": "MEASURED"}, 0),
    ({"job": "J1", "run_id": "other-run", "status": "MEASURED"}, 0),
    ({"job": "J1", "run_id": "run-1", "status": "FAILED"}, 0),
    ({"job": "J1", "run_id": "run-1"}, 0),
    ({"job": "J1", "run_id": "run-1", "status": "MEASURED"}, 200),
])
def test_resume_reruns_stale_invalid_or_failed_result(tmp_path, doc, age):
    counter = tmp_path / "count.txt"
    cmd = _ok_job_cmd(tmp_path, "job", counter=counter)
    q = _queue(tmp_path, [_job("J1", cmd)])
    work = tmp_path / "work"
    start = time.time() - 1
    result = work / "results" / "J1.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps(doc), encoding="utf-8")
    os.utime(result, (time.time() - age, time.time() - age))
    (work / "queue_status.json").write_text(json.dumps({
        "run_id": "run-1", "box_start_epoch": start,
        "jobs": {"J1": {"state": "running", "attempts": 1, "retries": 0, "start_epoch": start}},
    }), encoding="utf-8")
    runner = _runner(tmp_path, q)
    assert runner.run() == 0
    assert counter.exists()  # it was rerun
    assert runner.state["J1"]["state"] == "done"
    final = json.loads(result.read_text(encoding="utf-8"))
    assert final["run_id"] == "run-1" and final["status"] == "MEASURED"


def test_done_requires_job_id_run_id_and_status_not_failed(tmp_path):
    cmd = _script(tmp_path / "bad.py", """
        import json, os
        from pathlib import Path
        p = Path(os.environ["QUEUE_RESULT_FILE"]); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"job": os.environ["QUEUE_JOB_ID"], "run_id": os.environ["QUEUE_RUN_ID"],
                                 "status": "FAILED"}))
    """)
    q = _queue(tmp_path, [_job("J", cmd, retries=3)])
    runner = _runner(tmp_path, q)
    assert runner.run() == 0
    assert runner.state["J"]["state"] == "failed"
    assert runner.state["J"]["reason"] == "result_status_failed"


# ---- clear QUEUE_DONE and take a lock file ---------------------------------------------
def test_clears_stale_queue_done_and_takes_lock_file(tmp_path):
    cmd = _ok_job_cmd(tmp_path, "job")
    q = _queue(tmp_path, [_job("J", cmd)])
    work = tmp_path / "work"
    work.mkdir()
    done = work / "QUEUE_DONE"
    done.write_text("STALE\n", encoding="utf-8")
    runner = _runner(tmp_path, q)
    assert runner.run() == 0
    assert json.loads(done.read_text(encoding="utf-8"))["schema"] == qr.STATUS_SCHEMA
    assert not runner.lock_path.exists()

    # A live lock makes a second runner refuse instead of double-running the queue.
    runner.lock_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    with pytest.raises(qr.QueueError):
        runner.run()
    runner.lock_path.unlink()


# ---- async smoke does not block the monitor --------------------------------------------
def test_smoke_runs_async_and_does_not_block_monitor(tmp_path):
    smoke_sleep = _fake_bin(tmp_path / "smoke.py", "import time; time.sleep(1.0)\n")
    heavy_cmd = _ok_job_cmd(tmp_path, "heavy")
    fast_cmd = _ok_job_cmd(tmp_path, "fast", sleep_s=0.1)
    q = _queue(tmp_path, [
        _job("H", heavy_cmd, gpu_mem_gb=1, smoke_cmd=f"{smoke_sleep}"),
        _job("F", fast_cmd),
    ])
    runner = _runner(tmp_path, q)
    t0 = time.monotonic()
    assert runner.run() == 0
    assert time.monotonic() - t0 < 6
    assert runner.state["H"]["state"] == "done" and runner.state["F"]["state"] == "done"
    # F had no smoke and finished while H's smoke was still running.
    assert runner.state["F"]["end"] <= runner.state["H"]["start"]
    log = (runner.logs_dir / "queue.log").read_text(encoding="utf-8")
    assert "smoke start job=H" in log and "smoke ok job=H" in log


def test_smoke_timeout_kills_container_and_fails_job(tmp_path):
    slow_smoke = _script(tmp_path / "smoke.py", "import time; time.sleep(30)\n")
    cmd = _ok_job_cmd(tmp_path, "heavy")
    q = _queue(tmp_path, [_job("H", cmd, gpu_mem_gb=1, smoke_cmd=slow_smoke,
                              smoke_timeout_s=0.3, retries=0)])
    runner = _runner(tmp_path, q)
    t0 = time.monotonic()
    assert runner.run() == 0
    assert time.monotonic() - t0 < 10
    assert runner.state["H"]["state"] == "failed"
    assert runner.state["H"]["reason"].startswith("smoke_timeout")
    assert "kill cerberus_q_" in runner._test_fakes["docker_log"].read_text(encoding="utf-8")


# ---- job env only what it needs --------------------------------------------------------
def test_job_env_excludes_r2_and_other_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "r2-secret-value")
    monkeypatch.setenv("R2_ACCOUNT_ID", "acct-1234")
    monkeypatch.setenv("SOME_API_KEY", "api-secret")
    monkeypatch.setenv("CERBERUS_HOST_DATA", "/data/ok")
    cmd = _script(tmp_path / "envjob.py", """
        import json, os
        from pathlib import Path
        p = Path(os.environ["QUEUE_RESULT_FILE"]); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "job": os.environ["QUEUE_JOB_ID"], "run_id": os.environ["QUEUE_RUN_ID"],
            "status": "MEASURED", "env_keys": sorted(os.environ),
            "host_data": os.environ.get("CERBERUS_HOST_DATA"),
            "startup_window": os.environ.get("CERBERUS_STARTUP_WINDOW_S"),
            "container_name": os.environ.get("CERBERUS_CONTAINER_NAME"),
        }))
    """)
    q = _queue(tmp_path, [_job("J", cmd)])
    runner = _runner(tmp_path, q)
    assert runner.run() == 0
    doc = json.loads((runner.results_dir / "J.json").read_text(encoding="utf-8"))
    keys = doc["env_keys"]
    assert not [k for k in keys if k.startswith("R2_")]
    assert "SOME_API_KEY" not in keys
    assert doc["host_data"] == "/data/ok"
    assert doc["startup_window"] == "1500"
    assert doc["container_name"].startswith("cerberus_q_")
    text = (runner.logs_dir / "queue.log").read_text(encoding="utf-8")
    assert "r2-secret-value" not in text and "api-secret" not in text


# ---- result matches run id; sync intervals and QUEUE_DONE upload last ------------------
def test_sync_checkpoints_15min_rest_30min_and_job_end(tmp_path):
    ckpt = tmp_path / "checkpoints" / "run"
    ckpt.mkdir(parents=True)
    (ckpt / "model_1.pt").write_text("x", encoding="utf-8")
    q = _queue(tmp_path, [_job("J", _ok_job_cmd(tmp_path, "job"))])
    runner = _runner(tmp_path, q, checkpoint_dirs=[ckpt], checkpoint_sync_interval_s=900.0,
                     sync_interval_s=1800.0)
    calls: list[tuple[str, str, bool]] = []
    runner._upload_dir = lambda local, remote, check=False, **k: calls.append(
        (Path(local).name, remote, bool(check)))
    now = [1000.0]
    runner.clock = lambda: now[0]
    runner.box_start_epoch = now[0]
    runner._last_sync = now[0]
    runner._last_ckpt_sync = now[0]
    runner.results_dir.mkdir(parents=True, exist_ok=True)
    (runner.results_dir / "a.json").write_text("{}", encoding="utf-8")

    assert runner._sync_to_r2(full=False) is True
    assert calls == []
    now[0] += 900
    assert runner._sync_to_r2(full=False) is True
    assert [c[0] for c in calls] == ["run"] and calls[0][1] == "s22/box_a/checkpoints/run"
    calls.clear()
    assert runner._sync_to_r2(full=True) is True  # full interval 1800 not yet due
    assert calls == []
    now[0] += 1000
    assert runner._sync_to_r2(full=True) is True
    names = [c[0] for c in calls]
    assert "results" in names and "logs" in names and "run" in names


def test_queue_done_uploaded_last_with_every_job_result(tmp_path):
    cmds = [_ok_job_cmd(tmp_path, "a"), _ok_job_cmd(tmp_path, "b")]
    q = _queue(tmp_path, [_job("A", cmds[0]), _job("B", cmds[1], needs=["A"])])
    runner = _runner(tmp_path, q)
    uploads: list[tuple[str, str, bool]] = []
    runner._upload_dir = lambda local, remote, check=False, **k: uploads.append(
        (Path(local).name, remote, bool(check)))
    assert runner.run() == 0
    done = json.loads((runner.work_dir / "QUEUE_DONE").read_text(encoding="utf-8"))
    assert set(done["jobs"]) == {"A", "B"}
    assert all(done["jobs"][k]["result"]["status"] == "MEASURED" for k in ("A", "B"))
    assert uploads, "job-end/final sync must upload"
    assert uploads[-1][0] == "QUEUE_DONE" and uploads[-1][2] is True
    assert uploads[-1][1] == "s22/box_a/QUEUE_DONE"
    assert any(name == "results" for name, _, _ in uploads)


# ---- finished semantics, when list, box clock hard limits ------------------------------
def test_needs_finished_any_and_finished_means_any_outcome(tmp_path):
    ok = _ok_job_cmd(tmp_path, "ok")
    fail = _script(tmp_path / "fail.py", "import sys; sys.exit(1)\n")
    q = _queue(tmp_path, [
        _job("F", fail, retries=0),
        _job("AfterF", ok, needs_finished=["F"]),
        _job("NeedsF", ok, needs=["F"]),
        _job("Or", ok, needs_finished_any=["AfterF", "NeedsF"]),
    ])
    runner = _runner(tmp_path, q)
    assert runner.run() == 0
    assert runner.state["F"]["state"] == "failed"
    assert runner.state["AfterF"]["state"] == "done"
    assert runner.state["NeedsF"]["state"] == "skipped"
    assert runner.state["NeedsF"]["reason"] == "blocked_by:F"
    assert runner.state["Or"]["state"] == "done"


def test_when_false_skips_with_logged_reason(tmp_path):
    ok = _ok_job_cmd(tmp_path, "ok")
    q = _queue(tmp_path, [
        _job("A", ok),
        _job("B", ok, needs_finished=["A"], when="results/A.json:flag == true"),
        _job("C", ok, needs_finished=["A"], when="results/A.json:status == 'MEASURED'"),
    ])
    runner = _runner(tmp_path, q)
    assert runner.run() == 0
    assert runner.state["B"]["state"] == "skipped"
    assert runner.state["B"]["reason"].startswith("when_false")
    assert runner.state["C"]["state"] == "done"
    assert "when false" in (runner.logs_dir / "queue.log").read_text(encoding="utf-8")


def test_box_created_sets_clock_and_deadline_limits(tmp_path):
    q = _queue(tmp_path, [
        _job("J5", _ok_job_cmd(tmp_path, "j5"), stop_by_box_hour=9.3, min_minutes_left=60,
             timeout_s=16200),
        _job("Late", _ok_job_cmd(tmp_path, "late"), timeout_s=9000),
    ])
    created = "2026-12-23T00:00:00Z"
    base = qr._parse_utc(created)
    runner = _runner(tmp_path, q, box_created=created, clock=lambda: base + 8.4 * 3600)
    assert runner.box_created_iso == created
    assert runner.state["J5"]["state"] == "pending"
    runner.run()
    assert runner.state["J5"]["state"] == "skipped"
    assert "box_min_minutes_left" in runner.state["J5"]["reason"]
    assert runner.state["Late"]["state"] == "skipped"
    assert "cannot_end_before" in runner.state["Late"]["reason"]


def test_j5_gets_max_minutes_and_is_cut_at_box_hour_9_3(tmp_path):
    j5 = _script(tmp_path / "j5.py", """
        import json, os, sys, time
        from pathlib import Path
        Path(os.environ["QUEUE_RESULT_FILE"]).parent.mkdir(parents=True, exist_ok=True)
        Path(os.environ["QUEUE_RESULT_FILE"]).write_text(json.dumps({
            "job": "J5", "run_id": os.environ["QUEUE_RUN_ID"], "status": "MEASURED",
            "max_minutes": os.environ.get("QUEUE_MAX_MINUTES")}))
        time.sleep(30)
    """)
    q = _queue(tmp_path, [_job("J5", j5, stop_by_box_hour=9.3, timeout_s=16200,
                              launch_margin_min=12)])
    created = "2026-12-23T00:00:00Z"
    base = qr._parse_utc(created)
    now = [base + 8.0 * 3600]  # 1.3 h left to 9.3 -> max-minutes min(270, 78)
    runner = _runner(tmp_path, q, box_created=created, clock=lambda: now[0])
    # Advance the clock past 9.3 h while J5 sleeps so the runner cuts it there.
    runner._job_env_orig = runner._job_env

    def clock_after_spawn():
        return now[0]
    runner.clock = clock_after_spawn
    import threading
    timer = threading.Timer(0.6, lambda: now.__setitem__(0, base + 9.31 * 3600))
    timer.start()
    try:
        runner.run()
    finally:
        timer.cancel()
    doc = json.loads((runner.results_dir / "J5.json").read_text(encoding="utf-8"))
    assert float(doc["max_minutes"]) == pytest.approx(66.0, abs=0.01)
    assert runner.state["J5"]["state"] == "failed"
    assert runner.state["J5"]["reason"].startswith("timeout_")
    assert runner.state["J5"]["retries"] == 0


def test_stop_all_at_box_hour_10_7_kills_and_writes_queue_done(tmp_path):
    slow = _script(tmp_path / "slow.py", "import time; time.sleep(30)\n")
    q = _queue(tmp_path, [_job("S", slow, timeout_s=300)])
    created = "2026-12-23T00:00:00Z"
    base = qr._parse_utc(created)
    now = [base + 10.5 * 3600]
    runner = _runner(tmp_path, q, box_created=created, clock=lambda: now[0])
    import threading
    timer = threading.Timer(0.5, lambda: now.__setitem__(0, base + 10.71 * 3600))
    timer.start()
    try:
        assert runner.run() == 0
    finally:
        timer.cancel()
    assert runner.state["S"]["state"] == "failed"
    assert runner.state["S"]["reason"] == "box_stop_hour_10.7"
    done = json.loads((runner.work_dir / "QUEUE_DONE").read_text(encoding="utf-8"))
    assert done["jobs"]["S"]["reason"] == "box_stop_hour_10.7"
    assert "kill cerberus_q_" in runner._test_fakes["docker_log"].read_text(encoding="utf-8")


def test_upload_check_patches_queue_ok_and_failure_does_not_lose_job(tmp_path):
    cmd = _script(tmp_path / "j0.py", """
        import json, os
        from pathlib import Path
        work = Path(os.environ["QUEUE_WORK_DIR"])
        (work / "results").mkdir(parents=True, exist_ok=True)
        (work / "results" / "probe.txt").write_text("probe")
        p = Path(os.environ["QUEUE_RESULT_FILE"])
        p.write_text(json.dumps({"job": os.environ["QUEUE_JOB_ID"],
                                 "run_id": os.environ["QUEUE_RUN_ID"], "status": "OK",
                                 "upload_check": "results/probe.txt", "queue_ok": None}))
    """)
    q = _queue(tmp_path, [_job("J0", cmd)])
    runner = _runner(tmp_path, q)
    seen = []
    runner._upload_dir = lambda local, remote, check=False, **k: seen.append((remote, check))
    assert runner.run() == 0
    doc = json.loads((runner.results_dir / "J0.json").read_text(encoding="utf-8"))
    assert doc["queue_ok"] is True
    assert "s22/box_a/upload_check/probe.txt" in [r for r, _ in seen] and seen[0][1] is True

    # Upload failure records queue_ok false but the job still ends done.
    work2 = tmp_path / "work2"
    runner2 = qr.QueueRunner(q, work_dir=work2, nvidia_smi=str(tmp_path / "fake-nvidia-smi"),
                             ps_bin=str(tmp_path / "fake-ps"), docker_bin=str(tmp_path / "fake-docker"),
                             disk_path=tmp_path, min_disk_free_gb=0.0,
                             shader_cache_dir=tmp_path / "shader_cache",
                             sync_interval_s=99999, checkpoint_sync_interval_s=99999,
                             min_launch_training_s=0.01, min_launch_other_s=0.01)
    runner2._test_fakes = runner._test_fakes
    runner2._upload_dir = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("r2 down"))
    assert runner2.run() == 0
    assert runner2.state["J0"]["state"] == "done"
    doc2 = json.loads((runner2.results_dir / "J0.json").read_text(encoding="utf-8"))
    assert doc2["queue_ok"] is False


def test_queue_schema_validation_and_dry_run(tmp_path):
    ok = _ok_job_cmd(tmp_path, "ok")
    q = _queue(tmp_path, [_job("A", ok)])
    assert qr.load_queue(q).jobs[0].id == "A"
    bad = _queue(tmp_path, [_job("A", ok, needs=["missing"])])
    with pytest.raises(qr.QueueError):
        qr.load_queue(bad)
    bad = _queue(tmp_path, [_job("A", ok, when="not a condition")])
    with pytest.raises(qr.QueueError):
        qr.load_queue(bad)
    bad = _queue(tmp_path, [_job("A", ok, needs=["A"])])
    with pytest.raises(qr.QueueError):
        qr.load_queue(bad)


# ---- rework 1: margins, shared retry budget, preflight timer, done message --------------------
def test_training_margin_gives_max_minutes_j4_j5_j5d(tmp_path):
    captured: list[tuple[str, float | None]] = []
    for jid, timeout_s, margin, stop, created_at, expected in [
        ("J4", 3960, 9, None, 1.0, 57.0),
        ("J5", 16200, 12, 9.3, 5.0, min(270.0, (9.3 - 5.0) * 60.0) - 12.0),
        ("J5D", 5400, 12, None, 1.0, 78.0),
    ]:
        cmd = _script(tmp_path / f"{jid}.py", """
            import json, os, sys
            from pathlib import Path
            p = Path(os.environ["QUEUE_RESULT_FILE"]); p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"job": os.environ["QUEUE_JOB_ID"],
                                     "run_id": os.environ["QUEUE_RUN_ID"], "status": "MEASURED",
                                     "max_minutes": sys.argv[1],
                                     "env_max": os.environ.get("QUEUE_MAX_MINUTES")}))
        """)
        job = _job(jid, f"{cmd} {{max_minutes}}", timeout_s=timeout_s, launch_margin_min=margin)
        if stop is not None:
            job["stop_by_box_hour"] = stop
        created = "2026-12-23T00:00:00Z"
        base = qr._parse_utc(created)
        q = _queue(tmp_path, [job])
        runner = _runner(tmp_path, q, work_dir=tmp_path / jid, box_created=created,
                         clock=lambda b=base, h=created_at: b + h * 3600,
                         min_launch_training_s=0.01, min_launch_other_s=0.01)
        assert runner.run() == 0
        doc = json.loads((runner.results_dir / f"{jid}.json").read_text(encoding="utf-8"))
        assert doc["status"] == "MEASURED"
        assert float(doc["max_minutes"]) == pytest.approx(expected, abs=0.01), jid
        assert doc["env_max"] == doc["max_minutes"], jid


def test_timeout_not_retried_and_total_budget_shared(tmp_path):
    slow = _script(tmp_path / "slow.py", "import time; time.sleep(30)\n")
    q = _queue(tmp_path, [_job("S", slow, timeout_s=0.25, retries=3)])
    runner = _runner(tmp_path, q)
    t0 = time.monotonic()
    assert runner.run() == 0
    assert time.monotonic() - t0 < 5
    assert runner.state["S"]["state"] == "failed"
    assert runner.state["S"]["attempts"] == 1
    assert runner.state["S"]["reason"].startswith("timeout_")

    crash = _script(tmp_path / "crash_slow.py", """
        import sys, time
        time.sleep(0.12)
        print("Segmentation fault", flush=True)
        sys.exit(139)
    """)
    q2 = _queue(tmp_path / "q2", [_job("C", crash, timeout_s=0.3, retries=3)]) if False else None
    (tmp_path / "q2dir").mkdir(exist_ok=True)
    p2 = tmp_path / "q2dir" / "queue.yaml"
    p2.write_text(yaml.safe_dump({"queue": "test2", "version": 1, "jobs": [
        _job("C", crash, timeout_s=0.3, retries=3)]}), encoding="utf-8")
    work2 = tmp_path / "work2"
    runner2 = _runner(tmp_path, p2, work_dir=work2)
    t0 = time.monotonic()
    assert runner2.run() == 0
    assert time.monotonic() - t0 < 5
    assert runner2.state["C"]["state"] == "failed"
    assert runner2.state["C"]["attempts"] <= 3
    assert runner2.state["C"]["elapsed_s"] >= 0.24


def test_training_job_not_started_under_min_launch_budget(tmp_path):
    ok = _ok_job_cmd(tmp_path, "ok")
    q = _queue(tmp_path, [_job("T", ok, timeout_s=500, launch_margin_min=12)])
    runner = _runner(tmp_path, q, min_launch_training_s=600.0, min_launch_other_s=300.0)
    assert runner.run() == 0
    assert runner.state["T"]["state"] == "skipped"
    assert "timeout_budget_left" in runner.state["T"]["reason"]


def test_preflight_blocked_cleans_once_at_10min_and_fails_at_20min(tmp_path):
    ok = _ok_job_cmd(tmp_path, "ok")
    q = _queue(tmp_path, [_job("H", ok, gpu_mem_gb=1, timeout_s=3600)])
    missing_cache = tmp_path / "no_shader_cache"
    clock = [0.0]

    def sleep(dt: float) -> None:
        clock[0] += 300.0

    runner = _runner(tmp_path, q, shader_cache_dir=missing_cache, clock=lambda: clock[0],
                     sleep=sleep, min_launch_training_s=0.0, min_launch_other_s=0.0)
    assert runner.run() == 0
    st = runner.state["H"]
    assert st["state"] == "failed"
    assert st["reason"] == "preflight_blocked_20min"
    log = (runner.logs_dir / "queue.log").read_text(encoding="utf-8")
    assert "preflight blocked job=H (" in log
    assert "for 10 min; cleaning leftovers" in log


def test_preflight_cleanup_at_10min_unblocks_leftover_container(tmp_path):
    ok = _ok_job_cmd(tmp_path, "ok")
    q = _queue(tmp_path, [_job("H", ok, gpu_mem_gb=1, timeout_s=3600)])
    tmp_path.joinpath("containers.txt").write_text("cerberus_q_leftover\n", encoding="utf-8")
    clock = [0.0]

    def sleep(dt: float) -> None:
        clock[0] += 300.0

    runner = _runner(tmp_path, q, clock=lambda: clock[0], sleep=sleep,
                     min_launch_training_s=0.0, min_launch_other_s=0.0)
    # Job-end/final sync and preflight sleep must not block; run ends when job done.
    assert runner.run() == 0
    assert runner.state["H"]["state"] == "done"
    assert "rm -f cerberus_q_leftover" in runner._test_fakes["docker_log"].read_text(encoding="utf-8")


def test_queue_done_message_and_immediate_end_when_nothing_left(tmp_path):
    ok = _ok_job_cmd(tmp_path, "ok")
    q = _queue(tmp_path, [
        _job("A", ok),
        _job("B", ok, needs_finished=["A"], when="results/A.json:flag == true"),
        _job("C", ok, needs_finished=["B"]),
    ])
    runner = _runner(tmp_path, q)
    t0 = time.monotonic()
    assert runner.run() == 0
    assert time.monotonic() - t0 < 5
    assert runner.state["B"]["state"] == "skipped"
    assert runner.state["C"]["state"] == "skipped"
    done = json.loads((runner.work_dir / "QUEUE_DONE").read_text(encoding="utf-8"))
    assert done["message"] == "DELETE THE BOX NOW, it costs 1.09 USD per hour"
    assert "DELETE THE BOX NOW" in (runner.logs_dir / "queue.log").read_text(encoding="utf-8")


def test_crash_retry_resumes_own_checkpoint_with_remaining_minutes(tmp_path):
    ckpt = tmp_path / "own_checkpoint.pt"
    cmd = _script(tmp_path / "train_fake.py", f"""
        import json, os, sys
        from pathlib import Path
        attempt = int(os.environ["QUEUE_ATTEMPT"])
        ckpt = Path({str(ckpt)!r})
        if attempt == 1:
            ckpt.write_text("saved")
            print("Segmentation fault", flush=True)
            sys.exit(137)
        p = Path(os.environ["QUEUE_RESULT_FILE"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({{"job": os.environ["QUEUE_JOB_ID"],
                                  "run_id": os.environ["QUEUE_RUN_ID"], "status": "MEASURED",
                                  "resumed": ckpt.is_file(), "max_minutes": sys.argv[1]}}))
    """)
    q = _queue(tmp_path, [_job("J4", f"{cmd} {{max_minutes}}", timeout_s=3960, retries=3,
                              launch_margin_min=9)])
    created = "2026-12-23T00:00:00Z"
    base = qr._parse_utc(created)
    runner = _runner(tmp_path, q, box_created=created, clock=lambda: base + 3600,
                     min_launch_training_s=0.01, min_launch_other_s=0.01)
    assert runner.run() == 0
    doc = json.loads((runner.results_dir / "J4.json").read_text(encoding="utf-8"))
    assert doc["resumed"] is True
    assert runner.state["J4"]["attempts"] == 2 and runner.state["J4"]["retries"] == 1
    assert float(doc["max_minutes"]) <= 57.0


# ---- QUEUE_DONE is always written/uploaded and R2 calls stay bounded -------------------
def test_queue_done_upload_retries_with_short_waits(tmp_path):
    q = _queue(tmp_path, [_job("A", _ok_job_cmd(tmp_path, "a"))])
    sleeps: list[float] = []
    runner = _runner(tmp_path, q, done_upload_retries=3, done_upload_retry_wait_s=2.0,
                     sleep=sleeps.append)
    attempts: list[tuple[str, float | None]] = []

    def flaky(local, remote, check=False, timeout_s=None):
        attempts.append((remote, timeout_s))
        if remote.endswith("QUEUE_DONE") and sum(1 for r, _ in attempts if r.endswith("QUEUE_DONE")) < 3:
            raise RuntimeError("r2 stalled")
        return True

    runner._upload_dir = flaky
    assert runner.run() == 0
    done_uploads = [r for r, _ in attempts if r.endswith("QUEUE_DONE")]
    assert len(done_uploads) == 3
    assert [s for s in sleeps if s == 2.0] == [2.0, 2.0]
    assert (runner.work_dir / "QUEUE_DONE").is_file()
    assert runner._last_sync_ok is True


def test_queue_done_written_and_uploaded_on_interrupt(tmp_path):
    q = _queue(tmp_path, [_job("A", _ok_job_cmd(tmp_path, "a"))])
    runner = _runner(tmp_path, q, sleep=lambda *_a: None)
    uploads: list[str] = []
    runner._upload_dir = lambda local, remote, check=False, **k: (
        uploads.append(remote) or True)

    def interrupt(**_kwargs):
        raise KeyboardInterrupt()

    runner._sync_to_r2 = interrupt
    assert runner.run() == 130
    assert (runner.work_dir / "QUEUE_DONE").is_file()
    assert any(r.endswith("QUEUE_DONE") for r in uploads)


def test_queue_done_written_and_uploaded_on_unexpected_exception(tmp_path):
    q = _queue(tmp_path, [_job("A", _ok_job_cmd(tmp_path, "a"))])
    runner = _runner(tmp_path, q, sleep=lambda *_a: None)
    uploads: list[str] = []
    runner._upload_dir = lambda local, remote, check=False, **k: (
        uploads.append(remote) or True)

    def boom(**_kwargs):
        raise RuntimeError("unexpected boom")

    runner._sync_to_r2 = boom
    with pytest.raises(RuntimeError, match="unexpected boom"):
        runner.run()
    assert (runner.work_dir / "QUEUE_DONE").is_file()
    assert any(r.endswith("QUEUE_DONE") for r in uploads)


def test_r2_calls_clamped_before_stop_hour_and_done_uses_short_timeout(tmp_path):
    q = _queue(tmp_path, [_job("A", _ok_job_cmd(tmp_path, "a"))])
    runner = _runner(tmp_path, q, r2_timeout_s=600.0, r2_done_timeout_s=60.0)
    now = [1000.0]
    runner.clock = lambda: now[0]
    runner.box_start_epoch = now[0]
    runner.stop_all_box_hour = 1.0
    seen: list[tuple[str, float]] = []
    runner._upload_dir = lambda local, remote, check=False, timeout_s=None: (
        seen.append((remote, timeout_s)) or True)
    runner.results_dir.mkdir(parents=True, exist_ok=True)
    (runner.results_dir / "a.json").write_text("{}", encoding="utf-8")

    # 30 s before the stop hour: a 600 s call is cut to 30 s.
    now[0] = runner.box_start_epoch + 3600.0 - 30.0
    assert runner._sync_to_r2(full=True, force=True) is True
    assert seen and all(t is not None and 0.0 < t <= 30.0 for _, t in seen)

    # Past the stop hour the normal sync skips calls; QUEUE_DONE still uploads with its 60 s cap.
    seen.clear()
    now[0] = runner.box_start_epoch + 3600.0 + 5.0
    assert runner._sync_to_r2(full=True, force=True) is False
    assert seen == []
    runner._write_done()
    assert seen and seen[-1][0].endswith("QUEUE_DONE") and seen[-1][1] == pytest.approx(60.0)
