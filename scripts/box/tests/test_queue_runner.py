"""CPU tests for the box queue runner using mock jobs, fake nvidia-smi and fake ps."""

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
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box import queue_runner as qr

RUNNER = Path(__file__).resolve().parents[1] / "queue_runner.py"


def _script(path: Path, body: str) -> str:
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def _fake_bin(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(0o755)
    return path


def _fake_gpu(tmp_path: Path, used_mib: float = 1920.0, total_mib: float = 48000.0) -> Path:
    return _fake_bin(
        tmp_path / "fake-nvidia-smi",
        f'print(f"{{{used_mib!r}}}, {{{total_mib!r}}}")\n',
    )


def _fake_ps(tmp_path: Path, output: str = "") -> Path:
    return _fake_bin(tmp_path / "fake-ps", f"print({output!r}, end='')\n")


def _queue(tmp_path: Path, jobs: list[dict], sync: dict | None = None) -> Path:
    doc = {"queue": "test", "version": 1, "jobs": jobs}
    if sync is not None:
        doc["sync"] = sync
    path = tmp_path / "queue.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def _job(job_id: str, cmd: str, result: str | None = None, **extra) -> dict:
    job = {
        "id": job_id,
        "cmd": cmd,
        "needs": [],
        "when": None,
        "timeout_s": 10.0,
        "retries": 0,
        "max_parallel_group": None,
        "gpu_mem_gb": 0.0,
        "result": result or f"results/{job_id}.json",
        "on_fail": "continue",
    }
    job.update(extra)
    return job


def _runner(tmp_path: Path, queue_path: Path, *, used_mib: float = 0, total_mib: float = 48000.0,
            ps_output: str = "", **kwargs) -> qr.QueueRunner:
    cache = tmp_path / "shader"
    cache.mkdir(exist_ok=True)
    (cache / "shader.bin").write_text("x", encoding="utf-8")
    opts = {
        "work_dir": tmp_path / "work",
        "nvidia_smi": str(_fake_gpu(tmp_path, used_mib, total_mib)),
        "ps_bin": str(_fake_ps(tmp_path, ps_output)),
        "min_disk_free_gb": 0.0,
        "shader_cache_dir": cache,
        "status_interval_s": 0.01,
        "sync_interval_s": 3600.0,
        "box_start_epoch": time.time(),
    }
    opts.update(kwargs)
    runner = qr.QueueRunner(queue_path, **opts)
    runner._upload_dir = lambda local, remote: None
    return runner


def _result_script(tmp_path: Path, name: str = "ok_job.py", sleep_s: float = 0.0) -> str:
    return _script(
        tmp_path / name,
        f"""
        import json, sys, time
        from pathlib import Path
        out = Path(sys.argv[1])
        out.parent.mkdir(parents=True, exist_ok=True)
        time.sleep({sleep_s!r})
        out.write_text(json.dumps({{"ok": True}}), encoding="utf-8")
        """,
    )


def test_dependencies_and_true_false_when(tmp_path):
    order = tmp_path / "order.txt"
    a = _script(tmp_path / "a.py", f"""
        import json, sys
        from pathlib import Path
        Path({str(order)!r}).open("a").write("A\\n")
        p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({{"x": 1}}))
    """)
    b = _script(tmp_path / "b.py", f"""
        import json, sys
        from pathlib import Path
        Path({str(order)!r}).open("a").write("B\\n")
        p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({{"y": 2}}))
    """)
    trigger = {"no_fall": 0.96}
    low = {"no_fall": 0.50}
    work = tmp_path / "work"
    (work / "results").mkdir(parents=True)
    (work / "results" / "true.json").write_text(json.dumps(trigger))
    (work / "results" / "false.json").write_text(json.dumps(low))
    queue = _queue(tmp_path, [
        _job("A", f"{a} {{result}}"),
        _job("B", f"{b} {{result}}", needs=["A"]),
        _job("W_true", f"{a} {{result}}", when="results/true.json:no_fall >= 0.95"),
        _job("W_false", f"{a} {{result}}", when="results/false.json:no_fall >= 0.95"),
    ])
    runner = _runner(tmp_path, queue, work_dir=work)
    assert runner.run() == 0
    lines = order.read_text().splitlines()
    assert lines.index("A") < lines.index("B")
    state = runner.status()
    assert state["jobs"]["A"]["state"] == "done"
    assert state["jobs"]["B"]["state"] == "done"
    assert state["jobs"]["W_true"]["state"] == "done"
    assert state["jobs"]["W_false"]["state"] == "skipped"
    assert state["jobs"]["W_false"]["reason"] == "when_false"
    assert (work / "QUEUE_DONE").is_file()


def test_retry_on_fake_kit_crash_exit_code_and_signature(tmp_path):
    state_file = tmp_path / "state"
    crash_exit = _script(tmp_path / "crash_exit.py", f"""
        import json, sys
        from pathlib import Path
        p = Path({str(state_file)!r})
        n = int(p.read_text()) if p.exists() else 0
        n += 1; p.write_text(str(n))
        if n < 3:
            print("boom", flush=True)
            sys.exit(139)
        Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[1]).write_text(json.dumps({{"attempts": n}}))
    """)
    sig_state = tmp_path / "sig_state"
    crash_sig = _script(tmp_path / "crash_sig.py", f"""
        import json, sys
        from pathlib import Path
        p = Path({str(sig_state)!r})
        n = int(p.read_text()) if p.exists() else 0
        n += 1; p.write_text(str(n))
        if n < 2:
            print("libcarb.tasking make_fcontext failure", flush=True)
            sys.exit(1)
        Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[1]).write_text(json.dumps({{"attempts": n}}))
    """)
    queue = _queue(tmp_path, [
        _job("crash_exit", f"{crash_exit} {{result}}", retries=3),
        _job("crash_sig", f"{crash_sig} {{result}}", retries=3),
    ])
    runner = _runner(tmp_path, queue)
    assert runner.run() == 0
    st = runner.status()["jobs"]
    assert st["crash_exit"]["state"] == "done"
    assert st["crash_exit"]["attempts"] == 3 and st["crash_exit"]["retries"] == 2
    assert st["crash_sig"]["state"] == "done"
    assert st["crash_sig"]["attempts"] == 2 and st["crash_sig"]["retries"] == 1


def test_timeout_kills_and_fails(tmp_path):
    slow = _script(tmp_path / "slow.py", """
        import time
        time.sleep(30)
    """)
    queue = _queue(tmp_path, [_job("slow", slow, timeout_s=0.3)])
    runner = _runner(tmp_path, queue)
    t0 = time.time()
    assert runner.run() == 0
    assert time.time() - t0 < 5.0
    st = runner.status()["jobs"]["slow"]
    assert st["state"] == "failed"
    assert st["reason"].startswith("timeout_")


def test_parallel_limit_three_heavy_and_gpu_memory_gate(tmp_path):
    starts = tmp_path / "starts.txt"
    heavy = _script(tmp_path / "heavy.py", f"""
        import json, sys, time
        from pathlib import Path
        p = Path({str(starts)!r})
        with p.open("a") as fh:
            fh.write("start " + sys.argv[2] + "\\n")
        time.sleep(0.4)
        with p.open("a") as fh:
            fh.write("end " + sys.argv[2] + "\\n")
        Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[1]).write_text(json.dumps({{"id": sys.argv[2]}}))
    """)
    jobs = [
        _job(f"H{i}", f"{heavy} {{result}} H{i}", gpu_mem_gb=2.0, smoke_cmd="true")
        for i in range(4)
    ]
    queue = _queue(tmp_path, jobs)
    runner = _runner(tmp_path, queue, used_mib=1920.0)
    assert runner.run(max_seconds=30) == 0
    assert all(runner.status()["jobs"][f"H{i}"]["state"] == "done" for i in range(4))
    active = max_active = 0
    for line in starts.read_text().splitlines():
        active += 1 if line.startswith("start") else -1
        max_active = max(max_active, active)
    assert max_active == 3

    busy_runner = _runner(tmp_path, queue, work_dir=tmp_path / "busy", used_mib=34000.0)
    job = busy_runner.spec.jobs[0]
    assert busy_runner._gpu_allows(job) is False
    from scripts.box import queue_runner as qr_mod
    assert qr_mod.GPU_USED_FRACTION_MAX == 0.60

    # Preflight refuses a Kit launch when the GPU is not idle (< 5%) even though < 60%.
    pre_runner = _runner(tmp_path, queue, work_dir=tmp_path / "pf", used_mib=4800.0)
    can, reason = pre_runner._can_launch(pre_runner.spec.jobs[0])
    assert can is False and reason == "preflight:blocked"
    clean_runner = _runner(tmp_path, queue, work_dir=tmp_path / "clean", used_mib=1920.0)
    can, reason = clean_runner._can_launch(clean_runner.spec.jobs[0])
    assert can is True, reason


def test_preflight_checks_and_group_exclusion(tmp_path):
    ok_job = _job("H", "true", gpu_mem_gb=1.0, smoke_cmd="true")
    queue = _queue(tmp_path, [ok_job])
    cache = tmp_path / "shader"
    cache.mkdir(); (cache / "x").write_text("x")
    ps_stale = _fake_ps(tmp_path, "  123 1 /usr/bin/isaaclab.sh -p foo\n")
    gpu = _fake_gpu(tmp_path, 1920.0)
    result = qr.preflight_kit(
        nvidia_smi=str(gpu), ps_bin=str(ps_stale), disk_path=tmp_path, min_disk_free_gb=0.0,
        shader_cache_dir=cache, fresh_gpu=True, has_smoke=True,
    )
    assert not result["ok"] and not result["checks"]["no_stale_kit"]["ok"]
    no_cache = tmp_path / "missing_cache"
    result2 = qr.preflight_kit(
        nvidia_smi=str(gpu), ps_bin=str(_fake_ps(tmp_path)), disk_path=tmp_path,
        min_disk_free_gb=0.0, shader_cache_dir=no_cache, fresh_gpu=True, has_smoke=False,
    )
    assert not result2["ok"]
    assert not result2["checks"]["shader_cache"]["ok"]
    assert not result2["checks"]["smoke_run"]["ok"] and result2["checks"]["smoke_run"]["permanent"]

    runner = _runner(tmp_path, queue)
    first = runner.spec.jobs[0]
    second = qr.Job(**{**first.__dict__, "id": "H2", "max_parallel_group": "lane"})
    first.max_parallel_group = "lane"
    runner.running["H"] = qr.RunningJob(first, subprocess.Popen(["sleep", "0.1"]), tmp_path / "l",
                                        time.time(), 1, None)
    assert runner._group_allows(first) is False
    runner.running.pop("H")
    assert runner._group_allows(second) is True


def test_status_schema_and_box_hours_optional_vs_required(tmp_path):
    ok = _result_script(tmp_path)
    queue = _queue(tmp_path, [
        _job("req", f"{ok} {{result}}"),
        _job("opt", f"{ok} {{result}}", optional=True),
    ])
    runner = _runner(tmp_path, queue, box_start_epoch=time.time() - 8.2 * 3600)
    assert runner.run() == 0
    status = runner.status()
    assert status["schema"] == qr.STATUS_SCHEMA
    for key in ("updated_at", "box_hours", "gpu", "disk_free_gb", "jobs", "box_start_epoch"):
        assert key in status
    assert status["jobs"]["req"]["state"] == "done"
    assert status["jobs"]["opt"]["state"] == "skipped"
    assert "box_hours_limit" in status["jobs"]["opt"]["reason"]
    for key in ("state", "start", "end", "retries", "attempts", "exit_code", "reason", "result"):
        assert key in status["jobs"]["req"]
    assert status["jobs"]["req"]["start"] and status["jobs"]["req"]["end"]
    assert status["gpu"]["ok"] is True and status["disk_free_gb"] is not None

    late_runner = _runner(tmp_path, _queue(tmp_path, [_job("req2", f"{ok} {{result}}")]),
                          work_dir=tmp_path / "late", box_start_epoch=time.time() - 10.6 * 3600)
    assert late_runner.run() == 0
    assert late_runner.status()["jobs"]["req2"]["state"] == "skipped"


def test_resume_after_kill_does_not_rerun_done_job(tmp_path):
    counts = tmp_path / "counts"
    counts.mkdir()
    first = _script(tmp_path / "first.py", f"""
        import json, sys
        from pathlib import Path
        p = Path({str(counts)!r}) / "first"
        n = int(p.read_text()) if p.exists() else 0
        p.write_text(str(n + 1))
        out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({{"n": n + 1}}))
    """)
    second = _script(tmp_path / "second.py", f"""
        import json, sys, time
        from pathlib import Path
        p = Path({str(counts)!r}) / "second"
        n = int(p.read_text()) if p.exists() else 0
        p.write_text(str(n + 1))
        time.sleep(1.0)
        out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({{"n": n + 1}}))
    """)
    work = tmp_path / "work"
    queue = _queue(tmp_path, [
        _job("one", f"{first} {{result}}"),
        _job("two", f"{second} {{result}}", needs=["one"]),
    ])
    gpu = _fake_gpu(tmp_path)
    ps = _fake_ps(tmp_path)
    cache = tmp_path / "shader"; cache.mkdir(); (cache / "x").write_text("x")
    base_args = [
        sys.executable, str(RUNNER), "--queue", str(queue), "--work-dir", str(work),
        "--nvidia-smi", str(gpu), "--ps-bin", str(ps), "--min-disk-free-gb", "0",
        "--shader-cache-dir", str(cache), "--status-interval-s", "0.01",
        "--sync-interval-s", "999999", "--box-start-epoch", str(time.time()),
    ]
    proc = subprocess.Popen(base_args, cwd=str(_REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    status_path = work / "queue_status.json"
    deadline = time.time() + 10
    while time.time() < deadline:
        if status_path.is_file():
            try:
                st = json.loads(status_path.read_text())
            except (OSError, ValueError):
                st = {}
            if st.get("jobs", {}).get("one", {}).get("state") == "done" and \
                    st.get("jobs", {}).get("two", {}).get("state") == "running":
                break
        time.sleep(0.05)
    else:
        raise AssertionError("runner never reached one=done/two=running")
    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    proc.wait(timeout=5)
    assert (counts / "first").read_text() == "1"
    time.sleep(1.3)
    proc2 = subprocess.run(base_args, cwd=str(_REPO), capture_output=True, text=True, timeout=20, check=False)
    assert proc2.returncode == 0, proc2.stderr
    assert (counts / "first").read_text() == "1"  # finished job was not rerun
    final = json.loads(status_path.read_text())
    assert final["jobs"]["one"]["state"] == "done"
    assert final["jobs"]["two"]["state"] == "done"
    assert (work / "QUEUE_DONE").is_file()


def test_no_secret_in_any_log_or_status(tmp_path):
    secret = "SECRETVALUEDOESTLEAK123"
    noisy = _script(tmp_path / "noisy.py", """
        import json, os, sys
        from pathlib import Path
        print("token=" + os.environ.get("R2_SECRET_ACCESS_KEY", "missing"), flush=True)
        print("account=" + os.environ.get("R2_ACCOUNT_ID", "missing"), file=sys.stderr, flush=True)
        out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"ok": True}))
    """)
    queue = _queue(tmp_path, [_job("noisy", f"{noisy} {{result}}")])
    old = dict(os.environ)
    os.environ.update({
        "R2_SECRET_ACCESS_KEY": secret, "R2_ACCOUNT_ID": "acct-secret-999",
        "R2_ACCESS_KEY_ID": "key-secret-888", "R2_BUCKET": "bucket-secret-777",
    })
    try:
        runner = _runner(tmp_path, queue)
        runner._upload_dir = lambda local, remote: None
        assert runner.run() == 0
    finally:
        os.environ.clear(); os.environ.update(old)
    checked = [runner.status_path, runner.work_dir / "QUEUE_DONE", runner.logs_dir / "queue.log"]
    checked += list(runner.logs_dir.glob("*"))
    for path in checked:
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            for needle in (secret, "acct-secret-999", "key-secret-888", "bucket-secret-777"):
                assert needle not in text, f"secret leaked in {path}"
    assert qr.redact(f"x {secret} y", [secret]) == "x <redacted> y"


def test_r2_sync_uses_mode600_helper_prefix_and_checkpoint_dirs(tmp_path):
    ok = _result_script(tmp_path)
    cp = tmp_path / "checkpoints"
    cp.mkdir(); (cp / "model.pt").write_text("w")
    queue = _queue(tmp_path, [_job("ok", f"{ok} {{result}}")],
                   sync={"r2_prefix": "s21/test/queue", "checkpoint_dirs": [str(cp)]})
    runner = _runner(tmp_path, queue, sync_interval_s=0.0)
    calls: list[tuple[Path, str]] = []
    runner._upload_dir = lambda local, remote: calls.append((Path(local), remote))
    assert runner.run() == 0
    remotes = {remote for _, remote in calls}
    assert "s21/test/queue/results" in remotes
    assert "s21/test/queue/logs" in remotes
    assert "s21/test/queue/checkpoints/checkpoints" in remotes
    assert all(local.exists() for local, _ in calls)
    assert not (runner.work_dir / ".env").exists()


def test_queue_schema_validation_and_dry_run(tmp_path):
    ok = _result_script(tmp_path)
    bad = _queue(tmp_path, [_job("a", ok, on_fail="explode")])
    with pytest.raises(qr.QueueError, match="on_fail"):
        qr.load_queue(bad)
    bad_when = _queue(tmp_path, [_job("a", ok, when="results/a.json > 1")])
    with pytest.raises(qr.QueueError, match="when"):
        qr.load_queue(bad_when)
    cycle = _queue(tmp_path, [
        _job("a", ok, needs=["b"]), _job("b", ok, needs=["a"]),
    ])
    with pytest.raises(qr.QueueError, match="cycle"):
        qr.load_queue(cycle)
    unknown = _queue(tmp_path, [{**_job("a", ok), "nope": 1}])
    with pytest.raises(qr.QueueError, match="unknown job fields"):
        qr.load_queue(unknown)
    missing = _queue(tmp_path, [_job("a", ok, needs=["ghost"])])
    with pytest.raises(qr.QueueError, match="unknown need"):
        qr.load_queue(missing)
    good = _queue(tmp_path, [_job("a", f"{ok} {{result}}")])
    proc = subprocess.run(
        [sys.executable, str(RUNNER), "--queue", str(good), "--work-dir", str(tmp_path / "w"), "--dry-run"],
        cwd=str(_REPO), capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0 and "a" in proc.stdout
    assert qr.evaluate_when("missing.json:x > 1", tmp_path) is False


def test_crash_signature_and_gpu_parse_helpers():
    assert "libcarb.tasking" in qr.QueueRunner._crash_signature(None, "libcarb.tasking boom")
    assert qr.parse_gpu_csv("12000, 49140\n")["used_fraction"] == pytest.approx(12000 / 49140)
    with pytest.raises(qr.QueueError):
        qr.parse_gpu_csv("garbage")


def test_on_fail_abort_lane_aborts_pending_jobs_in_lane(tmp_path):
    ok = _result_script(tmp_path)
    fail = _script(tmp_path / "fail.py", "import sys; sys.exit(2)\n")
    queue = _queue(tmp_path, [
        _job("bad", fail, max_parallel_group="lane", on_fail="abort_lane"),
        _job("later", f"{ok} {{result}}", max_parallel_group="lane"),
    ])
    runner = _runner(tmp_path, queue)
    assert runner.run() == 0
    st = runner.status()["jobs"]
    assert st["bad"]["state"] == "failed"
    assert st["later"]["state"] == "aborted"
    assert st["later"]["reason"] == "lane_aborted"
