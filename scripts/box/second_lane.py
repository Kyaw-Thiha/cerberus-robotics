#!/usr/bin/env python3
"""Detached S25 J3b second-lane helper: measure J3 speed alone/together, stop J3b on loss.

Started detached by the J3a training command. It never signals the J3 process or its container;
it only controls its own J3b child process group (SIGTERM 60 s then SIGKILL; pause via docker
pause via docker pause; pause failure stops the lane). Results go to <work>/results/second_lane.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

STATE_REL = "runs/J3a/second_lane_state.json"
RESULT_REL = "results/second_lane.json"
SECOND_LANE_PREFIX = "cerberus_lane2_"
DEFAULT_LANE_PREFIX = "cerberus_lane2_j3b"
GPU_SAMPLE_INTERVAL_S = 5.0
LANE_CACHE_SUFFIX = "-lane2"
# J3h and the helper may both pause or resume the lane; the second request is not a failure.
_ALREADY_DONE = {"pause": "already paused", "unpause": "is not paused"}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def state_path(work: Path) -> Path:
    return work / STATE_REL


def result_path(work: Path) -> Path:
    return work / RESULT_REL


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    stat = Path(f"/proc/{int(pid)}/stat")
    if stat.is_file():
        try:
            fields = stat.read_text(encoding="utf-8").rsplit(")", 1)[-1].split()
            if fields and fields[0] == "Z":
                return False
        except OSError:
            pass
    try:
        os.kill(int(pid), 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def _signal_group(pid: int | None, sig: int) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.killpg(int(pid), sig)
        return True
    except (OSError, ProcessLookupError):
        try:
            os.kill(int(pid), sig)
            return True
        except (OSError, ProcessLookupError):
            return False


def _docker_bin() -> str:
    return os.environ.get("DOCKER_BIN", "docker")


def _docker_run(args: list[str], *, timeout: float = 90.0,
                docker_bin: str | None = None) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run([docker_bin or _docker_bin(), *args], capture_output=True,
                              text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def list_lane_containers(prefix: str = SECOND_LANE_PREFIX, *,
                         docker_bin: str | None = None) -> list[str]:
    """Live containers whose names start with the second-lane prefix (docker ps)."""
    proc = _docker_run(["ps", "--format", "{{.Names}}"], docker_bin=docker_bin)
    if proc is None or proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines()
            if line.strip().startswith(prefix)]


def _docker_action(action: str, names: list[str], *,
                   docker_bin: str | None = None,
                   timeout: float = 90.0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in names:
        proc = _docker_run([action, name], timeout=timeout, docker_bin=docker_bin)
        stderr = "" if proc is None else (proc.stderr or "").strip()
        already = action in _ALREADY_DONE and _ALREADY_DONE[action] in stderr.lower()
        out.append({"name": name, "action": action,
                    "rc": None if proc is None else proc.returncode,
                    "ok": bool(proc is not None and (proc.returncode == 0 or already)),
                    "stderr": stderr[:200]})
    return out


def docker_pause_names(names: list[str], *, docker_bin: str | None = None) -> bool:
    results = _docker_action("pause", names, docker_bin=docker_bin, timeout=30.0)
    return bool(results) and all(item["ok"] for item in results)


def docker_unpause_names(names: list[str], *, docker_bin: str | None = None) -> bool:
    results = _docker_action("unpause", names, docker_bin=docker_bin, timeout=30.0)
    return bool(results) and all(item["ok"] for item in results)


def stop_lane(pid: int | None, *, lane_prefix: str = DEFAULT_LANE_PREFIX,
              grace_s: float = 60.0,
              sleep: Callable[[float], None] = time.sleep,
              docker_bin: str | None = None) -> dict[str, Any]:
    """Stop the lane without leaving its GPU container: SIGTERM client, docker stop -t 60,
    docker kill, then check docker ps for any leftover second-lane container."""
    prefix = lane_prefix or DEFAULT_LANE_PREFIX
    client_sigterm = _signal_group(pid, signal.SIGTERM) if pid else False
    before = list_lane_containers(prefix, docker_bin=docker_bin)
    stop_results: list[dict[str, Any]] = []
    for name in before:
        proc = _docker_run(["stop", "-t", str(int(round(grace_s))), name],
                           timeout=max(30.0, float(grace_s) + 30.0), docker_bin=docker_bin)
        stop_results.append({"name": name, "action": "stop",
                             "rc": None if proc is None else proc.returncode,
                             "ok": bool(proc is not None and proc.returncode == 0)})
    remaining = list_lane_containers(SECOND_LANE_PREFIX, docker_bin=docker_bin)
    kill_results = _docker_action("kill", remaining, docker_bin=docker_bin, timeout=30.0)
    if pid:
        deadline = time.monotonic() + min(max(1.0, float(grace_s)), 5.0)
        while time.monotonic() < deadline and _pid_alive(pid):
            sleep(0.05)
        if _pid_alive(pid):
            _signal_group(pid, signal.SIGKILL)
            sleep(0.05)
    left = list_lane_containers(SECOND_LANE_PREFIX, docker_bin=docker_bin)
    ps_cmd = "docker ps --format {{.Names}}"
    return {
        "checked": True,
        "prefix": prefix,
        "client_pid": pid,
        "client_sigterm": client_sigterm,
        "containers_before": before,
        "docker_stop": stop_results,
        "docker_kill": kill_results,
        "docker_ps_command": ps_cmd,
        "left": left,
        "clean": not left,
        "stopped": not left,
    }


def stop_pid(pid: int | None, grace_s: float = 60.0, *,
             sleep: Callable[[float], None] = time.sleep,
             lane_prefix: str = DEFAULT_LANE_PREFIX,
             docker_bin: str | None = None) -> bool:
    return bool(stop_lane(pid, lane_prefix=lane_prefix, grace_s=grace_s,
                          sleep=sleep, docker_bin=docker_bin)["clean"])


def _update_state(work: Path, **updates: Any) -> dict[str, Any]:
    path = state_path(work)
    doc = _read_json(path) or {}
    doc.update(updates)
    doc["updated_at"] = time.time()
    _write_json(path, doc)
    return doc


def _record_cleanup(work: Path, info: dict[str, Any]) -> None:
    path = result_path(work)
    doc = _read_json(path) or {"schema": 1, "job": "second_lane", "deferred": False}
    progress = j3b_progress(work)
    doc["cleanup"] = info
    doc["j3b_updates"] = progress["updates"]
    doc["j3b_minutes_trained"] = progress["minutes_trained"]
    reason = doc.get("reason") or "stopped_by_control"
    doc["reason"] = reason
    doc["stop_reason"] = doc.get("stop_reason") or reason
    j3b = dict(doc.get("j3b") or {})
    j3b.update({"updates": progress["updates"],
                "minutes_trained": progress["minutes_trained"],
                "stop_reason": j3b.get("stop_reason") or doc["stop_reason"]})
    doc["j3b"] = j3b
    doc["updated_at"] = time.time()
    _write_json(path, doc)


def stop_helper(pid: Any) -> bool:
    """Stop an earlier helper process. True when one was still running."""
    if not isinstance(pid, int) or not _pid_alive(pid):
        return False
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.is_file() or b"second_lane.py" not in cmdline.read_bytes():
        return False
    return _signal_group(pid, signal.SIGKILL)


def pause_running(work: Path, *, docker_bin: str | None = None) -> dict[str, Any]:
    """Pause the live J3b container by prefix; if docker pause fails, stop the lane."""
    st = _read_json(state_path(work)) or {}
    prefix = str(st.get("lane_prefix") or DEFAULT_LANE_PREFIX)
    containers = list_lane_containers(prefix, docker_bin=docker_bin)
    if not containers:
        cleanup = stop_running(work, docker_bin=docker_bin)
        return {"paused": False, "reason": "no live lane container; stopped lane",
                "cleanup": cleanup}
    ok = docker_pause_names(containers, docker_bin=docker_bin)
    if ok:
        _update_state(work, paused=True, pause_method="docker_pause",
                      lane_containers=containers)
        return {"paused": True, "method": "docker_pause", "containers": containers}
    cleanup = stop_running(work, docker_bin=docker_bin)
    return {"paused": False, "reason": "docker pause failed; stopped lane",
            "containers": containers, "cleanup": cleanup}


def resume_running(work: Path, *, docker_bin: str | None = None) -> dict[str, Any]:
    st = _read_json(state_path(work)) or {}
    prefix = str(st.get("lane_prefix") or DEFAULT_LANE_PREFIX)
    containers = list_lane_containers(prefix, docker_bin=docker_bin)
    if not containers:
        return {"resumed": False, "reason": "no live lane container"}
    ok = docker_unpause_names(containers, docker_bin=docker_bin)
    if ok:
        _update_state(work, paused=False, resume_method="docker_unpause")
        return {"resumed": True, "method": "docker_unpause", "containers": containers}
    cleanup = stop_running(work, docker_bin=docker_bin)
    return {"resumed": False, "reason": "docker unpause failed; stopped lane",
            "cleanup": cleanup}


def stop_running(work: Path, *, grace_s: float = 60.0,
                 docker_bin: str | None = None,
                 lane_prefix: str | None = None) -> dict[str, Any]:
    """Stop all leftover J3b containers (used by J3c/J4 if the helper died); J3 is never touched."""
    st = _read_json(state_path(work)) or {}
    pid = st.get("j3b_pid")
    prefix = lane_prefix or str(st.get("lane_prefix") or DEFAULT_LANE_PREFIX)
    info = stop_lane(int(pid) if pid else None, lane_prefix=prefix,
                     grace_s=grace_s, docker_bin=docker_bin)
    _update_state(work, stopped=True, paused=False, j3b_pid=None,
                  j3b_stopped=info["clean"])
    _record_cleanup(work, info)
    return info


def _metric_rows(path: Path) -> list[tuple[float, float]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows: list[tuple[float, float]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        upd = rec.get("update")
        wall = rec.get("wall_time_s")
        if isinstance(upd, bool) or isinstance(wall, bool):
            continue
        try:
            u, w = float(upd), float(wall)
        except (TypeError, ValueError):
            continue
        if math.isfinite(u) and math.isfinite(w):
            rows.append((u, w))
    return rows


def _snapshot(path: Path) -> tuple[float, float, int] | None:
    rows = _metric_rows(path)
    if not rows:
        return None
    return rows[-1][0], rows[-1][1], len(rows)


def _speed_between(start: tuple[float, float, int] | None,
                    end: tuple[float, float, int] | None) -> float | None:
    if start is None or end is None:
        return None
    du = end[0] - start[0]
    dw = end[1] - start[1]
    if du <= 0 or dw <= 0:
        return None
    return du / dw * 3600.0


def gpu_stats() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False, "error": proc.stderr.strip()[:200] or "nvidia-smi failed"}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    out: dict[str, Any] = {"available": True, "raw": proc.stdout.strip().splitlines()[0]}
    for key, idx in (("utilization_gpu_pct", 0), ("memory_used_mb", 1), ("memory_total_mb", 2)):
        try:
            out[key] = float(parts[idx])
        except (IndexError, ValueError):
            out[key] = None
    return out


def j3b_progress(work: Path, metrics_path: Path | None = None, *,
                 started_mono: float | None = None,
                 now_mono: float | None = None) -> dict[str, Any]:
    """Updates and minutes trained by J3b from its metrics and checkpoint names."""
    path = metrics_path or (work / "runs" / "J3b" / "train" / "metrics.jsonl")
    rows = _metric_rows(path)
    updates: float | None = None
    minutes: float | None = None
    if len(rows) >= 2:
        du = rows[-1][0] - rows[0][0]
        dw = rows[-1][1] - rows[0][1]
        updates = float(du) if du >= 0 else None
        minutes = float(dw) / 60.0 if dw > 0 else None
    elif rows:
        updates = float(rows[-1][0])
    if updates is None:
        run_dir = work / "runs" / "J3b" / "train"
        numbers: list[int] = []
        if run_dir.is_dir():
            for p in run_dir.glob("model_*.pt"):
                m = re.match(r"model_(\d+)\.pt$", p.name)
                if m and p.is_file():
                    numbers.append(int(m.group(1)))
        if numbers:
            updates = float(max(numbers))
    if minutes is None and started_mono is not None:
        now = time.monotonic() if now_mono is None else now_mono
        minutes = max(0.0, (float(now) - float(started_mono)) / 60.0)
    return {"updates": updates, "minutes_trained": minutes}


def _aggregate_gpu(samples: list[dict[str, Any]], interval_s: float) -> dict[str, Any]:
    valid = [
        s for s in samples
        if isinstance(s, dict) and s.get("available")
        and isinstance(s.get("utilization_gpu_pct"), (int, float))
        and isinstance(s.get("memory_used_mb"), (int, float))
    ]
    if not valid:
        return {"available": False, "n_samples": len(samples),
                "sampling_interval_s": interval_s, "samples": samples}
    utils = [float(s["utilization_gpu_pct"]) for s in valid]
    mems = [float(s["memory_used_mb"]) for s in valid]
    totals = [float(s.get("memory_total_mb") or 0.0) for s in valid if s.get("memory_total_mb")]
    avg_util = sum(utils) / len(utils)
    peak_mem = max(mems)
    return {
        "available": True,
        "n_samples": len(valid),
        "sampling_interval_s": interval_s,
        "avg_utilization_gpu_pct": avg_util,
        "peak_utilization_gpu_pct": max(utils),
        "avg_memory_used_mb": sum(mems) / len(mems),
        "peak_memory_used_mb": peak_mem,
        "memory_total_mb": max(totals) if totals else None,
        "utilization_gpu_pct": avg_util,   # compact aliases
        "memory_used_mb": peak_mem,
        "samples": samples,
    }


def _phase_speed_from_rows(rows: list[tuple[float, float]], start_wall: float,
                           end_wall: float) -> dict[str, Any]:
    """Updates/h over consecutive metrics rows in the phase, excluding long pause gaps."""
    selected = [r for r in rows if start_wall - 1e-9 <= r[1] <= end_wall + 1e-9]
    intervals: list[tuple[float, float]] = []
    for (u0, w0), (u1, w1) in zip(selected, selected[1:]):
        du, dw = u1 - u0, w1 - w0
        if du > 0 and dw > 0:
            intervals.append((du, dw))
    raw = None
    if intervals:
        du_sum = sum(i[0] for i in intervals)
        dw_sum = sum(i[1] for i in intervals)
        raw = du_sum / dw_sum * 3600.0 if dw_sum > 0 else None
    if len(intervals) >= 3:
        durations = sorted(i[1] for i in intervals)
        median_dt = durations[len(durations) // 2]
        threshold = median_dt * 2.5
        kept = [i for i in intervals if i[1] <= threshold + 1e-12]
        excluded = [i for i in intervals if i[1] > threshold + 1e-12]
    else:
        median_dt = None
        kept = intervals
        excluded = []
    if kept:
        du_k = sum(i[0] for i in kept)
        dw_k = sum(i[1] for i in kept)
        speed = du_k / dw_k * 3600.0 if dw_k > 0 else None
    else:
        speed = raw
    return {
        "speed": speed,
        "raw_updates_per_hour": raw,
        "intervals": len(intervals),
        "kept_intervals": len(kept),
        "excluded_pause_intervals": len(excluded),
        "excluded_pause_wall_s": sum(i[1] for i in excluded),
        "median_interval_s": median_dt,
        "pause_gap_factor": 2.5,
        "method": ("successive metrics rows in phase; gaps >2.5x median interval excluded "
                   "(quick tests/checkpoint pauses); checkpoint saves below that stay included"),
    }


class SecondLaneRunner:
    """State machine: 10 min alone, start J3b, wait ready, 10 min both, then monitor."""

    def __init__(self, work: Path, data: Path, *, j3b_cmd: str | list[str],
                 phase_s: float = 600.0, poll_s: float = 5.0,
                 startup_timeout_s: float = 900.0, j3b_start_timeout_s: float = 900.0,
                 stop_grace_s: float = 60.0, loss_limit: float = 0.20,
                 max_j3b_tries: int = 3, j3a_job: str = "J3a", j3h_job: str = "J3h",
                 j3c_job: str = "J3c", j4_job: str = "J4",
                 metrics_path: Path | None = None, j3b_metrics_path: Path | None = None,
                 j3b_result_path: Path | None = None, j3b_container: str = "",
                 gpu_interval_s: float = GPU_SAMPLE_INTERVAL_S,
                 sleep: Callable[[float], None] = time.sleep,
                 now: Callable[[], float] = time.monotonic,
                 gpu_fn: Callable[[], dict[str, Any]] = gpu_stats,
                 pause_fn: Callable[[list[str]], bool] | None = None,
                 resume_fn: Callable[[list[str]], bool] | None = None,
                 log: Callable[[str], None] | None = None) -> None:
        self.work = work
        self.data = data
        self.argv = shlex.split(j3b_cmd) if isinstance(j3b_cmd, str) else list(j3b_cmd)
        self.phase_s = float(phase_s)
        self.poll_s = max(0.01, float(poll_s))
        self.startup_timeout_s = float(startup_timeout_s)
        self.j3b_start_timeout_s = float(j3b_start_timeout_s)
        self.stop_grace_s = float(stop_grace_s)
        self.loss_limit = float(loss_limit)
        self.max_tries = int(max_j3b_tries)
        self.j3a_job = j3a_job
        self.j3h_job = j3h_job
        self.j3c_job = j3c_job
        self.j4_job = j4_job
        self.metrics_path = metrics_path or (work / "runs" / j3a_job / "train" / "metrics.jsonl")
        self.j3b_metrics = j3b_metrics_path or (work / "runs" / "J3b" / "train" / "metrics.jsonl")
        self.j3b_result = j3b_result_path or (work / "results" / "J3b.json")
        raw_prefix = str(j3b_container or DEFAULT_LANE_PREFIX)
        if raw_prefix.startswith(SECOND_LANE_PREFIX) and raw_prefix.rsplit("_", 1)[-1].isdigit():
            raw_prefix = raw_prefix.rsplit("_", 1)[0]
        self.lane_prefix = raw_prefix
        self.gpu_interval_s = max(0.001, float(gpu_interval_s))
        self.sleep = sleep
        self.now = now
        self.gpu_fn = gpu_fn
        self.pause_fn = pause_fn or docker_pause_names
        self.resume_fn = resume_fn or docker_unpause_names
        self.log = log or (lambda msg: print(f"[second_lane] {msg}", flush=True))
        self.started_at = self.now()
        self.proc: subprocess.Popen[Any] | None = None
        self.pid: int | None = None
        self.tries = 0
        self.paused = False
        self.initial_attempts = self._job_attempts(j3a_job)
        self.j3b_log = work / "logs" / "J3b_second_lane.log"
        self.cleanup_check: dict[str, Any] | None = None
        self.j3b_started_mono: float | None = None
        self.stop_reason: str | None = None
        self.result = self._base_result()

    def _base_result(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "job": "second_lane",
            "status": "pending",
            "deferred": False,
            "reason": None,
            "phase_s": self.phase_s,
            "gpu_sampling_interval_s": self.gpu_interval_s,
            "phases": {"alone": None, "both": None},
            "j3_alone_updates_per_hour": None,
            "j3_both_updates_per_hour": None,
            "j3_speed_loss_fraction": None,
            "loss_limit": self.loss_limit,
            "j3b": {"tries": 0, "status": "not_started", "gave_up": False,
                    "updates": None, "minutes_trained": None, "stop_reason": None},
            "j3b_updates": None,
            "j3b_minutes_trained": None,
            "stop_reason": None,
            "gpu": {"alone": None, "both": None},
            "cleanup": None,
        }

    def _write_result(self, **updates: Any) -> None:
        self.result.update(updates)
        self.result["j3b"] = dict(self.result.get("j3b") or {})
        self.result["j3b"]["tries"] = self.tries
        progress = j3b_progress(self.work, self.j3b_metrics,
                                started_mono=self.j3b_started_mono, now_mono=self.now())
        self.result["j3b_updates"] = progress["updates"]
        self.result["j3b_minutes_trained"] = progress["minutes_trained"]
        stop_reason = self.result.get("reason") or self.stop_reason
        self.result["j3b"].update({"updates": progress["updates"],
                                   "minutes_trained": progress["minutes_trained"],
                                   "stop_reason": stop_reason})
        self.result["stop_reason"] = stop_reason
        if self.cleanup_check is not None:
            self.result["cleanup"] = self.cleanup_check
        self.result["updated_at"] = time.time()
        _write_json(result_path(self.work), self.result)

    def _update_state(self, **updates: Any) -> dict[str, Any]:
        return _update_state(self.work, **updates)

    def _read_json(self, path: Path) -> dict[str, Any] | None:
        return _read_json(path)

    def _snapshot(self, path: Path) -> tuple[float, float, int] | None:
        return _snapshot(path)

    def _queue_job(self, job_id: str) -> dict[str, Any]:
        doc = _read_json(self.work / "queue_status.json") or {}
        jobs = doc.get("jobs") if isinstance(doc.get("jobs"), dict) else {}
        row = jobs.get(job_id) if isinstance(jobs, dict) else None
        return row if isinstance(row, dict) else {}

    def _job_attempts(self, job_id: str) -> int:
        value = self._queue_job(job_id).get("attempts")
        return int(value) if isinstance(value, int) and value > 0 else 1

    def _job_running(self, job_id: str) -> bool:
        return str(self._queue_job(job_id).get("state") or "") == "running"

    def _result(self, job_id: str) -> dict[str, Any] | None:
        return _read_json(self.work / "results" / f"{job_id}.json")

    def _j3_crashed(self) -> bool:
        st = self._queue_job(self.j3a_job)
        attempts = st.get("attempts")
        if isinstance(attempts, int) and attempts > self.initial_attempts:
            return True
        if str(st.get("state") or "") == "failed":
            return True
        res = self._result(self.j3a_job)
        if isinstance(res, dict):
            status = str(res.get("status") or "")
            if status == "FAILED" or (res.get("ok") is False and status not in ("skipped", "NOT_RUN")):
                return True
        return False

    def _j3_done_ok(self) -> bool:
        res = self._result(self.j3a_job)
        return bool(isinstance(res, dict)
                    and (res.get("ok") is True or res.get("status") == "OK"))

    def _j3_finished_target(self) -> bool:
        if self._result(self.j3c_job) is not None:
            return True
        if self._result(self.j4_job) is not None:
            return True
        return self._job_running(self.j4_job)

    def _j3h_stage(self) -> bool:
        if self._job_running(self.j3h_job):
            return True
        if self._j3_done_ok() and self._result(self.j3h_job) is None and not self._job_running(self.j3c_job):
            return True
        return False

    def _j3c_stage(self) -> bool:
        if self._job_running(self.j3c_job):
            return True
        return bool(self._result(self.j3h_job) is not None and self._result(self.j3c_job) is None)

    def _spawn_j3b(self) -> None:
        env = os.environ.copy()
        env["QUEUE_CONTAINER_NAME"] = self.lane_prefix
        # Two live containers must not share the Kit/shader caches (see scripts/host/vm_container.sh).
        env["CERBERUS_CACHE_SUFFIX"] = LANE_CACHE_SUFFIX
        self.j3b_log.parent.mkdir(parents=True, exist_ok=True)
        with self.j3b_log.open("a", encoding="utf-8") as fh:
            fh.write(f"\n[second_lane] starting J3b try={self.tries} argv={shlex.join(self.argv)}\n")
            fh.flush()
            self.proc = subprocess.Popen(
                self.argv, cwd=str(Path(__file__).resolve().parents[2]), env=env,
                stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.pid = int(self.proc.pid)
        self.tries += 1
        self.paused = False
        if self.j3b_started_mono is None:
            self.j3b_started_mono = self.now()
        self._update_state(helper_pid=os.getpid(), j3b_pid=self.pid,
                           lane_prefix=self.lane_prefix, paused=False, stopped=False,
                           tries=self.tries, phase="starting_j3b")
        self.log(f"started J3b pid={self.pid} prefix={self.lane_prefix} try={self.tries}")

    def _j3b_skipped(self) -> bool:
        doc = self._read_json(self.j3b_result)
        return bool(isinstance(doc, dict) and (doc.get("skipped") is True
                                               or str(doc.get("status") or "") == "skipped"))

    def _reap(self) -> int | None:
        if self.proc is None:
            return None
        rc = self.proc.poll()
        if rc is not None:
            self.pid = None
        return rc

    def _stop_j3b(self, *, reason: str = "") -> dict[str, Any]:
        self.stop_reason = reason or self.stop_reason
        pid = self.proc.pid if self.proc is not None else self.pid
        info = stop_lane(int(pid) if pid else None, lane_prefix=self.lane_prefix,
                         grace_s=self.stop_grace_s, sleep=self.sleep)
        self.cleanup_check = info
        if self.proc is not None:
            try:
                self.proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001 - process may already be gone
                pass
        self.proc = None
        self.pid = None
        self.paused = False
        self._update_state(j3b_pid=None, paused=False, stopped=True,
                           phase=reason or "stopped")
        return info

    def _natural_cleanup_check(self, reason: str) -> dict[str, Any]:
        left = list_lane_containers(SECOND_LANE_PREFIX)
        info = {"checked": True, "left": left, "clean": not left, "reason": reason,
                "docker_ps_command": "docker ps --format {{.Names}}"}
        self.cleanup_check = info
        return info

    def _pause_j3b(self) -> bool:
        if self.paused:
            return True
        containers = list_lane_containers(self.lane_prefix)
        if not containers:
            self._stop_j3b(reason="pause_no_container")
            return False
        if not bool(self.pause_fn(containers)):
            self._stop_j3b(reason="pause_failed")
            return False
        self.paused = True
        self._update_state(paused=True, pause_method="docker_pause",
                           lane_containers=containers, phase="paused_halfway")
        self.log(f"paused lane containers={containers}")
        return True

    def _resume_j3b(self) -> bool:
        if not self.paused:
            return True
        containers = list_lane_containers(self.lane_prefix)
        if not containers:
            self._stop_j3b(reason="resume_no_container")
            return False
        if not bool(self.resume_fn(containers)):
            self._stop_j3b(reason="resume_failed")
            return False
        self.paused = False
        self._update_state(paused=False, resume_method="docker_unpause",
                           phase="running_j3c")
        self.log(f"resumed lane containers={containers}")
        return True

    def _sleep_for(self, seconds: float) -> None:
        self.sleep(max(0.0, float(seconds)))

    def _measure_phase(self, seconds: float, *, check_j3b: bool) -> tuple[str, list[dict[str, Any]]]:
        samples = [self.gpu_fn()]
        start = self.now()
        end = start + float(seconds)
        next_sample = start + self.gpu_interval_s
        while True:
            if self._j3_crashed():
                return "j3_crashed", samples
            if self._j3_finished_target():
                return "j3_finished", samples
            if check_j3b and self.proc is not None and self.proc.poll() is not None:
                return "j3b_died", samples
            now = self.now()
            if now >= next_sample:
                samples.append(self.gpu_fn())
                next_sample = now + self.gpu_interval_s
            if now >= end:
                break
            wake = min(end, next_sample)
            self._sleep_for(min(self.poll_s, max(0.0, wake - now)))
        samples.append(self.gpu_fn())
        return "ok", samples

    def _wait_j3b_ready(self) -> str:
        deadline = self.now() + self.j3b_start_timeout_s
        while self.now() < deadline:
            if self._j3_crashed():
                return "j3_crashed"
            if self._j3_finished_target():
                return "j3_finished"
            if self._snapshot(self.j3b_metrics) is not None:
                return "ready"
            rc = self._reap()
            if rc is not None:
                if rc == 0 and self._j3b_skipped():
                    return "skipped"
                if rc == 0:
                    return "exited_ok"
                return "exited_bad"
            self._sleep_for(min(self.poll_s, max(0.0, deadline - self.now())))
        return "timeout"

    def _wait_snapshot(self, path: Path, timeout_s: float | None = None) -> tuple[float, float, int] | None:
        deadline = (self.now() + (timeout_s if timeout_s is not None else self.startup_timeout_s))
        while self.now() <= deadline:
            snap = _snapshot(path)
            if snap is not None:
                return snap
            if self._j3_crashed():
                return None
            self._sleep_for(min(self.poll_s, max(0.0, deadline - self.now())))
        return None

    def _handle_j3b_failure(self, why: str) -> str:
        rc = self._reap()
        if rc == 0 and self._j3b_skipped():
            return "skipped"
        if self.tries >= self.max_tries:
            if self.proc is not None:
                self._stop_j3b(reason="give_up")
            self._write_result(status="gave_up", deferred=False, reason="j3b_failed_3_tries",
                               j3b={"status": "gave_up", "gave_up": True, "tries": self.tries,
                                    "last_failure": why})
            self.log(f"J3b gave up after {self.tries} tries: {why}")
            return "exhausted"
        self.log(f"J3b try {self.tries} failed ({why}); retrying")
        self._spawn_j3b()
        return "retry"

    def run(self) -> int:
        self._update_state(helper_pid=os.getpid(), phase="alone",
                           j3a_job=self.j3a_job, j3b_pid=None, paused=False, stopped=False,
                           lane_prefix=self.lane_prefix)
        if not result_path(self.work).exists():
            self._write_result()
        # 1) 10 min J3 alone
        start = self._wait_snapshot(self.metrics_path)
        if start is None:
            self._write_result(status="j3_unavailable", reason="j3_metrics_unavailable",
                               deferred=False, j3b={"status": "not_started", "gave_up": False,
                                                    "tries": 0})
            self.log("J3 metrics unavailable; helper exits without starting J3b")
            return 0
        status_a, samples_a = self._measure_phase(self.phase_s, check_j3b=False)
        if status_a != "ok":
            if status_a == "j3_crashed":
                self._write_result(status="j3_crashed", reason="j3_crashed", deferred=True,
                                   j3b={"status": "not_started", "gave_up": False, "tries": 0})
                self.log("J3 crashed during alone measurement; J3b not started")
            else:
                self._write_result(status="j3_finished_early", reason="j3_finished",
                                   deferred=False, j3b={"status": "not_started",
                                                        "gave_up": False, "tries": 0})
            return 0
        end = _snapshot(self.metrics_path)
        rows_a = _metric_rows(self.metrics_path)
        speed_a = _phase_speed_from_rows(rows_a, start[1], end[1]) if end else {
            "speed": None, "method": "no end snapshot"}
        gpu_alone = _aggregate_gpu(samples_a, self.gpu_interval_s)
        alone = {"updates_per_hour": speed_a.get("speed"), "duration_s": self.phase_s,
                 "gpu": gpu_alone, "speed_detail": speed_a,
                 "start": {"update": start[0], "wall_time_s": start[1]},
                 "end": None if end is None else {"update": end[0], "wall_time_s": end[1]}}
        self._write_result(phases={"alone": alone, "both": None},
                           j3_alone_updates_per_hour=speed_a.get("speed"),
                           gpu={"alone": gpu_alone, "both": None})
        self.log(f"alone speed={speed_a.get('speed')} gpu_avg={gpu_alone.get('avg_utilization_gpu_pct')}")

        # 2) start J3b and wait until it really trains
        self._spawn_j3b()
        while True:
            state = self._wait_j3b_ready()
            if state == "j3_crashed":
                self._stop_j3b(reason="j3_crashed")
                self._write_result(status="j3_crashed", reason="j3_crashed", deferred=True,
                                   j3b={"status": "stopped_j3_crashed", "gave_up": False,
                                        "tries": self.tries})
                self.log("J3 crashed while starting J3b; stopped J3b")
                return 0
            if state == "j3_finished":
                self._stop_j3b(reason="j3_finished")
                self._write_result(status="j3_finished", reason="j3_finished", deferred=False,
                                   j3b={"status": "stopped_j3_finished", "gave_up": False,
                                        "tries": self.tries})
                return 0
            if state == "ready":
                break
            if state == "skipped":
                self._natural_cleanup_check("j3b_skipped")
                self._write_result(status="j3b_skipped", deferred=False, reason="j3b_skipped",
                                   j3b={"status": "skipped", "gave_up": False,
                                        "tries": self.tries})
                self.log("J3b skipped itself; helper exits")
                return 0
            if state == "exited_ok":
                self._natural_cleanup_check("j3b_completed")
                self._write_result(status="j3b_completed", deferred=False,
                                   j3b={"status": "completed", "gave_up": False,
                                        "tries": self.tries})
                return 0
            if self.proc is not None:
                self._stop_j3b(reason=f"j3b_{state}")
            action = self._handle_j3b_failure(state)
            if action == "exhausted":
                return 0
            if action == "skipped":
                self._natural_cleanup_check("j3b_skipped")
                self._write_result(status="j3b_skipped", deferred=False, reason="j3b_skipped",
                                   j3b={"status": "skipped", "gave_up": False,
                                        "tries": self.tries})
                return 0
            if action == "retry":
                continue

        # 3) 10 min both together
        self._update_state(phase="both")
        b_start = _snapshot(self.metrics_path)
        status_b, samples_b = self._measure_phase(self.phase_s, check_j3b=True)
        if status_b == "j3_crashed":
            self._stop_j3b(reason="j3_crashed")
            gpu_both = _aggregate_gpu(samples_b, self.gpu_interval_s)
            self._write_result(status="j3_crashed", reason="j3_crashed", deferred=True,
                               gpu={"alone": gpu_alone, "both": gpu_both},
                               j3b={"status": "stopped_j3_crashed", "gave_up": False,
                                    "tries": self.tries})
            self.log("J3 crashed during both measurement; stopped J3b")
            return 0
        if status_b == "j3_finished":
            self._stop_j3b(reason="j3_finished")
            gpu_both = _aggregate_gpu(samples_b, self.gpu_interval_s)
            self._write_result(status="j3_finished", reason="j3_finished", deferred=False,
                               gpu={"alone": gpu_alone, "both": gpu_both},
                               j3b={"status": "stopped_j3_finished", "gave_up": False,
                                    "tries": self.tries})
            return 0
        if status_b == "j3b_died":
            gpu_both = _aggregate_gpu(samples_b, self.gpu_interval_s)
            rc = self._reap()
            if rc == 0 and self._j3b_skipped():
                self._natural_cleanup_check("j3b_skipped")
                self._write_result(status="j3b_skipped", deferred=False, reason="j3b_skipped",
                                   j3b={"status": "skipped", "gave_up": False,
                                        "tries": self.tries})
                return 0
            if rc == 0:
                self._natural_cleanup_check("j3b_completed")
                self._write_result(status="j3b_completed", deferred=False,
                                   j3b={"status": "completed", "gave_up": False,
                                        "tries": self.tries})
                return 0
            if self.proc is not None:
                self._stop_j3b(reason="j3b_died_measuring")
            action = self._handle_j3b_failure("died_measuring")
            if action == "exhausted":
                return 0
            if action == "skipped":
                self._natural_cleanup_check("j3b_skipped")
                self._write_result(status="j3b_skipped", deferred=False, reason="j3b_skipped")
                return 0
            # wait ready then measure both again
            b_start = _snapshot(self.metrics_path)
            status_b, samples_b = self._measure_phase(self.phase_s, check_j3b=True)
            if status_b != "ok":
                self._stop_j3b(reason=f"j3b_{status_b}")
                self._write_result(status="gave_up" if status_b == "j3b_died" else status_b,
                                   deferred=(status_b == "j3_crashed"),
                                   reason=f"second_both_{status_b}",
                                   j3b={"status": "gave_up" if status_b == "j3b_died" else status_b,
                                        "gave_up": status_b == "j3b_died",
                                        "tries": self.tries})
                return 0
        b_end = _snapshot(self.metrics_path)
        rows_b = _metric_rows(self.metrics_path)
        speed_b = _phase_speed_from_rows(rows_b, b_start[1], b_end[1]) if b_start and b_end else {
            "speed": None, "method": "missing snapshot"}
        gpu_both = _aggregate_gpu(samples_b, self.gpu_interval_s)
        both = {"updates_per_hour": speed_b.get("speed"), "duration_s": self.phase_s,
                "gpu": gpu_both, "speed_detail": speed_b,
                "start": None if b_start is None else {"update": b_start[0], "wall_time_s": b_start[1]},
                "end": None if b_end is None else {"update": b_end[0], "wall_time_s": b_end[1]}}
        speed_alone_val = speed_a.get("speed")
        speed_both_val = speed_b.get("speed")
        loss = None
        if speed_alone_val and speed_both_val is not None and speed_alone_val > 0:
            loss = max(0.0, 1.0 - (speed_both_val / speed_alone_val))
        slowdown = bool(speed_alone_val and speed_both_val is not None
                        and speed_both_val < speed_alone_val * (1.0 - self.loss_limit - 1e-12))
        base_update = {
            "phases": {"alone": alone, "both": both},
            "j3_alone_updates_per_hour": speed_alone_val,
            "j3_both_updates_per_hour": speed_both_val,
            "j3_speed_loss_fraction": loss,
            "gpu": {"alone": gpu_alone, "both": gpu_both},
        }
        if slowdown:
            self._stop_j3b(reason="slowdown")
            self._write_result(status="slowed_down", deferred=True,
                               reason="j3_slowdown_gt_20pct",
                               j3b={"status": "stopped_slowdown", "gave_up": False,
                                    "tries": self.tries}, **base_update)
            self.log(f"J3 slowed by {loss}; stopped J3b and deferred it")
            return 0
        self._write_result(status="ok", deferred=False, reason=None,
                           j3b={"status": "running_with_j3", "gave_up": False,
                                "tries": self.tries}, **base_update)
        self.log(f"both speed={speed_both_val} loss={loss}; keeping J3b")

        # 4) keep J3b alongside J3; pause in halfway, resume in J3c, stop before J4
        while True:
            ctl = _read_json(state_path(self.work)) or {}
            if ctl.get("stopped") and ctl.get("j3b_pid") is None:
                self.proc = None
                self.pid = None
                cleanup = ctl.get("cleanup") or self._natural_cleanup_check("stopped_by_control")
                self.cleanup_check = cleanup if isinstance(cleanup, dict) else None
                self.stop_reason = self.stop_reason or "stopped_before_j4"
                self._write_result(status="complete", reason="stopped_by_control",
                                   deferred=False,
                                   j3b={"status": "stopped_before_j4", "gave_up": False,
                                        "tries": self.tries})
                self.log("stopped by queue control before J4")
                return 0
            if self._j3_crashed():
                self._stop_j3b(reason="j3_crashed")
                self._write_result(status="j3_crashed", reason="j3_crashed", deferred=True,
                                   j3b={"status": "stopped_j3_crashed", "gave_up": False,
                                        "tries": self.tries})
                self.log("J3 crashed; stopped J3b and exit (J3 restarts alone)")
                return 0
            if self._j3_finished_target():
                self._stop_j3b(reason="before_j4")
                self._write_result(status="complete", reason="stopped_before_j4",
                                   deferred=False,
                                   j3b={"status": "stopped_before_j4", "gave_up": False,
                                        "tries": self.tries})
                self.log("J3c/J4 reached; stopped J3b before J4")
                return 0
            if self._j3h_stage() and not self.paused:
                if not self._pause_j3b():
                    self._write_result(status="stopped", reason="pause_failed",
                                       deferred=True,
                                       j3b={"status": "stopped_pause_failed",
                                            "gave_up": False, "tries": self.tries})
                    self.log("could not pause J3b; stopped lane and deferred it")
                    return 0
            elif self._j3c_stage() and self.paused:
                if not self._resume_j3b():
                    self._write_result(status="stopped", reason="resume_failed",
                                       deferred=True,
                                       j3b={"status": "stopped_resume_failed",
                                            "gave_up": False, "tries": self.tries})
                    self.log("could not resume J3b; stopped lane and deferred it")
                    return 0
            rc = self._reap()
            if rc is not None:
                if rc == 0:
                    self._natural_cleanup_check("j3b_completed")
                    if self._j3b_skipped():
                        self._write_result(status="j3b_skipped", deferred=False,
                                           j3b={"status": "skipped", "gave_up": False,
                                                "tries": self.tries})
                    else:
                        self._write_result(status="j3b_completed", deferred=False,
                                           j3b={"status": "completed", "gave_up": False,
                                                "tries": self.tries})
                    self.log("J3b exited rc=0; helper exits")
                    return 0
                action = self._handle_j3b_failure("crashed_with_j3")
                if action == "exhausted":
                    return 0
                if action == "skipped":
                    self._natural_cleanup_check("j3b_skipped")
                    self._write_result(status="j3b_skipped", deferred=False)
                    return 0
                while action == "retry":
                    ready = self._wait_j3b_ready()
                    if ready == "ready":
                        break
                    if ready == "skipped":
                        self._natural_cleanup_check("j3b_skipped")
                        self._write_result(status="j3b_skipped", deferred=False,
                                           j3b={"status": "skipped", "gave_up": False,
                                                "tries": self.tries})
                        return 0
                    if ready == "j3_crashed":
                        self._stop_j3b(reason="j3_crashed")
                        self._write_result(status="j3_crashed", reason="j3_crashed",
                                           deferred=True,
                                           j3b={"status": "stopped_j3_crashed",
                                                "gave_up": False, "tries": self.tries})
                        return 0
                    if ready == "j3_finished":
                        self._stop_j3b(reason="j3_finished")
                        self._write_result(status="complete", deferred=False,
                                           j3b={"status": "stopped_j3_finished",
                                                "gave_up": False, "tries": self.tries})
                        return 0
                    if self.proc is not None:
                        self._stop_j3b(reason=f"j3b_retry_{ready}")
                    action = self._handle_j3b_failure(ready)
                    if action == "exhausted":
                        return 0
                    if action == "skipped":
                        self._natural_cleanup_check("j3b_skipped")
                        self._write_result(status="j3b_skipped", deferred=False)
                        return 0
                continue
            self._sleep_for(self.poll_s)


def control(work: Path, action: str, *, grace_s: float = 60.0) -> dict[str, Any]:
    if action == "pause":
        return pause_running(work)
    if action == "resume":
        return resume_running(work)
    if action == "stop":
        return stop_running(work, grace_s=grace_s)
    raise ValueError(f"unknown second lane control action: {action}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--control", choices=("pause", "resume", "stop"), default=None)
    ap.add_argument("--j3b-cmd", default="")
    ap.add_argument("--j3a-job", default="J3a")
    ap.add_argument("--j3h-job", default="J3h")
    ap.add_argument("--j3c-job", default="J3c")
    ap.add_argument("--j4-job", default="J4")
    ap.add_argument("--metrics-path", default=None)
    ap.add_argument("--j3b-metrics-path", default=None)
    ap.add_argument("--j3b-result-path", default=None)
    ap.add_argument("--j3b-container", default="")
    ap.add_argument("--phase-seconds", type=float, default=600.0)
    ap.add_argument("--gpu-sample-seconds", type=float, default=GPU_SAMPLE_INTERVAL_S)
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--startup-timeout-s", type=float, default=900.0)
    ap.add_argument("--j3b-start-timeout-s", type=float, default=900.0)
    ap.add_argument("--stop-grace-s", type=float, default=60.0)
    ap.add_argument("--loss-limit", type=float, default=0.20)
    ap.add_argument("--max-j3b-tries", type=int, default=3)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work = Path(args.work_dir)
    if args.control:
        print(json.dumps(control(work, args.control, grace_s=args.stop_grace_s),
                         sort_keys=True), flush=True)
        return 0
    if not args.j3b_cmd:
        print("second_lane: --j3b-cmd is required unless --control is used", file=sys.stderr)
        return 2
    data = Path(args.data_dir) if args.data_dir else Path.home() / "cerberus-data"
    runner = SecondLaneRunner(
        work, data, j3b_cmd=args.j3b_cmd,
        phase_s=args.phase_seconds, poll_s=args.poll_seconds,
        startup_timeout_s=args.startup_timeout_s,
        j3b_start_timeout_s=args.j3b_start_timeout_s,
        stop_grace_s=args.stop_grace_s, loss_limit=args.loss_limit,
        max_j3b_tries=args.max_j3b_tries,
        j3a_job=args.j3a_job, j3h_job=args.j3h_job,
        j3c_job=args.j3c_job, j4_job=args.j4_job,
        metrics_path=Path(args.metrics_path) if args.metrics_path else None,
        j3b_metrics_path=Path(args.j3b_metrics_path) if args.j3b_metrics_path else None,
        j3b_result_path=Path(args.j3b_result_path) if args.j3b_result_path else None,
        j3b_container=args.j3b_container,
        gpu_interval_s=args.gpu_sample_seconds,
    )
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
