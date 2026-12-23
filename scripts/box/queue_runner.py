#!/usr/bin/env python3
"""Unattended box queue runner (pure Python; CPU-testable with fake jobs and fake nvidia-smi).

queue.yaml jobs carry id, cmd, needs, when, timeout_s, retries, max_parallel_group, gpu_mem_gb,
result and on_fail. Starts jobs whose needs are done and GPU memory is < 60%, retries Kit crashes
up to 3x, runs at most 3 heavy jobs at once, writes queue_status.json with job states/GPU/disk,
syncs results/logs/checkpoints to R2 from a mode-600 rclone config (R2_* env only), resumes from
the status file without rerunning done jobs, and writes QUEUE_DONE (never powers off the box).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_HOST_TOOLS = _REPO_ROOT / "scripts" / "host"
if str(_HOST_TOOLS) not in sys.path:
    sys.path.insert(0, str(_HOST_TOOLS))

HEAVY_MAX = 3
GPU_USED_FRACTION_MAX = 0.60
GPU_IDLE_FRACTION_MAX = 0.05
OPTIONAL_START_LIMIT_HOURS = 8.0
REQUIRED_START_LIMIT_HOURS = 10.5
CRASH_RETRY_LIMIT = 3
STATUS_SCHEMA = "cerberus.box.queue_status/1"
CRASH_EXIT_CODES = {75, 134, 137, 139, -6, -9, -11}
CRASH_PATTERNS = (
    "libcarb.tasking", "make_fcontext", "A crash has occurred", "Segmentation fault",
    "core dumped", "LAUNCH_FAIL", "Failed to launch Kit", "Kit launch failed",
)
ALLOWED_ON_FAIL = ("continue", "abort_lane")
TERMINAL_STATES = ("done", "failed", "skipped", "aborted")
DEFAULT_ALLOWED_FIELDS = {
    "id", "cmd", "needs", "when", "timeout_s", "retries", "max_parallel_group",
    "gpu_mem_gb", "result", "on_fail", "optional", "smoke_cmd", "smoke_timeout_s",
}
SECRET_ENV_RE = re.compile(r"(^R2_|SECRET|TOKEN|PASSWORD|API_KEY)", re.IGNORECASE)
CONDITION_RE = re.compile(
    r"^(?P<path>[^:]+):(?P<jsonpath>[^<>=!]+?)\s*(?P<op>>=|<=|==|!=|>|<)\s*(?P<value>.+?)\s*$"
)


class QueueError(ValueError):
    """Raised for invalid queue definitions or status files."""


@dataclass
class Job:
    id: str
    cmd: str
    needs: list[str]
    when: str | None
    timeout_s: float
    retries: int
    max_parallel_group: str | None
    gpu_mem_gb: float
    result: str
    on_fail: str
    optional: bool = False
    smoke_cmd: str | None = None
    smoke_timeout_s: float = 600.0

    @property
    def heavy(self) -> bool:
        return self.gpu_mem_gb > 0.0

    @property
    def lane(self) -> str:
        return self.max_parallel_group or "default"


@dataclass
class RunningJob:
    job: Job
    proc: subprocess.Popen
    log_path: Path
    started_epoch: float
    attempt: int
    reader: threading.Thread

    @property
    def pid(self) -> int:
        return int(self.proc.pid)


@dataclass
class QueueSpec:
    queue: str
    jobs: list[Job]
    sync: dict[str, Any] = field(default_factory=dict)


def _utc(epoch: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, UTC).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _secret_values() -> list[str]:
    return sorted(
        {v for k, v in os.environ.items() if v and len(v) >= 4 and SECRET_ENV_RE.search(k)},
        key=len,
        reverse=True,
    )


def redact(text: str, secrets: list[str] | None = None) -> str:
    out = str(text)
    for value in _secret_values() if secrets is None else secrets:
        if value:
            out = out.replace(value, "<redacted>")
    return out


def _validate_condition(expr: str, where: str) -> None:
    if not isinstance(expr, str) or not CONDITION_RE.match(expr):
        raise QueueError(
            f"{where}: when must look like 'results/T1.json:no_fall >= 0.95', got {expr!r}"
        )


def job_from_dict(raw: dict[str, Any], where: str = "job") -> Job:
    if not isinstance(raw, dict):
        raise QueueError(f"{where}: job must be a mapping")
    unknown = sorted(set(raw) - DEFAULT_ALLOWED_FIELDS)
    if unknown:
        raise QueueError(f"{where}: unknown job fields: {unknown}")
    job_id = raw.get("id")
    if not isinstance(job_id, str) or not re.match(r"^[A-Za-z0-9_.-]+$", job_id):
        raise QueueError(f"{where}: id must match [A-Za-z0-9_.-]+, got {job_id!r}")
    where = f"job {job_id}"
    cmd = raw.get("cmd")
    if isinstance(cmd, list):
        if not cmd or not all(isinstance(x, str) and x for x in cmd):
            raise QueueError(f"{where}: cmd list must be non-empty strings")
        cmd = shlex.join(cmd)
    if not isinstance(cmd, str) or not cmd.strip():
        raise QueueError(f"{where}: cmd must be a non-empty string or argv list")
    needs = raw.get("needs", [])
    if not isinstance(needs, list) or not all(isinstance(n, str) for n in needs):
        raise QueueError(f"{where}: needs must be a list of job ids")
    when = raw.get("when")
    if when is not None:
        _validate_condition(when, where)
    timeout_s = raw.get("timeout_s", 3600)
    retries = raw.get("retries", 0)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        raise QueueError(f"{where}: timeout_s must be > 0, got {timeout_s!r}")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise QueueError(f"{where}: retries must be an integer >= 0, got {retries!r}")
    group = raw.get("max_parallel_group")
    if group is not None and (not isinstance(group, str) or not group.strip()):
        raise QueueError(f"{where}: max_parallel_group must be a non-empty string or null")
    gpu_mem_gb = raw.get("gpu_mem_gb", 0)
    if isinstance(gpu_mem_gb, bool) or not isinstance(gpu_mem_gb, (int, float)) or gpu_mem_gb < 0:
        raise QueueError(f"{where}: gpu_mem_gb must be >= 0, got {gpu_mem_gb!r}")
    result = raw.get("result")
    if not isinstance(result, str) or not result.strip():
        raise QueueError(f"{where}: result must be the relative JSON path the job writes")
    on_fail = raw.get("on_fail", "continue")
    if on_fail not in ALLOWED_ON_FAIL:
        raise QueueError(f"{where}: on_fail must be continue|abort_lane, got {on_fail!r}")
    optional = raw.get("optional", False)
    if not isinstance(optional, bool):
        raise QueueError(f"{where}: optional must be a bool")
    smoke_cmd = raw.get("smoke_cmd")
    if smoke_cmd is not None and (not isinstance(smoke_cmd, str) or not smoke_cmd.strip()):
        raise QueueError(f"{where}: smoke_cmd must be a non-empty string or null")
    smoke_timeout_s = raw.get("smoke_timeout_s", 600.0)
    if not isinstance(smoke_timeout_s, (int, float)) or isinstance(smoke_timeout_s, bool) or smoke_timeout_s <= 0:
        raise QueueError(f"{where}: smoke_timeout_s must be > 0")
    return Job(
        id=job_id,
        cmd=cmd.strip(),
        needs=list(needs),
        when=when,
        timeout_s=float(timeout_s),
        retries=int(retries),
        max_parallel_group=group,
        gpu_mem_gb=float(gpu_mem_gb),
        result=result.strip(),
        on_fail=on_fail,
        optional=optional,
        smoke_cmd=smoke_cmd.strip() if isinstance(smoke_cmd, str) else None,
        smoke_timeout_s=float(smoke_timeout_s),
    )


def _check_dag(jobs: list[Job]) -> None:
    by_id = {j.id: j for j in jobs}
    if len(by_id) != len(jobs):
        seen: set[str] = set()
        for job in jobs:
            if job.id in seen:
                raise QueueError(f"duplicate job id {job.id!r}")
            seen.add(job.id)
    for job in jobs:
        for need in job.needs:
            if need not in by_id:
                raise QueueError(f"job {job.id}: unknown need {need!r}")
            if need == job.id:
                raise QueueError(f"job {job.id}: cannot need itself")
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(node: str) -> None:
        if node in done:
            return
        if node in visiting:
            raise QueueError(f"dependency cycle involving {node!r}")
        visiting.add(node)
        for need in by_id[node].needs:
            visit(need)
        visiting.remove(node)
        done.add(node)

    for job in jobs:
        visit(job.id)


def load_queue(path: str | Path) -> QueueSpec:
    import yaml

    queue_path = Path(path)
    try:
        raw = yaml.safe_load(queue_path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise QueueError(f"cannot read queue file {queue_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise QueueError("queue.yaml root must be a mapping")
    unknown_top = sorted(set(raw) - {"queue", "version", "jobs", "sync"})
    if unknown_top:
        raise QueueError(f"queue.yaml: unknown top-level fields: {unknown_top}")
    if raw.get("version", 1) != 1:
        raise QueueError(f"queue.yaml: version must be 1, got {raw.get('version')!r}")
    raw_jobs = raw.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise QueueError("queue.yaml: jobs must be a non-empty list")
    jobs = [job_from_dict(item, f"jobs[{i}]") for i, item in enumerate(raw_jobs)]
    _check_dag(jobs)
    sync = raw.get("sync") or {}
    if not isinstance(sync, dict):
        raise QueueError("queue.yaml: sync must be a mapping")
    return QueueSpec(queue=str(raw.get("queue", queue_path.stem)), jobs=jobs, sync=dict(sync))


def _resolve_json_path(doc: Any, jsonpath: str) -> tuple[bool, Any]:
    cur = doc
    for part in [p for p in str(jsonpath).strip().split(".") if p]:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def _compare(actual: Any, op: str, target: Any) -> bool:
    if isinstance(actual, bool) or isinstance(target, bool):
        if op not in ("==", "!="):
            return False
        return (actual == target) if op == "==" else (actual != target)
    try:
        a = float(actual)
        b = float(target)
    except (TypeError, ValueError):
        a, b = str(actual), str(target)
        if op == "==":
            return a == b
        if op == "!=":
            return a != b
        return False
    if op == ">=":
        return a >= b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == "<":
        return a < b
    if op == "==":
        return a == b
    if op == "!=":
        return a != b
    raise QueueError(f"unsupported operator {op!r}")


def evaluate_when(expr: str | None, work_dir: str | Path) -> bool:
    if not expr:
        return True
    match = CONDITION_RE.match(expr)
    if not match:
        raise QueueError(f"invalid when expression {expr!r}")
    rel = match.group("path").strip()
    path = Path(rel) if Path(rel).is_absolute() else Path(work_dir) / rel
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    found, actual = _resolve_json_path(doc, match.group("jsonpath"))
    if not found:
        return False
    raw_value = match.group("value").strip()
    try:
        target: Any = json.loads(raw_value)
    except ValueError:
        target = raw_value
    return _compare(actual, match.group("op"), target)


def parse_gpu_csv(text: str) -> dict[str, float]:
    for line in str(text).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            used, total = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if total <= 0:
            raise QueueError(f"nvidia-smi total memory must be > 0, got {total!r}")
        return {"used_mib": used, "total_mib": total, "used_fraction": used / total}
    raise QueueError(f"cannot parse nvidia-smi memory output: {text!r}")


def query_gpu(nvidia_smi: str = "nvidia-smi") -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": redact(f"nvidia-smi failed: {exc}")}
    if proc.returncode != 0:
        return {"ok": False, "error": redact(f"nvidia-smi exit {proc.returncode}: {proc.stderr[:300]}")}
    try:
        parsed = parse_gpu_csv(proc.stdout)
    except QueueError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, **parsed}


def parse_ps_tree(text: str) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for line in str(text).splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+(.*)$", line)
        if not m:
            continue
        pid, ppid = int(m.group(1)), int(m.group(2))
        rows[pid] = {"pid": pid, "ppid": ppid, "cmd": m.group(3).strip()}
    return rows


def _descendants(rows: dict[int, dict[str, Any]], roots: set[int]) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, row in rows.items():
        children.setdefault(row["ppid"], []).append(pid)
    out = set(roots)
    stack = list(roots)
    while stack:
        cur = stack.pop()
        for child in children.get(cur, []):
            if child not in out:
                out.add(child)
                stack.append(child)
    return out


STALE_KIT_RE = re.compile(
    r"(isaaclab|isaac-sim|/isaac-sim|KitLauncher|omni\.kit|kit_retry|s17v_kit_run)", re.IGNORECASE
)


def find_stale_kit_processes(
    ps_bin: str = "ps", *, exclude_pids: set[int] | None = None
) -> list[dict[str, Any]]:
    exclude = set(exclude_pids or set())
    exclude.update({os.getpid(), os.getppid()})
    try:
        proc = subprocess.run([ps_bin, "-eo", "pid=,ppid=,cmd="], capture_output=True, text=True,
                              timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    rows = parse_ps_tree(proc.stdout)
    skip = _descendants(rows, exclude)
    stale = []
    for pid, row in rows.items():
        if pid in skip:
            continue
        if "queue_runner.py" in row["cmd"] or row["cmd"].startswith("ps -eo"):
            continue
        if STALE_KIT_RE.search(row["cmd"]):
            stale.append(row)
    return stale


def shader_cache_ok(path: str | Path) -> bool:
    p = Path(os.path.expanduser(str(path)))
    if not p.is_dir():
        return False
    try:
        return any(p.rglob("*"))
    except OSError:
        return False


def disk_free_gb(path: str | Path) -> float:
    usage = shutil.disk_usage(str(path))
    return float(usage.free) / float(1024 ** 3)


def preflight_kit(
    *,
    nvidia_smi: str,
    ps_bin: str,
    disk_path: str | Path,
    min_disk_free_gb: float,
    shader_cache_dir: str | Path,
    fresh_gpu: bool,
    active_pids: set[int] | None = None,
    require_smoke: bool = True,
    has_smoke: bool = True,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    gpu = query_gpu(nvidia_smi)
    gpu_ok = bool(gpu.get("ok")) and (
        gpu["used_fraction"] < (GPU_IDLE_FRACTION_MAX if fresh_gpu else GPU_USED_FRACTION_MAX)
    )
    limit = GPU_IDLE_FRACTION_MAX if fresh_gpu else GPU_USED_FRACTION_MAX
    checks["nvidia_smi"] = {
        "ok": gpu_ok,
        "detail": gpu.get("error") or f"used_fraction={gpu['used_fraction']:.4f} limit={limit:.2f}",
        "permanent": False,
    }
    stale = find_stale_kit_processes(ps_bin, exclude_pids=active_pids)
    checks["no_stale_kit"] = {
        "ok": not stale,
        "detail": "clean" if not stale else f"{len(stale)} stale process(es): "
        + "; ".join(f"{r['pid']} {r['cmd'][:80]}" for r in stale[:3]),
        "permanent": False,
    }
    try:
        free = disk_free_gb(disk_path)
        disk_ok = free >= float(min_disk_free_gb)
        disk_detail = f"free_gb={free:.1f} min={float(min_disk_free_gb):.1f}"
    except OSError as exc:
        disk_ok, disk_detail = False, str(exc)
    checks["disk_free"] = {"ok": disk_ok, "detail": disk_detail, "permanent": False}
    cache_ok = shader_cache_ok(shader_cache_dir)
    checks["shader_cache"] = {
        "ok": cache_ok, "detail": str(shader_cache_dir), "permanent": False,
    }
    smoke_ok = bool(has_smoke) or not require_smoke
    checks["smoke_run"] = {
        "ok": smoke_ok,
        "detail": "configured" if has_smoke else "missing smoke_cmd for Kit job",
        "permanent": bool(require_smoke and not has_smoke),
    }
    ok = all(item["ok"] for item in checks.values())
    return {"ok": ok, "checks": checks, "gpu": gpu}


class QueueRunner:
    def __init__(
        self,
        queue_path: str | Path,
        *,
        work_dir: str | Path,
        status_path: str | Path | None = None,
        logs_dir: str | Path | None = None,
        nvidia_smi: str = "nvidia-smi",
        ps_bin: str = "ps",
        disk_path: str | Path | None = None,
        min_disk_free_gb: float = 100.0,
        shader_cache_dir: str | Path | None = None,
        status_interval_s: float = 60.0,
        sync_interval_s: float = 1800.0,
        r2_prefix: str | None = None,
        checkpoint_dirs: list[str | Path] | None = None,
        box_start_epoch: float | None = None,
        clock=time.time,
        sleep=time.sleep,
    ) -> None:
        self.spec = load_queue(queue_path)
        self.queue_path = Path(queue_path)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = self.work_dir / "results"
        self.logs_dir = Path(logs_dir) if logs_dir else self.work_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = Path(status_path) if status_path else self.work_dir / "queue_status.json"
        self.done_path = self.work_dir / "QUEUE_DONE"
        self.nvidia_smi = nvidia_smi
        self.ps_bin = ps_bin
        self.disk_path = Path(disk_path) if disk_path else self.work_dir
        self.min_disk_free_gb = float(min_disk_free_gb)
        self.shader_cache_dir = Path(
            os.path.expanduser(
                str(shader_cache_dir or os.environ.get("CERBERUS_SHADER_CACHE")
                    or (Path.home() / "cerberus-data" / "cache" / "shader"))
            )
        )
        self.status_interval_s = float(status_interval_s)
        self.sync_interval_s = float(sync_interval_s)
        self.r2_prefix = r2_prefix if r2_prefix is not None else str(
            self.spec.sync.get("r2_prefix", "s21/box/queue")
        )
        cp_raw = checkpoint_dirs if checkpoint_dirs is not None else self.spec.sync.get("checkpoint_dirs", [])
        if isinstance(cp_raw, str):
            cp_raw = [cp_raw]
        self.checkpoint_dirs = [Path(os.path.expanduser(str(p))) for p in cp_raw]
        self.clock = clock
        self.sleep = sleep
        self.box_start_epoch = self._resolve_box_start(box_start_epoch)
        self.running: dict[str, RunningJob] = {}
        self.jobs_by_id = {j.id: j for j in self.spec.jobs}
        self.state = self._load_or_init_state()
        self._last_status_write = 0.0
        self._last_sync = float(self.clock())
        self._last_preflight: dict[str, Any] | None = None
        self._aborted_lanes: set[str] = set()
        self._stopping = False

    def _resolve_box_start(self, override: float | None) -> float:
        if override is not None:
            return float(override)
        env = os.environ.get("BOX_START_EPOCH")
        if env:
            try:
                return float(env)
            except ValueError:
                pass
        existing = self._read_status_file()
        if isinstance(existing, dict) and isinstance(existing.get("box_start_epoch"), (int, float)):
            return float(existing["box_start_epoch"])
        return float(self.clock())

    def _read_status_file(self) -> dict[str, Any] | None:
        if not self.status_path.is_file():
            return None
        try:
            data = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _load_or_init_state(self) -> dict[str, dict[str, Any]]:
        prior = self._read_status_file()
        prior_jobs = prior.get("jobs", {}) if isinstance(prior, dict) else {}
        jobs: dict[str, dict[str, Any]] = {}
        for job in self.spec.jobs:
            old = prior_jobs.get(job.id, {}) if isinstance(prior_jobs, dict) else {}
            state = old.get("state", "pending") if isinstance(old, dict) else "pending"
            if state not in ("pending", "running", "done", "failed", "skipped", "aborted"):
                state = "pending"
            if state == "running":
                state = "pending"  # interrupted by a previous runner exit/kill
            if state == "done" and not self._result_valid(job):
                state = "pending"
            jobs[job.id] = {
                "state": state,
                "attempts": int(old.get("attempts", 0)) if isinstance(old, dict) else 0,
                "retries": int(old.get("retries", 0)) if isinstance(old, dict) else 0,
                "start": old.get("start") if isinstance(old, dict) else None,
                "end": old.get("end") if isinstance(old, dict) else None,
                "exit_code": old.get("exit_code") if isinstance(old, dict) else None,
                "reason": old.get("reason", "") if isinstance(old, dict) else "",
                "log": old.get("log") if isinstance(old, dict) else None,
                "result": job.result,
            }
        return jobs

    def _result_path(self, job: Job) -> Path:
        p = Path(job.result)
        return p if p.is_absolute() else self.work_dir / p

    def _result_valid(self, job: Job) -> bool:
        path = self._result_path(job)
        if not path.is_file():
            return False
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return True

    def box_hours(self) -> float:
        return max(0.0, (self.clock() - self.box_start_epoch) / 3600.0)

    def _active_heavy(self) -> int:
        return sum(1 for item in self.running.values() if item.job.heavy)

    def _active_pids(self) -> set[int]:
        return {item.pid for item in self.running.values()}

    def _gpu(self) -> dict[str, Any]:
        return query_gpu(self.nvidia_smi)

    def _write_status(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_status_write < self.status_interval_s:
            return
        gpu = self._gpu()
        try:
            free = disk_free_gb(self.disk_path)
        except OSError:
            free = None
        payload = {
            "schema": STATUS_SCHEMA,
            "queue": self.spec.queue,
            "queue_path": str(self.queue_path),
            "updated_at": _utc(now),
            "box_start_epoch": self.box_start_epoch,
            "box_hours": round(self.box_hours(), 4),
            "gpu": gpu,
            "disk_free_gb": None if free is None else round(free, 3),
            "r2_last_sync": getattr(self, "_last_sync_at", None),
            "r2_last_sync_ok": getattr(self, "_last_sync_ok", None),
            "preflight": self._last_preflight,
            "jobs": {
                job.id: {
                    **self.state[job.id],
                    "state": self.state[job.id]["state"],
                    "name": job.id,
                    "heavy": job.heavy,
                    "gpu_mem_gb": job.gpu_mem_gb,
                    "on_fail": job.on_fail,
                }
                for job in self.spec.jobs
            },
        }
        text = redact(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
        tmp = self.status_path.with_name(self.status_path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.status_path)
        self._last_status_write = now

    def _sync_to_r2(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_sync < self.sync_interval_s:
            return
        self._last_sync = now
        sources: list[tuple[str, Path]] = [
            ("results", self.results_dir),
            ("logs", self.logs_dir),
        ]
        for i, path in enumerate(self.checkpoint_dirs):
            sources.append((f"checkpoints/{path.name or f'ckpt{i}'}", path))
        ok = True
        details: list[str] = []
        for name, local in sources:
            if not local.exists():
                continue
            remote = f"{self.r2_prefix.strip('/')}/{name}" if self.r2_prefix else name
            try:
                self._upload_dir(local, remote)
                details.append(f"{name}:ok")
            except Exception as exc:  # noqa: BLE001 - sync failure must not stop the queue
                ok = False
                details.append(f"{name}:failed({redact(str(exc))[:160]})")
        self._last_sync_at = _utc(now)
        self._last_sync_ok = ok
        line = redact(f"[queue] r2 sync prefix={self.r2_prefix}: " + ", ".join(details))
        with (self.logs_dir / "queue.log").open("a", encoding="utf-8") as fh:
            fh.write(f"{_utc(now)} {line}\n")

    def _upload_dir(self, local: Path, remote_prefix: str) -> None:
        from scripts.box_a import r2_transfer

        r2_transfer.upload(local, remote_prefix, check=False)

    def _log(self, message: str) -> None:
        line = redact(f"[queue {_utc()}] {message}")
        print(line, flush=True)
        with (self.logs_dir / "queue.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _expand_cmd(self, cmd: str, job: Job) -> str:
        return (
            cmd.replace("{work_dir}", str(self.work_dir))
            .replace("{result}", str(self._result_path(job)))
            .replace("{job_id}", job.id)
        )

    def _start_reader(self, proc: subprocess.Popen, log_path: Path, secrets: list[str]) -> threading.Thread:
        def pump() -> None:
            with log_path.open("a", encoding="utf-8") as fh:
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = redact(line, secrets)
                    fh.write(clean)
                    fh.flush()
                    sys.stdout.write(clean)
                    sys.stdout.flush()

        thread = threading.Thread(target=pump, daemon=True)
        thread.start()
        return thread

    def _spawn(self, job: Job, cmd: str, attempt_log: Path, secrets: list[str]) -> RunningJob:
        attempt_log.parent.mkdir(parents=True, exist_ok=True)
        header = redact(f"[job {job.id}] attempt {self.state[job.id]['attempts']} cmd={cmd}\n", secrets)
        attempt_log.write_text(header, encoding="utf-8")
        env = os.environ.copy()
        env["QUEUE_WORK_DIR"] = str(self.work_dir)
        env["QUEUE_RESULT_DIR"] = str(self.work_dir / "results")
        env["QUEUE_JOB_ID"] = job.id
        proc = subprocess.Popen(
            shlex.split(cmd),
            cwd=str(_REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        reader = self._start_reader(proc, attempt_log, secrets)
        return RunningJob(job, proc, attempt_log, self.clock(), int(self.state[job.id]["attempts"]), reader)

    def _run_smoke(self, job: Job, cmd: str, secrets: list[str]) -> tuple[bool, str]:
        log_path = self.logs_dir / f"{job.id}.smoke.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            shlex.split(cmd),
            cwd=str(_REPO_ROOT),
            env={**os.environ, "QUEUE_WORK_DIR": str(self.work_dir), "QUEUE_JOB_ID": job.id},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        timer_expired = False

        def kill_after() -> None:
            nonlocal timer_expired
            timer_expired = True
            self._kill_proc(proc)

        timer = threading.Timer(job.smoke_timeout_s, kill_after)
        timer.daemon = True
        timer.start()
        output = proc.communicate()[0] or ""
        timer.cancel()
        log_path.write_text(redact(output, secrets), encoding="utf-8")
        ok = proc.returncode == 0 and not timer_expired
        detail = "timeout" if timer_expired else f"exit={proc.returncode}"
        return ok, detail

    @staticmethod
    def _kill_proc(proc: subprocess.Popen) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

    def _crash_signature(self, text: str) -> str:
        hits = [pat for pat in CRASH_PATTERNS if pat.lower() in text.lower()]
        return "/".join(hits)

    def _gpu_allows(self, job: Job) -> bool:
        if not job.heavy:
            return True
        if self._active_heavy() >= HEAVY_MAX:
            return False
        gpu = self._gpu()
        if not gpu.get("ok"):
            return False
        if gpu["used_fraction"] >= GPU_USED_FRACTION_MAX:
            return False
        used_gb = gpu["used_mib"] / 1024.0
        total_gb = gpu["total_mib"] / 1024.0
        return used_gb + job.gpu_mem_gb <= total_gb + 1e-6

    def _group_allows(self, job: Job) -> bool:
        if not job.max_parallel_group:
            return True
        return not any(
            item.job.max_parallel_group == job.max_parallel_group for item in self.running.values()
        )

    def _needs_ready(self, job: Job) -> tuple[bool, str]:
        for need in job.needs:
            state = self.state[need]["state"]
            if state != "done":
                return False, f"need:{need}:{state}"
        return True, ""

    def _can_launch(self, job: Job) -> tuple[bool, str]:
        ready, reason = self._needs_ready(job)
        if not ready:
            return False, reason
        if self._aborted_lanes and job.lane in self._aborted_lanes:
            return False, "lane_aborted"
        hours = self.box_hours()
        limit = OPTIONAL_START_LIMIT_HOURS if job.optional else REQUIRED_START_LIMIT_HOURS
        if hours >= limit:
            return False, f"box_hours_limit_{hours:.2f}>={limit:.1f}"
        if not self._group_allows(job):
            return False, "max_parallel_group_busy"
        if not self._gpu_allows(job):
            return False, "gpu_busy"
        if job.heavy:
            if not job.smoke_cmd:
                return False, "preflight_missing_smoke_cmd"
            active = self._active_pids() | {os.getpid(), os.getppid()}
            pf = preflight_kit(
                nvidia_smi=self.nvidia_smi,
                ps_bin=self.ps_bin,
                disk_path=self.disk_path,
                min_disk_free_gb=self.min_disk_free_gb,
                shader_cache_dir=self.shader_cache_dir,
                fresh_gpu=self._active_heavy() == 0,
                active_pids=active,
                require_smoke=True,
                has_smoke=bool(job.smoke_cmd),
            )
            self._last_preflight = {"job": job.id, "time": _utc(), **pf}
            if not pf["ok"]:
                permanent = any(c["permanent"] and not c["ok"] for c in pf["checks"].values())
                return False, "preflight:permanent" if permanent else "preflight:blocked"
        return True, "ok"

    def _launch(self, job: Job, secrets: list[str]) -> None:
        st = self.state[job.id]
        if job.smoke_cmd:
            ok, detail = self._run_smoke(job, self._expand_cmd(job.smoke_cmd, job), secrets)
            self._log(f"preflight smoke job={job.id} ok={ok} {detail}")
            if not ok:
                self._finish_failure(job, reason=f"smoke_failed:{detail}", crash=False)
                return
        st["state"] = "running"
        st["attempts"] += 1
        st["start"] = _utc(self.clock())
        st["end"] = None
        st["exit_code"] = None
        st["reason"] = ""
        log_path = self.logs_dir / f"{job.id}.attempt{st['attempts']}.log"
        st["log"] = str(log_path)
        cmd = self._expand_cmd(job.cmd, job)
        running = self._spawn(job, cmd, log_path, secrets)
        self.running[job.id] = running
        self._log(f"start job={job.id} attempt={st['attempts']} pid={running.pid} cmd={cmd}")
        self._write_status(force=True)

    def _finish_failure(self, job: Job, *, reason: str, crash: bool, exit_code: int | None = None) -> None:
        st = self.state[job.id]
        st["exit_code"] = exit_code
        st["end"] = _utc(self.clock())
        st["reason"] = reason
        retry_limit = min(job.retries, CRASH_RETRY_LIMIT) if crash else job.retries
        if st["retries"] < retry_limit:
            st["retries"] += 1
            st["state"] = "pending"
            st["start"] = None
            st["end"] = None
            st["reason"] = f"retry_after:{reason}"
            self._log(f"retry job={job.id} retries={st['retries']}/{retry_limit} reason={reason}")
        else:
            st["state"] = "failed"
            self._log(f"fail job={job.id} exit={exit_code} reason={reason}")
            if job.on_fail == "abort_lane":
                self._aborted_lanes.add(job.lane)
                self._log(f"abort_lane lane={job.lane} after job={job.id}")
        self._write_status(force=True)

    def _finish_running(self, running: RunningJob) -> None:
        job = running.job
        st = self.state[job.id]
        rc = running.proc.returncode
        running.reader.join(timeout=5)
        self.running.pop(job.id, None)
        log_text = ""
        try:
            log_text = running.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
        signature = self._crash_signature(log_text)
        elapsed = self.clock() - running.started_epoch
        result_ok = self._result_valid(job)
        if rc == 0 and result_ok:
            st["state"] = "done"
            st["exit_code"] = rc
            st["end"] = _utc(self.clock())
            st["reason"] = "ok"
            self._log(f"done job={job.id} elapsed_s={elapsed:.2f}")
            self._write_status(force=True)
            return
        crash = rc in CRASH_EXIT_CODES or bool(signature) or (rc == 0 and not result_ok and bool(signature))
        if rc == 0 and not result_ok:
            reason = "result_missing" if not self._result_path(job).is_file() else "result_invalid"
            crash = bool(signature)
        elif signature:
            reason = f"kit_crash:{signature}"
        else:
            reason = f"exit_{rc}"
        self._finish_failure(job, reason=reason, crash=crash, exit_code=rc)

    def _poll_running(self) -> None:
        for job_id, running in list(self.running.items()):
            proc = running.proc
            rc = proc.poll()
            if rc is None:
                if self.clock() - running.started_epoch > running.job.timeout_s:
                    self._kill_proc(proc)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                    self.running.pop(job_id, None)
                    running.reader.join(timeout=2)
                    self._log(f"timeout job={job_id} timeout_s={running.job.timeout_s}")
                    self._finish_failure(
                        running.job,
                        reason=f"timeout_{running.job.timeout_s:g}s",
                        crash=False,
                        exit_code=proc.returncode,
                    )
                continue
            self._finish_running(running)

    def _terminal(self) -> bool:
        if self.running:
            return False
        return all(self.state[j.id]["state"] in TERMINAL_STATES for j in self.spec.jobs)

    def _finalize_skipped(self) -> None:
        for job in self.spec.jobs:
            st = self.state[job.id]
            if st["state"] != "pending":
                continue
            ready, _ = self._needs_ready(job)
            if not ready:
                continue
            hours = self.box_hours()
            limit = OPTIONAL_START_LIMIT_HOURS if job.optional else REQUIRED_START_LIMIT_HOURS
            if hours >= limit:
                st["state"] = "skipped"
                st["reason"] = f"box_hours_limit_{hours:.2f}>={limit:.1f}"
                st["end"] = _utc(self.clock())
                continue
            if job.when and not evaluate_when(job.when, self.work_dir):
                st["state"] = "skipped"
                st["reason"] = "when_false"
                st["end"] = _utc(self.clock())
                continue
            if job.heavy and not job.smoke_cmd:
                st["state"] = "failed"
                st["reason"] = "preflight_missing_smoke_cmd"
                st["end"] = _utc(self.clock())
                continue
            if job.lane in self._aborted_lanes:
                st["state"] = "aborted"
                st["reason"] = "lane_aborted"
                st["end"] = _utc(self.clock())

    def _mark_dependents_blocked(self) -> None:
        terminal_bad = {j.id for j in self.spec.jobs if self.state[j.id]["state"] in ("failed", "aborted", "skipped")}
        if not terminal_bad:
            return
        changed = True
        while changed:
            changed = False
            for job in self.spec.jobs:
                st = self.state[job.id]
                if st["state"] != "pending":
                    continue
                bad = [n for n in job.needs if self.state[n]["state"] in ("failed", "aborted", "skipped")]
                if bad and not self.running.get(job.id):
                    st["state"] = "skipped"
                    st["reason"] = f"blocked_by:{','.join(bad)}"
                    st["end"] = _utc(self.clock())
                    changed = True

    def run(self, *, max_seconds: float | None = None, poll_s: float = 0.05) -> int:
        secrets = _secret_values()
        started = self.clock()
        self._log(f"runner start queue={self.spec.queue} jobs={len(self.spec.jobs)} work_dir={self.work_dir}")
        self._write_status(force=True)
        try:
            while True:
                if max_seconds is not None and self.clock() - started >= max_seconds:
                    self._log("runner max_seconds reached; leaving state for resume")
                    self._write_status(force=True)
                    return 0
                self._poll_running()
                self._finalize_skipped()
                self._mark_dependents_blocked()
                for job in self.spec.jobs:
                    if self.state[job.id]["state"] != "pending":
                        continue
                    can, reason = self._can_launch(job)
                    if can:
                        self._launch(job, secrets)
                    elif reason.startswith("preflight:permanent"):
                        self._finish_failure(job, reason=reason, crash=False)
                    elif reason.startswith("need:"):
                        continue
                if self._terminal():
                    break
                self._sync_to_r2()
                self._write_status()
                if not self.running:
                    self.sleep(poll_s)
                else:
                    self.sleep(min(poll_s, 0.05))
            self._finalize_skipped()
            self._mark_dependents_blocked()
            self._sync_to_r2(force=True)
            self._write_status(force=True)
            summary = {
                "schema": STATUS_SCHEMA,
                "queue": self.spec.queue,
                "done_at": _utc(self.clock()),
                "jobs": {jid: self.state[jid]["state"] for jid in self.jobs_by_id},
            }
            self.done_path.write_text(redact(json.dumps(summary, indent=2, sort_keys=True) + "\n"), encoding="utf-8")
            self._log(f"QUEUE_DONE written {self.done_path} (machine left powered on)")
            return 0
        except KeyboardInterrupt:
            self._log("interrupted; leaving running jobs marked in status for resume")
            for item in self.running.values():
                self._kill_proc(item.proc)
            self._write_status(force=True)
            return 130

    def status(self) -> dict[str, Any]:
        return json.loads(self.status_path.read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queue", default=str(_REPO_ROOT / "scripts" / "box" / "queue.yaml"))
    ap.add_argument("--work-dir", default=os.environ.get("QUEUE_WORK_DIR", str(_REPO_ROOT / "outputs" / "s21_status" / "queue")))
    ap.add_argument("--status", default=None, help="status JSON path (default: <work-dir>/queue_status.json)")
    ap.add_argument("--nvidia-smi", default=os.environ.get("NVIDIA_SMI_BIN", "nvidia-smi"))
    ap.add_argument("--ps-bin", default=os.environ.get("PS_BIN", "ps"))
    ap.add_argument("--disk-path", default=None)
    ap.add_argument("--min-disk-free-gb", type=float, default=100.0)
    ap.add_argument("--shader-cache-dir", default=None)
    ap.add_argument("--status-interval-s", type=float, default=60.0)
    ap.add_argument("--sync-interval-s", type=float, default=1800.0)
    ap.add_argument("--r2-prefix", default=None)
    ap.add_argument("--checkpoint-dir", action="append", default=None)
    ap.add_argument("--box-start-epoch", type=float, default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true", help="validate queue and print jobs without running")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        runner = QueueRunner(
            args.queue,
            work_dir=args.work_dir,
            status_path=args.status,
            nvidia_smi=args.nvidia_smi,
            ps_bin=args.ps_bin,
            disk_path=args.disk_path,
            min_disk_free_gb=args.min_disk_free_gb,
            shader_cache_dir=args.shader_cache_dir,
            status_interval_s=args.status_interval_s,
            sync_interval_s=args.sync_interval_s,
            r2_prefix=args.r2_prefix,
            checkpoint_dirs=args.checkpoint_dir,
            box_start_epoch=args.box_start_epoch,
        )
    except QueueError as exc:
        print(f"queue_runner: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        for job in runner.spec.jobs:
            print(f"{job.id:20s} needs={','.join(job.needs) or '-'} heavy={int(job.heavy)} "
                  f"group={job.max_parallel_group or '-'} optional={int(job.optional)} on_fail={job.on_fail}")
        return 0
    return runner.run(max_seconds=args.max_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
