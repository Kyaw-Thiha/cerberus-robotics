#!/usr/bin/env python3
"""Unattended box queue runner (pure Python; CPU-testable with fake jobs, nvidia-smi, ps and docker).

One GPU job at a time; resume skips valid results; QUEUE_DONE is uploaded last (no provider key on the box).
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
import uuid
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
CRASH_RETRY_LIMIT = 3
START_DEADLINE_BOX_HOUR = 10.6
STOP_ALL_BOX_HOUR = 10.7
STARTUP_WINDOW_S = 1500
CONTAINER_PREFIX = "cerberus_q_"
SECOND_LANE_PREFIX = "cerberus_lane2_"
MIN_LAUNCH_TRAINING_S = 600.0
MIN_LAUNCH_OTHER_S = 300.0
STATUS_SCHEMA = "cerberus.box.queue_status/1"
CRASH_EXIT_CODES = {75, 134, 137, 139, -6, -9, -11}
CRASH_PATTERNS = (
    "libcarb.tasking", "make_fcontext", "A crash has occurred", "Segmentation fault",
    "core dumped", "LAUNCH_FAIL", "Failed to launch Kit", "Kit launch failed",
)
ALLOWED_ON_FAIL = ("continue", "abort_lane")
TERMINAL_STATES = ("done", "failed", "skipped", "aborted")
DEFAULT_ALLOWED_FIELDS = {
    "id", "cmd", "needs", "needs_finished", "needs_finished_any", "when", "timeout_s", "retries",
    "max_parallel_group", "gpu_mem_gb", "result", "on_fail", "optional", "smoke_cmd",
    "smoke_timeout_s", "stop_by_box_hour", "start_by_box_hour", "min_minutes_left",
    "launch_margin_min",
}
SECRET_ENV_RE = re.compile(r"(^R2_|SECRET|TOKEN|PASSWORD|API_KEY)", re.IGNORECASE)
CONDITION_RE = re.compile(
    r"^(?P<path>[^:]+):(?P<jsonpath>[^<>=!]+?)\s*(?P<op>>=|<=|==|!=|>|<)\s*(?P<value>.+?)\s*$"
)


class QueueError(ValueError):
    """Raised for invalid queue definitions, status files or a held runner lock."""


@dataclass
class Job:
    id: str
    cmd: str
    needs: list[str]
    when: str | list[str] | None
    timeout_s: float
    retries: int
    max_parallel_group: str | None
    gpu_mem_gb: float
    result: str
    on_fail: str
    optional: bool = False
    smoke_cmd: str | None = None
    smoke_timeout_s: float = 600.0
    needs_finished: list[str] = field(default_factory=list)
    needs_finished_any: list[str] = field(default_factory=list)
    stop_by_box_hour: float | None = None
    start_by_box_hour: float | None = None
    min_minutes_left: float = 0.0
    launch_margin_min: float = 0.0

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
    timeout_s: float
    kind: str = "job"
    container_name: str = ""

    @property
    def pid(self) -> int:
        return int(self.proc.pid)


@dataclass
class QueueSpec:
    queue: str
    jobs: list[Job]
    sync: dict[str, Any] = field(default_factory=dict)
    start_deadline_box_hour: float = START_DEADLINE_BOX_HOUR
    stop_all_box_hour: float = STOP_ALL_BOX_HOUR
    requires_go_file: str | None = None


def _utc(epoch: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, UTC).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _parse_utc(text: str) -> float:
    raw = str(text).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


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


def _validate_condition(expr: Any, where: str) -> None:
    if isinstance(expr, list):
        if not expr:
            raise QueueError(f"{where}: when list must be non-empty")
        for item in expr:
            _validate_condition(item, where)
        return
    if not isinstance(expr, str) or not CONDITION_RE.match(expr):
        raise QueueError(
            f"{where}: when must look like 'results/J1.json:setup_ok == true', got {expr!r}"
        )


def _id_list(raw: Any, where: str, field_name: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(n, str) for n in raw):
        raise QueueError(f"{where}: {field_name} must be a list of job ids")
    return list(raw)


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
    needs = _id_list(raw.get("needs", []), where, "needs")
    needs_finished = _id_list(raw.get("needs_finished", []), where, "needs_finished")
    needs_finished_any = _id_list(raw.get("needs_finished_any", []), where, "needs_finished_any")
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
    stop_by_box_hour = raw.get("stop_by_box_hour")
    if stop_by_box_hour is not None and (
        isinstance(stop_by_box_hour, bool) or not isinstance(stop_by_box_hour, (int, float))
        or stop_by_box_hour <= 0
    ):
        raise QueueError(f"{where}: stop_by_box_hour must be > 0")
    start_by_box_hour = raw.get("start_by_box_hour")
    if start_by_box_hour is not None and (
        isinstance(start_by_box_hour, bool) or not isinstance(start_by_box_hour, (int, float))
        or start_by_box_hour <= 0
    ):
        raise QueueError(f"{where}: start_by_box_hour must be > 0")
    min_minutes_left = raw.get("min_minutes_left", 0.0)
    if isinstance(min_minutes_left, bool) or not isinstance(min_minutes_left, (int, float)) or min_minutes_left < 0:
        raise QueueError(f"{where}: min_minutes_left must be >= 0")
    launch_margin_min = raw.get("launch_margin_min", 0.0)
    if (isinstance(launch_margin_min, bool) or not isinstance(launch_margin_min, (int, float))
            or launch_margin_min < 0):
        raise QueueError(f"{where}: launch_margin_min must be >= 0")
    return Job(
        id=job_id,
        cmd=cmd.strip(),
        needs=needs,
        needs_finished=needs_finished,
        needs_finished_any=needs_finished_any,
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
        stop_by_box_hour=float(stop_by_box_hour) if stop_by_box_hour is not None else None,
        start_by_box_hour=float(start_by_box_hour) if start_by_box_hour is not None else None,
        min_minutes_left=float(min_minutes_left),
        launch_margin_min=float(launch_margin_min),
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
        for need in [*job.needs, *job.needs_finished, *job.needs_finished_any]:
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
        for need in [*by_id[node].needs_finished, *by_id[node].needs_finished_any]:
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
    unknown_top = sorted(set(raw) - {"queue", "version", "jobs", "sync",
                                     "start_deadline_box_hour", "stop_all_box_hour",
                                     "requires_go_file"})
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
    deadlines = {}
    for key, default in (("start_deadline_box_hour", START_DEADLINE_BOX_HOUR),
                         ("stop_all_box_hour", STOP_ALL_BOX_HOUR)):
        value = raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise QueueError(f"queue.yaml: {key} must be > 0, got {value!r}")
        deadlines[key] = float(value)
    if deadlines["stop_all_box_hour"] <= deadlines["start_deadline_box_hour"]:
        raise QueueError("queue.yaml: stop_all_box_hour must be after start_deadline_box_hour")
    requires_go = raw.get("requires_go_file")
    if requires_go is not None and (not isinstance(requires_go, str) or not requires_go.strip()):
        raise QueueError("queue.yaml: requires_go_file must be a non-empty path string")
    return QueueSpec(queue=str(raw.get("queue", queue_path.stem)), jobs=jobs, sync=dict(sync),
                     requires_go_file=requires_go, **deadlines)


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


def _parse_target(raw: str) -> Any:
    # A quoted string is a literal string ('MEASURED'), not JSON.
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def evaluate_when(
    expr: str | list[str] | None, work_dir: str | Path, log=None
) -> bool:
    if not expr:
        return True
    if isinstance(expr, list):
        return all(evaluate_when(item, work_dir, log=log) for item in expr)
    match = CONDITION_RE.match(expr)
    if not match:
        raise QueueError(f"invalid when expression {expr!r}")
    rel = match.group("path").strip()
    path = Path(rel) if Path(rel).is_absolute() else Path(work_dir) / rel
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        if log:
            log(f"when false {expr!r}: cannot read {path}: {exc}")
        return False
    except ValueError as exc:
        if log:
            log(f"when false {expr!r}: invalid json in {path}: {exc}")
        return False
    found, actual = _resolve_json_path(doc, match.group("jsonpath"))
    if not found:
        if log:
            log(f"when false {expr!r}: path {match.group('jsonpath')!r} missing in {path}")
        return False
    target = _parse_target(match.group("value").strip())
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


def query_driver(nvidia_smi: str = "nvidia-smi") -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": redact(f"driver query failed: {exc}")}
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines or not re.match(r"^\d", lines[0]):
        return {"ok": False, "error": redact(f"driver query exit {proc.returncode}: {proc.stderr[:200]}")}
    return {"ok": True, "version": lines[0]}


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
        if SECOND_LANE_PREFIX in row["cmd"]:  # the docker client of a live side lane
            continue
        if STALE_KIT_RE.search(row["cmd"]):
            stale.append(row)
    return stale


def list_running_containers(docker_bin: str = "docker") -> list[str]:
    try:
        proc = subprocess.run([docker_bin, "ps", "--format", "{{.Names}}"], capture_output=True,
                              text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def active_container_pids(docker_bin: str, names: list[str]) -> set[int]:
    pids: set[int] = set()
    for name in names:
        try:
            proc = subprocess.run([docker_bin, "inspect", "-f", "{{.State.Pid}}", name],
                                  capture_output=True, text=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        raw = proc.stdout.strip()
        if proc.returncode == 0 and raw.isdigit() and int(raw) > 0:
            pids.add(int(raw))
    return pids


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
    active_containers: set[str] | None = None,
    docker_bin: str = "docker",
    require_smoke: bool = True,
    has_smoke: bool = True,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    gpu = query_gpu(nvidia_smi)
    limit = GPU_IDLE_FRACTION_MAX if fresh_gpu else GPU_USED_FRACTION_MAX
    gpu_ok = bool(gpu.get("ok")) and gpu["used_fraction"] < limit
    checks["nvidia_smi"] = {
        "ok": gpu_ok,
        "detail": gpu.get("error") or f"used_fraction={gpu['used_fraction']:.4f} limit={limit:.2f}",
        "permanent": False,
    }
    driver = query_driver(nvidia_smi)
    checks["driver"] = {
        "ok": bool(driver.get("ok")),
        "detail": driver.get("error") or f"driver={driver['version']}",
        "permanent": False,
    }
    active = set(active_containers or set())
    names = list_running_containers(docker_bin)
    lane2_containers = [n for n in names if n.startswith(SECOND_LANE_PREFIX)]
    stale_containers = [n for n in names if n.startswith(CONTAINER_PREFIX) and n not in active]
    checks["no_stale_containers"] = {
        "ok": not stale_containers,
        "detail": "clean" if not stale_containers else f"{len(stale_containers)} stale: "
        + ", ".join(stale_containers[:3]),
        "permanent": False,
    }
    exclude = set(active_pids or set())
    if active_containers:
        exclude |= active_container_pids(docker_bin, sorted(active_containers))
    if lane2_containers:
        # Live second-lane J3b container and its process tree are not stale litter.
        exclude |= active_container_pids(docker_bin, sorted(lane2_containers))
    stale = find_stale_kit_processes(ps_bin, exclude_pids=exclude)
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
    cache_path = Path(os.path.expanduser(str(shader_cache_dir)))
    cache_ok = cache_path.is_dir()
    if cache_ok:
        try:
            entries = sum(1 for _ in cache_path.iterdir())
            cache_detail = f"{cache_path} entries={entries}" + (" (cold)" if entries == 0 else "")
        except OSError as exc:
            cache_detail = f"{cache_path} entries=unknown ({exc})"
    else:
        cache_detail = f"{cache_path} missing"
    checks["shader_cache"] = {"ok": cache_ok, "detail": cache_detail, "permanent": False}
    smoke_ok = bool(has_smoke) or not require_smoke
    checks["smoke_run"] = {
        "ok": smoke_ok,
        "detail": "configured" if has_smoke else "missing smoke_cmd for Kit job",
        "permanent": bool(require_smoke and not has_smoke),
    }
    ok = all(item["ok"] for item in checks.values())
    return {"ok": ok, "checks": checks, "gpu": gpu,
            "second_lane_containers": lane2_containers}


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
        docker_bin: str = "docker",
        disk_path: str | Path | None = None,
        min_disk_free_gb: float = 60.0,
        shader_cache_dir: str | Path | None = None,
        status_interval_s: float = 60.0,
        sync_interval_s: float = 1800.0,
        checkpoint_sync_interval_s: float = 900.0,
        r2_prefix: str | None = None,
        r2_timeout_s: float = 600.0,
        r2_done_timeout_s: float = 60.0,
        done_upload_retries: int = 3,
        done_upload_retry_wait_s: float = 1.0,
        checkpoint_dirs: list[str | Path] | None = None,
        box_start_epoch: float | None = None,
        box_created: str | None = None,
        min_launch_training_s: float = MIN_LAUNCH_TRAINING_S,
        min_launch_other_s: float = MIN_LAUNCH_OTHER_S,
        clock=time.time,
        sleep=time.sleep,
    ) -> None:
        self.spec = load_queue(queue_path)
        self.start_deadline_box_hour = self.spec.start_deadline_box_hour
        self.stop_all_box_hour = self.spec.stop_all_box_hour
        self.queue_path = Path(queue_path)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir = self.work_dir / "results"
        self.logs_dir = Path(logs_dir) if logs_dir else self.work_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = Path(status_path) if status_path else self.work_dir / "queue_status.json"
        self.done_path = self.work_dir / "QUEUE_DONE"
        self.lock_path = self.work_dir / "queue_runner.lock"
        self.nvidia_smi = nvidia_smi
        self.ps_bin = ps_bin
        self.docker_bin = docker_bin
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
        self.checkpoint_sync_interval_s = float(checkpoint_sync_interval_s)
        self.r2_prefix = r2_prefix if r2_prefix is not None else str(
            self.spec.sync.get("r2_prefix", "s22/box_a")
        )
        self.r2_timeout_s = float(r2_timeout_s)
        self.r2_done_timeout_s = float(r2_done_timeout_s)
        self.done_upload_retries = max(1, int(done_upload_retries))
        self.done_upload_retry_wait_s = max(0.0, float(done_upload_retry_wait_s))
        cp_raw = checkpoint_dirs if checkpoint_dirs is not None else self.spec.sync.get("checkpoint_dirs", [])
        if isinstance(cp_raw, str):
            cp_raw = [cp_raw]
        self.checkpoint_dirs = [Path(os.path.expanduser(str(p))) for p in cp_raw]
        self.clock = clock
        self.sleep = sleep
        self.min_launch_training_s = float(min_launch_training_s)
        self.min_launch_other_s = float(min_launch_other_s)
        prior = self._read_status_file()
        self.box_start_epoch = self._resolve_box_start(box_start_epoch, box_created, prior)
        self.box_created_iso = _utc(self.box_start_epoch)
        self._prior_run_id = str(prior.get("run_id")) if isinstance(prior, dict) and prior.get("run_id") else None
        self.run_id = self._prior_run_id or uuid.uuid4().hex[:12]
        self.running: dict[str, RunningJob] = {}
        self.smokes: dict[str, RunningJob] = {}
        self.smoke_state: dict[str, str] = {}
        self.jobs_by_id = {j.id: j for j in self.spec.jobs}
        self.state = self._load_or_init_state(prior)
        self._last_status_write = 0.0
        now = float(self.clock())
        self._last_sync = now
        self._last_ckpt_sync = now
        self._last_sync_at: str | None = None
        self._last_sync_ok: bool | None = None
        self._force_sync = False
        self._last_preflight: dict[str, Any] | None = None
        self._aborted_lanes: set[str] = set()
        self._when_logged: set[tuple[str, str]] = set()
        self._stopping = False
        self._lock_held = False
        self._done_written = False

    def _required_go_file_error(self) -> str | None:
        """None when the queue's hand-written go file exists and is valid; else an error string."""
        raw = self.spec.requires_go_file
        if not raw:
            return None
        import yaml

        from scripts.box import s27_rules

        path = Path(raw).expanduser()
        if not path.is_absolute():
            repo = Path(__file__).resolve().parents[2]
            for base in (Path.cwd(), repo, self.work_dir):
                candidate = base / path
                if candidate.is_file():
                    path = candidate
                    break
        ladder_yaml = Path(__file__).with_name("ladder.yaml")
        try:
            config = yaml.safe_load(ladder_yaml.read_text(encoding="utf-8")) or {}
        except OSError as exc:
            return f"cannot read ladder config {ladder_yaml}: {exc}"
        defaults = {}
        for kind in ("joint", "separate"):
            lane = ((config.get("training") or {}).get("lanes") or {}).get(kind) or {}
            defaults[kind] = {
                "card": lane.get("card"),
                "fallback_card": lane.get("fallback_card"),
                "fallback_checkpoint": lane.get("fallback_checkpoint"),
            }
        if not path.is_file():
            return f"go file missing: {path}"
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            return f"go file unreadable: {exc}"
        check = s27_rules.validate_go_file(doc, list(config.get("skills") or []), defaults)
        if not check.get("valid"):
            return "go file invalid: " + "; ".join(check.get("errors") or [])
        return None

    def _resolve_box_start(
        self, override: float | None, box_created: str | None, prior: dict[str, Any] | None
    ) -> float:
        if override is not None:
            return float(override)
        if box_created:
            try:
                return _parse_utc(box_created)
            except ValueError as exc:
                raise QueueError(f"--box-created is not an ISO time: {box_created!r}") from exc
        for env_name in ("BOX_CREATED", "BOX_START_EPOCH"):
            env = os.environ.get(env_name)
            if env:
                try:
                    return _parse_utc(env) if env_name == "BOX_CREATED" else float(env)
                except ValueError:
                    pass
        if isinstance(prior, dict) and isinstance(prior.get("box_start_epoch"), (int, float)):
            return float(prior["box_start_epoch"])
        return float(self.clock())

    def _read_status_file(self) -> dict[str, Any] | None:
        if not self.status_path.is_file():
            return None
        try:
            data = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _result_path(self, job: Job) -> Path:
        p = Path(job.result)
        return p if p.is_absolute() else self.work_dir / p

    def _result_doc(self, job: Job) -> dict[str, Any] | None:
        path = self._result_path(job)
        if not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return doc if isinstance(doc, dict) else None

    def _result_valid(self, job: Job) -> bool:
        doc = self._result_doc(job)
        if doc is None:
            return False
        if doc.get("job") != job.id:
            return False
        if doc.get("run_id") != self.run_id:
            return False
        status = doc.get("status")
        return isinstance(status, str) and status != "FAILED"

    def _load_or_init_state(self, prior: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
        if prior is None:
            prior = self._read_status_file()
        prior_jobs = prior.get("jobs", {}) if isinstance(prior, dict) else {}
        jobs: dict[str, dict[str, Any]] = {}
        for job in self.spec.jobs:
            old = prior_jobs.get(job.id, {}) if isinstance(prior_jobs, dict) else {}
            if not isinstance(old, dict):
                old = {}
            state = old.get("state", "pending")
            if state not in ("pending", "running", "done", "failed", "skipped", "aborted"):
                state = "pending"
            start_epoch = old.get("start_epoch")
            elapsed_s = float(old.get("elapsed_s", 0.0) or 0.0)
            if state == "running":
                # A result newer than the interrupted start means the job finished before the crash.
                rpath = self._result_path(job)
                mtime = rpath.stat().st_mtime if rpath.is_file() else None
                if (
                    self._result_valid(job)
                    and isinstance(start_epoch, (int, float))
                    and mtime is not None and mtime >= float(start_epoch)
                ):
                    state = "done"
                else:
                    state = "pending"
                    # A killed runner must not hand the retry a full budget again.
                    if isinstance(start_epoch, (int, float)):
                        elapsed_s += max(0.0, float(self.clock()) - float(start_epoch))
            elif state == "done" and not self._result_valid(job):
                state = "pending"
            elif state in ("skipped", "aborted"):
                state = "pending"  # re-evaluate conditions/lanes on resume
            elif state == "failed":
                # A fresh resume gives a failed job another full attempt budget.
                state = "pending"
            jobs[job.id] = {
                "state": state,
                "attempts": int(old.get("attempts", 0)) if isinstance(old.get("attempts"), int) else 0,
                "retries": int(old.get("retries", 0)) if isinstance(old.get("retries"), int) else 0,
                "start": old.get("start"),
                "start_epoch": start_epoch,
                "end": old.get("end"),
                "exit_code": old.get("exit_code"),
                "reason": old.get("reason", ""),
                "log": old.get("log"),
                "result": job.result,
                "elapsed_s": elapsed_s,
                "blocked_since_epoch": old.get("blocked_since_epoch"),
                "blocked_cleaned": bool(old.get("blocked_cleaned", False)),
            }
        return jobs

    def box_hours(self) -> float:
        return max(0.0, (self.clock() - self.box_start_epoch) / 3600.0)

    def _active_heavy(self) -> int:
        return sum(1 for item in self.running.values() if item.kind == "job" and item.job.heavy)

    def _lane2_live(self) -> bool:
        return any(
            name.startswith(SECOND_LANE_PREFIX) for name in list_running_containers(self.docker_bin)
        )

    def _second_lane_state_paths(self) -> list[Path]:
        return [
            self.work_dir / "runs" / "J3a" / "second_lane_state.json",
            self.work_dir / "runs" / "J2" / "second_lane_state.json",
        ]

    def _stop_second_lane(self) -> dict[str, Any] | None:
        existing = [p for p in self._second_lane_state_paths() if p.is_file()]
        if not existing and not self._lane2_live():
            return None
        try:
            from scripts.box import second_lane
        except Exception as exc:  # noqa: BLE001 - best effort teardown
            return {"ok": False, "error": str(exc)}
        state_doc = {}
        for path in existing:
            try:
                state_doc = json.loads(path.read_text(encoding="utf-8"))
                break
            except (OSError, ValueError):
                continue
        helper_pid = state_doc.get("helper_pid") if isinstance(state_doc, dict) else None
        stopped_helper = second_lane.stop_helper(helper_pid) if helper_pid else False
        old_rel = os.environ.get("CERBERUS_LANE_STATE_REL")
        if existing and existing[0] != self._second_lane_state_paths()[0]:
            os.environ["CERBERUS_LANE_STATE_REL"] = str(
                existing[0].relative_to(self.work_dir).as_posix()
            )
        try:
            cleanup = second_lane.stop_running(self.work_dir, grace_s=60.0)
        except Exception as exc:  # noqa: BLE001
            cleanup = {"ok": False, "error": str(exc)}
        finally:
            if old_rel is None:
                os.environ.pop("CERBERUS_LANE_STATE_REL", None)
            else:
                os.environ["CERBERUS_LANE_STATE_REL"] = old_rel
        self._log(f"second lane stop at queue end helper_stopped={stopped_helper} "
                  f"clean={cleanup.get('clean') if isinstance(cleanup, dict) else None}")
        return {"helper_stopped": stopped_helper, "cleanup": cleanup}

    def _active_pids(self) -> set[int]:
        return {item.pid for item in self.running.values()} | {item.pid for item in self.smokes.values()}

    def _second_lane_state_pids(self) -> set[int]:
        """Helper/J3b process roots recorded by the live second lane (never stale litter)."""
        pids: set[int] = set()
        for path in self._second_lane_state_paths():
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict):
                continue
            for key in ("helper_pid", "j3b_pid"):
                val = doc.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    pids.add(val)
        return pids

    def _active_containers(self) -> set[str]:
        return {
            item.container_name
            for item in list(self.running.values()) + list(self.smokes.values())
            if item.container_name
        }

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
            "run_id": self.run_id,
            "queue_path": str(self.queue_path),
            "updated_at": _utc(now),
            "box_start_epoch": self.box_start_epoch,
            "box_created": self.box_created_iso,
            "box_hours": round(self.box_hours(), 4),
            "gpu": gpu,
            "disk_free_gb": None if free is None else round(free, 3),
            "r2_last_sync": self._last_sync_at,
            "r2_last_sync_ok": self._last_sync_ok,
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

    def _upload_dir(self, local: Path, remote_prefix: str, *, check: bool = False,
                    timeout_s: float | None = None):
        from scripts.box_a import r2_transfer

        return r2_transfer.upload(
            local, remote_prefix, check=check,
            timeout_s=self.r2_timeout_s if timeout_s is None else float(timeout_s),
        )

    def _r2_call_timeout_s(self, base_timeout_s: float, *, allow_after_stop_hour: bool = False) -> float:
        """Cap an R2 call at the time left before the box stop hour (unless it is the final done upload)."""
        remaining = (self.box_start_epoch + self.stop_all_box_hour * 3600.0) - self.clock()
        if remaining <= 0.0 and allow_after_stop_hour:
            return float(base_timeout_s)
        return max(0.0, min(float(base_timeout_s), remaining))

    def _sync_to_r2(self, *, full: bool, force: bool = False) -> bool:
        now = self.clock()
        if full:
            if not force and now - self._last_sync < self.sync_interval_s:
                return True
            self._last_sync = now
            self._last_ckpt_sync = now
        else:
            if not force and now - self._last_ckpt_sync < self.checkpoint_sync_interval_s:
                return True
            self._last_ckpt_sync = now
        sources: list[tuple[str, Path]] = []
        if full:
            sources.extend([("results", self.results_dir), ("logs", self.logs_dir)])
        for i, path in enumerate(self.checkpoint_dirs):
            sources.append((f"checkpoints/{path.name or f'ckpt{i}'}", path))
        ok = True
        details: list[str] = []
        for name, local in sources:
            if not local.exists():
                continue
            remote = f"{self.r2_prefix.strip('/')}/{name}" if self.r2_prefix else name
            timeout_s = self._r2_call_timeout_s(self.r2_timeout_s)
            if timeout_s <= 0.0:
                ok = False
                details.append(f"{name}:skipped(no time before stop hour)")
                continue
            try:
                self._upload_dir(local, remote, timeout_s=timeout_s)
                details.append(f"{name}:ok")
            except Exception as exc:  # noqa: BLE001 - sync failure must never stop a job
                ok = False
                details.append(f"{name}:failed({redact(str(exc))[:160]})")
        self._last_sync_at = _utc(now)
        self._last_sync_ok = ok
        if details:
            line = redact(f"[queue] r2 sync prefix={self.r2_prefix}: " + ", ".join(details))
            with (self.logs_dir / "queue.log").open("a", encoding="utf-8") as fh:
                fh.write(f"{_utc(now)} {line}\n")
        return ok

    def _log(self, message: str) -> None:
        line = redact(f"[queue {_utc()}] {message}")
        print(line, flush=True)
        with (self.logs_dir / "queue.log").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _expand_cmd(self, cmd: str, job: Job, *, max_minutes: float | None = None) -> str:
        text = (
            cmd.replace("{work_dir}", str(self.work_dir))
            .replace("{result}", str(self._result_path(job)))
            .replace("{job_id}", job.id)
            .replace("{run_id}", self.run_id)
        )
        if max_minutes is not None:
            text = text.replace("{max_minutes}", f"{max_minutes:.3f}")
        return text

    def _job_env(self, job: Job, attempt: int, container_name: str, max_minutes: float | None) -> dict[str, str]:
        allowed = {
            "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TERM", "SHELL",
            "PYTHONPATH", "VIRTUAL_ENV",
        }
        env = {k: v for k, v in os.environ.items() if k in allowed}
        # CERBERUS_* config is needed by the box jobs; R2_*/secret variables never reach them.
        for key, value in os.environ.items():
            if key.startswith("CERBERUS_") and not SECRET_ENV_RE.search(key):
                env[key] = value
        env.update({
            "QUEUE_WORK_DIR": str(self.work_dir),
            "QUEUE_RESULT_DIR": str(self.work_dir / "results"),
            "QUEUE_RESULT_FILE": str(self._result_path(job)),
            "QUEUE_JOB_ID": job.id,
            "QUEUE_RUN_ID": self.run_id,
            "QUEUE_ATTEMPT": str(attempt),
            "QUEUE_CONTAINER_NAME": container_name,
            "QUEUE_BOX_CREATED": self.box_created_iso,
            "QUEUE_BOX_HOURS": f"{self.box_hours():.4f}",
            "CERBERUS_CONTAINER_NAME": container_name,
            "CERBERUS_STARTUP_WINDOW_S": str(STARTUP_WINDOW_S),
        })
        if max_minutes is not None:
            env["QUEUE_MAX_MINUTES"] = f"{max_minutes:.3f}"
        return env

    def _container_name(self, job: Job, attempt: int) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", job.id)
        return f"{CONTAINER_PREFIX}{self.run_id[:6]}_{safe}_a{attempt}"[:120]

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

    def _spawn_common(
        self, job: Job, cmd: str, log_path: Path, secrets: list[str], *, kind: str,
        attempt: int, timeout_s: float, container_name: str, max_minutes: float | None,
    ) -> RunningJob:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        header = redact(f"[{kind} {job.id}] attempt {attempt} cmd={cmd}\n", secrets)
        log_path.write_text(header, encoding="utf-8")
        env = self._job_env(job, attempt, container_name, max_minutes)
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
        reader = self._start_reader(proc, log_path, secrets)
        return RunningJob(job, proc, log_path, self.clock(), attempt, reader, timeout_s,
                          kind=kind, container_name=container_name)

    def _effective_deadline_hour(self, job: Job) -> float:
        return job.stop_by_box_hour if job.stop_by_box_hour is not None else self.start_deadline_box_hour

    def _min_launch_s(self, job: Job) -> float:
        return self.min_launch_training_s if job.launch_margin_min > 0 else self.min_launch_other_s

    def _remaining_budget_s(self, job: Job) -> float:
        used = float(self.state[job.id].get("elapsed_s", 0.0) or 0.0)
        return max(0.0, job.timeout_s - used)

    def _available_s(self, job: Job) -> float:
        left = max(0.0, (self._effective_deadline_hour(job) - self.box_hours()) * 3600.0)
        return min(self._remaining_budget_s(job), left)

    def _job_max_minutes(self, job: Job) -> float | None:
        if job.stop_by_box_hour is None and job.launch_margin_min <= 0:
            return None
        minutes = self._available_s(job) / 60.0 - job.launch_margin_min
        return minutes if minutes > 0 else None

    def _launch(self, job: Job, secrets: list[str]) -> None:
        st = self.state[job.id]
        st["state"] = "running"
        st["attempts"] += 1
        st["start_epoch"] = float(self.clock())
        st["start"] = _utc(st["start_epoch"])
        st["end"] = None
        st["exit_code"] = None
        st["reason"] = ""
        log_path = self.logs_dir / f"{job.id}.attempt{st['attempts']}.log"
        st["log"] = str(log_path)
        max_minutes = self._job_max_minutes(job)
        cmd = self._expand_cmd(job.cmd, job, max_minutes=max_minutes)
        timeout_s = max(1.0, self._available_s(job))
        st["blocked_since_epoch"] = None
        st["blocked_cleaned"] = False
        container = self._container_name(job, st["attempts"])
        running = self._spawn_common(
            job, cmd, log_path, secrets, kind="job", attempt=st["attempts"],
            timeout_s=timeout_s, container_name=container, max_minutes=max_minutes,
        )
        self.running[job.id] = running
        self._log(f"start job={job.id} attempt={st['attempts']} pid={running.pid} "
                  f"container={container} timeout_s={timeout_s:.0f} cmd={cmd}")
        self._write_status(force=True)

    def _start_smoke(self, job: Job, secrets: list[str]) -> None:
        assert job.smoke_cmd is not None
        st = self.state[job.id]
        attempt = st["attempts"] + 1
        log_path = self.logs_dir / f"{job.id}.smoke.log"
        cmd = self._expand_cmd(job.smoke_cmd, job)
        container = self._container_name(job, attempt)
        running = self._spawn_common(
            job, cmd, log_path, secrets, kind="smoke", attempt=attempt,
            timeout_s=job.smoke_timeout_s, container_name=container, max_minutes=None,
        )
        self.smokes[job.id] = running
        self._log(f"smoke start job={job.id} pid={running.pid} container={container} "
                  f"timeout_s={job.smoke_timeout_s:.0f} cmd={cmd}")
        self._write_status(force=True)

    def _finish_smoke(self, running: RunningJob) -> None:
        job = running.job
        self.smokes.pop(job.id, None)
        rc = running.proc.returncode
        running.reader.join(timeout=5)
        try:
            log_text = running.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
        signature = self._crash_signature(log_text)
        elapsed = self.clock() - running.started_epoch
        if rc == 0:
            self.smoke_state[job.id] = "ok"
            self._log(f"smoke ok job={job.id} elapsed_s={elapsed:.2f}")
            return
        self.smoke_state[job.id] = "failed"
        crash = rc in CRASH_EXIT_CODES or bool(signature)
        reason = f"smoke_failed:kit_crash:{signature}" if signature else f"smoke_failed:exit_{rc}"
        self._finish_failure(job, reason=reason, crash=crash, exit_code=rc)

    def _finish_failure(self, job: Job, *, reason: str, crash: bool, exit_code: int | None = None) -> None:
        self._force_sync = True
        st = self.state[job.id]
        st["exit_code"] = exit_code
        st["end"] = _utc(self.clock())
        st["reason"] = reason
        retry_limit = min(job.retries, CRASH_RETRY_LIMIT) if crash else job.retries
        budget_ok = self._remaining_budget_s(job) >= self._min_launch_s(job)
        if st["retries"] < retry_limit and budget_ok:
            st["retries"] += 1
            st["state"] = "pending"
            st["start"] = None
            st["start_epoch"] = None
            st["end"] = None
            st["reason"] = f"retry_after:{reason}"
            self.smoke_state.pop(job.id, None)
            self._log(f"retry job={job.id} retries={st['retries']}/{retry_limit} "
                      f"budget_left_s={self._remaining_budget_s(job):.0f} reason={reason}")
            if job.heavy:
                self._cleanup_leftovers()
        else:
            if st["retries"] < retry_limit and not budget_ok:
                reason = f"timeout_budget_exhausted_after:{reason}"
                st["reason"] = reason
            st["state"] = "failed"
            self._log(f"fail job={job.id} exit={exit_code} reason={reason}")
            if job.on_fail == "abort_lane":
                self._aborted_lanes.add(job.lane)
                self._log(f"abort_lane lane={job.lane} after job={job.id}")
        self._force_sync = True
        self._write_status(force=True)

    def _apply_upload_check(self, job: Job) -> None:
        """Run an upload check requested by a job result and record queue_ok (R2 env stays in the runner)."""
        path = self._result_path(job)
        doc = self._result_doc(job)
        if not isinstance(doc, dict) or not isinstance(doc.get("upload_check"), str):
            return
        probe = Path(doc["upload_check"])
        if not probe.is_absolute():
            probe = self.work_dir / probe
        ok = False
        try:
            remote = f"{self.r2_prefix.strip('/')}/upload_check/{probe.name}"
            self._upload_dir(probe, remote, check=True)
            ok = True
        except Exception as exc:  # noqa: BLE001 - a failed upload check sets queue_ok false
            self._log(f"upload_check failed job={job.id}: {redact(str(exc))[:200]}")
        doc["queue_ok"] = ok
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        self._log(f"upload_check job={job.id} path={probe.name} ok={ok}")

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
        st["elapsed_s"] = float(st.get("elapsed_s", 0.0) or 0.0) + max(0.0, elapsed)
        result_ok = self._result_valid(job)
        if rc == 0 and result_ok:
            self._apply_upload_check(job)
            st["state"] = "done"
            st["exit_code"] = rc
            st["end"] = _utc(self.clock())
            st["reason"] = "ok"
            self._log(f"done job={job.id} elapsed_s={elapsed:.2f}")
            self._force_sync = True
            self._write_status(force=True)
            return
        crash = rc in CRASH_EXIT_CODES or bool(signature)
        if rc == 0 and not result_ok:
            doc = self._result_doc(job)
            if doc is None:
                reason = "result_missing" if not self._result_path(job).is_file() else "result_invalid"
            elif doc.get("job") != job.id:
                reason = "result_wrong_job"
            elif doc.get("run_id") != self.run_id:
                reason = "result_wrong_run_id"
            else:
                reason = "result_status_failed"
            crash = crash or bool(signature)
        elif signature:
            reason = f"kit_crash:{signature}"
        else:
            reason = f"exit_{rc}"
        self._finish_failure(job, reason=reason, crash=crash, exit_code=rc)

    def _kill_container(self, name: str) -> None:
        if not name:
            return
        names = {name}
        names.update(n for n in list_running_containers(self.docker_bin)
                     if n.startswith(name + "_"))
        for container in sorted(names):
            try:
                subprocess.run([self.docker_bin, "kill", container], capture_output=True, text=True,
                               timeout=30, check=False)
            except (OSError, subprocess.SubprocessError):
                pass

    def _kill(self, running: RunningJob) -> None:
        # Stop the named container first so docker run's client dying cannot leave it running.
        self._kill_container(running.container_name)
        self._kill_proc(running.proc)
        try:
            running.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        self._kill_container(running.container_name)

    @staticmethod
    def _kill_proc(proc: subprocess.Popen) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

    def _cleanup_leftovers(self) -> None:
        active = self._active_containers()
        running = list_running_containers(self.docker_bin)
        lane2 = [n for n in running if n.startswith(SECOND_LANE_PREFIX)]
        for name in running:
            if name.startswith(CONTAINER_PREFIX) and name not in active:
                self._kill_container(name)
                try:
                    subprocess.run([self.docker_bin, "rm", "-f", name], capture_output=True,
                                   text=True, timeout=30, check=False)
                except (OSError, subprocess.SubprocessError):
                    pass
        exclude = self._active_pids() | self._second_lane_state_pids() | {os.getpid(), os.getppid()}
        if self._active_containers():
            exclude |= active_container_pids(self.docker_bin, sorted(active))
        if lane2:
            # Never clean the live second-lane J3b container or its process tree.
            exclude |= active_container_pids(self.docker_bin, sorted(lane2))
        for row in find_stale_kit_processes(self.ps_bin, exclude_pids=exclude):
            try:
                os.kill(int(row["pid"]), signal.SIGKILL)
                self._log(f"killed leftover pid={row['pid']}")
            except (OSError, ValueError):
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
        busy = any(
            item.kind == "job" and item.job.max_parallel_group == job.max_parallel_group
            for item in self.running.values()
        )
        return not busy

    def _finished(self, job_id: str) -> bool:
        st = self.state[job_id]
        if st["state"] in ("done", "failed"):
            return True
        return st["state"] in ("skipped", "aborted") and st.get("attempts", 0) > 0

    def _needs_ready(self, job: Job) -> tuple[bool, str]:
        for need in job.needs:
            state = self.state[need]["state"]
            if state != "done":
                return False, f"need:{need}:{state}"
        for need in job.needs_finished:
            if not self._finished(need):
                return False, f"need_finished:{need}:{self.state[need]['state']}"
        if job.needs_finished_any and not any(self._finished(n) for n in job.needs_finished_any):
            return False, "need_finished_any:" + ",".join(
                f"{n}:{self.state[n]['state']}" for n in job.needs_finished_any
            )
        return True, ""

    def _deadline_blocked(self, job: Job) -> str | None:
        hours = self.box_hours()
        if job.start_by_box_hour is not None and hours >= job.start_by_box_hour:
            return f"box_start_by_{job.start_by_box_hour:g}_hours"
        deadline = self._effective_deadline_hour(job)
        if hours >= deadline:
            return f"box_hours_limit_{hours:.2f}>={deadline:.1f}"
        if job.min_minutes_left > 0 and (deadline - hours) * 60.0 < job.min_minutes_left:
            return f"box_min_minutes_left_{(deadline - hours) * 60.0:.0f}<{job.min_minutes_left:.0f}"
        budget_left = self._remaining_budget_s(job)
        min_launch = self._min_launch_s(job)
        if budget_left < min_launch:
            return f"timeout_budget_left_{budget_left / 60.0:.0f}m<{min_launch / 60.0:.0f}m"
        if job.stop_by_box_hour is None and hours + budget_left / 3600.0 > deadline + 1e-9:
            return (f"cannot_end_before_box_hour_{deadline:.1f} "
                    f"({hours + budget_left / 3600.0:.2f})")
        available = self._available_s(job)
        if available < min_launch:
            return f"under_min_launch_min_{available / 60.0:.0f}"
        if job.launch_margin_min > 0 and available / 60.0 <= job.launch_margin_min:
            return f"under_min_launch_min_{available / 60.0:.1f}_margin_{job.launch_margin_min:g}"
        return None

    def _can_launch(self, job: Job) -> tuple[bool, str]:
        ready, reason = self._needs_ready(job)
        if not ready:
            return False, reason
        if self._aborted_lanes and job.lane in self._aborted_lanes:
            return False, "lane_aborted"
        blocked = self._deadline_blocked(job)
        if blocked:
            return False, blocked
        if not self._group_allows(job):
            return False, "max_parallel_group_busy"
        if not self._gpu_allows(job):
            return False, "gpu_busy"
        if job.heavy:
            active = self._active_pids() | self._second_lane_state_pids() | {os.getpid(), os.getppid()}
            pf = preflight_kit(
                nvidia_smi=self.nvidia_smi,
                ps_bin=self.ps_bin,
                docker_bin=self.docker_bin,
                disk_path=self.disk_path,
                min_disk_free_gb=self.min_disk_free_gb,
                shader_cache_dir=self.shader_cache_dir,
                fresh_gpu=self._active_heavy() == 0 and not self._lane2_live(),
                active_pids=active,
                active_containers=self._active_containers(),
                require_smoke=False,
                has_smoke=True,
            )
            self._last_preflight = {"job": job.id, "time": _utc(), **pf}
            if not pf["ok"]:
                permanent = any(c["permanent"] and not c["ok"] for c in pf["checks"].values())
                return False, "preflight:permanent" if permanent else "preflight:blocked"
            if job.smoke_cmd and self.smoke_state.get(job.id) != "ok":
                if job.id in self.smokes:
                    return False, "smoke_running"
                return True, "needs_smoke"
        return True, "ok"

    def _note_preflight_blocked(self, job: Job) -> None:
        st = self.state[job.id]
        now = self.clock()
        since = st.get("blocked_since_epoch")
        if not isinstance(since, (int, float)):
            since = now
            st["blocked_since_epoch"] = now
            st["blocked_cleaned"] = False
            checks = (self._last_preflight or {}).get("checks", {})
            failing = "; ".join(f"{k}: {c['detail']}" for k, c in checks.items() if not c["ok"])
            self._log(f"preflight blocked job={job.id} ({failing}); timer starts")
            return
        waited = now - float(since)
        if waited >= 1200.0:
            st["retries"] = job.retries
            self._finish_failure(job, reason="preflight_blocked_20min", crash=False)
        elif waited >= 600.0 and not st.get("blocked_cleaned"):
            st["blocked_cleaned"] = True
            self._log(f"preflight blocked job={job.id} for {waited / 60.0:.0f} min; cleaning leftovers")
            self._cleanup_leftovers()

    def _when_ready(self, job: Job) -> bool:
        ready, _ = self._needs_ready(job)
        return ready

    def _terminal(self) -> bool:
        if self.running or self.smokes:
            return False
        return all(self.state[j.id]["state"] in TERMINAL_STATES for j in self.spec.jobs)

    def _skip(self, job: Job, reason: str, *, state: str = "skipped") -> None:
        st = self.state[job.id]
        st["state"] = state
        st["reason"] = reason
        st["end"] = _utc(self.clock())
        self._log(f"{state} job={job.id} reason={reason}")

    def _finalize_skipped(self) -> None:
        for job in self.spec.jobs:
            st = self.state[job.id]
            if st["state"] != "pending" or job.id in self.running or job.id in self.smokes:
                continue
            ready, need_reason = self._needs_ready(job)
            if not ready:
                if job.needs_finished or job.needs_finished_any or job.needs:
                    # A prerequisite that can never finish blocks this job.
                    ids = job.needs + job.needs_finished + job.needs_finished_any
                    dead = [n for n in ids if self.state[n]["state"] in TERMINAL_STATES
                            and not self._finished(n) and self.state[n]["state"] != "done"]
                    if dead and all(self.state[n]["state"] in TERMINAL_STATES for n in ids):
                        self._skip(job, f"blocked_by:{','.join(dead)}")
                continue
            blocked = self._deadline_blocked(job)
            if blocked:
                self._skip(job, blocked)
                continue
            if job.lane in self._aborted_lanes:
                self._skip(job, "lane_aborted", state="aborted")
                continue
            if job.when and not evaluate_when(job.when, self.work_dir, log=self._when_log_once(job.id)):
                self._skip(job, f"when_false:{job.when}")
                continue

    def _when_log_once(self, job_id: str):
        def log(message: str) -> None:
            key = (job_id, message)
            if key not in self._when_logged:
                self._when_logged.add(key)
                self._log(f"job={job_id} {message}")
        return log

    def _mark_dependents_blocked(self) -> None:
        changed = True
        while changed:
            changed = False
            for job in self.spec.jobs:
                st = self.state[job.id]
                if st["state"] != "pending" or job.id in self.running or job.id in self.smokes:
                    continue
                for need in job.needs:
                    if self.state[need]["state"] in ("failed", "aborted", "skipped"):
                        self._skip(job, f"blocked_by:{need}")
                        changed = True
                        break

    def _acquire_lock(self) -> None:
        for attempt in range(2):
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(f"{os.getpid()}\n")
                self._lock_held = True
                return
            except FileExistsError:
                pid = None
                try:
                    pid = int(self.lock_path.read_text(encoding="utf-8").strip() or "0")
                except (OSError, ValueError):
                    pid = None
                alive = False
                if pid and pid > 0:
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except ProcessLookupError:
                        alive = False
                    except PermissionError:
                        alive = True
                if alive and attempt == 0:
                    raise QueueError(f"another queue runner holds {self.lock_path} (pid {pid})")
                try:
                    self.lock_path.unlink()
                except OSError:
                    pass
        raise QueueError(f"cannot acquire lock {self.lock_path}")

    def _release_lock(self) -> None:
        if self._lock_held:
            try:
                self.lock_path.unlink()
            except OSError:
                pass
            self._lock_held = False

    def _poll_smokes(self) -> None:
        for job_id, running in list(self.smokes.items()):
            proc = running.proc
            if proc.poll() is None:
                if self.clock() - running.started_epoch > running.timeout_s:
                    self._kill(running)
                    self._log(f"smoke timeout job={job_id} elapsed_s="
                              f"{self.clock() - running.started_epoch:.1f}")
                    self.smokes.pop(job_id, None)
                    self.smoke_state[job_id] = "failed"
                    self._finish_failure(running.job,
                                         reason=f"smoke_timeout_{running.timeout_s:g}s",
                                         crash=False, exit_code=proc.returncode)
                continue
            self._finish_smoke(running)

    def _poll_running(self) -> None:
        self._poll_smokes()
        for job_id, running in list(self.running.items()):
            proc = running.proc
            rc = proc.poll()
            if rc is None:
                if self.clock() - running.started_epoch > running.timeout_s:
                    self._kill(running)
                    self.running.pop(job_id, None)
                    running.reader.join(timeout=2)
                    elapsed = self.clock() - running.started_epoch
                    self.state[job_id]["elapsed_s"] = float(
                        self.state[job_id].get("elapsed_s", 0.0) or 0.0) + max(0.0, elapsed)
                    self._log(f"timeout job={job_id} timeout_s={running.timeout_s:.0f}")
                    self.state[job_id]["retries"] = running.job.retries  # a timeout is not retried
                    self._finish_failure(running.job,
                                         reason=f"timeout_{running.timeout_s:g}s",
                                         crash=False, exit_code=proc.returncode)
                continue
            self._finish_running(running)

    def _stop_all_running(self) -> None:
        stopped = list(self.running.values()) + list(self.smokes.values())
        for running in stopped:
            self._kill(running)

        stop_reason = f"box_stop_hour_{self.stop_all_box_hour:g}"

        def mark_stopped(running: RunningJob) -> None:
            st = self.state[running.job.id]
            st["state"] = "failed"
            st["reason"] = stop_reason
            st["exit_code"] = running.proc.returncode
            st["end"] = _utc(self.clock())
            self._log(f"box_stop job={running.job.id} reason={stop_reason}")

        for running in list(self.running.values()):
            self.running.pop(running.job.id, None)
            mark_stopped(running)
        for running in list(self.smokes.values()):
            self.smokes.pop(running.job.id, None)
            mark_stopped(running)
        self._stop_second_lane()
        self._force_sync = True

    def _write_done(self) -> None:
        if self._done_written:
            return
        jobs: dict[str, Any] = {}
        for job in self.spec.jobs:
            st = self.state[job.id]
            doc = self._result_doc(job)
            jobs[job.id] = {
                "state": st["state"],
                "reason": st["reason"],
                "exit_code": st["exit_code"],
                "start": st["start"],
                "end": st["end"],
                "attempts": st["attempts"],
                "result_path": job.result,
                "result": doc,
            }
        summary = {
            "schema": STATUS_SCHEMA,
            "queue": self.spec.queue,
            "run_id": self.run_id,
            "message": "DELETE THE BOX NOW, it costs 1.09 USD per hour",
            "done_at": _utc(self.clock()),
            "box_start_epoch": self.box_start_epoch,
            "box_hours": round(self.box_hours(), 4),
            "jobs": jobs,
        }
        self.done_path.write_text(redact(json.dumps(summary, indent=2, sort_keys=True,
                                                    default=str) + "\n"), encoding="utf-8")
        remote = f"{self.r2_prefix.strip('/')}/QUEUE_DONE"
        for attempt in range(1, self.done_upload_retries + 1):
            try:
                timeout_s = self._r2_call_timeout_s(self.r2_done_timeout_s, allow_after_stop_hour=True)
                self._upload_dir(self.done_path, remote, check=True, timeout_s=timeout_s)
                self._last_sync_ok = True
                break
            except Exception as exc:  # noqa: BLE001 - upload failure must not lose the local done file
                self._last_sync_ok = False
                self._log(f"QUEUE_DONE upload failed ({attempt}/{self.done_upload_retries}): "
                          f"{redact(str(exc))[:200]}")
                if attempt < self.done_upload_retries:
                    self.sleep(self.done_upload_retry_wait_s)
        self._done_written = True
        self._log(f"QUEUE_DONE written {self.done_path}: "
                  f"DELETE THE BOX NOW, it costs 1.09 USD per hour (machine never powers off itself)")

    def run(self, *, max_seconds: float | None = None, poll_s: float = 0.05) -> int:
        secrets = _secret_values()
        started = self.clock()
        done_allowed = False
        try:
            self._acquire_lock()
            go_error = self._required_go_file_error()
            if go_error:
                self._log(f"refused: {go_error}")
                print(f"[queue] refused: {go_error}", flush=True)
                self._write_status(force=True)
                return 2
            done_allowed = True
            if self.done_path.exists():
                self.done_path.unlink()
            self._log(f"runner start queue={self.spec.queue} run_id={self.run_id} "
                      f"jobs={len(self.spec.jobs)} work_dir={self.work_dir} "
                      f"box_created={self.box_created_iso}")
            self._write_status(force=True)
            while True:
                if max_seconds is not None and self.clock() - started >= max_seconds:
                    self._log("runner max_seconds reached; leaving state for resume")
                    self._write_status(force=True)
                    done_allowed = False
                    return 0
                if self.box_hours() >= self.stop_all_box_hour:
                    self._log(f"box hour {self.box_hours():.2f} >= {self.stop_all_box_hour:g}: stopping all")
                    self._stop_all_running()
                    break
                self._poll_running()
                self._finalize_skipped()
                self._mark_dependents_blocked()
                for job in self.spec.jobs:
                    if self.state[job.id]["state"] != "pending":
                        continue
                    can, reason = self._can_launch(job)
                    if can:
                        if reason == "needs_smoke":
                            self._start_smoke(job, secrets)
                        else:
                            self._launch(job, secrets)
                    elif reason == "preflight:permanent":
                        self._finish_failure(job, reason=reason, crash=False)
                    elif reason == "preflight:blocked":
                        self._note_preflight_blocked(job)
                if self._terminal():
                    break
                if self._force_sync:
                    self._force_sync = False
                    self._sync_to_r2(full=True, force=True)
                else:
                    self._sync_to_r2(full=False)
                    self._sync_to_r2(full=True)
                self._write_status()
                if not self.running and not self.smokes:
                    self.sleep(poll_s)
                else:
                    self.sleep(min(poll_s, 0.05))
            self._poll_running()
            self._finalize_skipped()
            self._mark_dependents_blocked()
            self._stop_second_lane()
            self._sync_to_r2(full=True, force=True)
            self._write_status(force=True)
            self._write_done()
            return 0
        except KeyboardInterrupt:
            self._log("interrupted; stopping running containers and writing QUEUE_DONE")
            for item in list(self.running.values()) + list(self.smokes.values()):
                self._kill(item)
            self._write_status(force=True)
            return 130
        except Exception as exc:
            self._log(f"unexpected error: {type(exc).__name__}: {redact(str(exc))[:300]}")
            for item in list(self.running.values()) + list(self.smokes.values()):
                self._kill(item)
            raise
        finally:
            if done_allowed and not self._done_written:
                try:
                    self._write_done()
                except Exception as exc:  # noqa: BLE001 - never mask the run outcome
                    self._log(f"QUEUE_DONE write failed: {redact(str(exc))[:200]}")
            self._release_lock()

    def status(self) -> dict[str, Any]:
        return json.loads(self.status_path.read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queue", default=str(_REPO_ROOT / "scripts" / "box" / "queue_s22.yaml"))
    ap.add_argument("--work-dir", default=os.environ.get("QUEUE_WORK_DIR", str(_REPO_ROOT / "outputs" / "s22_status" / "queue")))
    ap.add_argument("--status", default=None, help="status JSON path (default: <work-dir>/queue_status.json)")
    ap.add_argument("--nvidia-smi", default=os.environ.get("NVIDIA_SMI_BIN", "nvidia-smi"))
    ap.add_argument("--ps-bin", default=os.environ.get("PS_BIN", "ps"))
    ap.add_argument("--docker-bin", default=os.environ.get("DOCKER_BIN", "docker"))
    ap.add_argument("--disk-path", default=None)
    ap.add_argument("--min-disk-free-gb", type=float, default=60.0)
    ap.add_argument("--shader-cache-dir", default=None)
    ap.add_argument("--status-interval-s", type=float, default=60.0)
    ap.add_argument("--sync-interval-s", type=float, default=1800.0)
    ap.add_argument("--checkpoint-sync-interval-s", type=float, default=900.0)
    ap.add_argument("--r2-prefix", default=None)
    ap.add_argument("--r2-timeout-s", type=float, default=600.0)
    ap.add_argument("--r2-done-timeout-s", type=float, default=60.0)
    ap.add_argument("--checkpoint-dir", action="append", default=None)
    ap.add_argument("--box-created", default=None, help="VM creation ISO time (box hour 0)")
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
            docker_bin=args.docker_bin,
            disk_path=args.disk_path,
            min_disk_free_gb=args.min_disk_free_gb,
            shader_cache_dir=args.shader_cache_dir,
            status_interval_s=args.status_interval_s,
            sync_interval_s=args.sync_interval_s,
            checkpoint_sync_interval_s=args.checkpoint_sync_interval_s,
            r2_prefix=args.r2_prefix,
            r2_timeout_s=args.r2_timeout_s,
            r2_done_timeout_s=args.r2_done_timeout_s,
            checkpoint_dirs=args.checkpoint_dir,
            box_start_epoch=args.box_start_epoch,
            box_created=args.box_created,
        )
    except QueueError as exc:
        print(f"queue_runner: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        for job in runner.spec.jobs:
            print(f"{job.id:8s} needs={','.join(job.needs) or '-'} "
                  f"finished={','.join(job.needs_finished + job.needs_finished_any) or '-'} "
                  f"heavy={int(job.heavy)} group={job.max_parallel_group or '-'} "
                  f"timeout_h={job.timeout_s / 3600.0:.2f} when={job.when or '-'} "
                  f"cmd={job.cmd}")
        return 0
    return runner.run(max_seconds=args.max_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
