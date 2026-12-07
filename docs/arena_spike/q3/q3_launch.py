"""Kit startup-crash retry for the Q3 launch sites.

Box 1204007 lost the whole E-series to two consecutive Kit startup crashes (exit 139, `blas_thread_shutdown_ ->
__libc_fork`). The coordinator's check shows the same signature hit the S0 smoke on 2026-12-04 (two core dumps) and
that launch succeeded after retries, while other boxes ran the same bare launcher without it: the crash is
**intermittent**, and a single unlucky launch must not end a session.

This module is the one retry policy used by `q3_arena_driver.py` (both launch sites) and `q3_video.py`:

* a relaunch happens ONLY when the child exited non-zero, did not produce its required artefacts, and its log shows a
  startup-crash signature;
* an artefact counts only if it was written **during this launch** (newer than the launch start), so a rerun in a
  reused directory cannot mistake the previous run's report/trace for a success (found on box 1204088);
* at most 3 launches per logical attempt, 5 s apart (a launch is not a trial: the recorder's `--attempts` and the
  trial counts are untouched);
* every launch (index, rc, seconds, signature) is written to the run log and returned for `summary.json`;
* each launch's wall-clock time is real, so crashes count against the session budget; before a relaunch the caller's
  budget gate is asked, and if it cannot afford another launch the retry stops;
* if all three launches crash the caller marks the variant NOT RUN (`kit_startup_crash x3`) instead of inventing a
  result. It does NOT retry a non-crash failure.

No simulator import: this is testable on the laptop with any child command.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

MAX_LAUNCHES = 3
PAUSE_S = 5.0
ISO = "%Y-%m-%dT%H:%M:%SZ"

# The brief's signature set, plus the two spellings the crash reporter uses for the same event.
_PATTERNS = (
    ("crash_reporter", re.compile(r"a crash has occurred", re.IGNORECASE)),
    ("exit_139", re.compile(r"exit code[:\s]*139\b", re.IGNORECASE)),
    ("appstate_startup", re.compile(r"appstate\s*=\s*'startup'", re.IGNORECASE)),
    ("blas_thread_shutdown", re.compile(r"blas_thread_shutdown", re.IGNORECASE)),
    ("sigsegv", re.compile(r"sigsegv|segmentation fault", re.IGNORECASE)),
)


def startup_crash_signature(text: str) -> str | None:
    """Name of the first startup-crash marker in ``text``, or None."""
    for name, pattern in _PATTERNS:
        if pattern.search(text or ""):
            return name
    return None


def _read_from(path: Path, offset: int) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(offset)
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def launch_with_crash_retry(
    cmd: list[str],
    *,
    log_path: Path,
    timeout: float,
    required_artifacts: tuple[str | Path, ...] = (),
    max_launches: int = MAX_LAUNCHES,
    pause_s: float = PAUSE_S,
    budget=None,
    retry_est_h: float = 0.02,
    sleep=time.sleep,
    runner=subprocess.run,
) -> dict:
    """Run ``cmd``, retrying only startup crashes. Returns a JSON-ready launch record.

    ``required_artifacts`` are the files a successful run must have written (for the arena path: report **and**
    trace; for video: the MP4). A run that wrote them counts as success even if the process then hung in shutdown and
    was timed out (rc 124) — the recorder is known to do that on this image.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts = tuple(Path(p) for p in required_artifacts)
    launches: list[dict] = []
    success = False
    retry_stopped_by_budget = False
    last_rc = None

    for index in range(1, max_launches + 1):
        started = time.time()
        started_wall = started
        with log_path.open("ab") as fh:
            header = f"=== launch {index}/{max_launches} {time.strftime(ISO, time.gmtime())} ===\n".encode()
            fh.write(header)
            fh.flush()
            offset = fh.tell()
            try:
                rc = runner(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode
            except subprocess.TimeoutExpired:
                rc = 124
        seconds = time.time() - started
        last_rc = rc
        text = _read_from(log_path, offset)
        signature = startup_crash_signature(text)
        # Artefacts from an earlier run in the same directory must not count as this launch's success.
        wrote = all(p.is_file() and p.stat().st_mtime >= started_wall - 1.0 for p in artifacts) \
            if artifacts else rc == 0
        launches.append({"index": index, "rc": rc, "seconds": round(seconds, 2),
                         "signature": signature, "artifacts": wrote})
        if wrote:
            success = True
            break
        if rc == 0 or signature is None:
            break  # a non-crash failure (or a clean exit with no artefacts) is NOT retried
        if index >= max_launches:
            break
        if budget is not None and not budget.can_start(retry_est_h):
            retry_stopped_by_budget = True
            break
        sleep(pause_s)

    record = {
        "cmd": [str(c) for c in cmd],
        "launches": launches,
        "launch_count": len(launches),
        "crash_count": sum(1 for item in launches if item["signature"]),
        "success": success,
        "crashed_all": bool(not success and len(launches) == max_launches
                            and all(item["signature"] and item["rc"] != 0 for item in launches)),
        "retry_stopped_by_budget": retry_stopped_by_budget,
        "max_launches": max_launches,
        "rc": last_rc,
    }
    try:
        (log_path.parent / "launches.json").write_text(json.dumps(record, indent=2))
    except OSError:
        pass
    return record


def not_run_summary(name: str, spec: dict, attempts: int, launch: dict, *, asset: str | None = None) -> dict:
    """The shape every caller writes for a variant whose three launches all crashed. No numbers are invented."""
    summary = {
        "variant": name,
        "spec": spec,
        "attempts": attempts,
        "trials": 0,
        "held": 0,
        "tags": {},
        "metrics": {},
        "trials_detail": [],
        "eef_rise_mm": [],
        "readback_failed": False,
        "not_run": True,
        "reason": "kit_startup_crash x3" if launch.get("crashed_all") else
                  ("kit_startup_crash (retry stopped by budget)" if launch.get("retry_stopped_by_budget")
                   else "kit_startup_crash"),
        "launch": launch,
        "returncode": launch.get("rc"),
    }
    if asset:
        summary["asset"] = asset
    return summary
