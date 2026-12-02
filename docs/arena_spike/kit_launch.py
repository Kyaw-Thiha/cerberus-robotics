#!/usr/bin/env python3
"""Run a Kit-launching command with a startup watchdog, retries, and crash artefacts.

Why: on 2026-12-01 about half of the launches of one script segfaulted inside `omniCoreStart` within 1.2-18 s
(5 crashes, 3 successes, same image, same box), and each crash left the run's JSON stuck at `stage: "start"`.
A single-shot launcher turns that into "the experiment failed"; this wrapper turns it into "the launch failed,
retry", and keeps the evidence (Kit log, core dump, ulimits, /dev/shm, vm.max_map_count, driver) in one folder.

Usage (inside the container, cwd = /workspace/cerberus):

    python docs/arena_spike/kit_launch.py --out /workspace/cerberus-data/s17/q/launch \
        --marker "stage: build_env" --timeout 120 --retries 3 -- \
        /workspace/isaaclab/isaaclab.sh -p scripts/arena_mimic_go2_arx5.py record --headless ...

Exit codes: 0 the marker appeared (or the command exited 0), 3 all attempts failed to start,
4 the command started but exited non-zero (a real failure, no retry: the env built).

The marker is the readiness line the child prints; anything printed before it counts as startup. If the child exits
0 before the marker (a fast, non-Kit command), that is a pass.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

ENV_FILES = {
    "kit_log": ["/isaac-sim/kit/logs", str(Path.home() / ".nvidia-omniverse" / "logs"), "/tmp/kit-logs"],
    "core_dumps": ["/isaac-sim/kit/data/Kit", "/tmp", "/var/crash"],
}


def _snapshot(out: Path) -> dict:
    """Everything the segfault hypotheses want, recorded before the first launch."""
    info: dict = {"when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        info["shm"] = shutil.disk_usage("/dev/shm")._asdict()
    except OSError as exc:
        info["shm"] = f"{type(exc).__name__}: {exc}"
    for key, cmd in (
        ("max_map_count", ["cat", "/proc/sys/vm/max_map_count"]),
        ("overcommit_memory", ["cat", "/proc/sys/vm/overcommit_memory"]),
        ("ulimits", ["bash", "-lc", "ulimit -a"]),
        ("nvidia", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"]),
        ("cpus", ["nproc"]),
    ):
        try:
            info[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False).stdout.strip()
        except Exception as exc:  # noqa: BLE001 - a missing probe must not stop the launch
            info[key] = f"{type(exc).__name__}: {exc}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(info, indent=2))
    return info


def _collect(out: Path, attempt: int, child_log: Path) -> list[str]:
    """Copy the child's log, any Kit log and any fresh core dump into the results folder."""
    kept: list[str] = []
    dest = out / f"attempt_{attempt}"
    dest.mkdir(parents=True, exist_ok=True)
    if child_log.exists():
        shutil.copy2(child_log, dest / child_log.name)
        kept.append(str(dest / child_log.name))
    for kind, roots in ENV_FILES.items():
        for root in roots:
            root_path = Path(root)
            if not root_path.exists():
                continue
            newest = sorted(
                (p for p in root_path.rglob("*") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:3]
            for src in newest:
                if time.time() - src.stat().st_mtime > 900:  # only artefacts from this attempt
                    continue
                target = dest / kind / src.name
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(src, target)
                    kept.append(str(target))
                except OSError:
                    pass
    return kept


def run_once(cmd: list[str], marker: str, timeout_s: float, log: Path) -> tuple[str, int]:
    """Launch, watch for the marker, return ("started"|"timeout"|"exited", exit_code).

    The reader runs in a thread: Kit can be silent for minutes, so a line-driven loop cannot enforce a startup
    deadline (measured: a `sleep 30` child with a 1 s budget was killed at 30 s, not 1 s).
    """
    import threading

    started = threading.Event()
    done = threading.Event()

    with log.open("wb") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        assert proc.stdout is not None

        def reader() -> None:
            for raw in proc.stdout:
                fh.write(raw)
                fh.flush()
                if marker and marker in raw.decode("utf-8", "replace"):
                    started.set()
            done.set()

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        try:
            if not started.wait(timeout_s):
                if proc.poll() is not None:
                    return ("exited", proc.returncode)
                os.killpg(proc.pid, signal.SIGKILL)
                done.wait(30)
                return ("timeout", -9)
            proc.wait()
            thread.join(10)
            return ("started", proc.returncode if proc.returncode is not None else 0)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results folder for logs, dumps and the launch report")
    ap.add_argument("--marker", default="", help="stdout line that means 'Kit is up' (e.g. 'stage: build_env')")
    ap.add_argument("--timeout", type=float, default=120.0, help="startup budget per attempt (seconds)")
    ap.add_argument("--retries", type=int, default=3, help="total attempts")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the command to run")
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("no command after --")

    out = Path(args.out)
    env = _snapshot(out)
    report: dict = {"cmd": cmd, "marker": args.marker, "timeout_s": args.timeout, "attempts": [],
                    "environment": {k: env[k] for k in ("max_map_count", "shm", "nvidia") if k in env}}

    for attempt in range(1, args.retries + 1):
        log = out / f"attempt_{attempt}.log"
        t0 = time.time()
        outcome, rc = run_once(cmd, args.marker, args.timeout, log)
        elapsed = round(time.time() - t0, 1)
        entry = {"attempt": attempt, "outcome": outcome, "exit_code": rc, "elapsed_s": elapsed,
                 "log": str(log)}
        print(f"[kit-launch] attempt {attempt}/{args.retries}: {outcome} (exit {rc}) in {elapsed}s", flush=True)
        if outcome == "started" and rc == 0:
            report["attempts"].append(entry)
            report["result"] = "ok"
            (out / "launch.json").write_text(json.dumps(report, indent=2))
            return 0
        if outcome == "started" and rc != 0:
            entry["artefacts"] = _collect(out, attempt, log)
            report["attempts"].append(entry)
            report["result"] = "ran_and_failed"   # a real failure: retrying a working Kit would hide it
            (out / "launch.json").write_text(json.dumps(report, indent=2))
            return 4
        entry["artefacts"] = _collect(out, attempt, log)
        report["attempts"].append(entry)
        (out / "launch.json").write_text(json.dumps(report, indent=2))
        time.sleep(3.0)

    report["result"] = "never_started"
    (out / "launch.json").write_text(json.dumps(report, indent=2))
    print("[kit-launch] gave up: Kit never reached the marker", flush=True)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
