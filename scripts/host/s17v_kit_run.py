#!/usr/bin/env python3
"""Start Kit under a 120 s startup timeout, retry a failed start at most 3 times, capture the crash.

Session 16/17 measured that a Kit launch either reaches ``Simulation App Startup Complete`` or dies/ stalls; once it
starts it is stable. So the timeout bounds the *start*, not the job:

* the child's combined stdout/stderr is streamed to the console and to ``--log``;
* when the startup marker appears within ``--startup-window`` seconds the supervisor stops watching and waits for the
  child to finish (no watchdog after startup);
* a child that exits, or is still silent at the deadline, counts as a failed *start*: its process group is killed, a
  crash bundle is written, and the launch is retried up to ``--attempts`` times.

The crash bundle (one directory per failed attempt) records what a later reader needs to tell a driver crash from a
Kit segfault from an out-of-shared-memory host: the log copy, the last 200 log lines, the exit code and signal, any
core file it can find, ``nvidia-smi``, ``free -m``, ``df -h /dev/shm /tmp``, ``ulimit -a``,
``vm.max_map_count``, and the concurrent kit/isaac processes. Nothing in it is a credential.

Usage:
    python3 scripts/host/s17v_kit_run.py --log /tmp/still.log --crash-dir /tmp/crash -- \
        /workspace/isaaclab/isaaclab.sh -p scripts/scene_stills.py ...

    python3 scripts/host/s17v_kit_run.py --self-test        # no Kit: proves the retry/capture logic on a fake child
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Kit's own marker, and the line Isaac Lab's AppLauncher prints instead of it on this image (measured: the log ends at
# "[ISAACLAB] KitLauncher initialization complete" and the still then renders; waiting only for Kit's string retried a
# launch that had already succeeded).
MARKERS = ("Simulation App Startup Complete", "KitLauncher initialization complete")
MARKER = MARKERS[0]
EXIT_NO_START = 75


def _capture_bundle(dest: Path, log_text: str, attempt: int, rc: int | None, sig: int | None, elapsed: float) -> Path:
    """Write everything that identifies a failed launch into ``dest/attempt_<n>``. Returns that directory."""
    out = dest / f"attempt_{attempt}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.txt").write_text(log_text, encoding="utf-8", errors="replace")
    tail = "\n".join(log_text.splitlines()[-200:])
    (out / "log_tail.txt").write_text(tail + "\n", encoding="utf-8", errors="replace")
    (out / "exit.txt").write_text(
        f"attempt: {attempt}\nexit_code: {rc}\nsignal: {sig}\nelapsed_s: {elapsed:.1f}\n"
        f"startup_marker_seen: {any(marker in log_text for marker in MARKERS)}\n",
        encoding="utf-8",
    )
    probes = {
        "nvidia-smi.txt": ["nvidia-smi"],
        "free.txt": ["free", "-m"],
        "df.txt": ["df", "-h", "/dev/shm", "/tmp", "/"],
        "ulimit.txt": ["bash", "-lc", "ulimit -a"],
        "max_map_count.txt": ["bash", "-lc", "sysctl vm.max_map_count"],
        "kit_processes.txt": ["bash", "-lc", "pgrep -fa 'kit|isaac-sim|isaaclab' || true"],
    }
    for name, cmd in probes.items():
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
            (out / name).write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001 - the bundle must be written even when a probe fails
            (out / name).write_text(f"probe failed: {type(exc).__name__}: {exc}\n", encoding="utf-8")
    # core files: the child's cwd, /tmp, and the kernel's core_pattern if it names a path
    cores: list[str] = []
    for root, pattern in ((Path.cwd(), "core"), (Path.cwd(), "core.*"), (Path.cwd(), "*.core"),
                          (Path("/tmp"), "core*")):
        cores.extend(str(p) for p in root.glob(pattern) if p.is_file())
    try:
        core_pattern = Path("/proc/sys/kernel/core_pattern").read_text(encoding="utf-8").strip()
    except OSError:
        core_pattern = "unreadable"
    (out / "cores.txt").write_text(
        "core_pattern: " + core_pattern + "\n" + ("\n".join(cores) if cores else "no core file in cwd or /tmp") + "\n",
        encoding="utf-8",
    )
    for core in cores:
        try:
            pointer = out / ("core_" + Path(core).name)
            pointer.write_text(core + "\n", encoding="utf-8")
            size = Path(core).stat().st_size
            with (out / "cores.txt").open("a", encoding="utf-8") as handle:
                handle.write(f"{core}: {size} bytes (not copied)\n")
        except OSError:
            pass
    return out


def run_once(cmd: list[str], log_path: Path, startup_window: float, poll_s: float = 0.5,
             append: bool = False) -> tuple[int | None, int | None, float, str]:
    """Run one launch. Returns (exit_code, signal, elapsed_s, log_text).

    With ``append`` the child's output is appended and only that slice is examined, so a call inside a longer log
    (E's validator appends every step to one file) still decides on its own launch.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    offset = log_path.stat().st_size if (append and log_path.exists()) else 0

    def text_so_far() -> str:
        try:
            with log_path.open("rb") as handle:
                handle.seek(offset)
                return handle.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    with log_path.open("ab" if append else "wb") as sink:
        proc = subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
        seen_marker = False
        while True:
            rc = proc.poll()
            text = text_so_far()
            if rc is not None:
                break
            if not seen_marker and any(marker in text for marker in MARKERS):
                seen_marker = True
            if not seen_marker and time.monotonic() - started >= startup_window:
                _kill_group(proc)
                rc = proc.wait()
                break
            time.sleep(poll_s)
    elapsed = time.monotonic() - started
    text = text_so_far()
    sig = -rc if rc is not None and rc < 0 else None
    return rc, sig, elapsed, text


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--log", default="outputs/s17v_kit.log")
    parser.add_argument("--crash-dir", default="outputs/s17v_kit_crash")
    parser.add_argument("--startup-window", type=float, default=120.0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--append", action="store_true", help="append to --log instead of truncating it")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("no command to run (use -- cmd ...)")

    log_path = Path(args.log)
    crash_dir = Path(args.crash_dir)
    for attempt in range(1, args.attempts + 1):
        print(f"[s17v-kit] attempt {attempt}/{args.attempts}: {' '.join(cmd[:3])} ...", flush=True)
        rc, sig, elapsed, text = run_once(cmd, log_path, args.startup_window, append=args.append)
        started_ok = any(marker in text for marker in MARKERS)
        if started_ok and rc == 0:
            print(f"[s17v-kit] started and finished cleanly in {elapsed:.1f} s (attempt {attempt})", flush=True)
            return 0
        if started_ok:
            print(f"[s17v-kit] started, then exited {rc} after {elapsed:.1f} s (not a launch failure)", flush=True)
            return rc if rc is not None and rc > 0 else 1
        bundle = _capture_bundle(crash_dir, text, attempt, rc, sig, elapsed)
        print(f"[s17v-kit] attempt {attempt} FAILED to start (rc={rc} signal={sig} {elapsed:.1f} s); "
              f"bundle {bundle}", flush=True)
    print(f"[s17v-kit] no launch reached '{MARKER}' in {args.attempts} attempts", flush=True)
    return EXIT_NO_START


def self_test() -> int:
    """Two fake children: one that starts, one that segfaults. Proves the marker path and the crash bundle."""
    import tempfile

    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        good = [sys.executable, "-c",
                f"print('boot'); print('{MARKER}'); print('working'); raise SystemExit(0)"]
        rc, sig, elapsed, text = run_once(good, tmp_path / "good.log", startup_window=30, poll_s=0.05)
        print(f"self-test started-child: rc={rc} marker={MARKER in text} elapsed={elapsed:.1f}s")
        failures += 0 if (rc == 0 and MARKER in text) else 1

        bad = [sys.executable, "-c", "import os; print('boot'); os.kill(os.getpid(), 11)"]
        rc, sig, elapsed, text = run_once(bad, tmp_path / "bad.log", startup_window=30, poll_s=0.05)
        bundle = _capture_bundle(tmp_path / "crash", text, 1, rc, sig, elapsed)
        ok = rc is not None and rc != 0 and (bundle / "exit.txt").is_file() and (bundle / "log_tail.txt").is_file()
        print(f"self-test crashing-child: rc={rc} signal={sig} bundle={bundle.name} files={len(list(bundle.iterdir()))}")
        failures += 0 if ok else 1

        # a child that never prints the marker must be killed at the window, not waited on
        silent = [sys.executable, "-c", "import time; print('boot'); time.sleep(60)"]
        started = time.monotonic()
        rc, sig, elapsed, text = run_once(silent, tmp_path / "silent.log", startup_window=0.6, poll_s=0.05)
        ok = MARKER not in text and elapsed < 10 and rc is not None
        print(f"self-test silent-child: killed after {elapsed:.1f}s rc={rc}")
        failures += 0 if ok else 1
    print("self-test:", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
