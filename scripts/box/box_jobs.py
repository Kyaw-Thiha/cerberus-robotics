#!/usr/bin/env python3
"""Thin job commands for scripts/box/queue_s22.yaml.

Every simulator launch runs the real script inside the box container through vm_container.sh and
kit_retry.sh (exact train_v21.sh pattern, 1500 s startup window, 4 launch attempts). Each job writes
the queue result JSON with job, run_id, status and its result fields. Simulator paths are UNTESTED
IN SIMULATOR; argument building, result merging and dry-run are CPU-tested with fake commands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_SCHEMA = "cerberus.box.job_result/1"
CONTAINER_REPO = "/workspace/cerberus"
CONTAINER_DATA = "/workspace/cerberus-data"
CONTAINER_PYTHONPATH = (
    f"{CONTAINER_REPO}:{CONTAINER_REPO}/third_party/jeplo/training/lejepa:{CONTAINER_DATA}/pydeps"
)
ISAACLAB_SH = "/workspace/isaaclab/isaaclab.sh"

# Box package layout unpacked by provision.sh under $HOME/cerberus-data/s22/.
DATA_S22 = "s22"
V21_CKPT_REL = "s22/checkpoints/v21_model_20513.pt"
V2_CKPT_REL = "s22/checkpoints/v2_model_18965.pt"
REPLAY_ARM_REL = "s22/body/replay_arm.npz"
REACHABLE_REL = "s22/body/reachable_pose_set.npz"
USD_DIR_REL = "s22/assets/go2_arx5"

JOINT_BODY = "go2_arx5_joint_body_v1"
JOINT_BODY_DEBUG = "go2_arx5_joint_body_debug"
V21_BODY = "go2_arx5_locomotion_v2_1"
CRASH_EXIT_CODES = {75, 134, 137, 139, -6, -9, -11}
CRASH_PATTERNS = (
    "libcarb.tasking", "make_fcontext", "A crash has occurred", "Segmentation fault",
    "core dumped", "LAUNCH_FAIL", "Failed to launch Kit",
)
CONTAINER_PREFIX = "cerberus_q_"


class JobError(RuntimeError):
    pass


def host_data_dir(args: argparse.Namespace | None = None) -> Path:
    raw = getattr(args, "data_dir", None) if args else None
    return Path(raw or os.environ.get("CERBERUS_HOST_DATA") or str(Path.home() / "cerberus-data"))


def work_dir_of(args: argparse.Namespace) -> Path:
    raw = getattr(args, "work_dir", None) or os.environ.get("QUEUE_WORK_DIR")
    return Path(raw) if raw else _REPO_ROOT / "outputs" / "s22_status" / "queue"


def result_path_of(args: argparse.Namespace, job_id: str) -> Path:
    raw = getattr(args, "result", None) or os.environ.get("QUEUE_RESULT_FILE")
    if raw:
        return Path(raw)
    return work_dir_of(args) / "results" / f"{job_id}.json"


def to_container(host_path: str | Path, data_dir: Path) -> str:
    p = Path(str(host_path))
    for base, cont in ((data_dir, CONTAINER_DATA), (_REPO_ROOT, CONTAINER_REPO)):
        try:
            rel = p.resolve().relative_to(base.resolve())
        except (ValueError, OSError):
            continue
        return f"{cont}/{rel.as_posix()}"
    return str(host_path)


def to_host(container_path: str | Path, data_dir: Path) -> Path:
    """Map a /workspace/cerberus-data or /workspace/cerberus path back to its host file."""
    raw = str(container_path)
    for cont, host in ((CONTAINER_DATA, data_dir), (CONTAINER_REPO, _REPO_ROOT)):
        if raw == cont or raw.startswith(cont + "/"):
            rel = raw[len(cont):].lstrip("/")
            return host / rel if rel else host
    return Path(raw)


def data_rel(rel: str, data_dir: Path) -> Path:
    return data_dir / rel


def _quote_env(env: dict[str, str]) -> str:
    return " ".join(f"{key}={shlex.quote(str(value))}" for key, value in env.items())


def container_inner(
    script: str,
    argv: list[str],
    *,
    data_dir: Path,
    marker: str = "Simulation App Startup Complete",
    extra_env: dict[str, str] | None = None,
    python_exe: str = "/workspace/isaaclab/isaaclab.sh",
) -> str:
    env = {
        "TERM": "xterm",
        "HEADLESS": "1",
        "MDL_SYSTEM_PATH": f"{CONTAINER_DATA}/scenes/grscenes/home/Materials",
        "PYTHONPATH": CONTAINER_PYTHONPATH,
        "ISAACLAB_PATH": "/workspace/isaaclab",
        "CERBERUS_STARTUP_WINDOW_S": "1500",
        "CERBERUS_MAX_LAUNCHES": "4",
        "CERBERUS_STARTED_MARKER": marker,
        "PYTHONUNBUFFERED": "1",
    }
    if extra_env:
        env.update(extra_env)
    export = _quote_env(env)
    if python_exe.endswith("isaaclab.sh"):
        launch = shlex.join([python_exe, "-p", script, *argv])
    else:
        launch = shlex.join([python_exe, script, *argv])
    return f"cd {CONTAINER_REPO} && export {export} && exec bash scripts/host/kit_retry.sh -- {launch}"


def host_command(inner: str) -> list[str]:
    return ["bash", str(_REPO_ROOT / "scripts" / "host" / "vm_container.sh"), inner]


def _docker_bin() -> str:
    return os.environ.get("DOCKER_BIN", "docker")


def cleanup_containers(prefix: str) -> None:
    """Kill leftover queue containers (and the named one) between launch tries."""
    docker = _docker_bin()
    names: set[str] = set()
    if prefix:
        names.add(prefix)
    try:
        proc = subprocess.run([docker, "ps", "--format", "{{.Names}}"], capture_output=True,
                              text=True, timeout=15, check=False)
        for line in proc.stdout.splitlines():
            name = line.strip()
            if name.startswith(CONTAINER_PREFIX) and (not prefix or name.startswith(prefix)):
                names.add(name)
    except (OSError, subprocess.SubprocessError):
        pass
    for name in sorted(names):
        for verb in ("kill", "rm"):
            try:
                subprocess.run([docker, verb, "-f", name] if verb == "rm" else [docker, "kill", name],
                               capture_output=True, text=True, timeout=30, check=False)
            except (OSError, subprocess.SubprocessError):
                pass


def _crash_signature(text: str) -> str:
    return "/".join(p for p in CRASH_PATTERNS if p in text)


def run_inner(
    label: str,
    inner: str,
    log_path: Path,
    *,
    retries: int = 1,
    container_prefix: str = "",
    dry_run: bool = False,
) -> tuple[int, str]:
    """Run one container command, retrying crashes up to `retries` and cleaning leftovers between tries."""
    cmd = host_command(inner)
    if dry_run:
        print(f"[dry-run] {label}: {shlex.join(cmd)}")
        return 0, ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    names = container_prefix or f"{CONTAINER_PREFIX}box_{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}"
    last_out = ""
    for attempt in range(1, max(1, retries) + 1):
        name = f"{names[:100]}_{attempt}"
        env = os.environ.copy()
        env["CERBERUS_CONTAINER_NAME"] = name
        start_offset = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[box_jobs {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
                     f"{label} attempt={attempt}/{retries}\n")
            fh.flush()
        # Stream line by line so a runner kill still leaves every line of the container output.
        with log_path.open("a", encoding="utf-8") as fh, subprocess.Popen(
            cmd, cwd=str(_REPO_ROOT), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                fh.write(line)
                fh.flush()
            rc = proc.wait()
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(start_offset)
            out = fh.read()
        last_out = out
        if rc == 0:
            return 0, out
        crash = rc in CRASH_EXIT_CODES or bool(_crash_signature(out))
        if not crash or attempt >= max(1, retries):
            return rc, out
        cleanup_containers(names)
        print(f"[box_jobs] {label} launch failed rc={rc} "
              f"{'sig=' + _crash_signature(out) if _crash_signature(out) else ''}; retry {attempt + 1}/{retries}",
              flush=True)
    return 1, last_out


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def write_result(path: Path, job_id: str, *, ok: bool = True, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": RESULT_SCHEMA,
        "job": job_id,
        "run_id": os.environ.get("QUEUE_RUN_ID"),
        "status": "OK" if ok else "FAILED",
        "label": "OK" if ok else "FAILED",
    }
    doc.update(fields)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _latest_checkpoint(root: Path) -> Path | None:
    if not root.is_dir():
        return None
    ckpts = list(root.rglob("model_*.pt"))

    def version(path: Path) -> tuple[int, float]:
        m = re.search(r"model_(\d+)\.pt$", path.name)
        return (int(m.group(1)) if m else -1, path.stat().st_mtime)

    return max(ckpts, key=version) if ckpts else None


def _add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--result", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")


def _paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    data = host_data_dir(args)
    work = work_dir_of(args)
    work.mkdir(parents=True, exist_ok=True)
    return work, data, work / "logs"


def _container_ckpt(host_ckpt: Path, data: Path) -> str:
    return to_container(host_ckpt, data)


# ---- J0 setup proof ------------------------------------------------------------------------------
def cmd_setup_proof(args: argparse.Namespace) -> int:
    job_id = "J0"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    runs = work / "runs" / job_id
    runs.mkdir(parents=True, exist_ok=True)
    launches: list[dict[str, Any]] = []
    tasks = [
        ("whole_body_lidar", "box_task_probe", ["--task-id", "Isaac-WholeBody-JeploLab3-v1",
                                                "--config-name", "joint_body_v1", "--steps", "20"]),
        ("whole_body_debug", "box_task_probe", ["--task-id", "Isaac-WholeBody-JeploLab3-v1",
                                                "--config-name", "joint_body_debug", "--steps", "20"]),
        ("armaware_play_v2", "box_task_probe", ["--task-id", "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2",
                                                "--play", "--steps", "20"]),
    ]
    base = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}j0")
    failed = False
    for label, script, extra in tasks:
        out_host = runs / f"{label}.json"
        argv = [*extra, "--out", to_container(out_host, data)]
        inner = container_inner("scripts/box/box_task_probe.py", argv, data_dir=data,
                                marker="[box_task_probe] STARTED")
        started = time.monotonic()
        rc, _ = run_inner(label, inner, logs / f"{job_id}_{label}.log", retries=1,
                          container_prefix=base, dry_run=args.dry_run)
        elapsed = time.monotonic() - started
        launches.append({"name": label, "rc": rc, "elapsed_s": round(elapsed, 3)})
        if rc != 0:
            failed = True
    if args.dry_run:
        print("[dry-run] forced crash retry proof and upload check probe")
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     launches=launches, queue_ok=None)
        return 0

    # One forced crash that must be retried: the marker makes attempt 2 succeed inside kit_retry.
    marker_host = data / "box_queue" / "j0_forced_crash"
    marker_host.parent.mkdir(parents=True, exist_ok=True)
    marker_host.unlink(missing_ok=True)
    crash_script = (
        f"f={to_container(marker_host, data)}; "
        "if [ -e \"$f\" ]; then echo retried-ok; exit 0; "
        "else mkdir -p \"$(dirname \"$f\")\"; touch \"$f\"; echo 'Segmentation fault (forced)'; exit 75; fi"
    )
    inner = (
        f"cd {CONTAINER_REPO} && export TERM=xterm HEADLESS=1 PYTHONUNBUFFERED=1 "
        f"CERBERUS_MAX_LAUNCHES=4 CERBERUS_STARTUP_WINDOW_S=1500 && "
        f"exec bash scripts/host/kit_retry.sh -- bash -lc {shlex.quote(crash_script)}"
    )
    rc_crash, out_crash = run_inner("forced_crash", inner, logs / f"{job_id}_forced_crash.log",
                                    retries=1, container_prefix=base)
    crash_retried = (rc_crash == 0 and "retried-ok" in out_crash and "launch 2/" in out_crash
                     and "LAUNCH_FAIL" in out_crash)
    if not crash_retried:
        failed = True

    # One R2 upload checked: the runner uploads this probe with rclone check and fills queue_ok.
    probe = work / "results" / "J0_probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(f"job={job_id} run_id={os.environ.get('QUEUE_RUN_ID')} "
                     f"box_created={os.environ.get('QUEUE_BOX_CREATED')}\n", encoding="utf-8")

    launch_1 = launches[0]["elapsed_s"] if launches else None
    launch_2 = launches[1]["elapsed_s"] if len(launches) > 1 else None
    write_result(result, job_id, ok=not failed,
                 launches=launches, launch_1_s=launch_1, launch_2_s=launch_2,
                 forced_crash_retried=crash_retried,
                 upload_check="results/J0_probe.txt", queue_ok=None)
    print(f"[box_jobs] J0 setup_proof launches={launches} crash_retried={crash_retried} "
          f"result={result}", flush=True)
    return 0 if not failed else 1


# ---- J1 body_setup_check -------------------------------------------------------------------------
def cmd_setup_check(args: argparse.Namespace) -> int:
    job_id = "J1"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    out_dir = work / "runs" / job_id
    replay = data_rel(REPLAY_ARM_REL, data)
    ckpt = data_rel(V21_CKPT_REL, data)
    inner = container_inner(
        "policy/locomotion/eval/body_setup_check.py",
        ["--body", V21_BODY, "--checkpoint", to_container(ckpt, data),
         "--replay-arm", to_container(replay, data),
         "--out-dir", to_container(out_dir, data)],
        data_dir=data, marker="[body_setup_check] STARTED",
    )
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, setup_ok=None)
        return 0
    doc = read_json(out_dir / f"body_setup_check_{V21_BODY}.json")
    complete = bool(rc == 0 and doc and isinstance(doc.get("setup_ok"), bool))
    setup_ok = bool(doc.get("setup_ok")) if complete else False
    write_result(result, job_id, ok=complete, setup_ok=setup_ok,
                 blocking=(doc or {}).get("blocking"), warnings=(doc or {}).get("warnings"),
                 checks=(doc or {}).get("checks"),
                 body=V21_BODY, complete=complete)
    print(f"[box_jobs] J1 body_setup_check complete={complete} setup_ok={setup_ok} rc={rc}",
          flush=True)
    return 0 if complete else 1


# ---- J2 body_fall_test ---------------------------------------------------------------------------
def cmd_fall_test(args: argparse.Namespace) -> int:
    job_id = "J2"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    out_dir = work / "runs" / job_id
    ckpt = data_rel(V21_CKPT_REL, data)
    replay = data_rel(REPLAY_ARM_REL, data)
    inner = container_inner(
        "policy/locomotion/eval/body_fall_test.py",
        ["--body", V21_BODY, "--checkpoint", to_container(ckpt, data),
         "--replay-arm", to_container(replay, data), "--out-dir", to_container(out_dir, data),
         "--resume"],
        data_dir=data, marker="[body_fall_test] STARTED",
    )
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, harness_ok=None)
        return 0
    doc = read_json(out_dir / f"body_fall_test_{V21_BODY}.json")
    harness = doc.get("harness") if isinstance(doc, dict) and isinstance(doc.get("harness"), dict) else {}
    complete = bool(rc == 0 and doc and isinstance(harness.get("ok"), bool))
    harness_ok = bool(harness.get("ok")) if complete else False
    write_result(result, job_id, ok=complete, harness_ok=harness_ok,
                 harness=harness, pairs=(doc or {}).get("pairs"),
                 cells=(doc or {}).get("cells"), complete=complete)
    print(f"[box_jobs] J2 body_fall_test complete={complete} harness_ok={harness_ok} rc={rc}",
          flush=True)
    return 0 if complete else 1


# ---- J3 smoke + probe ----------------------------------------------------------------------------
def _probe_cmd(args: argparse.Namespace, work: Path, data: Path, envs: int, label: str) -> tuple[str, Path]:
    out_dir = work / "runs" / "J3" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / "training_result.json"
    inner = container_inner(
        "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
        ["--probe", "--config", "joint_body_v1", "--stage", "short", "--num-envs", str(envs),
         "--out", to_container(out_dir, data), "--result", to_container(result_file, data),
         "--headless"],
        data_dir=data,
        marker="[train_whole_body] STARTED",
    )
    return inner, result_file


def cmd_smoke_probe(args: argparse.Namespace) -> int:
    job_id = "J3"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    runs = work / "runs" / job_id
    smoke_dir = runs / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_result = smoke_dir / "smoke_result.json"
    marker = "[train_whole_body] STARTED"
    base = os.environ.get("QUEUE_CONTAINER_NAME", "")
    v21 = data_rel(V21_CKPT_REL, data)
    smoke_inner = container_inner(
        "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
        ["--smoke", "--config", "joint_body_v1", "--num-envs", "64",
         "--init", to_container(v21, data),
         "--out", to_container(smoke_dir, data),
         "--result", to_container(smoke_result, data), "--headless"],
        data_dir=data, marker=marker,
    )
    rc_smoke, _ = run_inner(f"{job_id}_smoke", smoke_inner, logs / f"{job_id}_smoke.log",
                            container_prefix=base, dry_run=args.dry_run)
    if args.dry_run:
        for envs in (4096, 3072, 2048):
            inner, _ = _probe_cmd(args, work, data, envs, f"probe_{envs}")
            print(f"[dry-run] J3 probe {envs}: {shlex.join(host_command(inner))}")
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     smoke_ok=None, updates_per_hour=None, num_envs=None)
        return 0
    smoke_doc = read_json(smoke_result) or {}
    smoke_ok = bool(rc_smoke == 0 and smoke_doc.get("smoke_ok") is True
                    and smoke_doc.get("status", "OK") != "FAILED")
    probes: list[dict[str, Any]] = []
    chosen: tuple[int, dict[str, Any]] | None = None
    if smoke_ok:
        for envs in (4096, 3072, 2048):
            inner, result_file = _probe_cmd(args, work, data, envs, f"probe_{envs}")
            rc, _ = run_inner(f"{job_id}_probe_{envs}", inner, logs / f"{job_id}_probe_{envs}.log",
                              container_prefix=base)
            doc = read_json(result_file) or {}
            ok = bool(rc == 0 and doc.get("probe") is True and (doc.get("num_envs") or 0) == envs
                      and (doc.get("updates_per_hour") or 0) > 0)
            probes.append({"num_envs": envs, "rc": rc, "ok": ok,
                           "peak_gpu_memory_gb": doc.get("peak_gpu_memory_gb")})
            if ok:
                chosen = (envs, doc)
                break
    smoke_ok = bool(smoke_ok and chosen is not None)
    updates_per_hour = chosen[1].get("updates_per_hour") if chosen else None
    num_envs = chosen[0] if chosen else None
    write_result(result, job_id, ok=smoke_ok, smoke_ok=smoke_ok,
                 updates_per_hour=updates_per_hour, num_envs=num_envs,
                 smoke=smoke_doc, probes=probes)
    print(f"[box_jobs] J3 smoke_ok={smoke_ok} num_envs={num_envs} "
          f"updates_per_hour={updates_per_hour}", flush=True)
    return 0 if smoke_ok else 1


# ---- J4 short run --------------------------------------------------------------------------------
def _train_cmd(args: argparse.Namespace, work: Path, data: Path, job_id: str, *,
               config: str, stage: str, envs: int, max_minutes: float,
               resume_host: Path | None, init_host: Path | None,
               iterations: int, quick_test_minutes: float) -> tuple[str, Path, Path]:
    run_dir = work / "runs" / job_id / "train"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir / "training_result.json"
    argv = ["--config", config, "--stage", stage, "--num-envs", str(envs),
            "--iterations", str(iterations), "--max-minutes", f"{max_minutes:g}",
            "--out", to_container(run_dir, data),
            "--result", to_container(result_file, data),
            "--save-interval", "250", "--quick-test-minutes", f"{quick_test_minutes:g}",
            "--seed", "42", "--headless"]
    if resume_host is not None:
        argv += ["--resume", to_container(resume_host, data)]
    elif init_host is not None:
        argv += ["--init", to_container(init_host, data)]
    inner = container_inner(
        "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py", argv,
        data_dir=data, marker="[train_whole_body] STARTED",
    )
    return inner, run_dir, result_file


def _resolve_checkpoint(value: Any, run_dir: Path, data: Path) -> tuple[str | None, str]:
    """Map the trainer's last_checkpoint (container path) to host; newest file only as fallback."""
    if isinstance(value, str) and value:
        host = to_host(value, data)
        if host.is_file():
            return str(host), f"from_result:{value}"
        fallback = _latest_checkpoint(run_dir)
        if fallback is not None:
            return str(fallback), f"fallback_newest_file:{value} not found on host"
        return None, f"missing:{value}"
    fallback = _latest_checkpoint(run_dir)
    if fallback is not None:
        return str(fallback), "fallback_newest_file:result had no last_checkpoint"
    return None, "missing:no result last_checkpoint and no checkpoint file"


def _num_envs_from_j3(work: Path) -> int:
    doc = read_json(work / "results" / "J3.json") or {}
    envs = doc.get("num_envs")
    if not isinstance(envs, int) or envs <= 0:
        raise JobError(f"J3 result missing num_envs ({(work / 'results' / 'J3.json')})")
    return envs


def cmd_short_run(args: argparse.Namespace) -> int:
    job_id = "J4"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    max_minutes = float(args.max_minutes)
    envs = _num_envs_from_j3(work) if not args.dry_run else 4096
    resume = _latest_checkpoint(work / "runs" / job_id / "train")
    inner, run_dir, train_result = _train_cmd(
        args, work, data, job_id, config="joint_body_v1", stage="short", envs=envs,
        max_minutes=max_minutes, resume_host=resume,
        init_host=None if resume is not None else data_rel(V21_CKPT_REL, data),
        iterations=100000000, quick_test_minutes=10.0,
    )
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, short_ok=None)
        return 0
    doc = read_json(train_result) or {}
    ok = rc == 0 and bool(doc) and doc.get("status", "OK") != "FAILED"
    short_ok = bool(doc.get("short_ok") is True)
    last_ckpt, ckpt_note = _resolve_checkpoint(doc.get("last_checkpoint"), run_dir, data)
    write_result(result, job_id, ok=ok, short_ok=short_ok,
                 early_error_m=doc.get("early_error_m"),
                 final_error_m=doc.get("final_error_m"),
                 last_checkpoint=last_ckpt, last_checkpoint_note=ckpt_note,
                 updates_per_hour=doc.get("updates_per_hour"),
                 num_envs=doc.get("num_envs", envs), minutes=doc.get("minutes"),
                 updates_done=doc.get("updates_done"), stage_log=doc.get("stage_log"),
                 stopped_by_time=doc.get("stopped_by_time"))
    print(f"[box_jobs] J4 short_run rc={rc} short_ok={short_ok} "
          f"early_error_m={doc.get('early_error_m')} final_error_m={doc.get('final_error_m')}",
          flush=True)
    return 0 if ok else 1


# ---- J5D joint_body_debug ------------------------------------------------------------------------
def cmd_debug_run(args: argparse.Namespace) -> int:
    job_id = "J5D"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    resume = _latest_checkpoint(work / "runs" / job_id / "train")
    inner, run_dir, train_result = _train_cmd(
        args, work, data, job_id, config="joint_body_debug", stage="short", envs=4096,
        max_minutes=float(args.max_minutes), resume_host=resume, init_host=None,
        iterations=1000000, quick_test_minutes=10.0,
    )
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, debug_ok=None)
        return 0
    doc = read_json(train_result) or {}
    debug_ok = bool(rc == 0 and doc and doc.get("status", "OK") != "FAILED")
    last_ckpt, ckpt_note = _resolve_checkpoint(doc.get("last_checkpoint"), run_dir, data)
    write_result(result, job_id, ok=debug_ok, debug_ok=debug_ok,
                 last_checkpoint=last_ckpt, last_checkpoint_note=ckpt_note,
                 updates_per_hour=doc.get("updates_per_hour"),
                 num_envs=doc.get("num_envs", 4096), minutes=doc.get("minutes"),
                 stopped_by_time=doc.get("stopped_by_time"), stage_log=doc.get("stage_log"))
    print(f"[box_jobs] J5D debug_run rc={rc} debug_ok={debug_ok}", flush=True)
    return 0 if debug_ok else 1


# ---- J5 long run ---------------------------------------------------------------------------------
def cmd_long_run(args: argparse.Namespace) -> int:
    job_id = "J5"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    max_minutes = float(args.max_minutes)
    if args.dry_run and max_minutes <= 0:
        max_minutes = 270.0
    try:
        envs = _num_envs_from_j3(work)
    except JobError as exc:
        if not args.dry_run:
            write_result(result, job_id, ok=False, long_ok=False, reason=str(exc))
            print(f"[box_jobs] J5 {exc}", flush=True)
            return 1
        envs = 4096
    resume = _latest_checkpoint(work / "runs" / job_id / "train")
    if resume is None:
        j4 = read_json(work / "results" / "J4.json") or {}
        ckpt = j4.get("last_checkpoint")
        if isinstance(ckpt, str) and Path(ckpt).is_file():
            resume = Path(ckpt)
        else:
            resume = _latest_checkpoint(work / "runs" / "J4" / "train")
    if resume is None and not args.dry_run:
        write_result(result, job_id, ok=False, long_ok=False,
                     reason="no J4 checkpoint to resume from")
        print("[box_jobs] J5 no J4 checkpoint to resume from", flush=True)
        return 1
    inner, run_dir, train_result = _train_cmd(
        args, work, data, job_id, config="joint_body_v1", stage="long", envs=envs,
        max_minutes=max_minutes, resume_host=resume, init_host=None,
        iterations=100000000, quick_test_minutes=60.0,
    )
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, long_ok=None)
        return 0
    doc = read_json(train_result) or {}
    long_ok = bool(rc == 0 and doc and doc.get("status", "OK") != "FAILED")
    last_ckpt, ckpt_note = _resolve_checkpoint(doc.get("last_checkpoint"), run_dir, data)
    write_result(result, job_id, ok=long_ok, long_ok=long_ok,
                 last_checkpoint=last_ckpt, last_checkpoint_note=ckpt_note,
                 updates_per_hour=doc.get("updates_per_hour"),
                 num_envs=doc.get("num_envs", envs), minutes=doc.get("minutes"),
                 max_minutes=max_minutes, stopped_by_time=doc.get("stopped_by_time"),
                 stage_log=doc.get("stage_log"), resume_from=str(resume) if resume else None)
    print(f"[box_jobs] J5 long_run rc={rc} long_ok={long_ok} max_minutes={max_minutes:g}", flush=True)
    return 0 if long_ok else 1


# ---- J6 body_test --------------------------------------------------------------------------------
def cmd_body_test(args: argparse.Namespace) -> int:
    job_id = "J6"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    j5 = read_json(work / "results" / "J5.json") or {}
    ckpt_raw = j5.get("last_checkpoint")
    ckpt = Path(ckpt_raw) if isinstance(ckpt_raw, str) else None
    if (ckpt is None or not ckpt.is_file()) and not args.dry_run:
        ckpt = _latest_checkpoint(work / "runs" / "J5" / "train")
    if (ckpt is None or not ckpt.is_file()) and not args.dry_run:
        write_result(result, job_id, ok=False, test_ok=False, reason="no J5 last checkpoint")
        print("[box_jobs] J6 no J5 last checkpoint", flush=True)
        return 1
    out_dir = work / "runs" / job_id
    v21 = data_rel(V21_CKPT_REL, data)
    replay = data_rel(REPLAY_ARM_REL, data)
    argv = ["--body", JOINT_BODY, "--body", V21_BODY,
            "--replay-arm", to_container(replay, data),
            "--out-dir", to_container(out_dir, data)]
    if ckpt is not None:
        argv += ["--checkpoint", f"{JOINT_BODY}={to_container(ckpt, data)}"]
    argv += ["--checkpoint", f"{V21_BODY}={to_container(v21, data)}"]
    argv.append("--resume")
    inner = container_inner("policy/locomotion/eval/body_test.py", argv, data_dir=data,
                            marker="[body_test] STARTED")
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, test_ok=None)
        return 0
    bodies: dict[str, Any] = {}
    complete = rc == 0
    for body in (JOINT_BODY, V21_BODY):
        doc = read_json(out_dir / f"body_test_{body}.json")
        gate = (doc.get("gates") or {}).get(body) if isinstance(doc, dict) and isinstance(doc.get("gates"), dict) else None
        gates_ok = gate.get("gates_ok") if isinstance(gate, dict) else None
        if not isinstance(gates_ok, bool):
            complete = False
        bodies[body] = {"gates_ok": gates_ok, "gates": gate, "complete": doc is not None}
    # Only the joint body's gate decides test_ok; v2.1 is a comparison and never fails it.
    joint_ok = bool(bodies[JOINT_BODY]["gates_ok"]) if complete else False
    test_ok = joint_ok
    write_result(result, job_id, ok=complete, test_ok=test_ok, bodies=bodies,
                 v2_1_comparison_ok=bodies[V21_BODY]["gates_ok"],
                 out_dir=str(out_dir), complete=complete,
                 last_checkpoint=str(ckpt) if ckpt else None)
    print(f"[box_jobs] J6 body_test complete={complete} test_ok={test_ok} rc={rc}", flush=True)
    return 0 if complete else 1


# ---- J7 body_videos ------------------------------------------------------------------------------
def cmd_body_videos(args: argparse.Namespace) -> int:
    job_id = "J7"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    out_dir = work / "runs" / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    j6_dir = work / "runs" / "J6"
    j2_dir = work / "runs" / "J2"
    replay = data_rel(REPLAY_ARM_REL, data)
    v21 = data_rel(V21_CKPT_REL, data)
    normal = (work / "results" / "J6.json").is_file() and (
        j6_dir / f"body_test_{JOINT_BODY}.json").is_file()
    argv = ["--replay-arm", to_container(replay, data),
            "--body-json", to_container(j6_dir if normal else work / "runs" / "J6", data),
            "--fall-json", to_container(j2_dir if j2_dir.is_dir() else work / "runs" / "J2", data),
            "--out-dir", to_container(out_dir, data), "--resume"]
    if normal:
        joint_doc = read_json(work / "results" / "J6.json") or {}
        joint_ckpt_raw = joint_doc.get("last_checkpoint")
        joint_ckpt = Path(joint_ckpt_raw) if isinstance(joint_ckpt_raw, str) else None
        if (joint_ckpt is None or not joint_ckpt.is_file()):
            j5 = read_json(work / "results" / "J5.json") or {}
            raw = j5.get("last_checkpoint")
            if isinstance(raw, str) and Path(raw).is_file():
                joint_ckpt = Path(raw)
        if joint_ckpt is None or not joint_ckpt.is_file():
            joint_ckpt = _latest_checkpoint(work / "runs" / "J5" / "train")
        # The fall test JSON is v2.1's: pass both bodies so v2.1 gets its fall cells too.
        argv = ["--body", JOINT_BODY, "--body", V21_BODY,
                "--body-json", to_container(j6_dir, data),
                "--fall-json", to_container(j2_dir, data),
                "--replay-arm", to_container(replay, data),
                "--out-dir", to_container(out_dir, data), "--resume"]
        if joint_ckpt is not None and joint_ckpt.is_file():
            argv += ["--checkpoint", f"{JOINT_BODY}={to_container(joint_ckpt, data)}"]
        argv += ["--checkpoint", f"{V21_BODY}={to_container(v21, data)}"]
    else:
        # Only J5D ran: the checkpoint belongs to the debug network; standing clips only.
        debug_ckpt = None
        for name in ("J5D", "J5"):
            doc = read_json(work / "results" / f"{name}.json") or {}
            raw = doc.get("last_checkpoint")
            if isinstance(raw, str) and Path(raw).is_file():
                debug_ckpt = Path(raw)
                break
        if debug_ckpt is None:
            debug_ckpt = _latest_checkpoint(work / "runs" / "J5D" / "train")
        argv = ["--body", JOINT_BODY_DEBUG,
                "--body-json", to_container(j6_dir, data),
                "--fall-json", to_container(j2_dir, data),
                "--replay-arm", to_container(replay, data),
                "--out-dir", to_container(out_dir, data),
                "--standing-only", "--resume"]
        if debug_ckpt is not None and debug_ckpt.is_file():
            argv += ["--checkpoint", f"{JOINT_BODY_DEBUG}={to_container(debug_ckpt, data)}"]
    inner = container_inner("policy/locomotion/eval/body_videos.py", argv, data_dir=data,
                            marker="[body_videos] STARTED")
    rc, out = run_inner(job_id, inner, logs / f"{job_id}.log",
                        container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                        dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, videos_ok=None)
        return 0
    doc = read_json(out_dir / "body_videos.json")
    if doc is None and rc == 0:
        # body_videos prints the plan and exits 0 without writing a JSON when no clips are picked.
        braced = out.find("{")
        if braced >= 0:
            try:
                doc = json.loads(out[braced:])
            except ValueError:
                doc = None
    clips = doc.get("clips") if isinstance(doc, dict) and isinstance(doc.get("clips"), list) else []

    def _clip_ok(clip: dict[str, Any]) -> bool:
        status = str(clip.get("status", "")).upper()
        return status.startswith(("OK", "DONE", "WRITTEN", "SUCCESS", "RECORDED"))

    complete = bool(rc == 0 and isinstance(doc, dict) and isinstance(doc.get("clips"), list))
    videos_ok = bool(complete and clips and all(_clip_ok(c) for c in clips if isinstance(c, dict)))
    write_result(result, job_id, ok=complete, videos_ok=videos_ok,
                 clips=clips, notes=(doc or {}).get("notes"), complete=complete,
                 standing_only=not normal)
    print(f"[box_jobs] J7 body_videos complete={complete} videos_ok={videos_ok} "
          f"clips={len(clips)} rc={rc}", flush=True)
    return 0 if complete else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="job", required=True)
    for name, func, extra in (
        ("setup_proof", cmd_setup_proof, None),
        ("setup_check", cmd_setup_check, None),
        ("fall_test", cmd_fall_test, None),
        ("smoke_probe", cmd_smoke_probe, None),
        ("short_run", cmd_short_run, ("max_minutes", 57.0)),
        ("debug_run", cmd_debug_run, ("max_minutes", 87.0)),
        ("long_run", cmd_long_run, ("max_minutes", 270.0)),
        ("body_test", cmd_body_test, None),
        ("body_videos", cmd_body_videos, None),
    ):
        sp = sub.add_parser(name)
        _add_common(sp)
        if extra:
            sp.add_argument(f"--{extra[0].replace('_', '-')}", type=float, default=extra[1])
        sp.set_defaults(func=func)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except JobError as exc:
        print(f"[box_jobs] {args.job}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
