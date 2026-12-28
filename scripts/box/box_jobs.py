#!/usr/bin/env python3
"""Thin job commands for the S22 and S23 box queues; each writes the queue result JSON.

Simulator launches run through vm_container.sh + kit_retry.sh and are UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from scripts.box import s26_rules as s26  # noqa: E402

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
S22_CKPT_REL = "s22/checkpoints/s22_model_3494.pt"
REPLAY_ARM_REL = "s22/body/replay_arm.npz"
REACHABLE_REL = "s22/body/reachable_pose_set.npz"
USD_DIR_REL = "s22/assets/go2_arx5"

JOINT_BODY = "go2_arx5_joint_body_v1"
JOINT_BODY_DEBUG = "go2_arx5_joint_body_debug"
JOINT_BODY_V2 = "go2_arx5_joint_body_v2"
V21_BODY = "go2_arx5_locomotion_v2_1"
GO_RULE_PATH = _REPO_ROOT / "scripts" / "box" / "go_rule_s23.yaml"
CHANGE_RULE_PATH = _REPO_ROOT / "scripts" / "box" / "change_rule_s24.yaml"
# Box package layout unpacked by provision.sh under $HOME/cerberus-data/s24/.
S24_V2_CKPT_REL = "s24/checkpoints/model_5983.pt"
S24_V21_CKPT_REL = "s24/checkpoints/v21_model_20513.pt"
S24_REPLAY_ARM_REL = "s24/body/replay_arm.npz"
JOINT_BODY_V3 = "go2_arx5_joint_body_v3"
JOINT_BODY_V4 = "go2_arx5_joint_body_v4"
S25_V3_CKPT_REL = "s24/checkpoints/go2_arx5_joint_body_v3_partial/checkpoint/model_7731.pt"
S25_CHANGE_RULE_PATH = _REPO_ROOT / "scripts" / "box" / "change_rule_s25.yaml"
S25_PRECISE_ROLLOUT_REL = "s25/precise/rollouts"
S25_PRACTICE_SCENARIOS = ("standing_normal", "standing_low_holdable", "standing_floor",
                          "walking_stowed", "walking_reach", "replay_path_old")
CRASH_EXIT_CODES = {75, 134, 137, 139, -6, -9, -11}
_DRY_RUN_PRINT_LOCK = threading.Lock()
CRASH_PATTERNS = (
    "first camera frame is constant",  # renderer started without pictures; only a new start helps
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
    return Path(raw) if raw else _REPO_ROOT / "outputs" / "s23_status" / "queue"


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


def resolve_data_path(raw: str | Path, data_dir: Path) -> Path:
    text = str(raw)
    if text.startswith("data:"):
        return data_rel(text[len("data:"):], data_dir)
    return Path(text).expanduser()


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
    export = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in env.items())
    if python_exe.endswith("isaaclab.sh"):
        launch = shlex.join([python_exe, "-p", script, *argv])
    else:
        launch = shlex.join([python_exe, script, *argv])
    return f"cd {CONTAINER_REPO} && export {export} && exec bash scripts/host/kit_retry.sh -- {launch}"


def host_command(inner: str) -> list[str]:
    return ["bash", str(_REPO_ROOT / "scripts" / "host" / "vm_container.sh"), inner]


def cleanup_containers(prefix: str) -> None:
    """Kill leftover queue containers (and the named one) between launch tries."""
    docker = os.environ.get("DOCKER_BIN", "docker")
    names: set[str] = set()
    if prefix:
        names.add(prefix)
    try:
        proc = subprocess.run([docker, "ps", "--format", "{{.Names}}"], capture_output=True,
                              text=True, timeout=15, check=False)
        for line in proc.stdout.splitlines():
            name = line.strip()
            prefix_match = bool(prefix and name.startswith(prefix))
            if prefix_match or (name.startswith(CONTAINER_PREFIX) and not prefix):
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
    timeout_s: float | None = None,
    cache_suffix: str | None = None,
) -> tuple[int, str]:
    """Run one container command, retrying crashes up to `retries` and cleaning leftovers between tries."""
    # kit_retry writes the simulator output here; one folder per launch label keeps it for the R2 sync.
    kit_dir = log_path.parent / "kit" / log_path.stem
    inner = f"export CERBERUS_KIT_ATTEMPT_DIR={shlex.quote(to_container(kit_dir, host_data_dir()))} && {inner}"
    cmd = host_command(inner)
    if dry_run:
        with _DRY_RUN_PRINT_LOCK:
            print(f"[dry-run] {label}: {shlex.join(cmd)}", flush=True)
        return 0, ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    names = container_prefix or f"{CONTAINER_PREFIX}box_{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}"
    last_out = ""
    for attempt in range(1, max(1, retries) + 1):
        name = f"{names[:100]}_{attempt}"
        env = os.environ.copy()
        env["CERBERUS_CONTAINER_NAME"] = name
        if cache_suffix is not None:
            env["CERBERUS_CACHE_SUFFIX"] = str(cache_suffix)
        start_offset = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[box_jobs {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
                     f"{label} attempt={attempt}/{retries}\n")
            fh.flush()
        # Stream line by line so a runner kill still leaves every line of the container output.
        timed_out = threading.Event()
        with log_path.open("a", encoding="utf-8") as fh, subprocess.Popen(
            cmd, cwd=str(_REPO_ROOT), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        ) as proc:
            def _kill_on_timeout() -> None:
                timed_out.set()
                cleanup_containers(names)
                try:
                    proc.kill()
                except OSError:
                    pass

            timer = (threading.Timer(float(timeout_s), _kill_on_timeout)
                     if timeout_s is not None and timeout_s > 0 else None)
            if timer is not None:
                timer.daemon = True
                timer.start()
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    fh.write(line)
                    fh.flush()
                rc = proc.wait()
            finally:
                if timer is not None:
                    timer.cancel()
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(start_offset)
            out = fh.read()
        last_out = out
        if timed_out.is_set():
            print(f"[box_jobs] {label} launch timeout after {timeout_s:g}s", flush=True)
            return 124, out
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


def _usable_checkpoint(path: Path | None) -> bool:
    return bool(path is not None and path.is_file() and not path.name.endswith(".tmp"))


def _checkpoint_from_job(work: Path, name: str) -> tuple[Path | None, str]:
    doc = read_json(work / "results" / f"{name}.json") or {}
    raw = doc.get("last_checkpoint")
    if isinstance(raw, str) and raw:
        path = Path(raw)
        if _usable_checkpoint(path):
            return path, "result"
    disk = _latest_checkpoint(work / "runs" / name / "train")
    if disk is not None:
        return disk, f"disk_fallback:runs/{name}/train/{disk.name}"
    return None, "missing"


def _checkpoint_from_jobs(work: Path, names: list[str]) -> Path | None:
    for name in names:
        path, _ = _checkpoint_from_job(work, name)
        if path is not None:
            return path
    return None


def _resolve_checkpoint_spec(
    spec: str, work: Path, data: Path, *, dry_run: bool
) -> tuple[str | None, str | None, str]:
    """Resolve data:REL, from_jobs:A,B, or a host path to container path, host path and note."""
    if spec.startswith("from_jobs:"):
        names = [n for n in spec[len("from_jobs:"):].split(",") if n]
        for name in names:
            ckpt, source = _checkpoint_from_job(work, name)
            if ckpt is not None:
                return to_container(ckpt, data), str(ckpt), f"from_jobs:{name}:{source}"
        if dry_run:
            return to_container(data / f"missing-{'_'.join(names)}.pt", data), None, "missing"
        return None, None, f"no checkpoint from jobs {names}"
    path = resolve_data_path(spec, data)
    if not _usable_checkpoint(path):
        if dry_run:
            return to_container(path, data), None, "dry-run"
        return None, None, f"missing:{path}"
    return to_container(path, data), str(path), str(path)


def _resolve_checkpoints(
    specs: list[str], work: Path, data: Path, *, dry_run: bool
) -> tuple[dict[str, str], dict[str, str], dict[str, str], list[str]]:
    checkpoints: dict[str, str] = {}
    hosts: dict[str, str] = {}
    notes: dict[str, str] = {}
    errors: list[str] = []
    for spec in specs:
        if "=" not in spec:
            errors.append(f"checkpoint needs NAME=PATH: {spec}")
            continue
        name, value = spec.split("=", 1)
        cpath, host, note = _resolve_checkpoint_spec(value, work, data, dry_run=dry_run)
        notes[name] = note
        if cpath is None:
            errors.append(f"{name}:{note}")
            continue
        checkpoints[name] = cpath
        if host is not None:
            hosts[name] = host
    return checkpoints, hosts, notes, errors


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
    ckpts = [p for p in root.rglob("model_*.pt")
             if p.is_file() and not p.name.endswith(".tmp")]

    def version(path: Path) -> tuple[int, float]:
        m = re.search(r"model_(\d+)\.pt$", path.name)
        return (int(m.group(1)) if m else -1, path.stat().st_mtime)

    return max(ckpts, key=version) if ckpts else None


def _checkpoint_update(path: Path) -> int | None:
    m = re.search(r"model_(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else None


def _checkpoint_readable(path: Path, peers: list[Path] | None = None) -> bool:
    """Complete torch checkpoint: valid zip (CRC check) or same non-zero size as a peer file."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        size = path.stat().st_size
    except OSError:
        return False
    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as zf:
                if zf.testzip() is None and zf.namelist():
                    return True
        except (OSError, zipfile.BadZipFile, RuntimeError):
            pass
    for other in peers or []:
        try:
            if other != path and other.is_file() and other.stat().st_size == size:
                return True
        except OSError:
            continue
    return False


def _newest_readable_checkpoint(run_dir: Path) -> tuple[Path, int] | None:
    try:
        files = [p for p in run_dir.glob("model_*.pt") if p.is_file() and not p.name.endswith(".tmp")]
    except OSError:
        return None
    ranked = sorted(files, key=lambda p: (_checkpoint_update(p) or -1, p.stat().st_mtime), reverse=True)
    for path in ranked:
        peers = [p for p in files if p != path]
        if _checkpoint_readable(path, peers):
            update = _checkpoint_update(path)
            return path, int(update if update is not None else -1)
    return None


def _j3b_checkpoint_info(work: Path, data: Path, *, dry_run: bool = False) -> dict[str, Any] | None:
    """J3b checkpoint from results/J3b.json, else newest readable runs/J3b/train/model_*.pt."""
    run_dir = work / "runs" / "J3b" / "train"
    peers = [p for p in run_dir.glob("model_*.pt") if p.is_file() and not p.name.endswith(".tmp")]         if run_dir.is_dir() else []
    doc = read_json(work / "results" / "J3b.json") or {}
    for key in ("last_checkpoint", "last_checkpoint_host"):
        raw = doc.get(key)
        if not isinstance(raw, str) or not raw:
            continue
        if raw.startswith("data:"):
            host = data_rel(raw[len("data:"):], data)
        elif raw.startswith("/workspace/"):
            host = to_host(raw, data)
        else:
            host = Path(raw)
        if host is not None and host.is_file() and _checkpoint_readable(host, peers):
            update = _checkpoint_update(host)
            if update is None:
                for key in ("last_checkpoint_update", "updates_done"):
                    val = doc.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        update = int(val)
                        break
            if update is None and _checkpoint_update(Path(raw)) is not None:
                update = _checkpoint_update(Path(raw))
            return {
                "host": host,
                "container": to_container(host, data) if not raw.startswith("/workspace/") else raw,
                "updates": update,
                "source": f"j3b_json:{key}",
                "note": f"J3b.json {key} ({update if update is not None else 'unknown'} updates)",
            }
    found = _newest_readable_checkpoint(run_dir)
    if found is not None:
        path, update = found
        return {
            "host": path,
            "container": to_container(path, data),
            "updates": update if update >= 0 else None,
            "source": f"fallback_model_{update}",
            "note": (f"J3b.json has no readable checkpoint; using newest readable "
                     f"runs/J3b/train/{path.name} ({update} updates)"),
        }
    if dry_run and peers:
        first = peers[0]
        return {"host": first, "container": to_container(first, data),
                "updates": _checkpoint_update(first), "source": "dry_run_peer",
                "note": "dry run: no readable J3b checkpoint yet"}
    return None


def _maybe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _scenario_metrics(doc: dict[str, Any] | None, body: str, scenarios: list[str]) -> dict[str, dict[str, float | None]]:
    payload = ((doc or {}).get("bodies") or {}).get(body) if isinstance(doc, dict) else None
    rows = payload.get("scenarios") if isinstance(payload, dict) else None
    out: dict[str, dict[str, float | None]] = {}
    for name in scenarios:
        row = rows.get(name) if isinstance(rows, dict) else None
        row = row if isinstance(row, dict) else {}
        pos = row.get("hand_position_error_m")
        ang = row.get("hand_orientation_error_deg")
        out[name] = {
            "no_fall_rate": _maybe_float(row.get("no_fall_rate")),
            "position_median_m": _maybe_float(pos.get("median") if isinstance(pos, dict) else None),
            "angle_median_deg": _maybe_float(ang.get("median") if isinstance(ang, dict) else None),
        }
    return out


def _videos_ok(doc: dict[str, Any] | None) -> bool:
    if not isinstance(doc, dict):
        return False
    clips = doc.get("clips") if isinstance(doc.get("clips"), list) else []
    # Any accepted terminal status counts as a written clip.
    clip_ok = bool(clips) and all(
        str(c.get("status", "")).upper().startswith(("OK", "DONE", "WRITTEN", "SUCCESS", "RECORDED"))
        for c in clips if isinstance(c, dict)
    )
    top = doc.get("videos_ok")
    return bool(clip_ok and (top is True if top is not None else True))


def _scenario_signed_roll(row: dict[str, Any] | None) -> float | None:
    tilt = row.get("tilt_deg") if isinstance(row, dict) else None
    if not isinstance(tilt, dict):
        return None
    report = tilt.get("roll_report")
    if isinstance(report, dict):
        value = _maybe_float(report.get("signed_mean_roll_deg"))
        if value is not None:
            return value
    mean_roll = tilt.get("mean_roll")
    return _maybe_float(mean_roll.get("mean") if isinstance(mean_roll, dict) else None)


def _summarize_body_doc(doc: dict[str, Any] | None, body: str) -> dict[str, Any]:
    payload = ((doc or {}).get("bodies") or {}).get(body) if isinstance(doc, dict) else None
    scenarios = payload.get("scenarios") if isinstance(payload, dict) else None
    complete = bool(
        isinstance(doc, dict)
        and doc.get("status") == "MEASURED"
        and isinstance(scenarios, dict)
        and scenarios
    )
    summary: dict[str, Any] = {}
    for name, row in sorted((scenarios or {}).items()) if isinstance(scenarios, dict) else []:
        if not isinstance(row, dict):
            continue
        pos = row.get("hand_position_error_m")
        ang = row.get("hand_orientation_error_deg")
        summary[name] = {
            "no_fall_rate": _maybe_float(row.get("no_fall_rate")),
            "reached_rate": _maybe_float(row.get("reached_rate")),
            "position_median_m": _maybe_float(pos.get("median") if isinstance(pos, dict) else None),
            "angle_median_deg": _maybe_float(ang.get("median") if isinstance(ang, dict) else None),
            "signed_mean_roll_deg": _scenario_signed_roll(row),
        }
    return {
        "complete": complete,
        "status": doc.get("status") if isinstance(doc, dict) else None,
        "goals_met": doc.get("goals_met") if isinstance(doc, dict) else None,
        "missed_goals": doc.get("missed_goals") if isinstance(doc, dict) else None,
        "scenarios": summary,
    }


def load_go_rule(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    rule_path = Path(path) if path else GO_RULE_PATH
    try:
        rule = yaml.safe_load(rule_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise JobError(f"cannot read go rule {rule_path}: {exc}") from exc
    required = ("scenarios", "n_override", "baseline_body", "candidate_body", "no_fall_min",
                "angle_scenario", "angle_min_reduction", "position_scenario",
                "position_max_delta_m", "main_config", "variants")
    if not isinstance(rule, dict) or any(key not in rule for key in required):
        raise JobError(f"go rule {rule_path} missing one of {required}")
    if not isinstance(rule["variants"], dict) or not {"steady", "angle"} <= set(rule["variants"]):
        raise JobError(f"go rule {rule_path} needs variants.steady and variants.angle")
    return rule


def evaluate_go_rule(rule: dict[str, Any], baseline: dict[str, dict[str, Any]],
                     candidate: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pure J3 decision: no_fall, angle improvement and position growth from rule thresholds."""
    scenarios = [str(name) for name in rule["scenarios"]]
    no_fall_min = float(rule["no_fall_min"])
    no_fall: dict[str, dict[str, Any]] = {}
    for name in scenarios:
        value = candidate.get(name, {}).get("no_fall_rate")
        ok = value is not None and float(value) >= no_fall_min
        no_fall[name] = {"value": value, "min": no_fall_min, "ok": bool(ok)}

    angle_scenario = str(rule["angle_scenario"])
    base_angle = baseline.get(angle_scenario, {}).get("angle_median_deg")
    cand_angle = candidate.get(angle_scenario, {}).get("angle_median_deg")
    max_ratio = 1.0 - float(rule["angle_min_reduction"])
    angle_ratio = None
    if base_angle is not None and cand_angle is not None and float(base_angle) > 0.0:
        angle_ratio = float(cand_angle) / float(base_angle)
    angle_ok = bool(
        base_angle is not None and cand_angle is not None
        and float(cand_angle) <= float(base_angle) * max_ratio + 1e-9
    )
    angle = {
        "scenario": angle_scenario,
        "baseline_deg": base_angle,
        "candidate_deg": cand_angle,
        "max_ratio": max_ratio,
        "ratio": angle_ratio,
        "min_reduction": float(rule["angle_min_reduction"]),
        "ok": angle_ok,
    }

    pos_scenario = str(rule["position_scenario"])
    base_pos = baseline.get(pos_scenario, {}).get("position_median_m")
    cand_pos = candidate.get(pos_scenario, {}).get("position_median_m")
    max_delta = float(rule["position_max_delta_m"])
    delta = None if base_pos is None or cand_pos is None else float(cand_pos) - float(base_pos)
    pos_ok = bool(delta is not None and delta <= max_delta + 1e-9)
    position = {
        "scenario": pos_scenario,
        "baseline_m": base_pos,
        "candidate_m": cand_pos,
        "delta_m": delta,
        "max_delta_m": max_delta,
        "ok": pos_ok,
    }

    no_fall_failed = [name for name, entry in no_fall.items() if not entry["ok"]]
    go = bool(not no_fall_failed and angle_ok and pos_ok)
    variant = None
    if not go:
        key = "steady" if (no_fall_failed or not pos_ok) else "angle"
        variant = str(rule["variants"][key])
    config = str(rule["main_config"] if go else variant)
    return {
        "go": go,
        "measured": True,
        "config": config,
        "variant": variant,
        "conditions": {"no_fall": no_fall, "angle": angle, "position": position},
        "failed_conditions": (
            [f"no_fall:{name}" for name in no_fall_failed]
            + ([] if angle_ok else [f"angle:{angle_scenario}"])
            + ([] if pos_ok else [f"position:{pos_scenario}"])
        ),
    }


def _body_scenario_rows(doc: dict[str, Any] | None, body: str) -> dict[str, Any]:
    payload = ((doc or {}).get("bodies") or {}).get(body) if isinstance(doc, dict) else None
    rows = payload.get("scenarios") if isinstance(payload, dict) else None
    return rows if isinstance(rows, dict) else {}


def _body_complete(doc: dict[str, Any] | None, body: str,
                   required: list[str] | tuple[str, ...] = ()) -> bool:
    if not isinstance(doc, dict) or doc.get("status") != "MEASURED":
        return False
    rows = _body_scenario_rows(doc, body)
    return bool(rows) and all(name in rows for name in required)


def _terrain_cells(doc: dict[str, Any] | None, body: str) -> dict[str, dict[str, float | None]]:
    payload = ((doc or {}).get("bodies") or {}).get(body) if isinstance(doc, dict) else None
    cells = payload.get("cells") if isinstance(payload, dict) else None
    out: dict[str, dict[str, float | None]] = {}
    for name, row in sorted((cells or {}).items()) if isinstance(cells, dict) else []:
        if not isinstance(row, dict):
            continue
        nested_speed = row.get("speed_on_steps") if isinstance(row.get("speed_on_steps"), dict) else None
        speed_all = _maybe_float(nested_speed.get("median_all_mps")) if nested_speed else None
        speed_old = _maybe_float(nested_speed.get("median_mps")) if nested_speed else None
        out[str(name)] = {
            "success_rate": _maybe_float(row.get("success_rate")),
            "no_fall_rate": _maybe_float(row.get("no_fall_rate")),
            "reached_finish_rate": _maybe_float(row.get("reached_finish_rate")),
            "signed_mean_roll_deg": _maybe_float(row.get("signed_mean_roll_deg")),
            "speed_on_steps_median_all_mps": speed_all,
            "speed_on_steps_median_mps": speed_old,
            "speed_on_steps": {"median_all_mps": speed_all, "median_mps": speed_old}
            if nested_speed is not None else None,
        }
    return out


def _terrain_complete(doc: dict[str, Any] | None, body: str,
                      required: list[str] | tuple[str, ...] = ()) -> bool:
    if not isinstance(doc, dict) or doc.get("status") != "MEASURED":
        return False
    cells = _terrain_cells(doc, body)
    return bool(cells) and all(name in cells for name in required)


def throughput_from_metrics(path: Path, *, skip_updates: int = 10) -> dict[str, Any]:
    """Updates per hour from metrics.jsonl wall times, ignoring the first skip_updates records."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {"ok": False, "error": f"cannot read {path}: {exc}"}
    rows: list[tuple[float, float]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        update = _maybe_float(record.get("update"))
        wall = _maybe_float(record.get("wall_time_s"))
        if update is not None and wall is not None:
            rows.append((update, wall))
    used = rows[skip_updates:]
    if len(used) < 2:
        return {"ok": False, "error": f"{len(rows)} timestamped updates; need more than {skip_updates}"}
    dt = used[-1][1] - used[0][1]
    du = used[-1][0] - used[0][0]
    if dt <= 0.0 or du <= 0.0:
        return {"ok": False, "error": f"non-positive wall time or update count (du={du}, dt={dt})"}
    return {
        "ok": True,
        "updates_per_hour": du / dt * 3600.0,
        "updates_used": int(du),
        "wall_seconds_used": dt,
        "records": len(rows),
        "skipped_updates": int(skip_updates),
    }


def terrain_level_window(metrics_path: Path, key: str, window: int) -> dict[str, Any]:
    """Mean of the first and last `window` values of one metrics.jsonl key."""
    try:
        lines = metrics_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {"ok": False, "error": f"cannot read {metrics_path}: {exc}"}
    values: list[float] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        value = _maybe_float(record.get(key)) if isinstance(record, dict) else None
        if value is not None:
            values.append(value)
    if len(values) < int(window):
        return {"ok": False, "error": f"{len(values)} values of {key}; need {int(window)}",
                "records": len(values)}
    first = sum(values[: int(window)]) / float(window)
    last = sum(values[-int(window):]) / float(window)
    return {
        "ok": True,
        "start_mean": first,
        "end_mean": last,
        "rise": last - first,
        "records": len(values),
        "window_updates": int(window),
    }


def load_change_rule(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    rule_path = Path(path) if path else CHANGE_RULE_PATH
    try:
        rule = yaml.safe_load(rule_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise JobError(f"cannot read change rule {rule_path}: {exc}") from exc
    required = ("check", "rules", "order", "default_config")
    if not isinstance(rule, dict) or any(key not in rule for key in required):
        raise JobError(f"change rule {rule_path} missing one of {required}")
    checks = rule["check"]
    rules = rule["rules"]
    if not isinstance(checks, dict) or not isinstance(rules, dict):
        raise JobError(f"change rule {rule_path}: check and rules must be mappings")
    if not isinstance(rule["order"], list) or set(rule["order"]) != set(rules):
        raise JobError(f"change rule {rule_path}: order must list every rule exactly once")
    if rule.get("schema") == 2:
        for key in ("normal_scenario", "floor_scenario", "speed_cells"):
            if key not in checks:
                raise JobError(f"change rule {rule_path}: check missing {key}")
        return rule
    for key in ("flat_scenarios", "reached_scenario", "low_position_scenario",
                "roll_scenario", "terrain_scenario"):
        if key not in checks:
            raise JobError(f"change rule {rule_path}: check missing {key}")
    return rule


def _evaluate_change_rule_s25(rule: dict[str, Any], values: dict[str, dict[str, Any]], *,
                              step_speeds_mps: dict[str, float] | None = None) -> dict[str, Any]:
    """S25 halfway decision: hard40 (normal/floor) then speed15 (10 cm steps), else v4."""
    check = rule["check"]
    rules = rule["rules"]
    hard = rules["hard40"]
    normal_name = str(check["normal_scenario"])
    floor_name = str(check["floor_scenario"])
    normal = _maybe_float((values.get(normal_name) or {}).get("reached_rate"))
    floor = _maybe_float((values.get(floor_name) or {}).get("reached_rate"))
    normal_min = float(hard["normal_reached_min"])
    floor_min = float(hard["floor_reached_min"])
    missing_hard: list[str] = []
    if normal is None:
        missing_hard.append(f"reached_rate:{normal_name}")
    if floor is None:
        missing_hard.append(f"reached_rate:{floor_name}")
    hard_applies = bool(
        (normal is not None and normal < normal_min - 1e-12)
        or (floor is not None and floor < floor_min - 1e-12)
    )
    hard_verdict = {
        "config": hard["config"], "measured": bool(not missing_hard),
        "normal_scenario": normal_name, "normal_reached_rate": normal,
        "normal_reached_min": normal_min, "floor_scenario": floor_name,
        "floor_reached_rate": floor, "floor_reached_min": floor_min,
        "missing": missing_hard, "applies": hard_applies,
    }
    if missing_hard and not hard_applies:
        hard_verdict["note"] = "missing numbers disable this rule"

    speed_rule = rules["speed15"]
    speed_cells = [str(c) for c in check["speed_cells"]]
    speeds: dict[str, float | None] = {}
    for cell in speed_cells:
        raw = None
        if isinstance(step_speeds_mps, dict):
            raw = _maybe_float(step_speeds_mps.get(cell))
        if raw is None:
            row = values.get(cell) or {}
            nested = row.get("speed_on_steps")
            if isinstance(nested, dict):
                raw = _maybe_float(nested.get("median_all_mps"))
            if raw is None:
                raw = _maybe_float(row.get("speed_on_steps_median_all_mps"))
        speeds[cell] = raw
    missing_speed = [f"speed_on_steps.median_all_mps:{c}" for c, v in speeds.items() if v is None]
    speed_min = float(speed_rule["speed_min_mps"])
    average = None if missing_speed else sum(float(v) for v in speeds.values()) / len(speeds)
    speed_applies = bool(average is not None and average < speed_min - 1e-12)
    speed_verdict = {
        "config": speed_rule["config"], "measured": bool(not missing_speed),
        "speed_cells": speed_cells, "speeds_mps": speeds,
        "average_speed_mps": average, "speed_min_mps": speed_min,
        "speed_command_mps": _maybe_float(speed_rule.get("speed_command_mps")),
        "missing": missing_speed, "applies": speed_applies,
    }
    if missing_speed and not speed_applies:
        speed_verdict["note"] = "missing numbers disable this rule"
    verdicts = {"hard40": hard_verdict, "speed15": speed_verdict}
    chosen = next((str(name) for name in rule["order"] if verdicts[str(name)]["applies"]), None)
    config = str(rules[chosen]["config"]) if chosen else str(rule["default_config"])
    return {
        "config": config, "changed": chosen is not None, "rule_applied": chosen,
        "verdicts": verdicts, "values": values,
    }


def evaluate_change_rule(rule: dict[str, Any], values: dict[str, dict[str, Any]], *,
                         baseline_low_position_m: float | None,
                         terrain_start_mean: float | None,
                         terrain_end_mean: float | None,
                         step_speeds_mps: dict[str, float] | None = None) -> dict[str, Any]:
    """Pure halfway decision: first applicable rule in config order, or the default config."""
    if rule.get("schema") == 2:
        return _evaluate_change_rule_s25(rule, values, step_speeds_mps=step_speeds_mps)
    check = rule["check"]
    rules = rule["rules"]
    flat_names = [str(name) for name in check["flat_scenarios"]]
    flat = rules["flat70"]
    no_fall_min = float(flat["no_fall_min"])
    failing: list[str] = []
    missing_flat: list[str] = []
    flat_rows: dict[str, Any] = {}
    for name in flat_names:
        row = values.get(name) or {}
        value = _maybe_float(row.get("no_fall_rate"))
        measured = value is not None
        ok = bool(measured and value >= no_fall_min)
        flat_rows[name] = {"no_fall_rate": value, "min": no_fall_min, "ok": ok,
                           "measured": measured}
        if not measured:
            missing_flat.append(f"no_fall_rate:{name}")
        elif not ok:
            failing.append(name)
    reached_scenario = str(check["reached_scenario"])
    reached_value = _maybe_float((values.get(reached_scenario) or {}).get("reached_rate"))
    reached_measured = reached_value is not None
    reached_min = float(flat["reached_min"])
    reached_ok = bool(reached_measured and reached_value >= reached_min)
    if not reached_measured:
        missing_flat.append(f"reached_rate:{reached_scenario}")
    flat_verdict = {
        "config": flat["config"],
        "measured": bool(not missing_flat),
        "scenarios": flat_rows,
        "failing_no_fall": failing,
        "reached_scenario": reached_scenario,
        "reached_rate": reached_value,
        "reached_min": reached_min,
        "reached_ok": reached_ok,
        "missing": missing_flat,
        # A known below-threshold value already triggers the rule even if another value is missing.
        "applies": bool(failing or (reached_measured and not reached_ok)),
    }
    if not flat_verdict["measured"] and not flat_verdict["applies"]:
        flat_verdict["note"] = "not measured"

    level = rules["level3"]
    roll_scenario = str(check["roll_scenario"])
    roll_signed = _maybe_float((values.get(roll_scenario) or {}).get("signed_mean_roll_deg"))
    roll_size = abs(roll_signed) if roll_signed is not None else None
    roll_measured = roll_signed is not None
    roll_baseline = float(level["baseline_roll_deg"])
    roll_threshold = roll_baseline * (1.0 - float(level["min_roll_reduction"]))
    level_verdict = {
        "config": level["config"],
        "measured": roll_measured,
        "scenario": roll_scenario,
        "signed_mean_roll_deg": roll_signed,
        "abs_signed_mean_roll_deg": roll_size,
        "baseline_roll_deg": roll_baseline,
        "min_roll_reduction": float(level["min_roll_reduction"]),
        "max_roll_deg": roll_threshold,
        "applies": bool(roll_measured and roll_size > roll_threshold + 1e-9),
    }
    if not roll_measured:
        level_verdict["note"] = "not measured"

    pos_rule = rules["pos15"]
    pos_scenario = str(check["low_position_scenario"])
    pos_value = _maybe_float((values.get(pos_scenario) or {}).get("position_median_m"))
    pos_measured = pos_value is not None
    # Fixed card threshold (6.2 cm); J2's v2 median is information only.
    pos_threshold = float(pos_rule["position_m"])
    pos_verdict = {
        "config": pos_rule["config"],
        "measured": pos_measured,
        "scenario": pos_scenario,
        "candidate_position_median_m": pos_value,
        "j2_v2_position_median_m": _maybe_float(baseline_low_position_m),
        "v2_position_median_m": _maybe_float(baseline_low_position_m),
        "threshold_m": pos_threshold,
        "threshold_source": "fixed",
        "applies": bool(pos_measured and pos_value >= pos_threshold - 1e-9),
    }
    if not pos_measured:
        pos_verdict["note"] = "not measured"

    hard = rules["hard70"]
    max_rise = float(hard["max_rise"])
    start = _maybe_float(terrain_start_mean)
    end = _maybe_float(terrain_end_mean)
    hard_measured = start is not None and end is not None
    hard_verdict = {
        "config": hard["config"],
        "measured": hard_measured,
        "status": "measured" if hard_measured else "not measured",
        "metric": str(hard["metrics_key"]),
        "start_mean": start,
        "end_mean": end,
        "rise": None if start is None or end is None else end - start,
        "max_rise": max_rise,
        "window_updates": int(hard["window_updates"]),
        "applies": bool(hard_measured and end - start <= max_rise + 1e-9),
    }
    if not hard_measured:
        hard_verdict["note"] = "not measured"

    verdicts = {
        "flat70": flat_verdict,
        "level3": level_verdict,
        "pos15": pos_verdict,
        "hard70": hard_verdict,
    }
    chosen_rule = next((str(name) for name in rule["order"] if verdicts[str(name)]["applies"]), None)
    config = str(rules[chosen_rule]["config"]) if chosen_rule else str(rule["default_config"])
    return {
        "config": config,
        "changed": chosen_rule is not None,
        "rule_applied": chosen_rule,
        "verdicts": verdicts,
        "values": values,
    }


def configured_robot_usd() -> Path:
    """Host robot USD path: CERBERUS_GO2_ARX5_USD if set, else ladder.yaml robot_usd; must exist."""
    raw = os.environ.get("CERBERUS_GO2_ARX5_USD")
    if not raw:
        import yaml

        config_path = Path(__file__).with_name("ladder.yaml")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        raw = str(config.get("robot_usd") or "")
        if not raw:
            raise RuntimeError(f"robot_usd missing from {config_path}")
    host = Path(raw)
    if not host.is_absolute():
        host = Path(__file__).resolve().parents[2] / host
    host = host.resolve()
    if not host.is_file():
        raise RuntimeError(f"robot USD file missing: {host}")
    return host


def _robot_usd_extra_env(data: Path) -> dict[str, str]:
    """Pass the configured robot USD into a simulator container."""
    return {"CERBERUS_GO2_ARX5_USD": to_container(configured_robot_usd(), data)}


def _run_body_test(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                   out_dir: Path, bodies: list[str], checkpoints: dict[str, str],
                   *, extra: list[str] | None = None, replay_raw: str | None = None,
                   label: str | None = None, container_prefix: str | None = None,
                   cache_suffix: str | None = None) -> tuple[int, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # data:REL or host path, defaulting to the packaged replay arm.
    replay = resolve_data_path(replay_raw, data) if replay_raw else data_rel(REPLAY_ARM_REL, data)
    argv = ["--body", *bodies, "--replay-arm", to_container(replay, data),
            "--out-dir", to_container(out_dir, data)]
    for name in bodies:
        if checkpoints.get(name):
            argv += ["--checkpoint", f"{name}={checkpoints[name]}"]
    argv += list(extra or [])
    argv.append("--resume")
    inner = container_inner("policy/locomotion/eval/body_test.py", argv, data_dir=data,
                            marker="[body_test] STARTED", extra_env=_robot_usd_extra_env(data))
    tag = label or job_id
    rc, _ = run_inner(tag, inner, logs / f"{tag}.log",
                      container_prefix=(container_prefix if container_prefix is not None
                                        else os.environ.get("QUEUE_CONTAINER_NAME", "")),
                      dry_run=args.dry_run, cache_suffix=cache_suffix)
    return rc, out_dir


def _run_body_videos(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                     out_dir: Path, bodies: list[str], checkpoints: dict[str, str],
                     body_json_dir: Path, *, extra: list[str] | None = None,
                     replay_raw: str | None = None, label: str | None = None,
                     terrain_json_dir: Path | None = None,
                     terrain: bool = False,
                     time_limit_s: float | None = None) -> tuple[int, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # data:REL or host path, defaulting to the packaged replay arm.
    replay = resolve_data_path(replay_raw, data) if replay_raw else data_rel(REPLAY_ARM_REL, data)
    argv = ["--body", *bodies, "--body-json", to_container(body_json_dir, data),
            "--fall-json", to_container(body_json_dir, data),
            "--replay-arm", to_container(replay, data),
            "--out-dir", to_container(out_dir, data)]
    if terrain_json_dir is not None:
        argv += ["--terrain-json-dir", to_container(terrain_json_dir, data)]
    if terrain:
        argv.append("--terrain")
    if time_limit_s is not None:
        argv += ["--time-limit-s", format(float(time_limit_s), "g")]
    for name in bodies:
        if checkpoints.get(name):
            argv += ["--checkpoint", f"{name}={checkpoints[name]}"]
    argv += list(extra or [])
    argv.append("--resume")
    inner = container_inner("policy/locomotion/eval/body_videos.py", argv, data_dir=data,
                            marker="[body_videos] STARTED")
    tag = label or job_id
    rc, _ = run_inner(tag, inner, logs / f"{tag}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    return rc, out_dir


def _run_terrain_test(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                      out_dir: Path, bodies: list[str], checkpoints: dict[str, str], *,
                      cells: str | None = None, n_override: int | None = None,
                      policy_path: str | None = None,
                      time_multiplier: float | None = None,
                      extra: list[str] | None = None,
                      label: str | None = None,
                      container_prefix: str | None = None,
                      cache_suffix: str | None = None) -> tuple[int, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--body", *bodies, "--out-dir", to_container(out_dir, data)]
    for name in bodies:
        if checkpoints.get(name):
            argv += ["--checkpoint", f"{name}={checkpoints[name]}"]
    if cells:
        argv += ["--cells", str(cells)]
    if n_override is not None:
        argv += ["--n-override", str(int(n_override))]
    if policy_path:
        argv += ["--policy-path", str(policy_path)]
    if time_multiplier is not None:
        argv += ["--time-multiplier", format(float(time_multiplier), "g")]
    argv += list(extra or [])
    argv.append("--resume")
    inner = container_inner("policy/locomotion/eval/terrain_test.py", argv, data_dir=data,
                            marker="[terrain_test] STARTED", extra_env=_robot_usd_extra_env(data))
    tag = label or job_id
    rc, _ = run_inner(tag, inner, logs / f"{tag}.log",
                      container_prefix=(container_prefix if container_prefix is not None
                                        else os.environ.get("QUEUE_CONTAINER_NAME", "")),
                      dry_run=args.dry_run, cache_suffix=cache_suffix)
    return rc, out_dir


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


# ---- J0 setup proof ------------------------------------------------------------------------------
def _forced_crash_retried(data: Path, logs: Path, base: str, job_id: str) -> bool:
    """One forced crash that must be retried: the marker makes attempt 2 succeed inside kit_retry."""
    marker_host = data / "box_queue" / f"{job_id.lower()}_forced_crash"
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
    rc_crash, out_crash = run_inner(f"{job_id}_forced_crash", inner,
                                    logs / f"{job_id}_forced_crash.log",
                                    retries=1, container_prefix=base)
    return bool(rc_crash == 0 and "retried-ok" in out_crash and "launch 2/" in out_crash
                and "LAUNCH_FAIL" in out_crash)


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

    crash_retried = _forced_crash_retried(data, logs, base, job_id)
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


def cmd_setup_proof_s23(args: argparse.Namespace) -> int:
    job_id = "J0"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    runs = work / "runs" / job_id
    runs.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}j0")
    ckpt_host = data_rel(S22_CKPT_REL, data)
    ckpt_cont = to_container(ckpt_host, data)

    smoke_dir = runs / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_result = smoke_dir / "smoke_result.json"
    smoke_inner = container_inner(
        "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
        ["--smoke", "--config", "joint_body_v2", "--num-envs", "64",
         "--init", ckpt_cont, "--out", to_container(smoke_dir, data),
         "--result", to_container(smoke_result, data), "--headless"],
        data_dir=data, marker="[train_whole_body] STARTED",
    )
    rc_smoke, _ = run_inner(f"{job_id}_smoke", smoke_inner, logs / f"{job_id}_smoke.log",
                            container_prefix=base, dry_run=args.dry_run)

    body_dir = runs / "body_test"
    body_extra = ["--scenarios", "standing_normal,walking_reach", "--n-override", "64"]
    rc_body, _ = _run_body_test(args, work, data, logs, job_id, body_dir, [JOINT_BODY],
                                {JOINT_BODY: ckpt_cont}, extra=body_extra, label=f"{job_id}_body_test")

    video_dir = runs / "video_clip"
    video_extra = ["--scenarios", "standing_normal,walking_reach", "--max-clips", "1",
                   "--stride", "4"]
    rc_video, _ = _run_body_videos(
        args, work, data, logs, job_id, video_dir, [JOINT_BODY], {JOINT_BODY: ckpt_cont},
        body_dir, extra=video_extra, label=f"{job_id}_video",
    )

    if args.dry_run:
        print("[dry-run] forced crash retry proof and upload check probe")
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     smoke_ok=None, body_test_ok=None, forced_crash_retried=None,
                     video_ok=None, queue_ok=None)
        return 0

    smoke_doc = read_json(smoke_result) or {}
    smoke_ok = bool(rc_smoke == 0 and smoke_doc.get("smoke_ok") is True
                    and smoke_doc.get("status", "OK") != "FAILED")
    body_doc = read_json(body_dir / f"body_test_{JOINT_BODY}.json")
    body_summary = _summarize_body_doc(body_doc, JOINT_BODY)
    body_ok = bool(rc_body == 0 and body_summary["complete"])
    crash_ok = _forced_crash_retried(data, logs, base, job_id)
    video_doc = read_json(video_dir / "body_videos.json")
    video_ok = bool(rc_video == 0 and _videos_ok(video_doc))
    probe = work / "results" / f"{job_id}_probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(f"job={job_id} run_id={os.environ.get('QUEUE_RUN_ID')} "
                     f"box_created={os.environ.get('QUEUE_BOX_CREATED')}\n", encoding="utf-8")
    core_ok = smoke_ok and body_ok and crash_ok
    write_result(result, job_id, ok=core_ok, smoke_ok=smoke_ok, body_test_ok=body_ok,
                 body_test=body_summary, forced_crash_retried=crash_ok, video_ok=video_ok,
                 upload_check=f"results/{job_id}_probe.txt", queue_ok=None)
    print(f"[box_jobs] J0 setup_proof_s23 smoke_ok={smoke_ok} body_test_ok={body_ok} "
          f"crash_retried={crash_ok} video_ok={video_ok} result={result}", flush=True)
    return 0 if core_ok else 1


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
               config: str, stage: str, envs: int | None, max_minutes: float,
               resume_host: Path | None, init_host: Path | None,
               iterations: int | None = 100000000, quick_test_minutes: float | None = 10.0,
               fresh_clock: bool = False, out_dir: Path | None = None,
               save_interval: int | None = 250, seed: int | None = 42) -> tuple[str, Path, Path]:
    run_dir = out_dir or (work / "runs" / job_id / "train")
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir / "training_result.json"
    argv = ["--config", config, "--stage", stage]
    if envs is not None:
        argv += ["--num-envs", str(envs)]
    if iterations is not None:
        argv += ["--iterations", str(iterations)]
    argv += ["--max-minutes", f"{max_minutes:g}",
             "--out", to_container(run_dir, data),
             "--result", to_container(result_file, data)]
    if save_interval is not None:
        argv += ["--save-interval", str(save_interval)]
    if quick_test_minutes is not None:
        argv += ["--quick-test-minutes", f"{quick_test_minutes:g}"]
    if seed is not None:
        argv += ["--seed", str(seed)]
    argv.append("--headless")
    if resume_host is not None:
        argv += ["--resume", to_container(resume_host, data)]
    elif init_host is not None:
        argv += ["--init", to_container(init_host, data)]
    if fresh_clock:
        argv.append("--fresh-clock")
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


def _resolve_path_value(path_from: str, work: Path) -> Any:
    if ":" not in path_from:
        raise JobError(f"expected PATH:JSONPATH, got {path_from!r}")
    rel, jsonpath = path_from.split(":", 1)
    path = Path(rel) if Path(rel).is_absolute() else work / rel
    doc: Any = read_json(path)
    for part in [p for p in jsonpath.split(".") if p]:
        if not isinstance(doc, dict) or part not in doc:
            raise JobError(f"{path}: missing {jsonpath!r}")
        doc = doc[part]
    return doc


def _resolve_config(config: str | None, config_from: str | None, work: Path) -> str:
    if config:
        return str(config)
    if not config_from:
        raise JobError("train needs --config or --config-from PATH:JSONPATH")
    doc = _resolve_path_value(config_from, work)
    if not isinstance(doc, str) or not doc:
        raise JobError(f"{config_from!r} is not a config name")
    return doc


def _second_lane_control(work: Path, action: str, *, grace_s: float = 60.0,
                         helper_pid: Any = None, state_rel: str | None = None) -> dict[str, Any]:
    """Pause/resume/stop the J3b child via second_lane state (never signals J3)."""
    try:
        if str(_REPO_ROOT) not in sys.path:  # run as a plain script on the box
            sys.path.insert(0, str(_REPO_ROOT))
        from scripts.box import second_lane
    except Exception as exc:  # noqa: BLE001 - second lane must never break J3/J4
        return {"ok": False, "error": str(exc)}
    old_state_rel = os.environ.get("CERBERUS_LANE_STATE_REL")
    if state_rel:
        os.environ["CERBERUS_LANE_STATE_REL"] = str(state_rel)
    try:
        if action == "stop_helper":
            return {"ok": True, "stopped": second_lane.stop_helper(helper_pid)}
        return {"ok": True, **second_lane.control(work, action, grace_s=grace_s)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    finally:
        if state_rel:
            if old_state_rel is None:
                os.environ.pop("CERBERUS_LANE_STATE_REL", None)
            else:
                os.environ["CERBERUS_LANE_STATE_REL"] = old_state_rel


def _prewrite_second_lane_result(work: Path) -> None:
    path = work / "results" / "second_lane.json"
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"schema": 1, "job": "second_lane", "status": "pending",
                               "deferred": False, "reason": None}, indent=2,
                              sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _spawn_second_lane(args: argparse.Namespace, work: Path, data: Path) -> dict[str, Any]:
    """Start the detached J3b helper before J3a training; never waits for it."""
    result_path = work / "results" / "second_lane.json"
    existing = read_json(result_path) or {}
    if existing.get("status") not in (None, "pending"):
        return {"started": False, "reason": f"second_lane already finished: {existing.get('status')}"}
    # A retried J3a must not leave the first try's helper and J3b running next to the new ones.
    old_state = read_json(work / "runs" / "J3a" / "second_lane_state.json") or {}
    if _second_lane_control(work, "stop_helper", helper_pid=old_state.get("helper_pid")).get("stopped"):
        _second_lane_control(work, "stop")
    _prewrite_second_lane_result(work)
    helper = _REPO_ROOT / "scripts" / "box" / "second_lane.py"
    if not helper.is_file():
        return {"started": False, "reason": "second_lane.py missing"}
    j3b_argv = [sys.executable, str(_REPO_ROOT / "scripts" / "box" / "box_jobs.py"),
                "practice_train_s25", "--work-dir", str(work), "--data-dir", str(data),
                "--result", str(work / "results" / "J3b.json"), "--job-id", "J3b",
                "--max-minutes", format(float(getattr(args, "practice_max_minutes", None) or 50.0), "g")]
    if getattr(args, "practice_script", None):
        j3b_argv += ["--script", str(args.practice_script)]
    if getattr(args, "practice_config", None):
        j3b_argv += ["--config", str(args.practice_config)]
    if getattr(args, "practice_init", None):
        j3b_argv += ["--init", str(args.practice_init)]
    if getattr(args, "practice_dataset", None):
        j3b_argv += ["--dataset", str(args.practice_dataset)]
    if getattr(args, "practice_args", None):
        j3b_argv += ["--extra-args", str(args.practice_args)]
    helper_argv = [
        sys.executable, str(helper), "--work-dir", str(work), "--data-dir", str(data),
        "--j3b-cmd", shlex.join(j3b_argv), "--j3b-container", "cerberus_lane2_j3b",
        "--j3a-job", "J3a", "--j3h-job", "J3h", "--j3c-job", "J3c", "--j4-job", "J4",
        "--phase-seconds", format(float(getattr(args, "second_lane_phase_seconds", None) or 600.0), "g"),
        "--gpu-sample-seconds", "5",
        "--loss-limit", format(float(getattr(args, "second_lane_loss_limit", None) or 0.20), "g"),
        "--max-j3b-tries", "3", "--stop-grace-s", "60",
    ]
    helper_log = work / "logs" / "second_lane.log"
    helper_log.parent.mkdir(parents=True, exist_ok=True)
    with helper_log.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(helper_argv, cwd=str(_REPO_ROOT), stdin=subprocess.DEVNULL,
                                stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    state = work / "runs" / "J3a" / "second_lane_state.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    tmp = state.with_name(state.name + ".tmp")
    tmp.write_text(json.dumps({"schema": 1, "helper_pid": int(proc.pid),
                               "phase": "starting", "paused": False, "stopped": False},
                              indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, state)
    return {"started": True, "helper_pid": int(proc.pid), "helper_log": str(helper_log),
            "j3b_cmd": shlex.join(j3b_argv)}


def cmd_train(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None)
    if not job_id:
        raise JobError("train needs --job-id")
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    run_dir = work / "runs" / job_id / "train"
    config = _resolve_config(args.config, args.config_from, work)
    envs = args.num_envs
    if envs is None and getattr(args, "num_envs_from", None):
        value = _resolve_path_value(args.num_envs_from, work)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise JobError(f"{args.num_envs_from!r} is not a positive num_envs: {value!r}")
        envs = int(value)
    own = _latest_checkpoint(run_dir)
    fresh = own is None
    if own is not None:
        resume_host = own
        resumed_from = f"own:{own}"
        resume_note = "own"
    else:
        ckpt = None
        resume_note = "seed"
        if args.from_job:
            ckpt, resume_note = _checkpoint_from_job(work, args.from_job)
            if ckpt is None:
                raise JobError(f"no checkpoint for {args.from_job} in results or runs/{args.from_job}/train")
            resumed_from = f"{args.from_job}:{ckpt}"
        elif args.seed:
            path = resolve_data_path(args.seed, data)
            if not path.is_file():
                if args.dry_run:
                    ckpt = path
                elif job_id == "J8":
                    return _skip_job(result, job_id,
                                     f"J8 init checkpoint missing: {path} "
                                     "(package box_data/s25/checkpoints/go2_arx5_joint_body_v1_init.pt)")
                else:
                    raise JobError(f"seed checkpoint missing: {path}")
            else:
                ckpt = path
            resumed_from = f"seed:{ckpt}"
        if ckpt is None:
            raise JobError("train needs --seed or --from-job")
        resume_host = ckpt
    inner, run_dir, train_result = _train_cmd(
        args, work, data, job_id, config=config, stage=args.stage, envs=envs,
        max_minutes=float(args.max_minutes), resume_host=resume_host, init_host=None,
        iterations=None, quick_test_minutes=args.quick_test_minutes, fresh_clock=fresh,
        out_dir=run_dir, save_interval=getattr(args, "save_interval", None), seed=None,
    )
    second_lane: dict[str, Any] | None = None
    if args.dry_run:
        if getattr(args, "second_lane", False):
            print("[dry-run] second_lane helper detached before J3a train", flush=True)
    else:
        if job_id == "J3c":
            second_lane = _second_lane_control(work, "resume")
            print(f"[box_jobs] J3c second_lane resume={second_lane}", flush=True)
        elif getattr(args, "second_lane", False):
            second_lane = _spawn_second_lane(args, work, data)
            print(f"[box_jobs] {job_id} second_lane spawn={second_lane}", flush=True)
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, config=config,
                     stage=args.stage, fresh_clock=fresh, resumed_from=resumed_from,
                     checkpoint_note=resume_note, num_envs=envs,
                     max_minutes=float(args.max_minutes), has_checkpoint=None,
                     last_checkpoint=None)
        return 0
    if job_id == "J3c":
        stop_info = _second_lane_control(work, "stop")
        print(f"[box_jobs] J3c second_lane stop={stop_info}", flush=True)
        second_lane = {"resume": second_lane, "stop": stop_info}
    doc = read_json(train_result) or {}
    # A failed ONNX export is reported in export_ok but never fails the job.
    ok = bool(rc == 0 and doc and doc.get("status", "OK") != "FAILED")
    last_ckpt, ckpt_note = _resolve_checkpoint(doc.get("last_checkpoint"), run_dir, data)
    has_checkpoint = bool(last_ckpt and Path(last_ckpt).is_file())
    write_result(result, job_id, ok=ok, config=config, stage=args.stage,
                 fresh_clock=fresh, resumed_from=resumed_from,
                 checkpoint_note=resume_note,
                 max_minutes=float(args.max_minutes), last_checkpoint=last_ckpt,
                 last_checkpoint_note=ckpt_note, has_checkpoint=has_checkpoint,
                 export_ok=doc.get("export_ok"), trainer_status=doc.get("status"),
                 short_ok=doc.get("short_ok"), updates_per_hour=doc.get("updates_per_hour"),
                 num_envs=doc.get("num_envs"), minutes=doc.get("minutes"),
                 updates_done=doc.get("updates_done"),
                 stopped_by_time=doc.get("stopped_by_time"), stage_log=doc.get("stage_log"),
                 second_lane=second_lane)
    print(f"[box_jobs] {job_id} train rc={rc} ok={ok} config={config} stage={args.stage} "
          f"fresh_clock={fresh} has_checkpoint={has_checkpoint} max_minutes={args.max_minutes:g}",
          flush=True)
    return 0 if ok else 1


# ---- J6 body_test --------------------------------------------------------------------------------
def cmd_body_test(args: argparse.Namespace) -> int:
    work, data, logs = _paths(args)
    if getattr(args, "body", None):
        job_id = getattr(args, "job_id", None) or "J6"
        result = result_path_of(args, job_id)
        bodies = list(args.body)
        out_dir = work / "runs" / (getattr(args, "out_subdir", None) or job_id)
        checkpoints, hosts, notes, errors = _resolve_checkpoints(
            list(getattr(args, "checkpoint", None) or []), work, data, dry_run=args.dry_run)
        for name in bodies:
            if name not in notes:
                errors.append(f"{name}: no --checkpoint given")
        last_checkpoint = hosts.get(JOINT_BODY_V2) or next(iter(hosts.values()), None)
        if errors:
            write_result(result, job_id, ok=False, complete=False, test_ok=False,
                         bodies={}, errors=errors, checkpoints=hosts,
                         checkpoint_notes=notes, last_checkpoint=last_checkpoint)
            print(f"[box_jobs] {job_id} body_test checkpoint errors={errors}", flush=True)
            return 1
        extra: list[str] = []
        if getattr(args, "scenarios", None):
            extra += ["--scenarios", str(args.scenarios)]
        if getattr(args, "n_override", None) is not None:
            extra += ["--n-override", str(args.n_override)]
        if not args.dry_run:
            # Keep the tested checkpoint on disk even if the test is killed by its timeout.
            write_result(result, job_id, ok=False, complete=False, test_ok=False,
                         bodies={}, checkpoints=hosts, checkpoint_notes=notes,
                         last_checkpoint=last_checkpoint)
        rc, _ = _run_body_test(
            args, work, data, logs, job_id, out_dir, bodies, checkpoints,
            extra=extra, replay_raw=getattr(args, "replay_arm", None),
        )
        if args.dry_run:
            write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                         test_ok=None, complete=None, checkpoints=hosts,
                         checkpoint_notes=notes, last_checkpoint=last_checkpoint)
            return 0
        summaries = {
            name: _summarize_body_doc(read_json(out_dir / f"body_test_{name}.json"), name)
            for name in bodies
        }
        complete = bool(rc == 0 and all(item["complete"] for item in summaries.values()))
        fields: dict[str, Any] = {
            "bodies": summaries, "out_dir": str(out_dir), "complete": complete,
            "test_ok": complete, "checkpoints": hosts, "checkpoint_notes": notes,
            "last_checkpoint": last_checkpoint,
        }
        if JOINT_BODY in summaries:
            fields["s22_body_result"] = bool(summaries[JOINT_BODY]["complete"])
        write_result(result, job_id, ok=complete, **fields)
        print(f"[box_jobs] {job_id} body_test complete={complete} rc={rc} "
              f"bodies={','.join(bodies)}", flush=True)
        return 0 if complete else 1

    job_id = "J6"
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
    argv = ["--body", JOINT_BODY, V21_BODY,
            "--replay-arm", to_container(replay, data),
            "--out-dir", to_container(out_dir, data)]
    if ckpt is not None:
        argv += ["--checkpoint", f"{JOINT_BODY}={to_container(ckpt, data)}"]
    argv += ["--checkpoint", f"{V21_BODY}={to_container(v21, data)}"]
    argv.append("--resume")
    inner = container_inner("policy/locomotion/eval/body_test.py", argv, data_dir=data,
                            marker="[body_test] STARTED", extra_env=_robot_usd_extra_env(data))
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
        gate = doc.get("gates") if isinstance(doc, dict) else None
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


# ---- J3 go/no_go ---------------------------------------------------------------------------------
def cmd_go_no_go(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J3"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    try:
        rule = load_go_rule(getattr(args, "go_rule", None))
    except JobError as exc:
        write_result(result, job_id, ok=False, go=True, measured=False, note="J3 not measured",
                     config=None, variant=None, error=str(exc))
        print(f"[box_jobs] {job_id} go_no_go rule error: {exc}", flush=True)
        return 1
    baseline_body = str(rule["baseline_body"])
    candidate_body = str(rule["candidate_body"])
    scenarios = [str(name) for name in rule["scenarios"]]
    out_dir = work / "runs" / (getattr(args, "out_subdir", None) or f"{job_id}/body_test")
    from_job = getattr(args, "from_job", None) or "J2"
    ckpt_host, ckpt_note = _checkpoint_from_job(work, from_job)
    if ckpt_host is None and not args.dry_run:
        write_result(result, job_id, ok=False, go=True, measured=False, note="J3 not measured",
                     config=str(rule["main_config"]), variant=None, checkpoint_note=ckpt_note,
                     error=f"no checkpoint for {from_job} in results or runs/{from_job}/train")
        print(f"[box_jobs] {job_id} go_no_go: no checkpoint from {from_job}", flush=True)
        return 1
    ckpt = ckpt_host if ckpt_host is not None else work / "missing_j2_checkpoint.pt"
    if not args.dry_run:
        # A killed or timed-out J3 must still leave a valid default for J4.
        write_result(result, job_id, ok=False, go=True, measured=False, note="J3 not measured",
                     config=str(rule["main_config"]), variant=None,
                     last_checkpoint=str(ckpt_host), checkpoint_note=ckpt_note)
    extra = ["--scenarios", ",".join(scenarios), "--n-override", str(int(rule["n_override"]))]
    rc, _ = _run_body_test(args, work, data, logs, job_id, out_dir, [candidate_body],
                           {candidate_body: to_container(ckpt, data)}, extra=extra,
                           replay_raw=getattr(args, "replay_arm", None))
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, go=None,
                     measured=None)
        return 0
    baseline_json = Path(args.baseline_json) if getattr(args, "baseline_json", None) else (
        work / "runs" / "body_test_full" / f"body_test_{baseline_body}.json"
    )
    if not baseline_json.is_absolute():
        baseline_json = work / baseline_json
    candidate_json = out_dir / f"body_test_{candidate_body}.json"
    baseline_doc = read_json(baseline_json)
    candidate_doc = read_json(candidate_json)
    baseline_metrics = _scenario_metrics(baseline_doc, baseline_body, scenarios)
    candidate_metrics = _scenario_metrics(candidate_doc, candidate_body, scenarios)
    angle_scenario = str(rule["angle_scenario"])
    pos_scenario = str(rule["position_scenario"])
    measured = bool(
        rc == 0 and isinstance(candidate_doc, dict)
        and isinstance(baseline_doc, dict)
        and baseline_metrics[angle_scenario]["angle_median_deg"] is not None
        and baseline_metrics[pos_scenario]["position_median_m"] is not None
        and all(candidate_metrics[name]["no_fall_rate"] is not None for name in scenarios)
        and candidate_metrics[angle_scenario]["angle_median_deg"] is not None
        and candidate_metrics[pos_scenario]["position_median_m"] is not None
    )
    inputs = {"baseline": baseline_metrics, "candidate": candidate_metrics,
              "thresholds": rule, "baseline_json": str(baseline_json),
              "candidate_json": str(candidate_json)}
    if not measured:
        write_result(result, job_id, ok=False, go=True, measured=False, note="J3 not measured",
                     config=str(rule["main_config"]), variant=None, inputs=inputs, rc=rc,
                     last_checkpoint=str(ckpt_host), checkpoint_note=ckpt_note)
        print(f"[box_jobs] {job_id} go_no_go not measured; treating as go=true", flush=True)
        return 1
    evaluation = evaluate_go_rule(rule, baseline_metrics, candidate_metrics)
    write_result(result, job_id, ok=True, note="", measured=True, inputs=inputs,
                 conditions=evaluation["conditions"],
                 failed_conditions=evaluation["failed_conditions"],
                 go=evaluation["go"], variant=evaluation["variant"],
                 config=evaluation["config"], last_checkpoint=str(ckpt_host),
                 checkpoint_note=ckpt_note)
    print(f"[box_jobs] {job_id} go_no_go go={evaluation['go']} config={evaluation['config']} "
          f"failed={evaluation['failed_conditions']}", flush=True)
    return 0


# ---- J7 body_videos ------------------------------------------------------------------------------
def cmd_body_videos(args: argparse.Namespace) -> int:
    work, data, logs = _paths(args)
    if getattr(args, "body", None):
        job_id = getattr(args, "job_id", None) or "J7"
        result = result_path_of(args, job_id)
        bodies = list(args.body)
        out_dir = work / "runs" / (getattr(args, "out_subdir", None) or job_id)
        body_json_dir = work / "runs" / (
            getattr(args, "body_json_subdir", None) or "body_test_full"
        )
        checkpoints, hosts, notes, errors = _resolve_checkpoints(
            list(getattr(args, "checkpoint", None) or []), work, data, dry_run=args.dry_run)
        for name in bodies:
            if name not in notes:
                errors.append(f"{name}: no --checkpoint given")
        if errors:
            write_result(result, job_id, ok=False, complete=False, videos_ok=False,
                         errors=errors, checkpoints=hosts, checkpoint_notes=notes)
            print(f"[box_jobs] {job_id} body_videos checkpoint errors={errors}", flush=True)
            return 1
        extra: list[str] = []
        for attr, flag in (("scenarios", "--scenarios"), ("stride", "--stride"),
                           ("fps", "--fps"), ("max_clips", "--max-clips"),
                           ("clips", "--clips")):
            value = getattr(args, attr, None)
            if value is not None:
                extra += [flag, str(value)]
        if getattr(args, "standing_only", False):
            extra.append("--standing-only")
        if getattr(args, "side_by_side", False):
            extra.append("--side-by-side")
        terrain_raw = getattr(args, "terrain_json_dir", None)
        terrain_dir = None
        if terrain_raw:
            terrain_path = Path(terrain_raw)
            terrain_dir = terrain_path if terrain_path.is_absolute() else work / "runs" / terrain_path
        # Terrain pass first, then the flat pass; a failed terrain pass must not stop the flat pass.
        passes = [True, False] if getattr(args, "both_passes", False) else [
            bool(getattr(args, "terrain", False))]
        pass_rcs: list[int] = []
        pass_labels: list[str] = []
        for terrain_pass in passes:
            label = f"{job_id}_{'terrain' if terrain_pass else 'flat'}" if len(passes) > 1 else None
            if label:
                pass_labels.append(label)
            if terrain_pass:
                time_limit = getattr(args, "terrain_time_limit_s", None)
            else:
                time_limit = getattr(args, "flat_time_limit_s", None)
            rc, _ = _run_body_videos(
                args, work, data, logs, job_id, out_dir, bodies, checkpoints, body_json_dir,
                extra=extra, replay_raw=getattr(args, "replay_arm", None), label=label,
                terrain_json_dir=terrain_dir, terrain=terrain_pass,
                time_limit_s=time_limit,
            )
            pass_rcs.append(rc)
        if args.dry_run:
            write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                         videos_ok=None, complete=None, checkpoints=notes)
            return 0
        doc = read_json(out_dir / "body_videos.json")
        readable = isinstance(doc, dict) and isinstance(doc.get("clips"), list)
        clips = doc.get("clips") if readable else []
        recorded = [
            c for c in clips
            if isinstance(c, dict) and str(c.get("status", "")).upper().startswith(("RECORDED", "OK", "DONE", "WRITTEN", "SUCCESS"))
        ]
        skipped = [
            c.get("name") for c in clips
            if isinstance(c, dict) and str(c.get("status", "")).upper().startswith("SKIPPED")
        ]
        complete = bool(all(r == 0 for r in pass_rcs) and readable)
        videos_ok = bool(readable and recorded)  # at least one clip recorded and JSON readable
        pass_failures = [
            {"pass": name, "rc": rc}
            for name, rc in zip(pass_labels, pass_rcs)
            if rc != 0
        ]
        write_result(result, job_id, ok=videos_ok, videos_ok=videos_ok, clips=clips,
                     recorded_clips=[c.get("name") for c in recorded],
                     skipped_clips=skipped, readable_json=readable,
                     replay_differs=(doc or {}).get("replay_differs"),
                     notes=(doc or {}).get("notes"), complete=complete, checkpoints=hosts,
                     checkpoint_notes=notes, out_dir=str(out_dir), pass_rcs=pass_rcs,
                     pass_failures=pass_failures,
                     terrain_json_dir=str(terrain_dir) if terrain_dir else None)
        print(f"[box_jobs] {job_id} body_videos ok={videos_ok} complete={complete} "
              f"recorded={len(recorded)} skipped={len(skipped)} clips={len(clips)} "
              f"pass_rcs={pass_rcs}", flush=True)
        return 0 if videos_ok else 1

    job_id = "J7"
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
        argv = ["--body", JOINT_BODY, V21_BODY,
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
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, videos_ok=None)
        return 0
    doc = read_json(out_dir / "body_videos.json")
    clips = doc.get("clips") if isinstance(doc, dict) and isinstance(doc.get("clips"), list) else []
    complete = bool(rc == 0 and isinstance(doc, dict) and isinstance(doc.get("clips"), list))
    videos_ok = bool(complete and _videos_ok(doc))
    write_result(result, job_id, ok=complete, videos_ok=videos_ok,
                 clips=clips, notes=(doc or {}).get("notes"), complete=complete,
                 standing_only=not normal)
    print(f"[box_jobs] J7 body_videos complete={complete} videos_ok={videos_ok} "
          f"clips={len(clips)} rc={rc}", flush=True)
    return 0 if complete else 1


# ---- camera stills --------------------------------------------------------------------------------
def cmd_camera_stills(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J7"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    base = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}{job_id.lower()}")
    out_root = work / "runs" / (getattr(args, "out_subdir", None) or job_id)
    results: dict[str, Any] = {}
    setups = [s.strip() for s in str(getattr(args, "setups", None) or "drawer,pick_place").split(",")
              if s.strip()]
    candidates = getattr(args, "candidates", None)
    for setup in setups:
        out_dir = out_root / setup
        out_dir.mkdir(parents=True, exist_ok=True)
        argv = ["--render", "--setup", setup, "--out", to_container(out_dir, data), "--headless"]
        if candidates:
            argv += ["--candidates", str(candidates)]
        inner = container_inner("scripts/box/camera_stills.py", argv, data_dir=data,
                                python_exe=ISAACLAB_SH)
        rc, _ = run_inner(f"{job_id}_{setup}", inner, logs / f"{job_id}_{setup}.log",
                          container_prefix=base, dry_run=args.dry_run,
                          timeout_s=getattr(args, "launch_timeout_s", None))
        if args.dry_run:
            results[setup] = {"rc": rc}
            continue
        doc = read_json(out_dir / f"stills_{setup}.json")
        ok = bool(rc == 0 and isinstance(doc, dict) and doc.get("setup") == setup)
        results[setup] = {
            "rc": rc, "ok": ok, "out": str(out_dir),
            "json": str(out_dir / f"stills_{setup}.json"),
            "images": (doc or {}).get("images"),
        }
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, stills_ok=None)
        return 0
    stills_ok = all(item.get("ok") for item in results.values())
    write_result(result, job_id, ok=True, stills_ok=stills_ok, optional=True, setups=results)
    print(f"[box_jobs] {job_id} camera_stills stills_ok={stills_ok} optional=True", flush=True)
    return 0


# ---- queue jobs ----------------------------------------------------------------------------------
def _s24_replay(args: argparse.Namespace) -> str:
    return getattr(args, "replay_arm", None) or f"data:{S24_REPLAY_ARM_REL}"


def _s24_checkpoints(data: Path, bodies: list[str]) -> dict[str, str]:
    v2 = to_container(data_rel(S24_V2_CKPT_REL, data), data)
    v21 = to_container(data_rel(S24_V21_CKPT_REL, data), data)
    mapping = {JOINT_BODY_V2: v2, JOINT_BODY_V3: v2, V21_BODY: v21}
    return {name: mapping[name] for name in bodies}


def _run_one_still(args: argparse.Namespace, data: Path, logs: Path, job_id: str,
                   out_dir: Path, setup: str, label: str) -> tuple[int, bool]:
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--render", "--setup", setup, "--out", to_container(out_dir, data), "--headless"]
    inner = container_inner("scripts/box/camera_stills.py", argv, data_dir=data,
                            python_exe=ISAACLAB_SH)
    prefix = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}{job_id.lower()}")
    rc, _ = run_inner(label, inner, logs / f"{label}.log",
                      container_prefix=prefix, dry_run=args.dry_run)
    if args.dry_run:
        return rc, False
    doc = read_json(out_dir / f"stills_{setup}.json")
    return rc, bool(rc == 0 and isinstance(doc, dict) and doc.get("setup") == setup)


def _j2_low_baseline(work: Path, scenario: str) -> float | None:
    res = read_json(work / "results" / "J2.json") or {}
    bodies = res.get("bodies") if isinstance(res.get("bodies"), dict) else {}
    row = (((bodies.get(JOINT_BODY_V2) or {}).get("scenarios") or {}).get(scenario) or {})
    value = _maybe_float(row.get("position_median_m"))
    if value is not None:
        return value
    raw = read_json(work / "runs" / "J2" / "body_test" / f"body_test_{JOINT_BODY_V2}.json")
    summary = _summarize_body_doc(raw, JOINT_BODY_V2)
    return _maybe_float(((summary.get("scenarios") or {}).get(scenario) or {}).get("position_median_m"))


def _write_halfway_default(result: Path, job_id: str, config: str, **extra: Any) -> None:
    # Prewrite a no-change decision so a killed or timed-out check still lets J5 train.
    write_result(result, job_id, ok=False, measured=False, note="J4 not measured",
                 config=config, changed=False, rule_applied=None, verdicts={}, **extra)


def cmd_setup_proof_s24(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J0"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    runs = work / "runs" / job_id
    runs.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}j0")
    config = str(getattr(args, "config", None) or "joint_body_v3")
    body_card = str(getattr(args, "body_card", None) or (
        "go2_arx5_joint_body_v3" if config == "joint_body_v3" else f"go2_arx5_{config}"))
    checkpoint_rel = str(getattr(args, "checkpoint_rel", None) or S24_V2_CKPT_REL)
    v2_host = data_rel(checkpoint_rel, data)
    v2 = to_container(v2_host, data)
    parts_path = runs / "parts.json"
    parts: dict[str, Any] = {}
    if not args.dry_run:
        loaded = read_json(parts_path) or {}
        if isinstance(loaded.get("parts"), dict):
            parts = dict(loaded["parts"])

    def part_passed(name: str) -> bool:
        entry = parts.get(name)
        return bool(isinstance(entry, dict) and entry.get("ok") is True)

    def store_part(name: str, entry: dict[str, Any]) -> None:
        parts[name] = entry
        if not args.dry_run:
            tmp = parts_path.with_name(parts_path.name + ".tmp")
            tmp.write_text(json.dumps({"schema": 1, "parts": parts}, indent=2,
                                      sort_keys=True, default=str) + "\n", encoding="utf-8")
            os.replace(tmp, parts_path)

    smoke_dir = runs / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_result = smoke_dir / "smoke_result.json"

    body_dir = runs / "body_test"
    terrain_dir = runs / "terrain_test"
    still_dir = runs / "still"
    video_dir = runs / "video_clip"
    speed_dir = runs / "speed"
    speed_result = speed_dir / "training_result.json"
    speed_dir.mkdir(parents=True, exist_ok=True)

    if part_passed("smoke"):
        smoke_ok = True
    else:
        smoke_inner = container_inner(
            "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
            ["--smoke", "--config", config, "--num-envs", str(int(args.envs)),
             "--init", v2, "--out", to_container(smoke_dir, data),
             "--result", to_container(smoke_result, data), "--headless"],
            data_dir=data, marker="[train_whole_body] STARTED",
        )
        rc_smoke, _ = run_inner(f"{job_id}_smoke", smoke_inner, logs / f"{job_id}_smoke.log",
                                container_prefix=base, dry_run=args.dry_run)
        if args.dry_run:
            smoke_ok = False
        else:
            smoke_doc = read_json(smoke_result) or {}
            smoke_ok = bool(rc_smoke == 0 and smoke_doc.get("smoke_ok") is True
                            and smoke_doc.get("status", "OK") != "FAILED")
            store_part("smoke", {"ok": smoke_ok, "rc": rc_smoke})

    if part_passed("body_test"):
        body_ok = True
        body_summary = parts["body_test"].get("summary") or {}
    else:
        body_extra = ["--scenarios", args.body_scenarios, "--n-override", str(int(args.n))]
        rc_body, _ = _run_body_test(
            args, work, data, logs, job_id, body_dir, [body_card],
            {body_card: v2}, extra=body_extra, replay_raw=_s24_replay(args),
            label=f"{job_id}_body_test",
        )
        if args.dry_run:
            body_ok, body_summary = False, {}
        else:
            body_doc = read_json(body_dir / f"body_test_{body_card}.json")
            body_summary = _summarize_body_doc(body_doc, body_card)
            body_ok = bool(rc_body == 0 and _body_complete(
                body_doc, body_card, args.body_scenarios.split(",")))
            store_part("body_test", {"ok": body_ok, "summary": body_summary})

    if part_passed("terrain_test"):
        terrain_ok = True
        terrain_cells = parts["terrain_test"].get("cells") or args.terrain_cells.split(",")
    else:
        rc_terrain, _ = _run_terrain_test(
            args, work, data, logs, job_id, terrain_dir, [body_card], {body_card: v2},
            cells=args.terrain_cells, n_override=int(args.n), label=f"{job_id}_terrain_test",
        )
        if args.dry_run:
            terrain_ok, terrain_cells = False, args.terrain_cells.split(",")
        else:
            terrain_doc = read_json(terrain_dir / f"terrain_test_{body_card}.json")
            terrain_cells = args.terrain_cells.split(",")
            terrain_ok = bool(rc_terrain == 0 and _terrain_complete(
                terrain_doc, body_card, terrain_cells))
            store_part("terrain_test", {"ok": terrain_ok, "cells": terrain_cells})

    if part_passed("still"):
        still_ok = True
    else:
        rc_still, still_setup_ok = _run_one_still(
            args, data, logs, job_id, still_dir, args.still_setup, f"{job_id}_still")
        still_ok = bool(rc_still == 0 and still_setup_ok)
        if not args.dry_run:
            store_part("still", {"ok": still_ok, "rc": rc_still})

    if part_passed("video"):
        video_ok = True
    else:
        video_extra = ["--scenarios", args.body_scenarios, "--max-clips", "1", "--stride", "4"]
        rc_video, _ = _run_body_videos(
            args, work, data, logs, job_id, video_dir, [body_card], {body_card: v2},
            body_dir, extra=video_extra, replay_raw=_s24_replay(args), label=f"{job_id}_video",
        )
        if args.dry_run:
            video_ok = False
        else:
            video_doc = read_json(video_dir / "body_videos.json")
            video_ok = bool(rc_video == 0 and _videos_ok(video_doc))
            store_part("video", {"ok": video_ok, "rc": rc_video})

    min_uph = float(args.speed_min_updates_per_hour)
    if part_passed("speed"):
        speed_ok = True
        cached_speed = parts["speed"]
        updates_per_hour = _maybe_float(cached_speed.get("updates_per_hour"))
        chosen_envs = int(cached_speed.get("num_envs") or args.speed_envs)
        lowered = bool(cached_speed.get("lowered"))
        speed_summary = cached_speed.get("speed") or {}
    else:
        speed_inner = container_inner(
            "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
            ["--config", config, "--stage", "long",
             "--num-envs", str(int(args.speed_envs)),
             "--iterations", "100000000", "--max-minutes", f"{float(args.speed_minutes):g}",
             "--quick-test-minutes", "99999", "--save-interval", "250",
             "--resume", v2, "--fresh-clock", "--out", to_container(speed_dir, data),
             "--result", to_container(speed_result, data), "--headless"],
            data_dir=data, marker="[train_whole_body] STARTED",
        )
        rc_speed, _ = run_inner(f"{job_id}_speed", speed_inner, logs / f"{job_id}_speed.log",
                                container_prefix=base, dry_run=args.dry_run)
        if args.dry_run:
            speed_ok, updates_per_hour, chosen_envs, lowered, speed_summary = (
                False, None, None, False, {})
        else:
            speed_doc = read_json(speed_result) or {}
            measured = throughput_from_metrics(speed_dir / "metrics.jsonl")
            updates_per_hour = _maybe_float(measured.get("updates_per_hour"))
            if updates_per_hour is not None and updates_per_hour >= min_uph:
                chosen_envs = int(args.speed_envs)
            else:
                chosen_envs = int(args.speed_lowered_envs)
            lowered = chosen_envs != int(args.speed_envs)
            speed_ok = bool(rc_speed == 0 and speed_doc.get("status", "OK") != "FAILED"
                            and measured.get("ok"))
            speed_summary = {
                **measured,
                "updates_per_hour": updates_per_hour,
                "num_envs_measured": int(args.speed_envs),
                "min_updates_per_hour": min_uph,
                "num_envs": chosen_envs,
                "lowered": lowered,
                "result_updates_per_hour": speed_doc.get("updates_per_hour"),
                "minutes": float(args.speed_minutes),
            }
            store_part("speed", {"ok": speed_ok, "updates_per_hour": updates_per_hour,
                                 "num_envs": chosen_envs, "lowered": lowered,
                                 "speed": speed_summary})

    if args.dry_run:
        print("[dry-run] forced crash retry proof and upload check probe")
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     smoke_ok=None, body_test_ok=None, terrain_ok=None,
                     forced_crash_retried=None, still_ok=None, video_ok=None,
                     speed_ok=None, updates_per_hour=None, num_envs=None, queue_ok=None)
        return 0

    # The speed run's checkpoint is discarded; J3 starts from the packaged v2 checkpoint.
    for path in speed_dir.glob("model_*.pt*"):
        try:
            path.unlink()
        except OSError:
            pass
    if part_passed("crash"):
        crash_ok = True
    else:
        crash_ok = _forced_crash_retried(data, logs, base, job_id)
        store_part("crash", {"ok": crash_ok})
    probe = work / "results" / f"{job_id}_probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(f"job={job_id} run_id={os.environ.get('QUEUE_RUN_ID')} "
                     f"box_created={os.environ.get('QUEUE_BOX_CREATED')}\n", encoding="utf-8")
    core_ok = smoke_ok and body_ok and terrain_ok and crash_ok and speed_ok
    write_result(result, job_id, ok=core_ok, smoke_ok=smoke_ok, body_test_ok=body_ok,
                 body_test=body_summary, terrain_ok=terrain_ok, terrain=terrain_cells,
                 forced_crash_retried=crash_ok, still_ok=still_ok, video_ok=video_ok,
                 speed_ok=speed_ok, speed=speed_summary, updates_per_hour=updates_per_hour,
                 num_envs=chosen_envs, num_envs_lowered=lowered,
                 upload_check=f"results/{probe.name}", queue_ok=None)
    print(f"[box_jobs] {job_id} setup_proof_s24 smoke_ok={smoke_ok} body_test_ok={body_ok} "
          f"terrain_ok={terrain_ok} crash_retried={crash_ok} speed_ok={speed_ok} "
          f"updates_per_hour={updates_per_hour} num_envs={chosen_envs} lowered={lowered} "
          f"still_ok={still_ok} video_ok={video_ok} result={result}", flush=True)
    return 0 if core_ok else 1




def cmd_setup_proof_s25(args: argparse.Namespace) -> int:
    """J0: same proof as S24 against the packaged v3 checkpoint and joint_body_v4."""
    args.config = "joint_body_v4"
    args.body_card = JOINT_BODY_V4
    args.checkpoint_rel = S25_V3_CKPT_REL
    return cmd_setup_proof_s24(args)

def cmd_baseline_tests_s24(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J2"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    # Flat tests first, then v2.1 terrain (J6 reference), then v2 terrain; each finished part
    # is cached in runs/J2/parts.json so a retry or timeout keeps completed parts.
    runs = work / "runs" / job_id
    runs.mkdir(parents=True, exist_ok=True)
    parts_path = runs / "parts.json"
    parts: dict[str, Any] = {}
    if not args.dry_run:
        loaded = read_json(parts_path) or {}
        if isinstance(loaded.get("parts"), dict):
            parts = dict(loaded["parts"])

    def part_passed(name: str) -> bool:
        entry = parts.get(name)
        return bool(isinstance(entry, dict) and entry.get("ok") is True)

    def store_part(name: str, entry: dict[str, Any]) -> None:
        parts[name] = entry
        if not args.dry_run:
            tmp = parts_path.with_name(parts_path.name + ".tmp")
            tmp.write_text(json.dumps({"schema": 1, "parts": parts}, indent=2,
                                      sort_keys=True, default=str) + "\n", encoding="utf-8")
            os.replace(tmp, parts_path)

    bodies = [V21_BODY, JOINT_BODY_V2]
    checkpoints = _s24_checkpoints(data, bodies)
    scenarios = [s.strip() for s in str(args.scenarios).split(",") if s.strip()]
    terrain_dir = runs / "terrain_test"
    body_dir = runs / "body_test"
    host_checkpoints = {name: str(data_rel(S24_V2_CKPT_REL if name == JOINT_BODY_V2
                                           else S24_V21_CKPT_REL, data))
                        for name in bodies}

    flat: dict[str, Any] = {}
    flat_ok = False
    terrain: dict[str, Any] = {}
    terrain_v21_ok = False
    terrain_v2_ok = False

    def _write_partial(final: bool = False) -> None:
        complete = bool(flat_ok and terrain_v21_ok and terrain_v2_ok)
        write_result(
            result, job_id,
            ok=bool(final and complete),
            complete=bool(final and complete),
            test_ok=bool(final and complete),
            flat_ok=flat_ok,
            terrain_ok=bool(terrain_v21_ok and terrain_v2_ok),
            terrain_v2_1_ok=terrain_v21_ok,
            terrain_v2_ok=terrain_v2_ok,
            parts=parts,
            terrain=terrain,
            bodies=flat,
            out_dir=str(body_dir),
            terrain_out_dir=str(terrain_dir),
            scenarios=scenarios,
            checkpoints=host_checkpoints,
        )

    # Step 1: flat tests of both bodies.
    if part_passed("body_test"):
        flat = dict(parts["body_test"].get("bodies") or {})
        flat_ok = True
    else:
        body_extra = ["--scenarios", ",".join(scenarios)]
        rc_body, _ = _run_body_test(
            args, work, data, logs, job_id, body_dir, bodies, checkpoints,
            extra=body_extra, replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
        )
        if args.dry_run:
            flat_ok = False
        else:
            flat = {}
            ok = rc_body == 0
            for name in bodies:
                doc = read_json(body_dir / f"body_test_{name}.json")
                complete = _body_complete(doc, name, scenarios)
                ok = ok and complete
                flat[name] = _summarize_body_doc(doc, name)
            flat_ok = bool(ok)
            store_part("body_test", {"ok": flat_ok, "rc": rc_body, "bodies": flat})
            _write_partial()

    def _terrain_step(key: str, body: str, label: str) -> tuple[bool, dict[str, Any]]:
        if part_passed(key):
            row = dict(parts[key].get("row") or {})
            return True, row
        rc, _ = _run_terrain_test(
            args, work, data, logs, job_id, terrain_dir, [body],
            {body: checkpoints[body]}, label=f"{job_id}_{label}",
        )
        if args.dry_run:
            return False, {}
        doc = read_json(terrain_dir / f"terrain_test_{body}.json")
        complete = bool(rc == 0 and _terrain_complete(doc, body))
        row = {body: {"complete": complete, "cells": _terrain_cells(doc, body)}}
        store_part(key, {"ok": complete, "rc": rc, "row": row})
        return complete, row

    # Step 2: terrain of v2.1 (the reference J6 needs even if v2 terrain times out).
    terrain_v21_ok, row21 = _terrain_step("terrain_v2_1", V21_BODY, "terrain_v2_1")
    terrain.update(row21)
    if not args.dry_run:
        _write_partial()
    # Step 3: terrain of v2.
    terrain_v2_ok, row2 = _terrain_step("terrain_v2", JOINT_BODY_V2, "terrain_v2")
    terrain.update(row2)
    if not args.dry_run:
        _write_partial()

    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     test_ok=None, terrain_ok=None, flat_ok=None)
        return 0

    ok = bool(flat_ok and terrain_v21_ok and terrain_v2_ok)
    _write_partial(final=True)
    print(f"[box_jobs] {job_id} baseline_tests flat_ok={flat_ok} "
          f"terrain_v2_1_ok={terrain_v21_ok} terrain_v2_ok={terrain_v2_ok} complete={ok}", flush=True)
    return 0 if ok else 1


def cmd_halfway_change_s24(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J4"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    try:
        rule = load_change_rule(getattr(args, "rule", None))
    except JobError as exc:
        write_result(result, job_id, ok=False, measured=False, note="J4 not measured",
                     config="joint_body_v3", changed=False, error=str(exc), verdicts={})
        print(f"[box_jobs] {job_id} halfway_change rule error: {exc}", flush=True)
        return 1
    check = rule["check"]
    default_config = str(rule["default_config"])
    _write_halfway_default(result, job_id, default_config)
    from_job = getattr(args, "from_job", None) or "J3"
    ckpt_host, ckpt_note = _checkpoint_from_job(work, from_job)
    if ckpt_host is None and not args.dry_run:
        _write_halfway_default(result, job_id, default_config,
                               error=f"no checkpoint for {from_job}", checkpoint_note=ckpt_note)
        print(f"[box_jobs] {job_id} halfway_change: no checkpoint from {from_job}", flush=True)
        return 1
    ckpt_cont = to_container(ckpt_host or (work / "missing_j3.pt"), data)
    flat_names = [str(name) for name in check["flat_scenarios"]]
    n_override = int(check["n_override"])

    body_dir = work / "runs" / job_id / "body_test"
    rc_body, _ = _run_body_test(
        args, work, data, logs, job_id, body_dir, [JOINT_BODY_V3],
        {JOINT_BODY_V3: ckpt_cont},
        extra=["--scenarios", ",".join(flat_names), "--n-override", str(n_override)],
        replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
    )
    terrain_name = str(check["terrain_scenario"])
    terrain_dir = work / "runs" / job_id / "terrain_test"
    rc_terrain, _ = _run_terrain_test(
        args, work, data, logs, job_id, terrain_dir, [JOINT_BODY_V3],
        {JOINT_BODY_V3: ckpt_cont}, cells=terrain_name, n_override=n_override,
        label=f"{job_id}_terrain_test",
    )
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     measured=None, config=default_config, changed=None, verdicts={})
        return 0

    body_doc = read_json(body_dir / f"body_test_{JOINT_BODY_V3}.json")
    terrain_doc = read_json(terrain_dir / f"terrain_test_{JOINT_BODY_V3}.json")
    body_summary = _summarize_body_doc(body_doc, JOINT_BODY_V3)
    flat_values = body_summary.get("scenarios") or {}
    terrain_cells = _terrain_cells(terrain_doc, JOINT_BODY_V3)
    baseline = _j2_low_baseline(work, str(check["low_position_scenario"]))
    terrain_metrics_path = work / "runs" / from_job / "train" / "metrics.jsonl"
    hard = rule["rules"]["hard70"]
    terrain_window = terrain_level_window(terrain_metrics_path, str(hard["metrics_key"]),
                                         int(hard["window_updates"]))

    values = {name: flat_values.get(name, {}) for name in flat_names}
    flat_ok = bool(
        rc_body == 0 and isinstance(body_doc, dict) and body_doc.get("status") == "MEASURED"
        and isinstance(flat_values, dict) and flat_values
    )
    terrain_ok = bool(
        rc_terrain == 0 and _terrain_complete(terrain_doc, JOINT_BODY_V3, [terrain_name])
    )
    inputs = {
        "checkpoint": str(ckpt_host),
        "checkpoint_note": ckpt_note,
        "flat": values,
        "terrain": {terrain_name: terrain_cells.get(terrain_name, {})},
        "terrain_ok": terrain_ok,
        "terrain_rc": rc_terrain,
        "terrain_error": None if terrain_ok else (
            terrain_doc.get("status") if isinstance(terrain_doc, dict) else f"rc={rc_terrain}"
        ),
        "j3_terrain_level": terrain_window,
        "j2_v2_low_position_m": baseline,
        "metrics_path": str(terrain_metrics_path),
    }
    if not flat_ok:
        # Only a missing flat test disables the whole check; terrain and single values are rule-level.
        missing = ["body_test"]
        _write_halfway_default(result, job_id, default_config, inputs=inputs,
                               missing=missing, terrain_ok=terrain_ok,
                               checkpoint_note=ckpt_note)
        print(f"[box_jobs] {job_id} halfway_change not measured missing={missing}", flush=True)
        return 1
    decision = evaluate_change_rule(
        rule, values,
        baseline_low_position_m=baseline,
        terrain_start_mean=_maybe_float(terrain_window.get("start_mean")),
        terrain_end_mean=_maybe_float(terrain_window.get("end_mean")),
    )
    notes: list[str] = []
    if not terrain_ok:
        notes.append(f"terrain test {terrain_name} not measured")
    if not terrain_window.get("ok"):
        notes.append(f"rule hard70 not measured: {terrain_window.get('error')}")
    write_result(result, job_id, ok=True, measured=True, note="; ".join(notes),
                 config=decision["config"], chosen_config=decision["config"],
                 changed=decision["changed"], rule_applied=decision["rule_applied"],
                 verdicts=decision["verdicts"], values=decision["values"],
                 inputs=inputs, terrain_ok=terrain_ok, terrain_rc=rc_terrain,
                 checkpoint=str(ckpt_host), checkpoint_note=ckpt_note)
    print(f"[box_jobs] {job_id} halfway_change config={decision['config']} "
          f"rule={decision['rule_applied']} changed={decision['changed']}", flush=True)
    return 0


def cmd_final_tests_s24(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J6"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    bodies = list(args.body)
    out_root = work / "runs" / (getattr(args, "out_subdir", None) or job_id)
    body_dir = out_root
    terrain_dir = out_root / "terrain_test"
    checkpoints, hosts, notes, errors = _resolve_checkpoints(
        list(args.checkpoint or []), work, data, dry_run=args.dry_run)
    for name in bodies:
        if name not in notes:
            errors.append(f"{name}: no --checkpoint given")
    last_checkpoint = hosts.get(JOINT_BODY_V3) or next(iter(hosts.values()), None)
    if errors and not args.dry_run:
        write_result(result, job_id, ok=False, complete=False, test_ok=False,
                     errors=errors, checkpoints=hosts, checkpoint_notes=notes,
                     last_checkpoint=last_checkpoint)
        print(f"[box_jobs] {job_id} final_tests checkpoint errors={errors}", flush=True)
        return 1
    if args.dry_run and errors:
        resolved: dict[str, str] = {}
        for spec in args.checkpoint or []:
            if "=" in spec:
                name, value = spec.split("=", 1)
                cpath, _host, _note = _resolve_checkpoint_spec(value, work, data, dry_run=True)
                if cpath:
                    resolved[name] = cpath
        checkpoints = resolved

    rc_body, _ = _run_body_test(
        args, work, data, logs, job_id, body_dir, bodies, checkpoints,
        replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
    )
    terrain_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = work / "runs" / "J2" / "terrain_test"
    for ref_path in sorted(ref_dir.glob("terrain_test_*_v2_1.json")):
        target = terrain_dir / ref_path.name
        if not target.exists() and ref_path.is_file():
            target.write_bytes(ref_path.read_bytes())
    rc_terrain, _ = _run_terrain_test(
        args, work, data, logs, job_id, terrain_dir, bodies, checkpoints,
        label=f"{job_id}_terrain_test",
    )
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     test_ok=None, complete=None, checkpoints=hosts)
        return 0
    body_summaries: dict[str, Any] = {}
    terrain_summaries: dict[str, Any] = {}
    complete = rc_body == 0 and rc_terrain == 0
    for name in bodies:
        body_doc = read_json(body_dir / f"body_test_{name}.json")
        body_ok = _body_complete(body_doc, name)
        complete = complete and body_ok
        body_summaries[name] = _summarize_body_doc(body_doc, name)
        terrain_doc = read_json(terrain_dir / f"terrain_test_{name}.json")
        terrain_ok = _terrain_complete(terrain_doc, name)
        complete = complete and terrain_ok
        terrain_summaries[name] = {"complete": terrain_ok, "cells": _terrain_cells(terrain_doc, name)}
    write_result(result, job_id, ok=complete, test_ok=complete, complete=complete,
                 bodies=body_summaries, terrain=terrain_summaries,
                 checkpoints=hosts, checkpoint_notes=notes, last_checkpoint=last_checkpoint,
                 out_dir=str(out_root), terrain_out_dir=str(terrain_dir))
    print(f"[box_jobs] {job_id} final_tests complete={complete} rc_body={rc_body} "
          f"rc_terrain={rc_terrain}", flush=True)
    return 0 if complete else 1


_TRAIN_WHOLE_BODY = "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py"
_TRAIN_PRECISE_BODY = "policy/locomotion/plugins/jeplo_lab3/rl/train_precise_body.py"


def _slot_missing(label: str, script: str, config: str) -> str | None:
    script_path = _REPO_ROOT / script
    if not script_path.is_file():
        return f"script file missing: {script}"
    plugin = (_REPO_ROOT / "policy" / "locomotion" / "plugins" / "jeplo_lab3"
              / "configs" / f"whole_body_{config}.yaml")
    if label == "separate":
        task = (_REPO_ROOT / "policy" / "locomotion" / "tasks" / "whole_body_v1"
                / "configs" / f"{config}.yaml")
        for path in (plugin, task):
            if not path.is_file():
                return f"config file missing: {path.relative_to(_REPO_ROOT).as_posix()}"
        return None
    precise_dir = _REPO_ROOT / "policy" / "locomotion" / "tasks" / "precise_body_v1" / "configs"
    candidates = [precise_dir / f"{config}.yaml", precise_dir / f"whole_body_{config}.yaml",
                  plugin]
    if not any(path.is_file() for path in candidates):
        return f"config file missing: {config}"
    return None


def cmd_next_smoke_s24(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J8"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    out_root = work / "runs" / job_id
    out_root.mkdir(parents=True, exist_ok=True)
    entries = [
        ("separate", args.separate_config, _TRAIN_WHOLE_BODY, "[train_whole_body] STARTED"),
        ("precise", args.precise_config, _TRAIN_PRECISE_BODY, "[train_precise_body] STARTED"),
    ]
    slots: dict[str, Any] = {}
    any_ran = False
    all_ok = True
    for label, config, script, marker in entries:
        out_dir = out_root / label
        out_dir.mkdir(parents=True, exist_ok=True)
        result_file = out_dir / "training_result.json"
        argv = ["--smoke", "--config", str(config), "--num-envs", str(int(args.envs)),
                "--out", to_container(out_dir, data),
                "--result", to_container(result_file, data), "--headless"]
        inner = container_inner(script, argv, data_dir=data, marker=marker)
        missing = None if args.dry_run else _slot_missing(label, script, str(config))
        if missing:
            slots[label] = {"config": str(config), "script": script, "status": "skipped",
                            "ok": False, "note": missing}
            continue
        any_ran = True
        rc, _ = run_inner(f"{job_id}_{label}", inner, logs / f"{job_id}_{label}.log",
                          container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                          dry_run=args.dry_run)
        if args.dry_run:
            slots[label] = {"config": str(config), "script": script, "rc": rc,
                            "status": "dry_run"}
            continue
        doc = read_json(result_file) or {}
        ok = bool(rc == 0 and doc.get("smoke_ok") is True
                  and doc.get("status", "OK") != "FAILED")
        slots[label] = {"config": str(config), "script": script,
                        "status": "ok" if ok else "failed", "ok": ok, "rc": rc,
                        "smoke_ok": doc.get("smoke_ok")}
        all_ok = all_ok and ok
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, slots=slots)
        return 0
    ok = bool(all_ok and any_ran)
    write_result(result, job_id, ok=ok, optional=True, slots=slots,
                 separate_ok=(slots["separate"].get("ok") if slots["separate"].get("status") == "ok" else None),
                 precise_status=slots["precise"].get("status"),
                 precise_note=slots["precise"].get("note"))
    print(f"[box_jobs] {job_id} next_smoke ok={ok} slots={slots}", flush=True)
    return 0 if ok else 1



# ---- S25 J1 -------------------------------------------------------------------------------------
def _skip_job(result: Path, job_id: str, reason: str, **extra: Any) -> int:
    write_result(result, job_id, ok=False, status="skipped", skipped=True, reason=reason, **extra)
    print(f"[box_jobs] {job_id} skipped: {reason}", flush=True)
    return 0


def cmd_j1_s25(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J1"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    runs = work / "runs" / job_id
    runs.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}{job_id.lower()}")
    body = JOINT_BODY_V3
    ckpt_host = data_rel(S25_V3_CKPT_REL, data)
    ckpt = to_container(ckpt_host, data)
    cells = str(getattr(args, "cells", None) or "stairs_15_down,stairs_15_up,box_20")
    cell_names = [c.strip() for c in cells.split(",") if c.strip()]
    raw_paths = [p.strip() for p in str(getattr(args, "policy_paths", "student,teacher")).split(",")
                 if p.strip()]
    policy_paths = ([p for p in ("student", "teacher") if p in raw_paths]
                    + [p for p in raw_paths if p not in ("student", "teacher")])
    terrain: dict[str, Any] = {}
    for policy_path in policy_paths:
        out_dir = runs / "terrain_test" / policy_path
        doc_path = out_dir / f"terrain_test_{body}.json"
        existing = read_json(doc_path)
        if not args.dry_run and _terrain_complete(existing, body, cell_names):
            terrain[policy_path] = {"rc": 0, "complete": True, "reused": True,
                                    "cells": _terrain_cells(existing, body),
                                    "json": str(doc_path)}
            continue
        rc, _ = _run_terrain_test(
            args, work, data, logs, job_id, out_dir, [body], {body: ckpt},
            cells=cells, n_override=getattr(args, "n_override", None),
            policy_path=policy_path, label=f"{job_id}_terrain_{policy_path}",
        )
        if args.dry_run:
            terrain[policy_path] = {"rc": rc, "status": "dry_run", "reused": False}
            continue
        doc = read_json(doc_path)
        complete = bool(rc == 0 and _terrain_complete(doc, body, cell_names))
        terrain[policy_path] = {"rc": rc, "complete": complete, "reused": False,
                                "cells": _terrain_cells(doc, body), "json": str(doc_path)}

    arm_out = runs / "arm_sag" / "arm_sag.json"
    arm_out.parent.mkdir(parents=True, exist_ok=True)
    arm_doc = None if args.dry_run else read_json(arm_out)
    arm_valid = bool(isinstance(arm_doc, dict) and isinstance(arm_doc.get("goal"), dict)
                     and isinstance(arm_doc.get("results"), dict))
    arm_reused = bool(not args.dry_run and arm_valid)
    if arm_reused:
        rc_arm = 0
    else:
        arm_inner = container_inner(
            "scripts/box/arm_sag_test.py",
            ["--out", to_container(arm_out, data), "--headless"],
            data_dir=data, python_exe=ISAACLAB_SH,
        )
        rc_arm, _ = run_inner(f"{job_id}_arm_sag", arm_inner, logs / f"{job_id}_arm_sag.log",
                              container_prefix=base, dry_run=args.dry_run)
        arm_doc = None if args.dry_run else read_json(arm_out)
        arm_valid = bool(isinstance(arm_doc, dict) and isinstance(arm_doc.get("goal"), dict)
                         and isinstance(arm_doc.get("results"), dict))
    arm_goal = (arm_doc or {}).get("goal") if isinstance(arm_doc, dict) else None
    arm_goal_pass = bool(isinstance(arm_goal, dict) and arm_goal.get("pass") is True)

    setups = [s.strip() for s in str(
        getattr(args, "camera_setups", None) or "drawer,pick_place,floor_pick"
    ).split(",") if s.strip()]
    candidates = getattr(args, "camera_candidates", None) or "all"
    cam_root = runs / "camera"
    camera: dict[str, Any] = {}
    for setup in setups:
        out_dir = cam_root / setup
        out_dir.mkdir(parents=True, exist_ok=True)
        doc_path = out_dir / f"stills_{setup}.json"
        existing = read_json(doc_path)
        if not args.dry_run and isinstance(existing, dict) and existing.get("setup") == setup:
            camera[setup] = {"rc": 0, "ok": True, "reused": True, "json": str(doc_path),
                             "images": existing.get("images")}
            continue
        argv = ["--render", "--setup", setup, "--out", to_container(out_dir, data), "--headless"]
        if candidates:
            argv += ["--candidates", str(candidates)]
        inner = container_inner("scripts/box/camera_stills.py", argv, data_dir=data,
                                python_exe=ISAACLAB_SH)
        rc, _ = run_inner(f"{job_id}_still_{setup}", inner, logs / f"{job_id}_still_{setup}.log",
                          container_prefix=base, dry_run=args.dry_run,
                          timeout_s=getattr(args, "launch_timeout_s", None))
        if args.dry_run:
            camera[setup] = {"rc": rc, "status": "dry_run", "reused": False}
            continue
        doc = read_json(doc_path)
        camera[setup] = {"rc": rc,
                         "ok": bool(rc == 0 and isinstance(doc, dict) and doc.get("setup") == setup),
                         "reused": False, "json": str(doc_path),
                         "images": (doc or {}).get("images") if isinstance(doc, dict) else None}

    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     terrain=terrain, arm_sag={"rc": rc_arm},
                     camera=camera, j1_ok=None)
        return 0
    terrain_ok = bool(all(item.get("complete") for item in terrain.values()))
    camera_ok = bool(all(item.get("ok") for item in camera.values()))
    arm_ran = bool(arm_valid)
    all_parts_ran = bool(terrain_ok and arm_ran and camera_ok)
    write_result(result, job_id, ok=all_parts_ran, j1_ok=all_parts_ran,
                 all_parts_ran=all_parts_ran, terrain=terrain, terrain_ok=terrain_ok,
                 arm_sag={"rc": rc_arm, "ok": arm_goal_pass, "ran": arm_ran,
                          "reused": arm_reused, "goal": arm_goal, "out": str(arm_out)},
                 arm_goal_pass=arm_goal_pass, arm_ok=arm_goal_pass,
                 camera=camera, camera_ok=camera_ok,
                 body=body, checkpoint=str(ckpt_host),
                 policy_paths=policy_paths, cells=cells)
    print(f"[box_jobs] {job_id} j1 parts_ran={all_parts_ran} terrain_ok={terrain_ok} "
          f"arm_ran={arm_ran} arm_goal_pass={arm_goal_pass} camera_ok={camera_ok}", flush=True)
    return 0 if all_parts_ran else 1


# ---- S25 J3h halfway check ----------------------------------------------------------------------
def cmd_halfway_change_s25(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J3h"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    try:
        rule = load_change_rule(getattr(args, "rule", None) or str(S25_CHANGE_RULE_PATH))
    except JobError as exc:
        write_result(result, job_id, ok=False, measured=False, note="halfway test not measured",
                     config="joint_body_v4", changed=False, error=str(exc), verdicts={})
        print(f"[box_jobs] {job_id} halfway_change rule error: {exc}", flush=True)
        return 1
    check = rule["check"]
    default_config = str(rule["default_config"])
    _write_halfway_default(result, job_id, default_config)
    from_job = getattr(args, "from_job", None) or "J3a"
    ckpt_host, ckpt_note = _checkpoint_from_job(work, from_job)
    if ckpt_host is None and not args.dry_run:
        write_result(result, job_id, ok=False, measured=False,
                     note=f"no checkpoint for {from_job}", config=default_config,
                     changed=False, rule_applied=None, verdicts={},
                     checkpoint_note=ckpt_note)
        print(f"[box_jobs] {job_id} halfway_change: no checkpoint from {from_job}", flush=True)
        return 1
    ckpt_cont = to_container(ckpt_host or (work / "missing_j3.pt"), data)
    body = JOINT_BODY_V4
    if not args.dry_run:
        pause_info = _second_lane_control(work, "pause")
        print(f"[box_jobs] {job_id} second_lane pause={pause_info}", flush=True)
    n_override = int(check.get("n_override", 256))
    flat_names = [str(check["normal_scenario"]), str(check["floor_scenario"])]
    terrain_names = [str(c) for c in check.get("terrain_cells", [])]
    body_dir = work / "runs" / job_id / "body_test"
    body_doc_path = body_dir / f"body_test_{body}.json"
    body_doc = read_json(body_doc_path)
    body_rows = ((body_doc or {}).get("bodies") or {}).get(body, {}).get("scenarios") if isinstance(body_doc, dict) else None
    body_reused = bool(not args.dry_run and isinstance(body_rows, dict)
                       and all(name in body_rows for name in flat_names))
    if body_reused:
        rc_body = 0
    else:
        rc_body, _ = _run_body_test(
            args, work, data, logs, job_id, body_dir, [body], {body: ckpt_cont},
            extra=["--scenarios", ",".join(flat_names), "--n-override", str(n_override)],
            replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
        )
    terrain_dir = work / "runs" / job_id / "terrain_test"
    terrain_doc_path = terrain_dir / f"terrain_test_{body}.json"
    terrain_doc = read_json(terrain_doc_path)
    terrain_reused = bool(not args.dry_run and _terrain_complete(terrain_doc, body, terrain_names))
    if terrain_reused:
        rc_terrain = 0
    else:
        rc_terrain, _ = _run_terrain_test(
            args, work, data, logs, job_id, terrain_dir, [body], {body: ckpt_cont},
            cells=",".join(terrain_names), n_override=n_override,
            label=f"{job_id}_terrain_test",
        )
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     measured=None, config=default_config, changed=None, verdicts={})
        return 0
    body_doc = read_json(body_doc_path)
    terrain_doc = read_json(terrain_doc_path)
    body_summary = _summarize_body_doc(body_doc, body)
    flat_values = body_summary.get("scenarios") or {}
    terrain_cells = _terrain_cells(terrain_doc, body)
    values: dict[str, Any] = {name: flat_values.get(name, {}) for name in flat_names}
    values.update(terrain_cells)
    step_speeds: dict[str, float] = {}
    for cell in check.get("speed_cells", []):
        row = terrain_cells.get(str(cell)) or {}
        nested = row.get("speed_on_steps") if isinstance(row, dict) else None
        speed = nested.get("median_all_mps") if isinstance(nested, dict) else None
        value = _maybe_float(speed)
        if value is not None:
            step_speeds[str(cell)] = value
    inputs = {
        "checkpoint": str(ckpt_host),
        "checkpoint_note": ckpt_note,
        "flat": {name: values.get(name, {}) for name in flat_names},
        "terrain": {name: terrain_cells.get(name, {}) for name in terrain_names},
        "step_speeds_mps": step_speeds,
        "body_reused": body_reused,
        "terrain_reused": terrain_reused,
        "body_rc": rc_body,
        "terrain_rc": rc_terrain,
    }
    flat_ok = bool(rc_body == 0 and isinstance(body_doc, dict)
                   and body_doc.get("status") == "MEASURED"
                   and all(name in flat_values for name in flat_names))
    terrain_ok = bool(rc_terrain == 0 and _terrain_complete(terrain_doc, body, terrain_names))
    if not (flat_ok and terrain_ok):
        missing = []
        if not flat_ok:
            missing.append("body_test")
        if not terrain_ok:
            missing.append("terrain_test")
        write_result(result, job_id, ok=False, measured=False,
                     note=f"not measured: {','.join(missing)}",
                     config=default_config, chosen_config=default_config,
                     changed=False, rule_applied=None, verdicts={},
                     inputs=inputs, flat_ok=flat_ok, terrain_ok=terrain_ok,
                     body_rc=rc_body, terrain_rc=rc_terrain,
                     checkpoint=str(ckpt_host), checkpoint_note=ckpt_note)
        print(f"[box_jobs] {job_id} halfway_change parts did not run: {missing}", flush=True)
        return 1
    decision = evaluate_change_rule(
        rule, values, baseline_low_position_m=None,
        terrain_start_mean=None, terrain_end_mean=None,
        step_speeds_mps=step_speeds or None,
    )
    write_result(result, job_id, ok=True, measured=True, note="",
                 config=decision["config"], chosen_config=decision["config"],
                 changed=decision["changed"], rule_applied=decision["rule_applied"],
                 verdicts=decision["verdicts"], values=decision["values"],
                 inputs=inputs, flat_ok=flat_ok, terrain_ok=terrain_ok,
                 terrain_rc=rc_terrain, checkpoint=str(ckpt_host),
                 checkpoint_note=ckpt_note)
    print(f"[box_jobs] {job_id} halfway_change config={decision['config']} "
          f"rule={decision['rule_applied']} changed={decision['changed']}", flush=True)
    return 0


# ---- S25 J4 final tests -------------------------------------------------------------------------
def _practice_test(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                   out_root: Path, *, minutes_left: float, blocked: str = "") -> dict[str, Any]:
    """Body test of the precise practice controller (newest J3b checkpoint)."""
    practice_body = "go2_arx5_precise_practice_v1"
    practice_dir = out_root / "body_test_precise"
    practice_doc_path = practice_dir / f"body_test_{practice_body}.json"
    practice: dict[str, Any] = {"status": "skipped", "body": practice_body,
                                "note": "", "complete": False,
                                "body_test": str(practice_doc_path)}
    practice["minutes_left"] = round(minutes_left, 2)
    j3b_ckpt = _j3b_checkpoint_info(work, data, dry_run=args.dry_run)
    practice_ckpt_host = j3b_ckpt["host"] if isinstance(j3b_ckpt, dict) else None
    if isinstance(j3b_ckpt, dict):
        practice.update({"updates": j3b_ckpt.get("updates"),
                         "checkpoint_source": j3b_ckpt.get("source"),
                         "checkpoint_note": j3b_ckpt.get("note")})
    card_ok = (_REPO_ROOT / "policy/locomotion/bodies/cards" /
               f"{practice_body}.yaml").is_file()
    if blocked:
        practice["note"] = blocked
    elif minutes_left < 12.0:
        practice["note"] = f"only {minutes_left:.1f} min left (<12 min)"
    elif practice_ckpt_host is None:
        practice["note"] = "J3b checkpoint missing"
    elif not card_ok:
        practice["note"] = f"practice body card missing: {practice_body}"
    else:
        updates_text = f"{practice.get('updates')} updates"
        existing_practice = read_json(practice_doc_path)
        if (isinstance(existing_practice, dict)
                and _body_complete(existing_practice, practice_body, S25_PRACTICE_SCENARIOS)):
            practice.update({"status": "ok", "complete": True, "reused": True,
                             "note": f"reused measured JSON ({updates_text}; "
                                     f"{practice.get('checkpoint_source')})"})
        else:
            practice_ckpt_cont = to_container(practice_ckpt_host, data)
            rc_practice, _ = _run_body_test(
                args, work, data, logs, job_id, practice_dir, [practice_body],
                {practice_body: practice_ckpt_cont},
                extra=["--scenarios", ",".join(S25_PRACTICE_SCENARIOS),
                       "--n-override", "256"],
                replay_raw=getattr(args, "replay_arm", None) or "data:s24/body/replay_arm.npz",
                label=f"{job_id}_practice_test",
            )
            doc = read_json(practice_doc_path)
            ran = bool(isinstance(doc, dict)
                       and _body_complete(doc, practice_body, S25_PRACTICE_SCENARIOS))
            practice.update({"status": "ok" if ran else "failed",
                             "complete": ran, "reused": False,
                             "rc": rc_practice, "checkpoint": str(practice_ckpt_host),
                             "note": (f"measured ({updates_text}; {practice.get('checkpoint_source')}; "
                                      f"{practice.get('checkpoint_note')})" if ran else
                                      f"practice test did not run rc={rc_practice}")})
            if ran:
                practice["summary"] = _summarize_body_doc(doc, practice_body)
    practice["required"] = bool(not blocked and minutes_left >= 12.0
                                and practice_ckpt_host is not None and card_ok)
    return practice


def cmd_climb_check_s25(args: argparse.Namespace) -> int:
    """Diagnosis: the same terrain cells for several checkpoints and policy paths."""
    job_id = args.job_id
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    names = [c.strip() for c in args.cells.split(",") if c.strip()]
    runs: dict[str, Any] = {}
    for spec in args.run:
        label, policy_path, raw = spec.split(":", 2)
        out_dir = work / "runs" / job_id / label
        doc_path = out_dir / f"terrain_test_{args.body}.json"
        rc = 0
        if args.dry_run or not _terrain_complete(read_json(doc_path), args.body, names):
            rc, _ = _run_terrain_test(args, work, data, logs, job_id, out_dir, [args.body],
                                      {args.body: to_container(Path(raw), data)}, cells=args.cells,
                                      policy_path=policy_path, label=f"{job_id}_{label}",
                                      time_multiplier=args.time_multiplier)
        doc = read_json(doc_path)
        runs[label] = {"rc": rc, "policy_path": policy_path, "checkpoint": raw,
                       "complete": _terrain_complete(doc, args.body, names),
                       "cells": _terrain_cells(doc, args.body)}
    ok = all(run["complete"] for run in runs.values())
    write_result(result, job_id, ok=ok, runs=runs, dry_run=bool(args.dry_run))
    return 0 if ok or args.dry_run else 1


def cmd_practice_test_s25(args: argparse.Namespace) -> int:
    """Test the practice controller after its training, then film one floor pose."""
    job_id = args.job_id
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    out_root = work / "runs" / job_id
    minutes = _maybe_float(os.environ.get("QUEUE_MAX_MINUTES")) or 30.0
    practice = _practice_test(args, work, data, logs, job_id, out_root, minutes_left=minutes)
    ran = bool(practice["complete"])
    clips = None
    if ran:
        body = practice["body"]
        checkpoint = to_container(_j3b_checkpoint_info(work, data)["host"], data)
        rc, _ = _run_body_videos(args, work, data, logs, job_id, out_root / "video", [body],
                                 {body: checkpoint}, out_root / "body_test_precise",
                                 extra=["--clips", "standing_floor:pass"],
                                 replay_raw="data:s24/body/replay_arm.npz", label=f"{job_id}_video")
        clips = (read_json(out_root / "video" / "body_videos.json") or {}).get("clips")
        practice["video_rc"] = rc
    write_result(result, job_id, ok=ran, practice=practice, clips=clips,
                 dry_run=bool(args.dry_run))
    print(f"[box_jobs] {job_id} practice={practice['status']} ({practice['note']})", flush=True)
    return 0 if ran or args.dry_run else 1


def cmd_final_tests_s25(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J4"
    started_mono = time.monotonic()
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    body = str(getattr(args, "body", None) or JOINT_BODY_V4)
    stop_info: dict[str, Any] = {}
    if not args.dry_run:
        stop_info = _second_lane_control(work, "stop")
        print(f"[box_jobs] {job_id} second_lane stop={stop_info}", flush=True)
    out_root = work / "runs" / (getattr(args, "out_subdir", None) or job_id)
    body_dir = out_root
    terrain_dir = out_root / "terrain_test"
    terrain_2p5 = out_root / "terrain_test_2p5x"
    specs = list(getattr(args, "checkpoint", None) or [])
    if not specs:
        specs = ["from_jobs:J3c,J3a"]
    checkpoints: dict[str, str] = {}
    hosts: dict[str, str] = {}
    notes: dict[str, str] = {}
    errors: list[str] = []
    for spec in specs:
        value = spec if "=" in spec else f"{body}={spec}"
        name, raw = value.split("=", 1)
        cpath, host, note = _resolve_checkpoint_spec(raw, work, data, dry_run=args.dry_run)
        if cpath is None:
            errors.append(f"{name}:{note}")
            continue
        checkpoints[name] = cpath
        notes[name] = note
        if host:
            hosts[name] = host
    fallback_v3 = False
    if not checkpoints:
        # Last-resort v3 fallback: test the v3 card and write v3-named JSONs, never v4 names.
        body = JOINT_BODY_V3
        fallback_v3 = True
        cpath, host, note = _resolve_checkpoint_spec(
            f"data:{S25_V3_CKPT_REL}", work, data, dry_run=args.dry_run)
        if cpath:
            checkpoints[body] = cpath
            notes[body] = note
            if host:
                hosts[body] = host
    if not checkpoints and not args.dry_run:
        write_result(result, job_id, ok=False, complete=False, test_ok=False,
                     errors=errors or ["no checkpoint"], checkpoints=hosts,
                     checkpoint_notes=notes, body=body, fallback_v3=fallback_v3,
                     second_lane_cleanup=stop_info)
        print(f"[box_jobs] {job_id} final_tests no checkpoint: {errors}", flush=True)
        return 1
    if args.dry_run and not checkpoints:
        checkpoints[body] = to_container(work / "missing.pt", data)

    body_doc_path = body_dir / f"body_test_{body}.json"
    existing_body = None if args.dry_run else read_json(body_doc_path)
    body_reused = bool(not args.dry_run and _body_complete(existing_body, body))
    if body_reused:
        rc_body = 0
    else:
        rc_body, _ = _run_body_test(
            args, work, data, logs, job_id, body_dir, [body], checkpoints,
            replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
        )
    terrain_dir.mkdir(parents=True, exist_ok=True)
    terrain_doc_path = terrain_dir / f"terrain_test_{body}.json"
    existing_terrain = None if args.dry_run else read_json(terrain_doc_path)
    terrain_reused = bool(not args.dry_run and _terrain_complete(existing_terrain, body))
    if terrain_reused:
        rc_terrain = 0
    else:
        rc_terrain, _ = _run_terrain_test(
            args, work, data, logs, job_id, terrain_dir, [body], checkpoints,
            label=f"{job_id}_terrain_test",
        )
    extra_cells = getattr(args, "time2p5_cells", None) or (
        "stairs_15_up,stairs_15_down,stairs_15_diag,stairs_20_up,stairs_20_down,"
        "stairs_20_diag,box_20,box_30,box_40"
    )
    extra_list = [c.strip() for c in str(extra_cells).split(",") if c.strip()]
    multiplier = float(getattr(args, "time_multiplier", None) or 2.5)
    terrain_2p5.mkdir(parents=True, exist_ok=True)
    terrain_2p5_doc_path = terrain_2p5 / f"terrain_test_{body}.json"
    existing_2p5 = None if args.dry_run else read_json(terrain_2p5_doc_path)
    terrain_2p5_reused = bool(not args.dry_run and _terrain_complete(existing_2p5, body, extra_list))
    if terrain_2p5_reused:
        rc_2p5 = 0
    else:
        rc_2p5, _ = _run_terrain_test(
            args, work, data, logs, job_id, terrain_2p5, [body], checkpoints,
            cells=str(extra_cells), time_multiplier=multiplier,
            label=f"{job_id}_terrain_2p5x",
        )
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     test_ok=None, complete=None, checkpoints=hosts,
                     checkpoint_notes=notes, body=body, fallback_v3=fallback_v3,
                     second_lane_cleanup=stop_info)
        return 0
    body_doc = read_json(body_doc_path)
    terrain_doc = read_json(terrain_doc_path)
    terrain_2p5_doc = read_json(terrain_2p5_doc_path)
    body_ran = bool(rc_body == 0 and _body_complete(body_doc, body))
    terrain_ran = bool(rc_terrain == 0 and _terrain_complete(terrain_doc, body))
    terrain_2p5_ran = bool(rc_2p5 == 0 and _terrain_complete(terrain_2p5_doc, body, extra_list))
    body_summary = _summarize_body_doc(body_doc, body)
    terrain_cells = _terrain_cells(terrain_doc, body)
    terrain_2p5_cells = _terrain_cells(terrain_2p5_doc, body)
    core_complete = bool(body_ran and terrain_ran and terrain_2p5_ran)

    # Practice controller: after all v4 tests, if 12 minutes remain and its training is over.
    max_minutes = _maybe_float(os.environ.get("QUEUE_MAX_MINUTES")) or float(
        getattr(args, "max_minutes", None) or 60.0)
    minutes_left = max_minutes - (time.monotonic() - started_mono) / 60.0
    lane = read_json(work / "results" / "second_lane.json") or {}
    blocked = ("v4 tests did not all run yet" if not core_complete else
               "practice training continues after J5; tested later" if lane.get("deferred") is True else "")
    practice = _practice_test(args, work, data, logs, job_id, out_root,
                              minutes_left=minutes_left, blocked=blocked)
    practice_required = practice["required"]
    practice_ran = bool(practice.get("complete"))
    complete = bool(core_complete and (practice_ran if practice_required else True))
    write_result(result, job_id, ok=complete, test_ok=complete, complete=complete,
                 body=body, bodies={body: body_summary},
                 terrain={body: {"complete": terrain_ran, "cells": terrain_cells}},
                 terrain_2p5x={body: {"complete": terrain_2p5_ran,
                                       "cells": terrain_2p5_cells,
                                       "time_multiplier": multiplier,
                                       "cells_requested": extra_list}},
                 terrain_2p5x_ok=terrain_2p5_ran, body_ok=body_ran, terrain_ok=terrain_ran,
                 parts_reused={"body": body_reused, "terrain": terrain_reused,
                               "terrain_2p5x": terrain_2p5_reused},
                 checkpoints=hosts, checkpoint_notes=notes, last_checkpoint=hosts.get(body),
                 out_dir=str(out_root), terrain_out_dir=str(terrain_dir),
                 terrain_2p5x_out_dir=str(terrain_2p5),
                 practice_status=practice.get("status"), practice_note=practice.get("note"),
                 practice=practice, practice_required=practice_required,
                 practice_ran=practice_ran, practice_updates=practice.get("updates"),
                 practice_checkpoint_source=practice.get("checkpoint_source"),
                 practice_checkpoint_note=practice.get("checkpoint_note"),
                 fallback_v3=fallback_v3,
                 second_lane_cleanup=stop_info)
    print(f"[box_jobs] {job_id} final_tests_s25 complete={complete} body={body} "
          f"body_ok={body_ran} terrain_ok={terrain_ran} terrain_2p5x_ok={terrain_2p5_ran} "
          f"practice={practice.get('status')} ({practice.get('note')})", flush=True)
    return 0 if complete else 1


# ---- S25 J5 replay-labelled video names ---------------------------------------------------------
def _rename_clips_by_replay(out_dir: Path, clips: list[dict[str, Any]],
                            data_dir: Path) -> list[dict[str, Any]]:
    """Rename recorded clips after the replay's own label; mark differing test label."""
    changes: list[dict[str, Any]] = []
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        status = str(clip.get("status", "")).upper()
        if not status.startswith("RECORDED"):
            continue
        bodies = [b for b in (clip.get("bodies") or []) if isinstance(b, dict)]
        replay_labels = [str(b.get("replay_label")) for b in bodies if b.get("replay_label")]
        expected_labels = [str(b.get("expected_label")) for b in bodies if b.get("expected_label")]
        if not replay_labels:
            replay_labels = [str(b.get("replay_label")) for b in (clip.get("bodies") or [])
                             if isinstance(b, dict) and b.get("replay_label")]
        if not replay_labels:
            continue
        replay = replay_labels[0] if len(set(replay_labels)) == 1 else "-".join(dict.fromkeys(replay_labels))
        expected = expected_labels[0] if expected_labels else str(clip.get("label") or "")
        old_name = str(clip.get("name") or "")
        base = old_name
        if expected and base.endswith(f"__{expected}"):
            base = base[: -(len(expected) + 2)]
        new_name = f"{base}__{replay}" if base else replay
        if expected and replay != expected:
            new_name += f"__test_said_{expected}"
        if new_name == old_name and clip.get("test_said_label") == (expected if replay != expected else None):
            continue
        old_out = to_host(str(clip.get("out") or (out_dir / f"{old_name}.mp4")), data_dir)
        suffix = old_out.suffix or ".mp4"
        new_out = old_out.with_name(f"{new_name}{suffix}")
        if old_out != new_out and old_out.is_file():
            old_out.replace(new_out)
        clip["name"] = new_name
        clip["out"] = str(new_out)
        clip["label"] = replay
        clip["replay_label"] = replay
        if expected:
            clip["test_said_label"] = expected if replay != expected else None
        changes.append({"old": old_name, "new": new_name,
                        "replay_label": replay, "test_said": expected if replay != expected else None})
    return changes


def cmd_body_videos_s25(args: argparse.Namespace) -> int:
    """J5: body_videos terrain+flat, practice-controller floor clip, replay-labelled names."""
    job_id = getattr(args, "job_id", None) or "J5"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    bodies = list(getattr(args, "body", None) or [JOINT_BODY_V4])
    out_dir = work / "runs" / (getattr(args, "out_subdir", None) or job_id)
    body_json_dir = work / "runs" / (getattr(args, "body_json_subdir", None) or "J4")
    checkpoints, hosts, notes, errors = _resolve_checkpoints(
        list(getattr(args, "checkpoint", None) or []), work, data, dry_run=args.dry_run)
    fallback_v3 = False
    if not checkpoints and not args.dry_run:
        spec = f"{bodies[0]}=from_jobs:J3c,J3a"
        checkpoints, hosts, notes, errors = _resolve_checkpoints(
            [spec], work, data, dry_run=False)
    if not checkpoints and not args.dry_run:
        bodies = [JOINT_BODY_V3]
        fallback_v3 = True
        checkpoints, hosts, notes, errors = _resolve_checkpoints(
            [f"{JOINT_BODY_V3}=data:{S25_V3_CKPT_REL}"], work, data, dry_run=False)
    if not checkpoints and args.dry_run:
        checkpoints[bodies[0]] = to_container(work / "missing.pt", data)
    extra: list[str] = []
    for attr, flag in (("clips", "--clips"), ("max_clips", "--max-clips")):
        value = getattr(args, attr, None)
        if value is not None:
            extra += [flag, str(value)]
    terrain_raw = getattr(args, "terrain_json_dir", None)
    terrain_dir = None
    if terrain_raw:
        tp = Path(str(terrain_raw))
        terrain_dir = tp if tp.is_absolute() else work / "runs" / tp
    main_json = out_dir / "body_videos.json"
    existing_main = None if args.dry_run else read_json(main_json)
    main_reused = bool(not args.dry_run and isinstance(existing_main, dict)
                       and isinstance(existing_main.get("clips"), list))
    pass_rcs: list[int] = []
    if main_reused:
        pass_rcs = [0, 0]
    else:
        passes = [True, False] if getattr(args, "both_passes", True) else [True]
        for terrain_pass in passes:
            label = f"{job_id}_{'terrain' if terrain_pass else 'flat'}"
            rc, _ = _run_body_videos(
                args, work, data, logs, job_id, out_dir, bodies, checkpoints, body_json_dir,
                extra=extra, replay_raw=getattr(args, "replay_arm", None), label=label,
                terrain_json_dir=terrain_dir, terrain=terrain_pass,
                time_limit_s=(getattr(args, "terrain_time_limit_s", None) if terrain_pass
                              else getattr(args, "flat_time_limit_s", None)),
            )
            pass_rcs.append(rc)

    # Practice-controller floor pose clip (J3b checkpoint + J4 practice body_test JSON).
    practice_body = str(getattr(args, "practice_body", None) or "go2_arx5_precise_practice_v1")
    practice_out = out_dir / "practice"
    practice_json_dir = work / "runs" / (getattr(args, "practice_json_subdir", None)
                                          or "J4/body_test_precise")
    practice_dir_doc = practice_json_dir / f"body_test_{practice_body}.json"
    practice_checkpoint_host = None
    j3b_ckpt = _j3b_checkpoint_info(work, data, dry_run=args.dry_run)
    if isinstance(j3b_ckpt, dict):
        practice_checkpoint_host = j3b_ckpt["host"]
    practice: dict[str, Any] = {
        "body": practice_body, "status": "skipped", "note": "", "clips": [],
        "checkpoint": str(practice_checkpoint_host) if practice_checkpoint_host else None,
        "body_json_dir": str(practice_json_dir),
        "updates": j3b_ckpt.get("updates") if isinstance(j3b_ckpt, dict) else None,
        "checkpoint_source": j3b_ckpt.get("source") if isinstance(j3b_ckpt, dict) else None,
        "checkpoint_note": j3b_ckpt.get("note") if isinstance(j3b_ckpt, dict) else None,
    }
    practice_required = False
    if args.dry_run:
        practice["note"] = "dry_run"
        if practice_dir_doc.is_file() and practice_checkpoint_host is not None:
            practice_ckpt_cont = to_container(practice_checkpoint_host, data)
        else:
            practice_ckpt_cont = to_container(work / "missing.pt", data)
        rc_practice, _ = _run_body_videos(
            args, work, data, logs, job_id, practice_out, [practice_body],
            {practice_body: practice_ckpt_cont}, practice_json_dir,
            extra=["--clips", str(getattr(args, "practice_clips", None) or "standing_floor:pass")],
            replay_raw=getattr(args, "replay_arm", None) or "data:s24/body/replay_arm.npz",
            label=f"{job_id}_practice",
        )
        practice["rc"] = rc_practice
        practice["status"] = "dry_run"
    else:
        practice_doc_path = practice_out / "body_videos.json"
        existing_practice = read_json(practice_doc_path)
        practice_reused = bool(isinstance(existing_practice, dict)
                               and isinstance(existing_practice.get("clips"), list))
        if not practice_dir_doc.is_file():
            practice["note"] = "practice body_test JSON missing"
        elif practice_checkpoint_host is None:
            practice["note"] = "J3b checkpoint missing"
        else:
            practice_required = True
            if practice_reused:
                practice.update({"status": "ok", "reused": True, "rc": 0,
                                 "json": str(practice_doc_path),
                                 "note": (f"reused practice video JSON "
                                          f"({practice.get('updates')} updates; "
                                          f"{practice.get('checkpoint_source')})")})
            else:
                practice_ckpt_cont = to_container(practice_checkpoint_host, data)
                rc_practice, _ = _run_body_videos(
                    args, work, data, logs, job_id, practice_out, [practice_body],
                    {practice_body: practice_ckpt_cont}, practice_json_dir,
                    extra=["--clips", str(getattr(args, "practice_clips", None)
                                          or "standing_floor:pass")],
                    replay_raw=getattr(args, "replay_arm", None) or "data:s24/body/replay_arm.npz",
                    label=f"{job_id}_practice",
                )
                doc_p = read_json(practice_doc_path)
                readable_p = isinstance(doc_p, dict) and isinstance(doc_p.get("clips"), list)
                practice.update({"status": "ok" if readable_p else "failed",
                                 "reused": False, "rc": rc_practice,
                                 "json": str(practice_doc_path),
                                 "note": (f"recorded ({practice.get('updates')} updates; "
                                          f"{practice.get('checkpoint_source')}; "
                                          f"{practice.get('checkpoint_note')})"
                                          if readable_p else
                                          f"practice video JSON missing/readable false rc={rc_practice}")})
                if not readable_p:
                    practice["note"] = f"practice video JSON missing/readable false rc={rc_practice}"
        if practice.get("json") and Path(practice["json"]).is_file():
            doc_p = read_json(Path(practice["json"])) or {}
            p_clips = doc_p.get("clips") if isinstance(doc_p.get("clips"), list) else []
            _rename_clips_by_replay(practice_out, p_clips, data)
            practice["clips"] = p_clips
            practice["replay_differs"] = doc_p.get("replay_differs")
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     videos_ok=None, complete=None, checkpoints=hosts,
                     checkpoint_notes=notes, practice=practice)
        return 0
    doc = read_json(main_json)
    clips = doc.get("clips") if isinstance(doc, dict) and isinstance(doc.get("clips"), list) else []
    renames = _rename_clips_by_replay(out_dir, clips, data)
    recorded = [c for c in clips if isinstance(c, dict)
                and str(c.get("status", "")).upper().startswith("RECORDED")]
    skipped = [c.get("name") for c in clips if isinstance(c, dict)
               and str(c.get("status", "")).upper().startswith("SKIPPED")]
    readable = isinstance(doc, dict) and isinstance(doc.get("clips"), list)
    videos_ok = bool(readable and recorded)
    practice_ok = bool(not practice_required or practice.get("status") == "ok")
    all_parts_ran = bool(readable and practice_ok)
    write_result(result, job_id, ok=all_parts_ran, videos_ok=videos_ok,
                 complete=all_parts_ran, all_parts_ran=all_parts_ran,
                 clips=clips, recorded_clips=[c.get("name") for c in recorded],
                 skipped_clips=skipped, readable_json=readable,
                 replay_differs=(doc or {}).get("replay_differs"),
                 renames=renames, notes=(doc or {}).get("notes"),
                 pass_rcs=pass_rcs, checkpoints=hosts, checkpoint_notes=notes,
                 out_dir=str(out_dir), body_json_dir=str(body_json_dir),
                 terrain_json_dir=str(terrain_dir) if terrain_dir else None,
                 body=bodies[0], fallback_v3=fallback_v3,
                 main_reused=main_reused, practice=practice,
                 practice_clips=[c.get("name") for c in practice.get("clips", [])
                                 if isinstance(c, dict)],
                 practice_required=practice_required,
                 practice_status=practice.get("status"),
                 practice_note=practice.get("note"),
                 practice_updates=practice.get("updates"),
                 practice_checkpoint_source=practice.get("checkpoint_source"),
                 practice_checkpoint_note=practice.get("checkpoint_note"))
    print(f"[box_jobs] {job_id} body_videos_s25 all_parts_ran={all_parts_ran} "
          f"main_reused={main_reused} recorded={len(recorded)} renamed={len(renames)} "
          f"practice={practice.get('status')} ({practice.get('note')}) pass_rcs={pass_rcs}",
          flush=True)
    return 0 if all_parts_ran else 1


# ---- S25 J6 skill demos -------------------------------------------------------------------------
def _skill_failure_tags(episodes: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not isinstance(episodes, list):
        return counts
    for ep in episodes:
        if not isinstance(ep, dict):
            continue
        tag = ep.get("failure_tag") or ep.get("failure") or ep.get("failure_tag_name")
        if tag:
            counts[str(tag)] = counts.get(str(tag), 0) + 1
    return counts


def cmd_skill_demos_s25(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J6"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    out_root = work / "runs" / (getattr(args, "out_subdir", None) or job_id)
    out_root.mkdir(parents=True, exist_ok=True)
    script = _REPO_ROOT / "scripts" / "box_g" / "run_skill_demos.py"
    if not script.is_file():
        return _skip_job(result, job_id, "scripts/box_g/run_skill_demos.py missing")
    config_ok = (_REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v4.yaml").is_file()
    if not config_ok:
        return _skip_job(result, job_id, "joint_body_v4 config missing")
    body = str(getattr(args, "body", None) or JOINT_BODY_V4)
    specs = list(getattr(args, "checkpoint", None) or ["from_jobs:J3c"])
    ckpt = None
    ckpt_host = None
    ckpt_note = "missing"
    for spec in specs:
        raw = spec.split("=", 1)[1] if "=" in spec else spec
        candidate_ckpt, candidate_host, candidate_note = _resolve_checkpoint_spec(
            raw, work, data, dry_run=args.dry_run)
        ckpt_note = candidate_note
        if args.dry_run:
            if candidate_ckpt is not None:
                ckpt, ckpt_host = candidate_ckpt, candidate_host
                break
        elif candidate_ckpt is not None and candidate_host is not None:
            ckpt, ckpt_host = candidate_ckpt, candidate_host
            break
    fallback_used = False
    if ckpt is None or (not args.dry_run and ckpt_host is None):
        fallback_used = True
        body = JOINT_BODY_V3
        ckpt, ckpt_host, ckpt_note = _resolve_checkpoint_spec(
            f"data:{S25_V3_CKPT_REL}", work, data, dry_run=args.dry_run)
        if ckpt is None or (not args.dry_run and ckpt_host is None):
            return _skip_job(result, job_id, f"no v4 or v3 checkpoint ({ckpt_note})")
    skills = [s.strip() for s in str(getattr(args, "skills", None) or "floor_pick,counter_pick").split(",")
              if s.strip()]
    episodes = int(getattr(args, "episodes", None) or 50)
    seed_list = str(getattr(args, "seed_list", None) or "demos_smoke")
    device = str(getattr(args, "device", None) or "cuda:0")
    seed = int(getattr(args, "seed", None) or 42)
    base = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}{job_id.lower()}")
    results: dict[str, Any] = {}
    for skill in skills:
        out_host = out_root / f"{skill}.hdf5"
        abs_out = out_host if out_host.is_absolute() else (_REPO_ROOT / out_host)
        summary_path = abs_out.with_suffix(".summary.json")
        existing = None if args.dry_run else read_json(summary_path)
        existing_eps = existing.get("episodes") if isinstance(existing, dict) else None
        if isinstance(existing_eps, list) and len(existing_eps) >= episodes:
            eps = existing_eps
            successes = sum(1 for e in eps if isinstance(e, dict) and e.get("success"))
            results[skill] = {
                "rc": 0, "ok": True, "ran": True, "reused": True,
                "summary": str(summary_path), "hdf5": str(abs_out),
                "episodes": len(eps), "successes": successes,
                "success_rate": (successes / len(eps)) if eps else None,
                "setup_failures": len(existing.get("setup_failures") or []),
                "failure_tags": _skill_failure_tags(eps),
                "videos": existing.get("videos") or [],
                "video_errors": existing.get("video_errors") or [],
                "summary_found": True,
            }
            continue
        argv = ["--run-inside", "--skill", skill, "--body", body,
                "--checkpoint", str(ckpt), "--episodes", str(episodes),
                "--seed-list", seed_list, "--out", to_container(abs_out, data),
                "--device", device, "--seed", str(seed)]
        inner = container_inner("scripts/box_g/run_skill_demos.py", argv,
                                data_dir=data, python_exe=ISAACLAB_SH)
        rc, _ = run_inner(f"{job_id}_{skill}", inner, logs / f"{job_id}_{skill}.log",
                          container_prefix=base, dry_run=args.dry_run)
        if args.dry_run:
            results[skill] = {"rc": rc, "status": "dry_run", "reused": False}
            continue
        summary = read_json(summary_path)
        episodes_list = (summary or {}).get("episodes")
        if isinstance(episodes_list, list) and len(episodes_list) >= episodes:
            eps = episodes_list
            ran = True
        else:
            eps = episodes_list if isinstance(episodes_list, list) else []
            ran = False
        successes = int((summary or {}).get("successes") or 0) if isinstance(summary, dict) else 0
        if not successes and eps:
            successes = sum(1 for e in eps if isinstance(e, dict) and e.get("success"))
        total = len(eps)
        failures = _skill_failure_tags(eps)
        results[skill] = {
            "rc": rc,
            "ok": ran,
            "ran": ran,
            "reused": False,
            "summary": str(summary_path),
            "hdf5": str(abs_out),
            "episodes": total,
            "successes": successes,
            "success_rate": (successes / total) if total else None,
            "setup_failures": len((summary or {}).get("setup_failures") or [])
            if isinstance(summary, dict) else None,
            "failure_tags": failures,
            "videos": (summary or {}).get("videos") if isinstance(summary, dict) else [],
            "video_errors": (summary or {}).get("video_errors") if isinstance(summary, dict) else [],
            "summary_found": isinstance(summary, dict),
        }
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     body=body, checkpoint=ckpt_host, skills=results)
        return 0
    all_ran = bool(results and all(item.get("ran") for item in results.values()))
    demo_videos = [v for item in results.values() for v in (item.get("videos") or [])]
    floor_videos = [v for v in (results.get("floor_pick") or {}).get("videos") or []]
    write_result(result, job_id, ok=all_ran, all_parts_ran=all_ran,
                 skills=results, body=body, checkpoint=ckpt_host,
                 checkpoint_note=ckpt_note, fallback_v3=fallback_used,
                 demo_videos=demo_videos, floor_pick_videos=floor_videos,
                 floor_pick_success_rate=(results.get("floor_pick") or {}).get("success_rate"),
                 counter_pick_success_rate=(results.get("counter_pick") or {}).get("success_rate"),
                 label="smoke test only, not study data")
    print(f"[box_jobs] {job_id} skill_demos all_ran={all_ran} body={body} "
          f"{ {k: (v.get('successes'), v.get('episodes'), v.get('reused')) for k, v in results.items()} }",
          flush=True)
    return 0 if all_ran else 1


# ---- S25 J2/J3b/J7/J8 placeholders (skip cleanly until worker scripts land) ---------------------
def _script_present(path_raw: str | None, default: str) -> Path | None:
    raw = (path_raw or default)
    path = Path(raw)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path if path.is_file() else None


def cmd_record_rollouts_s25(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J2"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    default_script = "policy/locomotion/tasks/precise_body_v1/record_rollouts.py"
    script = _script_present(getattr(args, "script", None), default_script)
    if script is None:
        return _skip_job(result, job_id, f"record rollouts script missing: {default_script}")
    body = str(getattr(args, "body", None) or JOINT_BODY_V3)
    ckpt, ckpt_host, ckpt_note = _resolve_checkpoint_spec(
        getattr(args, "checkpoint", None) or f"data:{S25_V3_CKPT_REL}",
        work, data, dry_run=args.dry_run)
    if ckpt is None:
        return _skip_job(result, job_id, f"rollout checkpoint missing: {ckpt_note}")
    out_dir = work / "runs" / job_id / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--body", body, "--checkpoint", str(ckpt),
            "--config", str(getattr(args, "config", None) or "joint_body_v3"),
            "--stage", str(getattr(args, "stage", None) or "full"),
            "--dataset-config", str(getattr(args, "dataset_config", None) or "dataset_v1"),
            "--out", to_container(out_dir, data),
            "--num-envs-per-shard", str(int(getattr(args, "num_envs_per_shard", None) or 512)),
            "--shards", str(int(getattr(args, "shards", None) or 4)),
            "--seconds", format(float(getattr(args, "seconds", None) or 60.0), "g"),
            "--seed", str(int(getattr(args, "record_seed", None) or 20261225)),
            "--resume"]
    if getattr(args, "extra_args", None):
        argv += shlex.split(str(args.extra_args))
    argv.append("--headless")
    inner = container_inner(str(script.relative_to(_REPO_ROOT)), argv, data_dir=data,
                            python_exe=ISAACLAB_SH)
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     checkpoint=ckpt_host)
        return 0
    ok = bool(rc == 0 and out_dir.is_dir() and any(out_dir.iterdir()))
    write_result(result, job_id, ok=ok, rollouts_dir=str(out_dir), checkpoint=ckpt_host,
                 checkpoint_note=ckpt_note, rc=rc)
    print(f"[box_jobs] {job_id} record_rollouts_s25 ok={ok} rc={rc}", flush=True)
    return 0 if ok else 1


def cmd_practice_train_s25(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J3b"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    script = _script_present(getattr(args, "script", None),
                             "policy/locomotion/plugins/jeplo_lab3/rl/train_precise_body.py")
    if script is None:
        return _skip_job(result, job_id, "train_precise_body.py missing")
    config = str(getattr(args, "config", None) or "precise_practice_v1")
    config_files = [
        _REPO_ROOT / "policy/locomotion/tasks/precise_body_v1/configs" / f"{config}.yaml",
        _REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/configs" / f"whole_body_{config}.yaml",
    ]
    if not any(path.is_file() for path in config_files):
        return _skip_job(result, job_id, f"practice config missing: {config}")
    dataset_raw = getattr(args, "dataset", None)
    if not dataset_raw:
        j2 = read_json(work / "results" / "J2.json") or {}
        # A J2 that hit its time limit writes no result, but its finished shards are usable.
        recorded = work / "runs" / "J2" / "rollouts"
        raw_dir = j2.get("rollouts_dir") or (str(recorded) if any(recorded.glob("*.npz")) else None)
        if isinstance(raw_dir, str) and raw_dir:
            dataset_raw = raw_dir
        else:
            dataset_raw = f"data:{S25_PRECISE_ROLLOUT_REL}"
    if dataset_raw.startswith("data:"):
        dataset_host = data_rel(dataset_raw[len("data:"):], data)
    else:
        dataset_host = Path(dataset_raw)
    if not args.dry_run and not dataset_host.exists():
        return _skip_job(result, job_id, f"rollout dataset missing: {dataset_host}")
    out_dir = work / "runs" / job_id / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / "training_result.json"
    init_raw = getattr(args, "init", None) or f"data:{S25_V3_CKPT_REL}"
    if str(init_raw).startswith("data:"):
        init_host = data_rel(str(init_raw)[len("data:"):], data)
    else:
        init_host = Path(str(init_raw))
    if not args.dry_run and not init_host.is_file():
        return _skip_job(result, job_id, f"practice init checkpoint missing: {init_host}")
    max_minutes = float(getattr(args, "max_minutes", None) or 50)
    argv = ["--config", config, "--stage", str(getattr(args, "stage", None) or "long"),
            "--dataset", to_container(dataset_host, data),
            "--init", to_container(init_host, data),
            "--num-envs", str(int(getattr(args, "num_envs", None) or 2048)),
            "--iterations", "100000000", "--max-minutes", format(max_minutes, "g"),
            "--quick-test-minutes", "99999", "--save-interval", "250",
            "--out", to_container(out_dir, data),
            "--result", to_container(result_file, data), "--headless"]
    if getattr(args, "extra_args", None):
        argv += shlex.split(str(args.extra_args))
    inner = container_inner(str(script.relative_to(_REPO_ROOT)), argv, data_dir=data,
                            marker="[train_precise_body] STARTED")
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     dataset=str(dataset_host))
        return 0
    doc = read_json(result_file) or {}
    last_raw = doc.get("last_checkpoint")
    last_host, last_note = _resolve_checkpoint(last_raw, out_dir, data)
    ok = bool(rc == 0 and doc.get("status", "OK") != "FAILED")
    write_result(result, job_id, ok=ok, skipped=False, practice_ok=ok, rc=rc,
                 config=config, dataset=str(dataset_host), out_dir=str(out_dir),
                 init=str(init_host), last_checkpoint=last_raw if isinstance(last_raw, str) else None,
                 last_checkpoint_host=last_host, last_checkpoint_note=last_note,
                 updates_done=doc.get("updates_done"), minutes=doc.get("minutes"),
                 last_checkpoint_update=(_checkpoint_update(Path(last_raw))
                                         if isinstance(last_raw, str) else None))
    print(f"[box_jobs] {job_id} practice_train ok={ok} rc={rc} config={config}", flush=True)
    return 0 if ok else 1


def cmd_act_timing_s25(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J7"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    script_rel = str(getattr(args, "script", None) or "scripts/box/act_timing_s25.py")
    script = _script_present(script_rel, "scripts/box/act_timing_s25.py")
    if script is None:
        return _skip_job(result, job_id, f"ACT timing script missing: {script_rel}")
    policy_cfg = _REPO_ROOT / "policy/manipulation/algorithms/act/skill_vision.yaml"
    if not policy_cfg.is_file():
        return _skip_job(result, job_id,
                         "ACT timing policy config missing: policy/manipulation/algorithms/act/skill_vision.yaml")
    out_dir = work / "runs" / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_json = out_dir / "act_timing.json"
    # Host command (not a container): the script bootstraps ~/venv_act and falls back to synthetic demos.
    script_argv = [
        "--work-dir", str(work), "--out", str(timing_json),
        "--venv", str(getattr(args, "venv", None) or "~/venv_act"),
        "--steps", str(int(getattr(args, "steps", None) or 2000)),
        "--fast-steps", str(int(getattr(args, "fast_steps", None) or 300)),
        "--batch-size", str(int(getattr(args, "batch_size", None) or 8)),
        "--num-workers", str(int(getattr(args, "num_workers", None) or 4)),
        "--device", str(getattr(args, "device", None) or "cuda:0"),
        "--repeat-to", str(int(getattr(args, "repeat_to", None) or 10)),
        "--fast-resolution", str(int(getattr(args, "fast_resolution", None) or 224)),
        "--synthetic-episodes", str(int(getattr(args, "synthetic_episodes", None) or 10)),
        "--synthetic-frames", str(int(getattr(args, "synthetic_frames", None) or 300)),
    ]
    if getattr(args, "extra_args", None):
        script_argv += shlex.split(str(args.extra_args))
    cmd = ["python3", str(script), *script_argv]
    if args.dry_run:
        print(f"[dry-run] {job_id}: {shlex.join(cmd)}", flush=True)
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     command=cmd, timing_json=str(timing_json))
        return 0
    log_path = logs / f"{job_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"[box_jobs] {job_id} host cmd={shlex.join(cmd)}\n")
        log_fh.flush()
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), stdout=log_fh,
                              stderr=subprocess.STDOUT, check=False)
    rc = int(proc.returncode)
    doc = read_json(timing_json)
    ran = bool(rc == 0 and isinstance(doc, dict)
               and doc.get("status", "OK") != "ERROR"
               and (doc.get("seconds_per_step_median") is not None
                    or doc.get("wall_seconds_per_step") is not None))
    fields: dict[str, Any] = {}
    if isinstance(doc, dict):
        fields = {k: v for k, v in doc.items()
                  if k not in ("schema", "job", "run_id", "status", "label")}
    write_result(result, job_id, ok=ran, timing_ok=ran, rc=rc,
                 timing=doc, timing_json=str(timing_json), **fields)
    print(f"[box_jobs] {job_id} act_timing ran={ran} rc={rc} out={timing_json}", flush=True)
    return 0 if ran else 1



# ---- S26 queue helpers ---------------------------------------------------------------------------
S26_TERRAIN_2P5X_CELLS = (
    "stairs_15_up,stairs_15_down,stairs_15_diag,stairs_20_up,stairs_20_down,"
    "stairs_20_diag,box_20,box_30,box_40"
)


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _body_test_required_scenarios() -> tuple[str, ...]:
    import yaml

    path = _REPO_ROOT / "policy" / "locomotion" / "eval" / "configs" / "body_test.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return tuple(str(s["name"]) for s in raw.get("scenarios") or [] if isinstance(s, dict))


def _terrain_required_cells() -> tuple[str, ...]:
    import yaml

    path = _REPO_ROOT / "policy" / "locomotion" / "eval" / "configs" / "terrain_test.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return tuple(str(c["name"]) for c in raw.get("cells") or [] if isinstance(c, dict))


def _weight_delay_complete(doc: dict[str, Any] | None, body: str) -> bool:
    return bool(
        isinstance(doc, dict)
        and doc.get("script") == "weight_delay_test"
        and doc.get("status") == "MEASURED"
        and doc.get("body") == body
    )


def _weight_delay_smoke_complete(doc: dict[str, Any] | None, body: str) -> bool:
    return bool(
        isinstance(doc, dict)
        and doc.get("script") == "weight_delay_test"
        and doc.get("status") == "SMOKE"
        and doc.get("body") == body
        and isinstance(doc.get("weight_cells"), dict) and doc["weight_cells"]
        and isinstance(doc.get("delay_jumps"), dict) and doc["delay_jumps"]
        and isinstance(doc.get("delay_demos"), dict) and doc["delay_demos"]
        and isinstance(doc.get("old_official"), dict) and doc["old_official"]
    )


def _run_weight_delay(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                      out_dir: Path, bodies: list[str], checkpoints: dict[str, str], *,
                      checks: str = "all", weight_estimator: str = "off",
                      command_guard: str = "off", extra: list[str] | None = None,
                      label: str | None = None,
                      container_prefix: str | None = None,
                      cache_suffix: str | None = None) -> tuple[int, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_raw = getattr(args, "replay_arm", None) or f"data:{S24_REPLAY_ARM_REL}"
    replay = resolve_data_path(replay_raw, data)
    argv = [
        "--body", *bodies,
        "--replay-arm", to_container(replay, data),
        "--out-dir", to_container(out_dir, data),
        "--checks", str(checks),
        "--weight-estimator", str(weight_estimator),
        "--command-guard", str(command_guard),
    ]
    for name in bodies:
        if checkpoints.get(name):
            argv += ["--checkpoint", f"{name}={checkpoints[name]}"]
    argv += list(extra or [])
    inner = container_inner("policy/locomotion/eval/weight_delay_test.py", argv, data_dir=data,
                            extra_env=_robot_usd_extra_env(data))
    tag = label or f"{job_id}_weight_delay"
    rc, _ = run_inner(tag, inner, logs / f"{tag}.log",
                      container_prefix=(container_prefix if container_prefix is not None
                                        else os.environ.get("QUEUE_CONTAINER_NAME", "")),
                      dry_run=args.dry_run, cache_suffix=cache_suffix)
    return rc, out_dir


def _weight_delay_doc(out_dir: Path, body: str) -> dict[str, Any] | None:
    return read_json(out_dir / f"weight_delay_test_{body}.json")


def _lane_b_checkpoint_info(work: Path, data: Path) -> dict[str, Any] | None:
    """J2b checkpoint, else newest readable J2b file, else the labelled S25 separate checkpoint."""
    run_dir = work / "runs" / "J2b" / "train"
    doc = read_json(work / "results" / "J2b.json") or {}
    raw = doc.get("last_checkpoint")
    if isinstance(raw, str) and raw:
        host = to_host(raw, data) if raw.startswith("/workspace/") else Path(raw)
        if host.is_file() and _checkpoint_readable(host):
            update = _checkpoint_update(host)
            return {"host": host, "container": to_container(host, data), "updates": update,
                    "source": "J2b.json:last_checkpoint",
                    "note": f"J2b.json ({update if update is not None else 'unknown'} updates)"}
    found = _newest_readable_checkpoint(run_dir)
    if found is not None:
        path, update = found
        return {"host": path, "container": to_container(path, data),
                "updates": update if update >= 0 else None,
                "source": f"fallback_model_{update}",
                "note": f"newest readable runs/J2b/train/{path.name}"}
    s25_host = data_rel(s26.S25_SEPARATE_CKPT_REL, data)
    if _checkpoint_readable(s25_host):
        update = _checkpoint_update(s25_host)
        return {"host": s25_host, "container": to_container(s25_host, data),
                "updates": update if update is not None else 322,
                "source": "s25_separate_fallback",
                "note": ("S25 separate checkpoint s25/box_a_b/checkpoints/runs/J8/train/"
                         "model_322.pt (322 updates, trained without the v2 height weight; "
                         "J2b left no readable checkpoint)")}
    return None


def _skill_variants(skill: str) -> list[str]:
    script = _REPO_ROOT / "scripts" / "box_g" / "run_skill_demos.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--skill", str(skill), "--list-variants"],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=60, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"list-variants failed rc={proc.returncode}: {proc.stderr.strip()[:200]}")
    raw = json.loads(proc.stdout.strip() or "[]")
    names = [str(v) for v in raw if isinstance(v, str) and v]
    return names or ["default"]


def _skill_summary_host(out_host: Path) -> Path:
    return out_host.with_suffix(".summary.json")


def _skill_demo_one(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                    out_host: Path, *, skill: str, variant: str, body: str, checkpoint: str,
                    episodes: int, seed_list: str, device: str = "cuda:0",
                    seed: int = 42, weight_estimator: str = "off",
                    command_guard: str = "on", object_mass_kg: float | None = None,
                    max_steps: int | None = None) -> dict[str, Any]:
    summary_host = _skill_summary_host(out_host)
    summary = read_json(summary_host)
    if (not args.dry_run and isinstance(summary, dict) and object_mass_kg is None
            and max_steps is None):
        eps = summary.get("episodes")
        has_success = isinstance(eps, list) and any(
            isinstance(e, dict) and e.get("success") for e in eps)
        if (isinstance(eps, list) and len(eps) >= episodes
                and summary.get("body") == body and summary.get("skill") == skill
                and summary.get("variant") == variant
                and str(summary.get("weight_estimator", "off")) == str(weight_estimator)
                and str(summary.get("command_guard", "off")) == str(command_guard)
                and str(summary.get("seed_list", "")) == str(seed_list)
                and str(summary.get("checkpoint", "")) == str(checkpoint)
                and (not has_success or out_host.is_file())):
            eps_list = eps
            successes = sum(1 for e in eps_list if isinstance(e, dict) and e.get("success"))
            return {
                "ran": True, "reused": True, "rc": 0, "skill": skill, "variant": variant,
                "body": body, "episodes": len(eps_list), "successes": successes,
                "success_rate": (successes / len(eps_list)) if eps_list else None,
                "failure_tags": _skill_failure_tags(eps_list),
                "summary": str(summary_host), "hdf5": str(out_host),
                "videos": [str(p) for p in summary.get("videos") or []],
                "video_errors": summary.get("video_errors") or [],
                "weight_estimator": weight_estimator, "command_guard": command_guard,
                "object_mass_kg": object_mass_kg, "log": None,
            }
    out_host.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "--run-inside", "--skill", str(skill), "--body", str(body),
        "--checkpoint", str(checkpoint), "--episodes", str(int(episodes)),
        "--seed-list", str(seed_list), "--variant", str(variant),
        "--weight-estimator", str(weight_estimator), "--command-guard", str(command_guard),
        "--out", to_container(out_host, data), "--device", str(device), "--seed", str(int(seed)),
    ]
    if object_mass_kg is not None:
        argv += ["--object-mass-kg", format(float(object_mass_kg), "g")]
    if max_steps is not None:
        argv += ["--max-steps", str(int(max_steps))]
    inner = container_inner("scripts/box_g/run_skill_demos.py", argv,
                            data_dir=data, python_exe=ISAACLAB_SH,
                            extra_env=_robot_usd_extra_env(data))
    tag = f"{job_id}_{skill}_{variant}_{seed_list}" + (
        f"_m{format(float(object_mass_kg), 'g')}" if object_mass_kg is not None else "") + (
        f"_s{int(max_steps)}" if max_steps is not None else "")
    log_path = logs / f"{tag}.log"
    rc, _ = run_inner(tag, inner, log_path,
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        return {"ran": False, "rc": rc, "dry_run": True, "skill": skill, "variant": variant,
                "body": body, "episodes": 0, "successes": 0, "videos": [], "log": str(log_path)}
    summary = read_json(summary_host)
    eps = summary.get("episodes") if isinstance(summary, dict) else None
    ran = isinstance(eps, list) and len(eps) >= episodes
    eps = eps if isinstance(eps, list) else []
    successes = sum(1 for e in eps if isinstance(e, dict) and e.get("success"))
    videos = []
    for raw in (summary or {}).get("videos") or []:
        host = to_host(raw, data) if isinstance(raw, str) and raw.startswith("/workspace/") else Path(str(raw))
        videos.append(str(host))
    return {
        "ran": bool(ran), "reused": False, "rc": rc, "skill": skill, "variant": variant,
        "body": body, "episodes": len(eps), "successes": successes,
        "success_rate": (successes / len(eps)) if eps else None,
        "failure_tags": _skill_failure_tags(eps),
        "summary": str(summary_host), "hdf5": str(out_host),
        "videos": videos, "video_errors": (summary or {}).get("video_errors") or [],
        "weight_estimator": weight_estimator, "command_guard": command_guard,
        "object_mass_kg": object_mass_kg, "log": str(log_path),
    }


def _run_skills_s26(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                    out_root: Path, *, body: str, checkpoint: str, estimator: str,
                    guard: str, skills: list[str], variant_episodes: int, counted_episodes: int,
                    device: str = "cuda:0", seed: int = 42) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for skill in skills:
        try:
            variants = _skill_variants(skill)
            picks: dict[str, Any] = {}
            for variant in variants:
                out = out_root / "skills" / skill / variant / "variant_pick" / f"{skill}.hdf5"
                picks[variant] = _skill_demo_one(
                    args, work, data, logs, job_id, out, skill=skill, variant=variant,
                    body=body, checkpoint=checkpoint, episodes=variant_episodes,
                    seed_list="variant_pick", device=device, seed=seed,
                    weight_estimator=estimator, command_guard=guard,
                )
            best = s26.best_variant(picks)
            counted = None
            if best is not None:
                out = out_root / "skills" / skill / best / "counted" / f"{skill}.hdf5"
                counted = _skill_demo_one(
                    args, work, data, logs, job_id, out, skill=skill, variant=best,
                    body=body, checkpoint=checkpoint, episodes=counted_episodes,
                    seed_list="counted", device=device, seed=seed,
                    weight_estimator=estimator, command_guard=guard,
                )
            results[skill] = {
                "ran": bool(counted is not None and counted.get("ran")),
                "variants": picks,
                "variant_names": variants,
                "best_variant": best,
                "counted": counted,
                "successes": (counted or {}).get("successes"),
                "episodes": (counted or {}).get("episodes"),
                "success_rate": (counted or {}).get("success_rate"),
                "goal_met": bool(
                    counted is not None and counted.get("ran")
                    and int(counted.get("successes") or 0) >= s26.DEMO_SUCCESS_MIN
                    and int(counted.get("episodes") or 0) == s26.DEMO_COUNTED_N
                ),
                "failure_tags": (counted or {}).get("failure_tags", {}),
                "videos": (counted or {}).get("videos", []),
                "body": body,
                "estimator": estimator,
                "command_guard": guard,
            }
        except Exception as exc:  # noqa: BLE001 - one failing skill must not block the others
            results[skill] = {"ran": False, "error": f"{type(exc).__name__}: {exc}",
                              "body": body, "estimator": estimator}
    return results


def _run_camera_check_s26(args: argparse.Namespace, work: Path, logs: Path, job_id: str,
                          runs_dirs: list[Path], out_dir: Path, bodies: list[str]) -> dict[str, Any]:
    module_path = _REPO_ROOT / "policy" / "manipulation" / "eval" / "camera_check.py"
    argv = [
        sys.executable, "-m", "policy.manipulation.eval.camera_check",
        "--runs", *[str(p) for p in runs_dirs],
        "--out", str(out_dir),
        "--bodies", ",".join(bodies),
    ]
    if args.dry_run:
        print(f"[dry-run] camera check: {shlex.join(argv)}", flush=True)
        return {"rc": 0, "ran": False, "dry_run": True, "argv": argv, "module_exists": module_path.is_file()}
    if not module_path.is_file():
        return {"rc": 127, "ran": False, "error": f"missing module {module_path}",
                "argv": argv, "module_exists": False}
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{job_id}_camera_check.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = (str(_REPO_ROOT) + os.pathsep + env["PYTHONPATH"]) if env.get("PYTHONPATH") else str(_REPO_ROOT)
    try:
        proc = subprocess.run(argv, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True,
                              timeout=float(getattr(args, "camera_timeout_s", None) or 600.0),
                              check=False)
        log_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
        return {"rc": int(proc.returncode), "ran": True, "argv": argv,
                "out_dir": str(out_dir), "module_exists": True,
                "stdout_tail": proc.stdout[-1000:], "stderr_tail": proc.stderr[-1000:],
                "out_files": sorted(str(p) for p in out_dir.rglob("*") if p.is_file())}
    except (OSError, subprocess.SubprocessError) as exc:
        log_path.write_text(str(exc), encoding="utf-8")
        return {"rc": 1, "ran": False, "argv": argv, "error": str(exc), "module_exists": True}


def _spawn_second_lane_s26(args: argparse.Namespace, work: Path, data: Path,
                           lane_b_cmd: str) -> dict[str, Any]:
    """Start the detached J2b lane; never waits for it."""
    result_path = work / "results" / "second_lane.json"
    existing = read_json(result_path) or {}
    if existing.get("status") not in (None, "pending"):
        return {"started": False,
                "reason": f"second_lane already finished: {existing.get('status')}"}
    old_state = read_json(work / s26.S26_LANE_STATE_REL) or {}
    if _second_lane_control(work, "stop_helper", helper_pid=old_state.get("helper_pid")).get("stopped"):
        _second_lane_control(work, "stop", state_rel=s26.S26_LANE_STATE_REL)
    _prewrite_second_lane_result(work)
    helper = _REPO_ROOT / "scripts" / "box" / "second_lane.py"
    if not helper.is_file():
        return {"started": False, "reason": "second_lane.py missing"}
    helper_argv = [
        sys.executable, str(helper), "--work-dir", str(work), "--data-dir", str(data),
        "--j3b-cmd", lane_b_cmd, "--j3b-container", "cerberus_lane2_j2b",
        "--j3a-job", "J2", "--j3h-job", "J3", "--j3c-job", "J4", "--j4-job", "J5",
        "--j3b-metrics-path", str(work / "runs" / "J2b" / "train" / "metrics.jsonl"),
        "--j3b-result-path", str(work / "results" / "J2b.json"),
        "--disable-halfway-pause", "--phase-seconds", "600", "--gpu-sample-seconds", "5",
        "--loss-limit", format(float(getattr(args, "second_lane_loss_limit", None) or 0.40), "g"),
        "--max-j3b-tries", "3", "--stop-grace-s", "60",
    ]
    helper_log = work / "logs" / "second_lane.log"
    helper_log.parent.mkdir(parents=True, exist_ok=True)
    helper_env = os.environ.copy()
    helper_env["CERBERUS_LANE_STATE_REL"] = s26.S26_LANE_STATE_REL
    with helper_log.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(helper_argv, cwd=str(_REPO_ROOT), stdin=subprocess.DEVNULL,
                                stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                env=helper_env)
    state = work / s26.S26_LANE_STATE_REL
    state.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(state, {"schema": 1, "helper_pid": int(proc.pid), "phase": "starting",
                               "paused": False, "stopped": False})
    return {"started": True, "helper_pid": int(proc.pid), "helper_log": str(helper_log),
            "j2b_cmd": lane_b_cmd}


def cmd_setup_proof_s26(args: argparse.Namespace) -> int:
    """J0 proof (R2, v5 smoke, body test) or the non-blocking rest smoke; proof gates J1-J3."""
    job_id = getattr(args, "job_id", None) or "J0"
    phase = str(getattr(args, "phase", "all") or "all")
    if phase not in ("all", "proof", "rest"):
        raise JobError(f"setup_proof_s26 unknown phase: {phase!r}")
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    runs = work / "runs" / job_id
    runs.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("QUEUE_CONTAINER_NAME", f"{CONTAINER_PREFIX}j0")
    parts_path = runs / "parts.json"
    parts: dict[str, Any] = {}
    if not args.dry_run:
        loaded = read_json(parts_path) or {}
        if isinstance(loaded.get("parts"), dict):
            parts = dict(loaded["parts"])

    def part_passed(name: str) -> bool:
        entry = parts.get(name)
        return bool(isinstance(entry, dict) and entry.get("ok") is True)

    def store_part(name: str, entry: dict[str, Any]) -> None:
        parts[name] = entry
        if not args.dry_run:
            _atomic_write_json(parts_path, {"schema": 1, "parts": parts})

    v4_host = data_rel(s26.V4_CKPT_REL, data)
    init_host = data_rel(s26.CLEAN_INIT_REL, data)
    v4 = to_container(v4_host, data)
    init = to_container(init_host, data)
    checkpoints = {s26.JOINT_BODY_V5: v4, s26.SEPARATE_BODY_V2: init}
    cards = [s26.JOINT_BODY_V5, s26.SEPARATE_BODY_V2]
    run_proof = phase in ("all", "proof")
    run_rest = phase in ("all", "rest")

    smoke_v5_ok = True
    body_ok = True
    if run_proof:
        if part_passed("smoke_v5"):
            smoke_v5_ok = True
        else:
            smoke_dir = runs / "smoke_v5"
            smoke_result = smoke_dir / "smoke_result.json"
            smoke_inner = container_inner(
                "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
                ["--smoke", "--config", s26.JOINT_CONFIG_V5, "--num-envs", str(int(args.envs)),
                 "--init", v4, "--out", to_container(smoke_dir, data),
                 "--result", to_container(smoke_result, data), "--headless"],
                data_dir=data, marker="[train_whole_body] STARTED",
            )
            rc, _ = run_inner(f"{job_id}_smoke_v5", smoke_inner, logs / f"{job_id}_smoke_v5.log",
                              container_prefix=base, dry_run=args.dry_run)
            if args.dry_run:
                smoke_v5_ok = False
            else:
                doc = read_json(smoke_result) or {}
                smoke_v5_ok = bool(rc == 0 and doc.get("smoke_ok") is True
                                   and doc.get("status", "OK") != "FAILED")
                store_part("smoke_v5", {"ok": smoke_v5_ok, "rc": rc})
        body_dir = runs / "body_test"
        body_extra = ["--scenarios", str(args.body_scenarios), "--n-override", str(int(args.n))]
        if part_passed("body_test"):
            body_ok = True
        else:
            rc_body, _ = _run_body_test(
                args, work, data, logs, job_id, body_dir, cards, checkpoints,
                extra=body_extra, replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
            )
            if args.dry_run:
                body_ok = False
            else:
                scenarios = [s.strip() for s in args.body_scenarios.split(",") if s.strip()]
                body_ok = bool(rc_body == 0 and all(
                    _body_complete(read_json(body_dir / f"body_test_{card}.json"), card, scenarios)
                    for card in cards))
                store_part("body_test", {"ok": body_ok, "rc": rc_body})

    drawer_lidar_ok = drawer_teacher_ok = weight_ok = video_ok = camera_ok = True
    skills_ok = separate_training_ok = speed_ok = crash_ok = True
    skill_smokes: list[dict[str, Any]] = []
    separate_smoke: dict[str, Any] = {}
    drawer_lidar_info: dict[str, Any] = {}
    drawer_teacher_info: dict[str, Any] = {}
    camera_info: dict[str, Any] = {}
    speed_summary: dict[str, Any] = {}
    updates_per_hour: float | None = None
    chosen_envs = int(getattr(args, "speed_envs", 4096))
    lowered = False
    if run_rest:
        # Drawer sensor check first, then the teacher path recording; failures only mark drawer jobs.
        lidar_out = runs / "drawer_lidar_check.json"
        if part_passed("drawer_lidar"):
            drawer_lidar_ok = True
            drawer_lidar_info = parts["drawer_lidar"]
        else:
            lidar_inner = container_inner(
                "policy/manipulation/skills/articulated_open/drawer_lidar_check.py",
                ["--headless", "--device", "cuda:0",
                 "--body", s26.JOINT_BODY_V4, "--checkpoint", v4,
                 "--out", to_container(lidar_out, data)],
                data_dir=data, python_exe=ISAACLAB_SH,
            )
            rc_lidar, _ = run_inner(f"{job_id}_drawer_lidar", lidar_inner,
                                    logs / f"{job_id}_drawer_lidar.log",
                                    container_prefix=base, dry_run=args.dry_run)
            if args.dry_run:
                drawer_lidar_ok = False
                drawer_lidar_info = {"dry_run": True}
            else:
                drawer_lidar_ok = bool(rc_lidar == 0)
                drawer_lidar_info = {"ok": drawer_lidar_ok, "rc": rc_lidar}
                store_part("drawer_lidar", drawer_lidar_info)
        teacher_ckpt = data_rel(s26.DRAWER_TEACHER_REL, data)
        teacher_out = data_rel(s26.DRAWER_TEACHER_OUT_REL, data)
        if part_passed("drawer_teacher"):
            drawer_teacher_ok = True
            drawer_teacher_info = parts["drawer_teacher"]
        else:
            teacher_inner = container_inner(
                "policy/manipulation/skills/articulated_open/drawer_teacher_path.py",
                ["--headless", "--device", "cuda:0",
                 "--checkpoint", to_container(teacher_ckpt, data),
                 "--out", to_container(teacher_out, data)],
                data_dir=data, python_exe=ISAACLAB_SH,
            )
            rc_teacher, _ = run_inner(f"{job_id}_drawer_teacher", teacher_inner,
                                      logs / f"{job_id}_drawer_teacher.log",
                                      container_prefix=base, dry_run=args.dry_run)
            if args.dry_run:
                drawer_teacher_ok = False
                drawer_teacher_info = {"dry_run": True}
            else:
                drawer_teacher_ok = bool(rc_teacher == 0 and teacher_out.is_file())
                drawer_teacher_info = {"ok": drawer_teacher_ok, "rc": rc_teacher,
                                       "path": str(teacher_out)}
                store_part("drawer_teacher", drawer_teacher_info)

        # --smoke: one cell per check on both bodies; result status/label is SMOKE.
        weight_dir = runs / "weight_delay"
        if part_passed("weight_delay"):
            weight_ok = True
        else:
            rc_weight, _ = _run_weight_delay(
                args, work, data, logs, job_id, weight_dir, cards, checkpoints,
                checks="all", weight_estimator="off", command_guard="off",
                extra=["--smoke"], label=f"{job_id}_weight_delay",
            )
            if args.dry_run:
                weight_ok = False
            else:
                weight_ok = bool(rc_weight == 0 and all(
                    _weight_delay_smoke_complete(_weight_delay_doc(weight_dir, card), card)
                    for card in cards))
                store_part("weight_delay", {"ok": weight_ok, "rc": rc_weight, "smoke": True})

        # Video clip smoke, one body, one short clip; body_test inputs live in the proof job.
        video_dir = runs / "video_clip"
        body_dir_ref = work / "runs" / ("J0" if phase == "rest" else job_id) / "body_test"
        if part_passed("video"):
            video_ok = True
        else:
            rc_video, _ = _run_body_videos(
                args, work, data, logs, job_id, video_dir, [s26.JOINT_BODY_V5],
                {s26.JOINT_BODY_V5: v4}, body_dir_ref,
                extra=["--scenarios", "standing_normal", "--max-clips", "1", "--stride", "4"],
                replay_raw=_s24_replay(args), label=f"{job_id}_video",
            )
            if args.dry_run:
                video_ok = False
            else:
                video_ok = bool(rc_video == 0 and _videos_ok(read_json(video_dir / "body_videos.json")))
                store_part("video", {"ok": video_ok, "rc": rc_video})

        # Speed probe with the training sleep time, same method as S25 J0.
        speed_dir = runs / "speed"
        speed_result = speed_dir / "speed_result.json"
        min_uph = float(args.speed_min_updates_per_hour)
        if part_passed("speed"):
            speed_ok = True
            cached = parts["speed"]
            updates_per_hour = _maybe_float(cached.get("updates_per_hour"))
            chosen_envs = int(cached.get("num_envs") or args.speed_envs)
            lowered = bool(cached.get("lowered"))
            speed_summary = cached.get("speed") or {}
        else:
            speed_inner = container_inner(
                "policy/locomotion/plugins/jeplo_lab3/rl/train_whole_body.py",
                ["--config", s26.JOINT_CONFIG_V5, "--stage", "long",
                 "--num-envs", str(int(args.speed_envs)),
                 "--iterations", "100000000", "--max-minutes", f"{float(args.speed_minutes):g}",
                 "--quick-test-minutes", "99999", "--save-interval", "250",
                 "--resume", v4, "--fresh-clock", "--out", to_container(speed_dir, data),
                 "--result", to_container(speed_result, data), "--headless"],
                data_dir=data, marker="[train_whole_body] STARTED",
            )
            rc_speed, _ = run_inner(f"{job_id}_speed", speed_inner, logs / f"{job_id}_speed.log",
                                    container_prefix=base, dry_run=args.dry_run)
            if args.dry_run:
                updates_per_hour = None
                chosen_envs = int(args.speed_envs)
                lowered = False
                speed_summary = {}
                speed_ok = False
            else:
                speed_doc = read_json(speed_result) or {}
                measured = throughput_from_metrics(speed_dir / "metrics.jsonl")
                updates_per_hour = _maybe_float(measured.get("updates_per_hour"))
                if updates_per_hour is not None and updates_per_hour >= min_uph:
                    chosen_envs = int(args.speed_envs)
                else:
                    chosen_envs = int(args.speed_lowered_envs)
                lowered = chosen_envs != int(args.speed_envs)
                speed_ok = bool(rc_speed == 0 and speed_doc.get("status", "OK") != "FAILED"
                                and measured.get("ok"))
                speed_summary = {**measured, "updates_per_hour": updates_per_hour,
                                 "num_envs_measured": int(args.speed_envs),
                                 "min_updates_per_hour": min_uph, "num_envs": chosen_envs,
                                 "lowered": lowered, "minutes": float(args.speed_minutes)}
                store_part("speed", {"ok": speed_ok, "updates_per_hour": updates_per_hour,
                                     "num_envs": chosen_envs, "lowered": lowered,
                                     "speed": speed_summary})
                for path in speed_dir.glob("model_*.pt*"):
                    try:
                        path.unlink()
                    except OSError:
                        pass

        # Short skill smokes at the end of J0: 2 episodes each, short step limit, alternating bodies.
        skill_smoke_dir = runs / "skill_smoke"
        sep_ckpt = to_container(data_rel(s26.S25_SEPARATE_CKPT_REL, data), data)
        smoke_episodes = int(getattr(args, "skill_smoke_episodes", 2))
        smoke_steps = int(getattr(args, "skill_smoke_steps", 120))
        smoke_specs = (
            ("floor_pick", s26.JOINT_BODY_V5, v4, None),
            ("counter_pick", s26.SEPARATE_BODY_V2, sep_ckpt, None),
            ("pick_place", s26.JOINT_BODY_V5, v4, None),
            ("drawer", s26.SEPARATE_BODY_V2, sep_ckpt, "script"),
        )
        if part_passed("skills"):
            skills_ok = True
            skill_smokes = list((parts.get("skills") or {}).get("results") or [])
        else:
            for skill, body, ckpt, variant_override in smoke_specs:
                try:
                    variant = variant_override or _skill_variants(skill)[0]
                    out_host = skill_smoke_dir / f"{skill}_{body}" / f"{skill}.hdf5"
                    res = _skill_demo_one(
                        args, work, data, logs, job_id, out_host, skill=skill,
                        variant=variant, body=body, checkpoint=ckpt,
                        episodes=smoke_episodes, seed_list="variant_pick",
                        weight_estimator="on", command_guard="on", max_steps=smoke_steps,
                    )
                    if args.dry_run:
                        skill_smokes.append({"ok": False, "dry_run": True, "skill": skill,
                                             "body": body, "variant": variant})
                        continue
                    summary = read_json(_skill_summary_host(out_host)) or {}
                    episodes = summary.get("episodes") if isinstance(summary.get("episodes"), list) else []
                    bbox = summary.get("object_bbox") if isinstance(summary.get("object_bbox"), dict) else None
                    status = str(summary.get("status") or "MISSING")
                    ok = bool(res.get("ran") and res.get("rc") == 0 and status == "OK"
                              and len(episodes) >= smoke_episodes)
                    tail = ""
                    if not ok:
                        log_path = Path(str(res.get("log") or ""))
                        lines = []
                        if log_path.is_file():
                            text = log_path.read_text(encoding="utf-8", errors="ignore")
                            lines = [line.rstrip() for line in text.splitlines() if line.strip()]
                        tail = "\n".join(lines[-15:])
                    skill_smokes.append({
                        "ok": ok, "skill": skill, "body": body, "variant": variant,
                        "episodes": len(episodes), "max_steps": smoke_steps,
                        "checkpoint": ckpt, "weight_estimator": "on", "command_guard": "on",
                        "status": status, "summary": str(_skill_summary_host(out_host)),
                        "hdf5": str(out_host), "object_bbox": bbox,
                        "object_bbox_ok": bool(bbox.get("ok")) if bbox else False,
                        "error_tail": tail,
                    })
                except Exception as exc:  # noqa: BLE001 - each smoke is reported alone
                    if not args.dry_run:
                        skill_smokes.append({
                            "ok": False, "skill": skill, "body": body,
                            "error_tail": f"{type(exc).__name__}: {exc}",
                            "object_bbox": None, "object_bbox_ok": False,
                        })
            skills_ok = bool(not args.dry_run and all(v.get("ok") for v in skill_smokes))
            if not args.dry_run:
                store_part("skills", {"ok": skills_ok, "results": skill_smokes})

        # 30-second separate_body_v2 training smoke (J2b starts this config unseen beside J2).
        if part_passed("smoke_separate"):
            separate_training_ok = True
            separate_smoke = parts["smoke_separate"]
        else:
            sep_out = runs / "smoke_separate" / "train"
            sep_inner, _sep_run_dir, sep_result = _train_cmd(
                args, work, data, f"{job_id}_smoke_separate",
                config=s26.SEPARATE_CONFIG_V2, stage="long", envs=chosen_envs,
                max_minutes=0.5, resume_host=init_host, init_host=None,
                iterations=None, quick_test_minutes=99999, fresh_clock=True,
                out_dir=sep_out, save_interval=250, seed=None,
            )
            rc_sep, out_sep = run_inner(f"{job_id}_smoke_separate", sep_inner,
                                        logs / f"{job_id}_smoke_separate.log",
                                        container_prefix=base, dry_run=args.dry_run)
            if args.dry_run:
                separate_training_ok = False
                separate_smoke = {"dry_run": True, "config": s26.SEPARATE_CONFIG_V2}
            else:
                sep_doc = read_json(sep_result) or {}
                separate_training_ok = bool(rc_sep == 0 and sep_doc.get("status", "OK") != "FAILED")
                tail = ""
                if not separate_training_ok:
                    lines = [line.rstrip() for line in out_sep.splitlines() if line.strip()]
                    tail = "\n".join(lines[-15:])
                separate_smoke = {
                    "ok": separate_training_ok, "rc": rc_sep,
                    "config": s26.SEPARATE_CONFIG_V2, "max_minutes": 0.5,
                    "num_envs": chosen_envs, "result": str(sep_result),
                    "status": sep_doc.get("status"), "updates_done": sep_doc.get("updates_done"),
                    "error_tail": tail,
                }
                store_part("smoke_separate", separate_smoke)

        # Camera check on the skill smoke HDF5 files (host CPU projection check).
        cam_dir = runs / "camera_check"
        if part_passed("camera_check"):
            camera_ok = True
            camera_info = parts["camera_check"]
        else:
            camera_info = _run_camera_check_s26(
                args, work, logs, job_id, [skill_smoke_dir], cam_dir, list(cards))
            cam_rc = camera_info.get("rc")
            cam_doc = read_json(cam_dir / "camera_check.json") if cam_rc == 0 else None
            episodes_read = 0
            table = cam_doc.get("table") if isinstance(cam_doc, dict) else None
            if isinstance(table, dict):
                for body_row in table.values():
                    if not isinstance(body_row, dict):
                        continue
                    for cell in body_row.values():
                        if isinstance(cell, dict):
                            episodes_read += int(cell.get("episodes") or 0)
            if args.dry_run:
                camera_ok = True
                camera_info = {**camera_info, "episodes_read": None, "status": "DRY_RUN"}
            else:
                if cam_rc == 0 and episodes_read >= 1:
                    camera_ok = True
                    camera_info = {**camera_info, "episodes_read": episodes_read, "status": "OK"}
                else:
                    camera_ok = False
                    reason = ("no episodes read" if cam_rc == 0
                              else camera_info.get("error") or f"rc {cam_rc}")
                    camera_info = {**camera_info, "episodes_read": episodes_read,
                                   "status": "NOT RUN", "reason": reason}
                store_part("camera_check", {
                    "ok": camera_ok, "rc": cam_rc, "status": camera_info.get("status"),
                    "episodes_read": episodes_read, "error": camera_info.get("error"),
                })

    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, queue_ok=None)
        return 0

    if run_rest:
        if part_passed("crash"):
            crash_ok = True
        else:
            crash_ok = _forced_crash_retried(data, logs, base, job_id)
            store_part("crash", {"ok": crash_ok})

    if phase == "rest":
        parts_ok = {
            "drawer_lidar": drawer_lidar_ok, "drawer_teacher": drawer_teacher_ok,
            "weight_delay": weight_ok, "video": video_ok, "skills": skills_ok,
            "smoke_separate": separate_training_ok, "camera_check": camera_ok,
            "forced_crash_retried": crash_ok, "speed": speed_ok,
        }
        write_result(result, job_id, ok=True, phase=phase,
                     all_parts_ok=all(parts_ok.values()), parts_ok=parts_ok,
                     nonblocking_failures=[k for k, v in parts_ok.items() if not v],
                     blocking_parts=[],
                     drawer_lidar=drawer_lidar_info, drawer_teacher=drawer_teacher_info,
                     weight_delay_ok=weight_ok, video_ok=video_ok, skills_ok=skills_ok,
                     skill_smokes=skill_smokes, separate_training_smoke=separate_smoke,
                     camera_check_ok=camera_ok, camera_check=camera_info,
                     forced_crash_retried=crash_ok, speed_ok=speed_ok, speed=speed_summary,
                     updates_per_hour=updates_per_hour, num_envs=chosen_envs,
                     num_envs_lowered=lowered)
        # Keep the early-warning smoke results visible in results/J0.json next to queue_ok.
        j0_doc = read_json(work / "results" / "J0.json")
        if isinstance(j0_doc, dict):
            j0_doc.update({
                "skill_smokes": skill_smokes,
                "separate_training_smoke": separate_smoke,
                "j0b_parts_ok": parts_ok,
                "j0b_nonblocking_failures": [k for k, v in parts_ok.items() if not v],
            })
            _atomic_write_json(work / "results" / "J0.json", j0_doc)
        print(f"[box_jobs] {job_id} setup_proof_s26 rest weight={weight_ok} video={video_ok} "
              f"skills={skills_ok} separate_smoke={separate_training_ok} "
              f"camera={camera_ok} speed={speed_ok} num_envs={chosen_envs} "
              f"drawer={drawer_lidar_ok}/{drawer_teacher_ok} crash={crash_ok}", flush=True)
        return 0

    probe = work / "results" / f"{job_id}_probe.txt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(f"job={job_id} run_id={os.environ.get('QUEUE_RUN_ID')} "
                     f"box_created={os.environ.get('QUEUE_BOX_CREATED')}\n", encoding="utf-8")
    blocking_ok = bool(smoke_v5_ok and body_ok)
    write_result(result, job_id, ok=blocking_ok, phase=phase,
                 all_parts_ok=blocking_ok, parts_ok={"smoke_v5": smoke_v5_ok, "body_test": body_ok},
                 nonblocking_failures=[],
                 blocking_parts=["smoke_v5", "body_test", "r2_upload"],
                 smoke_v5_ok=smoke_v5_ok, body_test_ok=body_ok,
                 upload_check=f"results/{probe.name}", queue_ok=None)
    print(f"[box_jobs] {job_id} setup_proof_s26 proof blocking_ok={blocking_ok} "
          f"smoke_v5={smoke_v5_ok} body_test={body_ok}", flush=True)
    return 0 if blocking_ok else 1

def cmd_j1_s26(args: argparse.Namespace) -> int:
    """J1: v4 weight/delay/guard baseline, then the same weights under the v5 config."""
    job_id = getattr(args, "job_id", None) or "J1"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    ckpt_rel = str(getattr(args, "v4_checkpoint_rel", None) or s26.V4_CKPT_REL)
    ckpt_host = resolve_data_path(f"data:{ckpt_rel}", data)
    ckpt = to_container(ckpt_host, data)
    bodies = [s26.JOINT_BODY_V4, s26.JOINT_BODY_V5]
    out_dir = work / "runs" / job_id / "weight_delay"
    rc, _ = _run_weight_delay(
        args, work, data, logs, job_id, out_dir, bodies,
        {s26.JOINT_BODY_V4: ckpt, s26.JOINT_BODY_V5: ckpt},
        checks="all", weight_estimator="off", command_guard="off",
        label=f"{job_id}_weight_delay",
    )
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, bodies={})
        return 0
    docs = {body: _weight_delay_doc(out_dir, body) for body in bodies}
    summaries = {body: s26.weight_delay_summary(docs[body]) for body in bodies}
    metrics = {body: s26.weight_metrics(docs[body]) for body in bodies}
    complete = bool(rc == 0 and all(_weight_delay_complete(docs[b], b) for b in bodies))
    write_result(result, job_id, ok=complete, complete=complete, bodies=summaries,
                 weight_metrics=metrics, out_dir=str(out_dir),
                 checkpoint=str(ckpt_host), body_v5_weights_from="v4 checkpoint")
    print(f"[box_jobs] {job_id} j1_s26 complete={complete} bodies={bodies}", flush=True)
    return 0 if complete else 1


def cmd_train_s26(args: argparse.Namespace) -> int:
    """J2: train joint_body_v5 from v4 and start the detached J2b separate_body_v2 lane."""
    job_id = getattr(args, "job_id", None) or "J2"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    run_dir = work / "runs" / job_id / "train"
    config = _resolve_config(args.config, args.config_from, work)
    envs = args.num_envs
    envs_fallback_reason = ""
    if envs is None and getattr(args, "num_envs_from", None):
        try:
            value = _resolve_path_value(args.num_envs_from, work)
        except (JobError, OSError, ValueError) as exc:
            value = None
            envs_fallback_reason = f"{args.num_envs_from!r} unreadable: {exc}"
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            if not envs_fallback_reason:
                envs_fallback_reason = (
                    f"{args.num_envs_from!r} is not a positive num_envs: {value!r}")
            envs = s26.FALLBACK_NUM_ENVS
        else:
            envs = int(value)
    own = _latest_checkpoint(run_dir)
    fresh = own is None
    if own is not None:
        resume_host = own
        resumed_from = f"own:{own}"
        resume_note = "own"
    else:
        ckpt = None
        resume_note = "seed"
        if args.from_job:
            ckpt, resume_note = _checkpoint_from_job(work, args.from_job)
            if ckpt is None:
                raise JobError(f"no checkpoint for {args.from_job}")
            resumed_from = f"{args.from_job}:{ckpt}"
        elif args.seed:
            path = resolve_data_path(args.seed, data)
            if not path.is_file():
                if args.dry_run:
                    ckpt = path
                else:
                    raise JobError(f"seed checkpoint missing: {path}")
            else:
                ckpt = path
            resumed_from = f"seed:{ckpt}"
        if ckpt is None:
            raise JobError("train_s26 needs --seed or --from-job")
        resume_host = ckpt

    lane_b_seed_raw = str(getattr(args, "lane_b_seed", None) or s26.LANE_B_SEED_SPEC)
    lane_b_path = resolve_data_path(lane_b_seed_raw, data)
    if not s26.lane_b_seed_allowed(lane_b_path):
        raise JobError(f"lane B seed refused (v4 or joint-trained seed): {lane_b_path}")
    lane_b_config = str(getattr(args, "lane_b_config", None) or s26.SEPARATE_CONFIG_V2)
    lane_b_max = float(getattr(args, "lane_b_max_minutes", None) or 204.0)
    lane_b_result = work / "results" / "J2b.json"
    j2b_argv = [
        sys.executable, str(_REPO_ROOT / "scripts" / "box" / "box_jobs.py"), "train",
        "--work-dir", str(work), "--data-dir", str(data),
        "--result", str(lane_b_result), "--job-id", "J2b",
        "--config", lane_b_config, "--stage", "long", "--seed", lane_b_seed_raw,
        "--max-minutes", format(lane_b_max, "g"), "--quick-test-minutes", "99999",
        "--save-interval", "250",
    ]
    if getattr(args, "num_envs_from", None):
        j2b_argv += ["--num-envs-from", str(args.num_envs_from)]
    elif envs:
        j2b_argv += ["--num-envs", str(envs)]
    lane_b_cmd = shlex.join(j2b_argv)
    lane_b_status: dict[str, Any] = {
        "allowed": True, "seed": str(lane_b_path), "seed_raw": lane_b_seed_raw,
        "exists": lane_b_path.is_file(), "started": False, "cmd": lane_b_cmd,
    }
    if args.dry_run:
        print(f"[dry-run] second lane J2b: {lane_b_cmd}", flush=True)
        lane_b_status.update({"started": True, "dry_run": True})
    elif lane_b_path.is_file():
        lane_b_status.update(_spawn_second_lane_s26(args, work, data, lane_b_cmd))
    else:
        lane_b_status["reason"] = f"lane B seed missing: {lane_b_path}"

    inner, run_dir, train_result = _train_cmd(
        args, work, data, job_id, config=config, stage=args.stage, envs=envs,
        max_minutes=float(args.max_minutes), resume_host=resume_host, init_host=None,
        iterations=None, quick_test_minutes=args.quick_test_minutes, fresh_clock=fresh,
        out_dir=run_dir, save_interval=getattr(args, "save_interval", None), seed=None,
    )
    rc, _ = run_inner(job_id, inner, logs / f"{job_id}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, config=config,
                     stage=args.stage, fresh_clock=fresh, resumed_from=resumed_from,
                     num_envs=envs, num_envs_from_fallback_reason=envs_fallback_reason,
                     max_minutes=float(args.max_minutes), second_lane=lane_b_status)
        return 0
    doc = read_json(train_result) or {}
    ok = bool(rc == 0 and doc and doc.get("status", "OK") != "FAILED")
    last_ckpt, ckpt_note = _resolve_checkpoint(doc.get("last_checkpoint"), run_dir, data)
    has_checkpoint = bool(last_ckpt and Path(last_ckpt).is_file())
    write_result(result, job_id, ok=ok, config=config, stage=args.stage,
                 fresh_clock=fresh, resumed_from=resumed_from, checkpoint_note=resume_note,
                 max_minutes=float(args.max_minutes), last_checkpoint=last_ckpt,
                 last_checkpoint_note=ckpt_note, has_checkpoint=has_checkpoint,
                 export_ok=doc.get("export_ok"), trainer_status=doc.get("status"),
                 short_ok=doc.get("short_ok"), updates_per_hour=doc.get("updates_per_hour"),
                 num_envs=doc.get("num_envs") or envs, envs_requested=envs,
                 num_envs_from_fallback_reason=envs_fallback_reason,
                 minutes=doc.get("minutes"), updates_done=doc.get("updates_done"),
                 stopped_by_time=doc.get("stopped_by_time"), stage_log=doc.get("stage_log"),
                 second_lane=lane_b_status)
    print(f"[box_jobs] {job_id} train_s26 rc={rc} ok={ok} config={config} "
          f"num_envs={envs} fallback={envs_fallback_reason or '-'} "
          f"has_checkpoint={has_checkpoint} lane_b={lane_b_status.get('started')}",
          flush=True)
    return 0 if ok else 1


def cmd_j3_s26(args: argparse.Namespace) -> int:
    """J3: v5 flat, stairs and weight/delay then body choice; J3b runs the deferred 2.5x cells."""
    job_id = getattr(args, "job_id", None) or "J3"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    only_2p5x = bool(getattr(args, "only_2p5x", False))
    body = str(getattr(args, "body", None) or s26.JOINT_BODY_V5)
    ckpt_spec = str(getattr(args, "checkpoint", None) or "from_jobs:J2")
    cpath, chost, cnote = _resolve_checkpoint_spec(ckpt_spec, work, data, dry_run=args.dry_run)
    if cpath is None and not args.dry_run:
        write_result(result, job_id, ok=False, complete=False, note=f"checkpoint missing: {cnote}",
                     body=body, checkpoint=chost)
        return 1
    if cpath is None:
        cpath = to_container(work / "missing.pt", data)
    out_root = work / "runs" / job_id
    body_dir = out_root / "body_test"
    terrain_dir = out_root / "terrain_test"
    terrain_2p5 = out_root / "terrain_test_2p5x"
    weight_dir = out_root / "weight_delay"
    body_path = body_dir / f"body_test_{body}.json"
    terrain_path = terrain_dir / f"terrain_test_{body}.json"
    terrain_2p5_path = terrain_2p5 / f"terrain_test_{body}.json"
    required_scenarios = _body_test_required_scenarios()
    required_cells = _terrain_required_cells()
    extra_cells = str(getattr(args, "time2p5_cells", None) or S26_TERRAIN_2P5X_CELLS)
    extra_list = [c.strip() for c in extra_cells.split(",") if c.strip()]
    multiplier = float(getattr(args, "time_multiplier", None) or 2.5)

    if only_2p5x:
        existing_2p5 = None if args.dry_run else read_json(terrain_2p5_path)
        terrain_2p5_reused = bool(
            not args.dry_run and _terrain_complete(existing_2p5, body, extra_list))
        if terrain_2p5_reused:
            rc_2p5 = 0
        else:
            rc_2p5, _ = _run_terrain_test(
                args, work, data, logs, job_id, terrain_2p5, [body], {body: cpath},
                cells=extra_cells, time_multiplier=multiplier, label=f"{job_id}_terrain_2p5x",
            )
        if args.dry_run:
            write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, body=body,
                         checkpoint=chost, only_2p5x=True)
            return 0
        terrain_2p5_doc = read_json(terrain_2p5_path)
        terrain_2p5_ran = bool(rc_2p5 == 0 and _terrain_complete(terrain_2p5_doc, body, extra_list))
        terrain_2p5_cells = _terrain_cells(terrain_2p5_doc, body)
        write_result(
            result, job_id, ok=terrain_2p5_ran, complete=terrain_2p5_ran, body=body,
            terrain_2p5x={body: {"complete": terrain_2p5_ran, "cells": terrain_2p5_cells,
                                 "time_multiplier": multiplier, "cells_requested": extra_list}},
            terrain_2p5x_ok=terrain_2p5_ran, only_2p5x=True,
            parts_reused={"terrain_2p5x": terrain_2p5_reused},
            checkpoints={body: chost}, checkpoint_notes={body: cnote},
            last_checkpoint=chost, out_dir=str(out_root),
        )
        print(f"[box_jobs] {job_id} j3b_s26 terrain_2p5x={terrain_2p5_ran}", flush=True)
        return 0 if terrain_2p5_ran else 1

    existing_body = None if args.dry_run else read_json(body_path)
    body_reused = bool(not args.dry_run and _body_complete(existing_body, body, list(required_scenarios)))
    if body_reused:
        rc_body = 0
    else:
        rc_body, _ = _run_body_test(
            args, work, data, logs, job_id, body_dir, [body], {body: cpath},
            replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
        )
    existing_terrain = None if args.dry_run else read_json(terrain_path)
    terrain_reused = bool(not args.dry_run and _terrain_complete(existing_terrain, body, list(required_cells)))
    if terrain_reused:
        rc_terrain = 0
    else:
        rc_terrain, _ = _run_terrain_test(
            args, work, data, logs, job_id, terrain_dir, [body], {body: cpath},
            label=f"{job_id}_terrain_test",
        )
    existing_weight = None if args.dry_run else _weight_delay_doc(weight_dir, body)
    weight_reused = bool(not args.dry_run and _weight_delay_complete(existing_weight, body))
    if weight_reused:
        rc_weight = 0
    else:
        rc_weight, _ = _run_weight_delay(
            args, work, data, logs, job_id, weight_dir, [body], {body: cpath},
            checks=str(getattr(args, "weight_checks", None) or "all"),
            weight_estimator=str(getattr(args, "weight_estimator", None) or "off"),
            command_guard=str(getattr(args, "command_guard", None) or "off"),
            label=f"{job_id}_weight_delay",
        )
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, body=body,
                     checkpoint=chost, parts_reused={"body": body_reused, "terrain": terrain_reused},
                     terrain_2p5x_deferred=True, body_choice_written=False)
        return 0
    body_doc = read_json(body_path)
    terrain_doc = read_json(terrain_path)
    weight_doc = _weight_delay_doc(weight_dir, body)
    body_ran = bool(rc_body == 0 and _body_complete(body_doc, body, list(required_scenarios)))
    terrain_ran = bool(rc_terrain == 0 and _terrain_complete(terrain_doc, body, list(required_cells)))
    weight_ran = bool(rc_weight == 0 and _weight_delay_complete(weight_doc, body))
    body_summary = _summarize_body_doc(body_doc, body)
    terrain_cells = _terrain_cells(terrain_doc, body)
    v4_checkpoint = str(getattr(args, "v4_checkpoint", None) or s26.V4_CKPT_SPEC)
    choice = s26.evaluate_v5_choice(
        body_summary, terrain_cells, weight_doc,
        v4_card=str(getattr(args, "v4_card", None) or s26.JOINT_BODY_V4),
        v5_card=body,
        v4_checkpoint=v4_checkpoint,
        v5_checkpoint=ckpt_spec,
    )
    choice["job"] = job_id
    choice["checkpoint_host"] = chost
    choice["body_summary"] = body_summary
    choice["terrain_cells"] = terrain_cells
    choice["weight_delay"] = s26.weight_delay_summary(weight_doc)
    choice_path = work / "results" / "body_choice.json"
    _atomic_write_json(choice_path, choice)
    # J2b runs beside J3, so the 2.5x cells wait for the end-of-queue J3b slot if time remains.
    deferred_reason = ("deferred to end-of-queue J3b: with J2b beside it the 2.5x cells "
                       "(~27 min) do not fit J3 after flat, stairs and weight")
    complete = bool(body_ran and terrain_ran and weight_ran)
    write_result(
        result, job_id, ok=complete, complete=complete, test_ok=complete, body=body,
        bodies={body: body_summary}, terrain={body: {"complete": terrain_ran, "cells": terrain_cells}},
        terrain_2p5x_skipped=True, terrain_2p5x_deferred=True,
        terrain_2p5x_deferred_to="J3b", terrain_2p5x_deferred_reason=deferred_reason,
        terrain_2p5x_dropped_reason=deferred_reason,
        terrain_2p5x={body: {"complete": False, "skipped": True, "reason": deferred_reason,
                             "time_multiplier": multiplier, "cells_requested": extra_list}},
        terrain_2p5x_ok=False, body_ok=body_ran, terrain_ok=terrain_ran,
        weight_delay_ok=weight_ran, weight_metrics={body: s26.weight_metrics(weight_doc)},
        weight_delay=s26.weight_delay_summary(weight_doc),
        parts_reused={"body": body_reused, "terrain": terrain_reused,
                      "weight_delay": weight_reused},
        checkpoints={body: chost}, checkpoint_notes={body: cnote},
        last_checkpoint=chost, out_dir=str(out_root),
        body_choice=str(choice_path), chosen_body=choice["chosen_body"],
        v5_goals_met=choice["v5_goals_met"], missed_goals=choice["missed_goals"],
        reasons=choice["reasons"], upload_check="results/body_choice.json",
    )
    print(f"[box_jobs] {job_id} j3_s26 complete={complete} body_ran={body_ran} "
          f"terrain={terrain_ran} weight={weight_ran} "
          f"v5_goals_met={choice['v5_goals_met']} chosen={choice['chosen_body']} "
          f"terrain_2p5x={deferred_reason}", flush=True)
    return 0 if complete else 1


def cmd_skill_s26(args: argparse.Namespace) -> int:
    """J4/J4b/J6: four skills, 3 variants x20 then best x50 on counted seeds."""
    job_id = getattr(args, "job_id", None) or "J4"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    estimator_choice: dict[str, Any] = {}
    choice_path = Path(str(getattr(args, "estimator_choice", None) or (work / "results" / "estimator_choice.json")))
    if not choice_path.is_absolute():
        choice_path = work / choice_path
    if choice_path.is_file():
        estimator_choice = read_json(choice_path) or {}
    choice_value = str(estimator_choice.get("estimator") or "")
    requested = getattr(args, "force_estimator", None)
    skip_unless = getattr(args, "skip_unless_estimator", None)
    if skip_unless and choice_value != str(skip_unless):
        write_result(result, job_id, ok=True, status="OK", skipped=True,
                     reason=f"estimator choice {choice_value or 'missing'} != {skip_unless}",
                     estimator=choice_value or "off", estimator_choice=str(choice_path))
        print(f"[box_jobs] {job_id} skipped: estimator={choice_value or 'missing'} != {skip_unless}",
              flush=True)
        return 0
    if requested:
        estimator = str(requested)
    elif choice_value in ("on", "off"):
        estimator = choice_value
    else:
        estimator = "off"
    body = str(getattr(args, "body", None) or s26.JOINT_BODY_V5)
    ckpt_container = None
    ckpt_host = None
    ckpt_note = ""
    ckpt_source = ""
    fallback_reason = ""
    fallback_card = str(getattr(args, "fallback_card", None) or s26.JOINT_BODY_V4)
    fallback_spec = str(getattr(args, "fallback_checkpoint", None) or s26.V4_CKPT_SPEC)
    if args.separate_body:
        body = s26.SEPARATE_BODY_V2
        info = _lane_b_checkpoint_info(work, data)
        if info is None:
            return _skip_job(result, job_id, "separate body checkpoint missing (runs/J2b/train)",
                             body=body)
        ckpt_container = info["container"]
        ckpt_host = str(info["host"])
        ckpt_note = info["note"]
        ckpt_source = str(info.get("source") or "")
    elif getattr(args, "body_choice", None):
        bc_path = Path(str(args.body_choice))
        if not bc_path.is_absolute():
            bc_path = work / bc_path
        bc = read_json(bc_path)
        body = ""
        spec = ""
        if not isinstance(bc, dict) or not bc.get("chosen_body"):
            fallback_reason = f"body choice missing or invalid: {bc_path}"
        else:
            body = str(bc["chosen_body"])
            spec = str(bc.get("chosen_checkpoint") or "")
        if not fallback_reason:
            cpath, chost, cnote = _resolve_checkpoint_spec(spec, work, data, dry_run=args.dry_run)
            if cpath is None and not args.dry_run:
                fallback_reason = f"chosen body checkpoint missing for {body}: {cnote}"
            else:
                ckpt_container = cpath or to_container(work / "missing.pt", data)
                ckpt_host = chost
                ckpt_note = cnote
        if fallback_reason:
            body = fallback_card
            cpath, chost, cnote = _resolve_checkpoint_spec(
                fallback_spec, work, data, dry_run=args.dry_run)
            if cpath is None and not args.dry_run:
                return _skip_job(result, job_id,
                                 f"{fallback_reason}; fallback checkpoint also missing: {cnote}",
                                 body=body)
            ckpt_container = cpath or to_container(work / "missing.pt", data)
            ckpt_host = chost
            ckpt_note = f"fallback v4: {fallback_reason} ({cnote})"
    else:
        spec = str(getattr(args, "checkpoint", None) or "")
        cpath, chost, cnote = _resolve_checkpoint_spec(spec, work, data, dry_run=args.dry_run)
        if cpath is None and not args.dry_run:
            return _skip_job(result, job_id, f"checkpoint missing: {cnote}", body=body)
        ckpt_container = cpath or to_container(work / "missing.pt", data)
        ckpt_host = chost
        ckpt_note = cnote

    out_root = work / "runs" / job_id
    skills_arg = getattr(args, "skills", None) or ",".join(s26.S26_SKILLS)
    skills = [s.strip() for s in str(skills_arg).split(",") if s.strip()]
    var_eps = int(getattr(args, "variant_episodes", None) or 20)
    counted_eps = int(getattr(args, "counted_episodes", None) or 50)
    device = str(getattr(args, "device", None) or "cuda:0")
    seed = int(getattr(args, "seed", None) or 42)
    guard = str(getattr(args, "command_guard", None) or "on")
    results = _run_skills_s26(
        args, work, data, logs, job_id, out_root, body=body, checkpoint=ckpt_container,
        estimator=estimator, guard=guard, skills=skills, variant_episodes=var_eps,
        counted_episodes=counted_eps, device=device, seed=seed,
    )
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, body=body,
                     checkpoint=ckpt_host, estimator=estimator, skills=results)
        return 0
    all_ran = bool(results and all(v.get("ran") for v in results.values()))
    any_ran = bool(results and any(v.get("ran") for v in results.values()))
    videos = [v for item in results.values() for v in (item.get("videos") or [])]
    write_result(
        result, job_id, ok=any_ran, all_ran=all_ran, skills=results, body=body,
        checkpoint=ckpt_host, checkpoint_note=ckpt_note, checkpoint_source=ckpt_source,
        estimator=estimator, command_guard=guard,
        fallback_reason=fallback_reason, body_choice_path=str(args.body_choice or ""),
        estimator_choice=str(choice_path), estimator_rerun_ran=not bool(
            args.skip_unless_estimator and estimator_choice),
        video_count=len(videos), videos=videos,
        skills_ok={k: bool(v.get("goal_met")) for k, v in results.items()},
    )
    print(f"[box_jobs] {job_id} skill_s26 all_ran={all_ran} any_ran={any_ran} body={body} "
          f"estimator={estimator} "
          f"{ {k: (v.get('successes'), v.get('episodes'), v.get('best_variant')) for k, v in results.items()} }",
          flush=True)
    return 0 if any_ran else 1


def cmd_j5_s26(args: argparse.Namespace) -> int:
    """J5: separate body flat tests, posture, weight/delay, stairs with the arm locked, estimator rule."""
    job_id = getattr(args, "job_id", None) or "J5"
    started_mono = time.monotonic()
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    body = str(getattr(args, "body", None) or s26.SEPARATE_BODY_V2)
    stop_info: dict[str, Any] = {}
    if not args.dry_run:
        stop_info = _second_lane_control(work, "stop", state_rel=s26.S26_LANE_STATE_REL)
        print(f"[box_jobs] {job_id} second_lane stop={stop_info}", flush=True)
    info = _lane_b_checkpoint_info(work, data)
    if info is None:
        return _skip_job(result, job_id, "separate body checkpoint missing (runs/J2b/train)",
                         body=body, second_lane_cleanup=stop_info)
    ckpt_container = info["container"]
    ckpt_host = str(info["host"])
    out_root = work / "runs" / job_id
    body_dir = out_root / "body_test"
    terrain_dir = out_root / "terrain_test"
    weight_dir = out_root / "weight_delay"
    body_path = body_dir / f"body_test_{body}.json"
    terrain_path = terrain_dir / f"terrain_test_{body}.json"
    required_scenarios = _body_test_required_scenarios()
    stair_cells = ",".join(s26.STAIR_GOAL_CELLS)
    required_terrain = list(s26.STAIR_GOAL_CELLS)
    existing_body = None if args.dry_run else read_json(body_path)
    body_reused = bool(not args.dry_run and _body_complete(existing_body, body, list(required_scenarios)))
    if not body_reused:
        rc_body, _ = _run_body_test(
            args, work, data, logs, job_id, body_dir, [body], {body: ckpt_container},
            replay_raw=_s24_replay(args), label=f"{job_id}_body_test",
        )
    else:
        rc_body = 0
    existing_weight = None if args.dry_run else _weight_delay_doc(weight_dir, body)
    weight_reused = bool(not args.dry_run and _weight_delay_complete(existing_weight, body))
    if not weight_reused:
        rc_weight, _ = _run_weight_delay(
            args, work, data, logs, job_id, weight_dir, [body], {body: ckpt_container},
            checks="all", weight_estimator="off", command_guard="off",
            label=f"{job_id}_weight_delay",
        )
    else:
        rc_weight = 0
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True, body=body,
                     checkpoint=ckpt_host, second_lane_cleanup=stop_info)
        return 0
    # Flat + weight/delay come first; stairs are dropped when the remaining budget is too short.
    max_minutes = _maybe_float(os.environ.get("QUEUE_MAX_MINUTES")) or float(
        getattr(args, "max_minutes", None) or 30.0)
    elapsed_min = (time.monotonic() - started_mono) / 60.0
    stairs_min = float(getattr(args, "stairs_min_minutes_left", None) or 8.0)
    stairs_skipped, stairs_skip_reason = s26.j5_stairs_skipped(
        max_minutes, elapsed_min, stairs_min)
    terrain_reused = False
    terrain_cells: dict[str, Any] = {}
    if stairs_skipped:
        print(f"[box_jobs] {job_id} stairs {stairs_skip_reason}", flush=True)
        terrain_ok = True
        terrain_doc = None
    else:
        existing_terrain = read_json(terrain_path)
        terrain_reused = bool(
            _terrain_complete(existing_terrain, body, required_terrain))
        if not terrain_reused:
            rc_terrain, _ = _run_terrain_test(
                args, work, data, logs, job_id, terrain_dir, [body], {body: ckpt_container},
                cells=stair_cells, label=f"{job_id}_terrain_test",
            )
        else:
            rc_terrain = 0
        terrain_doc = read_json(terrain_path)
        terrain_cells = _terrain_cells(terrain_doc, body)
        terrain_ok = bool(rc_terrain == 0 and _terrain_complete(terrain_doc, body, required_terrain))
    body_doc = read_json(body_path)
    weight_doc = _weight_delay_doc(weight_dir, body)
    body_summary = _summarize_body_doc(body_doc, body)
    body_ok = bool(rc_body == 0 and _body_complete(body_doc, body, list(required_scenarios)))
    weight_ok = bool(rc_weight == 0 and _weight_delay_complete(weight_doc, body))
    posture = s26.posture_summary(body_doc, body)
    # Only the chosen joint body and the separate body count; v4 has gravity help off.
    body_choice = read_json(work / "results" / "body_choice.json") or {}
    chosen_joint = str(body_choice.get("chosen_body") or s26.JOINT_BODY_V4)
    j3 = read_json(work / "results" / "J3.json") or {}
    metrics_by_body: dict[str, Any] = {}
    chosen_metrics = (j3.get("weight_metrics") or {}).get(chosen_joint)
    if isinstance(chosen_metrics, dict):
        metrics_by_body[chosen_joint] = chosen_metrics
    metrics_by_body[body] = s26.weight_metrics(weight_doc)
    estimator = s26.estimator_decision(
        metrics_by_body, chosen_joint_body=chosen_joint, separate_body=body)
    estimator_path = work / "results" / "estimator_choice.json"
    _atomic_write_json(estimator_path, estimator)
    separate_goals = {
        "no_fall_min": s26.NO_FALL_MIN,
        "height_error_max_m": 0.02,
        "roll_pitch_error_max_deg": 3.0,
        "normal_reached": _maybe_float((body_summary.get("scenarios", {}).get("standing_normal") or {}).get("reached_rate")),
        "low_reached": _maybe_float((body_summary.get("scenarios", {}).get("standing_low") or {}).get("reached_rate")),
        "stairs_cells": terrain_cells,
    }
    complete = bool(body_ok and terrain_ok and weight_ok)
    write_result(
        result, job_id, ok=complete, complete=complete, test_ok=complete, body=body,
        bodies={body: body_summary}, terrain={body: {"complete": terrain_ok, "cells": terrain_cells}},
        terrain_ok=terrain_ok, body_ok=body_ok, weight_delay_ok=weight_ok,
        stairs_skipped=stairs_skipped, stairs_skip_reason=stairs_skip_reason,
        weight_delay=s26.weight_delay_summary(weight_doc),
        weight_metrics=s26.weight_metrics(weight_doc),
        posture=posture, separate_goals=separate_goals,
        estimator_choice=estimator, estimator_choice_path=str(estimator_path),
        checkpoints={body: ckpt_host}, checkpoint_notes={body: info["note"]},
        checkpoint_source=str(info.get("source") or ""),
        last_checkpoint=ckpt_host, parts_reused={"body": body_reused, "terrain": terrain_reused,
                                                 "weight_delay": weight_reused},
        second_lane_cleanup=stop_info,
    )
    print(f"[box_jobs] {job_id} j5_s26 complete={complete} body_ok={body_ok} "
          f"terrain_ok={terrain_ok} weight_ok={weight_ok} estimator={estimator['estimator']}"
          f"{' stairs=' + stairs_skip_reason if stairs_skipped else ''}", flush=True)
    return 0 if complete else 1


def _run_jump_video_s26(args: argparse.Namespace, work: Path, data: Path, logs: Path,
                        job_id: str, out_dir: Path, body: str,
                        checkpoint: str) -> dict[str, Any]:
    """Run cw-hold's 2 cm jump video for one body; failures return a record, never raise."""
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = [
        "--body", str(body), "--checkpoint", f"{body}={checkpoint}",
        "--out-dir", to_container(out_dir, data),
    ]
    inner = container_inner("policy/locomotion/eval/jump_video.py", argv, data_dir=data)
    tag = f"{job_id}_jump_2cm_{body}"
    rc, _ = run_inner(tag, inner, logs / f"{tag}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
    video = out_dir / f"jump_2cm_{body}.mp4"
    doc = read_json(out_dir / "body_jump_video.json") or {}
    return {
        "kind": "jump_2cm", "body": body, "rc": rc,
        "video": str(video), "exists": video.is_file(),
        "videos": [str(video)] if video.is_file() else [],
        "doc": doc if isinstance(doc, dict) else {},
        "ok": bool(rc == 0 and video.is_file()),
    }


def cmd_j7_s26(args: argparse.Namespace) -> int:
    """J7: collect labelled skill videos, extra clips, then the arm camera check on its own."""
    job_id = getattr(args, "job_id", None) or "J7"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    bc_path = Path(str(getattr(args, "body_choice", None) or (work / "results" / "body_choice.json")))
    if not bc_path.is_absolute():
        bc_path = work / bc_path
    bc = read_json(bc_path) or {}
    joint_body = str(bc.get("chosen_body") or s26.JOINT_BODY_V5)
    separate_body = str(getattr(args, "separate_body", None) or s26.SEPARATE_BODY_V2)
    videos: list[dict[str, Any]] = []
    source_results = []
    j4b = read_json(work / "results" / "J4b.json")
    if isinstance(j4b, dict) and not j4b.get("skipped") and j4b.get("skills"):
        source_results.append(("J4b", j4b))
    else:
        j4 = read_json(work / "results" / "J4.json")
        if isinstance(j4, dict) and j4.get("skills"):
            source_results.append(("J4", j4))
    j6 = read_json(work / "results" / "J6.json")
    if isinstance(j6, dict) and j6.get("skills"):
        source_results.append(("J6", j6))
    for source, doc in source_results:
        for skill, entry in (doc.get("skills") or {}).items():
            if not isinstance(entry, dict):
                continue
            counted = entry.get("counted") if isinstance(entry.get("counted"), dict) else {}
            for raw in counted.get("videos") or []:
                host = to_host(raw, data) if isinstance(raw, str) and raw.startswith("/workspace/") else Path(str(raw))
                videos.append({"source": source, "body": entry.get("body") or doc.get("body"),
                               "skill": skill, "variant": entry.get("best_variant"),
                               "path": str(host), "exists": host.is_file()})
    # Extra videos after the skill clips: 0.6 kg pick per body and the 2 cm jump per body.
    estimator_doc = read_json(work / "results" / "estimator_choice.json") or {}
    estimator = str(estimator_doc.get("estimator") or "off")
    extra_videos: list[dict[str, Any]] = []
    body_specs: list[tuple[str, str, dict[str, Any] | None]] = []
    v4_spec = s26.V4_CKPT_SPEC
    joint_spec = str(bc.get("chosen_checkpoint") or v4_spec) if bc else v4_spec
    jcpath, _jchost, _jcn = _resolve_checkpoint_spec(joint_spec, work, data, dry_run=args.dry_run)
    if jcpath is None and not args.dry_run:
        jcpath, _jchost, _jcn = _resolve_checkpoint_spec(v4_spec, work, data, dry_run=args.dry_run)
        if jcpath is not None:
            joint_body = s26.JOINT_BODY_V4
    if jcpath is not None:
        j4b_doc = read_json(work / "results" / "J4b.json") or {}
        j4_doc = read_json(work / "results" / "J4.json") or {}
        joint_doc = j4b_doc if (j4b_doc and not j4b_doc.get("skipped") and j4b_doc.get("skills")) else j4_doc
        body_specs.append((joint_body, jcpath, joint_doc if joint_doc else None))
    sep_info = _lane_b_checkpoint_info(work, data)
    if sep_info is not None:
        body_specs.append((separate_body, sep_info["container"],
                           read_json(work / "results" / "J6.json") or None))
    for body_name, ckpt_container, body_doc in body_specs:
        variant = "nominal"
        if isinstance(body_doc, dict):
            entry = ((body_doc.get("skills") or {}).get("floor_pick") or {})
            variant = str(entry.get("best_variant") or "nominal")
        out_host = work / "runs" / job_id / "pick_0p6kg" / body_name / "floor_pick.hdf5"
        try:
            pick_res = _skill_demo_one(
                args, work, data, logs, job_id, out_host, skill="floor_pick",
                variant=variant, body=body_name, checkpoint=ckpt_container, episodes=2,  # one robot cannot reset
                seed_list="variant_pick", device=str(getattr(args, "device", None) or "cuda:0"),
                weight_estimator=estimator, command_guard="on", object_mass_kg=0.6,
            )
            entry = {"kind": "pick_0p6kg", "body": body_name, "skill": "floor_pick",
                     "variant": variant, "object_mass_kg": 0.6, "result": pick_res,
                     "videos": pick_res.get("videos") or [],
                     "ok": bool(pick_res.get("videos"))}
        except Exception as exc:  # noqa: BLE001 - each extra video may fail alone
            entry = {"kind": "pick_0p6kg", "body": body_name, "skill": "floor_pick",
                     "variant": variant, "object_mass_kg": 0.6, "ok": False,
                     "error": f"{type(exc).__name__}: {exc}", "videos": []}
        extra_videos.append(entry)
        for raw in entry.get("videos") or []:
            host = to_host(raw, data) if isinstance(raw, str) and raw.startswith("/workspace/") else Path(str(raw))
            videos.append({"source": "J7_pick_0p6kg", "body": body_name, "skill": "floor_pick",
                           "variant": variant, "path": str(host), "exists": host.is_file()})
        jump_dir = work / "runs" / job_id / "jump_2cm" / body_name
        try:
            jump = _run_jump_video_s26(args, work, data, logs, job_id, jump_dir,
                                       body_name, ckpt_container)
        except Exception as exc:  # noqa: BLE001 - each extra video may fail alone
            jump = {"kind": "jump_2cm", "body": body_name, "ok": False,
                    "error": f"{type(exc).__name__}: {exc}", "videos": []}
        extra_videos.append(jump)
        for raw in jump.get("videos") or []:
            host = to_host(raw, data) if isinstance(raw, str) and raw.startswith("/workspace/") else Path(str(raw))
            videos.append({"source": "J7_jump_2cm", "body": body_name, "skill": "jump_2cm",
                           "path": str(host), "exists": host.is_file()})
    runs_dirs = [work / "runs" / name for name in ("J4", "J4b", "J6")]
    runs_dirs = [p for p in runs_dirs if p.is_dir()]
    cam_out = work / "runs" / job_id / "camera_check"
    cam = _run_camera_check_s26(args, work, logs, job_id, runs_dirs, cam_out,
                                [joint_body, separate_body])
    if args.dry_run:
        write_result(result, job_id, ok=False, status="NOT_RUN", dry_run=True,
                     camera_check=cam, videos=videos)
        return 0
    videos_by_body: dict[str, Any] = {}
    for item in videos:
        videos_by_body.setdefault(str(item["body"]), {}).setdefault(str(item["skill"]), []).append(item)
    ok = bool(cam.get("rc") == 0)
    write_result(result, job_id, ok=ok, videos=videos, video_count=len(videos),
                 extra_videos=extra_videos,
                 videos_by_body=videos_by_body, camera_check=cam,
                 camera_check_ok=bool(cam.get("rc") == 0),
                 joint_body=joint_body, separate_body=separate_body,
                 video_note=("success/failure clips are recorded by run_skill_demos; extra "
                             "videos are the per-body 0.6 kg pick (run_skill_demos floor_pick "
                             "--object-mass-kg 0.6) and 2 cm jump (jump_video.py) listed in "
                             "extra_videos, each allowed to fail alone"))
    print(f"[box_jobs] {job_id} j7_s26 camera_rc={cam.get('rc')} videos={len(videos)}", flush=True)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="job", required=True)
    for name, func, extra in (
        ("setup_proof", cmd_setup_proof, None),
        ("setup_proof_s23", cmd_setup_proof_s23, None),
        ("setup_check", cmd_setup_check, None),
        ("fall_test", cmd_fall_test, None),
        ("smoke_probe", cmd_smoke_probe, None),
        ("short_run", cmd_short_run, ("max_minutes", 57.0)),
        ("debug_run", cmd_debug_run, ("max_minutes", 87.0)),
        ("long_run", cmd_long_run, ("max_minutes", 270.0)),
        ("train", cmd_train, ("max_minutes", 57.0)),
        ("body_test", cmd_body_test, None),
        ("body_videos", cmd_body_videos, None),
        ("go_no_go", cmd_go_no_go, None),
        ("camera_stills", cmd_camera_stills, None),
        ("setup_proof_s24", cmd_setup_proof_s24, None),
        ("baseline_tests", cmd_baseline_tests_s24, None),
        ("halfway_change", cmd_halfway_change_s24, None),
        ("final_tests", cmd_final_tests_s24, None),
        ("next_smoke", cmd_next_smoke_s24, None),
        ("setup_proof_s25", cmd_setup_proof_s25, None),
        ("j1_s25", cmd_j1_s25, None),
        ("halfway_change_s25", cmd_halfway_change_s25, None),
        ("final_tests_s25", cmd_final_tests_s25, None),
        ("practice_test_s25", cmd_practice_test_s25, None),
        ("climb_check_s25", cmd_climb_check_s25, None),
        ("body_videos_s25", cmd_body_videos_s25, None),
        ("skill_demos_s25", cmd_skill_demos_s25, None),
        ("record_rollouts_s25", cmd_record_rollouts_s25, None),
        ("practice_train_s25", cmd_practice_train_s25, None),
        ("act_timing_s25", cmd_act_timing_s25, None),
        ("setup_proof_s26", cmd_setup_proof_s26, None),
        ("j1_s26", cmd_j1_s26, None),
        ("train_s26", cmd_train_s26, ("max_minutes", 87.0)),
        ("j3_s26", cmd_j3_s26, None),
        ("skill_s26", cmd_skill_s26, None),
        ("j5_s26", cmd_j5_s26, None),
        ("j7_s26", cmd_j7_s26, None),
    ):
        sp = sub.add_parser(name)
        _add_common(sp)
        if extra:
            sp.add_argument(f"--{extra[0].replace('_', '-')}", type=float, default=extra[1])
        sp.set_defaults(func=func)
    sp = sub.choices["train"]
    sp.add_argument("--job-id", default=None)
    sp.add_argument("--config", default=None)
    sp.add_argument("--config-from", default=None)
    sp.add_argument("--stage", choices=("short", "long"), default="short")
    sp.add_argument("--from-job", default=None)
    sp.add_argument("--seed", default=None)
    sp.add_argument("--num-envs", type=int, default=None)
    sp.add_argument("--num-envs-from", default=None)
    sp.add_argument("--save-interval", type=int, default=None)
    sp.add_argument("--quick-test-minutes", type=float, default=None)
    sp.add_argument("--second-lane", action="store_true")
    sp.add_argument("--second-lane-phase-seconds", type=float, default=600.0)
    sp.add_argument("--second-lane-loss-limit", type=float, default=0.20)
    sp.add_argument("--practice-script", default=None)
    sp.add_argument("--practice-config", default=None)
    sp.add_argument("--practice-init", default=None)
    sp.add_argument("--practice-dataset", default=None)
    sp.add_argument("--practice-args", default=None)
    sp.add_argument("--practice-max-minutes", type=float, default=50.0)
    sp = sub.choices["body_test"]
    sp.add_argument("--job-id", default=None)
    sp.add_argument("--body", nargs="+", default=None)
    sp.add_argument("--checkpoint", action="append", default=None)
    sp.add_argument("--out-subdir", default=None)
    sp.add_argument("--scenarios", default=None)
    sp.add_argument("--n-override", type=int, default=None)
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["body_videos"]
    sp.add_argument("--job-id", default=None)
    sp.add_argument("--body", nargs="+", default=None)
    sp.add_argument("--checkpoint", action="append", default=None)
    sp.add_argument("--out-subdir", default=None)
    sp.add_argument("--body-json-subdir", default=None)
    sp.add_argument("--scenarios", default=None)
    sp.add_argument("--max-clips", type=int, default=None)
    sp.add_argument("--clips", default=None)
    sp.add_argument("--terrain-time-limit-s", type=float, default=None)
    sp.add_argument("--flat-time-limit-s", type=float, default=None)
    sp.add_argument("--stride", type=int, default=None)
    sp.add_argument("--fps", type=int, default=None)
    sp.add_argument("--standing-only", action="store_true")
    sp.add_argument("--replay-arm", default=None)
    sp.add_argument("--terrain-json-dir", default=None)
    sp.add_argument("--terrain", action="store_true")
    sp.add_argument("--both-passes", action="store_true")
    sp.add_argument("--side-by-side", action="store_true")
    sp = sub.choices["go_no_go"]
    sp.add_argument("--job-id", default="J3")
    sp.add_argument("--go-rule", default=None)
    sp.add_argument("--baseline-json", default=None)
    sp.add_argument("--out-subdir", default=None)
    sp.add_argument("--from-job", default="J2")
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["camera_stills"]
    sp.add_argument("--job-id", default="J7")
    sp.add_argument("--out-subdir", default=None)
    sp.add_argument("--setups", default=None)
    sp.add_argument("--candidates", default=None)
    sp.add_argument("--launch-timeout-s", type=float, default=None)
    for setup_name in ("setup_proof_s24", "setup_proof_s25"):
        sp = sub.choices[setup_name]
        sp.add_argument("--job-id", default="J0")
        sp.add_argument("--envs", type=int, required=True)
        sp.add_argument("--n", type=int, required=True)
        sp.add_argument("--body-scenarios", required=True)
        sp.add_argument("--terrain-cells", required=True)
        sp.add_argument("--still-setup", required=True)
        sp.add_argument("--speed-envs", type=int, required=True)
        sp.add_argument("--speed-lowered-envs", type=int, required=True)
        sp.add_argument("--speed-min-updates-per-hour", type=float, required=True)
        sp.add_argument("--speed-minutes", type=float, required=True)
        sp.add_argument("--replay-arm", default=None)
        sp.add_argument("--config", default=None)
        sp.add_argument("--body-card", default=None)
        sp.add_argument("--checkpoint-rel", default=None)
    sp = sub.choices["baseline_tests"]
    sp.add_argument("--job-id", default="J2")
    sp.add_argument("--scenarios", required=True)
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["halfway_change"]
    sp.add_argument("--job-id", default="J4")
    sp.add_argument("--from-job", default="J3")
    sp.add_argument("--rule", default=None)
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["final_tests"]
    sp.add_argument("--job-id", default="J6")
    sp.add_argument("--body", nargs="+", required=True)
    sp.add_argument("--checkpoint", action="append", default=None)
    sp.add_argument("--out-subdir", default=None)
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["next_smoke"]
    sp.add_argument("--job-id", default="J8")
    sp.add_argument("--separate-config", required=True)
    sp.add_argument("--precise-config", required=True)
    sp.add_argument("--envs", type=int, required=True)
    sp = sub.choices["j1_s25"]
    sp.add_argument("--job-id", default="J1")
    sp.add_argument("--cells", default="stairs_15_down,stairs_15_up,box_20")
    sp.add_argument("--policy-paths", default="student,teacher")
    sp.add_argument("--n-override", type=int, default=None)
    sp.add_argument("--camera-setups", default="drawer,pick_place,floor_pick")
    sp.add_argument("--camera-candidates", default="all")
    sp.add_argument("--launch-timeout-s", type=float, default=None)
    sp = sub.choices["halfway_change_s25"]
    sp.add_argument("--job-id", default="J3h")
    sp.add_argument("--from-job", default="J3a")
    sp.add_argument("--rule", default=str(S25_CHANGE_RULE_PATH))
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["final_tests_s25"]
    sp.add_argument("--job-id", default="J4")
    sp.add_argument("--body", default=JOINT_BODY_V4)
    sp.add_argument("--checkpoint", action="append", default=None)
    sp.add_argument("--out-subdir", default=None)
    sp.add_argument("--replay-arm", default=None)
    sp.add_argument("--time2p5-cells", default=None)
    sp.add_argument("--time-multiplier", type=float, default=2.5)
    sp.add_argument("--practice-script", default=None)
    sp.add_argument("--practice-args", default=None)
    sub.choices["practice_test_s25"].add_argument("--job-id", default="J4b")
    sp = sub.choices["climb_check_s25"]
    sp.add_argument("--job-id", default="J4c")
    sp.add_argument("--body", default=JOINT_BODY_V4)
    sp.add_argument("--cells", required=True)
    sp.add_argument("--time-multiplier", type=float, default=None)
    sp.add_argument("--run", action="append", required=True,
                    help="LABEL:student|teacher:CHECKPOINT (host path), repeatable")
    sp = sub.choices["body_videos_s25"]
    sp.add_argument("--job-id", default="J5")
    sp.add_argument("--body", nargs="+", default=None)
    sp.add_argument("--checkpoint", action="append", default=None)
    sp.add_argument("--out-subdir", default=None)
    sp.add_argument("--body-json-subdir", default=None)
    sp.add_argument("--clips", default=None)
    sp.add_argument("--max-clips", type=int, default=None)
    sp.add_argument("--terrain-time-limit-s", type=float, default=None)
    sp.add_argument("--flat-time-limit-s", type=float, default=None)
    sp.add_argument("--terrain-json-dir", default=None)
    sp.add_argument("--both-passes", action="store_true", default=True)
    sp.add_argument("--replay-arm", default=None)
    sp.add_argument("--practice-body", default="go2_arx5_precise_practice_v1")
    sp.add_argument("--practice-json-subdir", default=None)
    sp.add_argument("--practice-clips", default="standing_floor:pass")
    sp = sub.choices["skill_demos_s25"]
    sp.add_argument("--job-id", default="J6")
    sp.add_argument("--body", default=JOINT_BODY_V4)
    sp.add_argument("--checkpoint", action="append", default=None)
    sp.add_argument("--skills", default="floor_pick,counter_pick")
    sp.add_argument("--episodes", type=int, default=50)
    sp.add_argument("--seed-list", default="demos_smoke")
    sp.add_argument("--device", default="cuda:0")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out-subdir", default=None)
    sp = sub.choices["record_rollouts_s25"]
    sp.add_argument("--job-id", default="J2")
    sp.add_argument("--script", default=None)
    sp.add_argument("--body", default=JOINT_BODY_V3)
    sp.add_argument("--checkpoint", default=None)
    sp.add_argument("--config", default="joint_body_v3")
    sp.add_argument("--stage", default="full")
    sp.add_argument("--dataset-config", default="dataset_v1")
    sp.add_argument("--num-envs-per-shard", type=int, default=512)
    sp.add_argument("--shards", type=int, default=4)
    sp.add_argument("--seconds", type=float, default=60.0)
    sp.add_argument("--record-seed", type=int, default=20261225)
    sp.add_argument("--extra-args", default=None)
    sp = sub.choices["practice_train_s25"]
    sp.add_argument("--job-id", default="J3b")
    sp.add_argument("--script", default=None)
    sp.add_argument("--config", default="precise_practice_v1")
    sp.add_argument("--init", default=None)
    sp.add_argument("--dataset", default=None)
    sp.add_argument("--stage", default="long")
    sp.add_argument("--num-envs", type=int, default=2048)
    sp.add_argument("--max-minutes", type=float, default=50.0)
    sp.add_argument("--extra-args", default=None)
    sp = sub.choices["setup_proof_s26"]
    sp.add_argument("--job-id", default="J0")
    sp.add_argument("--phase", choices=("all", "proof", "rest"), default="all",
                    help="proof: R2+v5 smoke+body test; rest: non-blocking smoke parts; all: both")
    sp.add_argument("--envs", type=int, default=64)
    sp.add_argument("--n", type=int, default=64)
    sp.add_argument("--body-scenarios", default="standing_normal")
    sp.add_argument("--speed-envs", type=int, default=4096)
    sp.add_argument("--speed-lowered-envs", type=int, default=3072)
    sp.add_argument("--speed-min-updates-per-hour", type=float, default=380.0)
    sp.add_argument("--speed-minutes", type=float, default=5.0)
    sp.add_argument("--skill-smoke-episodes", type=int, default=2)
    sp.add_argument("--skill-smoke-steps", type=int, default=120)
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["j1_s26"]
    sp.add_argument("--job-id", default="J1")
    sp.add_argument("--v4-checkpoint-rel", default=None)
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["train_s26"]
    sp.add_argument("--job-id", default="J2")
    sp.add_argument("--config", default=s26.JOINT_CONFIG_V5)
    sp.add_argument("--config-from", default=None)
    sp.add_argument("--stage", choices=("short", "long"), default="long")
    sp.add_argument("--from-job", default=None)
    sp.add_argument("--seed", default=None)
    sp.add_argument("--num-envs", type=int, default=None)
    sp.add_argument("--num-envs-from", default=None)
    sp.add_argument("--save-interval", type=int, default=250)
    sp.add_argument("--quick-test-minutes", type=float, default=60.0)
    sp.add_argument("--lane-b-config", default=s26.SEPARATE_CONFIG_V2)
    sp.add_argument("--lane-b-seed", default=s26.LANE_B_SEED_SPEC)
    sp.add_argument("--lane-b-max-minutes", type=float, default=204.0)
    sp.add_argument("--second-lane-loss-limit", type=float, default=0.40,
                    help="stop J2b when J2 loses more than this fraction of its alone speed")
    sp = sub.choices["j3_s26"]
    sp.add_argument("--job-id", default="J3")
    sp.add_argument("--only-2p5x", action="store_true", default=False,
                    help="J3b: run only the deferred 2.5x terrain cells")
    sp.add_argument("--body", default=s26.JOINT_BODY_V5)
    sp.add_argument("--checkpoint", default="from_jobs:J2")
    sp.add_argument("--v4-card", default=s26.JOINT_BODY_V4)
    sp.add_argument("--v4-checkpoint", default=s26.V4_CKPT_SPEC)
    sp.add_argument("--time2p5-cells", default=None)
    sp.add_argument("--time-multiplier", type=float, default=2.5)
    sp.add_argument("--weight-checks", default="all")
    sp.add_argument("--weight-estimator", choices=("on", "off"), default="off")
    sp.add_argument("--command-guard", choices=("on", "off"), default="off")
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["skill_s26"]
    sp.add_argument("--job-id", default="J4")
    sp.add_argument("--body-choice", default=None)
    sp.add_argument("--body", default=None)
    sp.add_argument("--separate-body", action="store_true")
    sp.add_argument("--checkpoint", default=None)
    sp.add_argument("--fallback-card", default=s26.JOINT_BODY_V4)
    sp.add_argument("--fallback-checkpoint", default=s26.V4_CKPT_SPEC)
    sp.add_argument("--skills", default=",".join(s26.S26_SKILLS))
    sp.add_argument("--variant-episodes", type=int, default=20)
    sp.add_argument("--counted-episodes", type=int, default=50)
    sp.add_argument("--estimator-choice", default=None)
    sp.add_argument("--force-estimator", choices=("on", "off"), default=None)
    sp.add_argument("--skip-unless-estimator", choices=("on", "off"), default=None)
    sp.add_argument("--command-guard", choices=("on", "off"), default="on")
    sp.add_argument("--device", default="cuda:0")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out-subdir", default=None)
    sp = sub.choices["j5_s26"]
    sp.add_argument("--job-id", default="J5")
    sp.add_argument("--body", default=s26.SEPARATE_BODY_V2)
    sp.add_argument("--stairs-min-minutes-left", type=float, default=8.0)
    sp.add_argument("--replay-arm", default=None)
    sp = sub.choices["j7_s26"]
    sp.add_argument("--job-id", default="J7")
    sp.add_argument("--body-choice", default=None)
    sp.add_argument("--separate-body", default=s26.SEPARATE_BODY_V2)
    sp.add_argument("--camera-timeout-s", type=float, default=600.0)
    sp = sub.choices["act_timing_s25"]
    sp.add_argument("--job-id", default="J7")
    sp.add_argument("--script", default=None)
    sp.add_argument("--skill", default="floor_pick")
    sp.add_argument("--steps", type=int, default=2000)
    sp.add_argument("--fast-steps", type=int, default=300)
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--num-workers", type=int, default=4)
    sp.add_argument("--device", default="cuda:0")
    sp.add_argument("--repeat-to", type=int, default=10)
    sp.add_argument("--fast-resolution", type=int, default=224)
    sp.add_argument("--synthetic-episodes", type=int, default=10)
    sp.add_argument("--synthetic-frames", type=int, default=300)
    sp.add_argument("--venv", default="~/venv_act")
    sp.add_argument("--hdf5-dir-subdir", default="J6")
    sp.add_argument("--extra-args", default=None)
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
