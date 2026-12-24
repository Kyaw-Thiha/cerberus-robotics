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
# S24 package layout unpacked by provision.sh under $HOME/cerberus-data/s24/.
S24_V2_CKPT_REL = "s24/checkpoints/model_5983.pt"
S24_V21_CKPT_REL = "s24/checkpoints/v21_model_20513.pt"
S24_REPLAY_ARM_REL = "s24/body/replay_arm.npz"
JOINT_BODY_V3 = "go2_arx5_joint_body_v3"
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
    timeout_s: float | None = None,
) -> tuple[int, str]:
    """Run one container command, retrying crashes up to `retries` and cleaning leftovers between tries."""
    # kit_retry writes the simulator output here; one folder per launch label keeps it for the R2 sync.
    kit_dir = log_path.parent / "kit" / log_path.stem
    inner = f"export CERBERUS_KIT_ATTEMPT_DIR={shlex.quote(to_container(kit_dir, host_data_dir()))} && {inner}"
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
        out[str(name)] = {
            "success_rate": _maybe_float(row.get("success_rate")),
            "no_fall_rate": _maybe_float(row.get("no_fall_rate")),
            "reached_finish_rate": _maybe_float(row.get("reached_finish_rate")),
            "signed_mean_roll_deg": _maybe_float(row.get("signed_mean_roll_deg")),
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
    for key in ("flat_scenarios", "reached_scenario", "low_position_scenario",
                "roll_scenario", "terrain_scenario"):
        if key not in checks:
            raise JobError(f"change rule {rule_path}: check missing {key}")
    return rule


def evaluate_change_rule(rule: dict[str, Any], values: dict[str, dict[str, Any]], *,
                         baseline_low_position_m: float | None,
                         terrain_start_mean: float | None,
                         terrain_end_mean: float | None) -> dict[str, Any]:
    """Pure J4 decision: first applicable rule in config order, or the default config."""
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


def _run_body_test(args: argparse.Namespace, work: Path, data: Path, logs: Path, job_id: str,
                   out_dir: Path, bodies: list[str], checkpoints: dict[str, str],
                   *, extra: list[str] | None = None, replay_raw: str | None = None,
                   label: str | None = None) -> tuple[int, Path]:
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
                            marker="[body_test] STARTED")
    tag = label or job_id
    rc, _ = run_inner(tag, inner, logs / f"{tag}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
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
                      label: str | None = None) -> tuple[int, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = ["--body", *bodies, "--out-dir", to_container(out_dir, data)]
    for name in bodies:
        if checkpoints.get(name):
            argv += ["--checkpoint", f"{name}={checkpoints[name]}"]
    if cells:
        argv += ["--cells", str(cells)]
    if n_override is not None:
        argv += ["--n-override", str(int(n_override))]
    argv.append("--resume")
    inner = container_inner("policy/locomotion/eval/terrain_test.py", argv, data_dir=data,
                            marker="[terrain_test] STARTED")
    tag = label or job_id
    rc, _ = run_inner(tag, inner, logs / f"{tag}.log",
                      container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
                      dry_run=args.dry_run)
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
                 stopped_by_time=doc.get("stopped_by_time"), stage_log=doc.get("stage_log"))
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


# ---- S24 queue jobs ------------------------------------------------------------------------------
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
    v2_host = data_rel(S24_V2_CKPT_REL, data)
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
            ["--smoke", "--config", "joint_body_v3", "--num-envs", str(int(args.envs)),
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
            args, work, data, logs, job_id, body_dir, [JOINT_BODY_V3],
            {JOINT_BODY_V3: v2}, extra=body_extra, replay_raw=_s24_replay(args),
            label=f"{job_id}_body_test",
        )
        if args.dry_run:
            body_ok, body_summary = False, {}
        else:
            body_doc = read_json(body_dir / f"body_test_{JOINT_BODY_V3}.json")
            body_summary = _summarize_body_doc(body_doc, JOINT_BODY_V3)
            body_ok = bool(rc_body == 0 and _body_complete(
                body_doc, JOINT_BODY_V3, args.body_scenarios.split(",")))
            store_part("body_test", {"ok": body_ok, "summary": body_summary})

    if part_passed("terrain_test"):
        terrain_ok = True
        terrain_cells = parts["terrain_test"].get("cells") or args.terrain_cells.split(",")
    else:
        rc_terrain, _ = _run_terrain_test(
            args, work, data, logs, job_id, terrain_dir, [JOINT_BODY_V3], {JOINT_BODY_V3: v2},
            cells=args.terrain_cells, n_override=int(args.n), label=f"{job_id}_terrain_test",
        )
        if args.dry_run:
            terrain_ok, terrain_cells = False, args.terrain_cells.split(",")
        else:
            terrain_doc = read_json(terrain_dir / f"terrain_test_{JOINT_BODY_V3}.json")
            terrain_cells = args.terrain_cells.split(",")
            terrain_ok = bool(rc_terrain == 0 and _terrain_complete(
                terrain_doc, JOINT_BODY_V3, terrain_cells))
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
            args, work, data, logs, job_id, video_dir, [JOINT_BODY_V3], {JOINT_BODY_V3: v2},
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
            ["--config", "joint_body_v3", "--stage", "long",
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


def cmd_baseline_tests_s24(args: argparse.Namespace) -> int:
    job_id = getattr(args, "job_id", None) or "J2"
    work, data, logs = _paths(args)
    result = result_path_of(args, job_id)
    # Flat tests of both bodies first, then v2.1 terrain (J6 needs it as the relative
    # reference), then v2 terrain. Each finished part is cached in runs/J2/parts.json
    # and J2.json is rewritten atomically after every step, so a retry or a timeout
    # keeps the parts that already finished.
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
    sp = sub.choices["setup_proof_s24"]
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
