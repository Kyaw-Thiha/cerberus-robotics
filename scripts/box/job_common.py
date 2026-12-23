#!/usr/bin/env python3
"""Shared thin-CLI plumbing for box queue job scripts: plan, config hash, git commit, result JSON."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DATA_HOST_DEFAULT = os.environ.get("CERBERUS_HOST_DATA") or str(Path.home() / "cerberus-data")
DATA_CONT_DEFAULT = "/workspace/cerberus-data"
REPO_CONT = "/workspace/cerberus"
ISAACLAB_SH = "/workspace/isaaclab/isaaclab.sh"
CONTAINER_PYTHONPATH = (
    f"{REPO_CONT}:{REPO_CONT}/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps"
)
RESULT_SCHEMA = "cerberus.box.job_result/1"


def git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), capture_output=True, text=True, check=True
        )
        return proc.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - boxes without .git report unknown
        return os.environ.get("CERBERUS_COMMIT", "unknown")


def hash_config(payload: Any) -> str:
    from policy.manipulation.eval.harness import hash_config as _hash_config

    return _hash_config(payload)


def rate_entry(successes: int, n: int) -> dict[str, Any]:
    from policy.manipulation.eval.harness import wilson_interval

    if isinstance(successes, bool) or isinstance(n, bool):
        raise ValueError("successes and n must be ints")
    successes, n = int(successes), int(n)
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"invalid counts: successes={successes} n={n}")
    lo, hi = wilson_interval(successes, n)
    return {
        "successes": successes,
        "n": n,
        "rate": (float(successes) / float(n)) if n else 0.0,
        "wilson_lo": float(lo),
        "wilson_hi": float(hi),
    }


def _summarize_config_file(path: Path) -> dict[str, Any]:
    rec: dict[str, Any] = {"path": str(path)}
    try:
        data = path.read_bytes()
        rec["sha256"] = hashlib.sha256(data).hexdigest()
    except OSError:
        rec["sha256"] = None
    return rec


def _host_to_container(path: str | Path, data_dir: str | Path) -> str:
    p = Path(str(path))
    data = Path(str(data_dir))
    repo = _REPO_ROOT
    for base, cont in ((data, DATA_CONT_DEFAULT), (repo, REPO_CONT)):
        try:
            rel = p.resolve().relative_to(base.resolve())
        except (ValueError, OSError):
            continue
        return f"{cont}/{rel.as_posix()}"
    return str(path)


def container_eval_command(
    script_rel: str,
    argv: list[str],
    *,
    data_dir: str | Path,
    env: dict[str, str] | None = None,
    extra_pythonpath: str = "",
) -> list[str]:
    """Wrap an eval script in vm_container.sh + isaaclab.sh -p (same pattern as box_k)."""
    env_parts = {
        "TERM": "xterm",
        "HEADLESS": "1",
        "PYTHONPATH": CONTAINER_PYTHONPATH + (f":{extra_pythonpath}" if extra_pythonpath else ""),
        "ISAACLAB_PATH": "/workspace/isaaclab",
        "CERBERUS_STARTUP_WINDOW_S": "1500",
        "PYTHONUNBUFFERED": "1",
    }
    if env:
        env_parts.update(env)
    export = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_parts.items())
    inner = shlex.join([ISAACLAB_SH, "-p", script_rel, *argv])
    container_cmd = f"cd {REPO_CONT} && export {export} && {inner}"
    return ["bash", str(_REPO_ROOT / "scripts" / "host" / "vm_container.sh"), container_cmd]


def host_path(*parts: str | Path) -> str:
    return str(Path(*parts))


def data_path(data_dir: str | Path, *parts: str | Path) -> str:
    return str(Path(data_dir, *parts))


def common_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--work-dir", default=os.environ.get("QUEUE_WORK_DIR", str(_REPO_ROOT / "outputs" / "s21_status" / "queue")))
    ap.add_argument("--out", default=None, help="result JSON path (default: <work-dir>/results/<job>.json)")
    ap.add_argument("--data-dir", default=DATA_HOST_DEFAULT, help="host data dir mounted at /workspace/cerberus-data")
    ap.add_argument("--execute", action="store_true", help="actually run planned eval commands")
    ap.add_argument("--metrics-json", default=None,
                    help="attach counts from an existing eval JSON mapping cell -> {successes,n}")
    ap.add_argument("--commit", default=None, help="override git commit recorded in the result JSON")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--smoke-one", action="store_true", help="one-episode preflight smoke of the exact config")
    ap.add_argument("--leg-models", default=None)
    ap.add_argument("--v2-checkpoint", default=None)
    ap.add_argument("--v21-checkpoint", default=None)
    ap.add_argument("--v21-leg-models", default=None)
    ap.add_argument("--teacher-checkpoint", default=None)
    ap.add_argument("--drawer-student", default=None)
    ap.add_argument("--j1-checkpoint", default=None)
    ap.add_argument("--j2-checkpoint", default=None)
    ap.add_argument("--bank-dir", default=None)
    return ap


def resolve_defaults(args: argparse.Namespace) -> dict[str, str]:
    data = Path(args.data_dir)
    vals = {
        "data_dir": str(data),
        "work_dir": str(args.work_dir),
        "leg_models": args.leg_models or str(data / "box_k" / "leg_v2" / "onnx"),
        "v2_checkpoint": args.v2_checkpoint or str(data / "box_k" / "leg_v2" / "model_18965.pt"),
        "v21_checkpoint": args.v21_checkpoint or str(data / "box_k" / "v21" / "candidate" / "model.pt"),
        "v21_leg_models": args.v21_leg_models or args.leg_models or str(data / "box_k" / "leg_v2_1" / "onnx"),
        "teacher_checkpoint": args.teacher_checkpoint or str(data / "box_k" / "drawer_chain2" / "model_300.pt"),
        "drawer_student": args.drawer_student
        or str(data / "box_g" / "il" / "drawer_act_vision" / "checkpoints" / "100000" / "pretrained_model"),
        "j1_checkpoint": args.j1_checkpoint
        or str(data / "box_g" / "il" / "j1_act_vision" / "checkpoints" / "100000" / "pretrained_model"),
        "j2_checkpoint": args.j2_checkpoint
        or str(data / "box_g" / "il" / "j2_act_privileged" / "checkpoints" / "100000" / "pretrained_model"),
        "bank_dir": args.bank_dir or str(data / "arm_trajectory_bank"),
        "drawer_dataset": str(data / "lerobot" / "drawer_rl_teacher_vision"),
        "pick_vision_dataset": str(data / "box_k" / "lerobot" / "pick_place_scripted_vision"),
        "pick_privileged_dataset": str(data / "box_k" / "lerobot" / "pick_place_scripted_privileged"),
        "hdf5": str(data / "box_g" / "demos" / "pick_place_scripted" / "pick_place_scripted.hdf5"),
        "reachable": str(_REPO_ROOT / "outputs" / "arm_aware_v2" / "reachable_pose_set" / "reachable_pose_set.npz"),
        "baseline": str(data / "box_k" / "v21" / "eval" / "phase0_baseline.json"),
    }
    return vals


def normalize_metrics(doc: Any) -> dict[str, dict[str, Any]]:
    """Convert {cell: {successes, n}} (or {"cells": ...}) into Wilson rate entries."""
    cells = doc.get("cells", doc) if isinstance(doc, dict) else {}
    if not isinstance(cells, dict):
        raise ValueError("metrics JSON must map cell name -> {successes, n}")
    out: dict[str, dict[str, Any]] = {}
    for name, item in cells.items():
        if not isinstance(item, dict):
            raise ValueError(f"metrics entry {name!r} must be a mapping with successes/n")
        if "successes" not in item or "n" not in item:
            raise ValueError(f"metrics entry {name!r} requires successes and n")
        out[str(name)] = rate_entry(int(item["successes"]), int(item["n"]))
    return out


def collect_rates(root: str | Path) -> dict[str, dict[str, Any]]:
    """Collect every measurable rate under an eval output dir with n + Wilson bounds."""
    root_path = Path(root)
    rates: dict[str, dict[str, Any]] = {}
    if not root_path.exists():
        return rates
    for path in sorted(root_path.rglob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rel = path.relative_to(root_path).as_posix() if path != root_path else path.name
        _collect_doc(doc, rel, rates)
    for path in sorted(root_path.rglob("*.csv")):
        try:
            with path.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if "successes" in row and "n_eval" in row and row["successes"] not in ("", None):
                        name = row.get("cell_id") or path.stem
                        base = name if name not in rates else f"{path.relative_to(root_path)}:{name}"
                        try:
                            rates[base] = rate_entry(int(float(row["successes"])), int(float(row["n_eval"])))
                        except (TypeError, ValueError):
                            continue
        except OSError:
            continue
    return rates


def _collect_doc(doc: Any, prefix: str, rates: dict[str, dict[str, Any]]) -> None:
    if isinstance(doc, list):
        for i, item in enumerate(doc):
            _collect_doc(item, f"{prefix}[{i}]", rates)
        return
    if not isinstance(doc, dict):
        return
    label = str(doc.get("cell_id") or doc.get("speed_name") or doc.get("condition") or "")
    key = f"{prefix}:{label}" if label else prefix
    if isinstance(doc.get("successes"), int) and not isinstance(doc.get("successes"), bool):
        n = doc.get("n_eval", doc.get("n"))
        if isinstance(n, int) and not isinstance(n, bool):
            try:
                rates[key] = rate_entry(doc["successes"], n)
            except ValueError:
                pass
    for rate_key in ("no_fall", "object_retained"):
        block = doc.get(rate_key)
        if isinstance(block, dict) and isinstance(block.get("successes"), int) and isinstance(block.get("n"), int):
            rates[f"{key}:{rate_key}"] = rate_entry(block["successes"], block["n"])
    if isinstance(doc.get("no_fall_count"), int) and isinstance(doc.get("fall_count"), int):
        rates[f"{key}:no_fall"] = rate_entry(doc["no_fall_count"], doc["no_fall_count"] + doc["fall_count"])
    if isinstance(doc.get("no_fall_rate"), (int, float)):
        n = doc.get("env_episodes", doc.get("n_episodes", doc.get("n")))
        if isinstance(n, int) and not isinstance(n, bool) and n > 0:
            successes = round(float(doc["no_fall_rate"]) * n)
            rates[f"{key}:no_fall"] = rate_entry(successes, n)
    pred = doc.get("predicate_33")
    if isinstance(pred, dict) and isinstance(pred.get("successes_33"), int) \
            and isinstance(pred.get("episodes_completed"), int):
        rates[f"{key}:predicate_33"] = rate_entry(pred["successes_33"], pred["episodes_completed"])
    for key_name, value in doc.items():
        if key_name in ("no_fall", "object_retained", "predicate_33"):
            continue
        if isinstance(value, (dict, list)):
            child = f"{key}:{key_name}" if key_name not in ("rows", "conditions", "modes", "fall_metrics") else key
            _collect_doc(value, child, rates)


def build_plan_commands(plan: dict[str, Any], args: argparse.Namespace, defaults: dict[str, str]) -> list[dict[str, Any]]:
    """Fill {placeholders} in plan command argv lists with resolved paths."""
    vals = {**defaults, "work_dir": str(args.work_dir), "data_dir": str(args.data_dir),
            "seed_base": str(args.seed_base), "commit": args.commit or git_commit()}
    out: list[dict[str, Any]] = []
    for cmd in plan.get("commands", []):
        new = dict(cmd)
        new["argv"] = [str(a).format(**vals) for a in cmd["argv"]]
        if "output_dir" in cmd:
            new["output_dir"] = str(cmd["output_dir"]).format(**vals)
        out.append(new)
    return out


def finalize(job_id: str, plan: dict[str, Any], args: argparse.Namespace, defaults: dict[str, str]) -> int:
    started = time.time()
    commit = args.commit or git_commit()
    args.commit = commit
    commands = build_plan_commands(plan, args, defaults)
    config_files = [_summarize_config_file(_REPO_ROOT / rel) if not Path(rel).is_absolute()
                    else _summarize_config_file(Path(rel)) for rel in plan.get("config_files", [])]
    config_payload = {
        "job": job_id,
        "commands": [c["argv"] for c in commands],
        "config_files": config_files,
        "parameters": plan.get("parameters", {}),
    }
    cfg_hash = hash_config(config_payload)
    print(f"[{job_id}] config_hash={cfg_hash} git_commit={commit}", flush=True)

    out_path = Path(args.out) if args.out else Path(args.work_dir) / "results" / f"{job_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rates: dict[str, dict[str, Any]] = {}
    notes = list(plan.get("notes", []))
    status = "NOT_RUN"
    label = "NOT RUN"
    exit_code = 0
    if args.metrics_json:
        metrics_doc = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
        rates = normalize_metrics(metrics_doc)
        status, label = "MEASURED", "MEASURED"
        notes.append(f"rates attached from {args.metrics_json}")
    elif args.execute:
        for cmd in commands:
            print(f"[{job_id}] run {cmd['name']}: {' '.join(shlex.quote(a) for a in cmd['argv'])}", flush=True)
            proc = subprocess.run(cmd["argv"], cwd=str(_REPO_ROOT), check=False)
            if proc.returncode != 0:
                exit_code = proc.returncode
                status = "FAILED"
                label = "NOT RUN"
                notes.append(f"command {cmd['name']} exited {proc.returncode}")
                break
        if exit_code == 0:
            for cmd in commands:
                if cmd.get("output_dir"):
                    rates.update(collect_rates(cmd["output_dir"]))
            status, label = ("MEASURED" if rates else "MEASURED_NO_RATES"), "MEASURED"
            if not rates:
                notes.append("commands succeeded; no parseable rate files found under output dirs")
    else:
        print(json.dumps({"job": job_id, "config_hash": cfg_hash, "git_commit": commit,
                          "commands": [c["argv"] for c in commands]}, indent=2, sort_keys=True), flush=True)

    result = {
        "schema": RESULT_SCHEMA,
        "job": job_id,
        "status": status,
        "label": label,
        "git_commit": commit,
        "config_hash": cfg_hash,
        "config_files": config_files,
        "parameters": plan.get("parameters", {}),
        "commands": commands,
        "rates": rates,
        "notes": notes,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "ended_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"[{job_id}] wrote {out_path} status={status} rates={len(rates)} config_hash={cfg_hash} "
          f"git_commit={commit}", flush=True)
    return 1 if exit_code else 0
