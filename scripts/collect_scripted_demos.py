#!/usr/bin/env python3
"""Box D: collect N strict-successful pick-place scripted demos (GPU-side thin driver).

What it wraps (decision logged in outputs/s18_status/pipe2.md):
- the existing plate pick-place pipeline: docs/arena_spike/q4/q4_run.py -> scripts/arena_mimic_go2_arx5.py
  record, which drives the shared ScriptedPickPlace machine (policy/manipulation/go2_arx5_stack/waypoints.py),
  applies the q4 accepted physics baseline (padboxes 5 mm, drive 1000/100/50, hold as_run) and accepts
  --grasp_yaw_deg 0.0 (docs/place_box_c_runbook.md section 3);
- demo_collection/sources/scripted (source identity, HDF5 episode data_source stamping, manifest);
- demo_collection/sources/camera_recorder (selected arm wrist RGB-D spec; success-path only);
- scripts/host/kit_retry.py (launch-retry pattern from docs/arena_spike/kit_launch.py) for the 20-60% Kit
  launch crashes.

Success is scored by the pre-registered strict pick_place predicate
(policy/manipulation/skills/pick_place/success.py). An episode is merged only when:
1. the recorder exported it as successful and the trace/report score it strict_success (contact required; an
   attempt without contact probe data is NOT SCORED, never fabricated);
2. it carries the required camera_obs keys (selected arm wrist rgb+depth; no global/front camera).
Every merge stamps attrs["data_source"]="scripted" on the episode group; a manifest is written.
Resumable: existing episodes + merged shard markers in collection_state.json are kept across invocations;
each launch writes its own shard directory and only strict-accepted episodes are copied into the cumulative
HDF5. Nothing is uploaded.

LABEL: all code/pure planning is CPU-tested; the GPU/simulator path is NOT RUN here (UNTESTED IN SIMULATOR).
Heavy modules (h5py) are imported lazily; this module imports cleanly without h5py/torch/isaaclab.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_description.sensors.arm_camera_config import DEFAULT_CAMERA_MODE
from policy.manipulation.datasets.schema import DATA_SOURCES
from policy.manipulation.demo_collection.sources.base import (
    stamp_episode_data_source,
    write_dataset_manifest,
)
from policy.manipulation.demo_collection.sources.camera_recorder import (
    load_camera_specs,
)
from policy.manipulation.demo_collection.sources.scripted import ScriptedSource
from policy.manipulation.skills.pick_place.success import pick_place_success

DEFAULT_CONFIG = "configs/pick_place_demos.yaml"


# ---------------------------------------------------------------------------------------------------------
# Config & pure planning
# ---------------------------------------------------------------------------------------------------------
def load_demos_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load and validate configs/pick_place_demos.yaml (pure)."""
    cfg_path = Path(path)
    with cfg_path.open() as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{cfg_path} must contain a YAML mapping")
    validate_demos_config(cfg)
    return dict(cfg)


def validate_demos_config(cfg: Mapping[str, Any]) -> None:
    """Validate the config invariants required by the Box D collection contract."""
    if cfg.get("data_source") not in DATA_SOURCES:
        raise ValueError(f"data_source must be one of {list(DATA_SOURCES)}, got {cfg.get('data_source')!r}")
    demos = cfg.get("demos")
    if (
        isinstance(demos, (str, bytes))
        or not isinstance(demos, list)
        or not demos
        or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in demos)
    ):
        raise ValueError(f"demos must be a non-empty list of positive ints, got {demos!r}")
    ev = cfg.get("eval")
    if not isinstance(ev, Mapping):
        raise ValueError("config is missing the 'eval' mapping")
    if int(ev.get("episodes_min", 0)) < 20:
        raise ValueError("eval.episodes_min must be >= 20")
    if int(ev.get("parallel_envs_min", 0)) < 8:
        raise ValueError("eval.parallel_envs_min must be >= 8")
    if int(ev.get("episodes", 0)) < int(ev.get("episodes_min", 0)):
        raise ValueError("eval.episodes must be >= eval.episodes_min")
    rec = cfg.get("recorder")
    if not isinstance(rec, Mapping):
        raise ValueError("config is missing the 'recorder' mapping")
    place_fix = rec.get("place_fix")
    if not isinstance(place_fix, Mapping):
        raise ValueError("recorder.place_fix is required (docs/place_box_c_runbook.md section 3)")
    for key in ("procedure", "asset", "hold", "grasp_yaw_deg", "drive_stiffness", "drive_damping", "drive_effort"):
        if key not in place_fix:
            raise ValueError(f"recorder.place_fix is missing required key {key!r}")
    yaw = float(place_fix["grasp_yaw_deg"])
    if not math.isfinite(yaw):
        raise ValueError("recorder.place_fix.grasp_yaw_deg must be finite")
    cam = cfg.get("camera")
    if not isinstance(cam, Mapping):
        raise ValueError("config is missing the 'camera' mapping")
    res = int(cam.get("resolution", 0))
    if res <= 0:
        raise ValueError("camera.resolution must be positive")
    if not cam.get("recorder_keys"):
        raise ValueError("camera.recorder_keys must be a non-empty list")
    if any("global" in str(k).lower() for k in cam["recorder_keys"]):
        raise ValueError(
            "camera.recorder_keys names a global/front camera; policy cameras are ARM-mounted only (wrist_cam_rgb)"
        )
    scoring = cfg.get("scoring")
    if not isinstance(scoring, Mapping):
        raise ValueError("config is missing the 'scoring' mapping")
    if float(scoring.get("dt", 0)) <= 0:
        raise ValueError("scoring.dt must be > 0")
    plate_size = scoring.get("plate_size_m")
    if not isinstance(plate_size, (list, tuple)) or len(plate_size) != 2 or min(plate_size) <= 0:
        raise ValueError("scoring.plate_size_m must be two positive numbers")
    launch = cfg.get("launch")
    if not isinstance(launch, Mapping):
        raise ValueError("config is missing the 'launch' mapping")
    for key in ("retry_script", "startup_window_s", "max_startup_launches", "max_collection_launches"):
        if key not in launch:
            raise ValueError(f"launch is missing required key {key!r}")


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _REPO_ROOT / path


def build_place_spec(cfg: Mapping[str, Any], *, grasp_yaw_deg: float | None = None) -> dict[str, Any]:
    """Build the q4_run spec dict: accepted q4 baseline + place-fix + cameras, pure."""
    pf = cfg["recorder"]["place_fix"]
    cam = cfg["camera"]
    spec: dict[str, Any] = {
        "procedure": str(pf["procedure"]),
        "asset": str(pf["asset"]),
        "pad_box_thickness_mm": float(pf["pad_box_thickness_mm"]),
        "drive_stiffness": float(pf["drive_stiffness"]),
        "drive_damping": float(pf["drive_damping"]),
        "drive_effort": float(pf["drive_effort"]),
        "hold": str(pf["hold"]),
        "grasp_yaw_deg": float(pf["grasp_yaw_deg"] if grasp_yaw_deg is None else grasp_yaw_deg),
        "grasp_pitch_deg": float(pf.get("grasp_pitch_deg", 90.0)),
        "pick_center_dz": float(pf.get("pick_center_dz", 0.0)),
        "lift_speed_m_s": float(pf.get("lift_speed_m_s", 0.10)),
        "lift_speed_scale": float(pf.get("lift_speed_scale", 1.0)),
        "settle_delay_s": float(pf.get("settle_delay_s", 0.0)),
        "grasp_forward_offset_m": float(pf.get("grasp_forward_offset_m", 0.0)),
        "place_forward_offset_m": float(pf.get("place_forward_offset_m", 0.0)),
        "descend_place_speed_scale": float(pf.get("descend_place_speed_scale", 1.0)),
        "place_hold_steps": int(pf.get("place_hold_steps", 0)),
        "seed": int(cfg["recorder"].get("seed", 1)),
        "max_episode_steps": int(cfg["recorder"].get("max_episode_steps", 600)),
        "stills": False,
        "enable_cameras": True,
        "camera_mode": DEFAULT_CAMERA_MODE,
        "camera_resolution": int(cam["resolution"]),
    }
    if pf.get("place_rot_tol") is not None:
        spec["place_rot_tol"] = float(pf["place_rot_tol"])
    return spec


def build_q4_command(
    cfg: Mapping[str, Any],
    attempts: int,
    out_dir: str | Path,
    *,
    grasp_yaw_deg: float | None = None,
    python: str | None = None,
) -> list[str]:
    """Pure argv for docs/arena_spike/q4/q4_run.py (accepted baseline + place fix + cameras)."""
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError(f"attempts must be a positive int, got {attempts!r}")
    rec = cfg["recorder"]
    spec = build_place_spec(cfg, grasp_yaw_deg=grasp_yaw_deg)
    interpreter = str(python or rec.get("python", "python"))
    spec_json = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return [
        interpreter,
        str(rec["launcher_script"]),
        "--variant",
        str(rec.get("variant", "pick_place_demos")),
        "--attempts",
        str(attempts),
        "--out-dir",
        str(out_dir),
        "--pick-kind",
        str(rec.get("pick_kind", "arena")),
        "--spec-json",
        spec_json,
    ]


def launch_env(cfg: Mapping[str, Any], base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment variables for scripts/host/kit_retry.py (startup window / launch cap)."""
    env = dict(os.environ if base is None else base)
    launch = cfg["launch"]
    env["CERBERUS_STARTUP_WINDOW_S"] = str(float(launch["startup_window_s"]))
    env["CERBERUS_MAX_LAUNCHES"] = str(int(launch["max_startup_launches"]))
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def build_launch_command(
    cfg: Mapping[str, Any],
    q4_command: list[str],
    *,
    python: str | None = None,
) -> list[str]:
    """Pure argv wrapping the q4 command through the repo's launch-retry wrapper (kit_retry.py)."""
    interpreter = str(python or sys.executable)
    return [interpreter, str(cfg["launch"]["retry_script"]), "--", *q4_command]


def dry_run_plan(
    cfg: Mapping[str, Any],
    target_demos: int,
    out_root: str | Path,
    *,
    existing: int = 0,
    python: str | None = None,
) -> dict[str, Any]:
    """Deterministic plan of the next launch (no I/O besides pure config/camera specs)."""
    if isinstance(target_demos, bool) or not isinstance(target_demos, int) or target_demos < 1:
        raise ValueError(f"target_demos must be a positive int, got {target_demos!r}")
    out = Path(out_root)
    remaining = max(0, target_demos - int(existing))
    rec = cfg["recorder"]
    attempts = remaining * int(rec.get("attempts_per_demo", 3)) + int(rec.get("attempts_pad", 5)) if remaining else 0
    shard_dir = out / "shards" / "shard_000"
    q4_cmd = build_q4_command(cfg, attempts, shard_dir, python=python) if remaining else []
    camera_specs = load_camera_specs(
        resolution=int(cfg["camera"]["resolution"]),
        config_path=resolve_path(cfg["camera"]["spec_config"]),
    )
    return {
        "status": "UNVERIFIED",
        "reference_run": "NOT RUN",
        "target_demos": target_demos,
        "existing_demos": int(existing),
        "remaining": remaining,
        "attempts_next_shard": attempts,
        "dataset_path": str(out / cfg["hdf5_name"]),
        "manifest_path": str(out / cfg["manifest_name"]),
        "state_path": str(out / cfg["state_name"]),
        "shard_dir": str(shard_dir),
        "q4_command": q4_cmd,
        "launch_command": build_launch_command(cfg, q4_cmd) if q4_cmd else [],
        "spec": build_place_spec(cfg),
        "camera_spec_shapes": {k: list(v.shape) for k, v in sorted(camera_specs.items())},
        "camera_recorder_keys": list(cfg["camera"]["recorder_keys"]),
        "camera_desired_not_in_rig": list(cfg["camera"].get("desired_keys_not_in_rig", [])),
    }


# ---------------------------------------------------------------------------------------------------------
# Trace/report strict scoring (pure numpy; contact never fabricated)
# ---------------------------------------------------------------------------------------------------------
def read_trace_rows(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def read_report(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return {}
    return doc if isinstance(doc, dict) else {}


def _vec3(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    out = []
    for item in value[:3]:
        if isinstance(item, bool) or item is None:
            return None
        try:
            val = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        out.append(val)
    return out


def _finite_num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def score_attempt_trace(
    attempt: Mapping[str, Any],
    trace_rows: list[dict[str, Any]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Score one attempt's trace rows with pick_place_success (strict). Pure; never fabricates contact."""
    attempt_index = int(attempt.get("index", 0))
    rows = sorted(
        (r for r in trace_rows if r.get("attempt") == attempt_index),
        key=lambda r: int(r.get("step", 0)),
    )
    if len(rows) < 2:
        return {
            "attempt": attempt_index,
            "scored": False,
            "strict_success": False,
            "reason": f"trace has {len(rows)} rows for attempt {attempt_index}",
            "criteria": None,
        }
    scoring = cfg["scoring"]
    min_force = float(scoring.get("contact_force_min_n", 0.0))
    cube_pos, cube_vel, ee_pos, closed, contact = [], [], [], [], []
    for row in rows:
        if row.get("contact_status") != "ok" or row.get("contact_normal_force_n") is None:
            return {
                "attempt": attempt_index,
                "scored": False,
                "strict_success": False,
                "reason": "gripper_contact unavailable in trace (contact probe not ok); NOT SCORED",
                "criteria": None,
            }
        cp, cv, ep = (
            _vec3(row.get("cube_pos_w")),
            _vec3(row.get("cube_lin_vel_w")),
            _vec3(row.get("eef_pos_w")),
        )
        ga = _finite_num(row.get("gripper_action"))
        forces = row.get("contact_normal_force_n")
        if cp is None or cv is None or ep is None or ga is None or not isinstance(forces, (list, tuple)):
            return {
                "attempt": attempt_index,
                "scored": False,
                "strict_success": False,
                "reason": "trace row lacks strict-predicate fields (cube/eef/gripper/contact)",
                "criteria": None,
            }
        vals = [_finite_num(v) for v in forces]
        if any(v is None for v in vals):
            return {
                "attempt": attempt_index,
                "scored": False,
                "strict_success": False,
                "reason": "contact normal force contains non-finite values; NOT SCORED",
                "criteria": None,
            }
        cube_pos.append(cp)
        cube_vel.append(cv)
        ee_pos.append(ep)
        closed.append(bool(ga < 0.0))
        contact.append(any(abs(float(v)) > min_force for v in vals))
    plate = _vec3(attempt.get("plate"))
    if plate is None:
        return {
            "attempt": attempt_index,
            "scored": False,
            "strict_success": False,
            "reason": "report attempt has no plate centre",
            "criteria": None,
        }
    plate_size = [float(v) for v in scoring["plate_size_m"]]
    plate_center = [plate[0], plate[1], plate[2] + float(scoring.get("plate_thickness_m", 0.01)) / 2.0]
    traj = {
        "cube_pos": np.asarray(cube_pos, dtype=float),
        "cube_vel": np.asarray(cube_vel, dtype=float),
        "ee_pos": np.asarray(ee_pos, dtype=float),
        "gripper_closed": np.asarray(closed, dtype=bool),
        "gripper_contact": np.asarray(contact, dtype=bool),
        "plate_center": np.asarray(plate_center, dtype=float),
        "plate_half_extents": np.asarray([plate_size[0] / 2.0, plate_size[1] / 2.0], dtype=float),
        "dt": float(scoring["dt"]),
    }
    try:
        result = pick_place_success(traj)
    except ValueError as exc:
        return {
            "attempt": attempt_index,
            "scored": False,
            "strict_success": False,
            "reason": f"predicate rejected trajectory: {exc}",
            "criteria": None,
        }
    return {
        "attempt": attempt_index,
        "scored": True,
        "strict_success": bool(result.strict_success),
        "reason": result.reason or ("" if result.strict_success else "strict predicate false"),
        "criteria": {
            "picked": result.picked,
            "lifted": result.lifted,
            "transported": result.transported,
            "descended": result.descended,
            "released": result.released,
            "rests_on_plate": result.rests_on_plate,
            "held_through": result.held_through,
            "rest_held_s": result.rest_held_s,
        },
    }


def _report_attempts(report: Mapping[str, Any] | None) -> list[Any] | None:
    """Return the attempt list from a recorder report.

    Lab 3.0's ``scripts/arena_mimic_go2_arx5.py record`` (and therefore a q4_run shard)
    stores attempts under ``report['progress']['attempts']``; older synthetic reports used a
    top-level ``attempts`` key. Accept the real nested schema first and keep the flat fallback.
    """
    if not isinstance(report, Mapping):
        return None
    attempts = report.get("attempts")
    if isinstance(attempts, list):
        return attempts
    progress = report.get("progress")
    if isinstance(progress, Mapping):
        nested = progress.get("attempts")
        if isinstance(nested, list):
            return nested
    return None


def evaluate_shard_report(
    report: Mapping[str, Any],
    trace_rows: list[dict[str, Any]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Score every successful recorder attempt in a shard report; return success order + accepted positions."""
    attempts = _report_attempts(report)
    if attempts is None:
        return {"success_attempts": [], "scores": [], "accepted_positions": [], "rejected": []}
    success_attempts = [a for a in attempts if isinstance(a, Mapping) and a.get("status") == "success"]
    scores: list[dict[str, Any]] = []
    accepted_positions: list[int] = []
    rejected: list[dict[str, Any]] = []
    for pos, attempt in enumerate(success_attempts):
        score = score_attempt_trace(attempt, trace_rows, cfg)
        score["export_position"] = pos
        scores.append(score)
        if score["strict_success"]:
            accepted_positions.append(pos)
        else:
            rejected.append(
                {
                    "export_position": pos,
                    "attempt": score["attempt"],
                    "reason": score["reason"] or "strict predicate false",
                }
            )
    return {
        "success_attempts": [int(a.get("index", 0)) for a in success_attempts],
        "scores": scores,
        "accepted_positions": accepted_positions,
        "rejected": rejected,
    }


# ---------------------------------------------------------------------------------------------------------
# HDF5 helpers (h5py lazy; fake backend injectable)
# ---------------------------------------------------------------------------------------------------------
def _resolve_open_h5(open_h5: Callable[[Path, str], Any] | None) -> Callable[[Path, str], Any]:
    if open_h5 is not None:
        return open_h5
    import h5py  # lazy: absent on the CPU laptop

    return h5py.File


def _demo_sort_key(name: str) -> tuple[int, int | str]:
    tail = name.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, name)


def _attrs_get(attrs: Any, key: str, default: Any = None) -> Any:
    if attrs is None:
        return default
    getter = getattr(attrs, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    try:
        return attrs[key]
    except Exception:  # noqa: BLE001
        return default


def _dataset_array(ds: Any) -> np.ndarray:
    try:
        return np.asarray(ds[()])
    except Exception:  # noqa: BLE001 - fake backend exposes .data
        return np.asarray(ds.data)


def _is_group(obj: Any) -> bool:
    return hasattr(obj, "keys") and callable(obj.keys)


def _get_or_create_group(parent: Any, name: str) -> Any:
    if name in parent:
        return parent[name]
    return parent.create_group(name)


def count_dataset_episodes(
    dataset_path: str | Path,
    *,
    open_h5: Callable[[Path, str], Any] | None = None,
) -> int:
    """Count successful episodes in the cumulative HDF5; 0 when the file is absent. Pure-ish (fake injectable)."""
    path = Path(dataset_path)
    if not path.is_file() and open_h5 is None:
        return 0
    opener = _resolve_open_h5(open_h5)
    try:
        with opener(path, "r") as f:
            if "data" not in f:
                return 0
            data = f["data"]
            count = 0
            for key in data:
                episode = data[key]
                if _is_group(episode) and bool(
                    _attrs_get(episode.attrs if hasattr(episode, "attrs") else None, "success", True)
                ):
                    count += 1
            return count
    except Exception:  # noqa: BLE001 - absent/unreadable dataset counts as 0
        return 0


def episode_camera_keys(episode: Any) -> list[str]:
    if "camera_obs" not in episode:
        return []
    group = episode["camera_obs"]
    return sorted(k for k in group if not _is_group(group[k]))


def camera_check(episode: Any, cfg: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify required camera_obs keys and 224 (config resolution) H/W shapes on an exported episode."""
    required = list(cfg["camera"]["recorder_keys"])
    keys = episode_camera_keys(episode)
    missing = [k for k in required if k not in keys]
    if missing:
        return False, f"camera_obs missing {missing} (present {keys})"
    res = int(cfg["camera"]["resolution"])
    camera_group = episode["camera_obs"]
    for key in required:
        ds = camera_group[key]
        shape = getattr(ds, "shape", None)
        if shape is None or len(shape) != 4:
            return False, f"camera {key} has invalid shape {shape!r}"
        if int(shape[1]) != res or int(shape[2]) != res:
            return False, f"camera {key} resolution {shape[1]}x{shape[2]} != {res}x{res}"
        if int(shape[0]) < 1:
            return False, f"camera {key} has no frames"
    return True, ""


def _copy_group_children(src: Any, dst: Any) -> None:
    for key in list(src.keys()):
        child = src[key]
        if _is_group(child):
            new_group = _get_or_create_group(dst, key)
            _copy_group_children(child, new_group)
            for attr_key, attr_val in dict(getattr(child, "attrs", {}) or {}).items():
                new_group.attrs[attr_key] = attr_val
        else:
            if key in dst:
                del dst[key]
            dst.create_dataset(key, data=_dataset_array(child))


def merge_shard_into_dataset(
    shard_hdf5: str | Path,
    dataset_hdf5: str | Path,
    accepted_positions: list[int],
    cfg: Mapping[str, Any],
    *,
    open_h5: Callable[[Path, str], Any] | None = None,
    data_source: str = "scripted",
    predicate_version: str | None = None,
    max_new: int | None = None,
) -> dict[str, Any]:
    """Copy strict-accepted, camera-complete episodes from a shard HDF5 into the cumulative dataset.

    Every copied episode gets attrs: data_source, success=True, strict_success=True, predicate_version.
    Returns {"merged": [new_keys], "rejected": [...]}. h5py stays lazy unless ``open_h5`` is injected.
    """
    shard = Path(shard_hdf5)
    dataset = Path(dataset_hdf5)
    if not shard.is_file():
        return {"merged": [], "rejected": [{"source_key": None, "reason": f"shard HDF5 absent: {shard}"}]}
    predicate_version = predicate_version or str(cfg.get("predicate_version", "pick_place_strict_v1"))
    opener = _resolve_open_h5(open_h5)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    merged: list[str] = []
    rejected: list[dict[str, Any]] = []
    with opener(shard, "r") as src_f, opener(dataset, "a") as dst_f:
        if "data" not in src_f:
            return {"merged": [], "rejected": [{"source_key": None, "reason": "shard has no data group"}]}
        src_data = src_f["data"]
        src_keys = sorted(src_data.keys(), key=_demo_sort_key)
        dst_data = _get_or_create_group(dst_f, "data")
        if hasattr(src_data, "attrs") and src_data.attrs:
            for attr_key, attr_val in dict(src_data.attrs).items():
                if _attrs_get(getattr(dst_data, "attrs", None), attr_key) is None:
                    dst_data.attrs[attr_key] = attr_val
        existing_keys = sorted(dst_data.keys(), key=_demo_sort_key)
        next_index = len(existing_keys)
        for pos in sorted({int(p) for p in accepted_positions}):
            if max_new is not None and len(merged) >= int(max_new):
                break
            if pos < 0 or pos >= len(src_keys):
                rejected.append(
                    {"export_position": pos, "source_key": None, "reason": "export position out of range"}
                )
                continue
            source_key = src_keys[pos]
            episode = src_data[source_key]
            cam_ok, cam_reason = camera_check(episode, cfg)
            if not cam_ok:
                rejected.append({"export_position": pos, "source_key": source_key, "reason": cam_reason})
                continue
            dest_key = f"demo_{next_index}"
            dest = dst_data.create_group(dest_key)
            _copy_group_children(episode, dest)
            src_attrs = dict(getattr(episode, "attrs", {}) or {})
            for attr_key, attr_val in src_attrs.items():
                if attr_key in ("data_source", "success", "strict_success", "predicate_version"):
                    continue
                dest.attrs[attr_key] = attr_val
            dest.attrs["success"] = True
            dest.attrs["strict_success"] = True
            dest.attrs["data_source"] = data_source
            dest.attrs["predicate_version"] = predicate_version
            merged.append(dest_key)
            next_index += 1
    return {"merged": merged, "rejected": rejected}


# ---------------------------------------------------------------------------------------------------------
# State, manifest and collection loop
# ---------------------------------------------------------------------------------------------------------
def _write_json(path: Path, doc: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def _read_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            doc = json.loads(path.read_text())
            if isinstance(doc, dict):
                return doc
        except Exception:  # noqa: BLE001
            pass
    return {"merged_shards": [], "launches": []}


def write_collection_manifest(
    out_root: str | Path,
    cfg: Mapping[str, Any],
    *,
    n_episodes: int,
    created_with: str = "UNSPECIFIED_COMMIT",
) -> Path:
    """Write the dataset manifest (data_source=scripted, camera keys, 224 image shape)."""
    if n_episodes < 1:
        raise ValueError("manifest requires n_episodes >= 1")
    cam = cfg["camera"]
    res = int(cam["resolution"])
    return write_dataset_manifest(
        out_root,
        data_source=str(cfg["data_source"]),
        skill=str(cfg["skill"]),
        task=str(cfg["task"]),
        n_episodes=int(n_episodes),
        predicate_version=str(cfg.get("predicate_version", "pick_place_strict_v1")),
        suffix="",
        camera_keys=list(cam["recorder_keys"]),
        image_shape=[res, res, 3],
        created_with=created_with,
    )


def _rename_manifest_if_needed(out_root: Path, cfg: Mapping[str, Any]) -> Path:
    default_manifest = out_root / "manifest.yaml"
    wanted = out_root / str(cfg.get("manifest_name", "manifest.yaml"))
    if wanted.name != default_manifest.name and default_manifest.is_file():
        wanted.parent.mkdir(parents=True, exist_ok=True)
        default_manifest.replace(wanted)
    return wanted


def ingest_shard(
    shard_dir: str | Path,
    dataset_path: str | Path,
    cfg: Mapping[str, Any],
    *,
    open_h5: Callable[[Path, str], Any] | None = None,
    max_new: int | None = None,
    data_source: str | None = None,
) -> dict[str, Any]:
    """Score a finished shard and merge strict-accepted, camera-complete episodes into the dataset."""
    shard = Path(shard_dir)
    report = read_report(shard / "report.json")
    trace = read_trace_rows(shard / "trace.jsonl")
    if not report:
        return {
            "shard": str(shard),
            "merged": [],
            "rejected": [],
            "scored": False,
            "reason": "report.json missing or unreadable",
            "scores": [],
        }
    evaluated = evaluate_shard_report(report, trace, cfg)
    source = ScriptedSource()
    ds = data_source or source.data_source or str(cfg["data_source"])
    merge = merge_shard_into_dataset(
        shard / "demos.hdf5",
        dataset_path,
        evaluated["accepted_positions"],
        cfg,
        open_h5=open_h5,
        data_source=ds,
        predicate_version=str(cfg.get("predicate_version", "pick_place_strict_v1")),
        max_new=max_new,
    )
    return {
        "shard": str(shard),
        "scored": True,
        "success_attempts": evaluated["success_attempts"],
        "accepted_positions": evaluated["accepted_positions"],
        "scores": evaluated["scores"],
        "rejected": [*evaluated["rejected"], *merge["rejected"]],
        "merged": merge["merged"],
    }


def default_runner(command: list[str], env: Mapping[str, str]) -> int:
    """Run one launch command (subprocess imported lazily; tests inject a fake runner)."""
    proc = subprocess.run(command, env=dict(env), check=False)
    return int(proc.returncode)


def run_collection(
    cfg: Mapping[str, Any],
    target_demos: int,
    out_root: str | Path,
    *,
    runner: Callable[[list[str], Mapping[str, str]], int] | None = None,
    open_h5: Callable[[Path, str], Any] | None = None,
    created_with: str = "UNSPECIFIED_COMMIT",
    python: str | None = None,
) -> dict[str, Any]:
    """Resumable collection loop: launches q4_run shards via kit_retry until target strict demos exist."""
    if isinstance(target_demos, bool) or not isinstance(target_demos, int) or target_demos < 1:
        raise ValueError(f"target_demos must be a positive int, got {target_demos!r}")
    out = Path(out_root)
    shards_dir = out / "shards"
    dataset_path = out / str(cfg["hdf5_name"])
    state_path = out / str(cfg.get("state_name", "collection_state.json"))
    out.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)
    state = _read_state(state_path)
    merged_shards = [str(s) for s in state.get("merged_shards", [])]
    launches = list(state.get("launches", []))
    run_fn = default_runner if runner is None else runner
    env = launch_env(cfg)

    # Resume: ingest any already-finished shard that is not marked merged.
    for shard in sorted(p for p in shards_dir.glob("shard_*") if p.is_dir()):
        if str(shard) in merged_shards:
            continue
        if not (shard / "report.json").is_file():
            continue
        current = count_dataset_episodes(dataset_path, open_h5=open_h5)
        max_new = max(0, target_demos - current)
        if max_new == 0:
            break
        result = ingest_shard(shard, dataset_path, cfg, open_h5=open_h5, max_new=max_new)
        merged_shards.append(str(shard))
        state["merged_shards"] = merged_shards
        launches.append({"shard": str(shard), "resumed": True, "merged": result["merged"]})
        state["launches"] = launches
        _write_json(state_path, state)

    max_collection_launches = int(cfg["launch"]["max_collection_launches"])
    collection_launches = 0
    while collection_launches < max_collection_launches:
        current = count_dataset_episodes(dataset_path, open_h5=open_h5)
        if current >= target_demos:
            break
        existing_nums = [
            int(p.name.split("_")[-1])
            for p in shards_dir.glob("shard_*")
            if p.is_dir() and p.name.split("_")[-1].isdigit()
        ]
        shard_index = (max(existing_nums) + 1) if existing_nums else 0
        shard_dir = shards_dir / f"shard_{shard_index:03d}"
        remaining = target_demos - current
        attempts = remaining * int(cfg["recorder"].get("attempts_per_demo", 3)) + int(
            cfg["recorder"].get("attempts_pad", 5)
        )
        q4_cmd = build_q4_command(cfg, attempts, shard_dir, python=python)
        launch_cmd = build_launch_command(cfg, q4_cmd)
        rc = int(run_fn(launch_cmd, env))
        collection_launches += 1
        launch_record: dict[str, Any] = {
            "shard": str(shard_dir),
            "launch_command": launch_cmd,
            "q4_command": q4_cmd,
            "exit_code": rc,
            "merged": [],
        }
        if (shard_dir / "report.json").is_file():
            current_after = count_dataset_episodes(dataset_path, open_h5=open_h5)
            max_new = max(0, target_demos - current_after)
            result = ingest_shard(shard_dir, dataset_path, cfg, open_h5=open_h5, max_new=max_new)
            merged_shards.append(str(shard_dir))
            launch_record["merge"] = result
            launch_record["merged"] = result["merged"]
            launch_record["accepted_positions"] = result.get("accepted_positions", [])
            state["merged_shards"] = merged_shards
        else:
            launch_record["error"] = "shard produced no report.json"
        launches.append(launch_record)
        state["launches"] = launches
        _write_json(state_path, state)

    final_count = count_dataset_episodes(dataset_path, open_h5=open_h5)
    manifest_path: Path | None = None
    if final_count > 0:
        write_collection_manifest(out, cfg, n_episodes=final_count, created_with=created_with)
        manifest_path = _rename_manifest_if_needed(out, cfg)
        state["manifest_path"] = str(manifest_path)
    if state.get("merged_shards"):
        # stamp every episode group in the cumulative dataset (belt-and-braces for external recorders)
        stamp_episode_data_source(
            dataset_path,
            str(cfg["data_source"]),
            str(cfg.get("predicate_version", "pick_place_strict_v1")),
            open_h5=open_h5,
        )
    state["dataset_path"] = str(dataset_path)
    state["n_episodes"] = final_count
    state["target_demos"] = target_demos
    state["status"] = "MEASURED" if final_count >= target_demos else "INCOMPLETE"
    _write_json(state_path, state)
    return {
        "status": state["status"],
        "dataset_path": str(dataset_path),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "state_path": str(state_path),
        "n_episodes": final_count,
        "target_demos": target_demos,
        "launches": len(launches),
        "shards_merged": len(state.get("merged_shards", [])),
        "data_source": str(cfg["data_source"]),
        "reference_run": "NOT RUN",
    }


# ---------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="collection YAML (default: %(default)s)")
    parser.add_argument(
        "--target-demos",
        type=int,
        default=None,
        help="successful demos to collect in the cumulative HDF5 (default: max of config demos)",
    )
    parser.add_argument("--output-dir", default=None, help="output directory (default: config output_dir)")
    parser.add_argument("--python", default=None, help="Isaac Python interpreter (default: config recorder.python)")
    parser.add_argument("--created-with", default="UNSPECIFIED_COMMIT", help="manifest created_with string")
    parser.add_argument("--dry-run", action="store_true", help="print the next launch plan; imports no Isaac/h5py")
    parser.add_argument("--json", action="store_true", help="print JSON summary")
    parser.add_argument(
        "--score-shard",
        default=None,
        metavar="DIR",
        help="score a finished q4 shard (report.json + trace.jsonl) with the strict predicate; prints JSON, never launches",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = resolve_path(args.config)
    try:
        cfg = load_demos_config(cfg_path)
    except Exception as exc:  # noqa: BLE001 - actionable CLI error
        print(f"error: {exc}", file=sys.stderr)
        return 2
    target = args.target_demos if args.target_demos is not None else max(int(d) for d in cfg["demos"])
    if target < 1:
        print("error: --target-demos must be >= 1", file=sys.stderr)
        return 2
    out_root = resolve_path(args.output_dir if args.output_dir is not None else cfg["output_dir"])
    python = args.python if args.python is not None else str(cfg["recorder"].get("python", "python"))
    if args.score_shard is not None:
        shard = resolve_path(args.score_shard)
        report = read_report(shard / "report.json")
        trace = read_trace_rows(shard / "trace.jsonl")
        evaluated = evaluate_shard_report(report, trace, cfg)
        evaluated["strict_success"] = len(evaluated["accepted_positions"])
        evaluated["attempts_reported"] = len(_report_attempts(report) or [])
        evaluated["shard"] = str(shard)
        print(json.dumps(evaluated, indent=2, sort_keys=True))
        return 0
    if args.dry_run:
        existing = (
            count_dataset_episodes(out_root / str(cfg["hdf5_name"]))
            if (out_root / str(cfg["hdf5_name"])).is_file()
            else 0
        )
        plan = dry_run_plan(cfg, target, out_root, existing=existing, python=python)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    summary = run_collection(
        cfg,
        target,
        out_root,
        created_with=args.created_with,
        python=python,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"[collect_scripted_demos] {summary['status']}: {summary['n_episodes']}/{summary['target_demos']} "
            f"strict demos -> {summary['dataset_path']} (manifest {summary['manifest_path']})"
        )
    return 0 if summary["n_episodes"] >= summary["target_demos"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
