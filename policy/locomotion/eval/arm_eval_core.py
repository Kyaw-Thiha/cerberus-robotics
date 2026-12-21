"""Pure (CPU-importable) helpers for ``arm_motion_stability_eval.py``.

- capability-bounded random velocity command sampling (``configs/capabilities/*.yaml``)
- baseline-JSON loading/validation (delegates to the fixed gate spec, refuses without baseline)
- push-recovery CSV loading (the CSV written by the existing ``push_recovery_eval.py``)
- measured-payload assembly for ``arm_motion_stability_spec.verdict``.

No torch / isaaclab / gymnasium imports.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _gate():
    """Load the sibling gate spec by file path (avoids importing policy.locomotion on CPU)."""
    name = "_arm_motion_stability_spec_for_core"
    module = sys.modules.get(name)
    if module is not None:
        return module
    path = Path(__file__).with_name("arm_motion_stability_spec.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_capability(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{p}: capability config is not a mapping")
    for key in ("min_nonzero_speed", "max_speed"):
        if key not in data:
            raise ValueError(f"{p}: missing capability key {key!r}")
    for axis in ("vx", "vy", "wz"):
        if axis not in data["max_speed"]:
            raise ValueError(f"{p}: max_speed missing {axis!r}")
    if float(data["min_nonzero_speed"]) < 0.0:
        raise ValueError(f"{p}: min_nonzero_speed must be >= 0")
    for axis in ("vx", "vy", "wz"):
        if float(data["max_speed"][axis]) < 0.0:
            raise ValueError(f"{p}: max_speed.{axis} must be >= 0")
    return data


def _sample_axis(
    rng: np.random.Generator,
    n: int,
    *,
    min_nonzero: float,
    max_positive: float,
    backward_allowed: bool,
    backward_range: list[float] | None,
    stop_prob: float,
) -> np.ndarray:
    """Sample one velocity axis as {0} union allowed nonzero speed ranges (JEPLO rule: nonzero >= min)."""
    if max_positive <= 0.0:
        return np.zeros(n, dtype=float)
    nonzero = rng.random(n) >= float(stop_prob)
    mag = np.zeros(n, dtype=float)
    sign = np.ones(n, dtype=float)
    if backward_allowed:
        neg_mask = rng.random(n) < 0.35
        sign[neg_mask] = -1.0
        if backward_range is not None:
            lo, hi = float(backward_range[0]), float(backward_range[1])
            neg_lo, neg_hi = sorted((abs(lo), abs(hi)))
            neg_lo = max(neg_lo, min_nonzero)
            neg_hi = min(neg_hi, max_positive)
            if neg_hi >= neg_lo:
                mag = np.where(neg_mask, rng.uniform(neg_lo, neg_hi, n), mag)
                sign = np.where(neg_mask, -1.0, 1.0)
            else:
                sign = np.where(neg_mask, 1.0, 1.0)
    pos_mask = sign > 0.0
    low = min(min_nonzero, max_positive)
    if np.any(pos_mask):
        mag = np.where(pos_mask, rng.uniform(low, max_positive, n), mag)
    mag = np.where(nonzero, mag, 0.0)
    return sign * mag


def sample_capability_commands(count: int, capability: Mapping[str, Any], seed: int = 0) -> np.ndarray:
    """Sample ``count`` velocity commands ``[vx, vy, wz]`` inside the capability envelope.

    Nonzero per-axis magnitudes are drawn in ``[min_nonzero_speed, max_speed[axis]]`` (never in the
    ``(0, min_nonzero_speed)`` gap); zero is allowed and means the hard-stop command.  Lateral axis
    is zero when its capability maximum is 0 (the stock capability configs).  Yaw uses
    ``yaw_rate_drive_max`` when a planar command is active and ``yaw_rate_inplace_max`` otherwise.
    INFERRED envelope sampler (the capability YAML files were authored for planning/eval; no
    separate sampled-command distribution is pinned in the repo).
    """
    if int(count) < 0:
        raise ValueError("count must be >= 0")
    rng = np.random.default_rng(int(seed))
    n = int(count)
    min_s = float(capability["min_nonzero_speed"])
    max_speed = capability["max_speed"]
    stop_prob = 0.25
    vx = _sample_axis(
        rng,
        n,
        min_nonzero=min_s,
        max_positive=float(max_speed["vx"]),
        backward_allowed=bool(capability.get("backward_allowed", False)),
        backward_range=capability.get("backward_range"),
        stop_prob=stop_prob,
    )
    vy = _sample_axis(
        rng,
        n,
        min_nonzero=min_s,
        max_positive=float(max_speed["vy"]),
        backward_allowed=bool(capability.get("backward_allowed", False)),
        backward_range=capability.get("backward_range"),
        stop_prob=stop_prob,
    )
    planar_active = np.linalg.norm(np.stack([vx, vy], axis=1), axis=1) > 0.0
    wz_max = float(max_speed["wz"])
    drive_max = min(wz_max, float(capability.get("yaw_rate_drive_max", wz_max)))
    inplace_max = min(wz_max, float(capability.get("yaw_rate_inplace_max", wz_max)))
    wz = np.zeros(n, dtype=float)
    for idx in range(n):
        cap = drive_max if planar_active[idx] else (inplace_max if capability.get("inplace_rotation_allowed", True) else 0.0)
        if cap <= 0.0:
            continue
        if rng.random() < stop_prob:
            continue
        lo = min(min_s, cap) if min_s > 0.0 else 0.0
        mag = rng.uniform(lo, cap)
        wz[idx] = mag if rng.random() < 0.5 else -mag
    return np.stack([vx, vy, wz], axis=1).astype(float)


def load_baseline_json(path: str | Path, eval_protocol: str) -> dict[str, Any]:
    """Load + validate the Phase 0 baseline JSON; refuses without the required baseline numbers."""
    p = Path(path)
    if not p.is_file():
        raise _gate().BaselineRequiredError(f"baseline JSON not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise _gate().BaselineRequiredError(f"baseline JSON unreadable: {p}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise _gate().BaselineRequiredError(f"baseline JSON must be an object: {p}")
    baseline = _gate().validate_baseline(raw)
    if baseline["eval_protocol"] != eval_protocol:
        raise _gate().BaselineRequiredError(
            f"baseline was not measured on the same eval: baseline protocol {baseline['eval_protocol']!r} "
            f"!= runner protocol {eval_protocol!r}"
        )
    return dict(raw)


def load_push_recovery_curve_csv(path: str | Path) -> dict[str, float]:
    """Read the summary CSV written by ``push_recovery_eval.py`` into a curve mapping."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"push-recovery CSV not found: {p}")
    curve: dict[str, float] = {}
    with open(p, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"magnitude_n", "terrain_level", "success_rate"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"{p}: expected columns {sorted(required)}, got {reader.fieldnames}")
        for row in reader:
            key = f"{row['magnitude_n']}N@level{row['terrain_level']}"
            curve[key] = float(row["success_rate"])
    return curve


def load_json_if_present(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected a JSON object")
    return data


PROBE_VERDICT_STATUS = "NOT COMPUTED (probe)"


def probe_verdict(
    reason: str = "measurement-only mode (--no-gate): baseline protocol check and gate verdict skipped",
) -> dict[str, Any]:
    """Verdict block for a measurement-only probe run (no gate baseline required)."""
    return {
        "computed": False,
        "pass": None,
        "status": PROBE_VERDICT_STATUS,
        "reason": str(reason),
        "adversarial_gate": "NOT RUN",
    }


def wilson_interval_95(successes: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for raw probe measurements (reuses the repo harness helper)."""
    from policy.manipulation.eval.harness import wilson_interval

    return wilson_interval(int(successes), int(n))


def assemble_measured_payload(
    *,
    eval_protocol: str,
    no_fall: Mapping[str, Any],
    velocity_tracking_error: float,
    push_recovery_curve: Mapping[str, Any] | None,
    arm_stowed_v1: Mapping[str, Any] | None,
    joint_target_interface: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Put the eval-runner pieces into the exact schema ``arm_motion_stability_spec.verdict`` expects."""
    return {
        "eval_protocol": eval_protocol,
        "no_fall": dict(no_fall),
        "velocity_tracking_error": float(velocity_tracking_error),
        "push_recovery_curve": dict(push_recovery_curve) if push_recovery_curve is not None else None,
        "arm_stowed_v1": dict(arm_stowed_v1) if arm_stowed_v1 is not None else {},
        "joint_target_interface": (
            dict(joint_target_interface)
            if joint_target_interface is not None
            else {"env_episodes": 0, "arm_joint_targets_commanded_directly": False}
        ),
    }


def push_recovery_hook_command(
    checkpoint: str,
    *,
    task: str,
    output_csv: str,
    magnitudes: str = "0,40,80,120,160,200",
    terrain_levels: str = "",
    trials_per_cell: int = 100,
) -> list[str]:
    """Exact command list reusing the existing ``push_recovery_eval.py`` (never rewritten)."""
    cmd = [
        "python",
        "policy/locomotion/eval/push_recovery_eval.py",
        "--task",
        task,
        "--checkpoint",
        checkpoint,
        "--magnitudes",
        magnitudes,
        "--trials_per_cell",
        str(int(trials_per_cell)),
        "--output",
        output_csv,
    ]
    if terrain_levels:
        cmd += ["--terrain_levels", terrain_levels]
    return cmd


__all__ = [
    "PROBE_VERDICT_STATUS",
    "assemble_measured_payload",
    "load_baseline_json",
    "load_capability",
    "load_json_if_present",
    "load_push_recovery_curve_csv",
    "probe_verdict",
    "push_recovery_hook_command",
    "sample_capability_commands",
    "wilson_interval_95",
]
