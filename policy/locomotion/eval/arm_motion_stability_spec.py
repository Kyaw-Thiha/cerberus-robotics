"""Arm-motion stability acceptance gate (pure python, no simulator).

Data structure (``policy/locomotion/eval/arm_motion_stability_spec.yaml``) + ``verdict(measured, baseline)``.

Gate criteria, exactly as fixed before any data:
(a) no-fall rate >= 0.95 over >= 4096 env-episodes with random arm motion and velocity commands inside the
    measured capability range;
(b) base-velocity tracking error not more than 25% worse than the Phase 0 arm-stowed policy measured on the
    SAME eval;
(c) push-recovery curve re-run, reported beside Phase 0;
(d) arm-stowed v1 under the same random arm motion reported (arm-blind comparison, eval only);
(e) joint-target interface run with >= 256 env-episodes with arm joint targets commanded directly.

``verdict`` REQUIRES the supplied baseline numbers and RAISES ``ValueError`` if they are absent or incomplete
(or if the baseline was measured on a different eval protocol) — this is deliberate: the gate cannot be
evaluated, let alone moved, without the Phase 0 baseline.

Adversarial gate: **NOT RUN** (reported in the verdict, never claimed as passed here).

100% CPU-prep: no simulator was run by this module; ``verdict`` only evaluates numbers passed in.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

SPEC_PATH = Path(__file__).with_name("arm_motion_stability_spec.yaml")
ADVERSARIAL_GATE_LABEL = "NOT RUN"


def load_spec(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else SPEC_PATH
    with open(p, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    if not isinstance(spec, dict) or "criteria" not in spec:
        raise ValueError(f"invalid arm motion stability spec at {p}")
    return spec


SPEC: dict[str, Any] = load_spec()


class BaselineRequiredError(ValueError):
    """Raised when the Phase 0 baseline numbers are absent or unusable."""


def _finite_number(value: Any, name: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {v}")
    if non_negative and v < 0.0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    return v


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_baseline(baseline: Any) -> dict[str, Any]:
    if baseline is None or not isinstance(baseline, Mapping):
        raise BaselineRequiredError(
            "baseline numbers are REQUIRED for this gate (Phase 0 arm-stowed policy measured on the SAME eval); "
            "refusing to evaluate without them"
        )
    missing = [k for k in SPEC["baseline_required_fields"] if k not in baseline]
    if missing:
        raise BaselineRequiredError(
            f"baseline is missing required Phase 0 fields {missing}; refusing to evaluate the gate without "
            "the baseline numbers"
        )
    protocol = baseline.get("eval_protocol")
    if not isinstance(protocol, str) or not protocol:
        raise BaselineRequiredError("baseline.eval_protocol must be a non-empty string")
    try:
        vel = _finite_number(baseline["velocity_tracking_error"], "baseline.velocity_tracking_error", positive=True)
    except ValueError as exc:
        raise BaselineRequiredError(f"invalid baseline velocity tracking error: {exc}") from exc
    curve = baseline["push_recovery_curve"]
    if curve is None or (isinstance(curve, (list, dict, tuple)) and len(curve) == 0):
        raise BaselineRequiredError("baseline.push_recovery_curve must be a non-empty curve")
    return {
        "eval_protocol": protocol,
        "velocity_tracking_error": vel,
        "push_recovery_curve": curve,
    }


def _validate_measured(measured: Any) -> dict[str, Any]:
    if not isinstance(measured, Mapping):
        raise ValueError("measured must be a mapping")
    missing = [k for k in SPEC["measured_required_fields"] if k not in measured]
    if missing:
        raise ValueError(f"measured is missing required fields {missing}")
    protocol = measured.get("eval_protocol")
    if not isinstance(protocol, str) or not protocol:
        raise ValueError("measured.eval_protocol must be a non-empty string")
    return dict(measured)


def _curve_comparison(measured_curve: Any, baseline_curve: Any) -> dict[str, Any]:
    """Report measured vs baseline push-recovery curve beside each other (no invented threshold)."""
    def as_map(curve: Any) -> dict[str, Any]:
        if isinstance(curve, Mapping):
            return {str(k): v for k, v in curve.items()}
        if isinstance(curve, (list, tuple)):
            return {str(i): v for i, v in enumerate(curve)}
        return {"value": curve}

    m = as_map(measured_curve)
    b = as_map(baseline_curve)
    shared = sorted(set(m) & set(b), key=lambda s: (not s.replace(".", "", 1).isdigit(), s))
    rows = []
    for key in shared:
        mv, bv = m[key], b[key]
        delta = None
        if isinstance(mv, (int, float)) and isinstance(bv, (int, float)):
            delta = float(mv) - float(bv)
        rows.append({"key": key, "measured": mv, "baseline": bv, "delta": delta})
    return {
        "measured": m,
        "baseline": b,
        "shared_keys": shared,
        "measured_only": sorted(set(m) - set(b)),
        "baseline_only": sorted(set(b) - set(m)),
        "rows": rows,
    }


def validate_baseline(baseline: Mapping[str, Any] | None) -> dict[str, Any]:
    """Public wrapper around the Phase 0 baseline validation (raises BaselineRequiredError)."""
    return _validate_baseline(baseline)


def verdict(measured: Mapping[str, Any], baseline: Mapping[str, Any], *, spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate the fixed acceptance gate. Raises if the Phase 0 baseline is absent/incomplete.

    Returns a dict with ``pass`` (all criteria), per-criterion ``criteria`` results, and the adversarial
    gate label (always ``NOT RUN``).
    """
    spec = spec or SPEC
    criteria_cfg = spec["criteria"]
    base = _validate_baseline(baseline)
    meas = _validate_measured(measured)

    if meas["eval_protocol"] != base["eval_protocol"]:
        raise BaselineRequiredError(
            f"baseline was not measured on the same eval: measured eval_protocol={meas['eval_protocol']!r}, "
            f"baseline eval_protocol={base['eval_protocol']!r}"
        )

    results: dict[str, Any] = {}

    # (a) no-fall >= 0.95 over >= 4096 env-episodes (random arm motion + commands in capability range)
    a_cfg = criteria_cfg["a_no_fall"]
    no_fall = meas["no_fall"]
    if not isinstance(no_fall, Mapping):
        raise ValueError("measured.no_fall must be a mapping with rate and env_episodes")
    rate = _finite_number(no_fall.get("rate"), "measured.no_fall.rate", non_negative=True)
    episodes = _require_int(no_fall.get("env_episodes"), "measured.no_fall.env_episodes")
    random_arm = bool(no_fall.get("random_arm_motion", True))
    in_range = bool(no_fall.get("commands_in_capability_range", True))
    a_pass = (
        rate >= float(a_cfg["min_rate"])
        and episodes >= int(a_cfg["min_env_episodes"])
        and random_arm
        and in_range
    )
    results["a_no_fall"] = {
        "pass": bool(a_pass),
        "rate": rate,
        "min_rate": float(a_cfg["min_rate"]),
        "env_episodes": episodes,
        "min_env_episodes": int(a_cfg["min_env_episodes"]),
        "random_arm_motion": random_arm,
        "commands_in_capability_range": in_range,
    }

    # (b) velocity tracking error not more than 25% worse than Phase 0 arm-stowed on the SAME eval
    b_cfg = criteria_cfg["b_velocity_tracking"]
    meas_vel = _finite_number(meas["velocity_tracking_error"], "measured.velocity_tracking_error", non_negative=True)
    base_vel = base["velocity_tracking_error"]
    ratio = meas_vel / base_vel
    max_worse = float(b_cfg["max_worse_fraction"])
    b_pass = ratio <= 1.0 + max_worse + 1e-12
    results["b_velocity_tracking"] = {
        "pass": bool(b_pass),
        "measured_error": meas_vel,
        "baseline_error": base_vel,
        "ratio": ratio,
        "worse_fraction": ratio - 1.0,
        "max_worse_fraction": max_worse,
    }

    # (c) push-recovery curve re-run, reported beside Phase 0
    c_cfg = criteria_cfg["c_push_recovery_curve"]
    meas_curve = meas["push_recovery_curve"]
    curve_present = meas_curve is not None and (
        not isinstance(meas_curve, (list, dict, tuple)) or len(meas_curve) > 0
    )
    comparison = _curve_comparison(meas_curve, base["push_recovery_curve"]) if curve_present else None
    results["c_push_recovery_curve"] = {
        "pass": bool(curve_present),
        "mode": c_cfg["mode"],
        "comparison": comparison,
    }

    # (d) arm-stowed v1 under the same random arm motion reported (arm-blind comparison, eval only)
    d_cfg = criteria_cfg["d_arm_stowed_v1_under_random_arm_motion"]
    arm_stowed = meas["arm_stowed_v1"]
    d_present = isinstance(arm_stowed, Mapping) and bool(arm_stowed)
    d_reported = None
    if d_present:
        d_reported = {
            "no_fall_rate": arm_stowed.get("no_fall_rate"),
            "velocity_tracking_error": arm_stowed.get("velocity_tracking_error"),
            "env_episodes": arm_stowed.get("env_episodes"),
            "note": "arm-blind comparison under the same random arm motion; eval only",
        }
        d_pass = True
    else:
        d_pass = False
    results["d_arm_stowed_v1_under_random_arm_motion"] = {
        "pass": bool(d_pass),
        "mode": d_cfg["mode"],
        "reported": d_reported,
    }

    # (e) joint-target interface run with >= 256 env-episodes with arm joint targets commanded directly
    e_cfg = criteria_cfg["e_joint_target_interface"]
    jt = meas["joint_target_interface"]
    if not isinstance(jt, Mapping):
        raise ValueError("measured.joint_target_interface must be a mapping")
    jt_episodes = _require_int(jt.get("env_episodes"), "measured.joint_target_interface.env_episodes")
    direct = bool(jt.get("arm_joint_targets_commanded_directly", False))
    e_pass = jt_episodes >= int(e_cfg["min_env_episodes"]) and direct
    results["e_joint_target_interface"] = {
        "pass": bool(e_pass),
        "env_episodes": jt_episodes,
        "min_env_episodes": int(e_cfg["min_env_episodes"]),
        "arm_joint_targets_commanded_directly": direct,
        "no_fall_rate": jt.get("no_fall_rate"),
        "velocity_tracking_error": jt.get("velocity_tracking_error"),
    }

    overall = all(r["pass"] for r in results.values())
    return {
        "schema": spec.get("schema"),
        "policy_under_test": spec.get("policy_under_test"),
        "pass": bool(overall),
        "criteria": results,
        "baseline_eval_protocol": base["eval_protocol"],
        "adversarial_gate": ADVERSARIAL_GATE_LABEL,
        "status": "EVALUATED_FROM_SUPPLIED_NUMBERS" if overall else "FAILED_GATE",
    }


__all__ = [
    "ADVERSARIAL_GATE_LABEL",
    "SPEC",
    "SPEC_PATH",
    "BaselineRequiredError",
    "load_spec",
    "validate_baseline",
    "verdict",
]
