#!/usr/bin/env python3
"""Box A step 3c: verify the env-port sanity values and compute flat-vs-arm-aware step overhead.

Pure python (stdlib only): reads the JSON reports written by the env track's
``policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py`` (schema
``cerberus.jeplo_lab3_env_smoke/1``; runs in Box A step 3b) and checks the sanity prints required by
``docs/jeplo_lab3_port/env_port_map.md`` / ``env/README_box.md``:

* ``joint_stiffness_max_after_reset == 0`` (gains never written through sim writers);
* 19 JEPLO contact slots + 2 arm-contact slots present;
* ``delta_mass_nonzero`` for non-Play tasks (Play has no mass randomisation event);
* privileged width 69 (arm-aware) / 50 (flat), policy obs 1051 / 845; depth ``(N, 2, 25, 60)``;
* ``arm_occlusion_mask`` true for arm-aware and false for v1 flat.

It also writes the flat-vs-arm-aware step-time overhead JSON consumed by
``scripts/box_a/box_b_projection.py`` (step 7 projection). No simulator/torch import.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

JEPLO_CONTACT_SLOTS = 19
ARM_CONTACT_SLOTS = 2
EXPECTED = {
    "flat": {"policy_obs_dim": 845, "priv_width": 50, "arm_occlusion_mask": False},
    "arm_aware": {"policy_obs_dim": 1051, "priv_width": 69, "arm_occlusion_mask": True},
    "joint_targets": {"policy_obs_dim": 1051, "priv_width": 69, "arm_occlusion_mask": True},
}


def load_report(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"smoke report not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"smoke report {p} is not a JSON object")
    return data


def _mean_step_s(report: Mapping[str, Any]) -> float | None:
    step = report.get("step_time_s")
    if not isinstance(step, Mapping):
        return None
    try:
        mean = float(step.get("mean"))
    except (TypeError, ValueError):
        return None
    return mean if math.isfinite(mean) and mean > 0.0 else None


def check_report(report: Mapping[str, Any], role: str) -> dict[str, Any]:
    """Validate one smoke report for role ``flat`` | ``arm_aware`` | ``joint_targets``."""
    if role not in EXPECTED:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(EXPECTED)}")
    exp = EXPECTED[role]
    sanity = report.get("sanity") if isinstance(report.get("sanity"), Mapping) else {}
    checks = report.get("checks") if isinstance(report.get("checks"), Mapping) else {}
    failures: list[str] = []
    if report.get("ok") is not True:
        failures.append(f"report ok != true (error={report.get('error')!r}, failures={report.get('failures')})")

    def want(name: str, got: Any, expected: Any) -> None:
        if got != expected:
            failures.append(f"{name}={got!r} expected {expected!r}")

    want("sanity.joint_stiffness_max_after_reset", sanity.get("joint_stiffness_max_after_reset"), 0.0)
    want("checks.joint_stiffness_max_zero", checks.get("joint_stiffness_max_zero"), True)
    want("sanity.contact_slots", sanity.get("contact_slots"), JEPLO_CONTACT_SLOTS)
    want("checks.contact_slots_19", checks.get("contact_slots_19"), True)
    want("sanity.arm_contact_slots", sanity.get("arm_contact_slots"), ARM_CONTACT_SLOTS)
    want("checks.arm_contact_slots_2", checks.get("arm_contact_slots_2"), True)
    want("sanity.delta_mass_nonzero", sanity.get("delta_mass_nonzero"), True)
    want("checks.delta_mass_nonzero", checks.get("delta_mass_nonzero"), True)
    want("sanity.priv_width", sanity.get("priv_width"), exp["priv_width"])
    want("sanity.policy_obs_dim", sanity.get("policy_obs_dim"), exp["policy_obs_dim"])
    want("sanity.arm_occlusion_mask", sanity.get("arm_occlusion_mask"), exp["arm_occlusion_mask"])
    want("checks.policy_obs_shape", checks.get("policy_obs_shape"), True)
    want("checks.depth_shape", checks.get("depth_shape"), True)
    want("checks.obs_finite_all_steps", checks.get("obs_finite_all_steps"), True)
    want("checks.obs_shape_all_steps", checks.get("obs_shape_all_steps"), True)

    mean_s = _mean_step_s(report)
    if mean_s is None:
        failures.append("step_time_s.mean missing or non-positive")
    try:
        num_envs = int(report.get("num_envs", 0))
    except (TypeError, ValueError):
        num_envs = 0
    if num_envs <= 0:
        failures.append(f"num_envs invalid: {report.get('num_envs')!r}")
    per_env_step_s = (mean_s / num_envs) if (mean_s is not None and num_envs > 0) else None
    return {
        "role": role,
        "task": report.get("task"),
        "num_envs": num_envs,
        "steps": report.get("steps"),
        "pass": not failures,
        "failures": failures,
        "sanity_print": {
            "joint_stiffness_max_after_reset": sanity.get("joint_stiffness_max_after_reset"),
            "contact_slots": sanity.get("contact_slots"),
            "arm_contact_slots": sanity.get("arm_contact_slots"),
            "delta_mass_absmax": sanity.get("delta_mass_absmax"),
            "delta_mass_nonzero": sanity.get("delta_mass_nonzero"),
            "priv_width": sanity.get("priv_width"),
            "policy_obs_dim": sanity.get("policy_obs_dim"),
            "arm_occlusion_mask": sanity.get("arm_occlusion_mask"),
            "arm_interface": sanity.get("arm_interface"),
        },
        "mean_step_s": mean_s,
        "per_env_step_s": per_env_step_s,
        "env_steps_per_second": (float(num_envs) / mean_s) if (mean_s and num_envs > 0) else None,
    }


def compute_overhead(
    flat: Mapping[str, Any] | None,
    arm_aware: Mapping[str, Any] | None,
    arm_aware_256: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the flat-vs-arm-aware overhead record consumed by box_b_projection.py."""
    flat_mean = _mean_step_s(flat or {})
    arm_mean = _mean_step_s(arm_aware or {})
    flat_envs = int((flat or {}).get("num_envs", 0) or 0)
    arm_envs = int((arm_aware or {}).get("num_envs", 0) or 0)
    ratio = None
    if flat_mean is not None and arm_mean is not None and flat_envs > 0 and arm_envs > 0:
        flat_per_env = flat_mean / flat_envs
        arm_per_env = arm_mean / arm_envs
        if flat_per_env > 0.0 and math.isfinite(arm_per_env / flat_per_env):
            ratio = arm_per_env / flat_per_env
    report: dict[str, Any] = {
        "schema": "cerberus.box_a.env_overhead/1",
        "label": "MEASURED (GPU box smoke step 3b; wall-clock per env step; warm-up excluded)",
        "flat_mean_step_s": flat_mean,
        "flat_num_envs": flat_envs,
        "arm_aware_mean_step_s": arm_mean,
        "arm_aware_num_envs": arm_envs,
        "overhead_ratio": ratio,
        "arm_aware_256_mean_step_s": _mean_step_s(arm_aware_256 or {}),
        "arm_aware_256_env_steps_per_second": (
            (float((arm_aware_256 or {}).get("num_envs", 0)) / _mean_step_s(arm_aware_256 or {}))
            if _mean_step_s(arm_aware_256 or {})
            else None
        ),
        "note": (
            "overhead_ratio = (arm-aware mean step time / num_envs) / (flat mean step time / num_envs); "
            "box_b_projection divides the flat measured throughput by this ratio."
        ),
    }
    return report


def check_all(
    *,
    flat: Mapping[str, Any] | None,
    arm_aware: Mapping[str, Any],
    joint_targets: Mapping[str, Any],
    arm_aware_256: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rows = {
        "arm_aware": check_report(arm_aware, "arm_aware"),
        "joint_targets": check_report(joint_targets, "joint_targets"),
    }
    if flat is not None:
        rows["flat"] = check_report(flat, "flat")
    overhead = compute_overhead(flat, arm_aware, arm_aware_256)
    ok = all(row["pass"] for row in rows.values())
    if flat is not None and overhead["overhead_ratio"] is None:
        ok = False
    if arm_aware_256 is not None and not bool(arm_aware_256.get("ok")):
        ok = False
    return {
        "schema": "cerberus.box_a.env_sanity/1",
        "label": "MEASURED (GPU box smoke checks; fields copied from the env-track smoke JSON)",
        "pass": ok,
        "roles": rows,
        "overhead": overhead,
    }


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--flat", default=None, help="flat v1 smoke JSON (also the step-time baseline)")
    p.add_argument("--arm-aware", required=True, help="ArmAware-v2 16-env smoke JSON")
    p.add_argument("--joint-targets", required=True, help="ArmAware-v2-JointTargets 16-env smoke JSON")
    p.add_argument("--arm-aware-256", default=None, help="ArmAware-v2 256-env smoke JSON")
    p.add_argument("--out", required=True, help="summary JSON path")
    p.add_argument("--overhead-out", default=None, help="overhead JSON path for box_b_projection.py")
    return p


def _load_or_error(path: str | Path) -> dict[str, Any]:
    """Load a smoke report; on a missing/bad file return a failure report instead of raising.

    The failure report flows through :func:`check_report`, so the per-role row is still written to
    the summary JSON with ``pass: false`` and the exact path/error in ``failures``.
    """
    try:
        return load_report(path)
    except (OSError, ValueError) as exc:
        return {
            "schema": "cerberus.jeplo_lab3_env_smoke/1",
            "task": None,
            "num_envs": 0,
            "steps": None,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc} (path={path})",
            "failures": [f"could not load smoke report {path}: {type(exc).__name__}: {exc}"],
            "sanity": {},
            "checks": {},
        }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    flat = _load_or_error(args.flat) if args.flat else None
    arm = _load_or_error(args.arm_aware)
    jt = _load_or_error(args.joint_targets)
    arm256 = _load_or_error(args.arm_aware_256) if args.arm_aware_256 else None
    summary = check_all(flat=flat, arm_aware=arm, joint_targets=jt, arm_aware_256=arm256)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for role, row in summary["roles"].items():
        sp = row["sanity_print"]
        print(
            f"[env-sanity] role={role} task={row['task']} pass={row['pass']} "
            f"joint_stiffness_max={sp['joint_stiffness_max_after_reset']} contact_slots={sp['contact_slots']} "
            f"arm_contact_slots={sp['arm_contact_slots']} delta_mass_absmax={sp['delta_mass_absmax']} "
            f"priv_width={sp['priv_width']} policy_obs_dim={sp['policy_obs_dim']} "
            f"arm_occlusion_mask={sp['arm_occlusion_mask']} mean_step_s={row['mean_step_s']}"
        )
    if args.overhead_out:
        oh = Path(args.overhead_out)
        oh.parent.mkdir(parents=True, exist_ok=True)
        oh.write_text(json.dumps(summary["overhead"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[env-sanity] wrote {oh} overhead_ratio={summary['overhead']['overhead_ratio']}")
    print(f"[env-sanity] wrote {out} pass={summary['pass']}")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
