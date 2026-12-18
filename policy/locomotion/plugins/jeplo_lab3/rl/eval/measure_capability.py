#!/usr/bin/env python3
# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Capability sweep for the JEPLO Lab 3.0 policy (v1 arm-stowed or arm-aware v2 candidate).

CPU-import-safe at module level: torch / gymnasium / isaaclab / policy.locomotion are imported
lazily inside the simulator path (``_run_sweep``), which is **UNTESTED IN SIMULATOR**. Pure
planning, outcome evaluation, capability derivation and YAML writing are CPU-tested.

What it measures: success of the policy under fixed velocity commands sweeping magnitudes per
axis (``vx`` forward/backward, ``vy`` left/right, ``wz`` in-place in both signs, plus ``wz``
while driving at a measured forward speed and a hard-zero stop cell). A cell succeeds when
no-fall rate >= ``--min-no-fall`` and mean base-velocity tracking error <= ``--max-tracking-error``
(one episode per env; same metric as the acceptance eval).

The output YAML has the SAME schema as ``configs/capabilities/*.yaml`` and is validated by the
existing loader ``planning/interfaces/capabilities.py:Capabilities.from_dict`` (and
``policy/locomotion/eval/arm_eval_core.py:load_capability``). ``min_nonzero_speed`` is MEASURED
from the low-magnitude sweep cells; the YAML comment and the optional report JSON state
explicitly whether the old 0.5 m/s per-axis minimum still holds (it is NOT assumed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[6]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_NAME = "go2_arx5_locomotion_v2_candidate"
DEFAULT_TEMPLATE_REL = "configs/capabilities/jeplo_adapted.yaml"
DEFAULT_VX_MAGS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
DEFAULT_VY_MAGS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
DEFAULT_WZ_MAGS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0)
DEFAULT_MIN_NO_FALL = 0.95
DEFAULT_MAX_TRACKING_ERROR = 0.3
DEFAULT_COMMAND_RATE_HZ = 50.0
OLD_MIN_NONZERO_SPEED = 0.5

#: Exact top-level schema of configs/capabilities/*.yaml (validated by Capabilities.from_dict).
CAPABILITY_KEYS = (
    "name",
    "min_nonzero_speed",
    "max_speed",
    "straight_speed_range",
    "tight_speed",
    "yaw_rate_drive_max",
    "yaw_rate_inplace_max",
    "inplace_rotation_allowed",
    "backward_allowed",
    "backward_range",
    "command_rate_hz",
    "response",
)
CAPABILITY_RESPONSE_KEYS = (
    "lag_s",
    "gain_vx",
    "gain_wz",
    "source",
    "turn_drift_rad_per_rad",
    "turn_drift_source",
)
#: Assumed response defaults copied from configs/capabilities/jeplo_adapted.yaml (not measured here).
DEFAULT_RESPONSE = {
    "lag_s": 0.1,
    "gain_vx": 0.9,
    "gain_wz": 0.85,
    "source": "assumed",
    "turn_drift_rad_per_rad": 0.03,
    "turn_drift_source": "assumed",
}


class CapabilityDerivationError(ValueError):
    """Raised when the sweep results cannot support a valid capability config."""


def _load_file_module(relative_path: str, name: str):
    path = _REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_EVAL_MOD = _load_file_module(
    "policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py",
    "_jeplo_measure_eval_helpers",
)


# ---------------------------------------------------------------------------
# Pure sweep planning / evaluation / derivation
# ---------------------------------------------------------------------------
def parse_magnitudes(value: str | Sequence[float], what: str = "magnitudes") -> tuple[float, ...]:
    """Parse a comma string or sequence into sorted unique positive magnitudes."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        try:
            raw = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"{what}: could not parse float list {value!r}") from exc
    else:
        raw = [float(v) for v in value]
    if not raw:
        raise ValueError(f"{what} must not be empty")
    if any((not np.isfinite(v)) or v <= 0.0 for v in raw):
        raise ValueError(f"{what} must contain finite values > 0, got {raw}")
    return tuple(sorted(set(raw)))


def _plan_mags(value: str | Sequence[float], what: str) -> tuple[float, ...]:
    if isinstance(value, str) and not value.strip():
        return ()
    if not isinstance(value, str) and len(value) == 0:
        return ()
    return parse_magnitudes(value, what)


def build_axis_plan(
    vx_mags: Sequence[float] = DEFAULT_VX_MAGS,
    vy_mags: Sequence[float] = DEFAULT_VY_MAGS,
    wz_mags: Sequence[float] = DEFAULT_WZ_MAGS,
    *,
    include_stop: bool = True,
) -> list[dict[str, Any]]:
    """Build per-axis sweep cells (both signs) plus a hard-zero stop cell.

    An empty per-axis grid is allowed and simply contributes no cells for that axis.
    """
    vx = _plan_mags(vx_mags, "vx_mags")
    vy = _plan_mags(vy_mags, "vy_mags")
    wz = _plan_mags(wz_mags, "wz_mags")
    cells: list[dict[str, Any]] = []

    def add(axis: str, direction: str, magnitude: float, command: tuple[float, float, float]):
        cells.append(
            {
                "cell_id": f"{axis}_{direction}_{magnitude:g}",
                "axis": axis,
                "direction": direction,
                "magnitude": float(magnitude),
                "command": [float(v) for v in command],
            }
        )

    for m in vx:
        add("vx", "+", m, (m, 0.0, 0.0))
        add("vx", "-", m, (-m, 0.0, 0.0))
    for m in vy:
        add("vy", "+", m, (0.0, m, 0.0))
        add("vy", "-", m, (0.0, -m, 0.0))
    for m in wz:
        add("wz_inplace", "+", m, (0.0, 0.0, m))
        add("wz_inplace", "-", m, (0.0, 0.0, -m))
    if include_stop:
        add("stop", "zero", 0.0, (0.0, 0.0, 0.0))
    return cells


def build_drive_plan(vx_drive: float, wz_mags: Sequence[float] = DEFAULT_WZ_MAGS) -> list[dict[str, Any]]:
    """Build driving-yaw cells at a fixed forward speed ``vx_drive`` (both yaw signs)."""
    vx_drive = float(vx_drive)
    if not np.isfinite(vx_drive) or vx_drive <= 0.0:
        raise ValueError(f"vx_drive must be finite and > 0, got {vx_drive}")
    wz = _plan_mags(wz_mags, "wz_mags")
    cells = []
    for m in wz:
        for direction, sign in (("+", 1.0), ("-", -1.0)):
            cells.append(
                {
                    "cell_id": f"wz_drive_{direction}_{m:g}",
                    "axis": "wz_drive",
                    "direction": direction,
                    "magnitude": float(m),
                    "command": [vx_drive, 0.0, sign * m],
                }
            )
    return cells


def evaluate_cell(
    cell: Mapping[str, Any],
    *,
    trials: int,
    no_fall_rate: float,
    tracking_error: float,
    min_no_fall: float = DEFAULT_MIN_NO_FALL,
    max_tracking_error: float = DEFAULT_MAX_TRACKING_ERROR,
) -> dict[str, Any]:
    """Attach measured outcome + success flag to a cell definition."""
    if int(trials) < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    n = float(no_fall_rate)
    err = float(tracking_error)
    if not (np.isfinite(n) and 0.0 <= n <= 1.0):
        raise ValueError(f"no_fall_rate must be in [0, 1], got {no_fall_rate}")
    if not (np.isfinite(err) and err >= 0.0):
        raise ValueError(f"tracking_error must be finite and >= 0, got {tracking_error}")
    success = bool(n >= float(min_no_fall) - 1e-12 and err <= float(max_tracking_error) + 1e-12)
    out = dict(cell)
    out.update(
        {
            "trials": int(trials),
            "no_fall_rate": n,
            "tracking_error": err,
            "success": success,
        }
    )
    return out


def _cells_for(results: Sequence[Mapping[str, Any]], axis: str, direction: str) -> list[Mapping[str, Any]]:
    rows = [
        r
        for r in results
        if r.get("axis") == axis and r.get("direction") == direction and float(r.get("magnitude", 0.0)) > 0.0
    ]
    return sorted(rows, key=lambda r: float(r["magnitude"]))


def _success_run(
    results: Sequence[Mapping[str, Any]], axis: str, direction: str
) -> tuple[float, float] | None:
    """Lowest-to-highest contiguous success run (from the first success, until the first failure)."""
    rows = _cells_for(results, axis, direction)
    if not rows:
        return None
    start = None
    last = None
    for row in rows:
        if bool(row.get("success", False)):
            if start is None:
                start = float(row["magnitude"])
            last = float(row["magnitude"])
        elif start is not None:
            break
    if start is None or last is None:
        return None
    return start, last


def _success_run_above(
    results: Sequence[Mapping[str, Any]], axis: str, direction: str, minimum: float
) -> tuple[float, float] | None:
    rows = [
        r for r in _cells_for(results, axis, direction) if float(r["magnitude"]) >= float(minimum) - 1e-12
    ]
    if not rows:
        return None
    start = None
    last = None
    for row in rows:
        if bool(row.get("success", False)):
            if start is None:
                start = float(row["magnitude"])
            last = float(row["magnitude"])
        elif start is not None:
            break
    if start is None or last is None:
        return None
    return start, last


def choose_drive_vx(
    results: Sequence[Mapping[str, Any]],
    *,
    min_nonzero: float | None = None,
    min_no_fall: float = DEFAULT_MIN_NO_FALL,
    max_tracking_error: float = DEFAULT_MAX_TRACKING_ERROR,
) -> float:
    """Pick a measured forward speed for the driving-yaw cells (middle of the successful range)."""
    rows = _cells_for(results, "vx", "+")
    ok = [
        float(r["magnitude"])
        for r in rows
        if bool(
            r.get(
                "success",
                r.get("no_fall_rate", 0.0) >= min_no_fall
                and r.get("tracking_error", float("inf")) <= max_tracking_error,
            )
        )
        and (min_nonzero is None or float(r["magnitude"]) >= float(min_nonzero) - 1e-12)
    ]
    if not ok:
        raise CapabilityDerivationError("no successful forward vx cell to pick a drive speed from")
    return float(0.5 * (min(ok) + max(ok)))


def derive_capability(
    results: Sequence[Mapping[str, Any]],
    *,
    name: str = DEFAULT_NAME,
    command_rate_hz: float = DEFAULT_COMMAND_RATE_HZ,
    response: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive a capability dict (exact ``configs/capabilities`` schema) from measured cells.

    The schema has one ``min_nonzero_speed``; to keep the old per-axis rule honest across axes
    and signs, the derived value is the LARGEST of the measured per-axis first-success magnitudes
    (each axis/sign is filtered to magnitudes >= that value). Runs are contiguous from the first
    success until the first failure, so a noisy isolated high-speed success cannot inflate a max.
    """
    runs: dict[tuple[str, str], tuple[float, float] | None] = {}
    for axis, directions in (
        ("vx", ("+", "-")),
        ("vy", ("+", "-")),
        ("wz_inplace", ("+", "-")),
        ("wz_drive", ("+", "-")),
    ):
        for direction in directions:
            runs[(axis, direction)] = _success_run(results, axis, direction)

    vx_fwd = runs[("vx", "+")]
    if vx_fwd is None:
        raise CapabilityDerivationError(
            "no successful forward vx magnitude in the sweep; cannot derive a valid capability config "
            "(straight_speed_range needs a measured max_vx > 0)"
        )
    candidate_mins = [vx_fwd[0]]
    for run in runs.values():
        if run is not None:
            candidate_mins.append(run[0])
    min_nonzero = max(candidate_mins)
    if min_nonzero <= 0.0:
        raise CapabilityDerivationError("min_nonzero_speed must be > 0")

    def filtered_run(axis: str, direction: str) -> tuple[float, float] | None:
        return _success_run_above(results, axis, direction, min_nonzero)

    vx_fwd_f = filtered_run("vx", "+")
    if vx_fwd_f is None:
        # The chosen minimum may exceed this axis' max; fall back to its own run start/max to stay valid.
        vx_fwd_f = vx_fwd
    max_vx = float(vx_fwd_f[1])
    straight_lo = float(max(min_nonzero, vx_fwd_f[0]))
    straight_lo = min(straight_lo, max_vx)
    if straight_lo < min_nonzero:
        # only possible when vx run falls below the global minimum: clamp min down to this run start
        min_nonzero = float(vx_fwd_f[0])
        straight_lo = float(max(min_nonzero, vx_fwd_f[0]))
    straight_hi = max_vx
    tight_speed = float(straight_lo)

    def signed_min_max(axis: str) -> tuple[float, float, float]:
        pos = filtered_run(axis, "+")
        neg = filtered_run(axis, "-")
        max_pos = float(pos[1]) if pos is not None else 0.0
        max_neg = float(neg[1]) if neg is not None else 0.0
        if max_pos > 0.0 and max_neg > 0.0:
            return min(max_pos, max_neg), max_pos, max_neg
        # one sign absent/failed -> only claim the common symmetric envelope (0 if not both)
        if max_pos > 0.0 and not _cells_for(results, axis, "-"):
            return max_pos, max_pos, 0.0
        if max_neg > 0.0 and not _cells_for(results, axis, "+"):
            return max_neg, max_pos, max_neg
        return 0.0, max_pos, max_neg

    # symmetric lateral / yaw envelopes require BOTH signs to succeed
    max_vy = signed_min_max("vy")[0]
    max_wz_inplace = signed_min_max("wz_inplace")[0]
    max_wz_drive = signed_min_max("wz_drive")[0]

    back_run = filtered_run("vx", "-")
    if back_run is not None:
        backward_allowed = True
        backward_range = [-float(back_run[1]), -float(back_run[0])]
    else:
        backward_allowed = False
        backward_range = [0.0, 0.0]

    max_wz = float(max(max_wz_inplace, max_wz_drive))
    yaw_drive = float(min(max_wz_drive, max_wz))
    yaw_inplace = float(min(max_wz_inplace, max_wz))
    inplace_allowed = bool(yaw_inplace > 0.0)

    response_out = dict(DEFAULT_RESPONSE)
    if response is not None:
        unknown = sorted(set(response) - set(CAPABILITY_RESPONSE_KEYS))
        if unknown:
            raise ValueError(f"response has unknown keys {unknown}")
        response_out.update({k: response[k] for k in response})

    capability = {
        "name": str(name),
        "min_nonzero_speed": float(min_nonzero),
        "max_speed": {"vx": float(max_vx), "vy": float(max_vy), "wz": max_wz},
        "straight_speed_range": [float(straight_lo), float(straight_hi)],
        "tight_speed": float(tight_speed),
        "yaw_rate_drive_max": yaw_drive,
        "yaw_rate_inplace_max": yaw_inplace,
        "inplace_rotation_allowed": inplace_allowed,
        "backward_allowed": backward_allowed,
        "backward_range": [float(backward_range[0]), float(backward_range[1])],
        "command_rate_hz": float(command_rate_hz),
        "response": response_out,
    }
    return capability


def _validate_derived(capability: Mapping[str, Any]) -> None:
    """Local mirror of the existing loader constraints (also importable loader checked in tests)."""
    if tuple(capability.keys()) != CAPABILITY_KEYS:
        raise CapabilityDerivationError(f"capability keys {tuple(capability.keys())} != {CAPABILITY_KEYS}")
    if tuple(capability["response"].keys()) != CAPABILITY_RESPONSE_KEYS:
        raise CapabilityDerivationError("response keys do not match the capability schema")
    m = float(capability["min_nonzero_speed"])
    if m < 0:
        raise CapabilityDerivationError("min_nonzero_speed must be >= 0")
    vx = float(capability["max_speed"]["vx"])
    vy = float(capability["max_speed"]["vy"])
    wz = float(capability["max_speed"]["wz"])
    if min(vx, vy, wz) < 0:
        raise CapabilityDerivationError("max_speed values must be >= 0")
    lo, hi = (float(v) for v in capability["straight_speed_range"])
    if not (m <= lo <= hi <= vx):
        raise CapabilityDerivationError(
            f"straight_speed_range [{lo}, {hi}] must lie in [min_nonzero_speed={m}, max_vx={vx}]"
        )
    tight = float(capability["tight_speed"])
    if not (m <= tight <= hi):
        raise CapabilityDerivationError("tight_speed must lie in [min_nonzero_speed, straight_speed_range[1]]")
    if float(capability["yaw_rate_drive_max"]) > wz or float(capability["yaw_rate_inplace_max"]) > wz:
        raise CapabilityDerivationError("yaw-rate limits exceed max_speed.wz")
    if bool(capability["backward_allowed"]):
        b_lo, b_hi = (float(v) for v in capability["backward_range"])
        if not (b_lo <= b_hi < 0 and -b_hi >= m):
            raise CapabilityDerivationError(
                f"backward_range [{b_lo}, {b_hi}] must be negative with |speed| >= min_nonzero_speed"
            )
    if float(capability["command_rate_hz"]) <= 0:
        raise CapabilityDerivationError("command_rate_hz must be positive")
    if capability["response"]["source"] not in ("measured", "assumed"):
        raise CapabilityDerivationError("response.source must be measured/assumed")
    if capability["response"]["turn_drift_source"] not in ("measured", "assumed"):
        raise CapabilityDerivationError("response.turn_drift_source must be measured/assumed")


def summarize_measurement(
    results: Sequence[Mapping[str, Any]],
    capability: Mapping[str, Any],
    *,
    old_min_nonzero_speed: float = OLD_MIN_NONZERO_SPEED,
) -> dict[str, Any]:
    """Per-axis measured range/min summary and whether the old 0.5 m/s minimum still holds."""
    per_axis: dict[str, Any] = {}
    for axis in ("vx", "vy", "wz_inplace", "wz_drive"):
        for direction in ("+", "-"):
            run = _success_run(results, axis, direction)
            per_axis[f"{axis}_{direction}"] = (
                None if run is None else {"min_success_magnitude": run[0], "max_success_magnitude": run[1]}
            )
    stop_rows = [r for r in results if r.get("axis") == "stop"]
    measured_min = float(capability["min_nonzero_speed"])
    matches = abs(measured_min - float(old_min_nonzero_speed)) <= 1e-9
    still_holds = bool(measured_min >= float(old_min_nonzero_speed))
    # The old rule "a nonzero per-axis speed must be >= 0.5" is replaced by the measured minimum
    # when measured_min < 0.5; it still holds when the measured minimum is >= 0.5.
    if still_holds:
        reason = (
            f"low-speed cells below {old_min_nonzero_speed} m/s did not pass the success gate, so "
            f"nonzero commands still need >= {measured_min:g} m/s (>= {old_min_nonzero_speed})"
        )
    else:
        reason = (
            f"commands below {old_min_nonzero_speed} m/s passed the success gate down to "
            f"{measured_min:g} m/s; the old 0.5 m/s per-axis minimum does NOT still hold"
        )
    return {
        "name": capability["name"],
        "min_nonzero_speed": measured_min,
        "old_min_nonzero_speed": float(old_min_nonzero_speed),
        "old_0p5_min_still_holds": still_holds,
        "matches_0p5_exactly": matches,
        "summary": reason,
        "per_axis_success_ranges": per_axis,
        "stop_cell": dict(stop_rows[0]) if stop_rows else None,
        "max_speed": dict(capability["max_speed"]),
        "backward_allowed": bool(capability["backward_allowed"]),
        "backward_range": list(capability["backward_range"]),
        "inplace_rotation_allowed": bool(capability["inplace_rotation_allowed"]),
    }


def _fmt_num(value: float) -> str:
    v = float(value)
    if v.is_integer():
        return f"{v:.1f}"
    return f"{v:.6g}"


def format_capability_yaml(capability: Mapping[str, Any], *, comments: Sequence[str] = ()) -> str:
    """Render the capability dict in the same field order/format as configs/capabilities/*.yaml."""
    _validate_derived(capability)
    lines: list[str] = []
    for comment in comments:
        text = str(comment)
        for raw_line in text.splitlines() or [""]:
            lines.append(f"# {raw_line}".rstrip())
    cap = capability
    ms = cap["max_speed"]
    sr = cap["straight_speed_range"]
    br = cap["backward_range"]
    resp = cap["response"]
    lines.extend(
        [
            f"name: {cap['name']}",
            f"min_nonzero_speed: {_fmt_num(cap['min_nonzero_speed'])}",
            f"max_speed: {{vx: {_fmt_num(ms['vx'])}, vy: {_fmt_num(ms['vy'])}, wz: {_fmt_num(ms['wz'])}}}",
            f"straight_speed_range: [{_fmt_num(sr[0])}, {_fmt_num(sr[1])}]",
            f"tight_speed: {_fmt_num(cap['tight_speed'])}",
            f"yaw_rate_drive_max: {_fmt_num(cap['yaw_rate_drive_max'])}",
            f"yaw_rate_inplace_max: {_fmt_num(cap['yaw_rate_inplace_max'])}",
            f"inplace_rotation_allowed: {'true' if cap['inplace_rotation_allowed'] else 'false'}",
            f"backward_allowed: {'true' if cap['backward_allowed'] else 'false'}",
            f"backward_range: [{_fmt_num(br[0])}, {_fmt_num(br[1])}]",
            f"command_rate_hz: {_fmt_num(cap['command_rate_hz'])}",
            "response:",
            f"  lag_s: {_fmt_num(resp['lag_s'])}",
            f"  gain_vx: {_fmt_num(resp['gain_vx'])}",
            f"  gain_wz: {_fmt_num(resp['gain_wz'])}",
            f"  source: {resp['source']}",
            f"  turn_drift_rad_per_rad: {_fmt_num(resp['turn_drift_rad_per_rad'])}",
            f"  turn_drift_source: {resp['turn_drift_source']}",
        ]
    )
    text = "\n".join(lines) + "\n"
    parsed = yaml.safe_load(text)
    if parsed != dict(cap):
        raise CapabilityDerivationError("formatted YAML did not round-trip to the capability dict")
    return text


def write_capability_yaml(
    path: str | Path, capability: Mapping[str, Any], *, comments: Sequence[str] = ()
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_capability_yaml(capability, comments=comments), encoding="utf-8")
    return out_path


def default_comments(
    capability: Mapping[str, Any], summary: Mapping[str, Any], *, task_id: str, checkpoint: str, trials: int
) -> list[str]:
    return [
        "Measured capability envelope for the new policy (JEPLO Lab 3.0 port capability sweep).",
        f"policy: {capability['name']} | checkpoint: {checkpoint} | task: {task_id} | trials_per_cell: {trials}",
        (
            f"min_nonzero_speed measured = {summary['min_nonzero_speed']:g} m/s; "
            f"0.5 m/s per-axis minimum still holds: {'YES' if summary['old_0p5_min_still_holds'] else 'NO'}"
        ),
        summary["summary"],
        "Sweep success gate: no-fall rate >= min_no_fall and velocity tracking error <= max_tracking_error.",
        (
            "Response block values are assumed defaults copied from configs/capabilities/jeplo_adapted.yaml "
            "(response lag/gain/turn drift not measured by this axis-magnitude sweep)."
        ),
    ]


# ---------------------------------------------------------------------------
# CLI / simulator path
# ---------------------------------------------------------------------------
def build_parser(add_sim_args: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(conflict_handler="resolve",
        description=(
            "Measure a capability YAML (configs/capabilities schema) for the JEPLO Lab 3.0 policy by "
            "sweeping command magnitudes per axis. Simulator path UNTESTED IN SIMULATOR."
        )
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument(
        "--arm-stowed",
        action="store_true",
        default=False,
        help="Measure the flat arm-stowed v1 navigation policy instead of arm-aware v2.",
    )
    parser.add_argument("--name", type=str, default=DEFAULT_NAME)
    parser.add_argument(
        "--template",
        type=str,
        default=str(_REPO_ROOT / DEFAULT_TEMPLATE_REL),
        help="Existing capability YAML used only for response/rate defaults (schema reference).",
    )
    parser.add_argument("--vx-mags", type=str, default=",".join(str(v) for v in DEFAULT_VX_MAGS))
    parser.add_argument("--vy-mags", type=str, default=",".join(str(v) for v in DEFAULT_VY_MAGS))
    parser.add_argument("--wz-mags", type=str, default=",".join(str(v) for v in DEFAULT_WZ_MAGS))
    parser.add_argument("--trials-per-cell", type=int, default=32)
    parser.add_argument("--min-no-fall", type=float, default=DEFAULT_MIN_NO_FALL)
    parser.add_argument("--max-tracking-error", type=float, default=DEFAULT_MAX_TRACKING_ERROR)
    parser.add_argument("--drive-vx", type=float, default=None, help="Override forward speed for driving-yaw cells.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, required=True, help="Capability YAML output path.")
    parser.add_argument("--report-json", type=str, default=None, help="Optional full sweep report JSON path.")
    parser.add_argument("--device", type=str, default=None)
    if add_sim_args:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(parser)
        parser.set_defaults(enable_cameras=True)
    return parser


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Pure CLI validation (no simulator imports)."""
    if int(args.trials_per_cell) < 1:
        raise ValueError("--trials-per-cell must be >= 1")
    if not (0.0 <= float(args.min_no_fall) <= 1.0):
        raise ValueError("--min-no-fall must be in [0, 1]")
    if not np.isfinite(float(args.max_tracking_error)) or float(args.max_tracking_error) < 0.0:
        raise ValueError("--max-tracking-error must be finite and >= 0")
    vx = parse_magnitudes(args.vx_mags, "vx_mags")
    vy = parse_magnitudes(args.vy_mags, "vy_mags")
    wz = parse_magnitudes(args.wz_mags, "wz_mags")
    template_path = Path(args.template)
    if not template_path.is_file():
        raise FileNotFoundError(f"capability template not found: {template_path}")
    template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    if not isinstance(template, dict):
        raise ValueError(f"template {template_path} is not a mapping")
    response = {k: template.get("response", {}).get(k, DEFAULT_RESPONSE[k]) for k in CAPABILITY_RESPONSE_KEYS}
    response["source"] = "assumed"
    response["turn_drift_source"] = "assumed"
    task_id = args.task or (
        _EVAL_MOD.PLAY_TASK_ID_V1 if args.arm_stowed else _EVAL_MOD.PLAY_TASK_ID_ARM_AWARE_V2
    )
    return {
        "vx_mags": vx,
        "vy_mags": vy,
        "wz_mags": wz,
        "response": response,
        "command_rate_hz": float(template.get("command_rate_hz", DEFAULT_COMMAND_RATE_HZ)),
        "task_id": task_id,
    }


def _run_one_cell(
    *,
    env,
    raw_env,
    layout,
    inference,
    env_cfg,
    commands_np: np.ndarray,
    prev_obs,
    max_steps: int,
):
    import torch

    from common.cerberus_compat.isaac_data import as_tensor

    tracker = _EVAL_MOD.EpisodeTracker(int(commands_np.shape[0]))
    commands = torch.as_tensor(commands_np, device=getattr(raw_env, "device", "cpu"), dtype=torch.float32)
    _EVAL_MOD._apply_fixed_commands(raw_env, commands)
    obs = prev_obs
    # reset between cells: use the wrapper's reset if it returns observations
    reset_fn = getattr(env, "reset", None)
    if callable(reset_fn):
        try:
            result = reset_fn()
            if result is not None and not isinstance(result, tuple):
                obs = result
            elif isinstance(result, tuple) and result:
                obs = result[0]
            else:
                obs = env.get_observations()
        except Exception:  # noqa: BLE001 - best-effort reset; sim path UNTESTED IN SIMULATOR
            obs = env.get_observations()
    obs = _EVAL_MOD._patch_obs_commands(obs, commands, layout, getattr(raw_env, "device", "cpu"))
    robot = raw_env.scene["robot"] if hasattr(raw_env, "scene") else raw_env._robot
    steps_run = 0
    with torch.inference_mode():
        for _step in range(max_steps):
            _EVAL_MOD._apply_fixed_commands(raw_env, commands)
            actions = inference(obs)
            next_obs, _rew, dones, extras = env.step(actions)
            steps_run += 1
            actual_xy = as_tensor(robot.data.root_lin_vel_b)[:, :2].to(torch.float32)
            err = torch.linalg.norm(commands[:, :2] - actual_xy, dim=1)
            timeouts = extras.get("time_outs") if isinstance(extras, Mapping) else None
            tracker.update(dones, timeouts, err.cpu().numpy())
            obs = next_obs
            inference.reset_dones(dones)
            if tracker.all_finished:
                break
    metrics = tracker.finalize()
    return metrics, steps_run


def _run_sweep(args: argparse.Namespace, pre: dict[str, Any]) -> int:
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.locomotion.jeplo_layout.layout_spec import (
        arm_aware_layout,
        jeplo_v1_layout,
    )
    from policy.locomotion.plugins.jeplo_lab3.env import register as jeplo_env_register

    if hasattr(jeplo_env_register, "register_all"):
        jeplo_env_register.register_all()
    task_id = pre["task_id"]
    try:
        gym.spec(task_id)
    except Exception as exc:
        raise RuntimeError(
            f"Gym task id {task_id!r} is not registered; JEPLO ids: "
            f"{getattr(jeplo_env_register, 'TASK_IDS', ())}"
        ) from exc

    env_cfg = load_env_cfg(task_id)
    num_envs = int(args.trials_per_cell)
    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = num_envs
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = num_envs
    env_cfg.seed = int(args.seed)
    if args.device is not None:
        env_cfg.sim.device = args.device
    layout = jeplo_v1_layout() if args.arm_stowed else arm_aware_layout()
    cfg = _EVAL_MOD._CONFIG.load_config()
    cfg["observation"]["arm_aware"] = bool(not args.arm_stowed)
    device = str(args.device or getattr(env_cfg.sim, "device", "cuda:0"))
    if "cuda" in device and not torch.cuda.is_available():
        print(f"[WARNING] requested device {device} but CUDA is unavailable; using cpu")
        device = "cpu"

    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    obs = env.get_observations()
    policy, estimator, update_interval = _EVAL_MOD._load_jepo_policy(args.checkpoint, layout, cfg, device)
    inference = _EVAL_MOD._JepoInferencePolicy(policy, estimator, update_interval, device)

    max_steps = int(getattr(raw_env, "max_episode_length", 0) or 0)
    if max_steps <= 0:
        episode_length_s = float(getattr(env_cfg, "episode_length_s", 25.0))
        dt = float(getattr(env_cfg.sim, "dt", 0.005)) * int(getattr(env_cfg, "decimation", 4))
        max_steps = max(1, round(episode_length_s / dt))

    axis_plan = build_axis_plan(pre["vx_mags"], pre["vy_mags"], pre["wz_mags"], include_stop=True)
    results: list[dict[str, Any]] = []
    for cell in axis_plan:
        cmd_np = np.tile(np.asarray(cell["command"], dtype=np.float64), (num_envs, 1))
        metrics, steps_run = _run_one_cell(
            env=env,
            raw_env=raw_env,
            layout=layout,
            inference=inference,
            env_cfg=env_cfg,
            commands_np=cmd_np,
            prev_obs=obs,
            max_steps=max_steps,
        )
        obs = env.get_observations()
        results.append(
            evaluate_cell(
                cell,
                trials=num_envs,
                no_fall_rate=metrics["no_fall_rate"],
                tracking_error=metrics["velocity_tracking_error"],
                min_no_fall=float(args.min_no_fall),
                max_tracking_error=float(args.max_tracking_error),
            )
        )
        print(
            f"[capability] {cell['cell_id']}: no_fall={metrics['no_fall_rate']:.3f} "
            f"err={metrics['velocity_tracking_error']:.4f} steps={steps_run} "
            f"success={results[-1]['success']}"
        )

    drive_vx = (
        float(args.drive_vx)
        if args.drive_vx is not None
        else choose_drive_vx(
            results,
            min_no_fall=float(args.min_no_fall),
            max_tracking_error=float(args.max_tracking_error),
        )
    )
    drive_plan = build_drive_plan(drive_vx, pre["wz_mags"])
    for cell in drive_plan:
        cmd_np = np.tile(np.asarray(cell["command"], dtype=np.float64), (num_envs, 1))
        metrics, steps_run = _run_one_cell(
            env=env,
            raw_env=raw_env,
            layout=layout,
            inference=inference,
            env_cfg=env_cfg,
            commands_np=cmd_np,
            prev_obs=obs,
            max_steps=max_steps,
        )
        obs = env.get_observations()
        results.append(
            evaluate_cell(
                cell,
                trials=num_envs,
                no_fall_rate=metrics["no_fall_rate"],
                tracking_error=metrics["velocity_tracking_error"],
                min_no_fall=float(args.min_no_fall),
                max_tracking_error=float(args.max_tracking_error),
            )
        )
        print(
            f"[capability] {cell['cell_id']} (drive_vx={drive_vx:g}): no_fall={metrics['no_fall_rate']:.3f} "
            f"err={metrics['velocity_tracking_error']:.4f} success={results[-1]['success']}"
        )

    capability = derive_capability(
        results,
        name=args.name,
        command_rate_hz=pre["command_rate_hz"],
        response=pre["response"],
    )
    _validate_derived(capability)
    summary = summarize_measurement(results, capability)
    comments = default_comments(
        capability, summary, task_id=task_id, checkpoint=args.checkpoint, trials=num_envs
    )
    out_path = write_capability_yaml(args.output, capability, comments=comments)
    report = {
        "schema": "cerberus.jeplo_lab3_capability_sweep/1",
        "label": "MEASURED",
        "task": task_id,
        "checkpoint": args.checkpoint,
        "trials_per_cell": num_envs,
        "min_no_fall": float(args.min_no_fall),
        "max_tracking_error": float(args.max_tracking_error),
        "drive_vx": drive_vx,
        "capability": capability,
        "summary": summary,
        "cells": results,
    }
    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[capability] wrote {out_path}: min_nonzero_speed={summary['min_nonzero_speed']:g} "
        f"max_speed={capability['max_speed']} old_0.5_min_still_holds={summary['old_0p5_min_still_holds']}"
    )
    env.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(add_sim_args=True)
    args = parser.parse_args(argv)
    args.enable_cameras = True
    try:
        pre = preflight(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"[capability] refusing: {exc}", file=sys.stderr)
        return 2
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        return _run_sweep(args, pre)
    except CapabilityDerivationError as exc:
        print(f"[capability] could not derive a valid capability config: {exc}", file=sys.stderr)
        return 3
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        return 1
    finally:
        sys.stdout.flush()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
