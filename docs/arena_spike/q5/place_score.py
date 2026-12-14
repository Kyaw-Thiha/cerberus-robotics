#!/usr/bin/env python3
"""Strict pick/place scoring for a record trace.jsonl plus report.json (pure stdlib, CPU only).

The old score for a place attempt was "cube z dropped less than 1 cm during descend_place", which is
an artefact of the cube riding down with the closed gripper (PLACE_STEP0.md). This scorer asks whether
the cube was actually held between the pads (distance to TCP <= 2 cm, finger width within 3 mm of the
width at the start of lift and not closed-empty) at the LAST row of lift, above_place and
descend_place, plus whether the place waypoint was reached, the final xy error, the first slip step,
the normal force at slip, and whether the cube ended up on the plate after release.

Older Q5 traces lack cube_to_tcp_m / cube_pos_w / place_xy_err_m / cube_in_eef_m. For those the
scorer falls back to pick_z/eef_z/pick_xy as documented and sets ``proxy: true`` in its output.
``drop_m`` is deliberately never used.

CLI:
  place_score.py score TRACE REPORT [--arm ARM] [--param PARAM] [--json-out P] [--jsonl-out P]
  place_score.py aggregate RESULTS.jsonl [RESULTS.jsonl ...] [--json-out P] [--markdown-out P]
  place_score.py summary SCORE.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HELD_DIST_TOL_M = 0.02
HELD_WIDTH_TOL_M = 0.003
MIN_HELD_WIDTH_M = 0.01  # closed-empty pads are ~0 m; a held ~0.05 m cube gives ~0.052 m finger_m sum
SLIP_GROWTH_M = 0.01
SLIP_WINDOW_ROWS = 5
PLACE_XY_TOL_M = 0.03
PLACE_Z_TOL_M = 0.015
OLD_HELD_RISE_M = 0.08

PHASES_AFTER_CLOSE = ("lift", "above_place", "descend_place", "open", "retreat", "done")
PLACE_ADVANCED_PHASES = ("open", "retreat", "done")
PLACE_TARGET_PHASES = ("descend_place", "open", "retreat", "above_place")


def trace_rows(path: str | Path) -> list[dict]:
    """Read a trace.jsonl; malformed/blank lines are skipped rather than fatal."""
    rows: list[dict] = []
    p = Path(path)
    if not p.is_file():
        return rows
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


def read_report(path: str | Path | None) -> dict:
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        return {"report_error": "missing"}
    try:
        doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001 - a truncated report is still a result
        return {"report_error": f"{type(exc).__name__}: {exc}"}
    return doc if isinstance(doc, dict) else {}


def _finite(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _vec3(value) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    out = [_finite(value[0]), _finite(value[1]), _finite(value[2])]
    if any(v is None for v in out):
        return None
    return [float(v) for v in out]  # type: ignore[arg-type]


def finger_width_sum(row: dict) -> float | None:
    """Sum of ``finger_m`` (metres); a scalar or a one/two-element list both work."""
    fm = row.get("finger_m")
    if isinstance(fm, (list, tuple)):
        vals = [_finite(v) for v in fm]
        clean = [v for v in vals if v is not None]
        return sum(clean) if clean else None
    return _finite(fm)


def cube_to_tcp(row: dict) -> tuple[float | None, bool]:
    """(distance, used_proxy): exact cube_to_tcp_m, else |pick_z - eef_z| from older traces."""
    exact = _finite(row.get("cube_to_tcp_m"))
    if exact is not None:
        return exact, False
    cz = _finite(row.get("pick_z"))
    ez = _finite(row.get("eef_z"))
    if cz is not None and ez is not None:
        return abs(cz - ez), True
    return None, False


def _phase_rows(rows: list[dict], phase: str) -> list[dict]:
    return [r for r in rows if str(r.get("phase") or "") == phase]


def _width_at_lift_start(rows: list[dict]) -> tuple[float | None, int | None]:
    lift = _phase_rows(rows, "lift")
    if not lift:
        return None, None
    step = lift[0].get("step")
    return finger_width_sum(lift[0]), int(step) if step is not None else None


def held_at_phase_end(rows: list[dict], phase: str, width_ref: float | None) -> tuple[bool | None, dict]:
    """HELD check at the last row of ``phase`` (None when the phase is absent)."""
    sub = _phase_rows(rows, phase)
    if not sub:
        return None, {"rows": 0}
    last = sub[-1]
    dist, prox = cube_to_tcp(last)
    width = finger_width_sum(last)
    dist_ok = dist is not None and dist <= HELD_DIST_TOL_M
    width_ok = (
        width is not None
        and width_ref is not None
        and abs(width - width_ref) <= HELD_WIDTH_TOL_M
    )
    width_present = (
        width is not None
        and width_ref is not None
        and width >= MIN_HELD_WIDTH_M
        and width_ref >= MIN_HELD_WIDTH_M
    )
    held = bool(dist_ok and width_ok and width_present)
    detail = {
        "step": last.get("step"),
        "cube_to_tcp_m": round(dist, 6) if dist is not None else None,
        "cube_to_tcp_proxy": prox,
        "finger_width_m": round(width, 6) if width is not None else None,
        "finger_width_start_lift_m": round(width_ref, 6) if width_ref is not None else None,
        "width_delta_m": round(abs(width - width_ref), 6)
        if width is not None and width_ref is not None else None,
        "dist_ok": bool(dist_ok),
        "width_ok": bool(width_ok),
        "width_present": bool(width_present),
    }
    return held, detail


def reached_place_waypoint(rows: list[dict]) -> bool:
    """True when a phase after descend_place (open/retreat/done) appears after descend_place."""
    saw_descend = False
    for row in rows:
        phase = str(row.get("phase") or "")
        if phase == "descend_place":
            saw_descend = True
        elif saw_descend and phase in PLACE_ADVANCED_PHASES:
            return True
    return False


def place_xy_error(rows: list[dict]) -> tuple[float | None, str | None, bool]:
    """(m, source, proxy): last non-null place_xy_err_m, else |pick_xy - target_pose xy|."""
    for row in reversed(rows):
        val = _finite(row.get("place_xy_err_m"))
        if val is not None:
            return val, "place_xy_err_m", False
    for row in reversed(rows):
        raw_xy = row.get("pick_xy")
        target = _vec3(row.get("target_pose"))
        if isinstance(raw_xy, (list, tuple)) and len(raw_xy) >= 2 and target is not None:
            x, y = _finite(raw_xy[0]), _finite(raw_xy[1])
            if x is not None and y is not None:
                return math.hypot(x - target[0], y - target[1]), "pick_xy_vs_target_pose", True
    return None, None, False


def _slip_direction(prev_row: dict | None, cur_row: dict) -> tuple[list[float] | None, list[float] | None]:
    cur = _vec3(cur_row.get("cube_in_eef_m"))
    if cur is None:
        return None, None
    if prev_row is None:
        return None, cur
    prev = _vec3(prev_row.get("cube_in_eef_m"))
    if prev is None:
        return None, cur
    delta = [cur[i] - prev[i] for i in range(3)]
    norm = math.sqrt(sum(v * v for v in delta))
    unit = [v / norm for v in delta] if norm > 1e-12 else [0.0, 0.0, 0.0]
    return [round(v, 6) for v in delta], [round(v, 6) for v in unit]


def find_slip(rows: list[dict], width_ref: float | None = None) -> dict:
    """First row after close where cube_to_tcp_m grows > 1 cm over a 5-row window."""
    close_idx = [i for i, r in enumerate(rows) if str(r.get("phase") or "") == "close"]
    if close_idx:
        start = close_idx[-1] + 1
    else:
        start = next(
            (i for i, r in enumerate(rows) if str(r.get("phase") or "") in PHASES_AFTER_CLOSE),
            None,
        )
    out = {
        "slip_step": None,
        "slip_row_index": None,
        "slip_growth_m": None,
        "slip_direction_eef_m": None,
        "slip_direction_eef_unit": None,
        "slip_cube_in_eef_m": None,
        "slip_proxy": False,
    }
    if start is None:
        return out
    dists: list[float | None] = []
    proxy_used = False
    for row in rows:
        dist, prox = cube_to_tcp(row)
        dists.append(dist)
        proxy_used = proxy_used or prox
    for i in range(start + SLIP_WINDOW_ROWS, len(rows)):
        prev_d = dists[i - SLIP_WINDOW_ROWS]
        cur_d = dists[i]
        if prev_d is None or cur_d is None:
            continue
        growth = cur_d - prev_d
        if growth > SLIP_GROWTH_M:
            direction, cube_vec = _slip_direction(rows[i - SLIP_WINDOW_ROWS], rows[i])
            step = rows[i].get("step")
            out.update(
                {
                    "slip_step": int(step) if step is not None else int(i) + 1,
                    "slip_row_index": i,
                    "slip_growth_m": round(growth, 6),
                    "slip_direction_eef_m": direction,
                    "slip_direction_eef_unit": None,
                    "slip_cube_in_eef_m": cube_vec,
                    "slip_proxy": bool(proxy_used),
                }
            )
            if direction is not None:
                norm = math.sqrt(sum(v * v for v in direction))
                out["slip_direction_eef_unit"] = (
                    [round(v / norm, 6) for v in direction] if norm > 1e-12 else [0.0, 0.0, 0.0]
                )
            return out
    return out


def normal_force_at_row(row: dict | None) -> tuple[float | None, str | None, list[float] | None]:
    """(total N, source, per-pad values): contact_normal_force_n when available, else finger effort."""
    if row is None:
        return None, None, None
    status = row.get("contact_status")
    status_ok = status is None or str(status).lower() == "ok"
    raw = row.get("contact_normal_force_n")
    if status_ok and raw is not None and not isinstance(raw, str):
        if isinstance(raw, (list, tuple)):
            vals = [_finite(v) for v in raw]
            clean = [float(v) for v in vals if v is not None]
            if clean:
                return float(sum(clean)), "contact_normal_force_n", clean
        else:
            val = _finite(raw)
            if val is not None:
                return float(val), "contact_normal_force_n", [float(val)]
    effort = row.get("finger_applied_effort_nm")
    if isinstance(effort, (list, tuple)):
        vals = [_finite(v) for v in effort]
        clean = [abs(float(v)) for v in vals if v is not None]
        if clean:
            return float(sum(clean)), "finger_effort", clean
    else:
        val = _finite(effort)
        if val is not None:
            return abs(val), "finger_effort", [abs(val)]
    return None, None, None


def _report_attempts(report: dict) -> dict[int, dict]:
    out: dict[int, dict] = {}
    attempts = (report.get("progress") or {}).get("attempts") or []
    if isinstance(attempts, list):
        for i, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                continue
            try:
                out[int(attempt.get("index", i))] = attempt
            except (TypeError, ValueError):
                continue
    return out


def _final_cube_pos(rows: list[dict]) -> tuple[list[float] | None, str | None, bool]:
    for row in reversed(rows):
        pos = _vec3(row.get("cube_pos_w"))
        if pos is not None:
            return pos, "cube_pos_w", False
    for row in reversed(rows):
        xy = row.get("pick_xy")
        z = _finite(row.get("pick_z"))
        if isinstance(xy, (list, tuple)) and len(xy) >= 2 and z is not None:
            x, y = _finite(xy[0]), _finite(xy[1])
            if x is not None and y is not None:
                return [x, y, z], "pick_xy/pick_z", True
    return None, None, False


def _place_target(rows: list[dict], attempt_report: dict, report: dict) -> tuple[list[float] | None, str | None, bool]:
    ordered_phases = ("descend_place",) + tuple(p for p in PLACE_TARGET_PHASES if p != "descend_place")
    for phase in ordered_phases:
        for row in reversed(rows):
            if str(row.get("phase") or "") != phase:
                continue
            target = _vec3(row.get("target_pose"))
            if target is not None:
                return target, f"trace.target_pose[{phase}]", False
    plate = _vec3(attempt_report.get("plate"))
    if plate is not None:
        z = plate[2]
        opts = ((report.get("plan") or {}).get("environment") or {}).get("options") or {}
        th = _finite(opts.get("plate_thickness_m"))
        h = _finite(opts.get("object_height_m"))
        if th is not None and h is not None:
            z = plate[2] + th / 2.0 + h / 2.0
        return [plate[0], plate[1], z], "report.plate", True
    return None, None, False


def score_attempt(
    rows: list[dict],
    *,
    attempt: int,
    report: dict | None = None,
    report_attempt: dict | None = None,
) -> dict:
    """Score one attempt's trace rows. All distances are metres and forces are newtons."""
    report = report or {}
    report_attempt = report_attempt or {}
    proxy_fields: list[str] = []

    width_ref, lift_start_step = _width_at_lift_start(rows)
    held_lift, lift_detail = held_at_phase_end(rows, "lift", width_ref)
    held_transport, transport_detail = held_at_phase_end(rows, "above_place", width_ref)
    held_descent, descent_detail = held_at_phase_end(rows, "descend_place", width_ref)
    if lift_detail.get("cube_to_tcp_proxy") or transport_detail.get("cube_to_tcp_proxy") \
            or descent_detail.get("cube_to_tcp_proxy"):
        proxy_fields.append("cube_to_tcp_m<-abs(pick_z-eef_z)")

    reached = reached_place_waypoint(rows)
    place_err, place_err_source, place_err_proxy = place_xy_error(rows)
    if place_err_proxy:
        proxy_fields.append("place_xy_err_m<-pick_xy_vs_target_pose")

    slip = find_slip(rows, width_ref)
    slip_row = rows[int(slip["slip_row_index"])] if slip.get("slip_row_index") is not None else None
    slip_force, slip_force_source, slip_force_per_pad = normal_force_at_row(slip_row)
    if slip.get("slip_proxy"):
        proxy_fields.append("cube_to_tcp_m<-abs(pick_z-eef_z)")

    # Old acceptance reading, kept only for the strict-vs-old side-by-side comparison.
    lift_rows = _phase_rows(rows, "lift")
    close_rows = _phase_rows(rows, "close")
    old_rise = None
    old_held = None
    if lift_rows and close_rows:
        z0 = _finite(close_rows[-1].get("pick_z"))
        z1 = _finite(lift_rows[-1].get("pick_z"))
        if z0 is not None and z1 is not None:
            old_rise = z1 - z0
        d_last, _ = cube_to_tcp(lift_rows[-1])
        if old_rise is not None and d_last is not None:
            old_held = bool(old_rise >= OLD_HELD_RISE_M and d_last <= HELD_DIST_TOL_M)

    final_cube, final_cube_source, final_cube_proxy = _final_cube_pos(rows)
    target, target_source, target_proxy = _place_target(rows, report_attempt, report)
    if final_cube_proxy:
        proxy_fields.append("cube_pos_w<-pick_xy/pick_z")
    if target_proxy:
        proxy_fields.append("place_target<-report.plate")
    if final_cube is not None and target is not None:
        xy_err = math.hypot(final_cube[0] - target[0], final_cube[1] - target[1])
        z_err = abs(final_cube[2] - target[2])
        on_plate = bool(reached and xy_err <= PLACE_XY_TOL_M and z_err <= PLACE_Z_TOL_M)
        if on_plate:
            plate_reason = "released and cube within 3 cm xy / 1.5 cm z of the place target"
        elif not reached:
            plate_reason = "not released: phase did not advance past descend_place"
        else:
            plate_reason = f"cube off place target (xy {xy_err:.3f} m, z {z_err:.3f} m)"
    else:
        xy_err = None
        z_err = None
        on_plate = False
        plate_reason = "missing final cube position or place target"

    strict_pass = bool(held_lift is True and held_transport is True and held_descent is True)
    variant = None
    for row in rows:
        if row.get("variant"):
            variant = row.get("variant")
            break
    variant = variant or report.get("variant")
    result = {
        "attempt": int(attempt),
        "status": report_attempt.get("status"),
        "variant": variant,
        "proxy": bool(proxy_fields),
        "proxy_fields": sorted(set(proxy_fields)),
        "held_through_lift": held_lift,
        "held_through_transport": held_transport,
        "held_at_end_of_descend_place": held_descent,
        "strict_pick_pass": strict_pass,
        "old_held_at_end_of_lift": old_held,
        "old_rise_m": round(old_rise, 6) if old_rise is not None else None,
        "reached_place_waypoint": bool(reached),
        "held_descent_and_reached": bool(held_descent is True and reached),
        "place_xy_err_m": round(place_err, 6) if place_err is not None else None,
        "place_xy_err_source": place_err_source,
        "slip_step": slip.get("slip_step"),
        "slip_growth_m": slip.get("slip_growth_m"),
        "slip_direction_eef_m": slip.get("slip_direction_eef_m"),
        "slip_direction_eef_unit": slip.get("slip_direction_eef_unit"),
        "slip_cube_in_eef_m": slip.get("slip_cube_in_eef_m"),
        "normal_force_at_slip": slip_force,
        "normal_force_at_slip_source": slip_force_source,
        "normal_force_at_slip_per_pad": slip_force_per_pad,
        "cube_on_plate_after_release": on_plate,
        "cube_on_plate_xy_err_m": round(xy_err, 6) if xy_err is not None else None,
        "cube_on_plate_z_err_m": round(z_err, 6) if z_err is not None else None,
        "cube_on_plate_reason": plate_reason,
        "final_cube_pos": final_cube,
        "final_cube_pos_source": final_cube_source,
        "place_target": target,
        "place_target_source": target_source,
        "lift_start_step": lift_start_step,
        "details": {
            "held_through_lift": lift_detail,
            "held_through_transport": transport_detail,
            "held_at_end_of_descend_place": descent_detail,
        },
    }
    return result


def group_attempts(rows: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        try:
            key_i = int(row.get("attempt", 0))
        except (TypeError, ValueError):
            key_i = 0
        grouped.setdefault(key_i, []).append(row)
    return grouped


def score_file(
    trace_path: str | Path,
    report_path: str | Path | None = None,
    *,
    arm: str | None = None,
    param: str | None = None,
) -> dict:
    rows = trace_rows(trace_path)
    report = read_report(report_path)
    grouped = group_attempts(rows)
    report_attempts = _report_attempts(report)
    attempt_ids = sorted(set(grouped) | set(report_attempts))
    if not attempt_ids:
        attempt_ids = [0]
    attempts = [
        score_attempt(
            grouped.get(idx, []),
            attempt=idx,
            report=report,
            report_attempt=report_attempts.get(idx, {}),
        )
        for idx in attempt_ids
    ]
    variant = arm or report.get("variant") or next(
        (a.get("variant") for a in attempts if a.get("variant")), None
    )
    for rec in attempts:
        rec["arm"] = arm or rec.get("variant") or variant
        rec["param"] = param
    return {
        "arm": arm,
        "param": param,
        "variant": report.get("variant"),
        "trace": str(trace_path),
        "report": str(report_path) if report_path is not None else None,
        "report_passed": report.get("passed"),
        "attempts": attempts,
    }


def _counts(records: list[dict]) -> dict:
    return {
        "attempts": len(records),
        "held_through_lift": sum(1 for r in records if r.get("held_through_lift") is True),
        "held_through_transport": sum(1 for r in records if r.get("held_through_transport") is True),
        "held_at_end_of_descend_place": sum(
            1 for r in records if r.get("held_at_end_of_descend_place") is True
        ),
        "strict_pick_pass": sum(1 for r in records if r.get("strict_pick_pass") is True),
        "old_held_at_end_of_lift": sum(1 for r in records if r.get("old_held_at_end_of_lift") is True),
        "reached_place_waypoint": sum(1 for r in records if r.get("reached_place_waypoint") is True),
        "held_descent_and_reached": sum(1 for r in records if r.get("held_descent_and_reached") is True),
        "cube_on_plate_after_release": sum(
            1 for r in records if r.get("cube_on_plate_after_release") is True
        ),
        "slip_detected": sum(1 for r in records if r.get("slip_step") is not None),
        "proxy_attempts": sum(1 for r in records if r.get("proxy") is True),
    }


def aggregate_attempts(records: list[dict]) -> dict:
    """Counts per arm (and per arm/param) over per-attempt score records."""
    arms: dict[str, list[dict]] = {}
    by_param: dict[str, list[dict]] = {}
    for rec in records:
        arm = str(rec.get("arm") or rec.get("variant") or "unknown")
        arms.setdefault(arm, []).append(rec)
        param = rec.get("param")
        if param is not None:
            by_param.setdefault(f"{arm}/{param}", []).append(rec)
    arm_counts = {arm: _counts(recs) for arm, recs in sorted(arms.items())}
    param_counts = {key: _counts(recs) for key, recs in sorted(by_param.items())}
    for arm, recs in arms.items():
        vals = [float(r["place_xy_err_m"]) for r in recs if r.get("place_xy_err_m") is not None]
        arm_counts[arm]["mean_place_xy_err_m"] = round(sum(vals) / len(vals), 6) if vals else None
    return {"n_records": len(records), "arms": arm_counts, "by_param": param_counts}


def to_markdown(aggregate: dict) -> str:
    """Markdown table of the aggregate counts (one row per arm, then per arm/param)."""
    cols = [
        "attempts", "held_through_lift", "held_through_transport", "held_at_end_of_descend_place",
        "strict_pick_pass", "old_held_at_end_of_lift", "reached_place_waypoint",
        "held_descent_and_reached", "cube_on_plate_after_release", "slip_detected", "proxy_attempts",
    ]
    lines = [
        "| arm | " + " | ".join(cols) + " |",
        "|---|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for arm, c in sorted((aggregate.get("arms") or {}).items()):
        lines.append("| " + arm + " | " + " | ".join(str(c.get(k, 0)) for k in cols) + " |")
    params = aggregate.get("by_param") or {}
    if params:
        lines += [
            "",
            "| arm/param | " + " | ".join(cols) + " |",
            "|---|" + "|".join(["---"] * len(cols)) + "|",
        ]
        for key, c in sorted(params.items()):
            lines.append("| " + key + " | " + " | ".join(str(c.get(k, 0)) for k in cols) + " |")
    return "\n".join(lines) + "\n"


def summary_line(score_doc: dict) -> str:
    attempts = score_doc.get("attempts") or []
    c = _counts(attempts)
    arm = score_doc.get("arm") or score_doc.get("variant") or "unknown"
    param = score_doc.get("param")
    head = f"summary arm={arm}" + (f" param={param}" if param is not None else "")
    return (
        f"{head} attempts={c['attempts']} held_lift={c['held_through_lift']} "
        f"held_transport={c['held_through_transport']} held_descent={c['held_at_end_of_descend_place']} "
        f"reached_place={c['reached_place_waypoint']} held_descent_and_reached={c['held_descent_and_reached']} "
        f"strict_pick={c['strict_pick_pass']} old_held_lift={c['old_held_at_end_of_lift']} "
        f"cube_on_plate={c['cube_on_plate_after_release']} slip={c['slip_detected']} "
        f"proxy={c['proxy_attempts']}"
    )


def read_results_jsonl(paths: list[str | Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        p = Path(path)
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                records.append(rec)
    return records


def write_outputs(
    doc: dict,
    *,
    json_out: str | None = None,
    jsonl_out: str | None = None,
    markdown_out: str | None = None,
    markdown_text: str | None = None,
) -> None:
    if json_out:
        p = Path(json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if markdown_out and markdown_text is not None:
        p = Path(markdown_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(markdown_text, encoding="utf-8")
    if jsonl_out:
        p = Path(jsonl_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            for rec in doc.get("attempts") or []:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")


def release_check(score_doc: dict, *, min_count: int = 2) -> dict:
    """Release/open check over one arm's attempts: triggered when >= min_count held through descent + reached place."""
    attempts = score_doc.get("attempts") or []
    held_reached = sum(1 for r in attempts if r.get("held_descent_and_reached") is True)
    on_plate = sum(1 for r in attempts if r.get("cube_on_plate_after_release") is True)
    triggered = bool(held_reached >= int(min_count))
    return {
        "arm": score_doc.get("arm"),
        "param": score_doc.get("param"),
        "attempts": len(attempts),
        "held_descent_and_reached": held_reached,
        "min_count": int(min_count),
        "triggered": triggered,
        "cube_on_plate_after_release": on_plate,
        "release_check_passed": bool(triggered and on_plate > 0),
    }


def release_summary_line(doc: dict) -> str:
    return (
        f"release_check arm={doc.get('arm')} param={doc.get('param')} attempts={doc.get('attempts')} "
        f"held_descent_and_reached={doc.get('held_descent_and_reached')} "
        f"trigger={1 if doc.get('triggered') else 0} "
        f"cube_on_plate={doc.get('cube_on_plate_after_release')} "
        f"release_check_passed={1 if doc.get('release_check_passed') else 0}"
    )

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict place scoring from trace.jsonl + report.json")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="score one trace.jsonl + report.json")
    p_score.add_argument("trace")
    p_score.add_argument("report", nargs="?", default=None)
    p_score.add_argument("--arm", default=None)
    p_score.add_argument("--param", default=None)
    p_score.add_argument("--json-out", default=None)
    p_score.add_argument("--jsonl-out", default=None)
    p_score.add_argument("--quiet", action="store_true")
    p_score.add_argument("--summary", action="store_true", help="print the one-line summary instead of JSON")

    p_agg = sub.add_parser("aggregate", help="aggregate per-attempt result JSONL files")
    p_agg.add_argument("results", nargs="+")
    p_agg.add_argument("--json-out", default=None)
    p_agg.add_argument("--markdown-out", default=None)
    p_agg.add_argument("--quiet", action="store_true")

    p_sum = sub.add_parser("summary", help="one summary line from a score JSON document")
    p_sum.add_argument("score_json")

    p_rel = sub.add_parser("release-check", help="2-of-3 held_descent_and_reached release/open trigger check")
    p_rel.add_argument("score_json")
    p_rel.add_argument("--min-count", type=int, default=2)
    p_rel.add_argument("--json-out", default=None)
    p_rel.add_argument("--print-trigger", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "score":
        doc = score_file(args.trace, args.report, arm=args.arm, param=args.param)
        write_outputs(doc, json_out=args.json_out, jsonl_out=args.jsonl_out)
        if not args.quiet:
            print(summary_line(doc) if args.summary else json.dumps(doc, indent=2, sort_keys=True))
        return 0
    if args.command == "aggregate":
        records = read_results_jsonl(args.results)
        agg = aggregate_attempts(records)
        md = to_markdown(agg)
        write_outputs(agg, json_out=args.json_out, markdown_out=args.markdown_out, markdown_text=md)
        if not args.quiet:
            print(json.dumps(agg, indent=2, sort_keys=True))
        return 0
    if args.command == "summary":
        doc = read_report(args.score_json)
        if "attempts" not in doc:
            print(json.dumps(doc), file=sys.stderr)
            return 2
        print(summary_line(doc))
        return 0
    if args.command == "release-check":
        doc = read_report(args.score_json)
        doc.setdefault("arm", None)
        result = release_check(doc, min_count=args.min_count)
        if args.json_out:
            write_outputs(result, json_out=args.json_out)
        if args.print_trigger:
            print(1 if result["triggered"] else 0)
        else:
            print(release_summary_line(result))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
