"""Track Q3 verdict and branch logic — pure Python, no Isaac import, unit-testable on the laptop.

Every number here comes from a trial dict written by ``s1_harness.py`` (the box side) or by ``fake_s1.py`` (the CPU
gate). The tags use the binding definitions in the track brief:

``BLOCKED``                 separation at the end of closing within 3 mm of the cube width, finger joints stopped
                            (|v| < 1e-3) for >= 0.5 s, and not sitting on a joint limit.
``PENETRATION``             separation below cube width - 3 mm while the cube stayed within 1 cm of its start.
``EXPELLED``                cube moved more than 2 cm during closing.
``ONE_FINGER``              travel of the smaller-moving finger < 30 % of the other's.
``CONTACT_OK``              mean normal force at the final 0.5 s of closing >= 1 N on BOTH pads (filtered sensor).
``CONTACT_SENSOR_MISMATCH`` raw contact report shows contact and the filtered sensor shows none, or the sensor's
                            body list lacks the pads.
``HELD``                    after the arm lifts 10 cm over 1 s, the cube z rises >= 8 cm and stays within 1 cm of the
                            pad midpoint for 1 s at the top.

Thresholds are constants so a change is visible in review; the only allowed adjustment is logged in the run's
``verdict.json`` under ``threshold_overrides``.
"""

from __future__ import annotations

# --- thresholds (binding definitions) -------------------------------------------------------------------------
BLOCK_TOL_M = 0.003
STOP_VEL_M_S = 1e-3
STOP_TIME_S = 0.5
PENETRATION_TOL_M = 0.003
PENETRATION_CUBE_TOL_M = 0.01
EXPEL_DIST_M = 0.02
ONE_FINGER_RATIO = 0.30
CONTACT_MIN_N = 1.0
CONTACT_WINDOW_S = 0.5
HELD_RISE_M = 0.08
HELD_RADIUS_M = 0.01
HELD_STABLE_S = 1.0
MAJORITY = 2  # of 3 trials

TAGS = (
    "BLOCKED",
    "PENETRATION",
    "EXPELLED",
    "ONE_FINGER",
    "CONTACT_OK",
    "CONTACT_SENSOR_MISMATCH",
    "HELD",
)


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def trial_tags(trial: dict) -> list[str]:
    """All tags a single trial earns, in a stable order. Pure."""
    tags: list[str] = []
    close = trial.get("close") or {}
    lift = trial.get("lift") or {}
    width = trial.get("cube_width_m")

    pads_in_sensor = close.get("pads_in_sensor")
    raw = close.get("force_raw_n") or {}
    filt = close.get("force_filtered_n") or {}
    raw_contact = any((v or 0.0) >= CONTACT_MIN_N for v in raw.values())
    filt_contact = any((v or 0.0) >= CONTACT_MIN_N for v in filt.values())
    sensor_configured = close.get("sensor_configured", True)
    if sensor_configured and (pads_in_sensor is False or (raw_contact and not filt_contact)):
        tags.append("CONTACT_SENSOR_MISMATCH")

    sep = close.get("sep_end_m")
    moved = close.get("cube_disp_m")
    if sep is not None and width is not None:
        if (
            abs(sep - width) <= BLOCK_TOL_M
            and (close.get("stopped_s") or 0.0) >= STOP_TIME_S
            and not close.get("at_limit", False)
        ):
            tags.append("BLOCKED")
        if sep < width - PENETRATION_TOL_M and (moved is not None and moved < PENETRATION_CUBE_TOL_M):
            tags.append("PENETRATION")

    if moved is not None and moved > EXPEL_DIST_M:
        tags.append("EXPELLED")

    travel = close.get("finger_travel_m") or {}
    if len(travel) == 2:
        a, b = (abs(float(v)) for v in travel.values())
        if max(a, b) > 0 and min(a, b) < ONE_FINGER_RATIO * max(a, b):
            tags.append("ONE_FINGER")

    both_filtered = [filt.get(k) for k in ("joint7", "joint8")]
    if all(v is not None and v >= CONTACT_MIN_N for v in both_filtered):
        tags.append("CONTACT_OK")

    rise = lift.get("cube_z_rise_m")
    dist = lift.get("pad_mid_dist_top_m")
    stable = lift.get("stable_s")
    if (
        rise is not None
        and rise >= HELD_RISE_M
        and dist is not None
        and dist <= HELD_RADIUS_M
        and (stable or 0.0) >= HELD_STABLE_S
    ):
        tags.append("HELD")
    return tags


def summarize_variant(trials: list[dict]) -> dict:
    """Per-variant counts and the tag frequency over its trials."""
    counts = {t: 0 for t in TAGS}
    for trial in trials:
        for tag in trial_tags(trial):
            counts[tag] += 1
    return {
        "trials": len(trials),
        "held": counts["HELD"],
        "contact_pads_max": max(
            ((t.get("close") or {}).get("pads_with_contact") or 0) for t in trials
        ) if trials else 0,
        "expelled_one_pad": sum(
            1
            for t in trials
            if "EXPELLED" in trial_tags(t)
            and ((t.get("close") or {}).get("pads_with_contact") or 0) <= 1
        ),
        "tags": counts,
        "metrics": {
            "sep_end_m": _mean((t.get("close") or {}).get("sep_end_m") for t in trials),
            "cube_disp_m": _mean((t.get("close") or {}).get("cube_disp_m") for t in trials),
            "force_filtered_n": {
                k: _mean(((t.get("close") or {}).get("force_filtered_n") or {}).get(k) for t in trials)
                for k in ("joint7", "joint8")
            },
            "force_raw_n": {
                k: _mean(((t.get("close") or {}).get("force_raw_n") or {}).get(k) for t in trials)
                for k in ("link7", "link8")
            },
            "cube_z_rise_m": _mean((t.get("lift") or {}).get("cube_z_rise_m") for t in trials),
        },
    }


def _majority(summary: dict, tag: str) -> bool:
    return summary["tags"].get(tag, 0) >= 2


def branch_s1(results: dict[str, dict], variants_run: list[str] | None = None,
               geometry: dict | None = None) -> dict:
    """Apply the Stage-1 decision tree mechanically.

    ``results`` maps variant name -> :func:`summarize_variant` output. Returns::

        {"verdict_tag": ..., "next_stage": ..., "reason": ..., "lead_variant": ..., "actions": [...]}

    ``next_stage`` is one of ``stage3``, ``s1b``, ``s1c``, ``s1b_fix_sensor``, ``s1_extend``, ``stage5``.
    """
    variants_run = variants_run or list(results)
    held = {name: summary["held"] for name, summary in results.items()}
    v0_held = held.get("V0", 0) >= MAJORITY

    # 1. Measurement first: if the sensor cannot see the pads, every force-based reading is void.
    if "V0" in results and _majority(results["V0"], "CONTACT_SENSOR_MISMATCH"):
        return {
            "verdict_tag": "CONTACT_SENSOR_MISMATCH",
            "next_stage": "s1b_fix_sensor",
            "reason": "H11: V0 majority shows raw contact with no filtered reading, or the sensor body list "
                      "lacks the pads; fix the sensor body/filter list and rerun V0 only.",
            "lead_variant": None,
            "actions": ["fix_contact_sensor", "rerun:V0"],
        }

    # 2. Something other than baseline holds.
    if not v0_held:
        winners = [
            name
            for name in variants_run
            if name != "V0" and name != "V8" and held.get(name, 0) >= MAJORITY
        ]
        if winners:
            winners.sort(key=lambda n: (held[n], -len(n)), reverse=True)
            return {
                "verdict_tag": "LEAD",
                "next_stage": "stage3",
                "reason": "single-variant lead: " + ", ".join(f"{w} {held[w]}/3" for w in winners),
                "lead_variant": winners[0],
                "actions": [f"apply:{w}" for w in winners],
            }
        if held.get("V8", 0) >= MAJORITY:
            singles = [n for n in variants_run if n not in ("V0", "V8")]
            return {
                "verdict_tag": "KITCHEN_SINK",
                "next_stage": "s1_loo",
                "reason": "V8 holds but no single variant does; run leave-one-out over V8",
                "lead_variant": "V8",
                "actions": [f"loo:drop:{n}" for n in singles],
            }

    # 3. Baseline holds: gripper physics is fine.
    if v0_held:
        return {
            "verdict_tag": "HELD_BASELINE",
            "next_stage": "stage3",
            "reason": "V0 holds in S1 at current settings; the failure is in approach pose or control (H7/H10)",
            "lead_variant": "V0",
            "actions": [],
        }

    # 4. Nothing holds. Read the tags of the whole run, in the brief's order.
    all_summaries = list(results.values())
    pen = sum(s["tags"].get("PENETRATION", 0) for s in all_summaries)
    total = max(1, sum(s["trials"] for s in all_summaries))
    one = sum(s["tags"].get("ONE_FINGER", 0) for s in all_summaries)
    expelled = sum(s["tags"].get("EXPELLED", 0) for s in all_summaries)
    contact_ok = sum(s["tags"].get("CONTACT_OK", 0) for s in all_summaries)
    blocked = sum(s["tags"].get("BLOCKED", 0) for s in all_summaries)
    expelled_one_pad = sum(s.get("expelled_one_pad", 0) for s in all_summaries)

    if pen >= 0.5 * total:
        return {
            "verdict_tag": "PENETRATION",
            "next_stage": "s1b",
            "reason": f"PENETRATION in {pen}/{total} trials even with CCD/slow close: run explicit pad boxes",
            "lead_variant": None,
            "actions": ["run:padboxes_V0", "run:padboxes_V8"],
        }
    if one >= 0.5 * total:
        return {
            "verdict_tag": "ONE_FINGER",
            "next_stage": "s1c",
            "reason": f"ONE_FINGER in {one}/{total} trials: drive each finger independently (H3)",
            "lead_variant": None,
            "actions": ["run:s1c_independent_fingers"],
        }
    if expelled >= 0.5 * total and expelled_one_pad >= 0.5 * total:
        return {
            "verdict_tag": "EXPELLED_ONE_PAD",
            "next_stage": "stage3",
            "reason": "cube expelled with contact on one pad only: asymmetry or pose (H7); geometry analysis only",
            "lead_variant": None,
            "actions": ["geometry_only"],
        }
    if blocked >= 1 and contact_ok >= 1:
        return {
            "verdict_tag": "BLOCKED_NO_HOLD",
            "next_stage": "s1_extend",
            "reason": "grips (BLOCKED + CONTACT_OK) but never HELD: force/friction on the lift; extend V3/V4 x10 "
                      "and test a half-speed lift",
            "lead_variant": None,
            "actions": ["run:V3_x10", "run:V4_x10", "run:V0_half_lift"],
        }
    # A measured grasp-frame offset is an explanation even when no force/separation tag fires: test the z offset.
    if geometry and abs(float(geometry.get("approach_axis_offset_m") or 0.0)) > 0.008:
        return {
            "verdict_tag": "GEOMETRY_OFFSET",
            "next_stage": "s2z",
            "reason": f"pads sit {geometry.get('approach_axis_offset_m'):+.4f} m off the cube along the approach "
                      f"axis (lateral {geometry.get('close_axis_offset_m'):+.4f} m): test grasp_z_offset "
                      f"0, -0.012, -0.019 (reachable min) and -0.024 on both assets",
            "lead_variant": None,
            "actions": ["run:z_offset:0", "run:z_offset:-0.012", "run:z_offset:-0.019", "run:z_offset:-0.024"],
        }
    return {
        "verdict_tag": "NO_EXPLANATION",
        "next_stage": "stage5",
        "reason": "no tag explains the failure: bisect the stack, and run the attach test first (section 7)",
        "lead_variant": None,
        "actions": ["run:attach_test", "run:stage5_bisect"],
    }


def verdict_json(stage: str, variant: str, metrics: dict, verdict_tag: str, next_stage: str,
                 evidence_paths: list[str], **extra) -> dict:
    """One `verdict.json` document per stage, with the fields the brief requires."""
    doc = {
        "stage": stage,
        "variant": variant,
        "metrics": metrics,
        "verdict_tag": verdict_tag,
        "next_stage": next_stage,
        "evidence_paths": list(evidence_paths),
    }
    doc.update(extra)
    return doc
