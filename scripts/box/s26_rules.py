"""Pure S26 queue rules: body choice from J3, estimator choice after J5, seed guard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

JOINT_BODY_V4 = "go2_arx5_joint_body_v4"
JOINT_BODY_V5 = "go2_arx5_joint_body_v5"
SEPARATE_BODY_V2 = "go2_arx5_separate_body_practice"
JOINT_CONFIG_V5 = "joint_body_v5"
SEPARATE_CONFIG_V2 = "separate_body_v2"
V4_CKPT_REL = "s25/checkpoints/go2_arx5_joint_body_v4_candidate/checkpoint/model_8554.pt"
V4_CKPT_SPEC = f"data:{V4_CKPT_REL}"
CLEAN_INIT_REL = "s25/checkpoints/go2_arx5_joint_body_v1_init.pt"
S25_SEPARATE_CKPT_REL = "s25/box_a_b/checkpoints/runs/J8/train/model_322.pt"
DRAWER_TEACHER_REL = "s19/box_g/drawer_chain2/model_98.pt"
DRAWER_TEACHER_OUT_REL = "drawer/teacher_hand_path.npz"
S24_REPLAY_ARM_REL = "s24/body/replay_arm.npz"
S26_REQUIRED_DATA_FILES = (
    V4_CKPT_REL, CLEAN_INIT_REL, S25_SEPARATE_CKPT_REL, DRAWER_TEACHER_REL,
    S24_REPLAY_ARM_REL,
)
S26_SKILLS = ("floor_pick", "counter_pick", "pick_place", "drawer")
S26_LANE_STATE_REL = "runs/J2/second_lane_state.json"
FALLBACK_NUM_ENVS = 4096

WEIGHT_FAMILIES = ("normal", "low", "floor")
WEIGHT_HOLD_MAX_M = 0.015
RELEASE_JUMP_MAX_M = 0.02
UNSTABLE_DELTA_M = 0.005
UNSTABLE_FALL_DELTA = 0.02
CORRECTION_MIN_PROGRESS = 0.70
DELAY_WARNING_S = 0.3
FLAT_REACHED_GOALS = {
    "standing_normal": 0.96,
    "standing_low": 0.95,
    "standing_floor": 0.93,
    "walking_reach": 0.91,
}
STAIR_GOAL_CELLS = ("stairs_10_up", "stairs_10_down", "stairs_15_up", "stairs_15_down", "box_20")
STAIR_SPEED_CELLS = ("stairs_10_up", "stairs_10_down", "stairs_15_up", "stairs_15_down")
STAIR_SUCCESS_MIN = 0.95
STAIR_SPEED_MIN_MPS = 0.40
NO_FALL_MIN = 0.95
OLD_OFFICIAL_FALLS_MAX = 0.05
DEMO_SUCCESS_MIN = 45
DEMO_COUNTED_N = 50

# The S25 separate checkpoint was trained under separate_body_v1, so v2 starts from the clean init.
LANE_B_SEED_SPEC = f"data:{CLEAN_INIT_REL}"


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def lane_b_seed_allowed(raw: str | Path) -> bool:
    """Lane B (separate body) may start only from the clean init or a separate-body checkpoint."""
    path = Path(str(raw))
    text = path.as_posix()
    if path.name == Path(CLEAN_INIT_REL).name:
        return True
    if "separate_body" in text:
        return True
    return "/J8/" in f"/{text}" and "box_a_b" in text


def weight_metrics(doc: dict[str, Any] | None) -> dict[str, Any]:
    """0.6 kg drop and release jump per estimator mode, worst family; complete when all cells exist."""
    cells = (doc or {}).get("weight_cells") if isinstance(doc, dict) else None
    out: dict[str, Any] = {"complete": False, "modes": {}}
    if not isinstance(cells, dict):
        return out
    complete = True
    for mode in ("off", "on"):
        families: dict[str, dict[str, Any]] = {}
        for family in WEIGHT_FAMILIES:
            key = f"weight_{family}_0.6kg_est_{mode}"
            row = cells.get(key)
            if not isinstance(row, dict):
                complete = False
                continue
            families[family] = {
                "drop_after_2s_m": _num((row.get("drop_after_2s_m") or {}).get("median")),
                "release_jump_up_m": _num((row.get("release_jump_up_m") or {}).get("median")),
                "no_fall_rate": _num(row.get("no_fall_rate")),
                "estimator_called": row.get("estimator_called"),
            }
        drops = [v["drop_after_2s_m"] for v in families.values() if v["drop_after_2s_m"] is not None]
        jumps = [v["release_jump_up_m"] for v in families.values() if v["release_jump_up_m"] is not None]
        falls = [1.0 - v["no_fall_rate"] for v in families.values()
                 if v["no_fall_rate"] is not None]
        out["modes"][mode] = {
            "families": families,
            "max_drop_m": max(drops) if len(drops) == len(WEIGHT_FAMILIES) else None,
            "max_release_jump_m": max(jumps) if len(jumps) == len(WEIGHT_FAMILIES) else None,
            "max_fall_rate": max(falls) if len(falls) == len(WEIGHT_FAMILIES) else None,
        }
    out["complete"] = complete
    return out


def correction_metrics(doc: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """1 and 2 cm step response; met when the median robot has done 70% of the move after 0.5 s."""
    jumps = (doc or {}).get("delay_jumps") if isinstance(doc, dict) else None
    out: dict[str, dict[str, Any]] = {}
    for key in ("jump_1cm", "jump_2cm"):
        row = jumps.get(key) if isinstance(jumps, dict) else None
        entry: dict[str, Any] = {"measured": isinstance(row, dict), "met_0_5s": False}
        if isinstance(row, dict):
            table = row.get("time_to_fraction_s") or {}
            t63 = _num((table.get("63pct") or {}).get("median"))
            t90 = _num((table.get("90pct") or {}).get("median"))
            progress = _num((row.get("progress_at_0p5s") or {}).get("median"))
            entry.update(
                {
                    "time_to_63pct_s": t63,
                    "time_to_90pct_s": t90,
                    "progress_at_0p5s_median": progress,
                    "met_0_5s": bool(progress is not None and progress >= CORRECTION_MIN_PROGRESS),
                    "reached_fraction_63pct": row.get("reached_fraction", {}).get("63pct")
                    if isinstance(row.get("reached_fraction"), dict)
                    else None,
                    "final_error_m_median": _num((row.get("final_error_m") or {}).get("median")),
                    "overshoot_m_median": _num((row.get("overshoot_m") or {}).get("median")),
                    "no_fall_rate": _num(row.get("no_fall_rate")),
                    "n": int(row.get("n") or 0) if not isinstance(row.get("n"), bool) else None,
                }
            )
        out[key] = entry
    return out


def weight_delay_summary(doc: dict[str, Any] | None) -> dict[str, Any]:
    """Compact result JSON for J1/J3/J5 (all numbers are medians or rates already in the test)."""
    if not isinstance(doc, dict):
        return {"complete": False}
    demos: dict[str, Any] = {}
    for key, row in sorted((doc.get("delay_demos") or {}).items()):
        if not isinstance(row, dict):
            continue
        demos[key] = {
            "best_shift_s_median": _num((row.get("best_shift_s") or {}).get("median")),
            "residual_error_m_median": _num((row.get("residual_error_m") or {}).get("median")),
            "unshifted_error_m_median": _num((row.get("unshifted_error_m") or {}).get("median")),
            "no_fall_rate": _num(row.get("no_fall_rate")),
            "n": row.get("n"),
        }
    old = doc.get("old_official") if isinstance(doc.get("old_official"), dict) else None
    old_summary = None
    if old:
        old_summary = {
            "no_fall_rate": _num(old.get("no_fall_rate")),
            "reached_rate": _num(old.get("reached_rate")),
            "guard": old.get("guard"),
            "guard_changed_row_share": _num(old.get("guard_changed_row_share")),
            "n": old.get("n"),
        }
    shifts = [v["best_shift_s_median"] for v in demos.values() if v["best_shift_s_median"] is not None]
    return {
        "complete": doc.get("status") == "MEASURED",
        "status": doc.get("status"),
        "body": doc.get("body"),
        "checkpoint": doc.get("checkpoint"),
        "config_hash": doc.get("config_hash"),
        "weight": weight_metrics(doc),
        "corrections": correction_metrics(doc),
        "old_official": old_summary,
        "delay_demos": demos,
        "delay_warning": bool(any(v > DELAY_WARNING_S for v in shifts)),
        "wall_clock_s": doc.get("wall_clock_s"),
    }


def estimator_decision(weight_metrics_by_body: dict[str, dict[str, Any]], *,
                       chosen_joint_body: str | None = None,
                       separate_body: str | None = None) -> dict[str, Any]:
    """Decide one estimator setting for the chosen joint body and the separate body."""
    if chosen_joint_body == JOINT_BODY_V4:
        reason = (f"chosen joint body {JOINT_BODY_V4} has gravity help off: the weight "
                  "estimator cannot work there; off for both")
        return {
            "schema": 1,
            "estimator": "off",
            "chosen_joint_body": chosen_joint_body,
            "separate_body": separate_body,
            "hold_threshold_m": WEIGHT_HOLD_MAX_M,
            "release_jump_max_m": RELEASE_JUMP_MAX_M,
            "bodies": {},
            "reasons": [reason],
        }
    if chosen_joint_body is not None or separate_body is not None:
        wanted = {name for name in (chosen_joint_body, separate_body) if name}
        weight_metrics_by_body = {
            name: metrics for name, metrics in weight_metrics_by_body.items() if name in wanted
        }
    expected = [name for name in (chosen_joint_body, separate_body) if name]
    if not expected:
        expected = sorted(weight_metrics_by_body)
    incomplete: list[str] = []
    for name in expected:
        metrics = weight_metrics_by_body.get(name)
        modes = metrics.get("modes") if isinstance(metrics, dict) else None
        off = modes.get("off") if isinstance(modes, dict) else None
        on = modes.get("on") if isinstance(modes, dict) else None
        if (not isinstance(metrics, dict) or metrics.get("complete") is not True
                or not isinstance(off, dict) or not isinstance(on, dict)):
            incomplete.append(name)
            continue
        if any(_num(value) is None for value in (
                off.get("max_drop_m"), on.get("max_drop_m"),
                off.get("max_release_jump_m"), on.get("max_release_jump_m"),
                off.get("max_fall_rate"), on.get("max_fall_rate"))):
            incomplete.append(name)
    if incomplete or not expected:
        detail = ", ".join(incomplete) if incomplete else "no bodies"
        return {
            "schema": 1,
            "estimator": "off",
            "chosen_joint_body": chosen_joint_body,
            "separate_body": separate_body,
            "hold_threshold_m": WEIGHT_HOLD_MAX_M,
            "release_jump_max_m": RELEASE_JUMP_MAX_M,
            "bodies": {},
            "reasons": [f"incomplete weight metrics: {detail}"],
        }
    per_body: dict[str, dict[str, Any]] = {}
    reasons: list[str] = []
    needs_on = False
    for name, metrics in sorted(weight_metrics_by_body.items()):
        modes = (metrics or {}).get("modes") or {}
        off = modes.get("off") or {}
        on = modes.get("on") or {}
        off_drop = _num(off.get("max_drop_m"))
        on_drop = _num(on.get("max_drop_m"))
        off_jump = _num(off.get("max_release_jump_m"))
        on_jump = _num(on.get("max_release_jump_m"))
        off_falls = _num(off.get("max_fall_rate"))
        on_falls = _num(on.get("max_fall_rate"))
        body_needs = off_drop is None or off_drop > WEIGHT_HOLD_MAX_M
        if body_needs:
            needs_on = True
            reasons.append(
                f"{name}: 0.6 kg drop with estimator off {off_drop} m > {WEIGHT_HOLD_MAX_M} m"
            )
        unstable = False
        if on_drop is not None and off_drop is not None and on_drop > off_drop + UNSTABLE_DELTA_M:
            unstable = True
            reasons.append(f"{name}: estimator on drop {on_drop} m worse than off {off_drop} m")
        if on_jump is not None and on_jump > RELEASE_JUMP_MAX_M:
            unstable = True
            reasons.append(f"{name}: hand release jump with estimator on {on_jump} m > {RELEASE_JUMP_MAX_M} m")
        elif on_jump is not None and off_jump is not None and on_jump > off_jump + UNSTABLE_DELTA_M:
            unstable = True
            reasons.append(f"{name}: estimator on release jump {on_jump} m worse than off {off_jump} m")
        if off_falls is not None and on_falls is not None and on_falls > off_falls + UNSTABLE_FALL_DELTA:
            unstable = True
            reasons.append(
                f"{name}: estimator on falls {on_falls:.3f} vs off {off_falls:.3f} "
                f"(> {UNSTABLE_FALL_DELTA:.2f} worse at 0.6 kg)"
            )
        per_body[name] = {
            "off_max_drop_m": off_drop,
            "on_max_drop_m": on_drop,
            "off_max_release_jump_m": off_jump,
            "on_max_release_jump_m": on_jump,
            "off_max_fall_rate": off_falls,
            "on_max_fall_rate": on_falls,
            "needs_on": bool(body_needs),
            "unstable": unstable,
        }
    if not weight_metrics_by_body:
        choice = "off"
        reasons.insert(0, "no weight metrics available: estimator off by default")
    elif not needs_on:
        choice = "off"
        reasons.insert(0, "all bodies hold 0.6 kg within 1.5 cm with estimator off: off for both")
    elif any(v["unstable"] for v in per_body.values()):
        choice = "off"
        reasons.insert(0, "estimator unstable (shake/jump/falls): off for both")
    else:
        choice = "on"
        reasons.insert(0, "at least one body needs the estimator and no shake/jump seen: on for both")
        for name, entry in per_body.items():
            if entry["on_max_drop_m"] is None or entry["on_max_drop_m"] > WEIGHT_HOLD_MAX_M:
                reasons.append(
                    f"{name}: estimator on still misses 1.5 cm at 0.6 kg ({entry['on_max_drop_m']} m)"
                )
    return {
        "schema": 1,
        "estimator": choice,
        "chosen_joint_body": chosen_joint_body,
        "separate_body": separate_body,
        "hold_threshold_m": WEIGHT_HOLD_MAX_M,
        "release_jump_max_m": RELEASE_JUMP_MAX_M,
        "bodies": per_body,
        "reasons": reasons,
    }


def evaluate_v5_choice(
    body_summary: dict[str, Any],
    terrain_cells: dict[str, dict[str, Any]],
    weight_doc: dict[str, Any] | None,
    *,
    v4_card: str = JOINT_BODY_V4,
    v5_card: str = JOINT_BODY_V5,
    v4_checkpoint: str = V4_CKPT_SPEC,
    v5_checkpoint: str = "from_jobs:J2",
) -> dict[str, Any]:
    """Body choice: v5 only if every card goal measurable in J3 is met, else v4 without help."""
    scenarios = body_summary.get("scenarios") if isinstance(body_summary, dict) else {}
    scenarios = scenarios if isinstance(scenarios, dict) else {}
    terrain = terrain_cells if isinstance(terrain_cells, dict) else {}
    goals: dict[str, dict[str, Any]] = {}
    for name, threshold in FLAT_REACHED_GOALS.items():
        value = _num((scenarios.get(name) or {}).get("reached_rate"))
        goals[f"flat_reached:{name}"] = {
            "value": value,
            "goal": threshold,
            "measured": value is not None,
            "met": bool(value is not None and value >= threshold),
        }
    for cell in STAIR_GOAL_CELLS:
        value = _num((terrain.get(cell) or {}).get("success_rate"))
        goals[f"stairs_success:{cell}"] = {
            "value": value,
            "goal": STAIR_SUCCESS_MIN,
            "measured": value is not None,
            "met": bool(value is not None and value >= STAIR_SUCCESS_MIN),
        }
    for cell in STAIR_SPEED_CELLS:
        row = terrain.get(cell) or {}
        value = _num(row.get("speed_on_steps_median_all_mps"))
        if value is None and isinstance(row.get("speed_on_steps"), dict):
            value = _num(row["speed_on_steps"].get("median_all_mps"))
        goals[f"stairs_speed:{cell}"] = {
            "value": value,
            "goal": STAIR_SPEED_MIN_MPS,
            "measured": value is not None,
            "met": bool(value is not None and value >= STAIR_SPEED_MIN_MPS),
        }
    no_fall: dict[str, float | None] = {}
    for name in FLAT_REACHED_GOALS:
        no_fall[f"flat:{name}"] = _num((scenarios.get(name) or {}).get("no_fall_rate"))
    for cell in STAIR_GOAL_CELLS:
        no_fall[f"terrain:{cell}"] = _num((terrain.get(cell) or {}).get("no_fall_rate"))
    missing_no_fall = [k for k, v in no_fall.items() if v is None]
    min_no_fall = min(v for v in no_fall.values() if v is not None) if not missing_no_fall and no_fall else None
    goals["no_fall:all"] = {
        "value": min_no_fall,
        "goal": NO_FALL_MIN,
        "measured": min_no_fall is not None,
        "missing": missing_no_fall,
        "met": bool(min_no_fall is not None and min_no_fall >= NO_FALL_MIN),
    }
    wm = weight_metrics(weight_doc)
    modes = wm.get("modes") or {}
    off_drop = _num((modes.get("off") or {}).get("max_drop_m"))
    on_drop = _num((modes.get("on") or {}).get("max_drop_m"))
    weight_met = bool(
        (off_drop is not None and off_drop <= WEIGHT_HOLD_MAX_M)
        or (on_drop is not None and on_drop <= WEIGHT_HOLD_MAX_M)
    )
    goals["weight_0.6kg"] = {
        "value": {"estimator_off_max_drop_m": off_drop, "estimator_on_max_drop_m": on_drop},
        "goal": WEIGHT_HOLD_MAX_M,
        "measured": bool(off_drop is not None or on_drop is not None),
        "met": weight_met,
    }
    corrections = correction_metrics(weight_doc)
    correction_progress = {
        k: corrections.get(k, {}).get("progress_at_0p5s_median") for k in ("jump_1cm", "jump_2cm")
    }
    goals["small_corrections_1_2cm"] = {
        "value": correction_progress,
        "goal": CORRECTION_MIN_PROGRESS,
        "measured": all(corrections.get(k, {}).get("measured") for k in ("jump_1cm", "jump_2cm")),
        "met": all(corrections.get(k, {}).get("met_0_5s") for k in ("jump_1cm", "jump_2cm")),
    }
    old_no_fall = _num(((weight_doc or {}).get("old_official") or {}).get("no_fall_rate"))
    goals["old_official_guard_falls"] = {
        "value": None if old_no_fall is None else 1.0 - old_no_fall,
        "goal": OLD_OFFICIAL_FALLS_MAX,
        "measured": old_no_fall is not None,
        "met": bool(old_no_fall is not None and old_no_fall > 1.0 - OLD_OFFICIAL_FALLS_MAX),
    }
    demo_shifts = []
    for row in ((weight_doc or {}).get("delay_demos") or {}).values():
        if isinstance(row, dict):
            shift = _num((row.get("best_shift_s") or {}).get("median"))
            if shift is not None:
                demo_shifts.append(shift)
    max_shift = max(demo_shifts) if demo_shifts else None
    goals["delay_warning"] = {
        "value": max_shift,
        "goal": DELAY_WARNING_S,
        "measured": max_shift is not None,
        "met": max_shift is None or max_shift <= DELAY_WARNING_S,
        "warning": bool(max_shift is not None and max_shift > DELAY_WARNING_S),
    }
    gating = [name for name in goals if name != "delay_warning"]
    missed = [name for name in gating if not goals[name]["met"]]
    all_met = not missed
    return {
        "schema": 1,
        "v4_card": v4_card,
        "v5_card": v5_card,
        "v4_checkpoint": v4_checkpoint,
        "v5_checkpoint": v5_checkpoint,
        "chosen_body": v5_card if all_met else v4_card,
        "chosen_checkpoint": v5_checkpoint if all_met else v4_checkpoint,
        "v5_goals_met": all_met,
        "goals": goals,
        "missed_goals": missed,
        "reasons": (
            ["all card goals met"] if all_met else [f"missed goal: {name}" for name in missed]
        ),
    }


def j5_stairs_skipped(max_minutes: float, elapsed_minutes: float,
                      stairs_min_minutes: float = 8.0) -> tuple[bool, str]:
    """Drop J5 stairs when less than the configured budget remains; explain the drop."""
    remaining = float(max_minutes) - float(elapsed_minutes)
    if remaining < float(stairs_min_minutes):
        return True, f"dropped: {remaining:.1f} min left (< {float(stairs_min_minutes):g} min)"
    return False, ""


def best_variant(results: dict[str, dict[str, Any]]) -> str | None:
    """Variant with most counted/pick successes; ties keep the listed order."""
    best_name = None
    best_score = None
    for name, row in results.items():
        if not isinstance(row, dict) or not row.get("ran"):
            continue
        score = int(row.get("successes") or 0)
        if best_score is None or score > best_score:
            best_name, best_score = name, score
    return best_name


def posture_summary(body_doc: dict[str, Any] | None, body: str) -> dict[str, Any]:
    """Median/p90 commanded posture errors if the body_test doc carries body_command_errors."""
    payload = ((body_doc or {}).get("bodies") or {}).get(body) if isinstance(body_doc, dict) else None
    scenarios = payload.get("scenarios") if isinstance(payload, dict) else None
    found: dict[str, list[dict[str, Any]]] = {}
    for name, row in (scenarios or {}).items() if isinstance(scenarios, dict) else []:
        errors = row.get("body_command_errors") if isinstance(row, dict) else None
        if isinstance(errors, dict):
            found[str(name)] = errors
    if not found:
        return {
            "measured": False,
            "note": "body_test rows have no body_command_errors",
            "scenarios": {},
        }
    out = {"measured": True, "scenarios": found, "height_error_m": {}, "roll_pitch_error_deg": {}}
    for name, errors in found.items():
        for key, target in (
            ("body_height_error_m", out["height_error_m"]),
            ("body_roll_error_rad", out["roll_pitch_error_deg"]),
            ("body_pitch_error_rad", out["roll_pitch_error_deg"]),
        ):
            entry = errors.get(key)
            if isinstance(entry, dict):
                med = _num(entry.get("median"))
                if med is not None:
                    if key == "body_height_error_m":
                        target[f"{name}:height"] = med
                    else:
                        target[f"{name}:{'roll' if 'roll' in key else 'pitch'}"] = med * 57.29577951308232
    return out
