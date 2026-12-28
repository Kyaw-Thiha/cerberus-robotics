"""Pure stop rules, go-file validation and training checks for the unit ladder and box queue."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

STEP_GRIP = "1"
STEP_QUICK = "2"
STEP_HARD = "3"
STEP_SCORED = "scored"
STEPS = (STEP_GRIP, STEP_QUICK, STEP_HARD, STEP_SCORED)
BODY_KINDS = ("joint", "separate")
SPEED_FORWARD_KEY = "forward_0p2"


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _report(status: str, done: int, total: int, successes: int, reason: str) -> str:
    if status == "stopped":
        return f"stopped at {done} of {total}: {reason}"
    if status == "passed":
        return f"passed {successes} of {total}"
    if status == "failed":
        return f"failed {successes} of {total}: {reason}"
    return f"running {done} of {total}"


def _decision(step: str, status: str, done: int, total: int, successes: int,
              failures: int, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "step": str(step),
        "status": status,
        "passed": status == "passed",
        "should_stop": status in ("passed", "failed", "stopped"),
        "tries_done": int(done),
        "tries_total": int(total),
        "successes": int(successes),
        "failures": int(failures),
        "reason": reason,
        "report": _report(status, done, total, successes, reason),
        **extra,
    }


def diagnostics_of(record: Mapping[str, Any]) -> Mapping[str, Any]:
    diag = record.get("diagnostics")
    return diag if isinstance(diag, Mapping) else record


def deep_hold(record: Mapping[str, Any], deep_fraction: float) -> bool:
    """A hold is deep when hold_depth_m reaches the configured share of the possible depth."""
    diag = diagnostics_of(record)
    depth = _num(diag.get("hold_depth_m"))
    possible = _num(diag.get("hold_depth_possible_m"))
    threshold = _num(diag.get("hold_depth_threshold_m"))
    if threshold is None:
        if possible is None or not possible > 0.0:
            return False
        threshold = float(deep_fraction) * possible
    if depth is None:
        return False
    return depth >= threshold


def _successes(records: Sequence[Mapping[str, Any]]) -> int:
    return sum(1 for r in records if bool(r.get("success")))


def step1_record_ok(record: Mapping[str, Any], max_slip_m: float) -> bool:
    if not bool(record.get("success")) or bool(record.get("lost")):
        return False
    slip = _num(record.get("slip_m"))
    if slip is None:
        slip = _num(diagnostics_of(record).get("object_slip_m"))
    return slip is not None and slip <= float(max_slip_m)


def step1_decision(records: Sequence[Mapping[str, Any]], total: int,
                   max_slip_m: float) -> dict[str, Any]:
    total = int(total)
    records = list(records)[:total]
    good = sum(1 for r in records if step1_record_ok(r, max_slip_m))
    failures = len(records) - good
    if failures:
        first_bad = next(r for r in records if not step1_record_ok(r, max_slip_m))
        reason = str(first_bad.get("fail_reason") or first_bad.get("failure_tag") or "grip lost")
        status = "stopped" if len(records) < total else "failed"
        return _decision(STEP_GRIP, status, len(records), total, good, failures, reason)
    if len(records) >= total:
        return _decision(STEP_GRIP, "passed", len(records), total, good, 0, "every grip held")
    return _decision(STEP_GRIP, "running", len(records), total, good, 0, "no failure yet")


def step2_decision(records: Sequence[Mapping[str, Any]], total: int,
                   min_successes: int, deep_fraction: float) -> dict[str, Any]:
    total = int(total)
    records = list(records)[:total]
    successes = _successes(records)
    failures = len(records) - successes
    shallow = [r for r in records if bool(r.get("success")) and not deep_hold(r, deep_fraction)]
    max_failures = total - int(min_successes)
    reason = ""
    if shallow:
        reason = "kept hold was not deep"
    elif failures > max_failures:
        reason = "too many failures to reach the required successes"
    if reason:
        status = "passed" if (len(records) >= total and successes >= min_successes and not shallow) else (
            "stopped" if len(records) < total else "failed")
        if status == "passed":
            return _decision(STEP_QUICK, "passed", len(records), total, successes, failures, "all rules met")
        return _decision(STEP_QUICK, status, len(records), total, successes, failures, reason)
    if len(records) >= total:
        if successes >= int(min_successes):
            return _decision(STEP_QUICK, "passed", len(records), total, successes, failures, "all rules met")
        return _decision(STEP_QUICK, "failed", len(records), total, successes, failures,
                         "fewer successes than required")
    return _decision(STEP_QUICK, "running", len(records), total, successes, failures, "no stop condition yet")


def _area(record: Mapping[str, Any]) -> str:
    area = record.get("area")
    if area is None:
        return "unknown"
    if isinstance(area, (list, tuple)):
        return "/".join(str(v) for v in area)
    return str(area)


def step3_decision(records: Sequence[Mapping[str, Any]], total: int, min_successes: int,
                   remaining_areas: Sequence[Any] | None = None) -> dict[str, Any]:
    total = int(total)
    records = list(records)[:total]
    successes = _successes(records)
    failed = [r for r in records if not bool(r.get("success"))]
    failures = len(failed)
    areas = [_area(r) for r in failed]
    max_failures = total - int(min_successes)
    one_area = len(areas) >= 2 and len(set(areas)) == 1
    stuck_in_area = bool(
        one_area and remaining_areas is not None and len(remaining_areas) > 0
        and all(str(a) == areas[0] for a in remaining_areas)
    )
    if failures > max_failures:
        status = "stopped" if len(records) < total else "failed"
        return _decision(STEP_HARD, status, len(records), total,
                         successes, failures, "too many failures to reach the required successes")
    if stuck_in_area:
        status = "stopped" if len(records) < total else "failed"
        return _decision(STEP_HARD, status, len(records), total, successes, failures,
                         f"all failures in one area: {areas[0]}")
    if len(records) >= total:
        if successes < int(min_successes) or one_area:
            why = "fewer successes than required" if successes < int(min_successes) else (
                f"all failures in one area: {areas[0]}")
            return _decision(STEP_HARD, "failed", len(records), total, successes, failures, why)
        return _decision(STEP_HARD, "passed", len(records), total, successes, failures, "all rules met")
    return _decision(STEP_HARD, "running", len(records), total, successes, failures,
                     "no stop condition yet")


def scored_decision(records: Sequence[Mapping[str, Any]], total: int,
                    min_successes: int, max_failures: int) -> dict[str, Any]:
    total = int(total)
    records = list(records)[:total]
    successes = _successes(records)
    failures = len(records) - successes
    if failures >= int(max_failures):
        status = "stopped" if len(records) < total else "failed"
        return _decision(STEP_SCORED, status, len(records), total, successes, failures,
                         f"failure limit reached ({failures} failed)")
    if len(records) >= total:
        if successes >= int(min_successes):
            return _decision(STEP_SCORED, "passed", len(records), total, successes, failures, "all rules met")
        return _decision(STEP_SCORED, "failed", len(records), total, successes, failures,
                         "fewer successes than required")
    return _decision(STEP_SCORED, "running", len(records), total, successes, failures,
                     "no stop condition yet")


def evaluate_step(step: str, records: Sequence[Mapping[str, Any]], config: Mapping[str, Any],
                  total: int, *, remaining_areas: Sequence[Any] | None = None) -> dict[str, Any]:
    if step == STEP_GRIP:
        return step1_decision(records, total, float(config["step1"]["max_slip_m"]))
    if step == STEP_QUICK:
        sec = config["step2"]
        return step2_decision(records, total, int(sec["min_successes"]),
                              float(config["deep_hold_fraction"]))
    if step == STEP_HARD:
        sec = config["step3"]
        return step3_decision(records, total, int(sec["min_successes"]), remaining_areas)
    if step == STEP_SCORED:
        sec = config["scored"]
        return scored_decision(records, total, int(sec["min_successes"]), int(sec["max_failures"]))
    raise ValueError(f"unknown step {step!r}")


def evaluate_setting_rules(setting_records: Sequence[Sequence[Mapping[str, Any]]],
                           rules: Sequence[Mapping[str, Any]],
                           config: Mapping[str, Any]) -> dict[str, Any]:
    """Apply ordered setting rules: a gate must pass, a report-only rule never stops, the last rule stops early."""
    rules = [dict(r) for r in rules]
    if not rules:
        return {"outcomes": [], "executed": list(range(len(setting_records))), "skipped": {},
                "stop_reason": ""}
    rule_idx = 0
    rule_records: list[Mapping[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    executed: list[int] = []
    skipped: dict[int, str] = {}
    stop_reason = ""
    for idx, recs in enumerate(setting_records):
        if stop_reason:
            skipped[idx] = stop_reason
            continue
        rule = rules[rule_idx]
        executed.append(idx)
        rule_records.extend(recs)
        next_start = (int(rules[rule_idx + 1]["start_setting"])
                      if rule_idx + 1 < len(rules) else None)
        end_of_rule = ((next_start is not None and idx + 1 >= next_start)
                       or (next_start is None and idx == len(setting_records) - 1))
        decision = evaluate_step(str(rule["step"]), rule_records, config, int(rule["total"]))
        if bool(rule.get("gate")) or bool(rule.get("report_only")):
            if end_of_rule:
                outcomes.append({"rule": rule_idx, **decision})
                if decision["status"] == "passed" or bool(rule.get("report_only")):
                    rule_idx += 1
                    rule_records = []
                else:
                    stop_reason = f"gate not passed: {decision['report']}"
        elif decision["status"] in ("stopped", "failed"):
            outcomes.append({"rule": rule_idx, **decision})
            stop_reason = decision["report"]
        elif end_of_rule or decision["status"] == "passed":
            outcomes.append({"rule": rule_idx, **decision})
            rule_idx += 1
            rule_records = []
    return {"outcomes": outcomes, "executed": executed, "skipped": skipped,
            "stop_reason": stop_reason}


def fix_allowed(count: int, max_fixes: int) -> bool:
    return int(count) < int(max_fixes)


def next_step(step: str) -> str | None:
    order = {STEP_GRIP: STEP_QUICK, STEP_QUICK: STEP_HARD, STEP_HARD: STEP_SCORED}
    return order.get(str(step))


def step_gate(step: str, passed_steps: Sequence[str]) -> tuple[bool, str]:
    """A step needs every earlier step passed for the same skill and body."""
    order = [STEP_GRIP, STEP_QUICK, STEP_HARD]
    if step == STEP_SCORED:
        return False, "scored seeds run only through the phase B path"
    if step not in order:
        return False, f"unknown step {step!r}"
    idx = order.index(step)
    missing = [s for s in order[:idx] if s not in passed_steps]
    if missing:
        return False, f"step {step} needs step {missing[0]} passed on this body first"
    return True, ""


def ladder_steps_ready(state_doc: Mapping[str, Any] | None, skills: Sequence[str],
                       required_cards: Sequence[str]) -> bool:
    """True when every skill passed steps 1 and 2 on every required body card."""
    passed = (state_doc or {}).get("passed") if isinstance(state_doc, Mapping) else None
    if not isinstance(passed, Mapping) or not required_cards:
        return False
    for skill in skills:
        for card in required_cards:
            steps = passed.get(f"{card}|{skill}") or []
            if "1" not in steps or "2" not in steps:
                return False
    return True


def validate_go_file(doc: Any, known_skills: Sequence[str],
                     defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate the hand-written go file: passed skills and candidate/fallback bodies."""
    errors: list[str] = []
    skills: list[str] = []
    bodies: dict[str, Any] = {}
    defaults = defaults or {}
    if not isinstance(doc, Mapping):
        return {"valid": False, "errors": ["go file must be a mapping"], "skills": [], "bodies": {}}
    raw_skills = doc.get("skills")
    if isinstance(raw_skills, Mapping):
        for name, value in raw_skills.items():
            if bool(value.get("passed", value) if isinstance(value, Mapping) else value):
                skills.append(str(name))
    elif isinstance(raw_skills, (list, tuple)):
        skills = [str(s) for s in raw_skills if s]
    else:
        errors.append("skills must be a list or mapping")
    if not skills:
        errors.append("skills must list at least one passed skill")
    unknown = [s for s in skills if s not in known_skills]
    if unknown:
        errors.append(f"unknown skills: {', '.join(unknown)}")
    raw_bodies = doc.get("bodies")
    if not isinstance(raw_bodies, Mapping):
        errors.append("bodies must be a mapping with joint and separate")
        raw_bodies = {}
    for kind in BODY_KINDS:
        entry = raw_bodies.get(kind)
        default_kind = defaults.get(kind) if isinstance(defaults.get(kind), Mapping) else {}
        cand_card = str(default_kind.get("card") or "")
        base_card = str(default_kind.get("fallback_card") or "")
        base_ckpt = str(default_kind.get("fallback_checkpoint") or "")
        if isinstance(entry, str) and entry.strip():
            entry = {"checkpoint": entry.strip()}
        if not isinstance(entry, Mapping):
            errors.append(f"bodies.{kind} must give a checkpoint")
            continue
        ckpt = entry.get("checkpoint")
        if not isinstance(ckpt, str) or not ckpt.strip():
            errors.append(f"bodies.{kind}.checkpoint must be a non-empty string")
        card = str(entry.get("card") or cand_card)
        if not card:
            errors.append(f"bodies.{kind}.card is required")
        fallback = entry.get("fallback")
        if fallback is None:
            fallback_doc = {"card": base_card, "checkpoint": base_ckpt}
        elif isinstance(fallback, str) and fallback.strip():
            fallback_doc = {"card": base_card, "checkpoint": fallback.strip()}
        elif isinstance(fallback, Mapping):
            fallback_doc = {
                "card": str(fallback.get("card") or base_card),
                "checkpoint": fallback.get("checkpoint") or base_ckpt,
            }
        else:
            errors.append(f"bodies.{kind}.fallback must give a checkpoint")
            fallback_doc = {"card": base_card, "checkpoint": base_ckpt}
        if not fallback_doc["card"] or not isinstance(fallback_doc["checkpoint"], str) \
                or not fallback_doc["checkpoint"].strip():
            errors.append(f"bodies.{kind} needs a fallback card and checkpoint")
        bodies[kind] = {
            "candidate": {"card": card, "checkpoint": str(ckpt or "").strip()},
            "fallback": fallback_doc,
        }
    return {
        "valid": not errors,
        "errors": errors,
        "skills": sorted(set(skills)),
        "bodies": bodies if not errors else {},
    }


def go_skills_normalized(doc: Any, known_skills: Sequence[str],
                         defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return validate_go_file(doc, known_skills, defaults)


def select_b2_body(b1_doc: Mapping[str, Any] | None, kind: str,
                   go_bodies: Mapping[str, Any]) -> dict[str, Any]:
    """Candidate body when it met its goals in B1, else the fallback body."""
    entry = go_bodies.get(kind) or {}
    candidate = entry.get("candidate") or {}
    fallback = entry.get("fallback") or {}
    body_result = ((b1_doc or {}).get("bodies") or {}).get(kind) if isinstance(b1_doc, Mapping) else None
    met = bool(isinstance(body_result, Mapping) and body_result.get("goals_met") is True)
    chosen = dict(candidate if met else fallback)
    not_measured = list((body_result or {}).get("not_measured") or []) \
        if isinstance(body_result, Mapping) else []
    basis = str((body_result or {}).get("decision_basis") or "all goals") \
        if isinstance(body_result, Mapping) else "all goals"
    if not_measured and "not measured" not in basis:
        basis = f"measured goals only (not measured: {', '.join(not_measured)})"
    return {**chosen, "kind": kind, "used_candidate": met, "not_measured": not_measured,
            "decision_basis": basis}


def _rate(row: Any, key: str = "reached_rate") -> float | None:
    if not isinstance(row, Mapping):
        return None
    if key in row:
        return _num(row.get(key))
    return _num(row.get("success_rate"))


def _speed_cell(speed_doc: Mapping[str, Any] | None, key: str) -> Mapping[str, Any] | None:
    if not isinstance(speed_doc, Mapping):
        return None
    cells = speed_doc.get("cells")
    if isinstance(cells, Mapping) and isinstance(cells.get(key), Mapping):
        return cells[key]
    return None


def evaluate_b1_body(kind: str, body_scenarios: Mapping[str, Any] | None,
                     terrain_cells: Mapping[str, Any] | None, speed_doc: Mapping[str, Any] | None,
                     config: Mapping[str, Any], *, skipped_tests: Sequence[str] = ()) -> dict[str, Any]:
    """Check one candidate body against the box goals: speed, standing, reach and falls."""
    cfg = config["b1"]
    goals: dict[str, dict[str, Any]] = {}
    for key, threshold in (cfg.get("speed_checks") or {}).items():
        cell = _speed_cell(speed_doc, key)
        value = _num((cell or {}).get("mean"))
        goals[f"speed:{key}"] = {
            "value": value, "goal": float(threshold),
            "measured": value is not None, "met": bool(value is not None and value >= float(threshold)),
        }
    drift = speed_doc.get("standing_drift") if isinstance(speed_doc, Mapping) else None
    drift_value = _num((drift or {}).get("mean_m"))
    goals["standing_drift"] = {
        "value": drift_value, "goal": float(cfg["standing_drift_max_m"]),
        "measured": drift_value is not None,
        "met": bool(drift_value is not None and drift_value <= float(cfg["standing_drift_max_m"])),
    }
    reach = speed_doc.get("reach") if isinstance(speed_doc, Mapping) else None
    reach_share = _num((reach or {}).get("share"))
    scenarios = body_scenarios if isinstance(body_scenarios, Mapping) else {}
    terrain = terrain_cells if isinstance(terrain_cells, Mapping) else {}
    skipped = {str(v) for v in skipped_tests}
    if kind == "joint":
        for name, threshold in (cfg.get("v6_goals") or {}).items():
            if name in terrain:
                value = _rate(terrain.get(name))
            elif name in scenarios or name == "walking_reach":
                value = _rate(scenarios.get(name))
            else:
                value = None
            if "stairs" in skipped and name not in scenarios:
                goals[name] = {"value": None, "goal": float(threshold), "measured": False,
                               "skipped": True, "met": None}
                continue
            goals[name] = {
                "value": value, "goal": float(threshold),
                "measured": value is not None, "met": bool(value is not None and value >= float(threshold)),
            }
    else:
        reference = cfg.get("s26_separate_reference") or {}
        drop = float(cfg["separate_max_drop_vs_s26"])
        for name, ref in reference.items():
            row = terrain.get(name) if name in terrain else scenarios.get(name)
            value = _rate(row)
            floor = float(ref) - drop
            if "stairs" in skipped and name not in scenarios:
                goals[name] = {"value": None, "reference_s26": float(ref), "goal": floor,
                               "measured": False, "skipped": True, "met": None}
                continue
            goals[name] = {
                "value": value, "reference_s26": float(ref), "goal": floor,
                "measured": value is not None, "met": bool(value is not None and value >= floor),
            }
    no_fall_min = float(cfg["no_fall_min"])
    no_fall_rows: list[tuple[str, float | None]] = []
    for name in sorted(set(scenarios) | set(terrain)):
        row = scenarios.get(name) if name in scenarios else terrain.get(name)
        no_fall_rows.append((str(name), _num((row or {}).get("no_fall_rate")) if isinstance(row, Mapping) else None))
    for name, value in no_fall_rows:
        goals[f"no_fall:{name}"] = {
            "value": value, "goal": no_fall_min,
            "measured": value is not None, "met": bool(value is not None and value >= no_fall_min),
        }
    if reach_share is not None:
        goals["speed_test:reach"] = {"value": reach_share, "measured": True, "goal": None, "met": True}
    else:
        goals["speed_test:reach"] = {"value": None, "measured": False, "goal": None, "met": False}
    skipped_goals = [name for name, entry in goals.items() if entry.get("skipped")]
    missed = [name for name, entry in goals.items()
              if not entry.get("skipped") and not entry["met"]]
    measured_goals = [name for name, entry in goals.items()
                      if not entry.get("skipped") and entry["measured"]]
    basis = "measured goals only" if skipped_goals else "all goals"
    return {"kind": kind, "goals": goals, "goals_met": not missed, "missed_goals": missed,
            "not_measured": skipped_goals, "measured_goals": len(measured_goals),
            "decision_basis": basis + (f" (not measured: {', '.join(skipped_goals)})"
                                       if skipped_goals else "")}


def b1_overall(bodies: Mapping[str, Any]) -> dict[str, Any]:
    met = bool(bodies and all(bool(v.get("goals_met")) for v in bodies.values()))
    return {"goals_met": met, "bodies": dict(bodies)}


def speed_loss_pauses(baseline_units_per_hour: float | None, current_units_per_hour: float | None,
                      loss_fraction: float) -> bool:
    """More than the allowed share of speed lost pauses training until ladder steps 1 and 2 are done."""
    base = _num(baseline_units_per_hour)
    cur = _num(current_units_per_hour)
    if base is None or cur is None or base <= 0.0:
        return False
    return cur < base * (1.0 - float(loss_fraction))


def training_decision(history: Sequence[Mapping[str, Any]], elapsed_h: float, time_limit_h: float,
                      config: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the training stop table to the measured history (last entry is newest)."""
    cfg = config["training"]
    rows = list(history or [])
    if not rows:
        return {"action": "go_on", "reason": "no speed reading yet"}
    last = rows[-1]
    speed = _num(last.get("speed_mps"))
    reach = _num(last.get("reach_normal_rate"))
    falls = _num(last.get("fall_rate"))
    if reach is not None and reach < float(cfg["reach_stop_below"]):
        return {"action": "stop_lane", "reason": f"reach {reach:.3f} below {cfg['reach_stop_below']}",
                "keep_last_good": True}
    if falls is not None and falls > float(cfg["falls_stop_above"]):
        return {"action": "stop_lane", "reason": f"falls {falls:.3f} above {cfg['falls_stop_above']}",
                "keep_last_good": True}
    if len(rows) >= 2:
        prev_speed = _num(rows[-2].get("speed_mps"))
        if (speed is not None and prev_speed is not None
                and speed >= float(cfg["goal_speed_mps"])
                and prev_speed >= float(cfg["goal_speed_mps"])
                and reach is not None and reach >= float(cfg["reach_min_for_goal"])):
            return {"action": "goal_met", "reason": "speed goal met twice in a row with reach kept"}
    if float(elapsed_h) >= 0.5 * float(time_limit_h) and speed is not None:
        prev_speed = _num(rows[-2].get("speed_mps")) if len(rows) >= 2 else None
        not_rising = prev_speed is None or speed <= prev_speed
        if speed < float(cfg["half_time_min_speed_mps"]) and not_rising:
            return {"action": "stop_lane", "reason": "half time below speed floor and not rising",
                    "keep_last_good": True}
    return {"action": "go_on", "reason": "no stop rule matched"}
