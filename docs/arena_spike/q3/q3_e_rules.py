"""E-series outcome rules (pre-registered) — pure logic, unit-tested on CPU.

Inputs are per-variant summaries derived from the recorder trace: each trial carries the end-effector rise during
the close (`eef_rise_mm`), the HELD tag, finger separation and cube displacement. The rules are applied in the
order the brief gives them; the driver only performs the actions returned here.

R4  E4 rise < 10 mm: Stage A does not repeat -> stop, report the spread and the box difference.
R5  E5 rise < 5 mm and HELD in >= 2 of 3 -> the cube size interacts with the wedge (H1 support); continue.
    E5 rise >= 15 mm -> the wedge is not the primary cause; weight E0/E3 and the stack bisect.
R1  E0 rise >= 10 mm with no cube -> arm/controller effect; screen arm gains x3 and x10 (no cube) until the rise
    is below 5 mm, then repeat with the cube at that setting at offsets 0 and -0.012.
R2  E0 < 5 mm, E4 >= 15 mm, E2 < 5 mm -> the wedge is confirmed; pad-box offsets 0/-0.012/-0.019, then 10 attempts
    at the best offset.
R3  E0 < 5 mm and E2 >= 15 mm -> contact pushes the hand up even with flat pads; log normals, test a pad-friction
    override, check the cube's collision approximation.
Anything else: stop and report.
"""

from __future__ import annotations

R4_RISE_MM = 10.0
R5_LOW_MM = 5.0
E5_NOT_PRIMARY_MM = 15.0
R1_RISE_MM = 10.0
R2_LOW_MM = 5.0
E4_HIGH_MM = 15.0
ARM_SCREEN_STOP_MM = 5.0
R2_OFFSETS = (-0.012, -0.019)
R1_REPEAT_OFFSETS = (0.0, -0.012)


def rise_mm(trial: dict) -> float | None:
    value = trial.get("eef_rise_mm")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def max_rise(trials: list[dict]) -> float | None:
    values = [r for r in (rise_mm(t) for t in trials) if r is not None]
    return max(values) if values else None


def spread(trials: list[dict]) -> dict:
    values = [r for r in (rise_mm(t) for t in trials) if r is not None]
    if not values:
        return {"n": 0}
    return {"n": len(values), "min_mm": round(min(values), 2), "max_mm": round(max(values), 2),
            "range_mm": round(max(values) - min(values), 2),
            "mean_mm": round(sum(values) / len(values), 2)}


def variant_trials(series: dict, name: str) -> list[dict]:
    entry = series.get(name) or {}
    return entry.get("trials_detail") or []


def held_count(series: dict, name: str) -> int:
    entry = series.get(name) or {}
    return int(entry.get("held") or 0)


def rule_after_e4(series: dict) -> dict:
    trials = variant_trials(series, "E4")
    high = max_rise(trials)
    if high is None:
        return {"rule": "R4", "fired": False, "reason": "E4 produced no rise measurement"}
    if high < R4_RISE_MM:
        return {"rule": "R4", "fired": True, "action": "stop",
                "reason": f"E4 rise {high:.1f} mm (max of {len(trials)}) < {R4_RISE_MM:.0f} mm: Stage A does not "
                          f"repeat; stop and report the spread ({spread(trials)}) and the box difference",
                "spread": spread(trials)}
    return {"rule": "R4", "fired": False, "reason": f"E4 rise {high:.1f} mm >= {R4_RISE_MM:.0f} mm: Stage A repeats"}


def rule_after_e5(series: dict) -> dict:
    trials = variant_trials(series, "E5")
    high = max_rise(trials)
    held = held_count(series, "E5")
    if high is None:
        return {"rule": "R5", "fired": False, "tag": "R5_NO_DATA", "reason": "E5 produced no rise measurement"}
    if high < R5_LOW_MM and held >= 2:
        return {"rule": "R5", "fired": True, "tag": "R5_H1_SUPPORT",
                "reason": f"E5 rise {high:.1f} mm < {R5_LOW_MM:.0f} mm and HELD {held}/3: cube size interacts with "
                          f"the wedge (support for H1); proceed to E2 as planned"}
    if high >= E5_NOT_PRIMARY_MM:
        return {"rule": "R5", "fired": True, "tag": "R5_WEDGE_NOT_PRIMARY",
                "reason": f"E5 rise {high:.1f} mm >= {E5_NOT_PRIMARY_MM:.0f} mm: the wedge is not the primary "
                          f"cause; weight E0 and E3 (arm hold) and the stack bisect"}
    return {"rule": "R5", "fired": False, "tag": "R5_INTERMEDIATE",
            "reason": f"E5 rise {high:.1f} mm between {R5_LOW_MM:.0f} and {E5_NOT_PRIMARY_MM:.0f} mm, HELD {held}/3: "
                      f"neither branch is pre-registered; continue the fixed series and report"}


def _arm_screen_specs() -> list[dict]:
    drive = {"drive_stiffness": 1000.0, "drive_damping": 100.0, "drive_effort": 50.0}
    return [
        {"name": "A3n", "spec": {"asset": "patched", "cube": "none", "arm_drive_scale": 3.0, **drive}},
        {"name": "A10n", "spec": {"asset": "patched", "cube": "none", "arm_drive_scale": 10.0, **drive}},
    ]


def rule_after_fixed(series: dict) -> dict:
    """R1/R2/R3 in the brief's order, using the fixed six variants. Returns the action to perform, or stop."""
    e0 = max_rise(variant_trials(series, "E0"))
    e4 = max_rise(variant_trials(series, "E4"))
    e2 = max_rise(variant_trials(series, "E2"))

    if e0 is None:
        return {"rule": "NONE", "action": "stop", "reason": "E0 produced no rise measurement: cannot branch"}
    if e0 >= R1_RISE_MM:
        return {"rule": "R1", "action": "arm_hold_chain",
                "screen": _arm_screen_specs(), "stop_below_mm": ARM_SCREEN_STOP_MM,
                "repeat_offsets": list(R1_REPEAT_OFFSETS),
                "reason": f"E0 rise {e0:.1f} mm >= {R1_RISE_MM:.0f} mm with no cube: arm/controller effect, not "
                          f"cube contact; screen arm gains x3/x10 until the rise is below "
                          f"{ARM_SCREEN_STOP_MM:.0f} mm, then repeat with the cube at that setting"}
    if e2 is None or e4 is None:
        return {"rule": "NONE", "action": "stop",
                "reason": f"missing E2/E4 rise (E2={e2}, E4={e4}); stop and report"}
    if e0 < R2_LOW_MM and e4 >= E4_HIGH_MM and e2 < R2_LOW_MM:
        return {"rule": "R2", "action": "wedge_confirmed", "offsets": list(R2_OFFSETS), "best10": True,
                "reason": f"E0 {e0:.1f} mm < {R2_LOW_MM:.0f}, E4 {e4:.1f} mm >= {E4_HIGH_MM:.0f}, E2 {e2:.1f} mm "
                          f"< {R2_LOW_MM:.0f}: the wedge is confirmed; pad-box offsets {list(R2_OFFSETS)} then 10 "
                          f"attempts at the best offset"}
    if e0 < R2_LOW_MM and e2 >= E4_HIGH_MM:
        return {"rule": "R3", "action": "flat_pad_contact",
                "variant": {"name": "PF", "spec": {"asset": "padboxes", "pad_friction": 2.0,
                                                   "cube_friction": 2.0, "combine": "max",
                                                   "drive_stiffness": 1000.0, "drive_damping": 100.0,
                                                   "drive_effort": 50.0}},
                "reason": f"E0 {e0:.1f} mm < {R2_LOW_MM:.0f} and E2 {e2:.1f} mm >= {E4_HIGH_MM:.0f}: contact pushes "
                          f"the hand up even with flat pads; log normals, test a pad-friction override, check the "
                          f"cube's collision approximation"}
    return {"rule": "NONE", "action": "stop",
            "reason": f"no pre-registered rule matches (E0 {e0:.1f}, E4 {e4:.1f}, E2 {e2:.1f} mm): stop and report"}


def verdict_tag(stats: dict) -> str:
    """One stable label for verdict_E.json from the rules that fired."""
    tags = [r.get("rule") or r.get("tag") for r in stats.get("rule_events", [])]
    if stats.get("stopped_before_fixed"):
        return "STOPPED"
    if "R2" in tags:
        return "WEDGE_CONFIRMED"
    if "R3" in tags:
        return "FLAT_PAD_CONTACT"
    if "R1" in tags:
        return "ARM_CONTROLLER"
    return tags[-1] if tags else "NO_RULE"
