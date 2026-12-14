"""Q4 ladder branch rules — pure functions, unit-tested on the laptop (PLAN.md section 4, CONTRACT 3.6).

Inputs are per-variant trial lists as the driver derives them from the trace: each trial carries ``rise_mm`` (the
end-effector rise during the close, signed; + = the arm rose), ``tags`` (``verdicts.trial_tags``), ``held`` and, when
the trace carries the lift rows, ``cube_slip_m`` (the cube's largest horizontal move during the lift). A variant is
"HELD in n of 3" by counting trials with the HELD tag. The HELD definition is PLAN.md section 0 ("cube rises 8 cm or
more and stays within 1 cm of the pad midpoint for 1 s"), which is exactly ``verdicts.HELD_RISE_M = 0.08``,
``verdicts.HELD_RADIUS_M = 0.01``, ``verdicts.HELD_STABLE_S = 1.0`` (pinned by a test).

"Rise" for a variant is the MEAN over its trials (logged in DECISIONS.md; the Q3 E-series used the max). Every rule
returns ``{"decision", "next", "adopt", "reason", "evidence"}``; the driver logs and persists it. A result no rule
covers is ``STOP_UNCOVERED`` — the driver stops and reports, it does not improvise.

Thresholds are constants so a change is visible in review:

* ``MAJORITY_3 = 2``       HELD in 2 of 3 is a hold (PLAN "2 of 3").
* ``RISE_LOW_MM = 5``      "rise under 5 mm" (rung 1 follow-ups, rung 2 hold fix, rung 3 entry).
* ``RISE_HIGH_MM = 15``    "still rise 15 mm or more" (rung 2 branch 3).
* ``K0_STABLE_MM = 10``    K0 must reproduce the rise (>= 10 mm) or the failure is not stable.
* ``SLIP_LIFT_M = 0.01``   a BLOCKED trial whose cube also slid >= 1 cm during the lift is "BLOCKED but slipping".
* ``ACCEPT_HELD = 5`` of ``ACCEPT_TRIALS = 10`` is the rung-4 gate.
"""

from __future__ import annotations

MAJORITY_3 = 2
RISE_LOW_MM = 5.0
RISE_HIGH_MM = 15.0
K0_STABLE_MM = 10.0
SLIP_LIFT_M = 0.01
ACCEPT_TRIALS = 10
ACCEPT_HELD = 5
RUNGR_HOLD = 5
RUNGR_TRIALS = 10

RUNG1_SINGLES = ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
# COORDINATOR UPDATE 2026-12-07: K0 = as_run (the real control), K0z/K3z = the plan's literal zero hold.
# The plan's "K0 under 10 mm is unstable" stop applies to K0 (as_run); a low K0z/K3z is a reported finding.
# Any rung-2 variant under 5 mm AND HELD >= 2/3 is adopted, preferring K1/K2, then HELD count, then lowest rise.
RUNG2_NAMES = ["K0", "K0z", "K1", "K2", "K3", "K3z"]
RUNG2_ADOPT_PREFERRED = ("K1", "K2")
RUNG1_PRIORITY_TAGS = ("PENETRATION", "EXPELLED", "BLOCKED")


# --- trial/variant reading helpers ----------------------------------------------------------------------------
def trial_rise(trial: dict):
    for key in ("rise_mm", "eef_rise_mm"):
        value = (trial or {}).get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def trial_tags(trial: dict) -> list[str]:
    tags = (trial or {}).get("tags")
    return list(tags) if tags is not None else []


def trials_of(series: dict, name: str) -> list[dict]:
    return list((series.get(name) or {}).get("trials") or [])


def available(series: dict, name: str, expected: int | None = None) -> bool:
    """A variant feeds a rule only when it is present, complete and not NOT RUN.

    Completeness is ``len(trials) == attempts`` (the driver also marks a short run NOT RUN; this is the second gate).
    ``expected`` overrides the variant's own attempt count (ACCEPT10 = 10).
    """
    entry = series.get(name) or {}
    if not entry or entry.get("not_run") or entry.get("readback_failed"):
        return False
    trials = entry.get("trials") or []
    if not trials:
        return False
    want = expected if expected is not None else entry.get("attempts")
    return want is None or len(trials) == int(want)


def held_of(series: dict, name: str) -> int:
    entry = series.get(name) or {}
    if not available(series, name):
        return 0
    if entry.get("held") is not None:
        return int(entry["held"])
    return sum(1 for t in trials_of(series, name) if "HELD" in trial_tags(t))


def stats(trials: list[dict]) -> dict:
    rises = [r for r in (trial_rise(t) for t in trials) if r is not None]
    tags: dict[str, int] = {}
    for trial in trials:
        for tag in trial_tags(trial):
            tags[tag] = tags.get(tag, 0) + 1
    out = {"n": len(trials), "held": sum(1 for t in trials if "HELD" in trial_tags(t)),
           "tags": tags, "mean_mm": None, "max_mm": None, "min_mm": None,
           "range_mm": None}
    if rises:
        out.update({"mean_mm": round(sum(rises) / len(rises), 3), "max_mm": round(max(rises), 3),
                    "min_mm": round(min(rises), 3), "range_mm": round(max(rises) - min(rises), 3)})
    return out


def variant_stats(series: dict, name: str) -> dict:
    entry = series.get(name) or {}
    out = stats(trials_of(series, name))
    out["available"] = available(series, name)
    out["held"] = held_of(series, name)
    if entry.get("not_run") or entry.get("readback_failed"):
        out["reason"] = entry.get("reason") or entry.get("readback_error")
    return out


def _is_hold(held: int, majority: int = MAJORITY_3) -> bool:
    return held >= majority


def _result(decision: str, next_step: str | None, adopt: str | None, reason: str, **evidence) -> dict:
    return {"decision": decision, "next": next_step, "adopt": adopt, "reason": reason,
            "evidence": evidence}


# --- rung 1 ----------------------------------------------------------------------------------------------------
def _classify_failure(series: dict) -> dict:
    """Dominant failure kind from G8's trials first, then the whole series, in the PLAN's priority order."""
    def counts(trials):
        out = dict.fromkeys(RUNG1_PRIORITY_TAGS, 0)
        for trial in trials:
            for tag in trial_tags(trial):
                if tag in out:
                    out[tag] += 1
        return out

    g8 = counts(trials_of(series, "G8"))
    everything = counts([t for name in series for t in trials_of(series, name)])
    source = "G8"
    chosen = g8
    if not any(g8.values()):
        source = "all"
        chosen = everything
    kind = next((tag for tag in RUNG1_PRIORITY_TAGS if chosen.get(tag)), "NONE")
    if kind == "BLOCKED":
        slipping = [t for t in trials_of(series, "G8") if "BLOCKED" in trial_tags(t)]
        if not slipping:
            slipping = [t for name in series for t in trials_of(series, name)
                        if "BLOCKED" in trial_tags(t)]
        # A missing slip measurement counts as slipping: the BLOCKED branch is the only BLOCKED branch the PLAN
        # pre-registers, and the trace is required to carry the live cube position (CONTRACT 3.4).
        kind = "BLOCKED" if any((t.get("cube_slip_m") is None or float(t.get("cube_slip_m")) > SLIP_LIFT_M)
                                for t in slipping) else "NONE"
    return {"kind": kind, "source": source, "g8_counts": g8, "all_counts": everything}


def rung1_decision(series: dict) -> dict:
    """Rules 1-4 after G0..G8 (PLAN rung 1 branches)."""
    evidence = {name: variant_stats(series, name) for name in ["G0", *RUNG1_SINGLES, "G8"]}
    if not available(series, "G0"):
        return _result("STOP", "stop", None,
                       "G0 (the rung-1 control) did not run: no physics baseline, stopping", variants=evidence)
    if _is_hold(held_of(series, "G0")):
        return _result("GOTO_RUNG2", "rung2", "G0",
                       f"G0 HELD {held_of(series, 'G0')}/3: gripper physics is fine; the bug is in the controller, "
                       f"the pose or the timing", variants=evidence)
    winners = [name for name in RUNG1_SINGLES
               if available(series, name) and _is_hold(held_of(series, name))]
    if winners:
        def _rise_key(n):
            mean = stats(trials_of(series, n))["mean_mm"]
            return -mean if mean is not None else 0.0

        # N2: rank order for the driver; the driver tries them in order because a winner whose only knob is
        # rigid-only (G1's close_ramp_s) cannot be carried into rung 2 and must not pre-empt an expressible one.
        candidates = sorted(winners, key=lambda n: (held_of(series, n), _rise_key(n),
                                                    -RUNG1_SINGLES.index(n)), reverse=True)
        best = candidates[0]
        return _result("GOTO_RUNG2", "rung2", best,
                       f"{best} HELD {held_of(series, best)}/3 while G0 did not: that physics fix stands; adopt it",
                       variants=evidence, winners=winners, candidates=candidates)
    if not available(series, "G8"):
        return _result("STOP_UNCOVERED", "stop", None,
                       "G0 and G1..G8 did not hold and G8 did not run: the failure cannot be classified",
                       variants=evidence)
    if _is_hold(held_of(series, "G8")):
        return _result("RUN_LEAVE_ONE_OUT", "rung1_loo", "G8",
                       f"only G8 HELD {held_of(series, 'G8')}/3: run leave-one-out over its seven knobs",
                       variants=evidence, loo=["G8-" + k for k in RUNG1_SINGLES])
    failure = _classify_failure(series)
    kind = failure["kind"]
    if kind == "PENETRATION":
        return _result("RUN_EXTRA", "G2_10mm", None,
                       "nothing held and PENETRATION dominates: check the collider shapes and rerun pad boxes at "
                       "10 mm", variants=evidence, failure=failure, extras=["G2_10mm"])
    if kind == "EXPELLED":
        return _result("RUN_EXTRA", "G2G3", None,
                       "nothing held and EXPELLED dominates: log the normals and rerun pad boxes with friction 2.0",
                       variants=evidence, failure=failure, extras=["G2G3"])
    if kind == "BLOCKED":
        return _result("RUN_EXTRA", "G34x10", None,
                       "nothing held and BLOCKED with the cube slipping: friction and gripper x10, then a half-speed "
                       "lift", variants=evidence, failure=failure, extras=["G34x10", "G34x10_half"])
    return _result("GOTO_RUNGR", "rungR", None,
                   "nothing held, including G8, and no pre-registered tag explains it: reference check on the stack",
                   variants=evidence, failure=failure)


def rung1_can_stop_early(series: dict) -> bool:
    """Rule 1 has priority, so once G0 holds 2 of 3 no later rung-1 variant can change the adoption."""
    return available(series, "G0") and _is_hold(held_of(series, "G0"))


def rung1_after_extra(series: dict, kind: str) -> dict:
    """Result of the extras the failure classification asked for (at most two, PLAN rung 1)."""
    names = {"PENETRATION": ["G2_10mm"], "EXPELLED": ["G2G3"],
             "BLOCKED": ["G34x10", "G34x10_half"]}.get(kind, [])
    evidence = {name: variant_stats(series, name) for name in names}
    for name in names:
        if available(series, name) and _is_hold(held_of(series, name)):
            return _result("GOTO_RUNG2", "rung2", name,
                           f"{name} HELD {held_of(series, name)}/3 after the {kind} branch: adopt it",
                           variants=evidence)
    return _result("GOTO_RUNGR", "rungR", None,
                   f"the {kind} extras ({names or 'none'}) did not hold: reference check on the stack",
                   variants=evidence)


def rung1_loo_decision(series: dict) -> dict:
    """Which knobs G8 does not need (their removal still holds), or adopt G8 when none can be dropped."""
    removable = [k for k in RUNG1_SINGLES
                 if available(series, "G8-" + k) and _is_hold(held_of(series, "G8-" + k))]
    evidence = {("G8-" + k): variant_stats(series, "G8-" + k) for k in RUNG1_SINGLES}
    if removable:
        return _result("RUN_VERIFY_MIN", "G8_min", "G8",
                       f"G8 without {removable} still holds: verify the union of the remaining knobs once",
                       variants=evidence, remove=removable)
    return _result("GOTO_RUNG2", "rung2", "G8",
                   "no single knob can be removed from G8 without losing the hold: adopt G8 unchanged",
                   variants=evidence)


def rung1_min_decision(series: dict) -> dict:
    evidence = {"G8": variant_stats(series, "G8"), "G8_min": variant_stats(series, "G8_min")}
    if available(series, "G8_min") and _is_hold(held_of(series, "G8_min")):
        return _result("GOTO_RUNG2", "rung2", "G8_min",
                       f"G8_min HELD {held_of(series, 'G8_min')}/3: adopt the smallest knob set",
                       variants=evidence)
    return _result("GOTO_RUNG2", "rung2", "G8",
                   "G8_min did not hold: adopt G8 rather than the reduced set", variants=evidence)


# --- rung 2 ----------------------------------------------------------------------------------------------------
def _rung2_key(series: dict, name: str):
    stat = stats(trials_of(series, name))
    return (1 if name in RUNG2_ADOPT_PREFERRED else 0, held_of(series, name),
            -(stat["mean_mm"] if stat["mean_mm"] is not None else 1e9),
            -RUNG2_NAMES.index(name))


def rung2_decision(series: dict, g0_held: bool) -> dict:
    """PLAN rung 2 branches in order, with the coordinator's 2026-12-07 redefinition of the K variants."""
    evidence = {name: variant_stats(series, name) for name in RUNG2_NAMES}
    if not available(series, "K0"):
        return _result("STOP", "stop", None,
                       "K0 (the as_run control) did not run: no reproduction to test", variants=evidence)
    k0 = stats(trials_of(series, "K0"))
    if k0["mean_mm"] is None:
        return _result("STOP", "stop", None, "K0 produced no rise measurement", variants=evidence)
    if k0["mean_mm"] < K0_STABLE_MM:
        return _result("STOP", "stop", None,
                       f"K0 mean rise {k0['mean_mm']:.1f} mm < {K0_STABLE_MM:.0f} mm: the 21-26 mm rise does not "
                       f"reproduce, so the failure is not stable; spread {k0['min_mm']}-{k0['max_mm']} mm",
                       variants=evidence, k0=k0)
    def _mean(name):
        value = stats(trials_of(series, name))["mean_mm"]
        return value if value is not None else 1e9

    fixes = [name for name in RUNG2_NAMES
             if available(series, name) and _mean(name) < RISE_LOW_MM
             and _is_hold(held_of(series, name))]
    if fixes:
        best = max(fixes, key=lambda n: _rung2_key(series, n))
        return _result("GOTO_RUNG4", "rung4", best,
                       f"{best} mean rise {stats(trials_of(series, best))['mean_mm']:.1f} mm and HELD "
                       f"{held_of(series, best)}/3: the hold was the bug",
                       variants=evidence, fixes=fixes)
    high = [name for name in ("K1", "K2")
            if available(series, name) and _mean(name) < 1e9 and _mean(name) >= RISE_HIGH_MM]
    if len(high) == 2 and g0_held:
        return _result("RUN_EXTRA", "K_absIK", None,
                       f"K1 and K2 still rise {stats(trials_of(series, 'K1'))['mean_mm']:.1f} / "
                       f"{stats(trials_of(series, 'K2'))['mean_mm']:.1f} mm with G0 holding: run absolute-mode IK "
                       f"if the action config supports it, then stop and report",
                       variants=evidence, then="STOP", extras=["K_absIK"])
    gone = [name for name in ("K1", "K2")
            if available(series, name) and _mean(name) < RISE_LOW_MM]
    if gone:
        best = max(gone, key=lambda n: (held_of(series, n), -_mean(n), -("K1", "K2").index(n)))
        return _result("GOTO_RUNG3", "rung3", best,
                       f"{best} removed the rise but HELD only {held_of(series, best)}/3: pose and timing are next",
                       variants=evidence)
    numbers = {name: (stats(trials_of(series, name))["mean_mm"], held_of(series, name))
               for name in RUNG2_NAMES}
    return _result("STOP_UNCOVERED", "stop", None,
                   f"K1/K2 fell in no pre-registered branch (mean rise, held): {numbers}; g0_held={g0_held}",
                   variants=evidence)


def rung2_after_absik(series: dict) -> dict:
    evidence = {"K_absIK": variant_stats(series, "K_absIK")}
    entry = series.get("K_absIK") or {}
    if entry.get("not_run") or entry.get("readback_failed"):
        return _result("STOP", "stop", None,
                       f"K_absIK {entry.get('reason') or entry.get('readback_error')}: absolute-mode IK not supported "
                       f"or not runnable; stopping as the plan says", variants=evidence)
    held = held_of(series, "K_absIK")
    stat = stats(trials_of(series, "K_absIK"))
    return _result("STOP", "stop", None,
                   f"K_absIK ran: HELD {held}/3, mean rise {stat['mean_mm']} mm. The plan says report and stop here",
                   variants=evidence)


# --- rung 3 ----------------------------------------------------------------------------------------------------
def rung3_decision(series: dict, names: list[str]) -> dict:
    evidence = {name: variant_stats(series, name) for name in names}
    usable = [name for name in names if available(series, name)]
    if not usable:
        return _result("STOP_UNCOVERED", "stop", None,
                       "no rung-3 variant ran (mount z may be NOT SUPPORTED): nothing to compare",
                       variants=evidence)
    def _mean3(n):
        value = stats(trials_of(series, n))["mean_mm"]
        return value if value is not None else 1e9

    best = max(usable, key=lambda n: (held_of(series, n), -_mean3(n), -names.index(n)))
    stat = stats(trials_of(series, best))
    return _result("GOTO_RUNG4", "rung4", best,
                   f"{best} is the best rung-3 variant: HELD {held_of(series, best)}/{stat['n']}, mean rise "
                   f"{stat['mean_mm']} mm", variants=evidence)


# --- rung 4 ----------------------------------------------------------------------------------------------------
def rung4_decision(held: int, trials: int) -> dict:
    if trials != ACCEPT_TRIALS:
        return _result("ACCEPT_FAIL", "stop", None,
                       f"acceptance run incomplete: {trials} of {ACCEPT_TRIALS} attempts; the gate is 5 of 10, so a "
                       f"partial run is a failed acceptance, not an uncovered result",
                       held=held, trials=trials)
    if held >= ACCEPT_HELD:
        return _result("ACCEPT_PASS", "post_acceptance", None,
                       f"HELD {held}/{trials} >= {ACCEPT_HELD}: acceptance passed",
                       held=held, trials=trials)
    return _result("ACCEPT_FAIL", "stop", None,
                   f"HELD {held}/{trials} < {ACCEPT_HELD}: acceptance failed", held=held, trials=trials)


# --- rung R ----------------------------------------------------------------------------------------------------
def rungr_decision(held: int | None, trials: int | None, not_run_reason: str | None = None) -> dict:
    if not_run_reason:
        return _result("STOP_UNCOVERED", "stop", None,
                       f"REF_LAB NOT AVAILABLE: {not_run_reason}. The plan's reference check cannot run; STOP and "
                       f"report", not_run_reason=not_run_reason)
    if trials != RUNGR_TRIALS:
        return _result("STOP_UNCOVERED", "stop", None,
                       f"REF_LAB ran {trials} attempts, not {RUNGR_TRIALS}", held=held, trials=trials)
    if (held or 0) >= RUNGR_HOLD:
        return _result("REF_STACK_FINE", "stop", None,
                       f"REF_LAB HELD {held}/{trials}: the stack is fine, our asset/collider/gripper setup is wrong; "
                       f"continue rung 1 deeper", held=held, trials=trials)
    return _result("REF_STACK_PROBLEM", "stop", None,
                   f"REF_LAB HELD {held}/{trials} < {RUNGR_HOLD}: the stack is the problem; go to Track B item 4 "
                   f"(W2a revival)", held=held, trials=trials)
