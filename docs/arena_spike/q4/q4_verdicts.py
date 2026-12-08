"""PLAN-definition HELD for Q4 (the Q3 tag is kept as HELD_Q3).

PLAN.md section 0: "cube rises 8 cm or more and stays within 1 cm of the pad midpoint for 1 s". The Q3 tag
(`verdicts.trial_tags`) checks the 1 cm radius at ONE row and requires a z-stability window
(`pick_z >= best_z - 0.01`), which denied HELD to every rung-2 variant that carried the cube ~10 cm at 1.7-2.7 mm
from the pad midpoint but had a noisy height window (box 1204613, status/watch.md D6).

This module computes the PLAN reading from the trace rows and adds it next to the unchanged Q3 tag:

* rise: the cube's z rise over the lift >= 0.08 m;
* for the last 1 s (20 rows at 0.05 s) after the 8 cm rise was reached, every row's cube-centre-to-pad-midpoint
  distance must be <= 0.01 m (the pad midpoint uses the same measured 0.0636 m face offset as the Q3 parser);
* contact is a precondition ONLY when contact data exist; otherwise the trial records ``contact_state:
  "NOT MEASURED"`` and HELD is decided on kinematics alone.

`trial_tags()` returns the Q3 tags with HELD renamed HELD_Q3 plus the new HELD; the driver and the offline
re-verdict both use it, so a box run and the offline table cannot diverge.
"""

from __future__ import annotations

DT_CONTROL_S = 0.05
PAD_FACE_OFFSET_M = 0.0636  # MEASURED: TCP ahead of the pad body origins along the approach axis (q3 driver)
HELD_RISE_M = 0.08
HELD_RADIUS_M = 0.01
HELD_STABLE_S = 1.0


def rot_axis(q, axis: int):
    """World direction of an eef-frame axis from an (x, y, z, w) quaternion (same formula as q3_arena_driver)."""
    x, y, z, w = q
    if axis == 0:
        return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    return (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))


def pad_mid_dist(row: dict):
    """Cube centre to true pad midpoint at one trace row (None when the row cannot say)."""
    if not (row.get("pad_w") and len(row["pad_w"]) == 2 and row.get("pick_xy")):
        return None
    mid = [(row["pad_w"][0][i] + row["pad_w"][1][i]) / 2.0 for i in range(3)]
    q = row.get("eef_quat_xyzw") or row.get("eef_quat_wxyz")
    if not q:
        return None
    approach = rot_axis(q, 0)
    true_mid = [mid[i] + PAD_FACE_OFFSET_M * approach[i] for i in range(3)]
    return (sum((a - b) ** 2 for a, b in zip(
        [row["pick_xy"][0], row["pick_xy"][1], row["pick_z"]], true_mid))) ** 0.5


def held_metrics(close_rows: list[dict], lift_rows: list[dict]) -> dict:
    """The PLAN HELD evidence for one attempt, from its close and lift/top rows."""
    if not close_rows or not lift_rows:
        return {"held": False, "reason": "no close or lift rows"}
    z0 = float(close_rows[-1]["pick_z"])
    top = max(float(r["pick_z"]) for r in lift_rows)
    risen = [r for r in lift_rows if float(r["pick_z"]) - z0 >= HELD_RISE_M]
    need = round(HELD_STABLE_S / DT_CONTROL_S)  # 20 rows = 1 s
    # PLAN: during the last second of the lift the cube is up >= 8 cm and stays within 1 cm of the pad midpoint.
    window = lift_rows[-need:] if len(lift_rows) >= need else lift_rows
    dists = [d for d in (pad_mid_dist(r) for r in window) if d is not None]
    out = {"cube_rise_m": round(top - z0, 6), "rows_after_8cm": len(risen),
           "window_rows": len(window), "window_expected_rows": need,
           "window_min_rise_m": round(min(float(r["pick_z"]) - z0 for r in window), 6) if window else None,
           "window_dist_max_m": round(max(dists), 6) if dists else None}
    if top - z0 < HELD_RISE_M:
        out.update({"held": False, "reason": f"cube rise {out['cube_rise_m']:.3f} m < {HELD_RISE_M} m"})
    elif len(lift_rows) < need:
        out.update({"held": False,
                    "reason": f"only {len(lift_rows)} lift rows (< {need} rows = {HELD_STABLE_S} s)"})
    elif not dists or max(dists) > HELD_RADIUS_M:
        out.update({"held": False,
                    "reason": f"pad-midpoint distance {out['window_dist_max_m']} m > {HELD_RADIUS_M} m in the 1 s "
                              f"window"})
    else:
        out.update({"held": True, "reason": "cube rose >= 8 cm and stayed within 1 cm of the pad midpoint for the "
                                           "last 1 s"})
    return out


def contact_state(trial: dict) -> str:
    contact = trial.get("contact") or {}
    if not contact.get("available"):
        return "NOT MEASURED"
    return "measured"


def trial_tags(trial: dict) -> list[str]:
    """Q3 tags (HELD renamed HELD_Q3) plus the PLAN-definition HELD."""
    import verdicts as V

    tags = ["HELD_Q3" if tag == "HELD" else tag for tag in V.trial_tags(trial)]
    lift = trial.get("lift") or {}
    held = bool(lift.get("held_window_ok"))
    if held and contact_state(trial) == "measured" and not ((trial.get("contact") or {}).get(
            "close_frames_with_contact")):
        held = False  # contact data exist and show none: the pinch is not established
    if held:
        tags.append("HELD")
    return tags
