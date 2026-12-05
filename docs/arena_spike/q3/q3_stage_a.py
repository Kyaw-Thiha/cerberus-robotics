"""Stage A outcome rules (pre-registered) — pure logic, unit-tested on CPU.

Applied per variant, in this order:
  D. any attempt whose ACHIEVED end-of-close pad-to-cube z offset differs from the COMMANDED grasp_z_offset by more
     than 5 mm  -> stop; controller/IK finding, report it.
  A. any attempt HELD at any offset -> run 10 attempts at the best offset (most holds, then smallest |offset|), stop,
     skip Stage B.
  B. cube moved (EXPELLED or BLOCKED) but never held -> Stage B (pad boxes at the offsets that moved the cube) only
     if spend is under 4.2 h AND 4.7 USD at that point.
  C. cube never moved at any reachable offset -> stop, no Stage B.
"""

from __future__ import annotations

MISMATCH_TOL_M = 0.005
SPEND_H_LIMIT = 4.2
SPEND_USD_LIMIT = 4.7


def evaluate(trials: list[dict], *, elapsed_h: float, spent_usd: float, base_h: float, base_usd: float) -> dict:
    """Return the decision dict. ``trials`` carry commanded_offset_m, achieved_offset_m and tags."""
    def total():
        return base_h + elapsed_h, base_usd + spent_usd

    for t in trials:
        cmd = t.get("commanded_offset_m")
        ach = t.get("achieved_offset_m")
        if cmd is None or ach is None:
            continue
        if abs(float(ach) - float(cmd)) > MISMATCH_TOL_M:
            return {"rule": "D", "action": "stop",
                    "reason": f"achieved offset {ach:+.4f} m vs commanded {cmd:+.4f} m on attempt "
                              f"{t.get('trial')} of {t.get('variant')}: controller/IK finding",
                    "best_offset_m": None}

    held = [t for t in trials if "HELD" in (t.get("tags") or [])]
    if held:
        counts: dict[float, int] = {}
        for t in held:
            off = float(t.get("commanded_offset_m") or 0.0)
            counts[off] = counts.get(off, 0) + 1
        best = min(counts.items(), key=lambda kv: (-kv[1], abs(kv[0])))[0]
        return {"rule": "A", "action": "run10", "best_offset_m": best,
                "reason": f"{len(held)} held attempt(s); run 10 attempts at offset {best:+.3f} m, then stop"}

    moved = [t for t in trials if {"EXPELLED", "BLOCKED"} & set(t.get("tags") or [])]
    if moved:
        h, usd = total()
        if h < SPEND_H_LIMIT and usd < SPEND_USD_LIMIT:
            offsets = sorted({float(t.get("commanded_offset_m") or 0.0) for t in moved})
            return {"rule": "B", "action": "stage_b", "offsets_m": offsets,
                    "reason": f"cube moved but never held; Stage B at {offsets} (spend {h:.2f} h / {usd:.2f} USD)"}
        return {"rule": "B", "action": "stop", "best_offset_m": None,
                "reason": f"cube moved but spend {h:.2f} h / {usd:.2f} USD is at the Stage-B limit"}
    return {"rule": "C", "action": "stop", "best_offset_m": None,
            "reason": "cube did not move at any offset: stop, no Stage B"}
