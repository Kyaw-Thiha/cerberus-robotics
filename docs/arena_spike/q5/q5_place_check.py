#!/usr/bin/env python3
"""Read a run's trace/report and say whether the cube survived descend_place (pure).

"held at end of descend_place" is the height reading only: the cube's z at the first and last
``descend_place`` trace row differ by less than 1 cm (the same 1 cm tolerance q4_verdicts uses for
the pad-midpoint window). No contact data is required, because Q4 recorded it as unavailable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DROP_TOLERANCE_M = 0.01


def trace_rows(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    p = Path(path)
    if not p.is_file():
        return rows
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def descend_place_hold(rows: list[dict]) -> dict:
    """Height verdict for the first descend_place attempt in the rows."""
    dp = [r for r in rows if r.get("phase") == "descend_place"]
    attempt = dp[0].get("attempt") if dp else (rows[0].get("attempt") if rows else None)
    out = {
        "attempt": attempt,
        "descend_place_rows": len(dp),
        "cube_z_start": None,
        "cube_z_end": None,
        "drop_m": None,
        "held_at_end_of_descend_place": None,
    }
    if not dp:
        return out
    z0 = float(dp[0]["pick_z"])
    z1 = float(dp[-1]["pick_z"])
    drop = z1 - z0
    out.update(
        {
            "cube_z_start": round(z0, 6),
            "cube_z_end": round(z1, 6),
            "drop_m": round(drop, 6),
            "held_at_end_of_descend_place": bool(drop >= -DROP_TOLERANCE_M),
        }
    )
    return out


def read_status(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text())
    except Exception:  # noqa: BLE001 - a truncated report is still a result
        return {"report_error": "unreadable"}
    statuses = {}
    for attempt in (doc.get("progress") or {}).get("attempts") or []:
        statuses[str(attempt.get("index"))] = attempt.get("status")
    return {"passed": doc.get("passed"), "attempt_statuses": statuses}


def summarize(trace_path: str | Path, report_path: str | Path | None = None) -> dict:
    result = descend_place_hold(trace_rows(trace_path))
    if report_path is not None:
        result.update(read_status(report_path))
    return result


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        print("usage: q5_place_check.py <trace.jsonl> <report.json> [results.jsonl]", file=sys.stderr)
        return 2
    result = summarize(args[0], args[1])
    result["trace"] = str(args[0])
    if len(args) >= 3 and args[2]:
        with Path(args[2]).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
