#!/usr/bin/env python3
"""Recompute the eef-frame pad/cube offsets from archived traces with the corrected (xyzw) convention.

Review item 1: `common/cerberus_compat/contact_geometry.py` used to unpack (w, x, y, z), but Isaac Lab 3.0 stores
(x, y, z, w) and every trace carries `pad_q_xyzw` / `eef_quat_xyzw`. The old per-axis numbers in every Q2/Q3 trace
`extra.pad_cube_geometry` are therefore mis-rotated. This script reads the raw poses and recomputes:

    along_finger_axis_m  eef +X (toward the tips / approach axis in a top-down grasp)
    across_m             eef +Y (the finger-close axis)
    vertical_m           eef +Z (horizontal in a top-down grasp)

Output: a JSON document and a markdown table. Pure Python; no simulator, no credentials.

    python docs/arena_spike/q3/recompute_geometry.py \
        --trace evidence/arena/trace_V0.jsonl --trace evidence/stage_a/Z0p0/trace.jsonl \
        --json evidence/recomputed_geometry.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from common.cerberus_compat.contact_geometry import pad_cube_geometry

CUBE_EDGE_M = 0.048  # Arena dex_cube at scale 0.8: read-back z extent on box 1204088 (was 0.052, inferred from rest height)


def attempts(path: Path) -> list[list[dict]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    out: list[list[dict]] = []
    current: list[dict] = []
    last = -1
    for row in rows:
        step = int(row.get("step", 0))
        if step < last and current:
            out.append(current)
            current = []
        last = step
        current.append(row)
    if current:
        out.append(current)
    return out


def _old_wxyz_decompose(q, delta) -> tuple[float, float, float]:
    """Exactly what the module did before the fix: unpack (w, x, y, z) and rotate the delta by q itself."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    vx, vy, vz = (float(v) for v in delta)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


def geom(row: dict, edge: float = CUBE_EDGE_M) -> dict | None:
    if not row.get("pad_w") or len(row["pad_w"]) != 2:
        return None
    q = row.get("eef_quat_xyzw") or row.get("eef_quat_wxyz")
    if q is None:
        return None
    cube = [row["pick_xy"][0], row["pick_xy"][1], row["pick_z"]]
    return pad_cube_geometry(row["pad_w"], row.get("pad_q_xyzw") or row.get("pad_q_wxyz") or [q, q], q, cube, edge)


def _rows(path: Path, label: str) -> list[dict]:
    out = []
    for idx, rows in enumerate(attempts(path)):
        for phase in ("close", "lift", "above_place"):
            phase_rows = [r for r in rows if r.get("phase") == phase]
            if not phase_rows:
                continue
            picks = [phase_rows[0], phase_rows[len(phase_rows) // 2], phase_rows[-1]] if phase == "close" else \
                    [max(phase_rows, key=lambda r: r["pick_z"])]
            for tag, row in zip(("first", "mid", "last"), picks) if phase == "close" else (("top", picks[0]),):
                new = geom(row)
                if new is None:
                    continue
                mid = new["pad_mid_w"]
                cube = [row["pick_xy"][0], row["pick_xy"][1], row["pick_z"]]
                delta = [cube[0] - mid[0], cube[1] - mid[1], cube[2] - mid[2]]
                q = row.get("eef_quat_xyzw") or row.get("eef_quat_wxyz")
                wrong = _old_wxyz_decompose(q, delta)
                out.append({
                    "trace": label, "attempt": idx, "step": row.get("step"), "phase": phase, "frame": tag,
                    "new_xyzw": {k: new[k] for k in ("along_finger_axis_m", "across_m", "vertical_m")},
                    "wrong_wxyz": {"along_finger_axis_m": round(wrong[0], 5),
                                   "across_m": round(wrong[1], 5),
                                   "vertical_m": round(wrong[2], 5)},
                })
    return out


def summarize(rows: list[dict]) -> list[dict]:
    """Per trace/attempt/phase: the first and last close values (metres and mm)."""
    out = []
    keys = ("trace", "attempt")
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["trace"], r["attempt"]), []).append(r)
    for (trace, attempt), items in groups.items():
        close = [i for i in items if i["phase"] == "close"]
        top = [i for i in items if i["phase"] != "close"]
        row = {"trace": trace, "attempt": attempt}
        if close:
            first, last = close[0], close[-1]
            row["close_start_mm"] = {k: round(float(first["new_xyzw"][k]) * 1000.0, 3)
                                     for k in ("along_finger_axis_m", "across_m", "vertical_m")}
            row["close_end_mm"] = {k: round(float(last["new_xyzw"][k]) * 1000.0, 3)
                                   for k in ("along_finger_axis_m", "across_m", "vertical_m")}
            row["close_end_wrong_wxyz_mm"] = {k: round(float(last["wrong_wxyz"][k]) * 1000.0, 3)
                                              for k in ("along_finger_axis_m", "across_m", "vertical_m")}
        if top:
            row["lift_top_mm"] = {k: round(float(top[0]["new_xyzw"][k]) * 1000.0, 3)
                                  for k in ("along_finger_axis_m", "across_m", "vertical_m")}
        out.append(row)
    return out


def markdown(summary: list[dict]) -> str:
    lines = ["| trace | attempt | along (finger/approach) start -> end | across (close axis) start -> end "
             + "| vertical start -> end | old wxyz reading at end |",
             "|---|---|---|---|---|---|"]
    for r in summary:
        s, e = r.get("close_start_mm"), r.get("close_end_mm")
        if not s or not e:
            continue
        old = r.get("close_end_wrong_wxyz_mm") or {}
        lines.append(
            f"| {Path(r['trace']).name} | {r['attempt']} | {s['along_finger_axis_m']:+.1f} -> "
            f"{e['along_finger_axis_m']:+.1f} mm | {s['across_m']:+.1f} -> {e['across_m']:+.1f} mm | "
            f"{s['vertical_m']:+.1f} -> {e['vertical_m']:+.1f} mm | "
            f"{old.get('along_finger_axis_m', float('nan')):+.1f} / {old.get('across_m', float('nan')):+.1f} / "
            f"{old.get('vertical_m', float('nan')):+.1f} mm |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", action="append", required=True)
    ap.add_argument("--json", default=str(HERE / "evidence" / "recomputed_geometry.json"))
    ap.add_argument("--md", default="")
    args = ap.parse_args(argv)
    rows: list[dict] = []
    for path in args.trace:
        p = Path(path)
        if not p.is_file():
            print(f"skip missing {p}", file=sys.stderr)
            continue
        rows.extend(_rows(p, str(p)))
    summary = summarize(rows)
    doc = {"convention": "xyzw", "cube_edge_m": CUBE_EDGE_M, "traces": args.trace,
           "attempts": summary, "samples": rows}
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    table = markdown(summary)
    if args.md:
        Path(args.md).write_text(table + "\n")
    print(table)
    print(f"\n{len(rows)} samples -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
