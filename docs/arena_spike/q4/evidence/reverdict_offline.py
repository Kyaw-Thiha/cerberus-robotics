#!/usr/bin/env python3
"""Offline re-verdict of the live ladder traces with the PLAN HELD definition (task 2).

Reads a pulled results tree (one directory per variant with `trace.jsonl`/`summary.json`) and writes a Markdown
table: per trial the close rise, the cube rise, the worst pad-midpoint distance in the 1 s window after the 8 cm
rise, the new PLAN HELD and the old Q3 HELD, plus the contact state. No simulator, no network.

    python3 docs/arena_spike/q4/evidence/reverdict_offline.py --results ~/cerberus-results/q4_ladder \
        --out docs/arena_spike/q4/evidence/reverdict_offline.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

Q4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q4))
sys.path.insert(0, str(Q4.parent / "q3"))

import q4_verdicts as Q4V


def groups(rows: list[dict]) -> list[list[dict]]:
    out, current, last = [], [], 0
    for row in rows:
        step = int(row.get("step", 0) or 0)
        if step < last and current:
            out.append(current)
            current = []
        last = step
        current.append(row)
    if current:
        out.append(current)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(Path.home() / "cerberus-results" / "q4_ladder"))
    ap.add_argument("--out", default=str(Q4 / "evidence" / "reverdict_offline.md"))
    args = ap.parse_args(argv)
    root = Path(args.results)
    lines = ["# Offline re-verdict of the live ladder (PLAN HELD)", "",
             (f"Source: `{root}` (pulled from R2, no simulator). Rule: cube rise >= 8 cm and every row of the last "
              f"1 s within 1 cm of the pad midpoint (`q4_verdicts.held_metrics`). `HELD_Q3` is the old tag from the "
              f"box summaries."), "",
             "| variant | trial | close rise mm | cube rise cm | pad dist max mm | new HELD | HELD_Q3 | contact |",
             "|---|---|---|---|---|---|---|---|"]
    totals: dict[str, list[int]] = {}
    for vdir in sorted(p for p in root.iterdir() if p.is_dir()):
        trace, summary_path = vdir / "trace.jsonl", vdir / "summary.json"
        if not trace.is_file():
            continue
        summary = {}
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text())
            except json.JSONDecodeError:
                summary = {}
        trials = summary.get("trials_detail") or []
        rows = []
        for line in trace.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        for index, group in enumerate(groups(rows)):
            close = [r for r in group if r.get("phase") == "close"]
            lift = [r for r in group if r.get("phase") in ("lift", "above_place", "top")]
            if not close or not lift:
                continue
            metrics = Q4V.held_metrics(close, lift)
            old = trials[index] if index < len(trials) else {}
            old_tags = old.get("tags") or []
            contact = (old.get("contact") or {})
            contact_state = "NOT MEASURED" if not contact.get("available") else (
                f"measured/{contact.get('close_frames_with_contact', 0)} frames")
            close_rise = round((float(close[-1]["eef_z"]) - float(close[0]["eef_z"])) * 1000, 1)
            dist_mm = (round(metrics["window_dist_max_m"] * 1000, 2)
                       if metrics.get("window_dist_max_m") is not None else "-")
            new_held = "HELD" if metrics["held"] else "no"
            q3_held = "HELD" if "HELD" in old_tags or "HELD_Q3" in old_tags else "no"
            lines.append(f"| {vdir.name} | {index} | {close_rise} | {round(metrics['cube_rise_m'] * 100, 2)} | "
                         f"{dist_mm} | {new_held} | {q3_held} | {contact_state} |")
            bucket = totals.setdefault(vdir.name, [0, 0])
            bucket[0] += int(metrics["held"])
            bucket[1] += 1
    lines += ["", "## Totals (new HELD / trials)", ""]
    for name, (held, total) in sorted(totals.items()):
        lines.append(f"* {name}: {held}/{total}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
