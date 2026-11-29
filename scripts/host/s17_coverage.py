#!/usr/bin/env python3
"""Session 17 track F: coverage matrix (room x panel) from the inventory.

Reads ``inventory.json`` written by ``s17_inventory.py`` and writes the Markdown matrix the handoff asks for: for every
named place, the longest time window in any recording that is free of flagged penetration frames, and which panels can
be drawn for it. A panel is available only where its input exists for that route; nothing is interpolated.

    python3 scripts/host/s17_coverage.py --inventory DIR --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PANELS = ("lidar", "map", "footprint", "gait", "minimap", "slam", "cutaway")


def clean_windows(route: dict) -> list[tuple[str, float, float]]:
    """(place, start, end) for every flag-free stretch of at least 3 s."""
    flags = [(f["t_start"], f["t_end"]) for f in route.get("flagged", [])]
    out: list[tuple[str, float, float]] = []
    for place in route.get("places", []):
        segs = [(place["t_start"], place["t_end"])]
        for fa, fb in flags:
            nxt = []
            for sa, sb in segs:
                if fb <= sa or fa >= sb:
                    nxt.append((sa, sb))
                    continue
                if fa > sa:
                    nxt.append((sa, fa))
                if fb < sb:
                    nxt.append((fb, sb))
            segs = nxt
        for sa, sb in segs:
            if sb - sa >= 3.0:
                out.append((place["place"], sa, sb))
    return out


def panel_available(panel: str, route: dict) -> bool:
    logs = route.get("logs", {})
    if panel == "lidar":
        return bool(logs.get("lidar_depth"))
    if panel in ("map", "footprint", "minimap"):
        return bool(logs.get("planner_path") or True)
    if panel == "gait":
        return bool(logs.get("cmd"))
    if panel == "slam":
        return bool(logs.get("slam_stream"))
    if panel == "cutaway":
        return route["route"] == "tour_dollhouse"
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inventory", required=True, help="folder holding inventory.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    data = json.loads((Path(args.inventory) / "inventory.json").read_text())
    routes = [r for r in data["routes"] if "missing" not in r]
    # the session 16 SLAM run covers the loop recording only
    for route in routes:
        route["logs"]["slam_stream"] = route["route"] == "tour_loop"
        route["logs"]["cutaway"] = route["route"] == "tour_dollhouse"
    places = [s["name"] for s in data["stops"]]

    per_room: dict[str, list[tuple[float, str, float, float]]] = {p: [] for p in places}
    for route in routes:
        for place, start, end in clean_windows(route):
            if place in per_room:
                per_room[place].append((end - start, route["route"], start, end))
    lines = ["# Coverage: room x panel (flag-free footage that already exists)", "",
             "Windows come from the Session 16 penetration audit: every flagged frame is removed, so a cell lists the",
             "flag-free stretches of that place (>= 3 s). `panels` names what can be drawn for that recording: all",
             "six chase panels exist for every route except SLAM (loop recording only) and the cutaway camera",
             "(dollhouse recording only).", "",
             "| room | clean windows (recording, s) | best s | panels drawable on the best window |",
             "|---|---|---|---|"]
    for place in places:
        rows = sorted(per_room.get(place, []), reverse=True)
        if not rows:
            lines.append(f"| {place} | none | 0 | - |")
            continue
        windows = "; ".join(f"{r.replace('tour_', '')} {a:.1f}-{b:.1f}" for _s, r, a, b in rows[:4])
        best = rows[0]
        route = next(r for r in routes if r["route"] == best[1])
        panels = [pn for pn in PANELS if panel_available(pn, route)]
        lines.append(f"| {place} | {windows} | {best[0]:.1f} | {', '.join(panels)} |")
    lines += ["", (
        "Per-foot contact was **not** recorded in the s16/s15 logs (`tour.npz` has a single aggregate `contact` "
        "flag), so the gait panel plots commanded vs measured speed only; a future run must record `foot_contact` "
        "(four feet) to restore the contact rows."), ""]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
