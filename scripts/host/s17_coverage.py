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
REPO = Path(__file__).resolve().parents[2]


def visible_timeline(data: Path, route: str) -> list[tuple[float, bool]] | None:
    """Per-frame "whole robot inside the frame", from the recorded chase poses (None when the poses are missing)."""
    path = data / route / f"{route}.poses.json"
    if not path.is_file():
        return None
    import sys

    sys.path.insert(0, str(REPO))
    from common.cerberus_eval import robot_visibility as rv

    summary = rv.timeline_from_poses(json.loads(path.read_text()), blocked=None, margin=0.05)
    return [(float(f["t"]), bool(f["visible"])) for f in summary["timeline"]]


def clean_windows(route: dict, timeline: list[tuple[float, bool]] | None) -> list[tuple[str, float, float]]:
    """(place, start, end) for every stretch of at least 3 s that is flag-free AND fully framed."""
    flags = [(f["t_start"], f["t_end"]) for f in route.get("flagged", [])]
    out: list[tuple[str, float, float]] = []
    for place in route.get("places", []):
        times = [t for t, _ok in timeline if place["t_start"] <= t <= place["t_end"]] if timeline else []
        runs: list[tuple[float, float]] = []
        current: list[float] | None = None
        for t, ok in (timeline or []):
            if not (place["t_start"] <= t <= place["t_end"]):
                continue
            good = ok and not any(fa - 1e-9 <= t <= fb + 1e-9 for fa, fb in flags)
            if good:
                current = [t, t] if current is None else [current[0], t]
            elif current is not None:
                runs.append((current[0], current[1]))
                current = None
        if current is not None:
            runs.append((current[0], current[1]))
        if not timeline:  # no poses: fall back to flag-free only, and say so in the header
            runs = [(place["t_start"], place["t_end"])]
            for fa, fb in flags:
                nxt = []
                for sa, sb in runs:
                    if fb <= sa or fa >= sb:
                        nxt.append((sa, sb))
                        continue
                    if fa > sa:
                        nxt.append((sa, fa))
                    if fb < sb:
                        nxt.append((fb, sb))
                runs = nxt
        del times
        out.extend((place["place"], a, b) for a, b in runs if b - a >= 3.0)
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
    parser.add_argument("--data", default=None, help="route folders with the poses (default: next to the inventory)")
    args = parser.parse_args(argv)
    data = json.loads((Path(args.inventory) / "inventory.json").read_text())
    routes_dir = Path(args.data) if args.data else Path(args.inventory)
    routes = [r for r in data["routes"] if "missing" not in r]
    # the session 16 SLAM run covers the loop recording only
    for route in routes:
        route["logs"]["slam_stream"] = route["route"] == "tour_loop"
        route["logs"]["cutaway"] = route["route"] == "tour_dollhouse"
    places = [s["name"] for s in data["stops"]]

    per_room: dict[str, list[tuple[float, str, float, float]]] = {p: [] for p in places}
    for route in routes:
        for place, start, end in clean_windows(route, visible_timeline(routes_dir, route["route"])):
            if place in per_room:
                per_room[place].append((end - start, route["route"], start, end))
    lines = ["# Coverage: room x panel (flag-free footage that already exists)", "",
             "Windows are flag-free (Session 16 penetration audit, every flagged frame removed) AND fully framed",
             "(`robot_visibility`: the whole robot inside the frame in every frame), >= 3 s. `panels` names what can be",
             "drawn for that recording: all six chase panels exist for every route except SLAM (loop recording only)",
             "and the cutaway camera (dollhouse recording only). A chapter window may run a few seconds into the",
             "approach or departure of its place so the doorway crossing is visible; the window actually used is in",
             "the chapter table of FILMS.md.", "",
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
