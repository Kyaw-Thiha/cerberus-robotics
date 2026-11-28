#!/usr/bin/env python3
"""Session 15: build BOTH showcase films from the s15 clip folder, one window per recording.

    python3 scripts/host/s15_films.py --folder outputs/videos/<date>_s15 [--no-build]

Why a plan file instead of the builder's built-in chapters: session 15 records several routes and renders one layout
per chapter, so the chapter list depends on what actually exists. This script probes the clips in the folder, takes
each chapter's window from its own recording (never the same window twice), writes ``_build/plan.json`` and calls the
one film builder (``s14_films.py --plan``), so the title card, captions, notes and concatenation stay in one place.

A clip that is missing is left out and named in NOTES.md by the builder; no older footage is substituted.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: clip stem -> (short-film window, extended-film window). Each window belongs to one recording; the routes differ.
CHAPTERS: list[tuple[str, tuple[float, float] | None, tuple[float, float] | None]] = [
    ("02_route_r1_chase_map", (1.0, 26.0), (1.0, 24.0)),
    ("03_route_r1_chase_lidar", None, (1.0, 22.0)),
    ("04_route_kitchen_dining_chase_map", (1.0, 24.0), (1.0, 22.0)),
    ("05_route_kitchen_dining_chase_lidar", None, (1.0, 20.0)),
    # 07 is delivered as a CLIP but kept out of the films: it shows the planned r3 route wedging (54 % penetrating
    # steps), which is a finding, not showcase footage
    ("06_slam_map_building", None, (0.0, 18.0)),
    ("08_route_r5_chase_map", None, (1.0, 22.0)),
    ("09_released_vs_adapted", None, (0.0, 14.0)),
    ("10_pick_and_place_in_house", (0.0, 14.0), (0.0, 14.0)),
]

CAPTIONS = {
    "02_route_r1_chase_map": "JEPLO fine-tuned in our simulation with the arm mass randomised | map: ground truth",
    "03_route_r1_chase_lidar": "JEPLO fine-tuned in our simulation, with the depth image it senses",
    "04_route_kitchen_dining_chase_map": "The kitchen-to-dining route, planned from the occupancy grid",
    "05_route_kitchen_dining_chase_lidar": "The same run seen through its simulated 32-beam LiDAR",
    "07_route_r3_chase_map": "The longest route, four stops, planned and driven once",
    "06_slam_map_building": "SLAM on the recorded simulated LiDAR stream, time-aligned",
    "08_route_r5_chase_map": "Walking up to the table where the grasp happens",
    "09_released_vs_adapted": "Left: fine-tuned in our simulation. Right: released checkpoint, zero-shot",
    "10_pick_and_place_in_house": "Scripted grasp, ground-truth object pose",
}


def duration(clip: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(clip)],
                         capture_output=True, text=True, check=False).stdout
    try:
        return float(json.loads(out)["format"]["duration"])
    except (ValueError, KeyError):
        return 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args(argv)
    folder = Path(args.folder).resolve()
    build = folder / "_build"
    build.mkdir(parents=True, exist_ok=True)

    short: list[list] = []
    extended: list[list] = []
    used: list[str] = []
    for stem, short_window, extended_window in CHAPTERS:
        clip = folder / f"{stem}.mp4"
        if not clip.is_file():
            continue
        total = duration(clip)
        used.append(stem)
        if short_window:
            start, want = short_window
            if total - start >= 6.0:
                short.append([stem, round(start, 2), round(min(want, total - start - 0.2), 2), False])
        if extended_window:
            start, want = extended_window
            if total - start >= 6.0:
                extended.append([stem, round(start, 2), round(min(want, total - start - 0.2), 2), False])

    plan = {"short": short, "extended": extended, "captions": CAPTIONS,
            "present": used,
            "missing_routes": [name for name, _s, _e in CHAPTERS if not (folder / f"{name}.mp4").is_file()]}
    # NOT inside _build: the film builder wipes _build when it starts, which used to delete this plan before it was
    # read (the build then failed with FileNotFoundError)
    plan_path = folder.parent / f"{folder.name}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"[s15-films] {len(short)} short chapter(s), {len(extended)} extended chapter(s) from "
          f"{len(used)} recording(s): {', '.join(used) or 'none'}")
    if args.no_build:
        return 0
    rc = subprocess.call(["python3", str(REPO / "scripts/host/s14_films.py"),
                          "--folder", str(folder), "--plan", str(plan_path)])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
