#!/usr/bin/env python3
"""Session 16 track C: build BOTH showcase films from this run's clip folder.

Same shape as ``s15_films.py``: probe the clips that actually exist, take each chapter's window from its own
recording (never the same window twice, one route per chapter), write a plan file and call the one film builder
(``s14_films.py --plan``) so the title card, captions, notes and concatenation stay in one place.

    python3 scripts/host/s16_films.py --folder outputs/videos/<date>_s16 [--no-build]

A missing clip is left out and named in the summary; nothing is substituted and nothing is looped.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: stem -> (short-film window, extended-film window). Different routes/rooms and different layouts per chapter.
CHAPTERS: list[tuple[str, tuple[float, float] | None, tuple[float, float] | None]] = [
    # five chapters, five different routes: house (LiDAR layout), r1 (footprint), r2 (map), loop (SLAM), r3 (gait).
    # The dollhouse cutaway (08) and the raw loop chase (04) are delivered as clips: 08 shares route r3 with the gait
    # chapter and 04 shares the loop route with the SLAM chapter, so neither is a second film chapter.
    # short film: 5 x 12 s + title + results ~= 75 s; extended: 5 x 36 s + title + results ~= 3.3 min
    ("01_house_a_policy_lidar", (2.0, 12.0), (2.0, 36.0)),
    ("02_house_b_footprint", (2.0, 12.0), (2.0, 36.0)),
    ("03_house_c_chase_map", (2.0, 12.0), (2.0, 36.0)),
    ("06_slam_map_building", (2.0, 12.0), (2.0, 36.0)),
    ("07_gait_telemetry", (2.0, 12.0), (2.0, 36.0)),
]

CAPTIONS = {
    "01_house_a_policy_lidar": "JEPLO fine-tuned in our simulation, with the depth image it senses | map: ground truth",
    "02_house_b_footprint": "The planner's footprint along the driven route, door zones marked | map: ground truth",
    "03_house_c_chase_map": "Another wing, planned and driven once | map: ground truth",
    "04_house_loop_chase": "A route that returns to its start, recorded for SLAM loop closure",
    "05_pick_and_place": "Scripted differential-IK grasp and place, legs standing | not imitation learning",
    "06_slam_map_building": "KISS-ICP / KISS-SLAM on the recorded LiDAR, against simulator ground truth",
    "07_gait_telemetry": "Commanded vs measured speed and foot contact on a fast straight",
    "08_dollhouse_cutaway": "Cutaway camera over the walls, ceiling hidden | JEPLO fine-tuned, map: ground truth",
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

    plan = {"short": short, "extended": extended, "captions": CAPTIONS, "present": used,
            "missing": [name for name, _s, _e in CHAPTERS if not (folder / f"{name}.mp4").is_file()]}
    plan_path = folder.parent / f"{folder.name}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"[s16-films] {len(short)} short chapter(s), {len(extended)} extended chapter(s) from {len(used)} "
          f"recording(s): {', '.join(used) or 'none'}")
    if args.no_build:
        return 0
    return subprocess.call(["python3", str(REPO / "scripts/host/s14_films.py"),
                            "--folder", str(folder), "--plan", str(plan_path)])


if __name__ == "__main__":
    raise SystemExit(main())
