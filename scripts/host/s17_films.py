#!/usr/bin/env python3
"""Session 17 track F: build both films from the re-cut chapters in one folder.

The chapters are already finished clips (half-split, captioned, gated); this only writes the plan the one film
builder understands (``s14_films.py --plan``) so the title card, the fit-to-frame and the concatenation stay in one
place. Film 1 is the six-room cut, film 2 the extended cut with two longer room-to-room chapters.

    python3 scripts/host/s17_films.py --folder outputs/videos/<date>_s17_recut [--no-build]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SHORT = ["01_living_room_lidar", "02_west_room_minimap", "03_kitchen_map", "04_corridor_slam",
         "05_dining_room_footprint", "06_east_hall_gait"]
EXTENDED = ["01_living_room_lidar", "07_west_room_footprint", "08_kitchen_map_long", "11_corridor_slam_long",
            "09_dining_room_long", "10_east_hall_long"]


def duration(clip: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(clip)],
                         capture_output=True, text=True, check=False).stdout
    try:
        return float(json.loads(out or "{}").get("format", {}).get("duration", 0.0) or 0.0)
    except ValueError:
        return 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--date", default="29 November 2026")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args(argv)
    folder = Path(args.folder).resolve()
    plan = {"short": [], "extended": [], "captions": {}}
    for key, stems in (("short", SHORT), ("extended", EXTENDED)):
        for stem in stems:
            clip = folder / f"{stem}.mp4"
            if not clip.is_file():
                print(f"[s17-films] missing chapter {stem}; film {key} is built without it")
                continue
            plan[key].append([stem, 0.0, round(duration(clip) - 0.04, 2), False])
    path = folder / "film_plan.json"
    path.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"[s17-films] short {len(plan['short'])} chapters, extended {len(plan['extended'])} chapters")
    if args.no_build:
        return 0
    return subprocess.call([sys.executable, str(REPO / "scripts" / "host" / "s14_films.py"), "--folder", str(folder),
                            "--plan", str(path), "--date", args.date])


if __name__ == "__main__":
    sys.exit(main())
