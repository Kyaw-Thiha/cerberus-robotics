#!/usr/bin/env python3
"""Session 17 track F: re-cut showcase chapters from footage that already exists.

Each chapter is a window of one recorded route (``tour_<name>/tour_<name>.mp4`` at 960x1080) with its data panel
re-drawn from that route's log for exactly that window (``render_data_panel.py``), composed into the half-split
layout the earlier films use (``compose_half_split.py``). Nothing is re-rendered in the simulator and no room is
used twice inside one film.

The two films are lists of chapter stems below. A chapter clip is built once and can be used by both films (the
handoff allows the extended film to contain the short film's chapters); every other chapter is its own window.

Windows were chosen from ``s17_inventory.py``: none overlaps a flagged segment of that route's Session 16
penetration audit, each is at least 6.9 s, and each is anchored on a different named place.

    python3 scripts/host/s17_recut.py --data DIR --out outputs/videos/<date>_s17_recut
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FPS = 25
HALF_W, HALF_H = 960, 1080
SCENE = "GRScenes home"
JEPLO = "JEPLO fine-tuned in our simulation"


@dataclass(frozen=True)
class Chapter:
    """One chapter clip: the room it is anchored on, the recording window, and the panel drawn for it."""

    stem: str
    room: str
    route: str
    start: float
    duration: float
    panel: str
    caption: str
    footprint: str = ""
    note: str = ""
    label: str = ""  # left-half caption; defaults to "<room> | <scene>"


#: every chapter clip, numbered flat in the delivery folder. Each window is flag-free (session 16 penetration audit)
#: AND fully framed (``common.cerberus_eval.robot_visibility``: the whole robot inside the frame in every frame),
#: and each is anchored on a different named place.
CHAPTERS: list[Chapter] = [
    Chapter("01_living_room_lidar", "Living Room", "tour_s16_r3", 22.92, 8.78, "lidar",
            f"Policy input: 32-beam depth | {JEPLO}",
            note="living room, leaving towards the west room"),
    Chapter("02_west_room_minimap", "West Room", "tour_s16_r2", 2.5, 8.70, "minimap",
            "Minimap, travelled trail | map: ground truth",
            note="living room into the west room doorway", label="Living -> West Room"),
    Chapter("03_kitchen_map", "Kitchen", "tour_s16", 5.44, 8.48, "map",
            f"Map: ground truth, planned route | {JEPLO}",
            note="kitchen through its doorway"),
    Chapter("04_corridor_slam", "Corridor", "tour_loop", 44.32, 9.96, "slam", "",
            note="KISS-ICP panel from the session 16 SLAM run; the map closes its loop here"),
    Chapter("05_dining_room_footprint", "Dining Room", "tour_s16_r1", 36.0, 12.50, "footprint",
            "Planner footprint: plan, swept body, door zones | map: ground truth", "0.604,0.324",
            note="corridor into the dining room"),
    Chapter("06_east_hall_gait", "East Hall", "tour_s16_r3", 55.0, 8.50, "gait",
            f"Commanded vs measured speed | {JEPLO}",
            note="far east room through the doorway into the east hall", label="Far East -> East Hall"),
    Chapter("07_west_room_footprint", "West Room", "tour_s16_r2", 2.5, 8.70, "footprint",
            "Planner footprint: plan, swept body, door zones | map: ground truth", "0.604,0.324",
            note="living room into the west room doorway"),
    Chapter("08_kitchen_map_long", "Kitchen", "tour_s16", 5.44, 12.56, "map",
            f"Map: ground truth, planned route | {JEPLO}",
            note="kitchen and the corridor behind the doorway"),
    Chapter("09_dining_room_long", "Dining Room", "tour_s16_r1", 28.0, 28.40, "minimap",
            "Minimap, travelled trail | map: ground truth",
            note="kitchen to the east hall in one pass", label="Kitchen -> East Hall"),
    Chapter("10_east_hall_long", "East Hall", "tour_s16_r3", 44.0, 19.50, "gait",
            f"Commanded vs measured speed | {JEPLO}",
            note="corridor, dining room, far east room and the east hall", label="Corridor -> East Hall"),
    Chapter("11_corridor_slam_long", "Corridor", "tour_loop", 42.0, 16.0, "slam", "",
            note="SLAM map closing its loop, dining room back to the kitchen"),
]

SHORT = ["01_living_room_lidar", "02_west_room_minimap", "03_kitchen_map", "04_corridor_slam",
         "05_dining_room_footprint", "06_east_hall_gait"]
EXTENDED = ["01_living_room_lidar", "07_west_room_footprint", "08_kitchen_map_long", "11_corridor_slam_long",
            "09_dining_room_long", "10_east_hall_long"]

#: the SLAM chapter is cut from the clip session 16 already composed (its panel was drawn from the SLAM run)
SLAM_CLIP = "06_slam_map_building.mp4"


def run(cmd: list[str]) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if result.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(str(c) for c in cmd[:6])}\n{result.stderr[-2000:]}")


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,nb_frames,r_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=False).stdout
    data = json.loads(out or "{}")
    stream = (data.get("streams") or [{}])[0]
    return {"width": int(stream.get("width", 0)), "height": int(stream.get("height", 0)),
            "frames": int(stream.get("nb_frames") or 0),
            "duration_s": round(float(data.get("format", {}).get("duration", 0.0) or 0.0), 2)}


def cut_half(src: Path, start: float, duration: float, out: Path) -> Path:
    """One half of the frame: the recording trimmed to the window, fitted to 960x1080 at 25 fps."""
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
         "-vf", (f"scale={HALF_W}:{HALF_H}:force_original_aspect_ratio=increase,crop={HALF_W}:{HALF_H},"
                 f"setsar=1,fps={FPS}"),
         "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(out)])
    return out


def render_panel(chapter: Chapter, data: Path, stops: Path, out: Path) -> Path:
    tour = data / chapter.route
    frames = out.with_suffix("")
    if frames.is_dir():  # a stale frame sequence would lengthen the panel
        shutil.rmtree(frames)
    cmd = [sys.executable, str(REPO / "scripts" / "render_data_panel.py"),
           "--log", str(tour / "tour.npz"), "--panel", chapter.panel,
           "--width", str(HALF_W), "--height", str(HALF_H), "--fps", str(FPS),
           "--start", f"{chapter.start:.3f}", "--duration", f"{chapter.duration:.3f}",
           "--caption", chapter.caption, "--rooms", str(stops), "--frames-dir", str(frames), "--out", str(out)]
    if chapter.footprint:
        cmd += ["--footprint", chapter.footprint, "--door-zones", str(tour / "plan_s16.json")]
    if chapter.panel == "gait":  # the same span as the chapter, so the trace reads instead of fusing
        cmd += ["--gait-window", f"{chapter.duration + 1.0:.1f}"]
    run(cmd)
    return out


def build_chapter(chapter: Chapter, data: Path, stops: Path, work: Path, folder: Path) -> Path:
    out = folder / f"{chapter.stem}.mp4"
    if chapter.panel == "slam":
        # already a half-split clip (chase | SLAM panel); trim it as it is
        src = data / "_clips" / SLAM_CLIP
        label = chapter.label or f"{chapter.room} | {SCENE}"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{chapter.start:.3f}", "-t", f"{chapter.duration:.3f}",
             "-i", str(src), "-vf", ("scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,"
                                     f"setsar=1,fps={FPS},"
                                     f"drawtext=fontfile=/usr/share/fonts/TTF/DejaVuSans.ttf:text='{label}':"
                                     "x=18:y=26:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.45:boxborderw=6"),
             "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(out)])
        return out
    left = cut_half(data / chapter.route / f"{chapter.route}.mp4", chapter.start, chapter.duration,
                    work / f"{chapter.stem}_left.mp4")
    right = render_panel(chapter, data, stops, work / f"{chapter.stem}_panel.mp4")
    run([sys.executable, str(REPO / "scripts" / "compose_half_split.py"), "--left", str(left),
         "--right", str(right), "--out", str(out),
         "--left-text", chapter.label or f"{chapter.room} | {SCENE}", "--right-text", ""])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder holding the route folders and _clips/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stops", default=None, help="named stops JSON for the map panel (default: <data>/stops.json)")
    parser.add_argument("--only", default="", help="comma list of chapter stems to build (default: all needed)")
    parser.add_argument("--force", action="store_true", help="rebuild chapters that already exist")
    args = parser.parse_args(argv)
    data = Path(args.data).resolve()
    out = Path(args.out).resolve()
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    stops = Path(args.stops) if args.stops else data / "stops.json"

    wanted = [c for c in CHAPTERS if c.stem in SHORT or c.stem in EXTENDED]
    if args.only:
        keep = {s.strip() for s in args.only.split(",") if s.strip()}
        wanted = [c for c in CHAPTERS if c.stem in keep]
    rows = []
    for chapter in wanted:
        target = out / f"{chapter.stem}.mp4"
        if target.is_file() and not args.force:
            info = probe(target)
        else:
            build_chapter(chapter, data, stops, work, out)
            info = probe(target)
        rows.append({**asdict(chapter), "file": target.name, **info})
        print(f"[recut] {chapter.stem}: {info['duration_s']} s, {info['width']}x{info['height']}, "
              f"{info['frames']} frames")
    (out / "chapters.json").write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
