#!/usr/bin/env python3
"""Session 17 track F: gates for the re-cut chapters and the two films.

Chapters: the rendered half (not the composite, whose right half is a schematic panel) is cut back out of the source
recording for the chapter's window and put through ``clip_qa.py`` with that window's camera/base poses, so the
robot-visibility and still checks judge exactly the frames the chapter shows. Films: ffprobe, a 12-frame sheet the
agent looks at, and the still checks on those 12 frames.

    python3 scripts/host/s17_gate.py --folder outputs/videos/<date>_s17_recut --data DIR [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FPS = 25
SLAM_SOURCE = "06_slam_map_building.mp4"


def sh(cmd: list[str], *, allow_fail: bool = False) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 and not allow_fail:
        raise SystemExit(f"failed: {' '.join(cmd[:5])}\n{result.stderr[-1500:]}")
    return result.stdout


def duration(path: Path) -> float:
    out = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)])
    return float(json.loads(out)["format"]["duration"])


def streams(path: Path) -> list[dict]:
    out = sh(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames",
              "-of", "json", str(path)])
    return json.loads(out).get("streams", [])


def slice_poses(route: Path, start: float, stop: float, out: Path) -> Path:
    source = next(iter(sorted(route.glob("*.poses.json"))))
    data = json.loads(source.read_text())
    frames = [f for f in data["frames"] if start - 1e-6 <= float(f["t"]) <= stop + 1e-6]
    out.write_text(json.dumps({**{k: v for k, v in data.items() if k != "frames"}, "frames": frames}))
    return out


def render_half(chapter: dict, data: Path, out: Path) -> Path:
    start, stop = chapter["start"], chapter["start"] + chapter["duration"]
    if chapter["panel"] == "slam":
        src = data / "_clips" / SLAM_SOURCE
        vf = "crop=960:1080:0:0"
    else:
        src = data / chapter["route"] / f"{chapter['route']}.mp4"
        vf = "scale=960:1080:force_original_aspect_ratio=increase,crop=960:1080"
    sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{stop - start:.3f}", "-i", str(src),
        "-vf", f"{vf},setsar=1,fps={FPS}", "-an", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", str(out)])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    folder = Path(args.folder).resolve()
    data = Path(args.data).resolve()
    out = Path(args.out).resolve() if args.out else folder / "_gates"
    out.mkdir(parents=True, exist_ok=True)
    chapters = json.loads((folder / "chapters.json").read_text())
    rows = []
    for chapter in chapters:
        stem = chapter["stem"]
        half = render_half(chapter, data, out / f"{stem}_half.mp4")
        route = data / ("tour_loop" if chapter["panel"] == "slam" else chapter["route"])
        poses = slice_poses(route, chapter["start"], chapter["start"] + chapter["duration"],
                            out / f"{stem}.poses.json")
        json_out = out / f"{stem}.qa.json"
        sh([sys.executable, str(REPO / "scripts" / "host" / "clip_qa.py"), str(half), "--camera", "chase",
            "--poses", str(poses), "--json", str(json_out)], allow_fail=True)
        report = json.loads(json_out.read_text())
        rows.append({"stem": stem, "room": chapter["room"], "panel": chapter["panel"],
                     "duration_s": chapter["duration_s"], "qa": report})
        vis = report.get("robot_fully_visible") or {}
        stills = report.get("stills") or []
        print(f"{stem}: {report.get('tier')} | robot visible {vis.get('visible_share')} "
              f"hidden {vis.get('longest_hidden_s')} s | still fail {sum(1 for s in stills if not s.get('pass'))}/"
              f"{len(stills)}")
    (out / "chapter_gates.json").write_text(json.dumps(rows, indent=2) + "\n")

    films = {}
    for name in ("00_cerberus_showcase.mp4", "00_cerberus_showcase_extended.mp4"):
        path = folder / name
        if not path.is_file():
            continue
        info = streams(path)
        dur = duration(path)
        sheet = out / f"{Path(name).stem}_sheet.png"
        sh(["ffmpeg", "-y", "-v", "error", "-i", str(path),
            "-vf", f"fps={12 / dur:.6f},scale=640:360,tile=4x3", "-frames:v", "1", str(sheet)])
        frames_dir = out / f"{Path(name).stem}_frames"
        frames_dir.mkdir(exist_ok=True)
        for i in range(12):
            t = (i + 0.5) * dur / 12
            sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                str(frames_dir / f"f{i:02d}.png")])
        qa = out / f"{Path(name).stem}_stills.json"
        sh([sys.executable, str(REPO / "scripts" / "host" / "clip_qa.py"), "--stills",
            *[str(p) for p in sorted(frames_dir.glob("f*.png"))], "--json", str(qa)], allow_fail=True)
        films[name] = {"duration_s": round(dur, 2), "streams": info,
                       "still_checks": json.loads(qa.read_text()), "sheet": str(sheet)}
        print(f"{name}: {dur:.2f} s, {[s.get('codec_type') for s in info]}")
    (out / "film_gates.json").write_text(json.dumps(films, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
