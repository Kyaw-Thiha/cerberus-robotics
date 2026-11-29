#!/usr/bin/env python3
"""Session 17 track F2: gates for the v2 chapters and films.

Per chapter: the render half is cut back out of the source recording for the chapter's own window and put through
``scripts/host/clip_qa.py`` with that window's camera/base poses, so the robot-visibility and still checks judge the
frames the chapter really shows. Per film: ffprobe (size, fps, no audio), a 12-frame sheet, black-frame count and the
per-frame still checks on those 12 frames. Plus the copy scan (no em dash, no en dash).

    python3 scripts/host/s17b_gate.py --folder outputs/videos/<date>_s17_recut2 --data DIR
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s17b_overlay import scan_copy, scan_dashes  # noqa: E402

FPS = 25
SLAM_CLIP = "06_slam_map_building.mp4"


def sh(cmd: list[str], *, allow_fail: bool = False) -> str:
    result = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=False)
    if result.returncode != 0 and not allow_fail:
        raise SystemExit(f"failed: {' '.join(str(c) for c in cmd[:6])}\n{result.stderr[-1500:]}")
    return result.stdout


def duration(path: Path) -> float:
    out = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path])
    return float(json.loads(out)["format"]["duration"])


def streams(path: Path) -> list[dict]:
    out = sh(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames,r_frame_rate",
              "-of", "json", path])
    return json.loads(out).get("streams", [])


def slice_poses(route: Path, start: float, stop: float, out: Path) -> Path:
    source = next(iter(sorted(route.glob("*.poses.json"))))
    data = json.loads(source.read_text())
    frames = [f for f in data["frames"] if start - 1e-6 <= float(f["t"]) <= stop + 1e-6]
    out.write_text(json.dumps({**{k: v for k, v in data.items() if k != "frames"}, "frames": frames}))
    return out


def render_half(chapter: dict, data: Path, out: Path) -> Path:
    start, stop = float(chapter["start"]), float(chapter["start"]) + float(chapter["duration"])
    if chapter["panel"] == "slam":
        src = data / "_clips" / SLAM_CLIP
        vf = "crop=960:1080:0:0"
    else:
        src = data / chapter["route"] / f"{chapter['route']}.mp4"
        vf = "scale=960:1080:force_original_aspect_ratio=increase,crop=960:1080"
    sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{stop - start:.3f}", "-i", src,
        "-vf", f"{vf},setsar=1,fps={FPS}", "-an", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", out])
    return out


def black_frames(path: Path) -> dict:
    out = sh(["ffmpeg", "-v", "info", "-i", path, "-vf", "blackdetect=d=0.04:pix_th=0.10", "-an", "-f", "null", "-"],
             allow_fail=True)
    hits = [line for line in out.splitlines() if "black_start" in line]
    return {"black_segments": len(hits), "detail": hits[:5]}


def frame_gray(path: Path, t: float, crop: str | None) -> np.ndarray:
    out = path.parent / f"_resid_{path.stem}_{t:.2f}.png"
    vf = f"{crop}," if crop else ""
    sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-vf", f"{vf}format=gray",
        "-frames:v", "1", out])
    data = np.asarray(Image.open(out).convert("L"), dtype=float)
    out.unlink(missing_ok=True)
    return data


def beat_residue(chapters: list[dict], folder: Path, out: Path) -> list[dict]:
    """After the beat has dissolved, the right half of the chapter must equal the panel, not the beat card.

    The panel video the chapter was assembled with is in ``_work/<stem>_right_fit.mp4``; the chapter's right half is
    cropped back out at the same instants and compared with it. A beat that reappeared would show up as a large mean
    absolute difference.
    """
    rows = []
    for chapter in chapters:
        if not chapter.get("beat"):
            continue
        stem = chapter["stem"]
        hold = float(chapter.get("beat_hold_s") or 0.0)
        duration = float(chapter["duration"])
        panel = folder / "_work" / f"{stem}_right_fit.mp4"
        chapter_file = folder / f"{stem}.mp4"
        if not panel.is_file() or not chapter_file.is_file():
            rows.append({"stem": stem, "fail": True, "max_diff": -1.0, "reason": "missing input"})
            continue
        diffs = []
        for offset in (0.3, 1.0, 2.0):
            t = hold + 0.5 + offset
            if t >= duration - 0.1:
                continue
            got = frame_gray(chapter_file, t, "crop=960:1080:960:0")
            want = frame_gray(panel, t, None)
            if got.shape != want.shape:
                diffs.append(255.0)
                continue
            diffs.append(float(np.abs(got - want).mean()))
        worst = max(diffs) if diffs else 0.0
        rows.append({"stem": stem, "samples": len(diffs), "max_diff": round(worst, 3), "fail": worst > 4.0})
    return rows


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

    dashes = scan_dashes()
    forbidden = [p for p in scan_copy() if "forbidden" in p]
    print(f"[gate] copy dashes: {'FAIL ' + str(dashes) if dashes else 'none'}")
    print(f"[gate] copy forbidden phrases: {'FAIL ' + str(forbidden) if forbidden else 'none'}")

    chapters = json.loads((folder / "chapters.json").read_text())
    rows = []
    for chapter in chapters:
        stem = chapter["stem"]
        half = render_half(chapter, data, out / f"{stem}_half.mp4")
        route = data / ("tour_loop" if chapter["panel"] == "slam" else chapter["route"])
        poses = slice_poses(route, float(chapter["start"]), float(chapter["start"]) + float(chapter["duration"]),
                            out / f"{stem}.poses.json")
        qa_path = out / f"{stem}.qa.json"
        sh([sys.executable, REPO / "scripts" / "host" / "clip_qa.py", half, "--camera", "chase",
            "--poses", poses, "--json", qa_path], allow_fail=True)
        report = json.loads(qa_path.read_text())
        visible = report.get("robot_fully_visible") or {}
        stills = report.get("stills") or []
        rows.append({"stem": stem, "room": chapter["room"], "panel": chapter["panel"],
                     "duration_s": chapter["duration"], "tier": report.get("tier"),
                     "robot_visible_share": visible.get("visible_share"),
                     "longest_hidden_s": visible.get("longest_hidden_s"),
                     "still_fail": sum(1 for s in stills if not s.get("pass")), "stills": len(stills)})
        print(f"[gate] {stem}: {report.get('tier')} visible {visible.get('visible_share')} "
              f"hidden {visible.get('longest_hidden_s')} s stills fail {rows[-1]['still_fail']}/{rows[-1]['stills']}")
    (out / "chapter_gates.json").write_text(json.dumps(rows, indent=2) + "\n")

    residual = beat_residue(chapters, folder, out)
    (out / "beat_residue.json").write_text(json.dumps(residual, indent=2) + "\n")
    for row in residual:
        print(f"[gate] beat residue {row['stem']}: max diff {row['max_diff']:.2f} "
              f"({'FAIL' if row['fail'] else 'ok'})")

    films = {}
    for name in ("00_cerberus_showcase.mp4", "00_cerberus_showcase_extended.mp4"):
        path = folder / name
        if not path.is_file():
            continue
        info = streams(path)
        dur = duration(path)
        video = [s for s in info if s.get("codec_type") == "video"][0]
        audio = [s for s in info if s.get("codec_type") == "audio"]
        sheet = out / f"{Path(name).stem}_sheet.png"
        sh(["ffmpeg", "-y", "-v", "error", "-i", path, "-vf", f"fps={12 / dur:.6f},scale=640:360,tile=4x3",
            "-frames:v", "1", sheet])
        frames_dir = out / f"{Path(name).stem}_frames"
        frames_dir.mkdir(exist_ok=True)
        for index in range(12):
            t = (index + 0.5) * dur / 12
            sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
                frames_dir / f"f{index:02d}.png"])
        qa = out / f"{Path(name).stem}_stills.json"
        sh([sys.executable, REPO / "scripts" / "host" / "clip_qa.py", "--stills",
            *[str(p) for p in sorted(frames_dir.glob("f*.png"))], "--json", qa], allow_fail=True)
        films[name] = {"duration_s": round(dur, 3), "width": video.get("width"), "height": video.get("height"),
                       "fps": video.get("r_frame_rate"), "audio_streams": len(audio),
                       "black": black_frames(path), "still_checks": json.loads(qa.read_text()),
                       "sheet": str(sheet)}
        print(f"[gate] {name}: {dur:.2f} s {video.get('width')}x{video.get('height')} {video.get('r_frame_rate')} "
              f"audio {len(audio)} black {films[name]['black']['black_segments']}")
    (out / "film_gates.json").write_text(json.dumps({"dashes": dashes, "forbidden": forbidden, "films": films,
                                                     "chapters": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
