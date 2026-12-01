#!/usr/bin/env python3
"""Session 17 track F2: build both v2 films from the plan, the copy and the style configs.

Per chapter: the recorded render trimmed to the window (left half), its panel re-drawn from that recording's log for
exactly that window (right half, or the explainer beat card for the first seconds), then the overlay (room card,
chapter strip) on top. Chapters, title, stack overview, the zero-shot comparison and the end card are joined with one
0.5 s cross-dissolve everywhere.

Nothing is invented here: the footage, the panel data and the claims all come from the recording in the plan file.

    python3 scripts/host/s17b_films.py --data DIR --out outputs/videos/<date>_s17_recut2 [--only STEM] [--film short]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s17b_overlay import (  # noqa: E402
    COPY_FILE, STYLE_FILE, FloorPlan, Style, beat_card, beat_layout, chapter_overlay, check_overlaps,
    comparison_labels, copy_config, end_card, scan_copy, stack_overview,
)

REPO = Path(__file__).resolve().parents[2]
PLAN_FILE = REPO / "configs" / "films" / "film_plan_s17b.yaml"
FPS = 25
HALF_W, HALF_H = 960, 1080
SLAM_CLIP = "06_slam_map_building.mp4"


def sh(cmd: list[str], *, quiet: bool = True) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=False, env=env)
    if result.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(str(c) for c in cmd[:8])}\n{result.stderr[-2500:]}")
    if not quiet and result.stdout:
        print(result.stdout.strip())


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,nb_frames,r_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=False).stdout
    data = json.loads(out or "{}")
    stream = (data.get("streams") or [{}])[0]
    return {"width": int(stream.get("width", 0)), "height": int(stream.get("height", 0)),
            "frames": int(stream.get("nb_frames") or 0),
            "duration_s": round(float(data.get("format", {}).get("duration", 0.0) or 0.0), 3)}


def trim(src: Path, start: float, duration: float, out: Path, vf: str) -> Path:
    sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", src,
        "-vf", f"{vf},setsar=1,fps={FPS}", "-an", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", out])
    return out


def fit_frames(src: Path, frames: int, out: Path) -> Path:
    """Trim (or pad by holding the last frame) to an exact frame count, so the two halves can be joined."""
    sh(["ffmpeg", "-y", "-v", "error", "-i", src, "-frames:v", str(int(frames)), "-an", "-c:v", "libx264",
        "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out])
    return out


def robot_at(data: Path, route: str, t: float) -> tuple[float, float] | None:
    npz = data / route / "tour.npz"
    if not npz.is_file():
        return None
    log = np.load(npz, allow_pickle=True)
    times = np.asarray(log["t"], dtype=float)
    index = int(np.argmin(np.abs(times - t)))
    pos = np.asarray(log["root_pos"], dtype=float)[index]
    return float(pos[0]), float(pos[1])


def panel_caption(copy: dict, chapter: dict) -> str:
    return copy["panel_captions"].get(chapter["panel"], "")


def build_panel(chapter: dict, data: Path, copy: dict, out: Path) -> Path:
    tour = data / chapter["route"]
    cmd = [sys.executable, REPO / "scripts" / "render_data_panel.py",
           "--log", tour / "tour.npz", "--panel", chapter["panel"],
           "--width", HALF_W, "--height", HALF_H, "--fps", FPS,
           "--start", f"{chapter['start']:.3f}", "--duration", f"{chapter['_panel_duration']:.3f}",
           "--caption", panel_caption(copy, chapter), "--rooms", data / "stops.json", "--out", out]
    if chapter["panel"] == "footprint":
        cmd += ["--footprint", "0.604,0.324", "--door-zones", tour / "plan_s16.json"]
    if chapter["panel"] == "gait":
        cmd += ["--gait-window", f"{chapter['_panel_duration'] + 1.0:.1f}"]
    sh(cmd)
    return out


def beat_rows_revealed(beat: dict, t: float, style: Style) -> int:
    conf = style["beat"]
    return sum(1 for index in range(len(beat["rows"]))
               if t >= conf["first_row_s"] + index * conf["row_stagger_s"])


def render_beat_video(style: Style, copy: dict, beat_key: str, duration: float, out: Path, work: Path) -> Path:
    from PIL import Image

    frames_dir = work / f"beat_{beat_key}"
    if frames_dir.is_dir():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    total = int(round(duration * FPS))
    for index in range(total):
        t = index / float(FPS)
        # the beat card is the right half itself; it is NOT an overlay element (see the residue note in s17b_overlay)
        beat_card(style, copy, beat_key, t, height=HALF_H).save(frames_dir / f"{index:05d}.png")
    _ = Image
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", FPS, "-i", frames_dir / "%05d.png",
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out])
    return out


def write_overlay_frames(style: Style, copy: dict, plan: FloorPlan, chapter: dict, robot_xy, duration: float,
                         out_dir: Path) -> int:
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    total = int(round(duration * FPS))
    for index in range(total):
        t = index / float(FPS)
        layer = chapter_overlay(style, copy, plan, chapter, robot_xy, t, (2 * HALF_W, HALF_H))
        layer.save(out_dir / f"{index:05d}.png")
    return total


def build_chapter(chapter: dict, data: Path, style: Style, copy: dict, folder: Path, work: Path,
                  plan: FloorPlan) -> dict:
    stem = chapter["stem"]
    duration = float(chapter["duration"])
    beat = chapter.get("beat")
    hold = min(style["beat"]["hold_until_s"], max(duration - 1.0, 1.5)) if beat else 0.0
    dissolve = style["beat"]["dissolve_s"] if beat else 0.0
    chapter = {**chapter, "_beat_hold": hold, "_beat_dissolve": dissolve,
               "_panel_duration": duration - hold if beat else duration}

    if chapter["panel"] == "slam":
        clip = data / "_clips" / SLAM_CLIP
        left = trim(clip, chapter["start"], duration, work / f"{stem}_left.mp4", f"crop={HALF_W}:{HALF_H}:0:0")
        # the SLAM panel comes from the session 16 composed clip; the right half is the panel itself, so a beat is
        # cut into it exactly as for a drawn panel (this branch used to drop the beat silently)
        panel_duration = duration - hold if beat else duration
        right_panel = trim(clip, chapter["start"], panel_duration, work / f"{stem}_panel.mp4",
                           f"crop={HALF_W}:{HALF_H}:{HALF_W}:0")
        if beat:
            beat_video = render_beat_video(style, copy, beat, hold + dissolve, work / f"{stem}_beat.mp4", work)
            right = work / f"{stem}_right.mp4"
            sh(["ffmpeg", "-y", "-v", "error", "-i", beat_video, "-i", right_panel, "-filter_complex",
                f"[0:v][1:v]xfade=transition=fade:duration={dissolve:.3f}:offset={hold:.3f},format=yuv420p[v]",
                "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-t",
                f"{duration:.3f}", right])
        else:
            right = right_panel
    else:
        left = trim(data / chapter["route"] / f"{chapter['route']}.mp4", chapter["start"], duration,
                    work / f"{stem}_left.mp4",
                    f"scale={HALF_W}:{HALF_H}:force_original_aspect_ratio=increase,crop={HALF_W}:{HALF_H}")
        panel = build_panel(chapter, data, copy, work / f"{stem}_panel.mp4")
        if beat:
            beat_video = render_beat_video(style, copy, beat, hold + dissolve, work / f"{stem}_beat.mp4", work)
            right = work / f"{stem}_right.mp4"
            sh(["ffmpeg", "-y", "-v", "error", "-i", beat_video, "-i", panel, "-filter_complex",
                f"[0:v][1:v]xfade=transition=fade:duration={dissolve:.3f}:offset={hold:.3f},format=yuv420p[v]",
                "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-t",
                f"{duration:.3f}", right])
        else:
            right = panel

    wanted_frames = int(round(duration * FPS))
    left = fit_frames(left, wanted_frames, work / f"{stem}_left_fit.mp4")
    right = fit_frames(right, wanted_frames, work / f"{stem}_right_fit.mp4")
    base = work / f"{stem}_base.mp4"
    sh([sys.executable, REPO / "scripts" / "compose_half_split.py", "--left", left, "--right", right,
        "--out", base, "--left-text", "", "--right-text", ""])
    robot_xy = robot_at(data, chapter["route"] if chapter["panel"] != "slam" else "tour_loop",
                        float(chapter["start"]))
    over_dir = work / f"{stem}_over"
    frames = write_overlay_frames(style, copy, plan, chapter, robot_xy, duration, over_dir)
    out = folder / f"{stem}.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", FPS, "-i", over_dir / "%05d.png", "-i", base,
        "-filter_complex", "[1:v][0:v]overlay=0:0:format=auto,format=yuv420p[v]", "-map", "[v]", "-an",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", "-t",
        f"{duration:.3f}", out])
    info = probe(out)
    return {**{k: v for k, v in chapter.items() if not k.startswith("_")}, **info, "file": out.name,
            "overlay_frames": frames, "beat_hold_s": hold}


def static_segment(image, duration: float, out: Path, work: Path, name: str) -> Path:
    frame = work / f"{name}.png"
    image.save(frame)
    sh(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", FPS, "-i", frame, "-t", f"{duration:.3f}",
        "-vf", f"fps={FPS},format=yuv420p", "-an", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", out])
    return out


def animated_segment(render, duration: float, out: Path, work: Path, name: str) -> Path:
    frames_dir = work / f"{name}_frames"
    if frames_dir.is_dir():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    total = int(round(duration * FPS))
    for index in range(total):
        render(index / float(FPS)).convert("RGB").save(frames_dir / f"{index:05d}.png")
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", FPS, "-i", frames_dir / "%05d.png",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", out])
    return out


def title_segment(style: Style, copy: dict, data: Path, out: Path, work: Path) -> Path:
    from PIL import Image, ImageDraw

    hero = data / "_clips" / "title_hero.mp4"
    duration = 6.0
    layer = Image.new("RGBA", (2 * HALF_W, HALF_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    conf = style["title_card"]
    width = 2 * HALF_W
    panel_w = int(width * conf["gradient_w"])
    for x in range(panel_w):
        frac = x / max(panel_w - 1, 1)
        alpha = int(232 * (1.0 - frac) ** 1.6)
        draw.line([(x, 0), (x, HALF_H)], fill=(*style.colour("shadow")[:3], alpha))
    draw.text((96, int(HALF_H * 0.40)), copy["title"]["title"], font=style.font(conf["title_size"], True),
              fill=style.colour("text"))
    draw.text((100, int(HALF_H * 0.40) + 138), copy["title"]["subtitle"],
              font=style.font(conf["subtitle_size"]), fill=style.colour("text_dim"))
    draw.text((100, int(HALF_H * 0.40) + 200), copy["title"]["date"], font=style.font(conf["date_size"]),
              fill=style.colour("text_faint"))
    frame = work / "title_overlay.png"
    layer.save(frame)
    sh(["ffmpeg", "-y", "-v", "error", "-t", f"{duration}", "-i", hero, "-i", frame, "-filter_complex",
        f"[0:v]scale={2 * HALF_W}:{HALF_H},setsar=1,fps={FPS}[b];[b][1:v]overlay=0:0,format=yuv420p[v]",
        "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "18", "-preset", "medium", out])
    return out


def comparison_segment(plan_yaml: dict, data: Path, style: Style, copy: dict, out: Path, work: Path,
                       key: str) -> tuple[Path, dict]:
    spec = plan_yaml["comparison"][key]
    left_spec, right_spec = spec["left"], spec["right"]
    duration = float(left_spec["duration"])
    left = trim(data / plan_yaml["comparison"]["left_route"] / f"{plan_yaml['comparison']['left_route']}.mp4",
                float(left_spec["start"]), duration, work / f"cmp_{key}_left.mp4",
                f"scale={HALF_W}:{HALF_H}:force_original_aspect_ratio=increase,crop={HALF_W}:{HALF_H}")
    right = trim(data / plan_yaml["comparison"]["right_route"] / f"{plan_yaml['comparison']['right_route']}.mp4",
                 float(right_spec["start"]), duration, work / f"cmp_{key}_right.mp4",
                 f"scale={HALF_W}:{HALF_H}:force_original_aspect_ratio=increase,crop={HALF_W}:{HALF_H}")
    base = work / f"cmp_{key}_base.mp4"
    sh([sys.executable, REPO / "scripts" / "compose_half_split.py", "--left", left, "--right", right,
        "--out", base, "--left-text", "", "--right-text", ""])
    frames_dir = work / f"cmp_{key}_over"
    if frames_dir.is_dir():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    total = int(round(duration * FPS))
    for index in range(total):
        comparison_labels(style, copy, index / float(FPS), duration, (2 * HALF_W, HALF_H)).save(
            frames_dir / f"{index:05d}.png")
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", FPS, "-i", frames_dir / "%05d.png", "-i", base,
        "-filter_complex", "[1:v][0:v]overlay=0:0:format=auto,format=yuv420p[v]", "-map", "[v]", "-an",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-t", f"{duration:.3f}", out])
    return out, {"spec": spec, "duration_s": duration}


def join(segments: list[Path], out: Path, dissolve: float) -> Path:
    durations = [probe(path)["duration_s"] for path in segments]
    inputs: list[str] = []
    for path in segments:
        inputs += ["-i", str(path)]
    filt = []
    previous = "[0:v]"
    offset = durations[0] - dissolve
    for index in range(1, len(segments)):
        label = f"[v{index}]"
        filt.append(f"{previous}[{index}:v]xfade=transition=fade:duration={dissolve:.3f}:offset={offset:.3f}{label}")
        previous = label
        offset += durations[index] - dissolve
    sh(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(filt), "-map", previous, "-an",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", out])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with the route folders, _clips/, place_grid.npz")
    parser.add_argument("--out", required=True, help="delivery folder")
    parser.add_argument("--plan", default=str(PLAN_FILE))
    parser.add_argument("--only", default="", help="comma list of chapter stems")
    parser.add_argument("--film", default="", help="short | extended (default: both)")
    parser.add_argument("--force", action="store_true", help="rebuild chapters that already exist")
    args = parser.parse_args(argv)
    data = Path(args.data).resolve()
    folder = Path(args.out).resolve()
    work = folder / "_work"
    folder.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    style = Style(STYLE_FILE)
    copy = copy_config(COPY_FILE)
    plan_yaml = yaml.safe_load(Path(args.plan).read_text(encoding="utf-8"))
    plan = FloorPlan(data / "place_grid.npz")

    copy_problems = scan_copy(COPY_FILE)
    if copy_problems:
        raise SystemExit("copy check failed: " + "; ".join(copy_problems))
    print("[films] copy check clean (no dashes, no forbidden phrases)")

    beats_used = {c["beat"] for c in plan_yaml["chapters"] if c.get("beat")}
    for beat in sorted(beats_used):
        problems = check_overlaps(beat_layout(style, copy, beat))
        if problems:
            raise SystemExit(f"beat {beat}: overlapping elements: {problems}")
    print(f"[films] beat layout clean for {sorted(beats_used)}")

    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    rows: list[dict] = []
    chapters = {c["stem"]: c for c in plan_yaml["chapters"]}
    targets = [c for c in plan_yaml["chapters"] if not wanted or c["stem"] in wanted]
    previous = {}
    record = folder / "chapters.json"
    if record.is_file():
        previous = {row["stem"]: row for row in json.loads(record.read_text())}
    for chapter in targets:
        existing = folder / f"{chapter['stem']}.mp4"
        if existing.is_file() and not args.force and chapter["stem"] in previous:
            rows.append(previous[chapter["stem"]])
            print(f"[films] chapter {chapter['stem']}: reused", flush=True)
            continue
        print(f"[films] chapter {chapter['stem']} ...", flush=True)
        rows.append(build_chapter(chapter, data, style, copy, folder, work, plan))
    if wanted:  # keep the other chapters' rows so the film build can reuse them
        merged = {**previous, **{row["stem"]: row for row in rows}}
        rows = [merged[stem] for stem in merged]
    (folder / "chapters.json").write_text(json.dumps(rows, indent=2) + "\n")

    if wanted:
        return 0

    films = {}
    for key in (["short", "extended"] if not args.film else [args.film]):
        order = plan_yaml["films"][key]["order"]
        segments = [title_segment(style, copy, data, work / f"{key}_title.mp4", work)]
        segments.append(animated_segment(lambda t: stack_overview(style, copy, t, (2 * HALF_W, HALF_H)), 4.2,
                                         work / f"{key}_overview.mp4", work, f"{key}_overview"))
        for stem in order:
            if stem not in chapters:
                raise SystemExit(f"film {key}: no chapter {stem} in the plan")
            segments.append(folder / f"{stem}.mp4")
        comparison, cmp_info = comparison_segment(plan_yaml, data, style, copy, work / f"{key}_comparison.mp4",
                                                  work, key)
        segments.append(comparison)
        segments.append(static_segment(end_card(style, copy, (2 * HALF_W, HALF_H)), 4.0,
                                       work / f"{key}_end.mp4", work, f"{key}_end"))
        out = folder / ("00_cerberus_showcase.mp4" if key == "short" else "00_cerberus_showcase_extended.mp4")
        join(segments, out, style["transitions"]["dissolve_s"])
        films[key] = {"file": out.name, **probe(out), "chapters": len(order), "order": order,
                      "comparison": cmp_info}
        print(f"[films] {out.name}: {films[key]['duration_s']} s", flush=True)
    (folder / "films.json").write_text(json.dumps(films, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
