"""Assembly: ffmpeg primitives, chapter clips, segments and the cross-dissolved film.

Everything numeric (beat hold, dissolve, frame fit, overlay order) is the same as the s17b build scripts; this module
only takes its inputs from a ``Bundle`` instead of the repo layout.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

from .beats import beat_card, beat_layout
from .bundle import Bundle, Chapter
from .cards import FloorPlan, comparison_labels, end_card, room_card, stack_overview
from .qa.overlap import check_overlaps
from .strip import BEAT_PHASES, PANEL_PHASES, chapter_strip
from .style import Style

HALF_W, HALF_H = 960, 1080
FPS = 25


def sh(cmd, *, quiet: bool = True) -> None:
    env = {**os.environ}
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
    sh(["ffmpeg", "-y", "-v", "error", "-i", src, "-frames:v", str(int(frames)), "-an", "-c:v", "libx264",
        "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out])
    return out


def render_beat_video(style: Style, copy: dict, beat_key: str, duration: float, out: Path, work: Path) -> Path:
    frames_dir = work / f"beat_{beat_key}"
    if frames_dir.is_dir():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    total = int(round(duration * FPS))
    for index in range(total):
        beat_card(style, copy, beat_key, index / float(FPS), height=HALF_H).save(frames_dir / f"{index:05d}.png")
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", FPS, "-i", frames_dir / "%05d.png",
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out])
    return out


def chapter_overlay(style: Style, copy: dict, plan: FloorPlan | None, chapter: dict, robot_xy, t: float,
                    size: tuple[int, int]) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    live = t >= chapter.get("_beat_hold", 0.0) + chapter.get("_beat_dissolve", 0.0)
    phases = (PANEL_PHASES.get(chapter["panel"], ()) if (live or not chapter.get("beat"))
              else BEAT_PHASES.get(chapter["beat"], ()))
    conf = style["chapter_strip"]
    strip = chapter_strip(style, copy, phases, t, size[0] // 2)
    if strip is not None:
        layer.alpha_composite(strip, (size[0] // 2, int(conf["y"])))
    room = room_card(style, copy, plan, chapter["room"], robot_xy, t) if chapter.get("room") else None
    if room is not None:
        card, rise = room
        conf_room = style["room_card"]
        layer.alpha_composite(card, (int(conf_room["x"]), int(conf_room["y"] + rise)))
    return layer


def write_overlay_frames(style, copy, plan, chapter, robot_xy, duration: float, out_dir: Path) -> int:
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    total = int(round(duration * FPS))
    for index in range(total):
        chapter_overlay(style, copy, plan, chapter, robot_xy, index / float(FPS), (2 * HALF_W, HALF_H)).save(
            out_dir / f"{index:05d}.png")
    return total


def build_chapter(chapter: Chapter, bundle: Bundle, style: Style, copy: dict, folder: Path, work: Path,
                  plan: FloorPlan, robot_xy, panel_builder) -> dict:
    """One chapter clip: source window, right-hand panel or beat, overlay, exact frame fit."""
    stem = chapter.stem
    duration = float(chapter.duration)
    beat = chapter.beat
    hold = min(style["beat"]["hold_until_s"], max(duration - 1.0, 1.5)) if beat else 0.0
    dissolve = style["beat"]["dissolve_s"] if beat else 0.0
    info = {"stem": stem, "room": chapter.room, "panel": chapter.panel, "route": chapter.raw.get("route", ""),
            "start": chapter.start, "duration": duration, "beat": beat, "beat_hold_s": hold,
            "note": chapter.raw.get("note", ""), "films": list(chapter.film)}
    if chapter.panel == "slam":
        clip = chapter.source
        left = trim(clip, chapter.start, duration, work / f"{stem}_left.mp4", f"crop={HALF_W}:{HALF_H}:0:0")
        panel_duration = duration - hold if beat else duration
        right_panel = trim(clip, chapter.start, panel_duration, work / f"{stem}_panel.mp4",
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
        left = trim(chapter.source, chapter.start, duration, work / f"{stem}_left.mp4",
                    f"scale={HALF_W}:{HALF_H}:force_original_aspect_ratio=increase,crop={HALF_W}:{HALF_H}")
        panel = panel_builder(chapter, duration - hold if beat else duration, work / f"{stem}_panel.mp4")
        if beat:
            beat_video = render_beat_video(style, copy, beat, hold + dissolve, work / f"{stem}_beat.mp4", work)
            right = work / f"{stem}_right.mp4"
            sh(["ffmpeg", "-y", "-v", "error", "-i", beat_video, "-i", panel, "-filter_complex",
                f"[0:v][1:v]xfade=transition=fade:duration={dissolve:.3f}:offset={hold:.3f},format=yuv420p[v]",
                "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-t",
                f"{duration:.3f}", right])
        else:
            right = panel
    wanted = int(round(duration * FPS))
    left = fit_frames(left, wanted, work / f"{stem}_left_fit.mp4")
    right = fit_frames(right, wanted, work / f"{stem}_right_fit.mp4")
    base = work / f"{stem}_base.mp4"
    sh([sys.executable, Path(__file__).resolve().parents[3] / "scripts" / "compose_half_split.py",
        "--left", left, "--right", right, "--out", base, "--left-text", "", "--right-text", ""])
    chapter_dict = {**info, "_beat_hold": hold, "_beat_dissolve": dissolve}
    over_dir = work / f"{stem}_over"
    write_overlay_frames(style, copy, plan, chapter_dict, robot_xy, duration, over_dir)
    out = folder / f"{stem}.mp4"
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", FPS, "-i", over_dir / "%05d.png", "-i", base,
        "-filter_complex", "[1:v][0:v]overlay=0:0:format=auto,format=yuv420p[v]", "-map", "[v]", "-an",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", "-t",
        f"{duration:.3f}", out])
    return {**info, **probe(out), "file": out.name}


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


def title_segment(style: Style, copy: dict, hero: Path, out: Path, work: Path) -> Path:
    from PIL import ImageDraw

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


def comparison_segment(comparison, style: Style, copy: dict, out: Path, work: Path, key: str) -> tuple[Path, dict]:
    duration = float(comparison.duration)
    left = trim(comparison.left.source, comparison.left.start, duration, work / f"cmp_{key}_left.mp4",
                f"scale={HALF_W}:{HALF_H}:force_original_aspect_ratio=increase,crop={HALF_W}:{HALF_H}")
    right = trim(comparison.right.source, comparison.right.start, duration, work / f"cmp_{key}_right.mp4",
                 f"scale={HALF_W}:{HALF_H}:force_original_aspect_ratio=increase,crop={HALF_W}:{HALF_H}")
    base = work / f"cmp_{key}_base.mp4"
    sh([sys.executable, Path(__file__).resolve().parents[3] / "scripts" / "compose_half_split.py",
        "--left", left, "--right", right, "--out", base, "--left-text", "", "--right-text", ""])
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
    return out, {"duration_s": duration}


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


def build_all(bundle: Bundle, out_dir: Path, keys: list[str] | None = None, only: list[str] | None = None,
              force: bool = False) -> dict:
    """Build the chapters the films need, then the films. Same order and timings as the s17b scripts."""
    style = Style(bundle.style_path)
    copy = bundle.copy
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    plan = bundle.plan
    wanted = only or list(bundle.chapters)
    rows = []
    for stem in wanted:
        chapter = bundle.chapters[stem]
        target = out / f"{stem}.mp4"
        if target.is_file() and not force:
            rows.append({"stem": stem, **probe(target), "file": target.name, "room": chapter.room,
                         "panel": chapter.panel, "beat": chapter.beat, "duration": chapter.duration})
            continue
        rows.append(build_chapter(chapter, bundle, style, copy, out, work, plan,
                                  bundle.robot_at(chapter) if bundle.robot_at else None, bundle.panel_builder))
        print(f"[showcase] {stem}: {rows[-1]['duration_s']} s", flush=True)
    (out / "chapters.json").write_text(json.dumps(rows, indent=2) + "\n")
    films = {}
    for key in (keys or list(bundle.films)):
        order = bundle.films[key]
        segments = [title_segment(style, copy, bundle.hero, work / f"{key}_title.mp4", work)]
        segments.append(animated_segment(lambda t: stack_overview(style, copy, t, (2 * HALF_W, HALF_H)), 4.2,
                                         work / f"{key}_overview.mp4", work, f"{key}_overview"))
        for stem in order:
            segments.append(out / f"{stem}.mp4")
        comparison, cmp_info = comparison_segment(bundle.comparison[key], style, copy,
                                                  work / f"{key}_comparison.mp4", work, key)
        segments.append(comparison)
        segments.append(static_segment(end_card(style, copy, (2 * HALF_W, HALF_H)), 4.0,
                                       work / f"{key}_end.mp4", work, f"{key}_end"))
        name = "00_cerberus_showcase.mp4" if key == "short" else f"00_cerberus_showcase_{key}.mp4"
        path = out / name
        join(segments, path, style["transitions"]["dissolve_s"])
        films[key] = {"file": name, **probe(path), "chapters": len(order), "order": order}
        print(f"[showcase] {name}: {films[key]['duration_s']} s", flush=True)
    (out / "films.json").write_text(json.dumps(films, indent=2) + "\n")
    return {"chapters": rows, "films": films}
