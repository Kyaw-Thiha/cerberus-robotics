#!/usr/bin/env python3
"""Session 14: build BOTH showcase films from whatever is in the clip folder.

    python3 scripts/host/s14_films.py --folder outputs/videos/<date>_s14 [--no-build] [--date "27 November 2026"]

Owner feedback this file answers:

* the stage chip bar (sim / streams / SLAM / ...) is GONE -- every on-screen element is one small caption line plus a
  small clock badge, nothing else;
* no session number appears on screen anywhere (the date of the video does, if anything);
* the title card is the OLD design again: a hero shot of the robot seen from behind in the house, a soft dark gradient
  on ONE side with "Cerberus", the one-line description and the date;
* the film ends on the results card.

A missing chapter clip is skipped and named in NOTES.md; no older footage is ever substituted. Both films are built
only from the folder given on the command line.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 1920, 1080
CAPTION_H = 64
FONT_CANDIDATES = (
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

#: Honest, one-line labels. No session names, no stage names, no chip bar.
CAPTIONS = {
    "01_ppo_house_tour": "PPO trained in simulation, arm modelled as a randomised payload",
    "02_adapted_chase_map": "JEPLO fine-tuned in our simulation with the arm mass randomised",
    "03_adapted_chase_lidar": "JEPLO fine-tuned in our simulation, with the depth image it senses",
    "04_ppo_vs_jeplo": "PPO (ours) and JEPLO fine-tuned, same route and seed, one run each",
    "05_route_wing": "JEPLO fine-tuned in our simulation, another wing of the house",
    "06_slam_map_building": "SLAM on the recorded simulated LiDAR stream, time-aligned",
    "07_limiter_ab": "Safety limiter on and off, ten seeds each",
    "08_map_planning": "Occupancy map and the planner's hull-checked path",
    "09_released_vs_adapted": "Left: fine-tuned in our simulation. Right: released checkpoint, zero-shot",
    "10_pick_and_place_in_house": "Scripted grasp, ground-truth object pose",
    "11_pick_and_place_arm": "Scripted grasp, ground-truth object pose",
    "12_speed_sweep": "Commanded speed sweep, open floor, three seeds",
}


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {' '.join(cmd[:8])}\n{result.stderr[-1500:]}")


def font(size: int):
    from PIL import ImageFont

    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def probe_duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=False).stdout
    try:
        return float(json.loads(out or "{}").get("format", {}).get("duration", 0.0) or 0.0)
    except ValueError:
        return 0.0


def clock(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f"{int(seconds) // 60:d}:{int(seconds) % 60:02d}"


def caption_bar(text: str, badge: str, out_png: Path) -> Path:
    """One small caption line at the bottom left, a small clock badge at the bottom right. Nothing else."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (WIDTH, CAPTION_H), (6, 7, 9, 170))
    draw = ImageDraw.Draw(image)
    draw.text((28, 18), text, font=font(26), fill=(238, 240, 244))
    if badge:
        tw = draw.textlength(badge, font=font(24))
        draw.text((WIDTH - 28 - tw, 19), badge, font=font(24), fill=(196, 202, 212))
    image.save(out_png)
    return out_png


def hero_overlay(title: str, subtitle: str, day: str, out_png: Path) -> Path:
    """Soft dark gradient on the LEFT third with the title, the one-line description and the date."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    # gradient panel: opaque near the left edge, fading out by 46 % of the width
    panel_w = int(WIDTH * 0.46)
    for x in range(panel_w):
        t = x / max(panel_w - 1, 1)
        alpha = int(232 * (1.0 - t) ** 1.6)
        draw.line([(x, 0), (x, HEIGHT)], fill=(6, 8, 12, alpha))
    draw.text((96, int(HEIGHT * 0.40)), title, font=font(112), fill=(248, 249, 251))
    draw.text((100, int(HEIGHT * 0.40) + 138), subtitle, font=font(40), fill=(206, 212, 222))
    draw.text((100, int(HEIGHT * 0.40) + 200), day, font=font(32), fill=(160, 168, 180))
    image.save(out_png)
    return out_png


def still_card(title: str, subtitle: str, day: str, out_png: Path) -> Path:
    """Fallback title when no hero render exists: the same layout on a dark background."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (WIDTH, HEIGHT), (10, 11, 14))
    draw = ImageDraw.Draw(image)
    draw.text((96, int(HEIGHT * 0.40)), title, font=font(112), fill=(248, 249, 251))
    draw.text((100, int(HEIGHT * 0.40) + 138), subtitle, font=font(40), fill=(206, 212, 222))
    draw.text((100, int(HEIGHT * 0.40) + 200), day, font=font(32), fill=(160, 168, 180))
    image.save(out_png)
    return out_png


def chapter(clip: Path, start: float, duration: float, caption: str, work: Path, index: int,
            *, burn_caption: bool = False) -> Path | None:
    """Trim one chapter and fit it to the frame (crop, never letterbox).

    ``burn_caption`` is only used for a chapter that carries no label of its own (a raw render). The composed clips
    already have their one small caption line and their clock/goal, so a second bar would cover it -- and the owner
    asked for ONE line, not two.
    """
    if not clip.is_file():
        return None
    available = probe_duration(clip)
    if available <= 1.5:
        return None
    start = max(0.0, min(float(start), available - 1.5))
    duration = max(2.0, min(float(duration), available - start))
    part = work / f"chapter_{index:02d}.mp4"
    fit = (f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
           f"crop={WIDTH}:{HEIGHT},setsar=1,fps=25")
    if burn_caption:
        badge = f"{clock(start)} / {clock(available)}"
        strip = caption_bar(caption, badge, work / f"cap_{index:02d}.png")
        filt = f"{fit}[base];[base][1:v]overlay=0:{HEIGHT - CAPTION_H}:format=auto[v]"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(clip),
             "-i", str(strip), "-filter_complex", filt, "-map", "[v]", "-an",
             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", str(part)])
    else:
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(clip),
             "-filter_complex", f"{fit}[v]", "-map", "[v]", "-an",
             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", str(part)])
    return part


def title_block(folder: Path, work: Path, title: str, subtitle: str, day: str) -> Path:
    """The old-style title: hero render of the robot from behind, gradient and text on the left."""
    hero = folder / "00_title_hero.mp4"
    overlay = hero_overlay(title, subtitle, day, work / "hero_overlay.png")
    out = work / "title.mp4"
    if hero.is_file() and probe_duration(hero) >= 2.0:
        seconds = min(6.0, max(4.0, probe_duration(hero)))
        # a slow push-in (about 4 % over the shot) on the hero frame, then the gradient panel
        zoom = ("scale=2112:1188,zoompan=z='min(zoom+0.0009,1.045)':x='iw/2-(iw/zoom/2)':"
                "y='ih/2-(ih/zoom/2)':d=1:s=1920x1080:fps=25")
        run(["ffmpeg", "-y", "-v", "error", "-t", f"{seconds:.2f}", "-i", str(hero), "-i", str(overlay),
             "-filter_complex",
             (f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},"
              f"setsar=1,fps=25,{zoom}[base];[base][1:v]overlay=0:0:format=auto[v]"),
             "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-pix_fmt", "yuv420p", str(out)])
        return out
    card = still_card(title, subtitle, day, work / "title_still.png")
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(card), "-t", "4", "-r", "25",
         "-vf", f"scale={WIDTH}:{HEIGHT},format=yuv420p", "-c:v", "libx264", "-preset", "medium",
         "-crf", "20", str(out)])
    return out


def still_chapter(png: Path, seconds: float, work: Path, name: str) -> Path | None:
    """A figure card (the fine-tune evidence plot) as a chapter."""
    if not png.is_file():
        return None
    out = work / f"{name}.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(png), "-t", f"{seconds:.1f}", "-r", "25",
         "-vf", (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
                 f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x0a0b0e,setsar=1,format=yuv420p"),
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", str(out)])
    return out


def end_block(folder: Path, work: Path) -> Path | None:
    png = folder / "results.png"
    if not png.is_file():
        return None
    out = work / "end.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(png), "-t", "8", "-r", "25",
         "-vf", (f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
                 f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x0a0b0e,setsar=1,format=yuv420p"),
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", str(out)])
    return out


def concat(parts: list[Path], out: Path, work: Path) -> None:
    listing = work / f"concat_{out.stem}.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out)])


# (clip stem, start, duration)
SHORT = [
    ("02_adapted_chase_map", 2.0, 20.0),
    ("03_adapted_chase_lidar", 1.5, 18.0),
]
EXTENDED = [
    ("03_adapted_chase_lidar", 1.5, 22.0),
    ("02_adapted_chase_map", 2.0, 22.0),
]


def build(folder: Path, work: Path, plan, title: str, subtitle: str, day: str, out: Path) -> dict:
    parts = [title_block(folder, work, title, subtitle, day)]
    used: list[str] = []
    for index, entry in enumerate(plan):
        name, start, duration = entry[:3]
        burn = bool(entry[3]) if len(entry) > 3 else False
        clip = folder / f"{name}.mp4"
        part = chapter(clip, start, duration, CAPTIONS.get(name, name), work, index, burn_caption=burn)
        if part is not None:
            parts.append(part)
            used.append(name)
    evidence = still_chapter(folder / "finetune_evidence.png", 7.0, work, "evidence")
    if evidence is not None:
        parts.append(evidence)
    end = end_block(folder, work)
    if end is not None:
        parts.append(end)
    concat(parts, out, work)
    return {"out": str(out), "duration_s": round(probe_duration(out), 2), "chapters": len(used), "used": used}


def write_notes(folder: Path, present: list[str], missing: list[str], results: dict, day: str) -> Path:
    lines = [
        f"# Cerberus clips - {day}",
        "",
        "Robot: the pipeline's canonical fused Go2 + ARX5 (arm stowed). House: GRScenes-100 home",
        "`MV7J6NIKTKJZ2AABAAAAADQ8_usd`, doors open, scene collision.",
        "",
        ("Labels: JEPLO adapted = **fine-tuned in our simulation with the arm mass randomised**; JEPLO released = "
         "**authors' released checkpoint, zero-shot**; PPO = **trained by us, legs-only with the arm as a randomised "
         "payload**; SLAM = **run on the recorded simulated LiDAR stream, time-aligned**; grasp = **scripted, "
         "ground-truth object pose**. N is stated on every comparison."),
        "",
        "## Clips present",
        "",
    ]
    lines += [f"- `{name}`" for name in present] or ["(none yet)"]
    lines += ["", "## Chapters left out (clip missing - no older footage is substituted)", ""]
    lines += [f"- `{name}`" for name in missing] or ["(none)"]
    lines += ["", "## Films", ""]
    for key, label in (("short", "00_cerberus_showcase.mp4"), ("extended", "00_cerberus_showcase_extended.mp4")):
        got = results.get(key)
        lines.append(f"- `{label}`: {got['duration_s'] if got else 0} s, {got['chapters'] if got else 0} chapters"
                     f" ({', '.join(got['used']) if got and got['used'] else 'none'})")
    lines += [
        "",
        "## Rebuild both films from whatever is in this folder",
        "",
        "```",
        f"python3 scripts/host/s14_films.py --folder {folder}",
        "```",
        "",
        "## On-screen rules applied here",
        "",
        "- no stage chip bar anywhere; one small caption line and a small clock badge per chapter;",
        "- no session number in any on-screen text (the date is the only date shown);",
        "- title card: a hero shot of the robot from behind in the house, a soft gradient on one side with the title,",
        "  the one-line description and the date; the film ends on the results card.",
    ]
    path = folder / "NOTES.md"
    if path.is_file() and path.read_text().strip():
        # NEVER clobber hand-written session notes: the film report goes to FILMS.md, and NOTES.md keeps the
        # campaign record the owner reads (this file used to overwrite it, which lost a session's notes).
        path = folder / "FILMS.md"
    existing = path.read_text() if path.is_file() else ""
    # keep any session-specific notes below the generated header
    marker = "\n<!-- keep -->\n"
    tail = existing.split(marker, 1)[1] if marker in existing else ""
    path.write_text("\n".join(lines) + "\n" + (marker + tail if tail else ""))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default=str(REPO / "outputs" / "videos" / f"{datetime.now(UTC).date().isoformat()}_s14"))
    parser.add_argument("--date", default=None, help="the on-screen date (default: today, 'DD Month YYYY')")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--plan", default=None,
                        help="JSON with {\"short\": [[clip,start,dur,burn],...], \"extended\": [...]} instead of the "
                             "built-in session-14 plans (session 15 builds both films from its own chapters)")
    args = parser.parse_args(argv)
    folder = Path(args.folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    work = folder / "_build"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    day = args.date or datetime.now(UTC).strftime("%d %B %Y").lstrip("0")
    title = "Cerberus"
    subtitle = "Go2 + ARX5 in a simulated household"
    plan_short, plan_extended, plan_captions = SHORT, EXTENDED, {}
    if args.plan:
        data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        plan_short = [tuple(row) for row in data.get("short") or []]
        plan_extended = [tuple(row) for row in data.get("extended") or []]
        plan_captions = dict(data.get("captions") or {})
        CAPTIONS.update(plan_captions)
    known = sorted({row[0] for row in list(plan_short) + list(plan_extended)} | set(CAPTIONS))
    present = [n for n in known if (folder / f"{n}.mp4").is_file()]
    missing = [n for n in known if n not in present]

    results: dict = {}
    if not args.no_build:
        if any((folder / f"{n}.mp4").is_file() for n, _s, _d in plan_short):
            results["short"] = build(folder, work, plan_short, title, subtitle, day,
                                     folder / "00_cerberus_showcase.mp4")
        if any((folder / f"{n}.mp4").is_file() for n, _s, _d in plan_extended):
            results["extended"] = build(folder, work, plan_extended, title, subtitle, day,
                                        folder / "00_cerberus_showcase_extended.mp4")
    notes = write_notes(folder, present, missing, results, day)
    report = {"folder": str(folder), "date": day, "present": present, "missing": missing, "films": results,
              "notes": str(notes)}
    (folder / "films.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
