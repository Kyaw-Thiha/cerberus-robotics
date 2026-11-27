#!/usr/bin/env python3
"""Build the session-11 showcase films from a manifest of already-gated clips.

Only clips that exist are used; a chapter whose clip is missing is skipped and named in the report, never filled with
older footage. Every chapter gets a lower-third caption strip drawn with PIL, so the labelling rules (policy, N, what
is simulated) travel with the film.

Usage::

    python3 scripts/host/build_showcase.py --manifest chapters.json --out 00_cerberus_showcase.mp4 \
        [--teaser 00_cerberus_teaser.mp4] [--gif 00_cerberus_teaser.gif] [--work /tmp/showcase]

Manifest::

    {"title": "Cerberus: Go2 + ARX5 in a simulated household", "subtitle": "...",
     "chapters": [{"clip": "02_house_tour_jeplo.mp4", "start": 4.0, "duration": 12.0,
                   "caption": "JEPLO - authors' released checkpoint, zero-shot, our LiDAR simulation"}]}
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

WIDTH, HEIGHT = 1920, 1080
FONT_CANDIDATES = (
    "/usr/share/fonts/TTF/JetBrainsMono-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {' '.join(cmd[:6])}...\n{result.stderr[-1500:]}")


def font(size: int):
    from PIL import ImageFont

    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def title_card(title: str, subtitle: str, out: Path, seconds: float = 4.0) -> Path:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (WIDTH, HEIGHT), (12, 14, 18))
    draw = ImageDraw.Draw(image)
    size = 78
    big, small = font(size), font(40)
    # a long title must not be clipped: shrink until it fits inside the frame with a margin
    while size > 24 and draw.textlength(title, font=big) > WIDTH - 140:
        size -= 4
        big = font(size)
    tw = draw.textlength(title, font=big)
    draw.text(((WIDTH - tw) / 2, HEIGHT / 2 - 90), title, font=big, fill=(235, 238, 242))
    if subtitle:
        sw = draw.textlength(subtitle, font=small)
        draw.text(((WIDTH - sw) / 2, HEIGHT / 2 + 30), subtitle, font=small, fill=(150, 160, 175))
    png = out.with_suffix(".png")
    image.save(png)
    clip = out.with_suffix(".mp4")
    run(["ffmpeg", "-y", "-loop", "1", "-i", str(png), "-t", f"{seconds:.3f}", "-r", "25",
         "-vf", f"scale={WIDTH}:{HEIGHT},format=yuv420p", "-c:v", "libx264", "-preset", "medium",
         "-crf", "20", str(clip)])
    return clip


def caption_strip(text: str, out: Path) -> Path:
    from PIL import Image, ImageDraw

    height = 118
    image = Image.new("RGBA", (WIDTH, height), (8, 9, 12, 205))
    draw = ImageDraw.Draw(image)
    draw.text((48, 34), text, font=font(38), fill=(240, 242, 246))
    png = out.with_suffix(".png")
    image.save(png)
    return png


def chapter_clip(clip: Path, start: float, duration: float, caption: str, work: Path, index: int,
                 lower_third: str | Path | None = None) -> Path:
    """Trim one chapter and burn its lower third in.

    ``lower_third`` is an optional ready-made 1920x118 PNG (for example the stack diagram with this chapter's module
    highlighted plus the caption); without it the plain text strip is drawn.
    """
    if lower_third and Path(lower_third).is_file():
        strip = Path(lower_third)
    else:
        strip = caption_strip(caption, work / f"caption_{index:02d}")
    out = work / f"chapter_{index:02d}.mp4"
    run(["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(clip),
         "-i", str(strip), "-filter_complex",
         (f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
          f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25[base];"
          f"[base][1:v]overlay=0:{HEIGHT - 118}:format=auto[v]"),
         "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
         "-pix_fmt", "yuv420p", str(out)])
    return out


def concat(parts: list[Path], out: Path, work: Path) -> None:
    listing = work / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out)])


def make_teaser(film: Path, out: Path, seconds: float) -> None:
    run(["ffmpeg", "-y", "-i", str(film), "-t", f"{seconds:.3f}", "-c:v", "libx264", "-preset", "medium",
         "-crf", "20", "-pix_fmt", "yuv420p", "-an", str(out)])


def make_gif(film: Path, out: Path, start: float, seconds: float) -> None:
    palette = out.with_suffix(".palette.png")
    run(["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(film),
         "-vf", "fps=12,scale=960:-1:flags=lanczos,palettegen", str(palette)])
    run(["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(film), "-i", str(palette),
         "-lavfi", "fps=12,scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse", str(out)])


def probe(path: Path) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                             "format=duration,size:stream=width,height,r_frame_rate", "-of", "json", str(path)],
                            capture_output=True, text=True, check=False)
    return json.loads(result.stdout or "{}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--teaser", default=None)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--work", default="/tmp/s11_showcase")
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.manifest).read_text())
    base = Path(args.manifest).resolve().parent
    work = Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    parts = [title_card(spec.get("title", "Cerberus"), spec.get("subtitle", ""), work / "title")]
    skipped = []
    for index, chapter in enumerate(spec.get("chapters", [])):
        clip = Path(chapter["clip"])
        if not clip.is_absolute():
            clip = base / clip
        if not clip.exists():
            skipped.append(f"{clip.name}: missing")
            continue
        parts.append(chapter_clip(clip, float(chapter.get("start", 0.0)), float(chapter["duration"]),
                                  chapter["caption"], work, index, chapter.get("lower_third")))
    if len(parts) == 1:
        raise SystemExit("no chapters resolved; nothing to build")
    out = Path(args.out)
    concat(parts, out, work)
    info = probe(out)
    print(json.dumps({"out": str(out), "skipped": skipped, "probe": info}, indent=2))
    if args.teaser:
        make_teaser(out, Path(args.teaser), 12.0)
    if args.gif:
        make_gif(out, Path(args.gif), 6.0, 8.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
