#!/usr/bin/env python3
"""Contact sheet for the visual gate: N frames spread over a clip, plus the first and last, on one PNG.

The automatic gate can pass a clip that still shows the wrong thing (session 6's robot stood still while a
log-checking gate said "walk"). This tool produces the picture a human looks at: every frame numbered with its
timestamp, so "the robot is in a different room" can be checked by eye.

Usage:
  python3 scripts/host/contact_sheet.py --clip clip.mp4 --out sheet.png [--frames 12] [--keep-frames DIR]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"


def probe_s(clip: Path) -> tuple[float, float]:
    """(duration, fps) from ffprobe; the last presentable frame is at duration - 1/fps."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate:format=duration", "-of", "json", str(clip)],
                         capture_output=True, text=True, check=True)
    import json

    data = json.loads(out.stdout)
    num, _, den = str(data["streams"][0]["r_frame_rate"]).partition("/")
    fps = float(num) / float(den or 1)
    return float(data["format"]["duration"]), max(fps, 1.0)


def extract(clip: Path, at_s: float, out: Path, width: int | None = None, *, tail: bool = False) -> Path:
    if tail:  # a seek at/after the last frame's PTS returns nothing; read the last 0.2 s instead
        cmd = ["ffmpeg", "-y", "-v", "error", "-sseof", "-0.2", "-i", str(clip), "-frames:v", "1"]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, at_s):.3f}", "-i", str(clip), "-frames:v", "1"]
    if width:
        cmd += ["-vf", f"scale={int(width)}:-2"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True)
    return out


def sheet(frames: list[Path], out: Path, times: list[float], *, cols: int = 4) -> Path:
    images = [Image.open(path).convert("RGB") for path in frames]
    width = max(image.width for image in images)
    cell_h = max(image.height for image in images)
    font = ImageFont.truetype(FONT, max(14, width // 28))
    pad = 6
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (width + pad) + pad, rows * (cell_h + pad) + pad), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    for index, (image, at) in enumerate(zip(images, times)):
        row, col = divmod(index, cols)
        x = pad + col * (width + pad)
        y = pad + row * (cell_h + pad)
        canvas.paste(image, (x, y))
        label = f"#{index + 1:02d}  {at:05.2f}s"
        draw.rectangle([x, y, x + image.width, y + int(font.size * 1.7)], fill=(0, 0, 0))
        draw.text((x + 4, y + 2), label, font=font, fill=(255, 255, 255))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clip", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--keep-frames", default=None, help="directory for the individual frames")
    parser.add_argument("--width", type=int, default=480, help="width of each sheet cell (default 480)")
    args = parser.parse_args(argv)
    clip = Path(args.clip)
    if not clip.is_file():
        print(f"contact_sheet: missing {clip}", file=sys.stderr)
        return 2
    duration, fps = probe_s(clip)
    last_valid = max(0.0, duration - 1.0 / fps)
    count = max(2, int(args.frames))
    # at least 10 evenly spaced frames AND the first and last: the two ends catch a camera that ends at a door
    times = sorted({0.0, last_valid,
                    *[round(last_valid * (i + 0.5) / count, 3) for i in range(count)]})
    workdir = Path(args.keep_frames) if args.keep_frames else Path(tempfile.mkdtemp(prefix="sheet_"))
    workdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, at in enumerate(times):
        path = workdir / f"frame_{index:02d}_{at:06.2f}.png"
        extract(clip, at, path, width=args.width, tail=index == len(times) - 1)
        paths.append(path)
    sheet(paths, Path(args.out), times)
    print(f"[sheet] {len(paths)} frames 0..{duration:.2f}s -> {args.out}", flush=True)
    if not args.keep_frames:
        for path in paths:
            path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
