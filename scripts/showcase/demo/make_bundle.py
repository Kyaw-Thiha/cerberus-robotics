"""Demo: build a tiny film with the engine alone, no simulator logs.

It generates two short synthetic "recordings" (ffmpeg test patterns), a synthetic data panel and a minimal copy
dictionary, then runs the same engine the real films use. Everything lives in a temporary folder; nothing in the repo
data is read.

    PYTHONPATH=scripts python3 -m showcase.demo.make_bundle [--out /tmp/showcase_demo]
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import yaml

from ..engine import compose
from ..engine.bundle import Bundle, Chapter, Comparison
from ..engine.style import Style

COPY = {
    "title": {"title": "Demo", "subtitle": "synthetic bundle", "date": "30 November 2026"},
    "stack": {"subtitle": "Demo: synthetic bundle", "blocks": ["One", "Two", "Three"]},
    "rooms": {
        "room_a": {"plan_name": "Room A", "line1": "ROOM A", "line2": "First synthetic room"},
        "room_b": {"plan_name": "Room B", "line1": "ROOM B", "line2": "Second synthetic room"},
    },
    "panel_captions": {"lidar": "Synthetic panel", "map": "Synthetic map"},
    "beats": {
        "demo": {
            "title": "Demo beat",
            "subtitle": "Two rows, no overlap",
            "rows": [
                {"keyword": "Row one.", "text": "The layout measures every box.", "icon": "lidar"},
                {"keyword": "Row two.", "text": "The overlap test fails the build if they collide.", "icon": "ruler"},
            ],
        }
    },
    "comparison": {"left_label": "Left (synthetic)", "right_label": "Right (synthetic)",
                   "caption": "Synthetic segments, for the demo only."},
    "end_card": {"title": "Demo", "line1": "Built by the engine from a synthetic bundle",
                 "line2": "No simulator logs were read."},
    "chips": {"local_planner": ["ONE", "TWO", "THREE"]},
}


def make_clip(path: Path, pattern: str, seconds: float = 8.0) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"{pattern}=size=960x1080:rate=25:duration={seconds}",
                    "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)],
                   check=True)
    return path


def make_panel(path: Path, seconds: float = 8.0) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"color=c=0x12141a:size=960x1080:rate=25:duration={seconds}",
                    "-vf", ("drawtext=fontfile=/usr/share/fonts/TTF/DejaVuSans.ttf:text='synthetic panel':"
                            "x=40:y=40:fontsize=36:fontcolor=white"),
                    "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)],
                   check=True)
    return path


def build(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    left = make_clip(out_dir / "clip_a.mp4", "testsrc2")
    right = make_clip(out_dir / "clip_b.mp4", "smptebars")
    panel = make_panel(out_dir / "panel.mp4")
    style_path = out_dir / "style.yaml"
    style_path.write_text((Path(__file__).resolve().parents[1] / "cerberus" / "film_style.yaml").read_text())
    chapters = {
        "01_room_a": Chapter(stem="01_room_a", room="room_a", panel="lidar", source=left, start=0.0, duration=6.0,
                             beat="demo", film=("short",)),
        "02_room_b": Chapter(stem="02_room_b", room="room_b", panel="map", source=right, start=1.0, duration=6.0,
                             film=("short",)),
    }

    def panel_builder(chapter, duration, out):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{chapter.start:.2f}", "-t", f"{duration:.2f}",
                        "-i", panel, "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        str(out)], check=True)
        return out

    bundle = Bundle(chapters=chapters, films={"short": ["01_room_a", "02_room_b"]}, copy=COPY,
                    style_path=style_path,
                    comparison={"short": Comparison(left=Chapter("cmp_l", "", "", left, 0.0, 4.0),
                                                    right=Chapter("cmp_r", "", "", right, 0.0, 4.0), duration=4.0)},
                    hero=left, plan=None, panel_builder=panel_builder, robot_at=lambda chapter: None)
    problems = []
    for beat in {c.beat for c in chapters.values() if c.beat}:
        from ..engine.beats import beat_layout
        from ..engine.qa.overlap import check_overlaps

        problems += check_overlaps(beat_layout(Style(style_path), COPY, beat))
    if problems:
        raise SystemExit(f"demo beat overlaps: {problems}")
    return compose.build_all(bundle, out_dir / "film", keys=["short"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="showcase_demo_"))
    result = build(out)
    print(yaml.safe_dump({k: v["duration_s"] for k, v in result["films"].items()}, sort_keys=False).strip())
    print(f"demo written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
