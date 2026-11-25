#!/usr/bin/env python3
"""Frame-accurate cut of a rendered master, used to publish only the gate-chosen window.

`-ss` AFTER `-i` decodes from the start so the first published frame is exactly the requested one; a keyframe seek
before `-i` would silently shift the window (and then the trimmed mask/pose/log sidecars would be off by frames).

Usage:
  python3 scripts/host/cut_clip.py --clip master.mp4 --start 9.5 --end 21.0 --out clip.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    data = json.loads(out.stdout)
    stream = data["streams"][0]
    num, _, den = str(stream["r_frame_rate"]).partition("/")
    return {"width": int(stream["width"]), "height": int(stream["height"]),
            "fps": float(num) / float(den or 1), "frames": int(stream.get("nb_frames") or 0),
            "duration_s": float(data["format"]["duration"])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clip", required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--crf", type=int, default=18)
    args = parser.parse_args(argv)
    src = Path(args.clip)
    out = Path(args.out)
    info = probe(src)
    start = max(0.0, float(args.start))
    end = min(float(args.end), info["duration_s"])
    if end <= start:
        print(f"cut_clip: end {end} <= start {start}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ss", f"{start:.6f}",
                    "-to", f"{end:.6f}", "-an", "-c:v", "libx264", "-crf", str(args.crf),
                    "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                   check=True)
    result = {"out": str(out), "start_s": start, "end_s": end, "source": str(src)}
    result.update(probe(out))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
