#!/usr/bin/env python3
"""Session 14 item 1a: no letterbox, no black bars, and the halves are the size the composite claims.

Owner feedback: the s13 render half was 960x540 padded into a 960x1080 tile, so a quarter of the picture was black.
This checks 12 evenly spaced frames of a composed clip (and of a raw render) for:

* the frame size from ffprobe;
* per-row black share in each half: a letterbox shows up as rows that are >= 95 % near-black;
* the largest contiguous band of such rows, in pixels and as a share of the height;
* the "filled" extent of the left half (the render must fill its tile).

    python3 scripts/host/s14_layout_check.py CLIP.mp4 [--half] [--json out.json]

Exit 0 when no bar taller than 4 px is found in either half (a 4 px tolerance covers the encoder's edge rows).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

BLACK_LEVEL = 12
BAR_TOLERANCE_ROWS = 4


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=False).stdout
    data = json.loads(out or "{}")
    stream = (data.get("streams") or [{}])[0]
    num, _, den = str(stream.get("r_frame_rate", "25/1")).partition("/")
    return {"width": int(stream.get("width") or 0), "height": int(stream.get("height") or 0),
            "fps": float(num) / float(den or 1),
            "duration_s": float(data.get("format", {}).get("duration", 0) or 0)}


def frame_at(clip: Path, at_s: float, width: int, height: int) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{at_s:.3f}", "-i", str(clip),
                        "-frames:v", "1", tmp.name], check=False)
        return np.asarray(Image.open(tmp.name).convert("RGB"), dtype=np.uint8).reshape(height, width, 3)


def bar_report(rgb: np.ndarray) -> dict:
    """Largest contiguous run of near-black rows, and where it is."""
    dark = (rgb.max(axis=2) <= BLACK_LEVEL).mean(axis=1) >= 0.95
    best = run = 0
    start = best_start = 0
    for i, flag in enumerate(dark):
        if flag:
            if run == 0:
                start = i
            run += 1
            if run > best:
                best, best_start = run, start
        else:
            run = 0
    return {"rows": int(dark.sum()), "largest_bar_rows": int(best), "bar_start": int(best_start),
            "height": int(rgb.shape[0])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("--half", action="store_true", help="check the clip as a single (render) frame, not halves")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    clip = Path(args.clip)
    info = probe(clip)
    width, height = info["width"], info["height"]
    times = [info["duration_s"] * (i + 0.5) / 12.0 for i in range(12)]
    results = []
    for at in times:
        rgb = frame_at(clip, at, width, height)
        halves = [("full", rgb)] if args.half else [("left", rgb[:, : width // 2]), ("right", rgb[:, width // 2:])]
        for name, part in halves:
            rep = bar_report(part)
            rep.update({"half": name, "at_s": round(at, 2),
                        "filled_height_share": round(1.0 - rep["largest_bar_rows"] / part.shape[0], 4)})
            results.append(rep)
    worst = max(results, key=lambda r: r["largest_bar_rows"])
    report = {"clip": str(clip), "size": [width, height], "fps": info["fps"], "frames_checked": len(times),
              "worst": worst, "passed": worst["largest_bar_rows"] <= BAR_TOLERANCE_ROWS, "samples": results}
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("clip", "size", "frames_checked", "worst", "passed")}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
