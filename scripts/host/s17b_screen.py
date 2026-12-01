#!/usr/bin/env python3
"""Session 17 track F2: door-crossing detection and frame review sheets.

The Session 16 penetration audit checks a few leg links against grid-derived wall geometry; it cannot see a thin door
jamb passing through the robot's body or arm, which is what Kevin saw in the v1 LiDAR chapter. This script supplies the
two things a human review needs:

``doors``
    Where each recording crosses a doorway. Doors are detected as narrow passages of the *recorded* free-space grid:
    the clearance (distance to the nearest occupied cell) is computed for every free cell and sampled along the
    trajectory; a run where the clearance stays under ``--max-clearance`` (default 0.75 m, i.e. a gap no wider than
    1.5 m) is a crossing. No door geometry is assumed, so a doorway the planner never had a template for is still
    found. Every crossing gets its time, its clearance and its gap width.

``frames``
    Frames at a fixed step (default 0.25 s) over a window of the recorded render, plus a contact sheet with each
    frame's timestamp burnt in. The agent looks at every frame; ``door_clean`` is recorded per window by hand in the
    tables next to the films.

Both are read-only: nothing is re-rendered.

    python3 scripts/host/s17b_screen.py doors --data DIR --out crossings.json
    python3 scripts/host/s17b_screen.py frames --video FILE --t0 21.4 --t1 33.2 --step 0.25 --out DIR
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"


def font(size: int, bold: bool = False):
    from PIL import ImageFont

    for path in ((FONT_BOLD,) if bold else ()) + (FONT, "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def clearance(grid: np.ndarray, resolution_m: float) -> np.ndarray:
    """Distance (metres) from every free cell to the nearest occupied cell, 8-connected BFS.

    scipy is not installed on this host, and a chamfer/BFS distance is all the doorway test needs.
    """
    rows, cols = grid.shape
    free = grid == 0
    dist = np.full((rows, cols), np.inf)
    queue: collections.deque[tuple[int, int]] = collections.deque()
    for row, col in zip(*np.nonzero(~free)):
        dist[row, col] = 0.0
        queue.append((row, col))
    steps = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142))
    while queue:
        row, col = queue.popleft()
        here = dist[row, col]
        for dr, dc, cost in steps:
            r2, c2 = row + dr, col + dc
            if not (0 <= r2 < rows and 0 <= c2 < cols) or not free[r2, c2]:
                continue
            if dist[r2, c2] <= here + cost:
                continue
            dist[r2, c2] = here + cost
            queue.append((r2, c2))
    return dist * resolution_m


def world_to_cell(grid: np.ndarray, origin_xy, resolution_m: float, x: float, y: float) -> tuple[int, int] | None:
    row = int(round((y - origin_xy[1]) / resolution_m))
    col = int(round((x - origin_xy[0]) / resolution_m))
    if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
        return row, col
    return None


def crossings(route: Path, max_clearance: float) -> list[dict]:
    z = np.load(route / "tour.npz", allow_pickle=True)
    grid = np.asarray(z["grid"])
    origin = tuple(float(v) for v in z["grid_origin_xy"])
    resolution = float(z["grid_resolution_m"][0])
    clear = clearance(grid, resolution)
    times = np.asarray(z["t"], dtype=float)
    pos = np.asarray(z["root_pos"], dtype=float)[:, :2]
    samples = []
    for t, (x, y) in zip(times, pos):
        cell = world_to_cell(grid, origin, resolution, x, y)
        samples.append({"t": float(t), "x": float(x), "y": float(y),
                        "clearance_m": float(clear[cell]) if cell else None})
    runs: list[dict] = []
    current: list[dict] = []
    for sample in samples:
        narrow = sample["clearance_m"] is not None and sample["clearance_m"] <= max_clearance
        if narrow:
            current.append(sample)
        elif current:
            runs.append(_run(current))
            current = []
    if current:
        runs.append(_run(current))
    return runs


def _run(run: list[dict]) -> dict:
    times = [s["t"] for s in run]
    best = min(run, key=lambda s: s["clearance_m"])
    span = float(times[-1] - times[0])
    return {"t_start": round(times[0], 3), "t_end": round(times[-1], 3), "duration_s": round(span, 3),
            "t_mid": round(0.5 * (times[0] + times[-1]), 3), "min_clearance_m": round(best["clearance_m"], 3),
            "gap_width_m": round(2.0 * best["clearance_m"], 3),
            "xy_at_min": [round(best["x"], 3), round(best["y"], 3)]}


def collect_doors(data: Path, max_clearance: float) -> dict:
    out = {}
    for route in sorted(p for p in data.iterdir() if p.is_dir() and (p / "tour.npz").is_file()):
        runs = crossings(route, max_clearance)
        # a doorway is a passage narrower than 1.5 m that the robot actually goes through; drop 1-2 step grazes
        kept = [r for r in runs if r["duration_s"] >= 0.25]
        out[route.name] = kept
        print(f"[screen] {route.name}: {len(kept)} passages " +
              ", ".join(f"{r['t_mid']:.1f}s (w {r['gap_width_m']:.2f} m)" for r in kept[:10]))
    return out


def extract(video: Path, t0: float, t1: float, step: float, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    for stale in sorted(out.glob("*.png")):
        stale.unlink()
    span = max(t1 - t0, step)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{span:.3f}", "-i", str(video),
                    "-vf", f"fps={1.0 / step:.6f}", "-an", str(out / "f%04d.png")], check=True)
    return sorted(out.glob("f*.png"))


def sheet(frames: list[Path], out: Path, *, cols: int, tile: tuple[int, int], title: str,
          t0: float, step: float) -> Path:
    from PIL import Image, ImageDraw

    if not frames:
        raise SystemExit("no frames to tile")
    tw, th = tile
    rows = (len(frames) + cols - 1) // cols
    pad, head = 6, 46
    canvas = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + pad + 24) + pad + head), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 2, 12), title, font=font(24, bold=True), fill=(240, 242, 246))
    for index, frame in enumerate(frames):
        row, col = divmod(index, cols)
        x = pad + col * (tw + pad)
        y = head + pad + row * (th + pad + 24)
        with Image.open(frame) as image:
            canvas.paste(image.convert("RGB").resize((tw, th)), (x, y))
        t = t0 + index * step
        draw.text((x + 4, y + th + 3), f"t={t:.2f}", font=font(20), fill=(226, 230, 236))
    canvas.save(out)
    return out


def review_window(name: str, route: str, t0: float, t1: float, video: Path, out: Path, *,
                  step: float = 0.25, cols: int = 6, tile: tuple[int, int] = (480, 540)) -> list[Path]:
    """Every frame of a window at ``step``, as sheets of ``cols`` x N frames (each stamped with its time)."""
    folder = out / name
    names = extract(video, t0, t1, step, folder)
    per_sheet = cols * 4
    sheets = []
    for index in range(0, len(names), per_sheet):
        chunk = names[index:index + per_sheet]
        path = folder / f"sheet_{index // per_sheet:02d}.png"
        sheet(chunk, path, cols=cols, tile=tile, title=f"{name}  {route}  {t0:.2f}-{t1:.2f} s  (step {step:g} s)",
              t0=t0 + index * step, step=step)
        sheets.append(path)
    return sheets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    doors = sub.add_parser("doors", help="detect narrow passages (doorways) in each recording")
    doors.add_argument("--data", required=True)
    doors.add_argument("--out", required=True)
    doors.add_argument("--max-clearance", type=float, default=0.75)

    windows = sub.add_parser("windows", help="review sheets for every window in a JSON map")
    windows.add_argument("--data", required=True, help="folder holding tour_<name>/tour_<name>.mp4")
    windows.add_argument("--windows", required=True, help="{name: {route, t0, t1}}")
    windows.add_argument("--out", required=True)
    windows.add_argument("--step", type=float, default=0.25)
    windows.add_argument("--cols", type=int, default=6)
    windows.add_argument("--tile", default="480x540")

    frames = sub.add_parser("frames", help="frames at a fixed step plus a contact sheet")
    frames.add_argument("--video", required=True)
    frames.add_argument("--t0", type=float, required=True)
    frames.add_argument("--t1", type=float, required=True)
    frames.add_argument("--step", type=float, default=0.25)
    frames.add_argument("--out", required=True, help="folder for the frames and the sheet")
    frames.add_argument("--cols", type=int, default=4)
    frames.add_argument("--tile", default="640x720", help="WxH per tile")
    frames.add_argument("--name", default="")
    args = parser.parse_args(argv)

    if args.cmd == "doors":
        out = Path(args.out)
        data = Path(args.data)
        result = collect_doors(data, args.max_clearance)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"max_clearance_m": args.max_clearance, "routes": result}, indent=2) + "\n")
        print(f"[screen] wrote {out}")
        return 0

    if args.cmd == "windows":
        data = Path(args.data)
        out = Path(args.out)
        spec = json.loads(Path(args.windows).read_text())
        width, _, height = args.tile.partition("x")
        for name, window in spec.items():
            route = window["route"]
            video = data / route / f"{route}.mp4"
            if not video.is_file():
                print(f"[screen] {name}: no video at {video}; skipped")
                continue
            sheets = review_window(name, route, float(window["t0"]), float(window["t1"]), video, out,
                                   step=args.step, cols=args.cols, tile=(int(width), int(height)))
            print(f"[screen] {name}: {len(sheets)} sheets")
        return 0

    out = Path(args.out)
    start = args.t0
    if start < 0:  # frames are extracted in stream order, so a negative start means "pad from the first frame"
        start = 0.0
    names = extract(Path(args.video), start, args.t1, args.step, out)
    width, _, height = args.tile.partition("x")
    name = args.name or f"{Path(args.video).stem}_{args.t0:.2f}-{args.t1:.2f}"
    path = sheet(names, out / f"{name}.png", cols=args.cols, tile=(int(width), int(height)),
                 title=f"{name}  (step {args.step:g} s)", t0=start, step=args.step)
    print(f"[screen] {len(names)} frames -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
