#!/usr/bin/env python3
"""The 06 map panel: a point-cloud map that grows with the robot, with both trajectories and the ATE on screen.

This is the right half of ``06_slam_map_building``. The left half is a re-render of the tour; this panel is drawn
from the recorded LiDAR hits (world frame) and the scorer's aligned trajectories, so the map is the same data the
ATE was measured on -- not a redraw of the planner's grid.

Honest labelling, on the panel itself: simulator LiDAR and IMU, one run, and the ATE value against the simulator's
own ground truth. Two colour-coded traces: estimate and ground truth.

Usage::

    python3 scripts/host/slam_map_panel.py --lidar streams/lidar.npz --trajectories scores/traj.npz \
        --size 960x1080 --out-video 06_panel.mp4 --out-dir frames/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (18, 18, 20)
MAP_POINT = (120, 124, 132)
GT_COLOUR = (60, 140, 230)
EST_COLOUR = (235, 130, 40)
TEXT_COLOUR = (235, 235, 235)
MARGIN_PX = 28
MAX_MAP_POINTS = 180_000


def fit_bounds(hits: np.ndarray, gt_xy: np.ndarray, est_xy: np.ndarray | None = None,
               *, percentile: float = 99.0) -> tuple[float, float, float, float]:
    """World-space (xmin, xmax, ymin, ymax) covering the map and both trajectories, robust to stray rays."""
    points = np.asarray(hits, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    sample = points[:: max(1, len(points) // 200_000)] if len(points) else points
    xs = [gt_xy[:, 0]]
    ys = [gt_xy[:, 1]]
    if len(sample):
        xs.append(np.nanpercentile(sample[:, 0], [100.0 - percentile, percentile]))
        ys.append(np.nanpercentile(sample[:, 1], [100.0 - percentile, percentile]))
    if est_xy is not None and len(est_xy):
        xs.append(est_xy[:, 0])
        ys.append(est_xy[:, 1])
    xmin, xmax = float(min(np.nanmin(x) for x in xs)), float(max(np.nanmax(x) for x in xs))
    ymin, ymax = float(min(np.nanmin(y) for y in ys)), float(max(np.nanmax(y) for y in ys))
    pad = 0.5
    return xmin - pad, xmax + pad, ymin - pad, ymax + pad


class Projector:
    """World xy -> panel pixels, one scale for both axes so the map is not stretched."""

    def __init__(self, bounds: tuple[float, float, float, float], size: tuple[int, int]) -> None:
        xmin, xmax, ymin, ymax = bounds
        width, height = size
        inner_w, inner_h = max(1, width - 2 * MARGIN_PX), max(1, height - 2 * MARGIN_PX)
        self.scale = min(inner_w / max(xmax - xmin, 1e-6), inner_h / max(ymax - ymin, 1e-6))
        self.cx = (xmin + xmax) / 2.0
        self.cy = (ymin + ymax) / 2.0
        self.width, self.height = width, height

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        u = self.width / 2.0 + (xy[:, 0] - self.cx) * self.scale
        v = self.height / 2.0 - (xy[:, 1] - self.cy) * self.scale   # +y is up
        return np.stack([u, v], axis=1)


def frame_labels(index: int, t_s: float, ate_m: float | None, backend: str = "KISS-ICP") -> list[str]:
    """The text burned into one frame. Pure, so the wording is testable."""
    lines = [f"{backend} · simulator LiDAR, one run", "map: accumulated LiDAR hits (world frame)"]
    if ate_m is not None:
        lines.append(f"ATE vs simulator ground truth: {ate_m:.3f} m")
    lines.append(f"t = {t_s:.1f} s")
    return lines


def draw_frame(hits_so_far: np.ndarray, gt_xy: np.ndarray, est_xy: np.ndarray, index: int, *,
               projector: Projector, size: tuple[int, int], ate_m: float | None, t_s: float,
               backend: str = "KISS-ICP", font: ImageFont.ImageFont | None = None) -> np.ndarray:
    """One panel frame: the map up to this scan, both trajectories, the markers and the labels."""
    image = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    points = np.asarray(hits_so_far, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) > MAX_MAP_POINTS:
        points = points[:: max(1, len(points) // MAX_MAP_POINTS)]
    if len(points):
        uv = projector(points[:, :2])
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
        for u, v in uv[inside]:
            draw.point((float(u), float(v)), fill=MAP_POINT)
    if len(gt_xy) >= 2:
        draw.line([tuple(p) for p in projector(gt_xy).tolist()], fill=GT_COLOUR, width=3, joint="curve")
    if len(est_xy) >= 2:
        draw.line([tuple(p) for p in projector(est_xy).tolist()], fill=EST_COLOUR, width=3, joint="curve")
    for xy, colour in ((gt_xy[-1:], GT_COLOUR), (est_xy[-1:], EST_COLOUR)):
        if len(xy):
            u, v = projector(xy)[0]
            draw.ellipse([u - 6, v - 6, u + 6, v + 6], fill=colour)
    font = font or ImageFont.load_default(size=22)
    for row, line in enumerate(frame_labels(index, t_s, ate_m, backend)):
        draw.text((MARGIN_PX, MARGIN_PX + 30 * row), line, fill=TEXT_COLOUR, font=font)
    legend_y = MARGIN_PX + 30 * 5
    draw.line([(MARGIN_PX, legend_y), (MARGIN_PX + 40, legend_y)], fill=EST_COLOUR, width=3)
    draw.text((MARGIN_PX + 50, legend_y - 12), "estimate", fill=TEXT_COLOUR, font=font)
    draw.line([(MARGIN_PX, legend_y + 30), (MARGIN_PX + 40, legend_y + 30)], fill=GT_COLOUR, width=3)
    draw.text((MARGIN_PX + 50, legend_y + 18), "ground truth", fill=TEXT_COLOUR, font=font)
    return np.asarray(image, dtype=np.uint8)


def sync_indices(t: np.ndarray, fps: float) -> np.ndarray:
    """Scan index for every video frame at ``fps`` over the recorded span: the latest scan at or before each frame.

    The render clip and this panel must share a timeline; stepping by scan index (``every``) made the panel's duration
    the scan count over the output fps, which is not the video's clock.
    """
    import numpy as np

    t = np.asarray(t, dtype=np.float64)
    if len(t) == 0 or fps <= 0:
        return np.zeros(0, dtype=np.int64)
    span = float(t[-1] - t[0])
    count = max(1, round(span * fps) + 1)
    frame_times = t[0] + np.arange(count) / float(fps)
    return np.clip(np.searchsorted(t, frame_times, side="right") - 1, 0, len(t) - 1)


def render_frames(hits: np.ndarray, gt_xy: np.ndarray, est_xy: np.ndarray, t: np.ndarray,
                  *, size: tuple[int, int] = (960, 1080), every: int = 1,
                  ate_m: float | None = None, indices: np.ndarray | None = None) -> list[np.ndarray]:
    """One frame per selected scan, with the map accumulated up to that scan."""
    hits = np.asarray(hits, dtype=np.float64)
    gt_xy = np.asarray(gt_xy, dtype=np.float64)[:, :2]
    est_xy = np.asarray(est_xy, dtype=np.float64)[:, :2]
    t = np.asarray(t, dtype=np.float64)
    projector = Projector(fit_bounds(hits, gt_xy, est_xy), size)
    font = ImageFont.load_default(size=22)
    frames = []
    picked = indices if indices is not None else np.arange(0, len(hits), max(1, int(every)))
    for index in picked:
        frames.append(draw_frame(hits[: index + 1], gt_xy[: index + 1], est_xy[: index + 1], index,
                                 projector=projector, size=size, ate_m=ate_m, t_s=float(t[index]),
                                 font=font))
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lidar", required=True, help="streams/lidar.npz with t, hits, gt")
    parser.add_argument("--trajectories", required=True, help="npz written by kiss_icp_npz.py --trajectories-out")
    parser.add_argument("--size", default="960x1080")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--ate", type=float, default=None, help="ATE RMSE to print (from the scorer json)")
    parser.add_argument("--sync-fps", type=float, default=None,
                        help="sample the panel at this frame rate over the stream's span (use the render's fps)")
    parser.add_argument("--out-video", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    width, height = (int(v) for v in args.size.lower().split("x"))
    with np.load(args.lidar, allow_pickle=False) as data:
        hits = np.asarray(data["hits"], dtype=np.float64)
        t = np.asarray(data["t"], dtype=np.float64)
    with np.load(args.trajectories, allow_pickle=False) as data:
        gt_xy = np.asarray(data["gt_pos"], dtype=np.float64)
        est_xy = np.asarray(data["est_pos"], dtype=np.float64)
    indices = sync_indices(t, args.sync_fps) if args.sync_fps else None
    frames = render_frames(hits, gt_xy, est_xy, t, size=(width, height), every=args.every, ate_m=args.ate,
                           indices=indices)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.out_video or ".").with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        Image.fromarray(frame).save(out_dir / f"panel_{index:05d}.png")
    if args.out_video:
        import subprocess

        fps = args.sync_fps or args.fps
        # encode the PNG sequence we already wrote, with ffmpeg at the render's frame rate (no imageio dependency)
        pattern = str(out_dir / "panel_%05d.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", f"{fps:.3f}", "-i", pattern,
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        str(args.out_video)], check=True)
        print(f"[panel] {len(frames)} frames -> {args.out_video} (left half from the re-render, this is the right)")
    else:
        print(f"[panel] {len(frames)} frames -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
