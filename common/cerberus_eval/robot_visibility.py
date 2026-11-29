"""Is the WHOLE robot in the picture, and is anything in front of it?

Session 14, owner feedback: "even in open areas only the robot's head is visible instead of the whole robot", "when
the robot leaves a room through a door the camera cannot see the robot". The old chase gate only asked whether the
base projection was somewhere in frame and whether the patch there differed from the border; that misses a camera
that clips the feet at the bottom edge, and it cannot see a wall between the camera and the robot.

This module is the geometry behind the HARD ``robot_fully_visible`` clip-gate check and the camera policy's
candidate scoring. Everything here is pure numpy so it is testable without Kit:

* :data:`BODY_POINTS_BASE` -- the robot's extremities in the base frame (x forward, y left, z up, origin at the Go2
  ``base`` link). Measured from the fused body's own assembly log
  (``outputs/scratch/s13/vm/tour_adapted/tour_adapted.assembly.json``): feet at z -0.30 m, arm top (``link5``) at
  z +0.31 m, end effector at (0.05, -0.25, +0.21) m, hips at |y| 0.195 m.
* :func:`project_points` -- world points to pixels with the logged pinhole model (the same one the gate already uses
  for the base projection).
* :func:`frame_visibility` -- inside-the-frame with a margin, plus a line-of-sight test against the ground-truth
  occupancy grid for the base centre and the head.
* :func:`visibility_timeline` -- share of frames that pass, and the longest run of frames that does not.

The occlusion test is deliberately 2-D: the occupancy grid is a single-floor map whose blocked cells are vertical
surfaces and large furniture in the 0.12-0.45 m clearance band, which is exactly the height of a wall between a
standing camera and a 0.4 m robot. It cannot see a shelf above 0.45 m; the gate says so in its report rather than
pretending otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

# (name, x, y, z) in the base frame; see the module docstring for where each number comes from.
BODY_POINTS_BASE: tuple[tuple[str, float, float, float], ...] = (
    ("base_front_left", 0.20, 0.17, 0.09),
    ("base_front_right", 0.20, -0.17, 0.09),
    ("base_rear_left", -0.20, 0.17, 0.09),
    ("base_rear_right", -0.20, -0.17, 0.09),
    ("base_bottom_front_left", 0.20, 0.17, -0.09),
    ("base_bottom_rear_right", -0.20, -0.17, -0.09),
    ("foot_front_left", 0.14, 0.19, -0.31),
    ("foot_front_right", 0.14, -0.19, -0.31),
    ("foot_rear_left", -0.18, 0.19, -0.31),
    ("foot_rear_right", -0.18, -0.19, -0.31),
    ("head", 0.22, 0.0, 0.02),
    ("arm_top", 0.05, 0.0, 0.31),
    ("eef", 0.05, -0.25, 0.21),
)

#: The points whose line of sight the handoff names explicitly: the base centre and the head/arm top.
LOS_CENTRE_POINT = (0.0, 0.0, 0.0)          # base origin (the body's middle)
LOS_HEAD_POINT = (0.05, 0.0, 0.31)          # arm_top

#: Margin the gate keeps clear on every edge of the frame (5 % of each dimension, session 14 handoff).
DEFAULT_MARGIN = 0.05


def body_points_base() -> np.ndarray:
    """(N, 3) array of the robot's extremities in the base frame."""
    return np.asarray([[x, y, z] for _name, x, y, z in BODY_POINTS_BASE], dtype=float)


def body_point_names() -> list[str]:
    return [name for name, _x, _y, _z in BODY_POINTS_BASE]


def quat_to_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def points_world(base_pos: Sequence[float], base_quat_wxyz: Sequence[float],
                 points: np.ndarray | None = None) -> np.ndarray:
    """Base-frame points -> world, using the logged base pose."""
    pts = body_points_base() if points is None else np.asarray(points, dtype=float)
    R = quat_to_matrix(base_quat_wxyz)
    return np.asarray(base_pos, dtype=float) + pts @ R.T


def project_points(points: np.ndarray, cam_pos: Sequence[float], cam_quat_wxyz: Sequence[float], *,
                   hfov_deg: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """World points -> (uv pixels (N,2), depth m (N,)); a point at or behind the camera gets depth <= 0."""
    R = quat_to_matrix(cam_quat_wxyz)
    local = (np.asarray(points, dtype=float) - np.asarray(cam_pos, dtype=float)) @ R
    depth = -local[:, 2]
    f = (width / 2.0) / math.tan(math.radians(float(hfov_deg)) / 2.0)
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    u = width / 2.0 + f * (local[:, 0] / safe)
    v = height / 2.0 - f * (local[:, 1] / safe)
    return np.column_stack([u, v]), depth


def inside_with_margin(uv: np.ndarray, width: int, height: int, margin: float = DEFAULT_MARGIN) -> np.ndarray:
    """Boolean per point: inside the frame with ``margin`` (fraction of each dimension) kept clear on every side."""
    mx, my = float(margin) * float(width), float(margin) * float(height)
    return (uv[:, 0] >= mx) & (uv[:, 0] <= width - mx) & (uv[:, 1] >= my) & (uv[:, 1] <= height - my)


def segment_blocked(a: Sequence[float], b: Sequence[float], blocked: Callable[[float, float], bool],
                    *, step_m: float = 0.05) -> bool:
    """Does the horizontal segment a->b cross a blocked cell? Sampled at ``step_m``, both ends excluded."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    length = math.hypot(bx - ax, by - ay)
    if length <= step_m:
        return False
    # Start one step in and stop one step short: the camera may legitimately sit in an inflated cell, and the robot
    # sits in its own footprint.
    n = max(int(length / step_m), 2)
    for i in range(1, n):
        t = i / n
        if blocked(ax + t * (bx - ax), ay + t * (by - ay)):
            return True
    return False


def grid_blocked_lookup(grid: np.ndarray, origin_xy: Sequence[float], resolution_m: float,
                        *, opaque: Iterable[int] = (1,)) -> Callable[[float, float], bool]:
    """A ``blocked(x, y)`` closure over a raw occupancy grid (row 0 = lowest y).

    Only the cells listed in ``opaque`` count; the default is BLOCKED (1) and NOT UNKNOWN (-1), because an unknown
    cell is "we did not map it", which is not evidence of a wall. Outside the grid is treated as blocked: a camera
    cannot be outside the mapped world.
    """
    g = np.asarray(grid)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    res = float(resolution_m)
    opaque_set = tuple(int(v) for v in opaque)
    ny, nx = g.shape

    def blocked(x: float, y: float) -> bool:
        ix = int(math.floor((x - ox) / res))
        iy = int(math.floor((y - oy) / res))
        if ix < 0 or iy < 0 or ix >= nx or iy >= ny:
            return True
        return int(g[iy, ix]) in opaque_set

    return blocked


def frame_visibility(base_pos: Sequence[float], base_quat_wxyz: Sequence[float],
                     cam_pos: Sequence[float], cam_quat_wxyz: Sequence[float], *,
                     hfov_deg: float, width: int, height: int, margin: float = DEFAULT_MARGIN,
                     blocked: Callable[[float, float], bool] | None = None,
                     min_depth_m: float = 0.30, check_all_points: bool = False) -> dict[str, Any]:
    """Everything the gate needs about one frame: whole robot in frame with margin, and line of sight to it."""
    pts = points_world(base_pos, base_quat_wxyz)
    uv, depth = project_points(pts, cam_pos, cam_quat_wxyz, hfov_deg=hfov_deg, width=width, height=height)
    in_front = depth > float(min_depth_m)
    inside = inside_with_margin(uv, width, height, margin) & in_front
    names = body_point_names()
    missing = [names[i] for i in range(len(names)) if not bool(inside[i])]
    all_inside = not missing

    R = quat_to_matrix(base_quat_wxyz)
    centre_world = np.asarray(base_pos, dtype=float) + R @ np.asarray(LOS_CENTRE_POINT, dtype=float)
    head_world = np.asarray(base_pos, dtype=float) + R @ np.asarray(LOS_HEAD_POINT, dtype=float)
    occluded_centre = occluded_head = False
    occluded_any = False
    if blocked is not None:
        occluded_centre = segment_blocked(cam_pos, centre_world, blocked)
        occluded_head = segment_blocked(cam_pos, head_world, blocked)
        if check_all_points and not (occluded_centre or occluded_head):
            # diagnostics only: 13 extra ray marches per candidate per frame is far too slow for a live camera
            # policy (it turned a 5 s probe into a many-minute render); the gate sets this flag on its own pass
            occluded_any = any(segment_blocked(cam_pos, p, blocked) for p in pts)
    visible = bool(all_inside and not occluded_centre and not occluded_head)
    return {
        "visible": visible,
        "all_inside": bool(all_inside),
        "inside_share": round(float(inside.sum()) / float(len(names)), 4),
        "missing": missing,
        "occluded_centre": bool(occluded_centre),
        "occluded_head": bool(occluded_head),
        "occluded_any": bool(occluded_any),
        "bbox_px": [round(float(uv[:, 0].min()), 1), round(float(uv[:, 1].min()), 1),
                    round(float(uv[:, 0].max()), 1), round(float(uv[:, 1].max()), 1)],
        "depth_m": round(float(np.median(depth)), 3),
    }


def visibility_timeline(frames: Sequence[dict[str, Any]], *, fps: float, min_gap_s: float = 1.0) -> dict[str, Any]:
    """Aggregate per-frame visibility into the gate's numbers: share, and the longest continuous hidden run."""
    n = len(frames)
    if n == 0:
        return {"frames": 0, "visible_share": 0.0, "all_inside_share": 0.0, "longest_gap_s": 0.0,
                "gaps_s": [], "first_hidden_s": None}
    visible = sum(1 for f in frames if f.get("visible"))
    all_inside = sum(1 for f in frames if f.get("all_inside"))
    step = 1.0 / max(float(fps), 1e-6)
    gaps: list[float] = []
    run = 0
    first_hidden: float | None = None
    for i, f in enumerate(frames):
        if f.get("visible"):
            if run:
                gaps.append(run * step)
            run = 0
        else:
            if first_hidden is None:
                first_hidden = i * step
            run += 1
    if run:
        gaps.append(run * step)
    return {
        "frames": n,
        "visible_share": round(visible / n, 4),
        "all_inside_share": round(all_inside / n, 4),
        "longest_gap_s": round(max(gaps) if gaps else 0.0, 3),
        "gaps_s": [round(g, 3) for g in gaps if g >= 0.1],
        "first_hidden_s": None if first_hidden is None else round(first_hidden, 3),
        "min_gap_s_allowed": round(float(min_gap_s), 3),
    }


def timeline_from_poses(poses: dict[str, Any], *, blocked: Callable[[float, float], bool] | None = None,
                        margin: float = DEFAULT_MARGIN) -> dict[str, Any]:
    """Run :func:`frame_visibility` over a ``cerberus.poses.v1`` payload and aggregate it."""
    frames = poses.get("frames") or []
    width = int(poses.get("width") or 960)
    height = int(poses.get("height") or 1080)
    hfov = float(poses.get("hfov_deg") or 90.0)
    rows = []
    for frame in frames:
        base_pos = np.asarray(frame["base_pos"], dtype=float)
        q = frame["base_quat_xyzw"]  # stored xyzw (pxr convention)
        base_q = (q[3], q[0], q[1], q[2])
        cam_pos = np.asarray(frame["cam_pos"], dtype=float)
        cq = frame["cam_quat_xyzw"]
        cam_q = (cq[3], cq[0], cq[1], cq[2])
        row = frame_visibility(base_pos, base_q, cam_pos, cam_q, hfov_deg=hfov, width=width, height=height,
                              margin=margin, blocked=blocked)
        row["t"] = frame.get("t")
        rows.append(row)
    fps = 1.0
    if len(rows) >= 2:
        times = [float(r["t"]) for r in rows if r.get("t") is not None]
        if len(times) >= 2:
            span = times[-1] - times[0]
            if span > 0:
                fps = (len(times) - 1) / span
    summary = visibility_timeline(rows, fps=fps if fps > 1.0 else 25.0)
    summary["margin"] = margin
    summary["hfov_deg"] = hfov
    summary["resolution"] = [width, height]
    summary["timeline"] = [{"t": r["t"], "visible": r["visible"], "inside_share": r["inside_share"]}
                           for r in rows]
    return summary


@dataclass(frozen=True)
class VisibilityVerdict:
    passed: bool
    share: float
    longest_gap_s: float
    floor: float
    target: float
    min_gap_s: float


def verdict(summary: dict[str, Any], *, floor: float = 0.75, target: float = 0.90,
            min_gap_s: float = 1.0) -> VisibilityVerdict:
    """HARD floor on the visible share and on the longest hidden gap; the target is the SOFT goal."""
    share = float(summary.get("visible_share") or 0.0)
    gap = float(summary.get("longest_gap_s") or 0.0)
    passed = share >= floor and gap <= min_gap_s
    return VisibilityVerdict(passed=passed, share=share, longest_gap_s=gap, floor=floor, target=target,
                             min_gap_s=min_gap_s)
