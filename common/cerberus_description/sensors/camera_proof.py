"""Pure CPU helpers for camera-proof capture (frame conversion, stats, side-by-side, scheduling).

Used by ``scripts/arena_mimic_go2_arx5.py``'s record loop. Nothing here imports isaaclab, torch or
imageio: the script converts a Lab camera tensor to numpy on the CPU and hands over plain arrays.
Keeping the maths here makes the PNG/mp4/json decisions unit-testable without a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

# Phase values of policy/manipulation/go2_arx5_stack/waypoints.Phase (strings, so this module stays pure).
BOUNDARY_LABELS: tuple[str, ...] = ("start", "approach", "grasp", "lift")
MAX_MP4_FRAMES = 300
MAX_MP4_FPS = 15

CUBE_VISIBLE_NOTE = (
    "null: no segmentation-free heuristic is reliable here (the pick object is an arbitrary Arena/Lightwheel "
    "USD, not a known-colour box), so no cube-pixel estimate is invented; read the saved PNGs instead"
)


def first_env_frame(array: np.ndarray) -> np.ndarray:
    """Drop a leading camera/env axis: tiled camera data is (N, H, W, C), plain camera data is (H, W, C)."""
    arr = np.asarray(array)
    if arr.ndim == 4:
        return arr[0]
    if arr.ndim in (2, 3):
        return arr
    raise ValueError(f"camera frame must be 2-D, 3-D or 4-D, got shape {arr.shape}")


def rgb_to_uint8(frame: np.ndarray) -> np.ndarray:
    """RGB(A) frame (float 0..1 or 0..255, HxWxC or HxW) -> contiguous uint8 HxWx3."""
    arr = first_env_frame(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] != 3:
        raise ValueError(f"RGB frame must have 3 or 4 channels, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        if float(finite.max(initial=0.0)) <= 1.0001 and float(finite.min(initial=0.0)) >= -1e-6:
            finite = finite * 255.0
        return np.clip(finite, 0.0, 255.0).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def depth_to_uint8(
    depth: np.ndarray, near_m: float | None = None, far_m: float | None = None
) -> tuple[np.ndarray, dict]:
    """Normalise a metric depth frame to uint8 for display; 0/invalid stays 0 (background).

    Returns ``(image, stats)`` where stats carries the raw min/max used so the npy remains interpretable.
    """
    arr = first_env_frame(np.asarray(depth, dtype=np.float32))
    if arr.ndim == 3:
        if arr.shape[-1] != 1:
            raise ValueError(f"depth frame must be HxW or HxWx1, got shape {arr.shape}")
        arr = arr[..., 0]
    finite = np.isfinite(arr) & (arr > 0.0)
    stats = depth_stats(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.uint8), stats
    vals = arr[finite]
    near = float(np.percentile(vals, 1.0)) if near_m is None else float(near_m)
    far = float(np.percentile(vals, 99.0)) if far_m is None else float(far_m)
    if not math.isfinite(near) or not math.isfinite(far) or far <= near:
        far = near + 1e-6
    norm = np.clip((arr - near) / (far - near), 0.0, 1.0)
    norm[~finite] = 0.0
    stats.update({"near_m": round(near, 6), "far_m": round(far, 6)})
    return (norm * 255.0 + 0.5).astype(np.uint8), stats


def depth_stats(depth: np.ndarray) -> dict:
    """Robust stats over valid (>0, finite) depth pixels; zeros are background, not 0 m."""
    arr = np.asarray(depth, dtype=np.float32)
    finite = np.isfinite(arr) & (arr > 0.0)
    total = int(arr.size)
    if total == 0 or not finite.any():
        return {"valid_fraction": 0.0, "min_m": None, "max_m": None, "mean_m": None, "std_m": None}
    vals = arr[finite]
    return {
        "valid_fraction": round(float(vals.size) / float(total), 6),
        "min_m": round(float(vals.min()), 6),
        "max_m": round(float(vals.max()), 6),
        "mean_m": round(float(vals.mean()), 6),
        "std_m": round(float(vals.std()), 6),
    }


def frame_stats(rgb_u8: np.ndarray) -> dict:
    """Mean/std/non-black fraction of a uint8 RGB frame; ``blank`` catches a black or uniform render."""
    arr = np.asarray(rgb_u8)
    if arr.size == 0 or arr.ndim != 3:
        return {"mean": 0.0, "std": 0.0, "nonblack_fraction": 0.0, "blank": True}
    mean = float(arr.mean())
    std = float(arr.std())
    nonblack = float(np.count_nonzero(arr.any(axis=-1))) / float(arr.shape[0] * arr.shape[1])
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "nonblack_fraction": round(nonblack, 6),
        "blank": bool(mean < 1.0 and std < 1.0),
    }


def resize_nearest(image: np.ndarray, height: int) -> np.ndarray:
    """Nearest-neighbour rescale to ``height`` (keeps aspect); avoids a PIL dependency in the pure path."""
    arr = np.asarray(image)
    if arr.shape[0] == height:
        return arr
    if height <= 0:
        raise ValueError(f"height must be > 0, got {height}")
    rows = (np.arange(height) * arr.shape[0] // height).clip(0, arr.shape[0] - 1)
    cols_per = max(1, round(arr.shape[1] * height / arr.shape[0])) if arr.shape[0] else arr.shape[1]
    cols = (np.arange(cols_per) * arr.shape[1] // cols_per).clip(0, arr.shape[1] - 1)
    return arr[rows][:, cols]


def side_by_side(wrist_rgb: np.ndarray, global_rgb: np.ndarray | None, gap: int = 4) -> np.ndarray:
    """Wrist | global side-by-side at the wrist frame's height, with a white separator."""
    left = np.asarray(wrist_rgb)
    if left.ndim != 3:
        raise ValueError(f"wrist frame must be HxWxC, got shape {left.shape}")
    if global_rgb is None or np.asarray(global_rgb).size == 0:
        return left
    right = resize_nearest(global_rgb, left.shape[0])
    if right.ndim != 3 or right.shape[2] != left.shape[2]:
        raise ValueError(f"global frame channels {right.shape} do not match wrist {left.shape}")
    sep = np.full((left.shape[0], max(0, int(gap)), left.shape[2]), 255, dtype=left.dtype)
    return np.concatenate([left, sep, right], axis=1)


def mp4_schedule(
    n_frames: int,
    control_dt: float,
    max_frames: int = MAX_MP4_FRAMES,
    max_fps: int = MAX_MP4_FPS,
) -> tuple[list[int], int]:
    """Subsample ``n_frames`` to <= ``max_frames`` at <= ``max_fps`` (fps derived from the control period)."""
    n = max(0, int(n_frames))
    if n == 0 or max_frames <= 0:
        return [], 1
    stride = max(1, math.ceil(n / float(max_frames)))
    indices = list(range(0, n, stride))[:max_frames]
    dt = max(float(control_dt), 1e-6)
    fps = round(1.0 / (dt * stride))
    return indices, max(1, min(max_fps, fps))


def capture_schedule(
    max_steps: int,
    ring: int,
    control_dt: float,
    max_fps: int = MAX_MP4_FPS,
) -> tuple[int, int]:
    """Even-stride capture for the proof mp4: ``(stride, fps)``.

    The stride is fixed from the episode budget, so the ring covers the WHOLE attempt instead of
    only its tail: every ``stride``-th control step is stored, at most ``ring`` frames.
    """
    steps = max(1, int(max_steps))
    limit = max(1, int(ring))
    stride = max(1, math.ceil(steps / float(limit)))
    dt = max(float(control_dt), 1e-6)
    fps = max(1, min(int(max_fps), round(1.0 / (dt * stride))))
    return stride, fps


def boundary_label(
    step_index: int,
    previous_phase: str | None,
    phase: str,
    *,
    eef_z: float | None = None,
    grasp_z: float | None = None,
    hover_height: float | None = None,
) -> str | None:
    """Boundary label for the step that just ran, or None.

    * ``start``    -- the first control step of the attempt
    * ``approach`` -- the first step in ``descend_pick`` (hover -> approach)
    * ``grasp``    -- the first step after ``close`` ends (the frame is the end-of-close grasp)
    * ``lift``     -- once the TCP has risen half the hover height from the grasp point
    """
    if step_index <= 1 and phase not in ("done", "failed"):
        return "start"
    if phase == "descend_pick" and previous_phase != "descend_pick":
        return "approach"
    if previous_phase == "close" and phase != "close":
        return "grasp"
    if (
        phase == "lift"
        and eef_z is not None
        and grasp_z is not None
        and hover_height is not None
        and float(eef_z) - float(grasp_z) >= 0.5 * float(hover_height)
    ):
        return "lift"
    return None


def proof_document(
    camera_names: Sequence[str],
    resolution: int,
    captures: dict,
    *,
    camera_mode: str | None = None,
    cube_visible_wrist_px: int | None = None,
) -> dict:
    """The ``camera_proof.json`` document: names, resolution, per-image stats, cube-visibility verdict."""
    return {
        "camera_names": list(camera_names),
        "camera_mode": camera_mode,
        "resolution": [int(resolution), int(resolution)],
        "cube_visible_wrist_px": cube_visible_wrist_px,
        "cube_visible_note": CUBE_VISIBLE_NOTE if cube_visible_wrist_px is None else "colour heuristic",
        "attempts": captures,
    }


def checked_labels(labels: Iterable[str]) -> list[str]:
    """Validate a set of capture labels (used by the collector's seen-set bookkeeping)."""
    out: list[str] = []
    for label in labels:
        if label not in BOUNDARY_LABELS:
            raise ValueError(f"unknown camera-proof label {label!r}; expected one of {BOUNDARY_LABELS}")
        out.append(label)
    return out
