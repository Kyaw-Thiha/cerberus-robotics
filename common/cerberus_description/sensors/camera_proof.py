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


# ---------------------------------------------------------------------------------------------------------
# Overlay text, event slow-motion window and event stills
# ---------------------------------------------------------------------------------------------------------
DEFAULT_SLOW_WINDOW_STEPS = 30
DEFAULT_SLOW_REPEAT = 4
DEFAULT_STILL_RADIUS_STEPS = 10


def overlay_lines(
    phase: str | None = None,
    cube_z_m: float | None = None,
    contact_force_n: float | Sequence[float] | None = None,
    step: int | None = None,
    extra: Sequence[str] | None = None,
) -> list[str]:
    """Standard overlay lines: phase, cube height, contact force and step (missing values say n/a)."""
    out: list[str] = []
    if phase is not None:
        out.append(f"phase: {phase}")
    if cube_z_m is not None:
        out.append(f"cube_z: {float(cube_z_m):.4f} m")
    elif phase is not None:
        out.append("cube_z: n/a")
    if contact_force_n is not None:
        if isinstance(contact_force_n, (list, tuple, np.ndarray)):
            vals = [f"{float(v):.2f}" for v in contact_force_n if v is not None]
            out.append("contact: [" + ", ".join(vals) + "] N")
        else:
            out.append(f"contact: {float(contact_force_n):.2f} N")
    elif phase is not None:
        out.append("contact: n/a")
    if step is not None:
        out.append(f"step: {int(step)}")
    for line in extra or ():
        out.append(str(line))
    return out


def add_overlay(
    frame: np.ndarray,
    step: int,
    lines: Sequence[str] | None = None,
    *,
    font_size: int | None = None,
    origin: tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Draw ``step`` and ``lines`` (phase, cube height, contact force, ...) on a uint8 RGB frame.

    Returns a copy; the input array is never mutated. Uses PIL (Pillow) so it works on the same
    numpy frames the recorder already stores, and is CPU-only/unit-testable without Isaac.
    """
    from PIL import Image, ImageDraw, ImageFont

    arr = rgb_to_uint8(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"overlay frame must be HxWx3, got shape {arr.shape}")
    img = Image.fromarray(arr.copy(), mode="RGB")
    draw = ImageDraw.Draw(img)
    size = int(font_size) if font_size else max(10, min(18, img.height // 16))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # older Pillow has no size argument
        font = ImageFont.load_default()
    text_lines = [f"step: {int(step)}"]
    for line in lines or ():
        text = str(line)
        if text.strip().lower().startswith("step:") and len(text_lines) == 1:
            continue
        text_lines.append(text)
    x0, y0 = max(0, int(origin[0])), max(0, int(origin[1]))
    pad = 2
    line_h = max(1, size + 2)
    box_w = 0
    for text in text_lines:
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            box_w = max(box_w, int(bbox[2] - bbox[0]))
        except Exception:  # noqa: BLE001 - measurement is cosmetic
            box_w = max(box_w, len(text) * max(1, size // 2))
    box_h = line_h * len(text_lines)
    right = min(img.width - 1, x0 + box_w + 2 * pad)
    bottom = min(img.height - 1, y0 + box_h + 2 * pad)
    if right > x0 and bottom > y0:
        draw.rectangle([x0, y0, right, bottom], fill=(0, 0, 0))
    for i, text in enumerate(text_lines):
        ty = y0 + pad + i * line_h
        if ty >= img.height:
            break
        draw.text((x0 + pad, ty), text, fill=(255, 255, 255), font=font)
    return np.asarray(img, dtype=np.uint8)


def resolve_event_step(marked_event: int | None = None, phase_rows: Sequence[dict] | None = None) -> int | None:
    """The explicit marked event, else the first ``descend_place`` row's step (None if neither exists)."""
    if marked_event is not None:
        return int(marked_event)
    for index, row in enumerate(phase_rows or ()):
        if isinstance(row, dict) and str(row.get("phase") or "") == "descend_place":
            step = row.get("step")
            return int(step) if step is not None else int(index) + 1
    return None


def slow_window(
    steps: Sequence[int],
    event_step: int | None,
    *,
    window: int = DEFAULT_SLOW_WINDOW_STEPS,
    repeat: int = DEFAULT_SLOW_REPEAT,
) -> list[int]:
    """Frame indices to write at normal fps, with frames inside ``event_step +- window`` repeated.

    The returned list contains indices into ``steps`` in playback order. Normal frames appear once;
    every frame whose step is within the inclusive window appears ``repeat`` times (slow motion), while
    the output fps is unchanged.
    """
    n = len(steps)
    reps = max(1, int(repeat))
    if event_step is None:
        return list(range(n))
    radius = max(0, int(window))
    event = int(event_step)
    out: list[int] = []
    for i, step in enumerate(steps):
        if abs(int(step) - event) <= radius:
            out.extend([i] * reps)
        else:
            out.append(i)
    return out


def event_still_steps(
    event_step: int,
    *,
    before: int = DEFAULT_STILL_RADIUS_STEPS,
    after: int = DEFAULT_STILL_RADIUS_STEPS,
) -> dict[str, int]:
    """Target step numbers for the ``before``, ``at`` and ``after`` event stills (never below step 1)."""
    event = int(event_step)
    return {
        "before": max(1, event - max(0, int(before))),
        "at": max(1, event),
        "after": max(1, event + max(0, int(after))),
    }


def select_event_stills(
    steps: Sequence[int],
    event_step: int | None,
    *,
    before: int = DEFAULT_STILL_RADIUS_STEPS,
    after: int = DEFAULT_STILL_RADIUS_STEPS,
) -> dict[str, int | None]:
    """Nearest captured-frame index for each of ``before``, ``at``, ``after`` around the event."""
    out: dict[str, int | None] = {"before": None, "at": None, "after": None}
    if event_step is None or len(steps) == 0:
        return out
    vals = [int(s) for s in steps]
    targets = event_still_steps(int(event_step), before=before, after=after)
    for label, target in targets.items():
        # Exact match wins; otherwise the nearest step, preferring the earlier frame on a tie.
        best_i = min(range(len(vals)), key=lambda i: (abs(vals[i] - target), vals[i]))
        out[label] = int(best_i)
    return out


class ProofTimeline:
    """Pure per-attempt proof bookkeeping: overlay text, event step, slow window and event stills.

    The record script keeps one of these per attempt. ``add_overlay(step, lines)`` stores the text
    for a step (the same lines phase/cube_z/contact/step are drawn on the composed frame), and
    ``mark_event(step)`` sets the slip/drop event. If no event is marked, the first ``descend_place``
    step is the event by default.
    """

    def __init__(
        self,
        *,
        slow_window_steps: int = DEFAULT_SLOW_WINDOW_STEPS,
        slow_repeat: int = DEFAULT_SLOW_REPEAT,
        still_radius_steps: int = DEFAULT_STILL_RADIUS_STEPS,
        no_stills: bool = False,
    ) -> None:
        self.slow_window_steps = max(0, int(slow_window_steps))
        self.slow_repeat = max(1, int(slow_repeat))
        self.still_radius_steps = max(0, int(still_radius_steps))
        self.no_stills = bool(no_stills)
        self._overlays: dict[int, list[str]] = {}
        self._event_step: int | None = None
        self._first_place_step: int | None = None
        self.frame_steps: list[int] = []

    @property
    def event_step(self) -> int | None:
        return self._event_step if self._event_step is not None else self._first_place_step

    def mark_event(self, step: int) -> None:
        """Set the event step used by the slow window and the before/at/after stills."""
        self._event_step = int(step)

    def note_phase(self, step: int, phase: str) -> None:
        if str(phase) == "descend_place" and self._first_place_step is None:
            self._first_place_step = int(step)

    def note_frame(self, step: int) -> None:
        """Record that a clip frame was captured at ``step`` (call once per captured frame)."""
        self.frame_steps.append(int(step))

    def add_overlay(self, step: int, lines: Sequence[str]) -> None:
        """Store overlay text lines for ``step`` (drawn later with :func:`add_overlay`)."""
        self._overlays[int(step)] = [str(x) for x in lines]

    def lines_at(self, step: int) -> list[str]:
        return list(self._overlays.get(int(step), ()))

    def draw(self, frame: np.ndarray, step: int) -> np.ndarray:
        return add_overlay(frame, int(step), self.lines_at(step))

    def slow_window_indices(self, steps: Sequence[int] | None = None) -> list[int]:
        return slow_window(
            self.frame_steps if steps is None else steps,
            self.event_step,
            window=self.slow_window_steps,
            repeat=self.slow_repeat,
        )

    def still_steps(self) -> dict[str, int] | None:
        if self.no_stills or self.event_step is None:
            return None
        event = int(self.event_step)
        return event_still_steps(event, before=self.still_radius_steps, after=self.still_radius_steps)

    def still_indices(self, steps: Sequence[int] | None = None) -> dict[str, int | None]:
        if self.no_stills:
            return {"before": None, "at": None, "after": None}
        return select_event_stills(
            self.frame_steps if steps is None else steps,
            self.event_step,
            before=self.still_radius_steps,
            after=self.still_radius_steps,
        )

    def save_stills(self, out_dir, frames_by_step) -> dict:
        """Save the before/at/after event stills for this timeline (no-op when ``no_stills``)."""
        return save_event_stills(
            out_dir,
            frames_by_step,
            self.event_step,
            before=self.still_radius_steps,
            after=self.still_radius_steps,
            no_stills=self.no_stills,
            timeline=self,
        )

    def summary(self) -> dict:
        return {
            "event_step": self.event_step,
            "event_marked": self._event_step is not None,
            "event_default_descend_place": self._event_step is None and self._first_place_step is not None,
            "slow_window_steps": self.slow_window_steps,
            "slow_repeat": self.slow_repeat,
            "still_radius_steps": self.still_radius_steps,
            "no_stills": self.no_stills,
            "still_steps": self.still_steps(),
            "overlay_steps": len(self._overlays),
        }


def save_event_stills(
    out_dir,
    frames_by_step,
    event_step: int | None,
    *,
    before: int = DEFAULT_STILL_RADIUS_STEPS,
    after: int = DEFAULT_STILL_RADIUS_STEPS,
    no_stills: bool = False,
    timeline: ProofTimeline | None = None,
) -> dict:
    """Write before/at/after event stills (selected arm wrist RGB) into ``out_dir``.

    ``frames_by_step`` maps control step -> {name: uint8 RGB frame}. The nearest captured frame to
    ``event_step - before``, ``event_step`` and ``event_step + after`` is saved as
    ``<label>_<name>.png``. With ``no_stills=True`` nothing is written (the ``--no-stills``
    fallback) and the directory is not created. If ``timeline`` is given its per-step overlay lines
    are drawn on each still.
    """
    from pathlib import Path

    from PIL import Image

    out = Path(out_dir)
    result: dict = {"written": {}, "no_stills": bool(no_stills), "skipped": None}
    if no_stills:
        result["skipped"] = "no_stills"
        return result
    if event_step is None or not frames_by_step:
        result["skipped"] = "no event step or no frames"
        return result
    steps = sorted(int(s) for s in frames_by_step)
    selected = select_event_stills(steps, event_step, before=before, after=after)
    out.mkdir(parents=True, exist_ok=True)
    for label, index in selected.items():
        if index is None:
            continue
        step = steps[index]
        frames = frames_by_step.get(step, {})
        for name, frame in frames.items():
            img = add_overlay(frame, step, timeline.lines_at(step)) if timeline is not None else rgb_to_uint8(frame)
            path = out / f"{label}_{name}.png"
            Image.fromarray(img, mode="RGB").save(path)
            result["written"].setdefault(label, {"step": step, "files": {}})["files"][name] = str(path)
    return result
