"""Capture helpers for the E-series videos: two camera views side by side, plus stills that survive a bad MP4.

Used by `q3_arena_run.py` when `--capture-dir` is set, so the video run applies exactly the same overrides as the
experiment run (cube size, no-cube mode, arm gains) through the same code path. The recorder's own capture is one
camera; this adapter keeps its interface (`capture("work")`) and returns a stacked frame.
"""

from __future__ import annotations

import numpy as np


def stack_frames(frames):
    """Horizontally stack equal-height frames; missing frames become black rather than dropping the frame."""
    if not frames:
        return None
    height = min(f.shape[0] for f in frames)
    width = min(f.shape[1] for f in frames)
    parts = []
    for f in frames:
        img = f[:height, :width, :3]
        parts.append(img)
        parts.append(np.zeros((height, 2, 3), dtype=img.dtype))
    return np.concatenate(parts[:-1], axis=1)


class MultiView:
    """Adapter with the recorder's rig interface: capture('work') returns both views side by side."""

    def __init__(self, rig, names):
        self.rig = rig
        self.names = list(names)

    def capture(self, _name="work"):
        return stack_frames([self.rig.capture(n) for n in self.names])


def build_rig(env, opts, *, width: int = 640, height: int = 360, single: bool = False):
    """Close side view of the pads and cube (closing axis across the frame) plus a wide view."""
    import common.cerberus_eval.camera_rig as cr
    import scripts.arena_mimic_go2_arx5 as rec
    from common.cerberus_compat.isaac_data import as_tensor

    base = as_tensor(env.scene["robot"].data.root_pos_w)[0].detach().cpu().numpy()
    obj = as_tensor(env.scene[rec.emb.pick_entity_name(opts)].data.root_pos_w)[0].detach().cpu().numpy()
    fwd = obj - base
    fwd[2] = 0.0
    norm = float(np.linalg.norm(fwd))
    if norm < 1e-6:
        raise RuntimeError("robot and object coincide")
    fwd = fwd / norm
    side = np.array([-fwd[1], fwd[0], 0.0])
    specs = []
    eye_close = obj + 0.30 * side + np.array([0.0, 0.0, 0.14])
    yaw_close = float(np.arctan2(obj[1] - eye_close[1], obj[0] - eye_close[0]))
    specs.append(cr.CameraSpec("close", "overview", (width, height), hfov_deg=42.0,
                               world_pose=(float(eye_close[0]), float(eye_close[1]), float(eye_close[2]),
                                           yaw_close, 24.0)))
    if not single:
        eye_wide = base + 0.55 * fwd + 0.60 * side + np.array([0.0, 0.0, 0.80])
        yaw_wide = float(np.arctan2(obj[1] - eye_wide[1], obj[0] - eye_wide[0]))
        specs.append(cr.CameraSpec("wide", "overview", (width, height), hfov_deg=60.0,
                                   world_pose=(float(eye_wide[0]), float(eye_wide[1]), float(eye_wide[2]),
                                               yaw_wide, 26.0)))
    rig = cr.CameraRig(robot_prim_path="/World/envs/env_0/Robot", specs=specs)
    return MultiView(rig, [s.name for s in specs])


class StillsVideo:
    """The recorder's `_AttemptVideo` interface plus first/middle/last PNGs per attempt."""

    def __init__(self, path, fps: int):
        self.path = path
        self.fps = fps
        self.frames = 0
        self.error = None
        self._writer = None
        self._frames_seen: list = []
        self.stills: list[str] = []

    def add(self, frame) -> None:
        try:
            import imageio.v2 as imageio

            if getattr(frame, "ndim", 0) != 3 or getattr(frame, "size", 0) == 0:
                return
            if self._writer is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._writer = imageio.get_writer(str(self.path), fps=self.fps, macro_block_size=1,
                                                  quality=6, ffmpeg_log_level="error")
            self._writer.append_data(frame)
            self.frames += 1
            self._frames_seen.append(np.asarray(frame))
            if len(self._frames_seen) > 3:
                self._frames_seen.pop(1)  # keep first, a rolling middle, last
        except BaseException as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            except BaseException as exc:  # noqa: BLE001
                self.error = self.error or f"close: {type(exc).__name__}: {exc}"
        try:
            import imageio.v2 as imageio

            for i, frame in enumerate(self._frames_seen):
                p = self.path.parent / f"still_{i:03d}.png"
                imageio.imwrite(str(p), frame)
                self.stills.append(str(p))
        except BaseException as exc:  # noqa: BLE001
            self.error = self.error or f"stills: {type(exc).__name__}: {exc}"
