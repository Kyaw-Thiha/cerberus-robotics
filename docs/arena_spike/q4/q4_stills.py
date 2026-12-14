"""Q4 stills: three PNGs per attempt at the phase boundaries, and a hard rule that they never cost a trial.

CONTRACT 3.5 fixes the interface::

    rec = StillsRecorder(env, out_dir, attempt)
    rec.capture("pregrasp")     # -> {"ok": bool, "path" | "error"}

One close side view plus one wider view, stacked horizontally into a single 640x360-per-camera PNG per label, written
as ``<out_dir>/stills/attempt_XX_<label>.png``. Cameras are created lazily on the first capture, and only when
``enabled`` -- an RTX out-of-memory already killed the Q3 video on box 1204088, so every failure path here returns a
dict and the physics run continues without stills.

Built on the Q3 capture code (``docs/arena_spike/q3/q3_capture.py``: ``build_rig`` for the two views and
``MultiView`` for the stacking), with the same camera geometry the recorder's ``_make_capture_rig`` uses.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_Q3 = _REPO / "docs" / "arena_spike" / "q3"
for _path in (str(_REPO), str(_Q3)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

LABELS = ("pregrasp", "close_end", "lift_top")
_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _write_png(path: Path, frame) -> None:
    """Write a PNG with imageio when available, Pillow otherwise. Raises only if neither can write."""
    try:
        import imageio.v2 as imageio

        imageio.imwrite(str(path), frame)
        return
    except Exception:  # noqa: BLE001 - fall through to Pillow
        pass
    from PIL import Image

    Image.fromarray(np.asarray(frame)).save(str(path))


def _default_rig(env, width: int, height: int):
    """The Q3 capture rig: close side view of the pads and cube, plus a wide view (two stacked frames)."""
    import q3_capture

    import common.cerberus_eval.camera_rig as cr
    from common.cerberus_compat.isaac_data import as_tensor

    robot = env.scene["robot"]
    base = as_tensor(robot.data.root_pos_w)[0].detach().cpu().numpy()
    pick_key = _pick_key(env)
    obj = as_tensor(env.scene[pick_key].data.root_pos_w)[0].detach().cpu().numpy()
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
    eye_wide = base + 0.55 * fwd + 0.60 * side + np.array([0.0, 0.0, 0.80])
    yaw_wide = float(np.arctan2(obj[1] - eye_wide[1], obj[0] - eye_wide[0]))
    specs.append(cr.CameraSpec("wide", "overview", (width, height), hfov_deg=60.0,
                               world_pose=(float(eye_wide[0]), float(eye_wide[1]), float(eye_wide[2]),
                                           yaw_wide, 26.0)))
    rig = cr.CameraRig(robot_prim_path="/World/envs/env_0/Robot", specs=specs)
    return q3_capture.MultiView(rig, [spec.name for spec in specs])


def _pick_key(env) -> str:
    for key in ("dex_cube", "pick_box"):
        try:
            present = key in env.scene
        except Exception:  # noqa: BLE001 - a scene that cannot answer is treated as absent
            present = False
        if present:
            return key
    raise KeyError("no pick object (dex_cube / pick_box) in the scene")


class StillsRecorder:
    """Capture stills at phase boundaries. Every method returns a dict; none of them raises."""

    def __init__(self, env, out_dir, attempt: int, enabled: bool = True, *, opts=None,
                 width: int = 640, height: int = 360, rig_factory=None):
        self.env = env
        self.out_dir = Path(out_dir)
        self.attempt = int(attempt)
        self.enabled = bool(enabled)
        self.opts = opts
        self.width = int(width)
        self.height = int(height)
        self._rig_factory = rig_factory
        self._rig = None
        self.camera_error: str | None = None
        self.camera_created = False
        self.captured: list[dict] = []
        self.errors: list[dict] = []

    # -- rig ----------------------------------------------------------------------------------------------------
    def _ensure_rig(self):
        if self._rig is not None:
            return self._rig
        self.camera_created = True
        if self._rig_factory is not None:
            rig = self._rig_factory(self.env, self.width, self.height)
        elif self.opts is not None:
            import q3_capture

            rig = q3_capture.build_rig(self.env, self.opts, width=self.width, height=self.height)
        else:
            rig = _default_rig(self.env, self.width, self.height)
        self._rig = rig
        return rig

    # -- capture ------------------------------------------------------------------------------------------------
    def capture(self, label: str) -> dict:
        if not self.enabled:
            return {"ok": False, "skipped": True, "reason": "disabled", "label": label}
        if not isinstance(label, str) or not _LABEL_RE.match(label or ""):
            result = {"ok": False, "error": f"invalid label {label!r}", "label": label}
            self.errors.append(result)
            return result
        try:
            rig = self._ensure_rig()
            try:
                self.env.sim.render()
            except BaseException as exc:  # noqa: BLE001 - rendering is evidence, never a gate
                self.camera_error = self.camera_error or f"render: {type(exc).__name__}: {exc}"
            frame = rig.capture("work")
            if frame is None or getattr(frame, "size", 0) == 0:
                raise RuntimeError("camera returned an empty frame")
            path = self.out_dir / "stills" / f"attempt_{self.attempt:02d}_{label}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_png(path, np.asarray(frame))
            result = {"ok": True, "path": str(path), "label": label}
            self.captured.append(result)
            return result
        except BaseException as exc:  # noqa: BLE001 - including a raising camera or a missing PNG writer
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "label": label}
            self.errors.append(result)
            self.camera_error = self.camera_error or result["error"]
            return result

    # -- reporting ----------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        return {"enabled": self.enabled, "attempt": self.attempt,
                "camera_created": self.camera_created, "camera_error": self.camera_error,
                "captured": list(self.captured), "errors": list(self.errors),
                "ok": not self.errors}

    def close(self) -> dict:
        """Nothing to release (PNGs are written per capture); kept so callers can use a with-style lifecycle."""
        return self.summary()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False
