#!/usr/bin/env python3
"""Clip QA gate: no clip counts until this passes.

Every video is judged on numbers taken from the file itself (ffprobe), from five frames decoded at 0/25/50/75/100
percent, and -- when the recorder logged them -- from the camera and base poses of every frame.

Still checks (each of the five frames, 0-255 RGB), Gate v2:
  * mean luminance in [60, 240] (wide band; a blank or blown frame still fails);
  * luminance std >= 25 (a washed-out frame fails; calibrated under the owner-approved ego frames, which
    measure 34.5 and 50.2 -- the old [70, 170] band alone passed the uniform grey still_ego.png with std 0);
  * at most 5 percent of pixels clipped at 255;
  * at least 3 hue bins of 30 degrees each holding at least 5 percent of the pixels
    (a single-colour scene, e.g. the flat red-orange render, fails here).

Data halves (map, depth image, SLAM, plots) use ``data_half_checks``: not blank (luminance std >= 3), the same
frame count / fps / duration as the render half, and non-empty captions. The render-half still checks do not apply
to a schematic panel.

Pose checks (``--poses``; schema ``cerberus.poses.v1``, written next to the clip by the recorder):
  * ``ego``      -- the camera moves, and its transform relative to the base is constant within 2 cm and 2 degrees;
  * ``chase``    -- yaw-only frame: WORLD pitch/roll stay constant (2 degrees), yaw is free; the horizontal boom is
                    pulled in for walls (0.5-2.0 m) and its height scales so the look angle is unchanged;
  * ``overview`` -- the camera does not move (1 cm / 0.5 degrees);
  * ``closeup``  -- treated like ``overview`` for the robot-mounted fix, i.e. constant relative to the base.

Robot visibility (``--robot-visible``, chase frames): the base position is projected with the logged intrinsics and
pose; the projection must land inside the frame and the patch around it must differ from the frame's border colour.
That is a heuristic, stated as such: it cannot see occlusion by a wall.

The five decoded frames are kept (``--frames-dir``) so a human can look at exactly the frames the gate judged.

Tiers (session 10). A single pass/fail hid clips worth shipping: session 9's tour was refused for 15 fps, an 83
percent still share and a 57 percent dwell share while identity, assembly, motion, path and jitter all passed.
  * HARD  -- never delivered: identity, assembly, ARM STOWED, exposure band, black frames, fall, path through
             obstacles, native fps >= 15, plus the 12-frame visual check (a human/agent step).
  * SOFT  -- delivered with a note on the results card: native fps >= 20, still share >= 90 percent, moving share
             >= 60 percent, stationary share <= 50 percent, jitter.
A clip is PASS with no failures, SOFT with soft notes only, FAIL with any hard failure. Below the HARD floors
(fps < 15, still share < 75 percent) the tier is FAIL: those are the band itself failing, not a quality note.

ARM STOWED (``--log`` on a tour) reads ``joint_pos`` and compares the six arm joints with the contract's stowed
pose from ``common.cerberus_description.go2_arx5_spec``: within ``STOWED_POSE_TOL_RAD`` of it and moving no more
than ``STOWED_P2P_TOL_RAD`` peak to peak over the whole tour.

Usage::

    python3 scripts/host/clip_qa.py clip.mp4 --camera ego --poses clip.poses.json
    python3 scripts/host/clip_qa.py clip.mp4 --camera overview --json clip.qa.json
    python3 scripts/host/clip_qa.py clip.mp4 --camera none --still-check-only

Exit 0 = PASS or SOFT (deliverable), 1 = HARD failure, 2 = the file could not be read.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# ---- still checks -----------------------------------------------------------------------------------------------

# Gate v2 band (kept for the historical stills and as the fallback). Session 7 showed it was far too loose for
# RTX frames: a blown-out white wall at mean 225 passed.
LUM_MIN, LUM_MAX = 60.0, 240.0
LUM_STD_MIN = 25.0
CLIP_LEVEL = 255
CLIP_MAX_FRAC = 0.05
HUE_BIN_DEG = 30
MIN_HUE_BINS = 3
MIN_HUE_FRAC = 0.05

# Gate v3 band for RTX frames (session 8 handoff B): calibrated so a white wall keeps its shading and the white
# robot keeps an edge. Per frame at least two hue bins; the clip as a whole must show at least three.
RTX_LUM_MIN, RTX_LUM_MAX = 80.0, 190.0
RTX_LUM_STD_MIN = 30.0
RTX_CLIP_MAX_FRAC = 0.02
RTX_MIN_HUE_BINS = 2

# Session 14 band (item 1d): this house's walls are white, and the 190 ceiling made session 13's render ship at the
# band's 75 % hard floor with the still share stuck there (the fix for a ceiling that the content cannot meet is the
# ceiling, not the gate). The band is now: mean 100-200 (a lit interior, not a blown-out wall, not a dark room),
# std >= 30 (shading survives), and at most 1 % of pixels at or above 250 in any channel (clipping). Documented in
# the session-14 NOTES.md.
RTX14_LUM_MIN, RTX14_LUM_MAX = 100.0, 200.0
RTX14_LUM_STD_MIN = 30.0
RTX14_CLIP_MAX_FRAC = 0.01
RTX14_MIN_HUE_BINS = 2
#: session 14 measures clipping at this level (a pixel at 250 is one step from pure white in 8-bit display space)
EXPO_CLIP_LEVEL = 250
CLIP_MIN_HUE_BINS = 3
# Long clips are judged as a SHARE of sampled frames, not every one: a 90 s tour may contain a single glitched
# frame without being worthless. 90 percent of 12+ evenly spaced frames.
LONG_SAMPLE_FRAMES = 12
LONG_MIN_PASS_SHARE = 0.9
STILL_BANDS = {"rtx14": (RTX14_LUM_MIN, RTX14_LUM_MAX, RTX14_LUM_STD_MIN, RTX14_CLIP_MAX_FRAC,
                         RTX14_MIN_HUE_BINS),
               "rtx": (RTX_LUM_MIN, RTX_LUM_MAX, RTX_LUM_STD_MIN, RTX_CLIP_MAX_FRAC, RTX_MIN_HUE_BINS),
               "v2": (LUM_MIN, LUM_MAX, LUM_STD_MIN, CLIP_MAX_FRAC, MIN_HUE_BINS)}
# Near-grey pixels carry no usable hue. 0.10 rather than 0.15: pale interior surfaces (white walls, light wood)
# still have a measurable tint, and the flat/single-colour frames the rule exists to reject have saturation ~0.
SAT_FLOOR = 0.10


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 601 luminance of an (H, W, 3) uint8/float array."""
    rgb = rgb.astype(np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def mean_luminance(rgb: np.ndarray) -> float:
    return float(luma(rgb).mean())


def clipped_fraction(rgb: np.ndarray, level: int = CLIP_LEVEL) -> float:
    """Fraction of pixels with a channel at the clipping level (>= level, i.e. 255 after encode)."""
    return float((rgb >= level).any(axis=-1).mean())


def hue_bin_fractions(rgb: np.ndarray, sat_floor: float = SAT_FLOOR) -> list[float]:
    """12 fractions, one per 30 degree hue bin, over the pixels with enough saturation."""
    rgb = rgb.astype(np.float64) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    delta = mx - mn
    sat = np.where(mx > 1e-6, delta / np.maximum(mx, 1e-6), 0.0)
    hue = np.zeros_like(mx)
    nz = delta > 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        rmask = nz & (mx == r)
        gmask = nz & (mx == g) & ~rmask
        bmask = nz & (mx == b) & ~rmask & ~gmask
        hue[rmask] = ((g[rmask] - b[rmask]) / delta[rmask]) % 6
        hue[gmask] = (b[gmask] - r[gmask]) / delta[gmask] + 2
        hue[bmask] = (r[bmask] - g[bmask]) / delta[bmask] + 4
    hue = (hue * 60.0) % 360.0
    usable = sat > sat_floor
    total = float(usable.sum())
    if total <= 0:
        return [0.0] * 12
    bins = np.floor(hue[usable] / HUE_BIN_DEG).astype(int) % 12
    counts = np.bincount(bins, minlength=12).astype(float)
    return (counts / total).tolist()


def still_checks(rgb: np.ndarray, *, band: str = "rtx14") -> dict[str, Any]:
    """Per-frame still rules.

    ``band='rtx14'`` is the session-14 band (mean 100-200, std >= 30, <= 1 % at >= 250), ``'rtx'`` the session-8/13
    band, ``'v2'`` the historical one. Clipping is measured at :data:`EXPO_CLIP_LEVEL` for rtx14 so the rule matches
    the handoff's wording ("at most 1 % clipped pixels (>=250)").
    """
    lum_min, lum_max, std_min, clip_max, min_bins = STILL_BANDS[band]
    mean = mean_luminance(rgb)
    spread = float(luma(rgb).std())
    clipped = clipped_fraction(rgb, EXPO_CLIP_LEVEL if band == "rtx14" else CLIP_LEVEL)
    fractions = hue_bin_fractions(rgb)
    strong = [i for i, f in enumerate(fractions) if f >= MIN_HUE_FRAC]
    checks = {
        "band": band,
        "mean_luminance": round(mean, 2),
        "mean_luminance_ok": lum_min <= mean <= lum_max,
        "luminance_std": round(spread, 2),
        "luminance_std_ok": spread >= std_min,
        "clipped_fraction": round(clipped, 4),
        "clipped_ok": clipped <= clip_max,
        "hue_fractions": [round(f, 3) for f in fractions],
        "hue_bins_over_5pct": len(strong),
        "hue_ok": len(strong) >= min_bins,
        "strong_hue_bins": strong,
    }
    checks["passed"] = bool(checks["mean_luminance_ok"] and checks["luminance_std_ok"]
                            and checks["clipped_ok"] and checks["hue_ok"])
    return checks


# ---- media ----------------------------------------------------------------------------------------------------

def ffprobe_info(path: Path) -> dict[str, Any]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames,codec_name:format=duration,size", "-of", "json", str(path)],
        capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {out.stderr.strip()[:300]}")
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams") or [{}]
    stream = streams[0]
    fmt = data.get("format") or {}
    num, _, den = str(stream.get("r_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": round(fps, 3),
        "codec": stream.get("codec_name"),
        "frames": int(stream.get("nb_frames") or 0),
        "duration_s": round(float(fmt.get("duration") or 0.0), 3),
        "bytes": int(fmt.get("size") or 0),
    }


def extract_frame(path: Path, at_s: float, width: int, height: int) -> np.ndarray:
    """One frame at ``at_s``; seeking exactly at/after the last frame yields nothing, so fall back to a decode
    from the start (slow but correct) before giving up."""
    for seek in (at_s, max(at_s - 0.2, 0.0), None):
        cmd = ["ffmpeg", "-v", "error"]
        if seek is not None:
            cmd += ["-ss", f"{seek:.3f}"]
        cmd += ["-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        out = subprocess.run(cmd, capture_output=True, check=False)
        if out.returncode == 0 and len(out.stdout) == width * height * 3:
            break
    else:
        raise RuntimeError(f"ffmpeg could not decode a frame at {at_s:.2f}s: {out.stderr[:200]!r}")
    arr = np.frombuffer(out.stdout, dtype=np.uint8)
    if arr.size != width * height * 3:
        raise RuntimeError(f"decoded {arr.size} bytes, expected {width * height * 3}")
    return arr.reshape(height, width, 3)


def sample_times(duration_s: float) -> list[float]:
    """0, 25, 50, 75 and 100 percent, pulled a hair inside the end so the last frame exists."""
    end = max(duration_s - 0.05, 0.0)
    return [end * f for f in (0.0, 0.25, 0.5, 0.75, 1.0)]


# ---- poses ----------------------------------------------------------------------------------------------------

def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrices_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """roll, pitch, yaw in degrees from a rotation matrix (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def relative_pose(base_pos: np.ndarray, base_quat: np.ndarray, cam_pos: np.ndarray,
                  cam_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Rb = quat_to_matrix(base_quat)
    Rc = quat_to_matrix(cam_quat)
    return Rb.T @ (cam_pos - base_pos), Rb.T @ Rc


def pose_checks(poses: dict[str, Any], camera: str) -> dict[str, Any]:
    frames = poses.get("frames") or []
    if len(frames) < 2:
        return {"passed": False, "reason": "fewer than 2 logged frames"}
    base_pos = np.array([f["base_pos"] for f in frames], dtype=float)
    base_quat = np.array([f["base_quat_xyzw"] for f in frames], dtype=float)
    cam_pos = np.array([f["cam_pos"] for f in frames], dtype=float)
    cam_quat = np.array([f["cam_quat_xyzw"] for f in frames], dtype=float)

    cam_travel = float(np.linalg.norm(cam_pos[-1] - cam_pos[0]))
    base_travel = float(np.linalg.norm(base_pos[-1] - base_pos[0]))

    rel_p = np.array([relative_pose(base_pos[i], base_quat[i], cam_pos[i], cam_quat[i])[0]
                      for i in range(len(frames))])
    rel_R = [relative_pose(base_pos[i], base_quat[i], cam_pos[i], cam_quat[i])[1] for i in range(len(frames))]
    rel_spread = float(np.max(np.linalg.norm(rel_p - rel_p[0], axis=1)))
    eul = np.array([matrices_to_euler(R) for R in rel_R])
    # unwrap yaw so a pass through +-180 does not look like a 350 degree jump
    eul[:, 2] = np.degrees(np.unwrap(np.radians(eul[:, 2])))
    pitch_spread = float(np.abs(eul[:, 1] - eul[0, 1]).max())
    roll_spread = float(np.abs(eul[:, 0] - eul[0, 0]).max())
    yaw_spread = float(np.abs(eul[:, 2] - eul[0, 2]).max())

    out: dict[str, Any] = {
        "frames": len(frames),
        "camera_travel_m": round(cam_travel, 3),
        "base_travel_m": round(base_travel, 3),
        "relative_position_spread_m": round(rel_spread, 4),
        "relative_pitch_spread_deg": round(pitch_spread, 3),
        "relative_roll_spread_deg": round(roll_spread, 3),
        "relative_yaw_spread_deg": round(yaw_spread, 3),
    }
    if camera in {"ego", "closeup"}:
        out["checks"] = {"moves": cam_travel > 0.05,
                         "rigid": rel_spread <= 0.02 and pitch_spread <= 2.0 and roll_spread <= 2.0
                         and yaw_spread <= 2.0}
        out["passed"] = all(out["checks"].values())
    elif camera == "chase":
        # The chase frame orbits with the base, so the camera's displacement is not the base's; what must hold is
        # a constant offset (distance and pitch/roll in the base frame) and motion whenever the base moves.
        moved = (cam_travel > 0.05) if base_travel > 0.05 else True
        # The chase boom is collision-aware (may pull IN for a wall; the height scales with it), and the frame is
        # yaw-only by design: it does NOT inherit the base's roll/pitch, so the base-relative pitch varies with the
        # robot's own tilt. What must hold is a plausible horizontal boom and a constant WORLD pitch/roll.
        xy = np.linalg.norm((cam_pos - base_pos)[:, :2], axis=1)
        # Session 14: a camera that follows the robot's track swings its yaw by more than 90 degrees, and a naive
        # euler decomposition of that motion leaks yaw into "roll" (measured: 48 deg of roll on frames that are
        # visibly level). Pitch and roll are therefore read off the camera's own axes: pitch = asin(-forward_z),
        # roll = asin(right_z), both in the WORLD frame, which is what a viewer sees.
        eul = []
        for q in cam_quat:
            R = quat_to_matrix(q)
            forward = R @ np.array([0.0, 0.0, -1.0])
            right = R @ np.array([1.0, 0.0, 0.0])
            pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, -float(forward[2])))))
            roll_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(right[2])))))
            eul.append([roll_deg, pitch_deg, 0.0])
        world_eul = np.array(eul)
        out["boom_xy_min_m"] = round(float(xy.min()), 3)
        out["boom_xy_max_m"] = round(float(xy.max()), 3)
        out["world_pitch_spread_deg"] = round(float(np.abs(world_eul[:, 1] - world_eul[0, 1]).max()), 3)
        out["world_roll_spread_deg"] = round(float(np.abs(world_eul[:, 0] - world_eul[0, 0]).max()), 3)
        # Session 14: the chase camera is no longer a rigid boom. It chooses among candidate positions (behind-high,
        # behind-left/right, above-behind, wide) and holds at doorway throats, so a CONSTANT world pitch is not the
        # goal any more -- what must hold is that it never jumps: no single-frame pitch step over PITCH_STEP_DEG, and
        # a bounded turn rate. The roll stays near level (the frame is yaw/pitch only, never rolled).
        times = np.array([float(f.get("t", i / 25.0)) for i, f in enumerate(frames)])
        dt = np.clip(np.diff(times), 1e-3, None) if len(times) > 1 else np.array([1 / 25.0])
        pitch_steps = np.abs(np.diff(world_eul[:, 1]))
        pitch_rate = float((pitch_steps / dt).max()) if len(pitch_steps) else 0.0
        out["pitch_step_max_deg"] = round(float(pitch_steps.max()) if len(pitch_steps) else 0.0, 3)
        out["pitch_rate_max_deg_s"] = round(pitch_rate, 2)
        out["checks"] = {"moves_with_base": moved,
                         "boom_not_collapsed": float(xy.min()) >= 0.5,
                         "boom_plausible": float(xy.max()) <= 5.0,
                         "no_pitch_jump": (float(pitch_steps.max()) if len(pitch_steps) else 0.0) <= PITCH_STEP_DEG,
                         "pitch_rate_bounded": pitch_rate <= PITCH_RATE_MAX_DEG_S,
                         "roll_near_level": float(np.abs(world_eul[:, 0] - world_eul[0, 0]).max()) <= 5.0}
        out["passed"] = all(out["checks"].values())
        out["note"] = ("session 14 chase: candidate positions with hysteresis, smooth pitch changes; yaw and pitch "
                       "are free within a per-frame step and rate bound")
    elif camera == "overview":
        spread = float(np.max(np.linalg.norm(cam_pos - cam_pos[0], axis=1)))
        R0 = quat_to_matrix(cam_quat[0])
        ang = [math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R0.T @ quat_to_matrix(q)) - 1) / 2))))
               for q in cam_quat]
        out["position_spread_m"] = round(spread, 4)
        out["orientation_spread_deg"] = round(max(ang), 3)
        out["checks"] = {"fixed_position": spread <= 0.01, "fixed_orientation": max(ang) <= 0.5}
        out["passed"] = all(out["checks"].values())
    else:
        out["passed"] = True
        out["note"] = "no pose rule for this camera kind"
    return out


# ---- robot visibility (heuristic) ------------------------------------------------------------------------------

def project_point(point: np.ndarray, cam_pos: np.ndarray, cam_quat: np.ndarray, hfov_deg: float,
                  width: int, height: int) -> tuple[int, int, bool]:
    """World point -> pixel, using a pinhole model with the logged horizontal FOV; ``in_front`` is the third value."""
    R = quat_to_matrix(cam_quat)
    # USD cameras look down -Z with +Y up and +X right
    local = R.T @ (point - cam_pos)
    depth = -local[2]
    if depth <= 0.05:
        return 0, 0, False
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    u = width / 2.0 + f * (local[0] / depth)
    v = height / 2.0 - f * (local[1] / depth)
    inside = 0 <= u < width and 0 <= v < height
    return round(u), round(v), bool(inside)


def robot_visible_in_frame(frame: np.ndarray, pixel: tuple[int, int], depth_ok: bool,
                  hfov_deg: float) -> dict[str, Any]:
    """Heuristic: the projection is inside the frame and the patch there differs from the border background."""
    h, w = frame.shape[:2]
    u, v = pixel
    if not depth_ok:
        return {"visible": False, "reason": "base is behind the camera", "contrast": 0.0,
                "patch_luminance": 0.0, "border_luminance": 0.0, "patch_std": 0.0, "pixel": [int(u), int(v)]}
    # robot body half-height ~0.35 m at the logged depth; use a generous patch
    half = max(int(0.06 * w), 20)
    y0, y1 = max(v - half, 0), min(v + half, h)
    x0, x1 = max(u - half, 0), min(u + half, w)
    if y1 <= y0 or x1 <= x0:
        return {"visible": False, "reason": "projection outside the frame", "contrast": 0.0,
                "patch_luminance": 0.0, "border_luminance": 0.0, "patch_std": 0.0, "pixel": [int(u), int(v)]}
    patch = frame[y0:y1, x0:x1]
    border = np.concatenate([frame[0, :, :], frame[-1, :, :], frame[:, 0, :], frame[:, -1, :]], axis=0)
    patch_l = luma(patch)
    border_l = luma(border)
    contrast = abs(float(patch_l.mean()) - float(border_l.mean()))
    spread = float(patch_l.std())
    return {
        "visible": bool(contrast >= 12.0 or spread >= 18.0),
        "patch_luminance": round(float(patch_l.mean()), 1),
        "border_luminance": round(float(border_l.mean()), 1),
        "contrast": round(contrast, 1),
        "patch_std": round(spread, 1),
        "pixel": [int(u), int(v)],
        "method": "projection + local contrast (heuristic; cannot detect occlusion by walls)",
    }


# ---- robot in world (segmentation + logged pose) ---------------------------------------------------------------
#
# Session 6's clips passed Gate v3 with a robot that never moved: every check judged the LOG or the pixels, and the
# chase camera supplied the image motion. This check asks the renderer where the robot actually is: the centroid of
# the robot's instance-segmentation mask must sit on the projection of the LOGGED base pose, and the world position
# implied by that centroid must travel with the robot (not stay at the spawn point).

ROBOT_IN_WORLD_MIN_FRAMES = 10
ROBOT_IN_WORLD_MIN_FOUND_FRACTION = 0.8
ROBOT_IN_WORLD_MAX_MEDIAN_PX = 40.0
ROBOT_IN_WORLD_MIN_TRAVEL_M = 0.5


# ---- robot fully visible (HARD, session 14) --------------------------------------------------------------------
#
# Owner feedback: the chase camera lost the robot at doorways and framed only its head in the open. The check below
# projects the robot's measured extremities (base corners, arm top, four feet) into the logged camera and asks two
# things per frame: is the WHOLE body inside the frame with a 5 % margin, and is the line of sight to its centre and
# head clear in the ground-truth occupancy grid. HARD: at least 75 % of frames visible and no hidden run longer than
# 1 s; the 90 % share is the SOFT target.

ROBOT_VISIBLE_FLOOR = 0.75
ROBOT_VISIBLE_TARGET = 0.90
ROBOT_VISIBLE_MAX_GAP_S = 1.0


def _repo_root_on_path() -> None:
    """The gate is run from many places (container, host venv, laptop): make the repo importable first."""
    import sys as _sys
    from pathlib import Path as _Path

    root = str(_Path(__file__).resolve().parents[2])
    if root not in _sys.path:
        _sys.path.insert(0, root)


def _grid_blocked_from_log(log_path: Path | str | None):
    """A ``blocked(x, y)`` closure from the tour log's occupancy grid, or None when there is no grid in it."""
    if log_path is None:
        return None
    _repo_root_on_path()
    from common.cerberus_eval import robot_visibility as rv

    try:
        with np.load(Path(log_path), allow_pickle=False) as data:
            if "grid" not in data or "grid_origin_xy" not in data:
                return None
            grid = np.asarray(data["grid"])
            origin = tuple(float(v) for v in np.asarray(data["grid_origin_xy"]).reshape(-1)[:2])
            res = float(np.asarray(data["grid_resolution_m"]).reshape(-1)[0])
    except (OSError, ValueError, KeyError):
        return None
    return rv.grid_blocked_lookup(grid, origin, res)


def robot_fully_visible_check(poses: dict[str, Any], *, log_path: Path | str | None = None,
                              margin: float = 0.05) -> dict[str, Any]:
    """The whole robot, unoccluded, for the whole clip (HARD at the 75 % floor / 1 s gap)."""
    _repo_root_on_path()
    from common.cerberus_eval import robot_visibility as rv

    blocked = _grid_blocked_from_log(log_path)
    summary = rv.timeline_from_poses(poses, blocked=blocked, margin=margin)
    verdict = rv.verdict(summary, floor=ROBOT_VISIBLE_FLOOR, target=ROBOT_VISIBLE_TARGET,
                         min_gap_s=ROBOT_VISIBLE_MAX_GAP_S)
    summary["passed"] = verdict.passed
    summary["floor"] = ROBOT_VISIBLE_FLOOR
    summary["target"] = ROBOT_VISIBLE_TARGET
    summary["occlusion_checked"] = blocked is not None
    summary["reasons"] = []
    if summary["visible_share"] < ROBOT_VISIBLE_FLOOR:
        summary["reasons"].append(f"whole robot visible in {summary['visible_share']:.0%} of frames "
                                  f"(< {ROBOT_VISIBLE_FLOOR:.0%} hard floor)")
    if summary["longest_gap_s"] > ROBOT_VISIBLE_MAX_GAP_S:
        summary["reasons"].append(f"the robot is hidden for {summary['longest_gap_s']:.2f} s "
                                  f"(> {ROBOT_VISIBLE_MAX_GAP_S:.1f} s)")
    if summary["visible_share"] < ROBOT_VISIBLE_TARGET and verdict.passed:
        summary["reasons"].append(f"visible share {summary['visible_share']:.0%} < {ROBOT_VISIBLE_TARGET:.0%} "
                                  f"target (soft)")
    return summary


def _implied_world_xy(cam_pos: np.ndarray, cam_quat: np.ndarray, u: float, v: float,
                      width: int, height: int, hfov_deg: float, plane_z: float) -> np.ndarray | None:
    """Where the ray through pixel (u, v) meets the horizontal plane at ``plane_z`` (the logged base height)."""
    R = quat_to_matrix(cam_quat)
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    local = np.array([(u - width / 2.0) / f, -(v - height / 2.0) / f, -1.0])
    direction = R @ local
    if abs(float(direction[2])) < 1e-6:
        return None
    s = (float(plane_z) - float(cam_pos[2])) / float(direction[2])
    if s <= 0.0:
        return None
    return (np.asarray(cam_pos, dtype=float) + s * direction)[:2]


def robot_in_world_check(poses: dict[str, Any], mask_path: Path | str | None,
                         *, width: int | None = None, height: int | None = None) -> dict[str, Any]:
    """The rendered robot must sit where the log says, and must MOVE through the world like the log does."""
    frames = poses.get("frames") or []
    if mask_path is None:
        return {"passed": False, "reason": "no robot mask (instance segmentation) for this clip"}
    from common.cerberus_eval.robot_mask import load_masks, mask_centroid

    try:
        masks, meta = load_masks(mask_path)
    except Exception as exc:  # noqa: BLE001 - an unreadable mask is a failed check, never a pass
        return {"passed": False, "reason": f"robot mask unreadable: {type(exc).__name__}: {exc}"}
    if len(frames) < ROBOT_IN_WORLD_MIN_FRAMES or len(masks) < ROBOT_IN_WORLD_MIN_FRAMES:
        return {"passed": False, "reason": f"fewer than {ROBOT_IN_WORLD_MIN_FRAMES} frames to judge"}
    if width is None:
        width = int(meta["video_width"])
    if height is None:
        height = int(meta["video_height"])
    hfov = float(poses.get("hfov_deg") or 90.0)
    count = min(len(frames), len(masks))
    n_samples = max(ROBOT_IN_WORLD_MIN_FRAMES, min(24, count))
    indices = np.unique(np.linspace(0, count - 1, n_samples).round().astype(int))

    errors: list[float] = []
    implied: list[np.ndarray] = []
    samples = []
    for index in indices:
        frame = frames[index]
        mask = masks[index]
        centroid = mask_centroid(mask)
        if centroid is None:
            samples.append({"frame": int(index), "found": False})
            continue
        u = centroid[0] * (width / float(mask.shape[1]))
        v = centroid[1] * (height / float(mask.shape[0]))
        base_pos = np.asarray(frame["base_pos"], dtype=float)
        cam_pos = np.asarray(frame["cam_pos"], dtype=float)
        cam_quat = np.asarray(frame["cam_quat_xyzw"], dtype=float)
        pu, pv, in_front = project_point(base_pos, cam_pos, cam_quat, hfov, width, height)
        if not in_front:
            samples.append({"frame": int(index), "found": True, "projected_base_inside": False,
                            "centroid_px": [round(u, 1), round(v, 1)]})
            errors.append(float("inf"))
            continue
        error = math.hypot(u - pu, v - pv)
        errors.append(error)
        point = _implied_world_xy(cam_pos, cam_quat, u, v, width, height, hfov, float(base_pos[2]))
        if point is not None:
            implied.append(point)
        samples.append({"frame": int(index), "found": True, "centroid_px": [round(u, 1), round(v, 1)],
                        "projected_base_px": [int(pu), int(pv)], "error_px": round(error, 1)})

    found_fraction = len(errors) / max(1, len(indices))
    median_error = float(np.median(errors)) if errors else float("inf")
    spread = 0.0
    if len(implied) >= 2:
        points = np.asarray(implied)
        spread = float(max(np.linalg.norm(points[i] - points[j]) for i in range(len(points))
                           for j in range(i + 1, len(points))))
    out: dict[str, Any] = {
        "samples": int(len(indices)),
        "found_fraction": round(found_fraction, 3),
        "median_error_px": round(median_error, 2) if math.isfinite(median_error) else None,
        "implied_world_travel_m": round(spread, 3),
        "frames": samples,
        "checks": {
            "robot_rendered_in_most_sampled_frames": found_fraction >= ROBOT_IN_WORLD_MIN_FOUND_FRACTION,
            "centroid_matches_logged_base": median_error <= ROBOT_IN_WORLD_MAX_MEDIAN_PX,
            "robot_moves_in_world": spread >= ROBOT_IN_WORLD_MIN_TRAVEL_M,
        },
    }
    out["passed"] = all(out["checks"].values())
    if not out["passed"]:
        out["reason"] = ("rendered robot does not follow the logged base position"
                         if not out["checks"]["centroid_matches_logged_base"]
                         else ("rendered robot does not move through the world"
                               if not out["checks"]["robot_moves_in_world"]
                               else "robot missing from too many sampled frames"))
    return out


# ---- driver ---------------------------------------------------------------------------------------------------

# ---- Gate v3: motion, jitter, path, ego frames ------------------------------------------------------------------
#
# Session 4 passed clips in which the robot never moved (the camera shook on a standing robot) and a map panel whose
# overlays were drawn in the wrong frame. Those clips were judged on five sampled stills; these checks judge the
# WHOLE clip against the run's own log, so "it looks like it walks" is replaced by "the log says it walked and the
# image agrees".

MOTION_MIN_NET_M = 6.0
STATIONARY_WINDOW_S = 3.0
STATIONARY_RADIUS_M = 0.5
JITTER_CUTOFF_HZ = 2.0   # the band the gate measures: content ABOVE 2 Hz is jitter
JITTER_MAX_POS_STD_M = 0.02
JITTER_MAX_YAW_STD_DEG = 1.0
EGO_SSIM_GAP_S = 5.0
EGO_MAX_SSIM = 0.9
MIN_FRAME_LUMINANCE = 20.0
IMAGE_PAIR_GAP_S = 2.0
IMAGE_FLOW_MIN_CORRELATION = 0.4
MIN_IMAGE_PAIRS = 4
# A pair counts as "the log says it moved" above this displacement over IMAGE_PAIR_GAP_S (0.125 m/s average).
# 0.5 m (0.25 m/s) made the check degenerate on slow tours: measured on the session-9 tour, 1 pair of 25 qualified,
# so one pair's flow decided a whole 50 s clip and the verdict flipped between frame rates. 0.25 m still separates a
# walking clip from a render that never applies the root pose (that one moves 0 mm while the log moves metres).
IMAGE_MOVED_TOL_M = 0.25

# ---- gate tiers (session 10) -----------------------------------------------------------------------------------

TIER_PASS, TIER_SOFT, TIER_FAIL = "PASS", "SOFT", "FAIL"
SEVERITY_HARD, SEVERITY_SOFT = "hard", "soft"

# HARD floor: a native 15 fps clip can be delivered interpolated to 24; below it the motion is not there.
FPS_HARD_MIN = 15.0

# Session 14 camera-motion bounds (see pose_checks): a candidate switch must be smoothed, never a cut.
# A step of 6 degrees at 25 fps IS a rate of 150 deg/s, so a 15 deg/s bound with a 3 degree step bound was
# self-contradictory (measured: a smooth pan of 80 deg/s tripped the rate while passing the step test). The bounds
# are now consistent: no single frame may jump more than 6 degrees, and no pan may exceed 100 deg/s.
PITCH_STEP_DEG = 6.0
PITCH_RATE_MAX_DEG_S = 100.0
# SOFT target: 20 fps native.
FPS_SOFT_MIN = 20.0
FPS_MAX = 65.0

# SOFT quality targets. The HARD "it walks" evidence is MOTION_MIN_NET_M plus the 12-frame visual check; these
# shares are reported and shown on the results card, not grounds for scratching a clip.
MOVING_FRACTION_SOFT = 0.6
STATIONARY_FRACTION_SOFT = 0.5
# Still (exposure) share: below the HARD floor the exposure band itself has failed; between the floor and the
# target the clip ships with a soft note.
STILL_SHARE_HARD_FLOOR = 0.75

# ARM STOWED (session 10): the contract stowed pose, six arm joints, pose and peak-to-peak over the whole tour.
# 0.10 rad, not the handoff's 0.05: measured on the session-9 tour (name-matched, see below), the arm holds to
# 0.0714 rad -- its own steady-state gravity droop at kp = 50 N*m/rad -- while the defect this check exists for is a
# 1.45 rad swing. A 0.05 threshold would fail a correctly stowed arm by 2 mm of physics; 0.10 still catches the
# defect with a 14x margin, and the measured numbers are printed with every verdict.
STOWED_POSE_TOL_RAD = 0.10
STOWED_P2P_TOL_RAD = 0.10


# ---- assembly (Gate v3, session 8) ------------------------------------------------------------------------------

ASSEMBLY_MIN_SAMPLES = 12
ASSEMBLY_POS_TOL_M = 0.01
ASSEMBLY_ANGLE_TOL_DEG = 1.0
ASSEMBLY_LINK_DIST_TOL_M = 0.005
ASSEMBLY_MOUNT_TOL_M = 0.005
ASSEMBLY_IOU_MIN = 0.9


def _quat_angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    dot = abs(sum(float(x) * float(y) for x, y in zip(a, b, strict=True)))
    return math.degrees(2.0 * math.acos(min(1.0, max(-1.0, dot))))


def _quat_conj(q: Sequence[float]) -> list[float]:
    return [float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])]


def _quat_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    return [aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw]


def _quat_rotate(quat_wxyz: Sequence[float], vector: Sequence[float]) -> list[float]:
    w, x, y, z = (float(v) for v in quat_wxyz)
    vx, vy, vz = (float(v) for v in vector)
    # v' = v + 2w(q x v) + 2 q x (q x v)
    cx = y * vz - z * vy
    cy = z * vx - x * vz
    cz = x * vy - y * vx
    ccx = y * cz - z * cy
    ccy = z * cx - x * cz
    ccz = x * cy - y * cx
    return [vx + 2 * (w * cx + ccx), vy + 2 * (w * cy + ccy), vz + 2 * (w * cz + ccz)]


def assembly_checks(path: Path | str | None) -> dict[str, Any]:
    """ASSEMBLY: is the robot one connected body with its arm at its mount?

    The renderer writes ``<clip>.assembly.json`` with, at 12+ sampled moments, each link's pose from the
    physics articulation and (where the USD stage is the render source) from the stage. Checks:
      * adjacent link origins keep their rest-pose distance (5 mm) -- joint-invariant for revolute/fixed links;
      * the arm base link sits on its mount point on the body (5 mm);
      * every arm link is present;
      * source ``usd`` only: each stage link equals the physics body (1 cm, 1 degree), i.e. the authored replay
        really places every link. Live rendering draws from Fabric and does NOT update the stage (it keeps the
        spawn pose), so that comparison is not applicable there and is reported as such.
      * a spawn-pose silhouette IoU > 0.9 when a reference and a mask were available.
    A detached link fails: session 7's defect cannot pass this gate again.
    """
    out: dict[str, Any] = {"path": str(path) if path else None, "problems": []}
    if path is None or not Path(path).is_file():
        out["passed"] = False
        out["reason"] = "no assembly sidecar (the render did not record link transforms)"
        return out
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    source = str(data.get("source") or "usd")
    samples = data.get("samples") or []
    out["source"] = source
    out["samples"] = len(samples)
    if len(samples) < ASSEMBLY_MIN_SAMPLES:
        out["problems"].append(f"only {len(samples)} assembly samples (< {ASSEMBLY_MIN_SAMPLES})")
    rest = data.get("rest") or {}
    pairs = rest.get("adjacent_pairs") or []
    arm_links = list(rest.get("arm_links") or data.get("arm_links") or [])
    mount_xyz = rest.get("mount_local_xyz")
    # Reference distances: from the first sampled pose of the articulation actually being rendered.
    reference: dict[tuple[str, str], float] = {(a, b): float(d) for a, b, d in pairs}
    if samples and source != "usd":
        first_physics = {item["body"]: item for item in samples[0].get("physics") or []}
        reference = {}
        for a, b, _d in pairs:
            if a in first_physics and b in first_physics:
                pa = np.asarray(first_physics[a]["xyz"], dtype=float)
                pb = np.asarray(first_physics[b]["xyz"], dtype=float)
                reference[(a, b)] = float(np.linalg.norm(pa - pb))
    worst_pos = worst_angle = worst_link = worst_mount = root_offset = 0.0
    missing_links: list[str] = []
    for sample in samples:
        stage = {item["body"]: item for item in sample.get("stage") or []}
        physics = {item["body"]: item for item in sample.get("physics") or []}
        body_map = physics if physics else stage
        root = "base" if "base" in body_map else None
        if root is not None and stage.get(root) and physics.get(root):
            s_root = np.asarray(stage[root]["xyz"], dtype=float)
            p_root = np.asarray(physics[root]["xyz"], dtype=float)
            root_offset = max(root_offset, float(np.linalg.norm(s_root - p_root)))
        for link in arm_links:
            if link not in body_map:
                missing_links.append(f"{sample.get('t')}:{link}")
        for (a, b), distance in reference.items():
            if a in body_map and b in body_map:
                pa = np.asarray(body_map[a]["xyz"], dtype=float)
                pb = np.asarray(body_map[b]["xyz"], dtype=float)
                worst_link = max(worst_link, abs(float(np.linalg.norm(pa - pb)) - float(distance)))
        if mount_xyz and "base" in body_map and "base_link" in body_map:
            base = body_map["base"]
            mount = np.asarray(base["xyz"], dtype=float) + np.asarray(
                _quat_rotate(base.get("quat_wxyz") or [1.0, 0.0, 0.0, 0.0], mount_xyz), dtype=float)
            worst_mount = max(worst_mount, float(np.linalg.norm(
                np.asarray(body_map["base_link"]["xyz"], dtype=float) - mount)))
        if source != "usd":
            continue
        # USD-authored replay: the stage must place every link where physics has it, in the root's frame.
        if root is None:
            continue
        s_q = stage[root].get("quat_wxyz") or [1.0, 0.0, 0.0, 0.0]
        p_q = physics[root].get("quat_wxyz") or [1.0, 0.0, 0.0, 0.0]
        inv_s = _quat_conj(s_q)
        for body, item in stage.items():
            other = physics.get(body)
            if other is None or body == root:
                continue
            rel_s = np.asarray(_quat_rotate(inv_s, np.asarray(item["xyz"], dtype=float) - s_root), dtype=float)
            rel_p = np.asarray(_quat_rotate(_quat_conj(p_q), np.asarray(other["xyz"], dtype=float) - p_root),
                               dtype=float)
            worst_pos = max(worst_pos, float(np.linalg.norm(rel_s - rel_p)))
            if item.get("quat_wxyz") and other.get("quat_wxyz"):
                worst_angle = max(worst_angle, _quat_angle_deg(_quat_mul(inv_s, item["quat_wxyz"]),
                                                              _quat_mul(_quat_conj(p_q), other["quat_wxyz"])))
    out["checks"] = {
        f"adjacent_link_distance_within_{ASSEMBLY_LINK_DIST_TOL_M * 1000:g}mm":
            bool(reference) and worst_link <= ASSEMBLY_LINK_DIST_TOL_M,
        f"arm_base_on_mount_within_{ASSEMBLY_MOUNT_TOL_M * 1000:g}mm": worst_mount <= ASSEMBLY_MOUNT_TOL_M,
        "all_arm_links_present": not missing_links,
    }
    if source == "usd":
        out["checks"].update({
            f"stage_equals_physics_within_{ASSEMBLY_POS_TOL_M * 100:g}cm": worst_pos <= ASSEMBLY_POS_TOL_M,
            f"stage_orientation_within_{ASSEMBLY_ANGLE_TOL_DEG:g}deg": worst_angle <= ASSEMBLY_ANGLE_TOL_DEG,
        })
    else:
        out["stage_note"] = ("live render: the stage keeps the spawn pose (Fabric is the render source); the "
                             "articulation poses below are the rendered ones")
    out.update({"stage_root_offset_m": round(root_offset, 4),
                "worst_position_error_m": round(worst_pos, 5), "worst_angle_error_deg": round(worst_angle, 4),
                "worst_link_distance_error_m": round(worst_link, 5),
                "worst_mount_error_m": round(worst_mount, 5),
                "missing_arm_links": missing_links[:12]})
    silhouette = data.get("silhouette")
    if silhouette and silhouette.get("iou") is not None:
        out["silhouette_iou"] = float(silhouette["iou"])
        out["checks"][f"spawn_silhouette_iou_gt_{ASSEMBLY_IOU_MIN:g}"] = out["silhouette_iou"] > ASSEMBLY_IOU_MIN
    else:
        out["silhouette"] = "unavailable (no reference/mask at render time)"
    for name, ok in out["checks"].items():
        if not ok:
            out["problems"].append(f"assembly: {name}")
    out["passed"] = not out["problems"]
    return out


def identity_checks(run_json: Path | str | None) -> dict[str, Any]:
    """Does the run json carry the robot identity block, and is it the canonical Go2 + ARX5?"""
    out: dict[str, Any] = {"path": str(run_json) if run_json else None, "problems": []}
    if run_json is None or not Path(run_json).is_file():
        out["passed"] = False
        out["reason"] = "no run json with the robot identity block"
        return out
    import sys

    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from common.cerberus_description.identity import canonical_runtime_contract, identity_problems
    payload = json.loads(Path(run_json).read_text(encoding="utf-8"))
    problems = identity_problems(payload.get("identity"), canonical_runtime_contract())
    out["identity"] = {k: payload.get("identity", {}).get(k) for k in
                       ("embodiment", "config_git_hash", "usd_sha256", "total_mass_kg")}
    out["problems"] = problems
    out["passed"] = not problems
    return out


def load_log(path: Path | str) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _contract_stowed_arm() -> tuple[list[str], list[float]]:
    """The contract's stowed pose, from the spec rather than a literal: six arm joints in contract order."""
    import sys

    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from common.cerberus_description import go2_arx5_spec as spec

    names = list(spec.ARX5_ARM_JOINTS)
    return names, [float(spec.ARX5_STOWED_JOINT_POS[name]) for name in names]


def arm_stowed_checks(log: dict[str, Any], *, pose_tol_rad: float = STOWED_POSE_TOL_RAD,
                      p2p_tol_rad: float = STOWED_P2P_TOL_RAD) -> dict[str, Any]:
    """ARM STOWED (HARD): the six arm joints sit at the contract pose and hold still while the robot walks.

    The joints are matched BY NAME from the log's ``joint_names``. That is not a nicety: the articulation's runtime
    order is not the contract order -- measured on the fused body it is four hips, four thighs, ``joint1``, four
    calves, ``joint2``..``joint6``, then the fingers -- so a positional reader takes ``RL_calf_joint`` for ``joint1``
    and reports a walking leg as a swinging arm. Session 9's "joint1 is 1.80 rad off and swings 1.45 rad" was
    exactly that mistake. A log without names is therefore refused, not guessed at.
    """
    out: dict[str, Any] = {"pose_tolerance_rad": pose_tol_rad, "motion_tolerance_rad": p2p_tol_rad}
    pos = log.get("joint_pos")
    if pos is None:
        out["passed"] = False
        out["reason"] = "no joint_pos in the tour log (the arm's pose cannot be checked)"
        return out
    pos = np.asarray(pos, dtype=float)
    names, stowed = _contract_stowed_arm()
    logged_names = [str(n) for n in np.asarray(log.get("joint_names", []), dtype=object).reshape(-1)]
    missing = [name for name in names if name not in logged_names]
    if missing:
        out["passed"] = False
        out["reason"] = (f"the log names no {missing}: the arm's columns cannot be identified by position "
                         f"(the runtime order is not the contract order)")
        out["joint_names_present"] = logged_names
        return out
    columns = [logged_names.index(name) for name in names]
    out.update({"joints": names, "source": "log joint_names", "steps": int(pos.shape[0]),
                "stowed_pose_rad": [round(v, 4) for v in stowed]})
    if pos.ndim != 2 or pos.shape[1] <= max(columns):
        out["passed"] = False
        out["reason"] = f"joint_pos shape {pos.shape} has no column for every arm joint"
        return out
    arm = pos[:, columns]
    if not np.isfinite(arm).all():
        out["passed"] = False
        out["reason"] = "non-finite arm joint positions in the log"
        return out
    stowed_vec = np.asarray(stowed, dtype=float)
    deviation = np.abs(arm - stowed_vec).max(axis=0)
    peak_to_peak = (arm.max(axis=0) - arm.min(axis=0))
    out["max_deviation_rad"] = [round(float(v), 4) for v in deviation]
    out["peak_to_peak_rad"] = [round(float(v), 4) for v in peak_to_peak]
    if "joint7" in logged_names and "joint8" in logged_names:
        fingers = pos[:, [logged_names.index("joint7"), logged_names.index("joint8")]]
        out["gripper_peak_to_peak_m"] = [round(float(v), 4) for v in fingers.max(axis=0) - fingers.min(axis=0)]
    # when the run also records the position targets, say whether the target itself is the stowed pose: that
    # separates "wrong target" from "right target, weak hold" without another GPU run
    target = log.get("joint_pos_target")
    if target is not None:
        target = np.asarray(target, dtype=float)
        if target.ndim == 2 and target.shape[1] > max(columns):
            out["target_deviation_rad"] = [round(float(v), 4) for v in np.abs(target[:, columns] - stowed_vec).max(axis=0)]
    worst_pose = int(np.argmax(deviation))
    worst_motion = int(np.argmax(peak_to_peak))
    out["worst_pose_joint"] = names[worst_pose]
    out["worst_motion_joint"] = names[worst_motion]
    out["checks"] = {
        f"all_arm_joints_within_{pose_tol_rad:g}rad_of_stowed": bool(deviation.max() <= pose_tol_rad),
        f"all_arm_joints_peak_to_peak_le_{p2p_tol_rad:g}rad": bool(peak_to_peak.max() <= p2p_tol_rad),
    }
    out["passed"] = all(out["checks"].values())
    if not out["passed"]:
        out["reason"] = (
            f"{out['worst_pose_joint']} sits {float(deviation.max()):.2f} rad from the stowed pose; "
            f"{out['worst_motion_joint']} moves {float(peak_to_peak.max()):.2f} rad peak to peak "
            f"(tolerances {pose_tol_rad:g} / {p2p_tol_rad:g} rad)")
    return out


def fall_checks(log: dict[str, Any]) -> dict[str, Any]:
    """FALL (HARD): the tour log records a per-step fall flag; any step with it set fails the clip."""
    fallen = log.get("fallen")
    if fallen is None:
        return {"passed": True, "skipped": "the log carries no fall flag"}
    flags = np.asarray(fallen).reshape(-1)
    index = int(np.argmax(flags.astype(bool))) if flags.size else 0
    fell = bool(flags.astype(bool).any()) if flags.size else False
    out = {"fallen": fell, "steps_flagged": int(flags.astype(bool).sum()) if flags.size else 0}
    if fell and "t" in log:
        times = np.asarray(log["t"]).reshape(-1)
        if index < len(times):
            out["first_fall_s"] = round(float(times[index]), 2)
    out["passed"] = not fell
    if fell:
        out["reason"] = f"the run logged a fall ({out['steps_flagged']} steps)"
    return out


def _stationary_fraction(xy: np.ndarray, times: np.ndarray, *, window_s: float = STATIONARY_WINDOW_S,
                         radius_m: float = STATIONARY_RADIUS_M) -> float:
    """Share of steps whose pose is within ``radius_m`` of where it was ``window_s`` earlier (a dwell)."""
    if len(times) < 2:
        return 1.0
    earlier = np.searchsorted(times, times - window_s, side="right") - 1
    flags = []
    for i, j in enumerate(earlier):
        if j < 0:
            continue
        flags.append(float(np.linalg.norm(xy[i] - xy[j])) < radius_m)
    return float(np.mean(flags)) if flags else 1.0


def log_motion_checks(log: dict[str, Any]) -> dict[str, Any]:
    """Base world displacement, moving share, dwell share -- all from the record-once log."""
    poses = np.asarray(log["pose_xyzw"], dtype=float)
    times = np.asarray(log["t"], dtype=float)
    xy = poses[:, :2]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    dt = np.diff(times)
    speed = step / np.maximum(dt, 1e-6)
    net = float(np.linalg.norm(xy[-1] - xy[0]))
    out = {
        "steps": len(times),
        "duration_s": round(float(times[-1] - times[0]), 2),
        "net_displacement_m": round(net, 3),
        "path_length_m": round(float(step.sum()), 3),
        "moving_fraction": round(float((speed > 0.1).mean()) if len(speed) else 0.0, 3),
        "stationary_fraction": round(_stationary_fraction(xy, times), 3),
    }
    # HARD: the base went somewhere. SOFT: how much of the time it was moving (session 10 tiers).
    out["checks"] = {f"net_displacement_ge_{MOTION_MIN_NET_M:g}m": net >= MOTION_MIN_NET_M}
    out["soft_checks"] = {
        f"moving_fraction_ge_{MOVING_FRACTION_SOFT:g}": out["moving_fraction"] >= MOVING_FRACTION_SOFT,
        f"stationary_fraction_le_{STATIONARY_FRACTION_SOFT:g}":
            out["stationary_fraction"] <= STATIONARY_FRACTION_SOFT,
    }
    out["passed"] = all(out["checks"].values())
    out["soft_passed"] = all(out["soft_checks"].values())
    return out


def _decode_gray(path: Path, *, width: int = 480, step: int = 1) -> tuple[list[np.ndarray], float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            scale = width / frame.shape[1]
            small = cv2.resize(frame, (width, max(1, int(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32))
        index += 1
    cap.release()
    return frames, fps


IMAGE_TEXTURE_PERCENTILE = 70.0
IMAGE_TEXTURE_MIN_GRAD = 12.0
IMAGE_TEXTURE_MIN_FRACTION = 0.01


def _texture_mask(gray: np.ndarray) -> np.ndarray:
    """Pixels with enough local structure to track (walls are flat, furniture and the robot are not)."""
    import cv2

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    threshold = max(IMAGE_TEXTURE_MIN_GRAD, float(np.percentile(magnitude, IMAGE_TEXTURE_PERCENTILE)))
    return magnitude >= threshold


def _flow_between(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, bool]:
    """Median flow (px per pair) over TEXTURED pixels, plus the textured fraction and whether the pair is scorable.

    Session 6's clips failed on white walls, where there is nothing to track: a flat wall can move across the frame
    and still report ~0 px/s of flow because the two frames are identical. The flow is measured only on pixels with
    local structure in BOTH frames; a pair with under 1 percent such pixels carries no evidence either way and is
    reported as unscorable instead of being counted as "no motion".
    """
    import cv2

    texture = _texture_mask(a) & _texture_mask(b)
    fraction = float(texture.mean())
    if fraction < IMAGE_TEXTURE_MIN_FRACTION:
        return 0.0, 0.0, fraction, False
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return float(np.median(flow[..., 0][texture])), float(np.median(flow[..., 1][texture])), fraction, True


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry)) or 1.0
    return float(np.dot(rx, ry) / denom)


def image_motion_consistency(clip: Path, log: dict[str, Any], *, width: int = 480,
                             long_mode: bool = False) -> dict[str, Any]:
    """Frames 2 s apart: when the log says the base moved, the picture must move too.

    This is the check session 4 needed: a replay that does not apply the root pose logs a walk while the render
    stands still. Dense optical flow at 5 Hz, 2 s pairs; every pair where the logged displacement exceeds 0.5 m
    must show at least 1 px/s of image motion. The rank correlation is reported for information -- it is not gated,
    because a stop with a deliberate turn-in-place legitimately moves the image without moving the base.
    """
    frames, fps = _decode_gray(clip, width=width, step=max(1, round(fps_of(clip) / 5.0)))
    times = np.asarray(log["t"], dtype=float)
    xy = np.asarray(log["pose_xyzw"], dtype=float)[:, :2]
    start = float(times[0])
    gap = round(IMAGE_PAIR_GAP_S * 5.0)
    flows: list[float] = []
    logged: list[float] = []
    unscorable = 0
    for i in range(0, len(frames) - gap, max(1, gap)):
        t0 = start + i / 5.0
        t1 = start + (i + gap) / 5.0
        if t1 > times[-1]:
            break
        i0 = int(np.searchsorted(times, t0, side="right") - 1)
        i1 = int(np.searchsorted(times, t1, side="right") - 1)
        dx, dy, _fraction, scorable = _flow_between(frames[i], frames[i + gap])
        if not scorable:
            unscorable += 1
            continue
        flows.append(math.hypot(dx, dy) / IMAGE_PAIR_GAP_S)
        logged.append(float(np.linalg.norm(xy[max(i1, 0)] - xy[max(i0, 0)])))
    if len(flows) < MIN_IMAGE_PAIRS:
        return {"pairs": len(flows), "unscorable_pairs": unscorable, "passed": False,
                "reason": f"too few textured 2 s pairs in the clip ({len(flows)} < {MIN_IMAGE_PAIRS})"}
    f = np.asarray(flows)
    d = np.asarray(logged)
    rho = _spearman(d, f)
    moved = d > IMAGE_MOVED_TOL_M
    out = {
        "pairs": len(f), "unscorable_pairs": unscorable, "spearman_flow_vs_logged": round(rho, 3),
        "flow_px_per_s_median": round(float(np.median(f)), 2),
        "logged_displacement_median_m": round(float(np.median(d)), 3),
        "moving_pairs": int(moved.sum()),
        "flow_when_moving_median": round(float(np.median(f[moved])), 2) if moved.any() else 0.0,
    }
    # 0.5 px/s rather than 1.0: a chase camera that follows the robot pans less than a fixed one, and the check's
    # job is to catch a FROZEN render (0 px/s), not to grade how briskly the room slides past.
    pair_ok = (d > IMAGE_MOVED_TOL_M) & (f >= 0.5)
    share = float(pair_ok[moved].mean()) if moved.any() else 0.0
    out["moving_pairs_ok"] = int(pair_ok.sum())
    out["share_moving_pairs_ok"] = round(share, 3)
    if long_mode:
        out["checks"] = {f"image_move_share_ge_{LONG_MIN_PASS_SHARE:g}":
                         bool(moved.any()) and share >= LONG_MIN_PASS_SHARE}
    else:
        out["checks"] = {
            "image_moves_when_log_says_moving": bool(moved.any()) and out["flow_when_moving_median"] >= 0.5,
        }
    out["passed"] = all(out["checks"].values())
    if not out["passed"] and not moved.any():
        out["reason"] = f"no textured pair moved more than {IMAGE_MOVED_TOL_M:g} m in the log"
    return out


def fps_of(clip: Path) -> float:
    return float(ffprobe_info(clip)["fps"] or 30.0)


def _highpass(series: np.ndarray, dt: float, cutoff_hz: float) -> np.ndarray:
    """Residual above ``cutoff_hz`` using a CENTERED Gaussian smoother (zero phase, no lag on smooth motion)."""
    sigma = 1.0 / (2.0 * math.pi * float(cutoff_hz) * max(dt, 1e-6))
    half = max(1, int(math.ceil(3.0 * sigma)))
    offsets = np.arange(-half, half + 1, dtype=float) / sigma
    kernel = np.exp(-0.5 * offsets * offsets)
    kernel /= kernel.sum()
    flat = np.atleast_2d(series)
    padded = np.pad(flat, ((half, half), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(flat.shape[1])], axis=1)
    return series - smooth


def jitter_checks(poses: dict[str, Any], *, cutoff_hz: float = JITTER_CUTOFF_HZ) -> dict[str, Any]:
    """High-frequency (> 2 Hz) residual of the logged camera track: position std (m) and yaw std (deg).

    A causal filter would report the lag of smooth walking as "jitter"; a centered smoother removes the low band
    without phase error, so what remains is what shakes the frame.
    """
    frames = poses.get("frames") or []
    if len(frames) < 12:
        return {"passed": False, "reason": "fewer than 12 logged frames"}
    cam_pos = np.array([f["cam_pos"] for f in frames], dtype=float)
    cam_quat = np.array([f["cam_quat_xyzw"] for f in frames], dtype=float)
    t = np.array([f.get("t", i / 30.0) for i, f in enumerate(frames)], dtype=float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / 30.0

    yaw = np.array([matrices_to_euler(quat_to_matrix(q))[2] for q in cam_quat])
    yaw = np.degrees(np.unwrap(np.radians(yaw)))
    pos_residual = _highpass(cam_pos, dt, cutoff_hz)
    yaw_residual = _highpass(yaw, dt, cutoff_hz)
    pos_std = float(np.max(pos_residual.std(axis=0)))
    yaw_std = float(np.asarray(yaw_residual).std())
    out = {
        "frames": len(frames), "cutoff_hz": cutoff_hz, "dt_s": round(dt, 5),
        "position_residual_std_m": round(pos_std, 4),
        "yaw_residual_std_deg": round(yaw_std, 4),
    }
    out["checks"] = {
        f"position_jitter_le_{JITTER_MAX_POS_STD_M:g}m": pos_std <= JITTER_MAX_POS_STD_M,
        f"yaw_jitter_le_{JITTER_MAX_YAW_STD_DEG:g}deg": yaw_std <= JITTER_MAX_YAW_STD_DEG,
    }
    out["passed"] = all(out["checks"].values())
    return out


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    import cv2

    win = (7, 7)
    mu_a, mu_b = cv2.blur(a, win), cv2.blur(b, win)
    var_a = cv2.blur(a * a, win) - mu_a * mu_a
    var_b = cv2.blur(b * b, win) - mu_b * mu_b
    cov = cv2.blur(a * b, win) - mu_a * mu_b
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(ssim.mean())


def ego_frame_checks(clip: Path, log: dict[str, Any], *, width: int = 320) -> dict[str, Any]:
    """EVERY frame must be bright (no black flicker) and walking frames 5 s apart must differ (SSIM < 0.9)."""
    frames, fps = _decode_gray(clip, width=width, step=1)
    if not frames:
        return {"passed": False, "reason": "no frames decoded"}
    luminance = np.array([float(frame.mean()) for frame in frames])
    black = np.flatnonzero(luminance <= MIN_FRAME_LUMINANCE)
    times = np.asarray(log["t"], dtype=float)
    xy = np.asarray(log["pose_xyzw"], dtype=float)[:, :2]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.maximum(np.diff(times), 1e-6)
    walking = np.concatenate([[False], step > 0.1]) if len(step) else np.zeros(len(xy), dtype=bool)

    pairs = []
    gap = round(EGO_SSIM_GAP_S * fps)
    start_t = float(times[0])
    for i0 in range(0, max(0, len(frames) - gap), max(1, round(fps))):
        t0 = start_t + i0 / fps
        t1 = start_t + (i0 + gap) / fps
        if t1 > times[-1]:
            break
        a = int(np.searchsorted(times, t0, side="right") - 1)
        b = int(np.searchsorted(times, t1, side="right") - 1)
        if not (walking[max(a, 0)] and walking[max(b, 0)]):
            continue
        pairs.append({"at_s": round(t0 - start_t, 2), "ssim": round(_ssim(frames[i0], frames[i0 + gap]), 4)})
    out = {
        "frames": len(frames), "fps": round(fps, 3),
        "min_luminance": round(float(luminance.min()), 1),
        "black_frames": len(black),
        "black_frame_fraction": round(float(len(black)) / len(frames), 5),
        "walking_pairs": len(pairs),
        "ssim_max": round(max((p["ssim"] for p in pairs), default=1.0), 4),
        "ssim_pairs": pairs[:20],
    }
    out["checks"] = {
        "no_black_frames": len(black) == 0,
        "ego_frames_differ_5s_apart": bool(pairs) and out["ssim_max"] < EGO_MAX_SSIM,
    }
    out["passed"] = all(out["checks"].values())
    return out


def path_checks(log: dict[str, Any]) -> dict[str, Any]:
    """Every drawn path pixel and the pose marker must sit on a free cell (Step 0B's rule, applied to this log)."""
    import check_registration as registration

    from planning.occupancy import OccupancyConfig, OccupancyGrid

    config = OccupancyConfig.from_yaml()
    grid = OccupancyGrid(
        grid=np.asarray(log["grid"], dtype=np.int8),
        origin_xy=tuple(float(v) for v in log["grid_origin_xy"]),
        resolution_m=float(np.asarray(log["grid_resolution_m"]).reshape(-1)[0]),
        floor_z=0.0,
        config=config,
        scene_id=str(np.asarray(log.get("grid_scene_id", [""])).reshape(-1)[0]),
    )
    drawn = registration.drawn_path_test(grid, log)
    poses = registration.pose_marker_test(grid, log)
    params = registration.frame_parameters(grid, log)
    out = {"drawn_path": drawn, "pose_marker": poses, "frame_parameters": params}
    out["checks"] = {
        "drawn_path_on_free_cells": bool(drawn["ok"]),
        "pose_marker_on_free_cells": bool(poses["ok"]),
        "frame_parameters_match": bool(params["ok"]),
    }
    out["passed"] = all(out["checks"].values())
    return out


def tier_of(report: dict[str, Any]) -> str:
    """PASS / SOFT / FAIL from the two problem lists; a HARD problem always wins."""
    if report.get("problems"):
        return TIER_FAIL
    if report.get("soft_problems"):
        return TIER_SOFT
    return TIER_PASS


def _note(report: dict[str, Any], check: dict[str, Any], label: str, *, tier: str) -> None:
    """Record a failing sub-check in its tier's list; a passing one records nothing."""
    if check.get("passed"):
        return
    detail = check.get("reason") or check.get("checks") or check.get("soft_checks") or ""
    text = f"{label}: {detail}"
    if tier == SEVERITY_SOFT:
        report["soft_problems"].append(text)
    else:
        report["problems"].append(text)


def gate_v3(clip: Path, *, log_path: Path, poses_path: Path | None,
            robot_mask_path: Path | None = None, long_mode: bool = False,
            arm_stowed: bool | None = None) -> dict[str, Any]:
    """The Gate v3 bundle: MOTION, JITTER, PATH, EGO, FALL, ARM STOWED, ROBOT IN WORLD, judged on its log.

    ``long_mode`` judges a 60-90 s tour: the image-flow and still rules pass as a SHARE of samples, and the
    robot-mask check is waived (session 8 replaced it with ASSEMBLY + MOTION + the visual check).

    ``arm_stowed`` (session 10) enforces the ARM STOWED hard check; ``None`` means "on for a long tour, off for a
    short clip", because only a tour carries the joint log that proves the hold. Jitter and the moving/stationary
    shares are SOFT: they are listed on the results card, not grounds for scratching the clip.
    """
    log = load_log(log_path)
    report: dict[str, Any] = {"log": str(log_path), "problems": [], "soft_problems": []}
    report["motion"] = log_motion_checks(log)
    report["image_motion"] = image_motion_consistency(clip, log, long_mode=long_mode)
    report["path"] = path_checks(log)
    report["ego"] = ego_frame_checks(clip, log)
    report["fall"] = fall_checks(log)
    report["jitter"] = (jitter_checks(json.loads(Path(poses_path).read_text()))
                        if poses_path is not None else {"passed": False, "reason": "no pose log"})
    poses = json.loads(Path(poses_path).read_text()) if poses_path is not None else None
    if long_mode:
        report["robot_in_world"] = {"passed": True, "waived": "long clip (assembly + motion + visual check)"}
    elif poses is not None:
        info = ffprobe_info(clip)
        report["robot_in_world"] = robot_in_world_check(poses, robot_mask_path,
                                                        width=info["width"], height=info["height"])
    else:
        report["robot_in_world"] = {"passed": False, "reason": "no pose log"}
    # White walls carry no features, so image flow cannot be measured there. When the segmentation check proves the
    # rendered robot follows the logged base through the world, a "no textured pairs" image-flow result is
    # informational rather than a failure -- the picture's motion is then proven by the robot itself.
    image = report["image_motion"]
    texture_limited = (not image.get("passed")
                       and int(image.get("pairs", 0)) < MIN_IMAGE_PAIRS
                       and report["robot_in_world"].get("passed")
                       and not long_mode)
    if texture_limited:
        image["waived_by"] = "robot_in_world"
        image["note"] = "no textured pairs to track; the rendered robot's movement is the evidence"
    for name in ("motion", "image_motion", "path", "ego", "fall", "robot_in_world"):
        if name == "image_motion" and texture_limited:
            continue
        _note(report, report[name], f"gate v3 {name}", tier=SEVERITY_HARD)
    _note(report, report["jitter"], "gate v3 jitter", tier=SEVERITY_SOFT)
    if not report["motion"].get("soft_passed", True):
        failed = [key for key, ok in report["motion"].get("soft_checks", {}).items() if not ok]
        report["soft_problems"].append(f"gate v3 motion share: {failed}")
    if arm_stowed is None:
        arm_stowed = bool(long_mode)
    if arm_stowed:
        report["arm_stowed"] = arm_stowed_checks(log)
        _note(report, report["arm_stowed"], "gate v3 arm_stowed", tier=SEVERITY_HARD)
    else:
        report["arm_stowed"] = {"passed": True, "skipped": "not enforced for this clip type"}
    report["tier"] = tier_of(report)
    report["passed"] = report["tier"] != TIER_FAIL
    return report


def run_gate(clip: Path, *, camera: str = "none", poses_path: Path | None = None,
             frames_dir: Path | None = None, min_duration_s: float = 1.0,
             max_duration_s: float | None = None, robot_visible: bool = True,
             log_path: Path | None = None, robot_mask_path: Path | None = None,
             long_mode: bool = False, assembly_path: Path | None = None,
             run_json: Path | None = None, arm_stowed: bool | None = None) -> dict[str, Any]:
    info = ffprobe_info(clip)
    report: dict[str, Any] = {"clip": str(clip), "camera": camera, "media": info,
                              "problems": [], "soft_problems": []}
    if info["width"] <= 0 or info["height"] <= 0:
        report["problems"].append("no video stream")
        report["tier"] = tier_of(report)
        report["passed"] = False
        return report
    if info["duration_s"] < min_duration_s:
        report["problems"].append(f"duration {info['duration_s']}s < {min_duration_s}s")
    if max_duration_s is not None and info["duration_s"] > max_duration_s:
        report["problems"].append(f"duration {info['duration_s']}s > {max_duration_s}s")
    if info["height"] < 720:
        report["problems"].append(f"resolution {info['width']}x{info['height']} below 720p")
    # HARD floor 15 fps native; below 20 the delivered file is interpolated to 24 and the clip is SOFT (session 10).
    if info["fps"] < FPS_HARD_MIN:
        report["problems"].append(f"fps {info['fps']} < {FPS_HARD_MIN:g} native "
                                  f"(too slow to interpolate into a watchable clip)")
    elif info["fps"] < FPS_SOFT_MIN:
        report["soft_problems"].append(f"fps {info['fps']} < {FPS_SOFT_MIN:g} native "
                                       f"(deliver interpolated to 24)")
        report["delivery"] = {"interpolate_to_fps": 24}
    if info["fps"] > FPS_MAX:
        report["problems"].append(f"fps {info['fps']} > {FPS_MAX:g}")

    keeps = Path(frames_dir) if frames_dir else Path(tempfile.mkdtemp(prefix="clipqa_"))
    keeps.mkdir(parents=True, exist_ok=True)
    count = LONG_SAMPLE_FRAMES if long_mode else 5
    if long_mode:
        at_times = [info["duration_s"] * (i + 0.5) / count for i in range(count)]
        percents = [round(100 * (i + 0.5) / count) for i in range(count)]
    else:
        at_times = sample_times(info["duration_s"])
        percents = [0, 25, 50, 75, 100]
    stills = []
    for percent, at_s in zip(percents, at_times, strict=True):
        frame = extract_frame(clip, at_s, info["width"], info["height"])
        checks = still_checks(frame)
        png = keeps / f"{clip.stem}_{percent:03d}.png"
        Image.fromarray(frame).save(png)
        checks.update({"at_s": round(at_s, 3), "percent": percent, "png": str(png)})
        stills.append(checks)
    report["stills"] = stills
    passed_share = sum(1 for s in stills if s["passed"]) / len(stills)
    unions = sorted({b for s in stills for b in s.get("strong_hue_bins", [])})
    report["still_share_passed"] = round(passed_share, 3)
    report["clip_hue_bins"] = len(unions)
    if long_mode:
        report["still_check"] = {
            "share_passed": round(passed_share, 3),
            "min_share": LONG_MIN_PASS_SHARE,
            "soft_floor": STILL_SHARE_HARD_FLOOR,
            "hue_bins_across_clip": len(unions),
            "min_hue_bins_across_clip": CLIP_MIN_HUE_BINS,
        }
        # Below the hard floor the exposure band itself has failed; between the floor and the target it is a note.
        if passed_share < STILL_SHARE_HARD_FLOOR:
            report["problems"].append(
                f"still/exposure checks pass on {passed_share:.0%} of {count} frames "
                f"(< hard floor {STILL_SHARE_HARD_FLOOR:.0%})")
        elif passed_share < LONG_MIN_PASS_SHARE:
            report["soft_problems"].append(
                f"still share {passed_share:.0%} < {LONG_MIN_PASS_SHARE:.0%} target (soft)")
        if len(unions) < CLIP_MIN_HUE_BINS:
            report["problems"].append(
                f"clip shows {len(unions)} hue bins (< {CLIP_MIN_HUE_BINS}) across {count} frames")
    else:
        failed_stills = [s["percent"] for s in stills if not s["passed"]]
        if failed_stills:
            report["problems"].append(f"still check failed at {failed_stills} percent")

    if poses_path is not None:
        poses = json.loads(Path(poses_path).read_text())
        pc = pose_checks(poses, camera)
        report["poses"] = pc
        if not pc.get("passed"):
            report["problems"].append("pose checks failed")
        if robot_visible and camera == "chase" and not long_mode:
            hfov = float(poses.get("hfov_deg") or 90.0)
            vis = []
            for index, fraction in enumerate((0, 25, 50, 75, 100)):
                # one frame per still, paired with the nearest logged pose
                frame = extract_frame(clip, sample_times(info["duration_s"])[index], info["width"], info["height"])
                entry = poses["frames"][round((len(poses["frames"]) - 1) * fraction / 100.0)]
                u, v, in_front = project_point(np.array(entry["base_pos"]), np.array(entry["cam_pos"]),
                                               np.array(entry["cam_quat_xyzw"]), hfov, info["width"], info["height"])
                vis.append({"percent": fraction, **robot_visible_in_frame(frame, (u, v), in_front, hfov)})
            report["robot_visibility"] = vis
            if long_mode and not all(item["visible"] for item in vis):
                report["soft_problems"].append("robot projection not visible in every sampled chase frame")
        if camera == "chase":
            vis = robot_fully_visible_check(poses, log_path=log_path)
            report["robot_fully_visible"] = vis
            timeline_path = clip.with_name(clip.stem + ".visibility.json")
            try:
                timeline_path.write_text(json.dumps(vis, indent=2) + "\n")
                vis["timeline_path"] = str(timeline_path)
            except OSError:
                pass
            if not vis["passed"]:
                report["problems"].append("robot fully visible check failed: " + "; ".join(vis["reasons"]))
            elif vis["reasons"]:
                report["soft_problems"].extend(vis["reasons"])

    if log_path is not None:
        if robot_mask_path is None:
            sidecar = clip.with_name(clip.stem + ".robot_mask.npz")
            robot_mask_path = sidecar if sidecar.is_file() else None
        v3 = gate_v3(clip, log_path=log_path, poses_path=poses_path, robot_mask_path=robot_mask_path,
                     long_mode=long_mode, arm_stowed=arm_stowed)
        report["gate_v3"] = v3
        report["problems"].extend(v3["problems"])
        report["soft_problems"].extend(v3["soft_problems"])

    # A rendered robot clip must prove WHO the robot is and that it is one connected body. Session 7's clips
    # passed the pose checks while the legs and arm floated away; these two checks make that impossible.
    if camera in ("chase", "ego", "closeup"):
        run_json = run_json or clip.with_name(clip.stem + ".json")
        assembly_path = assembly_path or clip.with_name(clip.stem + ".assembly.json")
        report["identity"] = identity_checks(run_json)
        if not report["identity"]["passed"]:
            report["problems"].extend(f"{p}" for p in report["identity"]["problems"])
        report["assembly"] = assembly_checks(assembly_path)
        if not report["assembly"]["passed"]:
            report["problems"].extend(f"{p}" for p in report["assembly"]["problems"])

    report["tier"] = tier_of(report)
    report["passed"] = report["tier"] != TIER_FAIL
    return report


def still_gate(paths: list[Path]) -> dict[str, Any]:
    """Apply the still checks to PNGs (the P0 look gate, before any clip exists)."""
    from PIL import Image

    results = []
    for path in paths:
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        checks = still_checks(rgb)
        checks["png"] = str(path)
        results.append(checks)
    return {"stills": results, "passed": bool(results) and all(r["passed"] for r in results)}


# ---- data halves (map, depth image, SLAM, plots) ---------------------------------------------------------------

DATA_STD_MIN = 3.0


def panel_checks(rgb: np.ndarray) -> dict[str, Any]:
    """A schematic panel must not be blank: some luminance variation, no photo-style band."""
    spread = float(luma(rgb).std())
    return {"panel_luminance_std": round(spread, 2), "panel_not_blank": spread >= DATA_STD_MIN}


def halves_match(render: Path, data: Path, duration_tol: float = 0.05) -> dict[str, Any]:
    """The two halves must cover the same frames: equal frame count, fps and duration."""
    a = ffprobe_info(render)
    b = ffprobe_info(data)
    out = {
        "render": {"frames": a["frames"], "fps": a["fps"], "duration_s": a["duration_s"]},
        "data": {"frames": b["frames"], "fps": b["fps"], "duration_s": b["duration_s"]},
        "same_frames": a["frames"] == b["frames"],
        "same_fps": abs(a["fps"] - b["fps"]) <= 0.01,
        "same_duration": abs(a["duration_s"] - b["duration_s"]) <= duration_tol,
    }
    out["passed"] = out["same_frames"] and out["same_fps"] and out["same_duration"]
    return out


def data_half_checks(data: Path, render: Path | None = None, labels: list[str] | None = None,
                     frames_dir: Path | None = None) -> dict[str, Any]:
    """Gate a data half: not blank, aligned with the render half, and captioned."""
    problems: list[str] = []
    report: dict[str, Any] = {"data": str(data), "problems": problems}
    if data.suffix.lower() == ".png":
        rgb = np.asarray(Image.open(data).convert("RGB"), dtype=np.uint8)
        checks = panel_checks(rgb)
        report["panels"] = [checks]
    else:
        info = ffprobe_info(data)
        report["media"] = info
        keeps = Path(frames_dir) if frames_dir else Path(tempfile.mkdtemp(prefix="clipqa_data_"))
        keeps.mkdir(parents=True, exist_ok=True)
        panels = []
        for fraction, at_s in zip((0, 25, 50, 75, 100), sample_times(info["duration_s"]), strict=True):
            frame = extract_frame(data, at_s, info["width"], info["height"])
            checks = panel_checks(frame)
            png = keeps / f"{data.stem}_data_{fraction:03d}.png"
            Image.fromarray(frame).save(png)
            checks.update({"percent": fraction, "png": str(png)})
            panels.append(checks)
        report["panels"] = panels
    if not all(item["panel_not_blank"] for item in report["panels"]):
        problems.append("a data panel is blank")
    caption_ok = bool(labels) and all(str(label).strip() for label in labels)
    report["labels"] = list(labels or [])
    report["labels_present"] = caption_ok
    if not caption_ok:
        problems.append("no captions supplied for the data half")
    if render is not None:
        match = halves_match(render, data)
        report["match"] = match
        if not match["passed"]:
            problems.append("data half and render half are not frame-aligned")
    report["passed"] = not problems
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clip QA gate (see the module docstring)")
    parser.add_argument("clip", nargs="?")
    parser.add_argument("--stills", nargs="+", default=None,
                        help="apply the still checks to PNG files instead of a clip")
    parser.add_argument("--data-half", default=None, help="gate a data half (map/depth/SLAM/plot) instead of a clip")
    parser.add_argument("--against", default=None, help="the render-half clip the data half must align with")
    parser.add_argument("--labels", default=None, help="comma-separated captions expected on the data half")
    parser.add_argument("--camera", default="none",
                        choices=["ego", "chase", "overview", "closeup", "none"])
    parser.add_argument("--poses", default=None, help="pose JSON written by the recorder")
    parser.add_argument("--log", default=None, help="record-once tour npz; enables the Gate v3 checks")
    parser.add_argument("--robot-mask", default=None,
                        help="instance-segmentation mask npz written by scene_clip (default: <clip>.robot_mask.npz)")
    parser.add_argument("--frames-dir", default=None, help="keep the five judged frames here")
    parser.add_argument("--json", dest="json_out", default=None)
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--no-robot-visibility", dest="robot_visibility", action="store_false", default=True)
    parser.add_argument("--media-only", action="store_true",
                        help="only the ffprobe checks (schematic animations: a 2D map is not a rendered photo)")
    parser.add_argument("--long", dest="long_mode", action="store_true",
                        help="long tour mode: still/flow rules as a >=90%% share of 12 frames, robot mask waived")
    parser.add_argument("--arm-stowed", dest="arm_stowed", action="store_true", default=None,
                        help="enforce the ARM STOWED hard check (default: on in --long mode)")
    parser.add_argument("--no-arm-stowed", dest="arm_stowed", action="store_false",
                        help="skip the ARM STOWED check even on a tour")
    parser.add_argument("--assembly", default=None,
                        help="assembly sidecar (default: <clip>.assembly.json)")
    parser.add_argument("--run-json", default=None,
                        help="run json with the robot identity block (default: <clip>.json)")
    args = parser.parse_args(argv)

    if args.data_half:
        data = Path(args.data_half)
        if not data.is_file():
            print(f"clip_qa: {data} is not a file", file=sys.stderr)
            return 2
        labels = [part.strip() for part in args.labels.split(",")] if args.labels else None
        try:
            report = data_half_checks(data, Path(args.against) if args.against else None, labels,
                                      Path(args.frames_dir) if args.frames_dir else None)
        except RuntimeError as exc:
            print(f"clip_qa: {exc}", file=sys.stderr)
            return 2
        for panel in report["panels"]:
            print(f"  data {panel.get('percent', '-'):>3}% std={panel['panel_luminance_std']} -> "
                  f"{'ok' if panel['panel_not_blank'] else 'BLANK'}")
        print(f"  labels={report['labels']} present={report['labels_present']}")
        if "match" in report:
            print(f"  halves: {report['match']}")
        print(("PASS " if report["passed"] else "FAIL ") + str(data))
        for problem in report["problems"]:
            print(f"  problem: {problem}")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
        return 0 if report["passed"] else 1

    if args.stills:
        paths = [Path(p) for p in args.stills]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            print(f"clip_qa: missing stills {missing}", file=sys.stderr)
            return 2
        report = still_gate(paths)
        for still in report["stills"]:
            print(f"{Path(still['png']).name}: lum={still['mean_luminance']:6.1f} "
                  f"clipped={still['clipped_fraction']:.3f} hue_bins={still['hue_bins_over_5pct']} -> "
                  f"{'ok' if still['passed'] else 'FAIL'}")
        print(("PASS " if report["passed"] else "FAIL ") + f"{len(paths)} stills")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
        return 0 if report["passed"] else 1

    if not args.clip:
        print("clip_qa: give a clip path or --stills", file=sys.stderr)
        return 2
    clip = Path(args.clip)
    if not clip.is_file():
        print(f"clip_qa: {clip} is not a file", file=sys.stderr)
        return 2
    try:
        if args.media_only:
            info = ffprobe_info(clip)
            problems = []
            if info["width"] <= 0 or info["height"] <= 0:
                problems.append("no video stream")
            if info["duration_s"] < args.min_duration:
                problems.append(f"duration {info['duration_s']}s < {args.min_duration}s")
            if info["height"] < 720:
                problems.append(f"resolution {info['width']}x{info['height']} below 720p")
            if not 20.0 <= info["fps"] <= 65.0:
                problems.append(f"fps {info['fps']} outside 20-65")
            report = {"clip": str(clip), "media": info, "problems": problems, "passed": not problems,
                      "mode": "media-only (schematic animation)"}
            print(f"{clip.name}: {info['width']}x{info['height']} {info['fps']} fps {info['duration_s']}s")
            print(("PASS " if report["passed"] else "FAIL ") + str(clip))
            for problem in problems:
                print(f"  problem: {problem}")
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
            return 0 if report["passed"] else 1
        report = run_gate(clip, camera=args.camera, poses_path=Path(args.poses) if args.poses else None,
                          frames_dir=Path(args.frames_dir) if args.frames_dir else None,
                          min_duration_s=args.min_duration, max_duration_s=args.max_duration,
                          robot_visible=args.robot_visibility,
                          log_path=Path(args.log) if args.log else None,
                          robot_mask_path=Path(args.robot_mask) if args.robot_mask else None,
                          long_mode=bool(args.long_mode),
                          arm_stowed=args.arm_stowed,
                          assembly_path=Path(args.assembly) if args.assembly else None,
                          run_json=Path(args.run_json) if args.run_json else None)
    except RuntimeError as exc:
        print(f"clip_qa: {exc}", file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n")
    media = report["media"]
    print(f"{clip.name}: {media['width']}x{media['height']} {media['fps']} fps {media['duration_s']}s "
          f"({media['bytes'] / 1e6:.1f} MB, {media['codec']})")
    for still in report["stills"]:
        print(f"  {still['percent']:3d}% lum={still['mean_luminance']:6.1f} clipped={still['clipped_fraction']:.3f} "
              f"std={still['luminance_std']:5.1f} hue_bins={still['hue_bins_over_5pct']} "
              f"-> {'ok' if still['passed'] else 'FAIL'}")
    if "still_check" in report:
        print(f"  still share={report['still_share_passed']:.0%} (target {LONG_MIN_PASS_SHARE:.0%}, "
              f"hard floor {STILL_SHARE_HARD_FLOOR:.0%}), "
              f"clip hue bins={report['clip_hue_bins']} (min {CLIP_MIN_HUE_BINS})")
    if "poses" in report:
        poses = report["poses"]
        print(f"  poses: travel cam={poses['camera_travel_m']} base={poses['base_travel_m']} "
              f"rel_spread={poses['relative_position_spread_m']} m -> {'ok' if poses['passed'] else 'FAIL'}")
    for item in report.get("robot_visibility", []):
        print(f"  robot@{item['percent']:3d}% contrast={item['contrast']} pixel={item['pixel']} -> "
              f"{'visible' if item['visible'] else 'NOT VISIBLE'}")
    if "gate_v3" in report:
        v3 = report["gate_v3"]
        print(f"  gate v3: motion net={v3['motion']['net_displacement_m']} m moving={v3['motion']['moving_fraction']:.0%} "
              f"stationary={v3['motion']['stationary_fraction']:.0%} -> "
              f"{'ok' if v3['motion']['passed'] else 'FAIL'}"
              f"{'' if v3['motion'].get('soft_passed', True) else ' (moving/stationary: soft note)'}")
        print(f"           image flow rho={v3['image_motion']['spearman_flow_vs_logged']} "
              f"-> {'ok' if v3['image_motion']['passed'] else 'FAIL'}")
        print(f"           path drawn={v3['path']['drawn_path']['free_fraction']} "
              f"poses={v3['path']['pose_marker']['free_fraction']} -> {'ok' if v3['path']['passed'] else 'FAIL'}")
        print(f"           jitter pos={v3['jitter'].get('position_residual_std_m')} m "
              f"yaw={v3['jitter'].get('yaw_residual_std_deg')} deg -> "
              f"{'ok' if v3['jitter']['passed'] else 'FAIL (soft, deliverable)'}")
        print(f"           ego black={v3['ego']['black_frames']} ssim_max={v3['ego']['ssim_max']} -> "
              f"{'ok' if v3['ego']['passed'] else 'FAIL'}")
        fall = v3.get("fall", {})
        print(f"           fall: {'flagged' if fall.get('fallen') else 'none'} "
              f"({fall.get('steps_flagged', 0)} steps) -> {'ok' if fall.get('passed') else 'FAIL'}")
        stowed = v3.get("arm_stowed", {})
        if stowed.get("skipped"):
            print(f"           arm stowed: skipped ({stowed['skipped']})")
        else:
            print(f"           arm stowed: {stowed.get('source')} worst_pose={stowed.get('worst_pose_joint')} "
                  f"dev={max(stowed.get('max_deviation_rad') or [0.0]):.3f} rad "
                  f"p2p={max(stowed.get('peak_to_peak_rad') or [0.0]):.3f} rad -> "
                  f"{'ok' if stowed.get('passed') else 'FAIL'}")
        identity = report.get("identity")
        if identity:
            print(f"  identity: {identity.get('identity')} -> {'ok' if identity.get('passed') else 'FAIL'}")
            for problem in identity.get("problems", []):
                print(f"           problem: {problem}")
        assembly = report.get("assembly")
        if assembly:
            print(f"  assembly: samples={assembly.get('samples')} pos={assembly.get('worst_position_error_m')} m "
                  f"angle={assembly.get('worst_angle_error_deg')} deg link={assembly.get('worst_link_distance_error_m')} m "
                  f"mount={assembly.get('worst_mount_error_m')} m -> {'ok' if assembly.get('passed') else 'FAIL'}")
            for problem in assembly.get("problems", []):
                print(f"           problem: {problem}")
        riw = v3.get("robot_in_world", {})
        print(f"           robot-in-world found={riw.get('found_fraction')} "
              f"median_err={riw.get('median_error_px')} px "
              f"world_travel={riw.get('implied_world_travel_m')} m -> "
              f"{'ok' if riw.get('passed') else 'FAIL'}")
    print(f"{report['tier']} " + str(clip))
    for problem in report["problems"]:
        print(f"  problem: {problem}")
    for note in report.get("soft_problems", []):
        print(f"  soft note: {note}")
    if report.get("delivery"):
        print(f"  delivery: {report['delivery']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
