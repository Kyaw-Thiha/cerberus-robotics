"""Two-view skill videos: per-skill camera spots, geometry checks, PNG stills and text overlay (CPU-safe)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from common.cerberus_description.go2_arx5_spec import GO2_ARX5_MOUNT_XYZ
from policy.manipulation.demo_collection import scenes
from policy.manipulation.go2_arx5_stack import layout as stack_layout

CONFIG_PATH = Path(__file__).with_name("skill_videos.yaml")
VIEW_NAMES = ("robot", "hand")
SKILLS = ("floor_pick", "counter_pick", "pick_place", "drawer", "grip_test")
# Cabinet depth and side extent are not in drawer_demo.yaml collision; front face x is.
CABINET_DEPTH_M = 0.6
CABINET_HALF_WIDTH_M = 0.45
ROBOT_BOX_X = (-0.33, 0.22)
ROBOT_BOX_Y = (-0.17, 0.17)
ROBOT_BOX_Z = (0.0, 0.46)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    import yaml

    p = Path(path) if path is not None else CONFIG_PATH
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if int(data.get("schema", 0)) != 1:
        raise ValueError(f"{p}: schema must be 1")
    missing = [s for s in SKILLS if s not in (data.get("views") or {})]
    if missing:
        raise ValueError(f"{p}: missing views for {missing}")
    return data


def resolution(cfg: Mapping[str, Any]) -> tuple[int, int]:
    res = cfg.get("resolution") or {}
    return int(res["width"]), int(res["height"])


def _quat_rotate(q: Sequence[float], v: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(a) for a in q)
    u = np.array([x, y, z], dtype=float)
    vv = np.asarray(v, dtype=float)
    return vv + 2.0 * np.cross(u, np.cross(u, vv) + w * vv)


def look_at_quat_xyzw(eye: Sequence[float], target: Sequence[float]) -> tuple[float, float, float, float]:
    """ROS optical rotation pointing +Z at target (+X right, +Y down)."""
    from common.cerberus_description.sensors.arm_camera_config import look_at_quat_xyzw as _look_at

    return tuple(float(v) for v in _look_at(eye, target))  # type: ignore[return-value]


def view_camera(cfg: Mapping[str, Any], skill: str, view: str) -> dict[str, Any]:
    spec = cfg["views"][str(skill)][str(view)]
    width, height = resolution(cfg)
    eye = [float(v) for v in spec["eye_xyz"]]
    target = [float(v) for v in spec["target_xyz"]]
    return {
        "eye_xyz": eye,
        "target_xyz": target,
        "quat_xyzw": look_at_quat_xyzw(eye, target),
        "width": width,
        "height": height,
        "focal_length": float(cfg["focal_length"]),
        "horizontal_aperture": float(cfg["horizontal_aperture"]),
        "clipping_range": [float(v) for v in cfg.get("clipping_range", [0.05, 100.0])],
        "shows": list(spec.get("shows") or []),
    }


def project_point(
    point: Sequence[float],
    cam: Mapping[str, Any],
) -> dict[str, Any]:
    """Project one env-frame point into a ROS optical pinhole image (rounded pixel centres)."""
    eye = np.asarray(cam["eye_xyz"], dtype=float)
    q = cam["quat_xyzw"]
    d = np.asarray(point, dtype=float) - eye
    right = _quat_rotate(q, (1.0, 0.0, 0.0))
    down = _quat_rotate(q, (0.0, 1.0, 0.0))
    forward = _quat_rotate(q, (0.0, 0.0, 1.0))
    x_cam, y_cam, z_cam = float(d @ right), float(d @ down), float(d @ forward)
    width, height = int(cam["width"]), int(cam["height"])
    focal_px = float(cam["focal_length"]) / float(cam["horizontal_aperture"]) * width
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    if z_cam <= 1e-9:
        return {"pixel_xy": None, "depth_m": float(z_cam), "in_image": False, "clipped": True}
    u = cx + focal_px * x_cam / z_cam
    v = cy + focal_px * y_cam / z_cam
    near, far = cam["clipping_range"]
    in_image = bool(0.0 <= u < width and 0.0 <= v < height and near <= z_cam <= far)
    return {
        "pixel_xy": [round(u, 2), round(v, 2)],
        "depth_m": round(z_cam, 5),
        "in_image": in_image,
        "clipped": not in_image,
    }


def ray_box_hit(origin: Sequence[float], point: Sequence[float], box: Mapping[str, Any]) -> float | None:
    """Ray parameter t in (0, 1) where the segment origin->point enters an axis-aligned box."""
    o = np.asarray(origin, dtype=float)
    p = np.asarray(point, dtype=float)
    d = p - o
    lo = np.asarray(box["min"], dtype=float)
    hi = np.asarray(box["max"], dtype=float)
    t0, t1 = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if o[i] < lo[i] or o[i] > hi[i]:
                return None
            continue
        a = (lo[i] - o[i]) / d[i]
        b = (hi[i] - o[i]) / d[i]
        if a > b:
            a, b = b, a
        t0 = max(t0, float(a))
        t1 = min(t1, float(b))
        if t0 > t1:
            return None
    if 1e-5 < t0 < 1.0 - 1e-4:
        return t0
    return None


def scene_occluders(skill: str, cfg: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Scene boxes that can hide a point: table/counter and cabinet."""
    boxes: list[dict[str, Any]] = []
    if skill in ("counter_pick", "pick_place"):
        c = stack_layout.TABLE_CENTER
        s = stack_layout.TABLE_SIZE
        boxes.append({
            "name": "counter",
            "min": [c[0] - s[0] / 2, c[1] - s[1] / 2, c[2] - s[2] / 2],
            "max": [c[0] + s[0] / 2, c[1] + s[1] / 2, c[2] + s[2] / 2],
        })
    elif skill == "drawer":
        from policy.manipulation.skills.articulated_open import drawer_demo

        col = drawer_demo.load_config()["collision"]
        front = float(col["cabinet_front_x_closed_m"])
        center = float(col["cabinet_center_x_m"])
        boxes.append({
            "name": "cabinet",
            "min": [front, -CABINET_HALF_WIDTH_M, 0.0],
            "max": [2.0 * center - front, CABINET_HALF_WIDTH_M, float(col["drawer_front_top_z_m"])],
        })
    return boxes


def _layout_points(skill: str, seed: int, cfg: Mapping[str, Any]) -> dict[str, Any]:
    from policy.manipulation.skills.articulated_open import drawer_demo
    from policy.manipulation.skills.object_lift import expert as expert_mod

    layout_skill = "floor_pick" if skill == "grip_test" else skill
    lay = scenes.sample_layout(layout_skill, int(seed))
    nominal = float(cfg["nominal_base_height_m"])
    if layout_skill == "drawer":
        robot_xy = np.asarray(lay["robot_pos"], dtype=float)[:2]
        yaw = float(lay["robot_yaw"])
    else:
        base = np.asarray(lay["robot_pos"], dtype=float)
        robot_xy = np.zeros(2, dtype=float)
        yaw = float(lay["robot_yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def heading_to_env(point: Sequence[float]) -> np.ndarray:
        p = np.asarray(point, dtype=float)
        out = rot @ p
        out[0] += robot_xy[0]
        out[1] += robot_xy[1]
        out[2] += nominal
        return out

    # Robot body corners in the env frame.
    corners = []
    for x in ROBOT_BOX_X:
        for y in ROBOT_BOX_Y:
            for z in ROBOT_BOX_Z:
                p = rot @ np.array([x, y, z])
                corners.append([p[0] + robot_xy[0], p[1] + robot_xy[1], p[2]])
    corners.append([robot_xy[0], robot_xy[1], nominal + GO2_ARX5_MOUNT_XYZ[2]])
    robot_points = np.asarray(corners, dtype=float)

    if layout_skill == "drawer":
        col = drawer_demo.load_config()["collision"]
        pull = float(drawer_demo.load_config()["script"]["pull_target_fraction"]) * float(col["drawer_range_m"])
        hx, hz = float(col["handle_x_closed_m"]), float(col["handle_z_m"])
        hhx, hhz = float(col["handle_half_extent_x_m"]), float(col["handle_half_extent_z_m"])
        zb, zt = float(col["drawer_front_bottom_z_m"]), float(col["drawer_front_top_z_m"])
        handle_closed = np.array([hx, 0.0, hz])
        handle_pulled = np.array([hx - pull, 0.0, hz])
        handle_points = np.array([
            [hx, 0.0, hz], [hx - hhx, 0.0, hz], [hx + hhx, 0.0, hz],
            [hx, 0.0, hz - hhz], [hx, 0.0, hz + hhz],
            [hx - pull, 0.0, hz], [hx - pull - hhx, 0.0, hz], [hx - pull + hhx, 0.0, hz],
        ])
        front_points = []
        for px in (float(col["cabinet_front_x_closed_m"]), float(col["cabinet_front_x_closed_m"]) - pull):
            for y in (-0.22, 0.0, 0.22):
                for z in (zb, 0.5 * (zb + zt), zt):
                    front_points.append([px, y, z])
        front_points = np.asarray(front_points, dtype=float)
        look_pos, _ = expert_mod.look_pose_target("drawer")
        hand_start = heading_to_env(look_pos)
        hand_grasp = handle_closed.copy()
        hand_end = handle_pulled.copy()
        object_points = handle_points
        extra_objects = front_points
    else:
        spec = scenes.OBJECT_SPECS[str(lay["object"])]
        half = np.asarray(spec["size_m"], dtype=float) / 2.0
        center = np.asarray(lay["object_pos"], dtype=float)
        center[:2] -= np.asarray(lay["robot_pos"], dtype=float)[:2]
        object_points = np.array([
            [center[0] + sx * half[0], center[1] + sy * half[1], center[2] + sz * half[2]]
            for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz in (-1, 0, 1)
        ])
        look_key = "floor_pick" if layout_skill == "floor_pick" else "pick"
        look_pos, _ = expert_mod.look_pose_target(look_key)
        hand_start = heading_to_env(look_pos)
        hand_grasp = center.copy()
        if skill == "pick_place":
            plate = np.asarray(lay["plate_pos"], dtype=float)
            plate[:2] -= np.asarray(lay["robot_pos"], dtype=float)[:2]
            hand_end = np.array([plate[0], plate[1], plate[2] + 0.04])
            object_points = np.vstack([object_points, np.array([[plate[0], plate[1], plate[2]]])])
        elif skill == "grip_test":
            hand_end = center + np.array([0.0, 0.0, 0.10])
        else:
            hand_end = center + np.array([0.0, 0.0, 0.10])
        extra_objects = np.zeros((0, 3), dtype=float)
    return {
        "layout": lay,
        "robot": robot_points,
        "hand": np.vstack([hand_start, hand_grasp, hand_end]),
        "object": object_points,
        "extra_object": extra_objects,
        "occluders": scene_occluders(layout_skill),
    }


def _elements(points: Mapping[str, Any], show_key: str) -> np.ndarray:
    if show_key == "robot":
        return points["robot"]
    if show_key == "hand":
        return points["hand"]
    if show_key == "object":
        return points["object"]
    if show_key == "handle":
        return points["object"]
    if show_key == "drawer_front":
        return points["extra_object"]
    raise KeyError(f"unknown show element {show_key!r}")


def validate_skill_geometry(
    skill: str,
    seeds: Sequence[int],
    cfg: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Project required elements into each configured view and report out-of-frame or occluded points."""
    cfg = load_config() if cfg is None else cfg
    failures: list[dict[str, Any]] = []
    for seed in seeds:
        pts = _layout_points(skill, int(seed), cfg)
        for view in VIEW_NAMES:
            cam = view_camera(cfg, skill, view)
            boxes = pts["occluders"]
            for show_key in cam["shows"]:
                arr = _elements(pts, show_key)
                for idx, point in enumerate(arr):
                    proj = project_point(point, cam)
                    if not proj["in_image"]:
                        failures.append({
                            "skill": skill, "seed": int(seed), "view": view, "element": show_key,
                            "index": idx, "reason": "outside_or_clipped", "point": [round(float(v), 4) for v in point],
                            "pixel": proj["pixel_xy"], "depth_m": proj["depth_m"],
                        })
                        continue
                    for box in boxes:
                        t = ray_box_hit(cam["eye_xyz"], point, box)
                        if t is not None:
                            failures.append({
                                "skill": skill, "seed": int(seed), "view": view, "element": show_key,
                                "index": idx, "reason": f"hidden_by_{box['name']}", "t": round(t, 4),
                                "point": [round(float(v), 4) for v in point],
                            })
                            break
    return failures


def frame_is_blank(frame: Any, max_std: float = 1.0) -> bool:
    arr = np.asarray(frame)
    if arr.size == 0:
        return True
    if not np.all(np.isfinite(arr.astype(np.float64))):
        return True
    return bool(float(arr.astype(np.float64).std()) <= float(max_std))


def check_frame_not_blank(frame: Any, name: str = "frame") -> None:
    if frame_is_blank(frame):
        raise RuntimeError(f"blank video check frame: {name}")


def _text_lines(frame: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    """Draw text using cv2, else PIL, else matplotlib; return a copy."""
    out = np.ascontiguousarray(frame.copy())
    try:
        import cv2

        for row, text in enumerate(lines):
            y = 26 + 24 * row
            cv2.putText(out, str(text), (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, str(text), (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return out
    except Exception:
        pass
    try:
        from PIL import Image, ImageDraw

        image = Image.fromarray(out)
        draw = ImageDraw.Draw(image)
        for row, text in enumerate(lines):
            y = 10 + 24 * row
            draw.text((12, y + 1), str(text), fill=(0, 0, 0))
            draw.text((10, y), str(text), fill=(255, 255, 255))
        return np.asarray(image).copy()
    except Exception:
        pass
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        h, w = out.shape[:2]
        fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
        FigureCanvasAgg(fig)
        fig.patch.set_alpha(0.0)
        fig.text(0.01, 0.98, "\n".join(str(t) for t in lines), color="white", fontsize=14,
                 va="top", ha="left", bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=4))
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = rgba[..., :3].astype(np.float32)
        base = out.astype(np.float32)
        blended = base * (1.0 - alpha) + rgb * alpha
        return np.ascontiguousarray(np.clip(blended, 0, 255).astype(np.uint8))
    except Exception:
        return out


def annotate_frame(frame: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    return _text_lines(frame, lines)


def write_png(path: str | Path, frame: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
    try:
        import cv2

        if cv2.imwrite(str(p), np.flip(arr, axis=-1)):  # cv2 expects BGR
            return
    except Exception:
        pass
    try:
        from PIL import Image

        Image.fromarray(arr).save(str(p))
        return
    except Exception:
        pass
    import matplotlib.image as mpimg

    mpimg.imsave(str(p), arr)


def compose_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape[0] != right.shape[0]:
        raise ValueError(f"views differ in height: {left.shape} vs {right.shape}")
    return np.concatenate([left, right], axis=1)


def format_hold_depth(diag: Mapping[str, Any] | None) -> str:
    if not isinstance(diag, Mapping):
        return "n/a"
    for key in ("hold_depth_m", "hold_depth"):
        value = diag.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            return f"{1000.0 * float(value):.1f} mm"
    return "n/a"


def episode_lines(
    body: str,
    skill: str,
    cell: tuple[int, int] | None,
    diag: Mapping[str, Any] | None,
    success: bool,
    failure_tag: str | None,
) -> list[str]:
    cell_text = "n/a" if cell is None else f"r{int(cell[0])} c{int(cell[1])}"
    result = "success" if success else f"fail ({failure_tag or 'unknown'})"
    lines = [
        f"body: {body}",
        f"skill: {skill}   position cell: {cell_text}",
        f"hold depth: {format_hold_depth(diag)}",
        f"result: {result}",
    ]
    if isinstance(diag, Mapping):
        extra = []
        slip = diag.get("object_slip_m")
        if isinstance(slip, (int, float)) and not isinstance(slip, bool):
            extra.append(f"slip {1000.0 * float(slip):.1f} mm")
        reason = diag.get("fail_reason")
        if reason:
            extra.append(str(reason))
        if extra:
            lines.append("   ".join(extra))
    return lines


def annotate_episode_frames(
    frames: Sequence[np.ndarray], lines: Sequence[str]
) -> list[np.ndarray]:
    return [annotate_frame(f, lines) for f in frames]


def _encode_stored_frame(frame: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
    try:
        import cv2

        ok, buf = cv2.imencode(".jpg", np.flip(arr, axis=-1), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok:
            return b"J" + np.asarray(buf, dtype=np.uint8).tobytes()
    except Exception:
        pass
    try:
        import io

        from PIL import Image

        stream = io.BytesIO()
        Image.fromarray(arr).save(stream, format="JPEG", quality=95)
        return b"J" + stream.getvalue()
    except Exception:
        pass
    return b"R" + arr.tobytes()


def _decode_stored_frame(tag: bytes, payload: bytes, shape: tuple[int, ...]) -> np.ndarray:
    if tag == b"R":
        return np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy()
    try:
        import cv2

        img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            return np.ascontiguousarray(np.flip(img, axis=-1))
    except Exception:
        pass
    import io

    from PIL import Image

    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB")).copy()


class FrameBuffer:
    """Store composed video frames on disk (JPEG, raw RGB fallback) to keep video-run memory small."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: Any = None
        self.count = 0
        self.shape: tuple[int, ...] | None = None

    def append(self, frame: Any) -> None:
        arr = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
        if self.shape is None:
            self.shape = tuple(int(v) for v in arr.shape)
            self._fh = self.path.open("wb")
        elif tuple(arr.shape) != self.shape:
            raise ValueError(f"frame shape changed from {self.shape} to {arr.shape}")
        payload = _encode_stored_frame(arr)
        import struct

        self._fh.write(payload[:1] + struct.pack("!I", len(payload) - 1) + payload[1:])
        self.count += 1

    def __len__(self) -> int:
        return self.count

    def __bool__(self) -> bool:
        return self.count > 0

    def __iter__(self):
        import struct

        if self.shape is None or self.count == 0:
            return
        if self._fh is not None:
            self._fh.flush()
        with self.path.open("rb") as fh:
            for _ in range(self.count):
                tag = fh.read(1)
                size = struct.unpack("!I", fh.read(4))[0]
                payload = fh.read(size)
                if len(payload) != size:
                    raise RuntimeError(f"truncated frame buffer {self.path}")
                yield _decode_stored_frame(tag, payload, self.shape)

    def __getitem__(self, index: int) -> np.ndarray:
        if int(index) != 0:
            for i, frame in enumerate(self):
                if i == int(index):
                    return frame
            raise IndexError(index)
        for frame in self:
            return frame
        raise IndexError(index)

    def close(self, remove: bool = True) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if remove and self.path.exists():
            self.path.unlink()


class AnnotatedFrames:
    """Lazy text-overlay view over recorded frames for streaming H.264 encoding."""

    def __init__(self, frames: Any, lines: Sequence[str]):
        self.frames = frames
        self.lines = list(lines)

    def __len__(self) -> int:
        return len(self.frames)

    def __bool__(self) -> bool:
        return bool(self.frames)

    def __iter__(self):
        for frame in self.frames:
            yield annotate_frame(frame, self.lines)

    def __getitem__(self, index: int) -> np.ndarray:
        return annotate_frame(self.frames[index], self.lines)


def build_parser() -> Any:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skill", required=True, help="floor_pick, counter_pick, pick_place, drawer or grip_test")
    ap.add_argument("--body", required=True, help="body card name")
    ap.add_argument("--checkpoint", default="", help="checkpoint path, or NAME=PATH")
    ap.add_argument("--seeds", required=True, help="comma-separated layout seeds to replay")
    ap.add_argument("--out-dir", required=True, help="directory for videos, PNG checks and summaries")
    ap.add_argument("--variant", default="default")
    ap.add_argument("--layout-skill", default=None, help="layout skill for grip_test (default floor_pick)")
    ap.add_argument("--weight-estimator", choices=("on", "off"), default="on")
    ap.add_argument("--command-guard", choices=("on", "off"), default="on")
    ap.add_argument("--object-mass-kg", type=float, default=None)
    ap.add_argument("--object-friction", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    import json

    args = build_parser().parse_args(list(argv) if argv is not None else None)
    seeds = [int(part) for part in str(args.seeds).split(",") if str(part).strip()]
    if not seeds:
        raise SystemExit("--seeds needs at least one integer seed")
    if len(seeds) > 4:
        raise SystemExit("the short video run takes at most 4 seeds (one scene per environment)")
    out_dir = Path(args.out_dir)
    layout_skill = args.layout_skill or ("floor_pick" if args.skill == "grip_test" else args.skill)
    item: dict[str, Any] = {
        "skill": str(args.skill),
        "layout_skill": str(layout_skill),
        "variant": str(args.variant),
        "seeds": seeds,
        "name": "video",
    }
    if args.object_mass_kg is not None:
        item["object_mass_kg"] = float(args.object_mass_kg)
    if args.object_friction is not None:
        item["object_friction"] = float(args.object_friction)
    plain_skill = args.skill != "grip_test" and layout_skill == args.skill
    out_dir.mkdir(parents=True, exist_ok=True)
    argv_out = [
        "--skill", str(args.skill), "--body", str(args.body), "--checkpoint", str(args.checkpoint),
        "--video-mode", "big", "--out", str(out_dir / f"{args.skill}.hdf5"),
        "--variant", str(args.variant), "--seeds", ",".join(str(s) for s in seeds),
        "--weight-estimator", str(args.weight_estimator), "--command-guard", str(args.command_guard),
        "--device", str(args.device), "--seed", str(int(args.seed)),
    ]
    if args.max_steps is not None:
        argv_out += ["--max-steps", str(int(args.max_steps))]
    if args.object_mass_kg is not None:
        argv_out += ["--object-mass-kg", str(float(args.object_mass_kg))]
    if args.object_friction is not None:
        argv_out += ["--object-friction", str(float(args.object_friction))]
    if args.data_dir:
        argv_out += ["--data-dir", str(args.data_dir)]
    if args.work_dir:
        argv_out += ["--work-dir", str(args.work_dir)]
    if args.dry_run:
        argv_out += ["--dry-run"]
    if not plain_skill:
        settings_path = out_dir / "settings.json"
        settings_path.write_text(json.dumps({"settings": [item]}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        argv_out += ["--settings-file", str(settings_path)]
    from scripts.box_g import run_skill_demos

    code = run_skill_demos.main(argv_out)
    print(json.dumps({"skill": args.skill, "body": args.body, "out_dir": str(out_dir), "rc": int(code)}, sort_keys=True), flush=True)
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
