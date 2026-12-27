"""Arm camera check on saved skill demo motions (CPU, no simulator).

Reads the HDF5 episodes written by ``scripts/box_g/run_skill_demos.py`` and projects the target
and both fingertips through the selected policy camera. Occlusion by the arm, gripper or scene
is not modelled: this is a projection check from saved poses and camera optics.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_FINGER_JOINT_ORIGINS_LINK6,
    ARX5_JOINT_LIMITS_RAD,
    GO2_ARX5_TCP_OFFSET_XYZ,
)
from common.cerberus_description.identity import canonical_runtime_contract
from common.cerberus_description.sensors.arm_camera_config import (
    POLICY_CAMERA_CONFIG_PATH,
    CameraMount,
    load_policy_camera_config,
    policy_camera_entry,
)
from common.cerberus_eval.camera_rig import quat_from_matrix
from policy.interfaces.arx5_kinematics import forward_kinematics, load_arx5_chain
from policy.manipulation.demo_collection.skill_runner import camera_pose_frozen
from policy.manipulation.eval.harness import wilson_interval
from scripts.box import camera_stills

SKILLS = ("floor_pick", "counter_pick", "pick_place", "drawer")
LOOK_POSE_KEY = {
    "floor_pick": "floor_pick", "counter_pick": "counter_pick",
    "pick_place": "pick", "drawer": "drawer",
}
LOOK_POSE_FALLBACK = {
    "floor_pick": "floor_pick", "counter_pick": "pick",
    "pick_place": "pick", "drawer": "drawer",
}
GOALS = {
    "target_in_view_at_start": {"min_rate": 0.98, "unit": "episodes"},
    "target_in_view_until_5cm": {"min_rate": 0.90, "unit": "steps"},
    "both_fingertips_visible_last_10cm": {"min_rate": 0.95, "unit": "steps"},
    "smallest_target_at_start_px": {"min_px": 14.0, "unit": "episodes"},
}
APPROACH_STOP_M = 0.05
LAST_CM_M = 0.10
WILSON_Z_95 = 1.96
# Isaac Lab camera data quat_w_world is the world convention (+X forward, +Z up); projection
# uses ROS optical (+Z forward, +X right, +Y down). Constant from Isaac Lab warp_math.py.
WORLD_TO_ROS_Q = (-0.5, 0.5, -0.5, 0.5)
FINGERTIP_LOCAL_X_M = 0.071
# Fallback extents of the kitchen drawer handle bar when the cabinet asset cannot be read.
DRAWER_HANDLE_SIZE_M = (0.12, 0.03, 0.03)
LOOK_POSE_J1_OFFSETS = (-0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8)
LOOK_POSE_PITCH_OFFSETS = (-0.2, 0.0, 0.2)
STRIP_LABELS = ("start", "halfway", "10cm", "grasp", "lift")
FROZEN_CAMERA_STATUS = "INVALID: camera position frozen"


def quat_mul(a: Any, b: Any) -> np.ndarray:
    """Quaternion product xyzw, broadcasting over leading dimensions."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    ax, ay, az, aw = np.moveaxis(a_arr, -1, 0)
    bx, by, bz, bw = np.moveaxis(b_arr, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def quat_conj(q: Any) -> np.ndarray:
    arr = np.asarray(q, dtype=float).copy()
    arr[..., :3] *= -1.0
    return arr


def quat_normalize(q: Any) -> np.ndarray:
    arr = np.asarray(q, dtype=float)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12) or not np.all(np.isfinite(arr)):
        raise ValueError("quaternion must be finite and non-zero")
    return arr / norm


def quat_rotate(q: Any, v: Any) -> np.ndarray:
    """Rotate vector(s) by quaternion(s) xyzw; leading dimensions broadcast."""
    qn = quat_normalize(q)
    vec = np.asarray(v, dtype=float)
    q_xyz = qn[..., :3]
    w = qn[..., 3:4]
    t = 2.0 * np.cross(q_xyz, vec)
    return vec + w * t + np.cross(q_xyz, t)


def world_quat_to_ros(q: Any) -> np.ndarray:
    """Convert Isaac Lab camera quat_w_world (xyzw) to ROS optical frame (xyzw)."""
    return quat_normalize(quat_mul(quat_normalize(q), np.asarray(WORLD_TO_ROS_Q, dtype=float)))


def matrix_from_quat_xyzw(q: Sequence[float]) -> np.ndarray:
    return np.column_stack(quat_rotate(np.asarray(q, dtype=float), np.eye(3)))


def _quat_xyzw_from_matrix(r: np.ndarray) -> tuple[float, float, float, float]:
    w, x, y, z = quat_from_matrix(np.asarray(r, dtype=float))
    return (float(x), float(y), float(z), float(w))


def _pose_matrix(pos: Sequence[float], quat_xyzw: Sequence[float]) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = matrix_from_quat_xyzw(quat_xyzw)
    out[:3, 3] = np.asarray(pos, dtype=float)
    return out


def _in_view(
    point: Sequence[float], cam_pos: Sequence[float], cam_quat_ros: Sequence[float],
    resolution: int, optics: Mapping[str, Any],
) -> bool:
    proj = camera_stills.project_point(
        tuple(float(v) for v in point), tuple(float(v) for v in cam_pos),
        tuple(float(v) for v in cam_quat_ros), int(resolution), dict(optics),
    )
    if not proj["in_image"] or proj["pixel_xy"] is None:
        return False
    clip = optics.get("clipping_range")
    if clip is None:
        return True
    depth = float(proj["depth_m"])
    return float(clip[0]) <= depth <= float(clip[1])


def _target_pixel_size(
    center: Sequence[float], quat: Sequence[float], size_m: Sequence[float],
    cam_pos: Sequence[float], cam_quat_ros: Sequence[float],
    resolution: int, optics: Mapping[str, Any],
) -> float:
    """Larger side of the projected target box in pixels (0 when no corner is in front)."""
    rot = matrix_from_quat_xyzw(quat)
    half = 0.5 * np.asarray(size_m, dtype=float)
    corners = [
        np.asarray(center, dtype=float) + rot @ (half * np.array([sx, sy, sz]))
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ]
    pixels = []
    for corner in corners:
        proj = camera_stills.project_point(
            tuple(float(v) for v in corner), tuple(float(v) for v in cam_pos),
            tuple(float(v) for v in cam_quat_ros), int(resolution), dict(optics),
        )
        if float(proj["depth_m"]) > 0.0 and proj["pixel_xy"] is not None:
            pixels.append(proj["pixel_xy"])
    if len(pixels) < 2:
        return 0.0
    arr = np.asarray(pixels, dtype=float)
    return float(max(np.ptp(arr[:, 0]), np.ptp(arr[:, 1])))


def camera_spec(config_path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_policy_camera_config(config_path)
    name, entry = policy_camera_entry(config=cfg)
    optics = {key: float(entry["optics"][key]) for key in ("focal_length", "horizontal_aperture")}
    optics["clipping_range"] = tuple(float(v) for v in entry["optics"]["clipping_range"])
    return {
        "name": name,
        "entry": dict(entry),
        "mount": CameraMount(
            tuple(float(v) for v in entry["pos_xyz"]),
            tuple(float(v) for v in entry["rot_xyzw"]),
        ),
        "optics": optics,
        "resolution": int(entry["resolution"]),
        "parent_link": str(entry["parent_link"]),
        "cfg": cfg,
    }


def _cabinet_handle_bbox(path: Path) -> tuple[float, float, float] | None:
    try:
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(path))
        if stage is None:
            return None
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        for prim in stage.Traverse():
            if "drawer_handle_top" not in prim.GetName().lower():
                continue
            size = cache.ComputeWorldBound(prim).ComputeAlignedRange().GetSize()
            values = tuple(float(v) for v in size)
            if all(v > 0.0 for v in values):
                return values
    except Exception:  # noqa: BLE001 - unreadable asset or missing pxr falls back below
        return None
    return None


@lru_cache(maxsize=1)
def _drawer_handle_size() -> tuple[tuple[float, float, float], str, str]:
    """Handle box extents from the cabinet asset bbox when readable, else an inferred box."""
    candidates = []
    env_path = os.environ.get("CERBERUS_CABINET_USD")
    if env_path:
        candidates.append(Path(env_path))
    nucleus = os.environ.get("ISAAC_NUCLEUS_DIR")
    if nucleus:
        candidates.append(
            Path(nucleus) / "Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"
        )
    for path in candidates:
        if not path.is_file():
            continue
        values = _cabinet_handle_bbox(path)
        if values is not None:
            return values, f"cabinet asset bbox ({path.name})", "KNOWN"
    return (
        DRAWER_HANDLE_SIZE_M,
        "inferred: approximate drawer handle bar box (cabinet asset not readable)",
        "INFERRED",
    )


def target_size_m(skill: str, seed: int) -> tuple[tuple[float, float, float], str, str]:
    if skill == "drawer":
        return _drawer_handle_size()
    from policy.manipulation.demo_collection import scenes

    layout = scenes.sample_layout(skill, int(seed))
    return (
        tuple(float(v) for v in scenes.OBJECT_SPECS[layout["object"]]["size_m"]),
        f"object spec ({layout['object']} seed layout)",
        "KNOWN",
    )


def _runtime_joint_names() -> list[str]:
    contract = canonical_runtime_contract()
    names = list(contract["joints"]["names"])
    if "joint7" not in names or "joint8" not in names:
        raise ValueError(f"canonical runtime joint names lack joint7/joint8: {names}")
    return names


def _read(group: Any, path: str) -> np.ndarray:
    if path not in group:
        raise KeyError(f"missing dataset {path}")
    return np.asarray(group[path])


def _episode_success(group: Any) -> bool:
    if "success" not in group.attrs:
        return True
    value = group.attrs["success"]
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no")
    return bool(value)


def _gripper_command(group: Any, T: int) -> np.ndarray:
    for path, column in (("actions_full", 7), ("actions", 6)):
        if path not in group:
            continue
        arr = _read(group, path)
        if arr.ndim == 2 and arr.shape[0] == T and arr.shape[1] > column:
            return np.asarray(arr[:, column], dtype=float)
    raise KeyError("missing dataset actions_full/actions gripper command")


def _drawer_open_series(group: Any, T: int) -> np.ndarray:
    if "states/drawer/drawer_joint_pos" in group:
        arr = np.asarray(_read(group, "states/drawer/drawer_joint_pos"), dtype=float)
        if arr.shape[0] == T:
            return arr.reshape(T, -1)[:, 0]
    if "states/articulation/cabinet/joint_position" in group:
        arr = np.asarray(_read(group, "states/articulation/cabinet/joint_position"), dtype=float)
        if arr.shape[0] == T:
            flat = arr.reshape(T, -1)
            return flat[:, 1] if flat.shape[1] > 1 else flat[:, 0]
    raise KeyError("missing dataset states/drawer/drawer_joint_pos")


def _episode_geometry(
    group: Any, spec: Mapping[str, Any], seed: int, skill: str,
) -> dict[str, Any]:
    pos_w = _read(group, "states/camera/wrist_cam/pos_w")
    quat_w = _read(group, "states/camera/wrist_cam/quat_w")
    hand_pos = _read(group, "states/articulation/robot/hand_pos")
    target_pos = _read(group, "states/rigid_object/skill_object/root_pos_w")
    target_quat = _read(group, "states/rigid_object/skill_object/root_quat_w")
    joint_pos = _read(group, "states/articulation/robot/joint_position")
    rgb_shape = tuple(group["camera_obs/wrist_cam_rgb"].shape) if "camera_obs/wrist_cam_rgb" in group else None
    if rgb_shape is None:
        raise KeyError("missing dataset camera_obs/wrist_cam_rgb")
    for name, arr, width in (
        ("camera pos_w", pos_w, 3), ("camera quat_w", quat_w, 4),
        ("hand_pos", hand_pos, 3),
        ("target root_pos_w", target_pos, 3), ("target root_quat_w", target_quat, 4),
    ):
        if arr.ndim != 2 or arr.shape[1] != width:
            raise ValueError(f"{name} must be (T,{width}), got {arr.shape}")
    if not all(np.all(np.isfinite(arr)) for arr in (pos_w, quat_w, hand_pos, target_pos, target_quat, joint_pos)):
        raise ValueError("saved poses or joint_position contain non-finite values")
    T = int(pos_w.shape[0])
    if T < 1:
        raise ValueError("episode has no steps")
    for name, arr in (
        ("quat_w", quat_w), ("hand_pos", hand_pos), ("root_quat_w", target_quat),
        ("joint_position", joint_pos),
    ):
        if arr.shape[0] != T:
            raise ValueError(f"{name} has {arr.shape[0]} steps, expected {T}")
    if camera_pose_frozen(hand_pos, pos_w):
        raise ValueError(
            f"{FROZEN_CAMERA_STATUS}: hand moved > 2 cm while wrist_cam pos_w stayed < 1 mm; "
            "likely CameraCfg.update_latest_camera_pose is False in the env config"
        )
    if len(rgb_shape) != 4 or rgb_shape[0] != T or rgb_shape[3] != 3 or rgb_shape[1] != rgb_shape[2]:
        raise ValueError(f"camera_obs/wrist_cam_rgb must be (T,H,H,3), got {rgb_shape}")
    resolution = int(rgb_shape[1])
    names = _runtime_joint_names()
    if joint_pos.ndim != 2 or joint_pos.shape[1] != len(names):
        raise ValueError(
            f"joint_position has {joint_pos.shape[1] if joint_pos.ndim == 2 else '?'} columns, "
            f"expected {len(names)} canonical runtime joints"
        )
    index = {name: i for i, name in enumerate(names)}
    if str(spec["parent_link"]) != "link6":
        raise ValueError(
            f"fingertips need camera parent link6, got {spec['parent_link']!r}"
        )
    mount: CameraMount = spec["mount"]
    optics = spec["optics"]
    cam_quat_ros = world_quat_to_ros(quat_w)
    link6_quat = quat_normalize(quat_mul(cam_quat_ros, quat_conj(mount.rot_xyzw)))
    link6_pos = pos_w - quat_rotate(link6_quat, np.asarray(mount.pos_xyz, dtype=float))
    tcp_world = link6_pos + quat_rotate(link6_quat, np.asarray(GO2_ARX5_TCP_OFFSET_XYZ, dtype=float))
    q7 = joint_pos[:, index["joint7"]]
    q8 = joint_pos[:, index["joint8"]]
    origin7 = np.asarray(ARX5_FINGER_JOINT_ORIGINS_LINK6["joint7"], dtype=float)
    origin8 = np.asarray(ARX5_FINGER_JOINT_ORIGINS_LINK6["joint8"], dtype=float)
    tip_left_local = np.stack(
        [
            np.full(T, origin7[0] + FINGERTIP_LOCAL_X_M),
            origin7[1] + q7,
            np.full(T, origin7[2]),
        ],
        axis=-1,
    )
    tip_right_local = np.stack(
        [
            np.full(T, origin8[0] + FINGERTIP_LOCAL_X_M),
            origin8[1] - q8,
            np.full(T, origin8[2]),
        ],
        axis=-1,
    )
    tip_left = link6_pos + quat_rotate(link6_quat, tip_left_local)
    tip_right = link6_pos + quat_rotate(link6_quat, tip_right_local)
    dist = np.linalg.norm(tcp_world - target_pos, axis=1)
    in_view_target = np.array(
        [
            _in_view(target_pos[t], pos_w[t], cam_quat_ros[t], resolution, optics)
            for t in range(T)
        ],
        dtype=bool,
    )
    both_tips = np.array(
        [
            _in_view(tip_left[t], pos_w[t], cam_quat_ros[t], resolution, optics)
            and _in_view(tip_right[t], pos_w[t], cam_quat_ros[t], resolution, optics)
            for t in range(T)
        ],
        dtype=bool,
    )
    size, size_basis, size_label = target_size_m(skill, seed)
    start_px = _target_pixel_size(
        target_pos[0], target_quat[0], size, pos_w[0], cam_quat_ros[0], resolution, optics
    )
    indices = np.arange(T)
    grip_cmd = _gripper_command(group, T)
    close_hits = np.flatnonzero(grip_cmd < 0.0)
    close_idx = int(close_hits[0]) if close_hits.size else None
    approach_end = close_idx if close_idx is not None else int(np.argmin(dist))
    # Only the first approach counts: no stepping back, placing or retreating.
    within5 = np.flatnonzero(dist <= APPROACH_STOP_M)
    first_within5 = int(within5[0]) if within5.size else T
    until_mask = indices < first_within5
    last_mask = (dist <= LAST_CM_M) & (indices <= approach_end)
    lift_idx = (
        int(np.argmax(_drawer_open_series(group, T)))
        if skill == "drawer"
        else int(np.argmax(target_pos[:, 2]))
    )
    return {
        "T": T,
        "resolution": resolution,
        "pos_w": pos_w,
        "cam_quat_ros": cam_quat_ros,
        "link6_pos": link6_pos,
        "link6_quat": link6_quat,
        "tip_left": tip_left,
        "tip_right": tip_right,
        "target_pos": target_pos,
        "target_quat": target_quat,
        "target_size": size,
        "target_size_basis": size_basis,
        "target_size_label": size_label,
        "close_idx": close_idx,
        "approach_end": approach_end,
        "lift_idx": lift_idx,
        "in_view_target": in_view_target,
        "both_tips": both_tips,
        "dist": dist,
        "until_mask": until_mask,
        "last_mask": last_mask,
        "start_px": start_px,
        "q_arm0": np.asarray(
            [joint_pos[0, index[name]] for name in ARX5_ARM_JOINTS], dtype=float
        ),
    }


def _episode_rates(geo: Mapping[str, Any]) -> dict[str, Any]:
    until_mask = geo["until_mask"]
    last_mask = geo["last_mask"]
    return {
        "start_in_view": bool(geo["in_view_target"][0]),
        "until_k": int(np.sum(geo["in_view_target"] & until_mask)),
        "until_n": int(np.sum(until_mask)),
        "last_k": int(np.sum(geo["both_tips"] & last_mask)),
        "last_n": int(np.sum(last_mask)),
        "start_px": float(geo["start_px"]),
    }


def _strip_indices(geo: Mapping[str, Any]) -> dict[str, int]:
    dist = geo["dist"]
    T = int(geo["T"])
    start = 0
    halfway = int(np.argmax(dist <= 0.5 * dist[0])) if np.any(dist <= 0.5 * dist[0]) else T // 2
    ten = int(np.argmax(dist <= LAST_CM_M)) if np.any(dist <= LAST_CM_M) else int(np.argmin(dist))
    grasp = int(geo["close_idx"]) if geo["close_idx"] is not None else int(np.argmin(dist))
    lift = int(geo["lift_idx"])
    return {"start": start, "halfway": halfway, "10cm": ten, "grasp": grasp, "lift": lift}


def _write_strip(
    group: Any, geo: Mapping[str, Any], out_path: Path, optics: Mapping[str, Any],
) -> Path:
    indices = _strip_indices(geo)
    rgb_ds = group["camera_obs/wrist_cam_rgb"]
    frames = {label: np.asarray(rgb_ds[indices[label]], dtype=np.uint8) for label in STRIP_LABELS}
    resolution = int(geo["resolution"])
    for label in STRIP_LABELS:
        idx = indices[label]
        cam_pos = geo["pos_w"][idx]
        cam_quat = geo["cam_quat_ros"][idx]
        for key, color in (
            ("target_pos", (255, 0, 0)),
            ("tip_left", (0, 255, 0)),
            ("tip_right", (0, 0, 255)),
        ):
            pixel = camera_stills.project_point(
                tuple(float(v) for v in geo[key][idx]),
                tuple(float(v) for v in cam_pos),
                tuple(float(v) for v in cam_quat),
                resolution, dict(optics),
            )["pixel_xy"]
            frames[label] = camera_stills.draw_cross(frames[label], pixel, color=color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet = camera_stills.make_contact_sheet(
        ["wrist_cam"], list(STRIP_LABELS),
        {"wrist_cam": {label: frames[label] for label in STRIP_LABELS}},
    )
    camera_stills.write_png(out_path, sheet)
    return out_path


def _file_identity(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    summary_path = path.with_suffix(".summary.json")
    if summary_path.is_file():
        try:
            raw = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                meta.update({k: raw.get(k) for k in ("skill", "body", "variant", "seed_list")})
        except (OSError, ValueError):
            pass
    try:
        import h5py

        with h5py.File(str(path), "r") as fh:
            for key in ("skill", "body"):
                if not meta.get(key) and key in fh.attrs:
                    value = fh.attrs[key]
                    meta[key] = value.decode() if isinstance(value, bytes) else str(value)
    except Exception as exc:  # noqa: BLE001 - unreadable files are reported by the caller
        meta.setdefault("read_error", f"{type(exc).__name__}: {exc}")
    if not meta.get("seed_list"):
        meta["seed_list"] = "counted" if "counted" in path.parts else "variant_pick"
    return meta


def _discover_runs(runs: Sequence[str | Path]) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    notes: list[str] = []
    for run_index, raw in enumerate(runs):
        root = Path(raw)
        if not root.is_dir():
            notes.append(f"runs dir missing: {root}")
            continue
        for path in sorted(root.rglob("*.hdf5")):
            meta = _file_identity(path)
            skill = meta.get("skill") or next((p for p in path.parts if p in SKILLS), None)
            if skill not in SKILLS:
                notes.append(f"skipped {path}: unknown skill")
                continue
            if meta.get("read_error"):
                notes.append(f"unreadable {path}: {meta['read_error']}")
                continue
            entries.append(
                {
                    "run_index": run_index,
                    "path": path,
                    "skill": str(skill),
                    "body": str(meta.get("body") or ""),
                    "seed_list": str(meta.get("seed_list")),
                }
            )
    return entries, notes


def _select_paths(entries: Sequence[Mapping[str, Any]], body: str, skill: str) -> list[Path]:
    matching = [e for e in entries if e["body"] == body and e["skill"] == skill]
    if not matching:
        return []
    counted = [e for e in matching if e["seed_list"] == "counted"]
    pool = counted or matching
    latest = max(int(e["run_index"]) for e in pool)
    return sorted(Path(e["path"]) for e in pool if int(e["run_index"]) == latest)


def _rate_doc(cases: int, n: int, goal: float) -> dict[str, Any]:
    if n <= 0:
        return {"cases": int(cases), "n": 0, "rate": None, "wilson_95": None,
                "goal_min": goal, "pass": False, "note": "no steps"}
    rate = cases / n
    lo, hi = wilson_interval(int(cases), int(n), z=WILSON_Z_95)
    return {
        "cases": int(cases), "n": int(n), "rate": round(rate, 6),
        "wilson_95": [round(lo, 6), round(hi, 6)],
        "goal_min": goal, "pass": bool(rate >= goal),
    }


def _metrics_doc(
    totals: Mapping[str, Any], resolution: int, px_basis: str | None = None, px_label: str | None = None,
) -> dict[str, Any]:
    metrics = {
        "target_in_view_at_start": _rate_doc(
            totals["start_k"], totals["episodes"], GOALS["target_in_view_at_start"]["min_rate"]
        ),
        "target_in_view_until_5cm": _rate_doc(
            totals["until_k"], totals["until_n"], GOALS["target_in_view_until_5cm"]["min_rate"]
        ),
        "both_fingertips_visible_last_10cm": _rate_doc(
            totals["last_k"], totals["last_n"], GOALS["both_fingertips_visible_last_10cm"]["min_rate"]
        ),
    }
    min_px = min(totals["start_px"]) if totals["start_px"] else None
    metrics["smallest_target_at_start_px"] = {
        "min_px": None if min_px is None else round(float(min_px), 3),
        "min_px_224": None if min_px is None else round(float(min_px) * 224.0 / resolution, 3),
        "n": int(totals["episodes"]),
        "goal_min": GOALS["smallest_target_at_start_px"]["min_px"],
        "label": px_label,
        "basis": px_basis,
        "pass": bool(min_px is not None and min_px >= GOALS["smallest_target_at_start_px"]["min_px"]),
    }
    return metrics


def _look_key(skill: str, cfg: Mapping[str, Any]) -> str:
    poses = cfg.get("look_poses") or {}
    key = LOOK_POSE_KEY.get(skill, "pick")
    if key not in poses:
        key = LOOK_POSE_FALLBACK.get(skill, "pick")
    if key not in poses:
        raise KeyError(f"policy_camera.yaml has no look pose for {skill!r}")
    return key


def _link6_in_base(chain: Any, q_by_name: Mapping[str, float]) -> np.ndarray:
    tcp = forward_kinematics(chain, q_by_name)
    out = tcp.copy()
    out[:3, 3] -= out[:3, :3] @ np.asarray(GO2_ARX5_TCP_OFFSET_XYZ, dtype=float)
    return out


def _clamp_joint(name: str, value: float) -> float:
    low, high = ARX5_JOINT_LIMITS_RAD[name]
    return float(min(max(float(value), low), high))


def _pose_score(
    look: Sequence[float], snapshots: Sequence[Mapping[str, Any]],
    chain: Any, spec: Mapping[str, Any],
) -> dict[str, Any]:
    q_map = {name: float(value) for name, value in zip(ARX5_ARM_JOINTS, look)}
    link6_in_base = _link6_in_base(chain, q_map)
    mount: CameraMount = spec["mount"]
    optics = spec["optics"]
    in_view = 0
    sizes = []
    for snap in snapshots:
        world_link6 = np.asarray(snap["world_base"], dtype=float) @ link6_in_base
        pos = world_link6[:3, 3]
        quat = _quat_xyzw_from_matrix(world_link6[:3, :3])
        cam_pos, cam_quat = camera_stills.camera_world_pose(
            tuple(float(v) for v in pos), quat, mount
        )
        if _in_view(snap["target_pos"], cam_pos, cam_quat, snap["resolution"], optics):
            in_view += 1
        sizes.append(
            _target_pixel_size(
                snap["target_pos"], snap["target_quat"], snap["target_size"],
                cam_pos, cam_quat, snap["resolution"], optics,
            )
        )
    n = len(snapshots)
    return {
        "episodes": n,
        "in_view": in_view,
        "in_view_rate": round(in_view / n, 6) if n else None,
        "min_px": round(min(sizes), 3) if sizes else None,
        "mean_px": round(float(np.mean(sizes)), 3) if sizes else None,
    }


def _propose_look_pose(
    skill: str, snapshots: Sequence[Mapping[str, Any]],
    chain: Any, spec: Mapping[str, Any],
) -> dict[str, Any]:
    cfg = spec["cfg"]
    key = _look_key(skill, cfg)
    current = [float(v) for v in cfg["look_poses"][key]]
    current_score = _pose_score(current, snapshots, chain, spec)
    def rank(score: Mapping[str, Any], offset: float) -> tuple[float, float, float, float]:
        return (
            float(score["in_view"]),
            float(score["min_px"] or 0.0),
            float(score["mean_px"] or 0.0),
            -float(offset),
        )

    best_look = current
    best_score = current_score
    best_rank = rank(current_score, 0.0)
    for d1 in LOOK_POSE_J1_OFFSETS:
        for d2 in LOOK_POSE_PITCH_OFFSETS:
            for d3 in LOOK_POSE_PITCH_OFFSETS:
                if d1 == 0.0 and d2 == 0.0 and d3 == 0.0:
                    continue
                cand = list(current)
                cand[0] = _clamp_joint("joint1", current[0] + d1)
                cand[1] = _clamp_joint("joint2", current[1] + d2)
                cand[2] = _clamp_joint("joint3", current[2] + d3)
                cand[3] = _clamp_joint("joint4", current[3] - (d2 + d3))
                score = _pose_score(cand, snapshots, chain, spec)
                cand_rank = rank(score, abs(d1) + abs(d2) + abs(d3))
                if cand_rank > best_rank:
                    best_look = cand
                    best_score = score
                    best_rank = cand_rank
    improved = (
        best_look != current
        and (
            best_score["in_view"] > current_score["in_view"]
            or (best_score["min_px"] or 0.0) > (current_score["min_px"] or 0.0) + 1e-6
        )
    )
    return {
        "look_key": key,
        "current_look_pose": current,
        "current_score": current_score,
        "proposed_look_pose": best_look if improved else None,
        "proposed_score": best_score if improved else None,
        "improves": bool(improved),
        "note": "start frames re-projected with FK on saved base poses; not re-simulated",
    }


def _empty_totals() -> dict[str, Any]:
    return {
        "episodes": 0, "steps": 0, "start_k": 0, "until_k": 0, "until_n": 0,
        "last_k": 0, "last_n": 0, "start_px": [],
    }


def _accumulate(totals: dict[str, Any], geo: Mapping[str, Any], rates: Mapping[str, Any]) -> None:
    totals["episodes"] += 1
    totals["steps"] += int(geo["T"])
    totals["start_k"] += int(rates["start_in_view"])
    totals["until_k"] += rates["until_k"]
    totals["until_n"] += rates["until_n"]
    totals["last_k"] += rates["last_k"]
    totals["last_n"] += rates["last_n"]
    totals["start_px"].append(rates["start_px"])


def _episode_note(
    episodes: int, successes: int, failures: int, summary: Mapping[str, Any] | None,
) -> str:
    if failures > 0:
        note = f"{episodes} saved ({successes} success, {failures} failure)"
    else:
        note = f"{successes} saved, successes only"
    if summary is not None:
        note += f"; summary: {summary['attempts']} attempts, {summary['failures']} failed"
        if failures == 0 and summary["failures"] > 0:
            note += " (failures not in HDF5)"
    return note


def evaluate_skill_body(
    body: str, skill: str, paths: Sequence[Path], spec: Mapping[str, Any],
    chain: Any, out_dir: Path,
) -> dict[str, Any]:
    if not paths:
        return {"status": "NOT RUN", "reason": "no saved episodes for this body and skill"}
    totals_all = _empty_totals()
    totals_ok = _empty_totals()
    summary_totals = {"attempts": 0, "successes": 0, "failures": 0}
    summary_seen = False
    bases: set[str] = set()
    labels: set[str] = set()
    snapshots: list[dict[str, Any]] = []
    strip_path: Path | None = None
    resolution = int(spec["resolution"])
    try:
        import h5py

        for path in paths:
            summary_path = path.with_suffix(".summary.json")
            if summary_path.is_file():
                try:
                    raw = json.loads(summary_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raw = None
                episodes_list = raw.get("episodes") if isinstance(raw, dict) else None
                if isinstance(episodes_list, list):
                    summary_seen = True
                    summary_totals["attempts"] += len(episodes_list)
                    for item in episodes_list:
                        ok = bool(item.get("success")) if isinstance(item, dict) else False
                        summary_totals["successes" if ok else "failures"] += 1
            with h5py.File(str(path), "r") as fh:
                data = fh.get("data", None)
                if data is None:
                    raise KeyError(f"{path} has no data group")
                for demo_key in sorted(data.keys()):
                    group = data[demo_key]
                    seed = int(group.attrs.get("seed", 0)) if "seed" in group.attrs else 0
                    geo = _episode_geometry(group, spec, seed, skill)
                    resolution = int(geo["resolution"])
                    bases.add(str(geo["target_size_basis"]))
                    labels.add(str(geo["target_size_label"]))
                    rates = _episode_rates(geo)
                    success = _episode_success(group)
                    _accumulate(totals_all, geo, rates)
                    if success:
                        _accumulate(totals_ok, geo, rates)
                    log6 = _pose_matrix(geo["link6_pos"][0], geo["link6_quat"][0])
                    q_cur = {name: float(geo["q_arm0"][i]) for i, name in enumerate(ARX5_ARM_JOINTS)}
                    link6_base_cur = _link6_in_base(chain, q_cur)
                    world_base = log6 @ np.linalg.inv(link6_base_cur)
                    snapshots.append(
                        {
                            "world_base": world_base,
                            "target_pos": geo["target_pos"][0],
                            "target_quat": geo["target_quat"][0],
                            "target_size": geo["target_size"],
                            "resolution": resolution,
                        }
                    )
                    if strip_path is None:
                        strip_name = f"{body}_{skill}_strip.png".replace("/", "_")
                        strip_path = _write_strip(group, geo, out_dir / "strips" / strip_name, spec["optics"])
        if totals_all["episodes"] == 0:
            raise ValueError("no episodes found in the saved HDF5 files")
    except Exception as exc:  # noqa: BLE001 - a bad/missing dataset marks the cell invalid/NOT RUN, never crashes
        status = FROZEN_CAMERA_STATUS if str(exc).startswith(FROZEN_CAMERA_STATUS) else "NOT RUN"
        return {
            "status": status,
            "reason": f"{type(exc).__name__}: {exc}",
            "paths": [str(p) for p in paths],
        }
    px_label = "INFERRED" if "INFERRED" in labels else "KNOWN"
    px_basis = "; ".join(sorted(bases))
    episodes = int(totals_all["episodes"])
    successes = int(totals_ok["episodes"])
    failures = episodes - successes
    summary = summary_totals if summary_seen else None
    metrics_all = _metrics_doc(totals_all, resolution, px_basis, px_label)
    metrics_ok = (
        _metrics_doc(totals_ok, resolution, px_basis, px_label) if successes > 0 else None
    )
    missed_all = [name for name, item in metrics_all.items() if not item["pass"]]
    missed_ok = (
        [name for name, item in metrics_ok.items() if not item["pass"]]
        if metrics_ok is not None else None
    )
    result: dict[str, Any] = {
        "status": "OK",
        "episodes": episodes,
        "episodes_saved": episodes,
        "episodes_success": successes,
        "episodes_failure": failures,
        "saved_includes_failures": bool(failures > 0),
        "summary": summary,
        "episodes_note": _episode_note(episodes, successes, failures, summary),
        "steps": int(totals_all["steps"]),
        "resolution": resolution,
        "metrics": metrics_all,
        "metrics_success_only": metrics_ok,
        "missed_goals": missed_all,
        "missed_goals_success_only": missed_ok,
        "pass": not missed_all,
        "pass_success_only": None if missed_ok is None else not missed_ok,
        "strip": str(strip_path) if strip_path is not None else None,
        "files": [str(p) for p in paths],
    }
    if missed_all:
        result["look_pose_proposal"] = _propose_look_pose(skill, snapshots, chain, spec)
    return result


def _fmt_rate(metrics: Mapping[str, Any], name: str) -> str:
    item = metrics[name]
    if item["rate"] is None:
        return f"0/{item['n']}"
    lo, hi = item["wilson_95"]
    return (
        f"{item['cases']}/{item['n']} = {100 * item['rate']:.2f}% "
        f"[{100 * lo:.2f}, {100 * hi:.2f}]"
    )


def _markdown_row(
    body: str, skill_label: str, metrics: Mapping[str, Any], passed: bool,
    missed: Sequence[str], episodes_note: str,
) -> str:
    px = metrics["smallest_target_at_start_px"]
    verdict = "yes" if passed else "no: " + ", ".join(missed)
    return (
        f"| {body} | {skill_label} | OK | {episodes_note} | "
        f"{_fmt_rate(metrics, 'target_in_view_at_start')} | "
        f"{_fmt_rate(metrics, 'target_in_view_until_5cm')} | "
        f"{_fmt_rate(metrics, 'both_fingertips_visible_last_10cm')} | "
        f"{px['min_px']} / {px['min_px_224']} ({px['label']}) | {verdict} |"
    )


def _markdown_table(doc: Mapping[str, Any]) -> str:
    camera_line = (
        f"Camera: `{doc['camera']['candidate']}` ({doc['camera']['resolution']} px), "
        "projection only (no occlusion by arm or gripper)."
    )
    lines = [
        "# Arm camera check",
        "",
        camera_line,
        "",
        (
            "| Body | Skill | Status | Episodes | Start in view | Until 5 cm | Tips last 10 cm | "
            "Min target px saved / @224 (basis) | Pass |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for body, skills in doc["table"].items():
        for skill, cell in skills.items():
            if cell["status"] != "OK":
                lines.append(f"| {body} | {skill} | {cell['status']} | - | - | - | - | - | - |")
                continue
            lines.append(
                _markdown_row(
                    body, skill, cell["metrics"], cell["pass"], cell["missed_goals"],
                    cell["episodes_note"],
                )
            )
            if cell["episodes_failure"] > 0 and cell.get("metrics_success_only") is not None:
                lines.append(
                    _markdown_row(
                        body, f"{skill} (success only)", cell["metrics_success_only"],
                        bool(cell["pass_success_only"]),
                        cell["missed_goals_success_only"] or [],
                        f"{cell['episodes_success']} saved successes",
                    )
                )
    lines += [
        "",
        (
            f"Pixel goal is >= 14 px in the saved image resolution (selected camera "
            f"`{doc['camera']['candidate']}` is {doc['camera']['resolution']} px); @224 is the same "
            "projected size scaled to a 224 px image. Basis KNOWN = object/asset spec, INFERRED = "
            "approximate box (cabinet asset not readable)."
        ),
        (
            "Episodes: the skill HDF5 holds successful episodes only unless a row states saved "
            "failures; summary.json failure counts are reported separately and are not in the HDF5 rates."
        ),
    ]
    return "\n".join(lines) + "\n"


def run_check(
    runs: Sequence[str | Path], out_dir: str | Path, bodies: Sequence[str],
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = camera_spec(config_path)
    chain = load_arx5_chain()
    entries, notes = _discover_runs(runs)
    table: dict[str, Any] = {}
    for body in bodies:
        table[body] = {}
        for skill in SKILLS:
            paths = _select_paths(entries, body, skill)
            table[body][skill] = evaluate_skill_body(body, skill, paths, spec, chain, out)
    doc = {
        "schema": 1,
        "camera": {
            "config": str(config_path or POLICY_CAMERA_CONFIG_PATH),
            "candidate": spec["name"],
            "parent_link": spec["parent_link"],
            "resolution": spec["resolution"],
            "mount": {
                "pos_xyz": list(spec["mount"].pos_xyz),
                "rot_xyzw": list(spec["mount"].rot_xyzw),
            },
            "optics": {
                "focal_length": spec["optics"]["focal_length"],
                "horizontal_aperture": spec["optics"]["horizontal_aperture"],
                "clipping_range": list(spec["optics"]["clipping_range"]),
            },
            "quat_w_convention": "Isaac Lab cam quat_w_world; converted world->ROS optical for projection",
        },
        "goals": GOALS,
        "definitions": {
            "step_distance": "distance between eef_link TCP and target centre (m)",
            "target_in_view": "target centre projects inside the image and within clipping range",
            "smallest_target_at_start_px": "larger projected side of the target box at step 0, saved image pixels; min_px_224 also recorded",
            "until_5cm": "steps before the hand first comes within 0.05 m of the target",
            "last_10cm": "steps with TCP-target distance <= 0.10 m up to and including the first closing command (gripper < 0; closest approach if none)",
            "occlusion": "not modelled; projection only",
            "failure_handling": "HDF5 episodes are evaluated as saved; when failed episodes are saved, metrics (all saved) and metrics_success_only are both reported; summary.json failures are reported separately",
            "target_pixel_basis": "saved image resolution is the goal basis (selected pi_wide_link6 = 384 px); min_px_224 is scaled for reference",
        },
        "runs": [str(Path(p)) for p in runs],
        "bodies": list(bodies),
        "table": table,
        "notes": notes,
        "limits": [
            "Projection only: arm, gripper and scene occlusion are not modelled.",
            "Counter pick target size uses the seed layout object; a runtime fallback object is not read from HDF5.",
            "Drawer handle size comes from the cabinet asset bbox when readable, otherwise the approximate box is marked INFERRED.",
        ],
    }
    json_path = out / "camera_check.json"
    json_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path = out / "camera_check.md"
    md_path.write_text(_markdown_table(doc), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path)}, sort_keys=True))
    for body in bodies:
        for skill in SKILLS:
            cell = table[body][skill]
            if cell["status"] == "OK":
                print(f"[camera_check] {body} {skill}: pass={cell['pass']} missed={cell['missed_goals']}")
            else:
                print(f"[camera_check] {body} {skill}: {cell['status']} ({cell['reason']})")
    return doc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", action="append", required=True,
                    help="result folders holding skill HDF5 files (repeatable)")
    ap.add_argument("--out", required=True, help="output folder for json, markdown and strips")
    ap.add_argument("--bodies", required=True, help="comma-separated body names")
    ap.add_argument("--config", default=None, help="policy camera yaml (default: selected policy camera)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    runs = [str(item) for group in args.runs for item in group]
    bodies = [b.strip() for b in str(args.bodies).split(",") if b.strip()]
    if not bodies:
        raise SystemExit("--bodies must list at least one body")
    run_check(runs, args.out, bodies, args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
