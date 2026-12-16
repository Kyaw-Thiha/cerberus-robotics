"""Ray-capsule arm blocking of the JEPLO 60x25 LiDAR depth image (INFERRED, CPU geometry only).

For every sampled reachable arm pose, transform the arm capsule set into the Go2 base frame and test each
ray segment (sensor origin to max range) against every capsule with a segment-segment distance. The
result is the fraction of rays/pixels blocked per pose and each pixel's blocking frequency over poses.

Everything here is a geometric estimate from the URDF/spec and mesh bounding boxes; it is NOT measured in
a simulator. Environment geometry (walls/floor) is ignored: a ray blocked by a wall before reaching the
arm would not see the arm, so real occlusion is <= this geometric bound.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.cerberus_description.go2_arx5_spec import (
    ARX5_FINGER_JOINT_ORIGINS_LINK6,
    ARX5_FINGER_SPECS,
)

DEFAULT_CONFIG_PATH = HERE / "config.yaml"
ARM_TASKS_DIR = HERE.parents[1] / "tasks" / "arm_aware_v2"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config {p} did not parse to a mapping")
    return data


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_reused_modules():
    """Load arm_kinematics and reachable_pose_set from file paths (avoid policy.locomotion's Isaac import)."""
    kin = _load_module("_al_arm_kinematics", ARM_TASKS_DIR / "arm_kinematics.py")
    rps = _load_module("_al_reachable_pose_set", ARM_TASKS_DIR / "reachable_pose_set.py")
    return kin, rps


def quat_wxyz_to_matrix(q: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Rotation matrix for a (w, x, y, z) quaternion (Lab 2.x / JEPLO convention)."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def spherical_slice_directions(pattern: dict[str, Any]) -> np.ndarray:
    """Unit ray directions in the sensor frame, row-major (vertical, horizontal), shape (V*H, 3)."""
    n_v = int(pattern["vertical_rays"])
    n_h = int(pattern["horizontal_rays"])
    v = np.deg2rad(np.linspace(float(pattern["vertical_fov_deg"][0]), float(pattern["vertical_fov_deg"][1]), n_v))
    h = np.deg2rad(np.linspace(float(pattern["horizontal_fov_deg"][0]), float(pattern["horizontal_fov_deg"][1]), n_h))
    vg, hg = np.meshgrid(v, h, indexing="ij")
    dirs = np.stack([np.cos(vg) * np.cos(hg), np.cos(vg) * np.sin(hg), np.sin(vg)], axis=-1)
    return dirs.reshape(n_v * n_h, 3)


def sensor_rays(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin_base_m (3,), directions_base (V*H, 3)) for the configured sensor and pattern."""
    sensor = config["sensor"]
    origin = np.asarray(sensor["origin_base_m"], dtype=float)
    rot = quat_wxyz_to_matrix(sensor["orientation_quat_wxyz"])
    dirs = spherical_slice_directions(config["pattern"]) @ rot.T
    return origin, dirs


def link_transforms(
    q: np.ndarray,
    kin,
    gripper_q: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """4x4 transforms of every arm link in the Go2 base frame for joint vector ``q`` (kin canonical order)."""
    q_arr = np.asarray(q, dtype=float)
    if q_arr.shape != (kin.N_DOF,):
        raise ValueError(f"expected joint vector shape ({kin.N_DOF},), got {q_arr.shape}")
    qmap = {name: float(q_arr[k]) for k, name in enumerate(kin.JOINT_NAMES)}
    t = np.eye(4)
    out: dict[str, np.ndarray] = {"base": t.copy()}
    for joint in kin.CHAIN:
        t = t @ kin._origin_matrix(joint)
        if joint.kind == "revolute":
            r = np.eye(4)
            r[:3, :3] = kin.axis_angle_matrix(np.asarray(joint.axis, dtype=float), qmap[joint.name])
            t = t @ r
        out[joint.child] = t.copy()
    gq = gripper_q or {"joint7": 0.0, "joint8": 0.0}
    t6 = out["link6"]
    for jn in ("joint7", "joint8"):
        fspec = ARX5_FINGER_SPECS[jn]
        origin = ARX5_FINGER_JOINT_ORIGINS_LINK6[jn]
        tf = np.eye(4)
        tf[:3, 3] = origin
        slide = np.eye(4)
        slide[:3, 3] = np.asarray(fspec.axis, dtype=float) * float(gq[jn])
        out[fspec.link] = t6 @ tf @ slide
    return out


def segment_segment_distances(
    origin: np.ndarray,
    ends: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """Distance from each segment ``[origin, ends[i]]`` to the fixed segment ``[a, b]``.

    ``origin`` and ``a``/``b`` are (3,), ``ends`` is (N, 3). Exact closest-point algorithm (clamped).
    """
    o = np.asarray(origin, dtype=float)
    p = np.asarray(ends, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"ends must have shape (N, 3), got {p.shape}")
    d1 = p - o
    d2 = b - a
    r = o - a
    a_dot = np.einsum("ij,ij->i", d1, d1)
    e_dot = float(d2 @ d2)
    if e_dot < 1e-18:
        t = np.clip(d1 @ (a - o) / np.maximum(a_dot, 1e-18), 0.0, 1.0)
        closest = o + t[:, None] * d1
        return np.linalg.norm(closest - a, axis=1)
    f = float(d2 @ r)
    c = d1 @ r
    b_dot = d1 @ d2
    denom = a_dot * e_dot - b_dot**2
    safe = np.where(denom > 1e-12, denom, 1.0)
    s = np.where(denom > 1e-12, (b_dot * f - c * e_dot) / safe, 0.0)
    s = np.clip(s, 0.0, 1.0)
    t = (b_dot * s + f) / e_dot
    s = np.where(
        t < 0.0,
        np.clip(-c / np.maximum(a_dot, 1e-18), 0.0, 1.0),
        np.where(t > 1.0, np.clip((b_dot - c) / np.maximum(a_dot, 1e-18), 0.0, 1.0), s),
    )
    t = np.clip(t, 0.0, 1.0)
    c1 = o + s[:, None] * d1
    c2 = a + t[:, None] * d2
    return np.linalg.norm(c1 - c2, axis=1)


def ray_capsule_hits(
    origin: np.ndarray,
    directions: np.ndarray,
    max_range_m: float,
    a: np.ndarray,
    b: np.ndarray,
    radius_m: float,
) -> np.ndarray:
    """Boolean mask: which rays (origin to origin + max_range * dir) intersect the capsule ``(a, b, r)``."""
    dirs = np.asarray(directions, dtype=float)
    norms = np.linalg.norm(dirs, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("ray directions must be non-zero")
    unit = dirs / norms[:, None]
    ends = np.asarray(origin, dtype=float) + float(max_range_m) * unit
    return segment_segment_distances(origin, ends, a, b) <= float(radius_m)


def pose_capsule_segments(
    q: np.ndarray,
    capsules: list[dict[str, Any]],
    kin,
    gripper_q: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Capsule endpoints in base frame for one pose: returns (starts (C,3), ends (C,3), radii (C,))."""
    transforms = link_transforms(q, kin, gripper_q)
    n = len(capsules)
    starts = np.empty((n, 3), dtype=float)
    ends = np.empty((n, 3), dtype=float)
    radii = np.empty(n, dtype=float)
    for i, cap in enumerate(capsules):
        t = transforms[cap["link"]]
        rot, pos = t[:3, :3], t[:3, 3]
        starts[i] = rot @ np.asarray(cap["p0"], dtype=float) + pos
        ends[i] = rot @ np.asarray(cap["p1"], dtype=float) + pos
        radii[i] = float(cap["radius_m"])
    return starts, ends, radii


def blocking_matrix(
    poses: np.ndarray,
    config: dict[str, Any],
    kin=None,
) -> np.ndarray:
    """Boolean (n_poses, n_rays) matrix: True where the ray hits any arm capsule in that pose."""
    if kin is None:
        kin, _ = load_reused_modules()
    origin, dirs = sensor_rays(config)
    max_range = float(config["pattern"]["max_range_m"])
    gripper_q = {"joint7": float(config["gripper"]["joint7_m"]), "joint8": float(config["gripper"]["joint8_m"])}
    capsules = config["capsules"]
    pose_arr = np.asarray(poses, dtype=float)
    if pose_arr.ndim != 2 or pose_arr.shape[1] != kin.N_DOF:
        raise ValueError(f"poses must have shape (N, {kin.N_DOF}), got {pose_arr.shape}")
    hits = np.zeros((pose_arr.shape[0], dirs.shape[0]), dtype=bool)
    for i, q in enumerate(pose_arr):
        starts, ends, radii = pose_capsule_segments(q, capsules, kin, gripper_q)
        for j in range(len(capsules)):
            hits[i] |= ray_capsule_hits(origin, dirs, max_range, starts[j], ends[j], radii[j])
    return hits


def blocked_pixel_mask(frequency: np.ndarray, threshold: float) -> np.ndarray:
    """Fixed pixel mask: pixels whose blocking frequency (mean over poses) is >= threshold."""
    freq = np.asarray(frequency, dtype=float)
    if freq.ndim != 2:
        raise ValueError(f"frequency must be a 2-D (V, H) array, got shape {freq.shape}")
    thr = float(threshold)
    if not math.isfinite(thr) or thr < 0.0 or thr > 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    return freq >= thr


def summarize_blocking(hits: np.ndarray) -> dict[str, Any]:
    """Summary numbers from a (n_poses, n_rays) boolean hitting matrix."""
    matrix = np.asarray(hits, dtype=bool)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"hits must be a non-empty 2-D matrix, got {matrix.shape}")
    per_pose = matrix.mean(axis=1)
    return {
        "n_poses": int(matrix.shape[0]),
        "n_rays": int(matrix.shape[1]),
        "rays_blocked_fraction_mean": float(per_pose.mean()),
        "rays_blocked_fraction_p95": float(np.percentile(per_pose, 95)),
        "rays_blocked_fraction_max": float(per_pose.max()),
        "rays_blocked_fraction_median": float(np.median(per_pose)),
        "pose_fraction_any_blocked": float((per_pose > 0.0).mean()),
        "pose_fraction_over_5pct_blocked": float((per_pose > 0.05).mean()),
        "pose_fraction_over_10pct_blocked": float((per_pose > 0.10).mean()),
        "pose_fraction_over_50pct_blocked": float((per_pose > 0.50).mean()),
    }


def sample_reachable_poses(rps_config_path: str | Path | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the v2 reachable pose set with the existing sampler (contact check NOT RUN)."""
    _, rps = load_reused_modules()
    cfg = rps.load_config(rps_config_path)
    result = rps.build_reachable_pose_set(cfg, contact_check=None)
    return np.asarray(result["poses"], dtype=float), result["manifest"]


def analyze_blocking(
    config: dict[str, Any],
    poses: np.ndarray | None = None,
    kin=None,
) -> dict[str, Any]:
    """Full analysis: per-pose hits, per-pixel frequency, summary and mask at the config threshold."""
    if poses is None:
        poses, pose_manifest = sample_reachable_poses()
    else:
        pose_manifest = None
    hits = blocking_matrix(poses, config, kin=kin)
    n_v = int(config["pattern"]["vertical_rays"])
    n_h = int(config["pattern"]["horizontal_rays"])
    per_pose = hits.mean(axis=1)
    pixel_freq = hits.mean(axis=0).reshape(n_v, n_h)
    threshold = float(config["mask"]["threshold"])
    mask = blocked_pixel_mask(pixel_freq, threshold)
    stats = summarize_blocking(hits)
    stats["masked_pixels_at_threshold"] = int(mask.sum())
    stats["mask_threshold"] = threshold
    stats["pixel_frequency_min"] = float(pixel_freq.min())
    stats["pixel_frequency_max"] = float(pixel_freq.max())
    out: dict[str, Any] = {
        "label": str(config.get("label", "INFERRED (CPU geometry)")),
        "stats": stats,
        "per_pose_blocked_fraction": per_pose,
        "pixel_blocking_frequency": pixel_freq,
        "mask": mask,
        "pose_manifest": pose_manifest,
    }
    return out


def write_heatmap_png(frequency: np.ndarray, path: str | Path, threshold: float | None = None) -> Path:
    """Save the per-pixel blocking frequency heatmap as a small PNG (matplotlib, CPU)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - only when matplotlib is absent
        raise RuntimeError("matplotlib is required to write the heatmap PNG") from exc
    freq = np.asarray(frequency, dtype=float)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 2.4), dpi=110)
    im = ax.imshow(freq, aspect="auto", origin="upper", vmin=0.0, vmax=max(float(freq.max()), 1e-6), cmap="inferno")
    ax.set_xlabel("horizontal ray index (60, -60..+60 deg)")
    ax.set_ylabel("vertical ray index (25)")
    ax.set_title("Arm blocking frequency per ray (INFERRED geometry)", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    if threshold is not None:
        ax.text(0.99, 0.02, f"mask threshold {threshold:g} -> {(freq >= threshold).sum()} px",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="white")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arm LiDAR blocking analysis (INFERRED, CPU geometry).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--heatmap", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="print the summary JSON")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    result = analyze_blocking(config)
    if args.heatmap is not None:
        write_heatmap_png(result["pixel_blocking_frequency"], args.heatmap, float(config["mask"]["threshold"]))
    summary = {"label": result["label"], "stats": result["stats"]}
    if result["pose_manifest"] is not None:
        summary["pose_counts"] = result["pose_manifest"]["counts"]
        summary["contact_check"] = result["pose_manifest"]["contact_check"]
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
