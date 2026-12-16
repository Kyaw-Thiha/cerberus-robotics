"""Reachable arm-pose set for the arm-aware v2 leg policy (pure numpy + yaml).

Implements the QuadArm-VLA Appendix D pipeline shape with a numpy-only low-discrepancy sampler:
1. low-discrepancy samples over NARROWED ARX5 joint ranges (the ranges are validated against our own
   ``ARX5_JOINT_LIMITS_RAD`` from ``common/cerberus_description/go2_arx5_spec.py``; QuadArm's joint numbers
   are never used);
2. keep poses whose TCP (``eef_link``) is inside a configurable workspace box (Go2 base frame);
3. optional contact-rejection hook ``contact_check(q_batch) -> keep_mask`` (the GPU run fills it; rejecting
   contact > 1 N is the intended GPU implementation).  ``None`` skips the step and the manifest records
   ``contact_check: "NOT RUN"``.  When a hook is passed the manifest records ``"RUN"`` and the kept count;
4. a joint-space perturbation (Gaussian, clipped to the narrowed ranges);
5. density filter: a 3-D TCP grid with at most ``max_per_cell`` kept poses per cell (applied after the
   perturbation so the final output respects the cap);
6. a ``resample_interval_s`` range (3-6 s) sampler for env scheduling (stored alongside the poses).

SAMPLER NOTE: scipy is not available on the preparation laptop.  This module implements a randomized
Halton sequence (first six prime bases, Cranley-Patterson shift from the seed) as a documented substitute
for Sobol; the manifest labels it ``sampler_implemented: "halton_randomized"`` and keeps the config's
``sampler`` value (``halton_randomized``).  Do not call it Sobol.

Output: ``npz`` (poses, ee_positions, resample_intervals_s) + JSON manifest with seeds and limits used.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).with_name("configs") / "arm_aware_v2.yaml"
_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CAPSULE_CONFIG_PATH = "policy/locomotion/analysis/arm_lidar_blocking/config.yaml"
_PRIMES = (2, 3, 5, 7, 11, 13)

_BLOCKING_MODULE = None


def _load_blocking_module():
    """Load the non-GPL arm capsule geometry module (blocking.py) by file path (cached)."""
    global _BLOCKING_MODULE
    if _BLOCKING_MODULE is None:
        path = _REPO_ROOT / "policy/locomotion/analysis/arm_lidar_blocking/blocking.py"
        spec = importlib.util.spec_from_file_location("_arm_lidar_blocking_for_pose_set", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _BLOCKING_MODULE = module
    return _BLOCKING_MODULE


def _resolve_repo_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def _load_capsule_config(path: str | Path | None = None) -> dict[str, Any]:
    p = _resolve_repo_path(path or DEFAULT_CAPSULE_CONFIG_PATH)
    if not p.is_file():
        raise FileNotFoundError(f"arm capsule config not found: {p}")
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not data.get("capsules"):
        raise ValueError(f"capsule config {p} must contain a non-empty 'capsules' list")
    return data


def _segments_aabb_min_distance(starts: np.ndarray, ends: np.ndarray, box_min: np.ndarray, box_max: np.ndarray) -> np.ndarray:
    """Minimum Euclidean distance from each segment ``starts[i]->ends[i]`` to an axis-aligned box.

    Vectorized golden/ternary search over the segment parameter ``t in [0, 1]``; the squared distance
    from a point to a convex box is convex in ``t``, so ternary search finds the global minimum.
    ``starts``/``ends`` have shape ``(..., 3)``; returns ``...`` distances.
    """
    p0 = np.asarray(starts, dtype=float)
    p1 = np.asarray(ends, dtype=float)
    if p0.shape != p1.shape or p0.shape[-1] != 3:
        raise ValueError(f"starts/ends must share shape (..., 3), got {p0.shape} and {p1.shape}")
    d = p1 - p0
    lo = np.zeros(p0.shape[:-1], dtype=float)
    hi = np.ones(p0.shape[:-1], dtype=float)

    def _dist2(t):
        pt = p0 + t[..., None] * d
        clamped = np.clip(pt, box_min, box_max)
        diff = pt - clamped
        return np.einsum("...i,...i->...", diff, diff)

    for _ in range(48):
        third = (hi - lo) / 3.0
        m1 = lo + third
        m2 = hi - third
        left = _dist2(m1) <= _dist2(m2)
        hi = np.where(left, m2, hi)
        lo = np.where(left, lo, m1)
    t_mid = (lo + hi) / 2.0
    return np.sqrt(np.maximum(_dist2(t_mid), 0.0))


def capsule_trunk_overlap_mask(
    poses: np.ndarray,
    config: Mapping[str, Any],
    *,
    kin: Any | None = None,
) -> np.ndarray:
    """Boolean mask of poses whose arm capsules overlap the Go2 trunk box (True = reject).

    INFERRED CPU kinematic filter: self-collision is disabled on the fused GO2_ARX5 USD, so the GPU
    contact hook cannot reject arm/trunk overlaps.  Uses the arm capsules from
    ``policy/locomotion/analysis/arm_lidar_blocking/config.yaml`` (same geometry as the occlusion
    mask) and the trunk collision box from the embodiment description (URDF base link
    ``0.3762 x 0.0935 x 0.114`` m, centre at the base origin; ``base_link``/mount excluded because
    the arm mount sits on the trunk by construction).  A pose overlaps when any selected capsule's
    segment-to-box minimum distance is ``<= radius_m + clearance_m`` (thresholds from the YAML
    ``reachable_pose_set.self_collision_filter`` block).
    """
    pose_arr = np.asarray(poses, dtype=float)
    if pose_arr.ndim != 2:
        raise ValueError(f"poses must have shape (N, 6), got {pose_arr.shape}")
    n_poses = pose_arr.shape[0]
    filter_cfg = dict(config["reachable_pose_set"].get("self_collision_filter") or {})
    if not bool(filter_cfg.get("enabled", False)):
        return np.zeros(n_poses, dtype=bool)
    kin = kin or _load_arm_kinematics()
    if pose_arr.shape[1] != kin.N_DOF:
        raise ValueError(f"poses must have shape (N, {kin.N_DOF}), got {pose_arr.shape}")
    if n_poses == 0:
        return np.zeros(0, dtype=bool)

    size = np.asarray(filter_cfg["trunk_box_size_m"], dtype=float)
    center = np.asarray(filter_cfg.get("trunk_box_center_m", (0.0, 0.0, 0.0)), dtype=float)
    if size.shape != (3,) or np.any(size <= 0.0):
        raise ValueError(f"trunk_box_size_m must be 3 positive values, got {filter_cfg['trunk_box_size_m']}")
    if center.shape != (3,):
        raise ValueError(f"trunk_box_center_m must be 3 values, got {filter_cfg.get('trunk_box_center_m')}")
    clearance = float(filter_cfg.get("clearance_m", 0.0))
    if not np.isfinite(clearance) or clearance < 0.0:
        raise ValueError(f"self_collision_filter.clearance_m must be >= 0, got {clearance}")
    excluded = {str(link) for link in filter_cfg.get("excluded_links", ("base_link",))}
    box_min = center - size / 2.0
    box_max = center + size / 2.0

    capsule_cfg = _load_capsule_config(filter_cfg.get("capsule_config_path", DEFAULT_CAPSULE_CONFIG_PATH))
    capsules = list(capsule_cfg["capsules"])
    gripper_cfg = capsule_cfg.get("gripper", {})
    gripper_q = {
        "joint7": float(gripper_cfg["joint7_m"]),
        "joint8": float(gripper_cfg["joint8_m"]),
    }
    selected = [i for i, cap in enumerate(capsules) if str(cap["link"]) not in excluded]
    if not selected:
        raise ValueError("self_collision_filter excluded every arm capsule")
    blocking = _load_blocking_module()
    overlap = np.zeros(n_poses, dtype=bool)
    for i, q in enumerate(pose_arr):
        starts, ends, radii = blocking.pose_capsule_segments(q, capsules, kin, gripper_q)
        s = starts[selected]
        e = ends[selected]
        r = radii[selected]
        dists = _segments_aabb_min_distance(s, e, box_min, box_max)
        overlap[i] = bool(np.any(dists <= r + clearance))
    return overlap


def _load_arm_kinematics():
    """Load the sibling pure module without importing ``policy.locomotion`` (which needs Isaac)."""
    try:
        from . import arm_kinematics  # type: ignore

        return arm_kinematics
    except Exception:  # noqa: BLE001 - file-path load for CPU tests / standalone use
        path = Path(__file__).with_name("arm_kinematics.py")
        spec = importlib.util.spec_from_file_location("_arm_kinematics_for_poses", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else CONFIG_PATH
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config {p} did not parse to a mapping")
    return data


def _radical_inverse(index: int, base: int) -> float:
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def halton_sequence(count: int, dim: int, start_index: int = 1) -> np.ndarray:
    """Van der Corput/Halton sequence ``(count, dim)`` in ``[0, 1)`` (documented Sobol substitute)."""
    if count < 0 or dim <= 0 or dim > len(_PRIMES):
        raise ValueError(f"unsupported Halton request count={count}, dim={dim}")
    out = np.empty((count, dim), dtype=float)
    for d in range(dim):
        base = _PRIMES[d]
        for i in range(count):
            out[i, d] = _radical_inverse(start_index + i, base)
    return out


def low_discrepancy_samples(count: int, dim: int, seed: int = 0) -> np.ndarray:
    """Randomized Halton samples in ``[0, 1)**dim``; deterministic for a given ``(count, dim, seed)``."""
    base = halton_sequence(count, dim, start_index=1)
    rng = np.random.default_rng(int(seed))
    shift = rng.random(dim)
    return (base + shift) % 1.0


def narrowed_ranges_from_config(
    config: Mapping[str, Any], kin: Any | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    """Read name-keyed narrowed ranges and validate them against the spec limits.

    Returns ``(low, high, by_name)`` in canonical ``JOINT_NAMES`` order.  Any range outside
    ``ARX5_JOINT_LIMITS_RAD`` raises ValueError.
    """
    kin = kin or _load_arm_kinematics()
    rps = config["reachable_pose_set"]
    by_name_raw = rps["narrowed_joint_ranges"]
    missing = [n for n in kin.JOINT_NAMES if n not in by_name_raw]
    unknown = [n for n in by_name_raw if n not in kin.JOINT_NAMES]
    if missing or unknown:
        raise ValueError(f"narrowed_joint_ranges must be keyed by arm joint name: missing={missing}, unknown={unknown}")
    lows, highs = [], []
    by_name: dict[str, list[float]] = {}
    for name in kin.JOINT_NAMES:
        lo, hi = (float(v) for v in by_name_raw[name])
        spec_lo, spec_hi = (float(v) for v in kin.JOINT_LIMITS[name])
        if lo > hi:
            raise ValueError(f"narrowed range for {name} has low > high: {lo} > {hi}")
        if lo < spec_lo - 1e-12 or hi > spec_hi + 1e-12:
            raise ValueError(
                f"narrowed range for {name} {[lo, hi]} is outside ARX5 spec limits {[spec_lo, spec_hi]}"
            )
        lows.append(lo)
        highs.append(hi)
        by_name[name] = [lo, hi]
    return np.array(lows, dtype=float), np.array(highs, dtype=float), by_name


def workspace_contains(positions: np.ndarray, box: Mapping[str, Any]) -> np.ndarray:
    """Boolean mask of points inside the axis-aligned workspace box (x/y/z ranges)."""
    pos = np.asarray(positions, dtype=float)
    if pos.shape[-1] != 3:
        raise ValueError(f"positions must end in 3, got {pos.shape}")
    mask = np.ones(pos.shape[:-1], dtype=bool)
    for axis_idx, axis in enumerate(("x", "y", "z")):
        lo, hi = (float(v) for v in box[axis])
        if lo > hi:
            raise ValueError(f"workspace box {axis} has low > high")
        mask &= (pos[..., axis_idx] >= lo) & (pos[..., axis_idx] <= hi)
    return mask


def density_keep_mask(
    positions: np.ndarray,
    cell_size_m: Any,
    max_per_cell: int,
    max_keep: int | None = None,
) -> np.ndarray:
    """Deterministic sequential grid-cell cap.

    Iterates positions in order; a point is kept if its 3-D grid cell (``floor(pos / cell_size)``)
    currently holds fewer than ``max_per_cell`` kept points.  Stops keeping once ``max_keep`` is reached.
    """
    pos = np.asarray(positions, dtype=float)
    sizes = np.asarray(cell_size_m, dtype=float)
    if sizes.shape != (3,) or np.any(sizes <= 0.0):
        raise ValueError(f"cell_size_m must be 3 positive numbers, got {cell_size_m}")
    if int(max_per_cell) < 1:
        raise ValueError("max_per_cell must be >= 1")
    if max_keep is not None and int(max_keep) < 0:
        raise ValueError("max_keep must be >= 0")
    counts: dict[tuple[int, int, int], int] = {}
    keep = np.zeros(pos.shape[:-1], dtype=bool)
    kept = 0
    for i, p in enumerate(pos):
        if max_keep is not None and kept >= int(max_keep):
            break
        cell = tuple(int(v) for v in np.floor(p / sizes))
        c = counts.get(cell, 0)
        if c < int(max_per_cell):
            keep[i] = True
            counts[cell] = c + 1
            kept += 1
    return keep


def sample_resample_interval(rng: np.random.Generator, low: float = 3.0, high: float = 6.0) -> float:
    """One uniform resample interval in ``[low, high]`` seconds (default 3-6 s per QuadArm-VLA)."""
    if not (np.isfinite(low) and np.isfinite(high)) or low > high:
        raise ValueError(f"invalid resample interval bounds: {(low, high)}")
    return float(rng.uniform(float(low), float(high)))


def sample_resample_intervals(count: int, low: float = 3.0, high: float = 6.0, seed: int = 0) -> np.ndarray:
    """Deterministic array of ``count`` resample intervals in ``[low, high]`` seconds."""
    if count < 0 or low > high:
        raise ValueError("invalid count/bounds")
    rng = np.random.default_rng(int(seed) + 7919)
    return np.array([sample_resample_interval(rng, low, high) for _ in range(int(count))], dtype=float)


def build_reachable_pose_set(
    config: Mapping[str, Any],
    *,
    contact_check: Callable[[np.ndarray], np.ndarray] | None = None,
    seed: int | None = None,
    kin: Any | None = None,
) -> dict[str, Any]:
    """Run the sampling/filtering pipeline; returns ``poses, ee_positions, resample_intervals_s, manifest``."""
    kin = kin or _load_arm_kinematics()
    rps = config["reachable_pose_set"]
    seed = int(rps["seed"]) if seed is None else int(seed)
    low, high, narrowed_by_name = narrowed_ranges_from_config(config, kin)
    spec_limits = {name: [float(a), float(b)] for name, (a, b) in kin.JOINT_LIMITS.items()}
    box = rps["workspace_box"]

    n_candidates = int(rps["num_candidates"])
    n_target = int(rps["num_target"])
    if n_candidates < 1:
        raise ValueError("num_candidates must be >= 1")
    unit = low_discrepancy_samples(n_candidates, kin.N_DOF, seed=seed)
    q = low + unit * (high - low)
    # Numerical safety: keep strictly inside the narrowed ranges.
    q = np.clip(q, low, high)
    pos, _ = kin.forward_kinematics(q)

    mask = workspace_contains(pos, box)
    counts = {"candidates": n_candidates, "after_workspace": int(mask.sum())}
    q, pos = q[mask], pos[mask]

    contact_status = "NOT RUN"
    if contact_check is not None:
        if not callable(contact_check):
            raise TypeError("contact_check must be callable or None")
        keep_contact = np.asarray(contact_check(q.copy()), dtype=bool)
        if keep_contact.shape != (q.shape[0],):
            raise ValueError(f"contact_check must return shape ({q.shape[0]},), got {keep_contact.shape}")
        contact_status = "RUN"
        q, pos = q[keep_contact], pos[keep_contact]
        counts["after_contact"] = int(q.shape[0])
    else:
        counts["after_contact"] = int(q.shape[0])

    sigma = float(rps["perturbation_std_rad"])
    if sigma < 0.0:
        raise ValueError("perturbation_std_rad must be >= 0")
    if q.shape[0] and sigma > 0.0:
        rng = np.random.default_rng(seed + 1)
        q = q + rng.normal(0.0, sigma, size=q.shape)
        q = np.clip(q, low, high)
        pos, _ = kin.forward_kinematics(q)
        mask = workspace_contains(pos, box)
        q, pos = q[mask], pos[mask]
    counts["after_perturbation"] = int(q.shape[0])

    # CPU kinematic self-collision filter (arm capsules vs trunk box; self-collision is off on the
    # fused robot so the GPU contact hook alone cannot reject arm/trunk overlaps).
    sc_cfg = dict(rps.get("self_collision_filter") or {})
    if bool(sc_cfg.get("enabled", False)):
        overlap = capsule_trunk_overlap_mask(q, config, kin=kin)
        keep_clear = ~overlap
        rejected_self_collision = int(overlap.sum())
        q, pos = q[keep_clear], pos[keep_clear]
        counts["after_selfcollision"] = int(q.shape[0])
        self_collision_report = {
            "enabled": True,
            "status": "RUN",
            "rejected": rejected_self_collision,
            "capsule_config_path": str(sc_cfg.get("capsule_config_path", DEFAULT_CAPSULE_CONFIG_PATH)),
            "trunk_box_size_m": [float(v) for v in sc_cfg["trunk_box_size_m"]],
            "trunk_box_center_m": [float(v) for v in sc_cfg.get("trunk_box_center_m", (0.0, 0.0, 0.0))],
            "clearance_m": float(sc_cfg.get("clearance_m", 0.0)),
            "excluded_links": [str(v) for v in sc_cfg.get("excluded_links", ("base_link",))],
            "note": "INFERRED CPU capsule/AABB kinematic filter; self-collision is disabled on the fused USD",
        }
    else:
        counts["after_selfcollision"] = int(q.shape[0])
        self_collision_report = {"enabled": False, "status": "NOT RUN", "rejected": 0}

    cell = rps["density_cell_size_m"]
    max_per_cell = int(rps["max_per_cell"])
    keep_density = density_keep_mask(pos, cell, max_per_cell, max_keep=n_target)
    poses = q[keep_density]
    ee_positions = pos[keep_density]
    counts["after_density"] = int(poses.shape[0])
    counts["final"] = int(poses.shape[0])

    lo_rs, hi_rs = (float(v) for v in rps["resample_interval_s"])
    intervals = sample_resample_intervals(poses.shape[0], lo_rs, hi_rs, seed=seed)

    manifest = {
        "schema": "cerberus.arm_aware_v2.reachable_pose_set/1",
        "status": "CPU_PREP_NOT_RUN",
        "sampler_implemented": "halton_randomized",
        "sampler_note": "numpy-only randomized Halton; documented substitute for Sobol (scipy not available)",
        "seed": seed,
        "spec_limits_rad_by_name": spec_limits,
        "narrowed_ranges_rad_by_name": narrowed_by_name,
        "workspace_box_m": {k: [float(v) for v in box[k]] for k in ("x", "y", "z")},
        "density_cell_size_m": [float(v) for v in cell],
        "max_per_cell": max_per_cell,
        "perturbation_std_rad": sigma,
        "resample_interval_s_range": [lo_rs, hi_rs],
        "contact_check": contact_status,
        "contact_reject_threshold_n": float(rps.get("contact_reject_threshold_n", 1.0)),
        "contact_check_note": "None -> skipped (recorded NOT RUN); GPU run supplies the contact hook",
        "self_collision_filter": self_collision_report,
        "counts": counts,
        "config_path": str(CONFIG_PATH.name),
    }
    return {
        "poses": poses,
        "ee_positions": ee_positions,
        "resample_intervals_s": intervals,
        "manifest": manifest,
    }


def save_reachable_pose_set(out_dir: str | Path, result: Mapping[str, Any], name: str = "reachable_pose_set") -> tuple[Path, Path]:
    """Write ``<out_dir>/<name>.npz`` and ``<out_dir>/<name>.json``; returns their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{name}.npz"
    json_path = out / f"{name}.json"
    np.savez(
        npz_path,
        poses=np.asarray(result["poses"], dtype=float),
        ee_positions=np.asarray(result["ee_positions"], dtype=float),
        resample_intervals_s=np.asarray(result["resample_intervals_s"], dtype=float),
    )
    json_path.write_text(json.dumps(result["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return npz_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the arm-aware v2 reachable pose set (CPU, no sim).")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    result = build_reachable_pose_set(config, contact_check=None, seed=args.seed)
    npz_path, json_path = save_reachable_pose_set(args.out_dir, result)
    print(f"[reachable_pose_set] {npz_path} {json_path} counts={result['manifest']['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
