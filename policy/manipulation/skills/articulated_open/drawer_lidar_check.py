"""Box check for the drawer scene sensors and v4 behaviour in front of the cabinet (UNTESTED IN SIMULATOR).

Pure helpers are CPU-tested; run on the GPU box with isaaclab.sh -p (cameras enabled).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from policy.manipulation.skills.articulated_open import drawer_demo as dd

MIN_ENVS = 2  # the training environment cannot reset with a single robot
DEFAULT_OUT = "outputs/s26_status/drawer/lidar_check.json"


def max_abs_diff(a: Any, b: Any) -> float:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"shape mismatch {arr_a.shape} != {arr_b.shape}")
    finite = np.isfinite(arr_a) & np.isfinite(arr_b)
    if not finite.any():
        return 0.0
    return float(np.max(np.abs(arr_a[finite] - arr_b[finite])))


def changed_hits(hits_a: Any, hits_b: Any, *, min_delta_m: float = 0.01) -> dict[str, float]:
    """How many ray hits moved by more than ``min_delta_m`` between two frames."""
    a = np.asarray(hits_a, dtype=float)
    b = np.asarray(hits_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"hit shape mismatch {a.shape} != {b.shape}")
    fa = a.reshape(-1, 3)
    fb = b.reshape(-1, 3)
    both = np.isfinite(fa).all(axis=1) & np.isfinite(fb).all(axis=1)
    valid = np.isfinite(fa).all(axis=1) | np.isfinite(fb).all(axis=1)
    n_valid = int(valid.sum())
    if not both.any():
        return {"n_valid": n_valid, "n_changed": 0, "fraction": 0.0, "max_shift_m": 0.0, "median_shift_m": 0.0}
    shift = np.linalg.norm(fa[both] - fb[both], axis=1)
    changed = shift > float(min_delta_m)
    # A ray that hit nothing in one frame and something in the other also changed.
    one_sided = int((valid & ~both).sum())
    n_changed = int(changed.sum()) + one_sided
    return {
        "n_valid": n_valid,
        "n_changed": n_changed,
        "fraction": (n_changed / n_valid) if n_valid else 0.0,
        "max_shift_m": float(shift.max()) if shift.size else 0.0,
        "median_shift_m": float(np.median(shift)) if shift.size else 0.0,
    }


def summarize_height_scan(hits: Any, ground_z: float, *, min_height_m: float = 0.02) -> dict[str, Any]:
    arr = np.asarray(hits, dtype=float)
    pts = arr.reshape(-1, 3)
    finite = np.isfinite(pts).all(axis=1)
    z = pts[finite, 2] - float(ground_z)
    above = z > float(min_height_m)
    return {
        "n_cells": int(pts.shape[0]),
        "n_finite": int(finite.sum()),
        "n_above_ground": int(above.sum()),
        "max_height_m": float(z.max()) if z.size else 0.0,
        "median_height_m": float(np.median(z)) if z.size else 0.0,
        "ground_z": float(ground_z),
    }


def summarize_phase(fallen: list[bool], tilts_deg: list[float]) -> dict[str, Any]:
    n = len(fallen)
    falls = int(sum(bool(v) for v in fallen))
    return {
        "n_steps": n,
        "falls": falls,
        "fall_rate": (falls / n) if n else 0.0,
        "max_tilt_deg": float(max(tilts_deg)) if tilts_deg else 0.0,
        "mean_tilt_deg": float(np.mean(tilts_deg)) if tilts_deg else 0.0,
    }


def _wp_numpy(value: Any) -> np.ndarray:
    warp = sys.modules.get("warp")
    if warp is None:
        try:
            import warp as warp  # type: ignore[no-redef]
        except ImportError:
            warp = None
    if warp is not None and isinstance(value, warp.array):
        value = warp.to_torch(value)
    return _np(value)


def target_mesh_poses(sensor: Any) -> dict[str, list[dict[str, Any]]]:
    """Current mesh record poses of the first environment, keyed by raycast target expression."""
    targets = getattr(sensor, "_raycast_targets_cfg", None)
    widths = getattr(sensor, "_num_meshes_per_env", None)
    positions = getattr(sensor, "_mesh_positions_w", None)
    orientations = getattr(sensor, "_mesh_orientations_w", None)
    if not targets or not isinstance(widths, Mapping) or positions is None or orientations is None:
        return {}
    pos = _wp_numpy(positions).astype(float)
    ori = _wp_numpy(orientations).astype(float)
    if pos.ndim == 1:
        pos, ori = pos.reshape(1, -1, 3), ori.reshape(1, -1, 4)
    elif pos.ndim == 2:
        pos, ori = pos.reshape(pos.shape[0], -1, 3), ori.reshape(ori.shape[0], -1, 4)
    out: dict[str, list[dict[str, Any]]] = {}
    offset = 0
    for target in targets:
        expr = str(getattr(target, "prim_expr", ""))
        width = int(widths.get(expr, 0))
        records: list[dict[str, Any]] = []
        for k in range(width):
            p = pos[0, offset + k] if offset + k < pos.shape[1] else np.full(3, np.nan)
            q = ori[0, offset + k] if offset + k < ori.shape[1] else np.full(4, np.nan)
            if p.shape[0] == 3 and np.all(np.isfinite(p)) and float(np.linalg.norm(p)) < 1e6:
                records.append({
                    "position_m": [float(v) for v in p],
                    "orientation_xyzw": [float(v) for v in q[:4]],
                })
        out[expr] = records
        offset += width
    return out


def pose_delta(pose_a: Mapping[str, Any], pose_b: Mapping[str, Any]) -> dict[str, float]:
    """Translation (m) and rotation (deg) between two xyzw poses."""
    pa = np.asarray(pose_a["position_m"], dtype=float)
    pb = np.asarray(pose_b["position_m"], dtype=float)
    qa = dd.quat_normalize(pose_a["orientation_xyzw"])
    qb = dd.quat_normalize(pose_b["orientation_xyzw"])
    dot = abs(float(np.dot(qa, qb)))
    angle = 2.0 * math.acos(min(1.0, dot))
    return {
        "translation_m": float(np.linalg.norm(pa - pb)),
        "rotation_deg": float(math.degrees(angle)),
    }


def summarize_body_phase(
    root_positions: Any, fallen: list[bool], tilts_deg: list[float], nominal_height_m: float,
) -> dict[str, Any]:
    """Falls, horizontal base drift and height error of one stand/crouch phase."""
    base = summarize_phase(fallen, tilts_deg)
    arr = np.asarray(root_positions, dtype=float)
    if arr.size == 0:
        base.update({"max_base_drift_m": 0.0, "height_error_m": 0.0, "mean_height_m": None,
                     "min_height_m": None, "max_height_m": None, "nominal_height_m": float(nominal_height_m)})
        return base
    if arr.ndim == 2:
        arr = arr[:, None, :]
    drift = np.linalg.norm(arr[:, :, :2] - arr[:1, :, :2], axis=-1)
    height_err = np.abs(arr[:, :, 2] - float(nominal_height_m))
    base.update({
        "max_base_drift_m": float(drift.max()),
        "height_error_m": float(height_err.max()),
        "mean_height_m": float(arr[:, :, 2].mean()),
        "min_height_m": float(arr[:, :, 2].min()),
        "max_height_m": float(arr[:, :, 2].max()),
        "nominal_height_m": float(nominal_height_m),
    })
    return base


def body_check_failures(body_checks: Any, limits: Mapping[str, Any]) -> list[str]:
    """Name every body/phase that is upset or differs too much from the ground-only baseline."""
    reasons: list[str] = []
    if not isinstance(body_checks, Mapping) or not body_checks:
        return ["body check has no results"]
    max_falls = int(limits["max_falls"])
    max_drift = float(limits["max_base_drift_m"])
    max_height_err = float(limits["max_height_error_m"])
    max_drift_gap = float(limits["max_drift_vs_ground_only_m"])
    max_height_gap = float(limits["max_height_vs_ground_only_m"])
    for body, modes in body_checks.items():
        if not isinstance(modes, Mapping):
            reasons.append(f"{body}: body check missing")
            continue
        if modes.get("error"):
            reasons.append(f"{body}: check failed: {modes['error']}")
            continue
        multi = modes.get("multi_mesh")
        ground = modes.get("ground_only")
        if not isinstance(multi, Mapping) or not isinstance(ground, Mapping):
            reasons.append(f"{body}: both LiDAR modes are required for the body check")
            continue
        for mode_label, mode_data in (("multi_mesh", multi), ("ground_only", ground)):
            if mode_data.get("error"):
                reasons.append(f"{body} {mode_label}: check failed: {mode_data['error']}")
        for phase in ("stand", "crouch"):
            m = multi.get(phase)
            g = ground.get(phase)
            if not isinstance(m, Mapping) or not isinstance(g, Mapping):
                reasons.append(f"{body} {phase}: missing phase summary")
                continue
            if int(m["falls"]) > max_falls:
                reasons.append(f"{body} {phase}: falls={int(m['falls'])} > {max_falls} (multi_mesh)")
            if float(m["max_base_drift_m"]) > max_drift:
                reasons.append(
                    f"{body} {phase}: base drift {float(m['max_base_drift_m']):.3f} m > {max_drift:.3f} m"
                )
            if float(m["height_error_m"]) > max_height_err:
                reasons.append(
                    f"{body} {phase}: height error {float(m['height_error_m']):.3f} m > {max_height_err:.3f} m"
                )
            drift_gap = abs(float(m["max_base_drift_m"]) - float(g["max_base_drift_m"]))
            if drift_gap > max_drift_gap:
                reasons.append(
                    f"{body} {phase}: base drift differs from ground_only by {drift_gap:.3f} m > {max_drift_gap:.3f} m"
                )
            if m.get("mean_height_m") is not None and g.get("mean_height_m") is not None:
                height_gap = abs(float(m["mean_height_m"]) - float(g["mean_height_m"]))
                if height_gap > max_height_gap:
                    reasons.append(
                        f"{body} {phase}: height differs from ground_only by {height_gap:.3f} m > {max_height_gap:.3f} m"
                    )
    return reasons


def lidar_decision(
    *,
    comparison: Mapping[str, Any],
    cabinet_hits: Mapping[str, Any],
    drawer_open_hits: Mapping[str, Any],
    body_checks: Any = None,
    limits: Mapping[str, Any] | None = None,
    min_cabinet_rays: int | None = None,
    expected_rays: int | None = None,
    fallback_used: bool,
    fallback_reason: str,
    mode_requested: str,
    mode_current: str,
) -> dict[str, Any]:
    """Switch drawer jobs to ground_only unless enough rays hit the cabinet and both bodies stay steady."""
    lidar_cfg = dd.load_config()["lidar"]
    min_rays = int(lidar_cfg["min_cabinet_rays"] if min_cabinet_rays is None else min_cabinet_rays)
    want_rays = int(lidar_cfg["expected_rays"] if expected_rays is None else expected_rays)
    body_limits = lidar_cfg["body_check"] if limits is None else limits
    reasons: list[str] = []
    comparison_ok = (
        float(comparison["max_hit_diff_m"]) <= 0.01
        and float(comparison["max_depth_diff"]) <= 0.02
    )
    if not comparison_ok:
        reasons.append("floor readings differ from the training sensor")
    n_rays = int(cabinet_hits.get("n_rays", want_rays))
    n_hit = int(cabinet_hits.get("rays_hitting_cabinet", cabinet_hits.get("new_hits_with_cabinet", 0)))
    cabinet_ok = n_hit >= min_rays and n_rays == want_rays
    if n_rays != want_rays:
        reasons.append(f"ray count {n_rays} != expected {want_rays}")
    if n_hit < min_rays:
        reasons.append(f"cabinet rays {n_hit} of {n_rays} below {min_rays}")
    drawer_motion_ok = int(drawer_open_hits["n_changed"]) > 0
    if not drawer_motion_ok:
        reasons.append("opening the drawer changed no lidar rays")
    body_failures = body_check_failures(body_checks, body_limits)
    reasons.extend(body_failures)
    body_ok = not body_failures
    if fallback_used:
        reasons.insert(0, f"sensor build failed, fell back to ground_only: {fallback_reason}")
    use_ground_only = bool(
        fallback_used or not (comparison_ok and cabinet_ok and drawer_motion_ok and body_ok)
    )
    if str(mode_requested) == "ground_only":
        use_ground_only = True
        reasons.append("CERBERUS_DRAWER_LIDAR=ground_only requested")
    return {
        "lidar_mode": "ground_only" if use_ground_only else "multi_mesh",
        "use_ground_only": use_ground_only,
        "reasons": reasons,
        "checks": {
            "comparison_ok": comparison_ok,
            "cabinet_rays_ok": cabinet_ok,
            "drawer_moves_hits": drawer_motion_ok,
            "both_bodies_ok": body_ok,
        },
        "cabinet_rays": {"hits": n_hit, "total": n_rays, "min": min_rays},
        "sensor_class": "Mid360MultiMeshRayCaster" if not use_ground_only else "training Mid360RayCaster (fallback)",
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    try:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
    except ModuleNotFoundError:  # CPU dry run without Isaac Lab
        ap.add_argument("--headless", action="store_true", default=False)
        ap.add_argument("--enable_cameras", action="store_true", default=True)
    ap.add_argument("--body", default="")
    ap.add_argument("--bodies", default="")
    ap.add_argument("--checkpoint", action="append", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--rate-envs", type=int, default=4)
    ap.add_argument("--rate-steps", type=int, default=50)
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    ap.set_defaults(enable_cameras=True)
    return ap


def _body_plan(args: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    lidar = dd.load_config()["lidar"]
    default_bodies = [str(name) for name in lidar["bodies"]]
    bodies = [str(v) for v in str(getattr(args, "bodies", "") or "").split(",") if str(v).strip()]
    if not bodies:
        body = str(getattr(args, "body", "") or "").strip()
        bodies = [body] if body else default_bodies
    raw_ckpt = getattr(args, "checkpoint", None)
    entries = [raw_ckpt] if isinstance(raw_ckpt, str) else list(raw_ckpt or [])
    checkpoints: dict[str, str] = {}
    plain: list[str] = []
    for entry in entries:
        text = str(entry).strip()
        if not text:
            continue
        if "=" in text:
            name, path = text.split("=", 1)
            checkpoints[name.strip()] = path.strip()
        else:
            plain.append(text)
    for name, path in zip(bodies, plain):
        checkpoints.setdefault(name, path)
    return bodies, checkpoints


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    bodies, checkpoints = _body_plan(args)
    lidar = dd.load_config()["lidar"]
    return {
        "schema": "cerberus.articulated_open.drawer_lidar_check/1",
        "status": "DRY_RUN",
        "label": "UNTESTED IN SIMULATOR",
        "body": bodies[0],
        "bodies": bodies,
        "checkpoint": str(getattr(args, "checkpoint", "") or ""),
        "checkpoints": checkpoints,
        "out": str(args.out),
        "rate_envs": int(args.rate_envs),
        "rate_steps": int(args.rate_steps),
        "lidar_mode": dd.lidar_mode(),
        "lidar_target_list": dd.lidar_target_list(),
        "min_cabinet_rays": int(lidar["min_cabinet_rays"]),
        "expected_rays": int(lidar["expected_rays"]),
        "body_check_limits": dict(lidar["body_check"]),
        "checks": [
            "no-cabinet multi-mesh readings vs training sensor",
            "fixed-cursor cabinet ray hits and same-ray drawer-open motion",
            "cabinet body record pose vs cabinet root pose",
            "height scan under the cabinet",
            "both body cards stand 4 s and crouch 4 s with multi_mesh vs ground_only LiDAR",
            "multi-env step rate and memory",
        ],
    }


def _np(value: Any) -> np.ndarray:
    if hasattr(value, "torch") and not callable(value.torch):
        value = value.torch
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _hits(raw: Any, sensor: str) -> np.ndarray:
    return _np(raw.scene[sensor].data.ray_hits_w).astype(float)


def _reset(raw: Any) -> None:
    raw.reset()


def _action_dim(raw: Any) -> int:
    dim = getattr(raw, "action_dim", None)
    if dim is not None:
        return int(dim)
    space = getattr(raw, "single_action_space", None)
    return int(space.shape[0]) if space is not None else 18


def _step(raw: Any, actions: Any, zeros: int | None = None) -> None:
    import torch

    if zeros is not None:
        actions = torch.zeros((raw.num_envs, zeros), dtype=torch.float32, device=raw.device)
    raw.step(actions)


def _build_raw_env(common: Any, args: Any, num_envs: int, configure: Any) -> Any:
    launch_args = SimpleNamespace(seed=int(args.seed), device=str(args.device))
    _wrapped, raw = common.setup_whole_body_play(launch_args, num_envs, configure_cfg=configure)
    return raw


def run_live(args: argparse.Namespace, app: Any = None) -> int:
    del app
    import torch

    import policy.locomotion.eval.body_common as common
    from policy.manipulation.demo_collection import skill_env as demo_env
    from policy.manipulation.skills.articulated_open import drawer_demo

    out_path = Path(str(args.out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layout = drawer_demo.sample_layout(int(args.seed))
    lidar_cfg = drawer_demo.load_config()["lidar"]
    mode_var = str(lidar_cfg["mode_env_var"])
    bodies, checkpoints = _body_plan(args)
    original_mode = os.environ.get(mode_var)
    os.environ[mode_var] = "multi_mesh"
    results: dict[str, Any] = {
        **build_plan(args),
        "clearance": drawer_demo.clearance_report(),
        "status": "MEASURED",
        "label": "MEASURED in simulator (box check); pure helpers CPU-tested",
        "fallback_used": False,
        "fallback_reason": None,
        "lidar_mode_requested": str(original_mode or "multi_mesh"),
    }
    card = common.load_card(bodies[0])

    def base_configure(cfg: Any) -> None:
        if hasattr(common, "apply_card_config"):
            common.apply_card_config(cfg, card)
        for terrain in cfg.scene.terrain.terrain_generator.sub_terrains.values():
            terrain.apply_roughness = False

    def drawer_configure(include_cabinet: bool) -> Any:
        def _cfg(cfg: Any) -> None:
            base_configure(cfg)
            drawer_demo.configure_scene(cfg, [layout] * MIN_ENVS, include_cabinet=include_cabinet)

        return _cfg

    def _skill_args(body: str, checkpoint: str, out_file: Path) -> Any:
        return SimpleNamespace(
            skill="drawer", body=body, checkpoint=checkpoint, episodes=MIN_ENVS,
            seed_list="demos_smoke", variant="script", weight_estimator="off", command_guard="off",
            object_mass_kg=None, out=str(out_file), device=str(args.device), seed=int(args.seed),
            data_dir=None, run_inside=False, list_variants=False, dry_run=False, work_dir=None,
        )

    # ---- 1) training sensor vs multi-mesh sensor with cabinet targets absent ---------------------
    # Isaac Lab allows one simulation at a time: read each scene, then close it before the next.
    readings = {}
    for name, configure in (("training", base_configure), ("no_cabinet", drawer_configure(False))):
        raw = _build_raw_env(common, args, MIN_ENVS, configure)
        _reset(raw)
        for _ in range(5):
            _step(raw, None, zeros=_action_dim(raw))
        readings[name] = (
            _hits(raw, "mid360")[0].copy(),
            _np(raw._spherical_depth_gen.get_depth_image())[0].copy(),
            list(getattr(raw.scene["mid360"], "skipped_targets", [])),
        )
        raw.close()
    train_hits, train_depth, _ = readings["training"]
    no_cab_hits, no_cab_depth, skipped = readings["no_cabinet"]
    results["training_vs_no_cabinet"] = {
        "max_hit_diff_m": max_abs_diff(train_hits, no_cab_hits),
        "median_hit_diff_m": float(np.nanmedian(np.linalg.norm(
            np.nan_to_num(train_hits) - np.nan_to_num(no_cab_hits), axis=1))),
        "max_depth_diff": max_abs_diff(train_depth, no_cab_depth),
        "training_finite_hit_fraction": float(np.isfinite(train_hits).all(axis=1).mean()),
        "no_cabinet_finite_hit_fraction": float(np.isfinite(no_cab_hits).all(axis=1).mean()),
        "skipped_targets": skipped,
    }

    # ---- 2) the real drawer scene: cabinet hits, record pose, fallback switch ---------------------
    primary_args = _skill_args(
        bodies[0], checkpoints.get(bodies[0], ""), out_path.with_name("_drawer_lidar_check_tmp.hdf5")
    )

    def _real_env(env_args: Any) -> Any:
        return demo_env.RealSkillEnv(
            env_args, "drawer", [layout] * MIN_ENVS, drawer_demo.load_variant_config("script")
        )

    real_env = None
    try:
        try:
            real_env = _real_env(primary_args)
        except Exception as exc:  # noqa: BLE001 - fallback keeps the drawer job runnable
            traceback.print_exc()
            results["fallback_used"] = True
            results["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            os.environ[mode_var] = "ground_only"
            real_env = _real_env(primary_args)
        results["lidar_mode"] = drawer_demo.lidar_mode()
        states, ok = real_env.reset_and_settle()
        full_raw = real_env.raw_env
        ground_z = float(_np(full_raw.scene.env_origins)[0, 2])
        mid360 = full_raw.scene["mid360"]
        scan_gen = getattr(mid360, "_scan_generator", None)
        cursor = None
        cursor_value = None
        if scan_gen is not None and hasattr(scan_gen, "curr_start_index"):
            cursor = scan_gen.curr_start_index.clone()
            cursor_value = int(cursor[0].item()) if cursor.numel() else None

        def _refresh() -> np.ndarray:
            # Hold the scan cursor so every refresh casts the same ray directions.
            if cursor is not None and scan_gen is not None:
                scan_gen.curr_start_index[:] = cursor
            full_raw.sim.forward()
            full_raw.scene.update(dt=1.0)
            return _hits(full_raw, "mid360")[0].copy()

        closed_hits = _refresh()
        still = changed_hits(closed_hits, _refresh(), min_delta_m=0.01)
        scan = summarize_height_scan(closed_hits, ground_z)
        n_rays = int(closed_hits.shape[0])
        n_cabinet = int(scan["n_above_ground"])
        min_rays = int(lidar_cfg["min_cabinet_rays"])
        want_rays = int(lidar_cfg["expected_rays"])
        # The floor is flat here, so a hit above it can only be the cabinet or the drawer.
        results["cabinet_hits"] = {
            "n_rays": n_rays,
            "finite_hits_with_cabinet": scan["n_finite"],
            "rays_hitting_cabinet": n_cabinet,
            "min_cabinet_rays": min_rays,
            "expected_rays": want_rays,
            "pass": bool(n_cabinet >= min_rays and n_rays == want_rays),
            "pass_text": f"{n_cabinet} of {n_rays} rays hit the cabinet (need >= {min_rays} of {want_rays})",
            "rays_shifted_over_1cm": int(still["n_changed"]),
            "rays_changed_with_nothing_moved": int(still["n_changed"]),
            "fixed_cursor_start_index": cursor_value,
            "max_height_m": scan["max_height_m"],
        }
        results["height_scan_with_cabinet"] = summarize_height_scan(_hits(full_raw, "height_scanner")[0], ground_z)

        cabinet = full_raw.scene["cabinet"]
        root_pos = _np(cabinet.data.root_pos_w).astype(float).reshape(-1, 3)[0]
        root_quat = _np(cabinet.data.root_quat_w).astype(float).reshape(-1, 4)[0]
        root_pose = {"position_m": [float(v) for v in root_pos], "orientation_xyzw": [float(v) for v in root_quat]}
        mesh_poses = target_mesh_poses(mid360)
        sektion_records = []
        for expr, records in mesh_poses.items():
            if str(expr).rstrip("/").endswith("Cabinet/sektion"):
                sektion_records = records
                break
        if not sektion_records:
            for expr, records in mesh_poses.items():
                if "sektion" in str(expr).lower() and records:
                    sektion_records = records
                    break
        sektion_record = sektion_records[0] if sektion_records else None
        results["cabinet_pose_check"] = {
            "sektion_record_pose": sektion_record,
            "cabinet_root_pose": root_pose,
            "delta": pose_delta(sektion_record, root_pose) if sektion_record is not None else None,
            "n_sektion_records": len(sektion_records),
        }

        joint_ids, _names = cabinet.find_joints(["drawer_top_joint"], preserve_order=True)
        closed_jp = torch.as_tensor(_np(cabinet.data.joint_pos).astype(np.float32).copy(), device=full_raw.device)
        open_jp = closed_jp.clone()
        open_jp[:, int(joint_ids[0])] = 0.30
        ids = torch.arange(full_raw.num_envs, dtype=torch.long, device=full_raw.device)
        cabinet.write_joint_position_to_sim_index(position=open_jp, env_ids=ids)
        open_hits = _refresh()
        cabinet.write_joint_position_to_sim_index(position=closed_jp, env_ids=ids)
        results["skipped_targets_with_cabinet"] = list(getattr(mid360, "skipped_targets", []))
        results["drawer_open_hits"] = changed_hits(closed_hits, open_hits, min_delta_m=0.01)
    finally:
        if real_env is not None:
            try:
                real_env.close()
            except Exception:  # noqa: BLE001
                pass
        for leftover in (Path(primary_args.out), Path(primary_args.out).with_suffix(".summary.json")):
            leftover.unlink(missing_ok=True)

    # ---- 3) both bodies: stand and crouch with multi_mesh vs ground_only LiDAR -------------------
    body_cfg = lidar_cfg["body_check"]
    body_checks: dict[str, Any] = {}

    def _body_mode_run(body: str, mode: str, checkpoint: str) -> dict[str, Any]:
        os.environ[mode_var] = mode
        run_args = _skill_args(
            body, checkpoint, out_path.with_name(f"_drawer_lidar_check_{body}_{mode}.hdf5")
        )
        env = None
        try:
            env = _real_env(run_args)
            states, ok = env.reset_and_settle()
            setup_ok = bool(np.all(ok))
            look_pos = np.asarray(env.look_pos, dtype=float)
            look_quat = np.asarray(env.look_quat, dtype=float)
            nominal = float(env.nominal_height)
            step_dt = float(env.step_dt)

            def _cmd(pos: np.ndarray) -> Any:
                return SimpleNamespace(
                    hand_pos=pos, hand_quat=look_quat, gripper=1.0,
                    base_lin_vel=np.zeros(2), base_yaw_rate=0.0,
                )

            def _phase(states_in: list[dict[str, Any]], target_at: Any, steps: int):
                roots = [np.stack([np.asarray(s["root_pos_world"], dtype=float) for s in states_in])]
                fallen: list[bool] = [False] * len(states_in)
                tilts: list[float] = [
                    float(demo_env.tilt_deg_from_quat(np.asarray(s["root_quat_world"], dtype=float)))
                    for s in states_in
                ]
                current = states_in
                for k in range(steps):
                    current, step_fallen = env.step([_cmd(target_at(k))] * MIN_ENVS)
                    roots.append(np.stack([np.asarray(s["root_pos_world"], dtype=float) for s in current]))
                    fallen.extend(bool(v) for v in np.asarray(step_fallen).reshape(-1))
                    tilts.extend(
                        float(demo_env.tilt_deg_from_quat(np.asarray(s["root_quat_world"], dtype=float)))
                        for s in current
                    )
                return summarize_body_phase(np.stack(roots), fallen, tilts, nominal), current

            stand_steps = max(1, round(float(body_cfg["stand_s"]) / step_dt))
            crouch_steps = max(1, round(float(body_cfg["crouch_s"]) / step_dt))
            ramp_steps = min(crouch_steps, max(0, round(float(body_cfg["crouch_ramp_s"]) / step_dt)))
            offset = np.asarray(body_cfg["crouch_offset_m"], dtype=float)
            stand_summary, after_stand = _phase(states, lambda _k: look_pos, stand_steps)

            def _crouch_target(k: int) -> np.ndarray:
                frac = 1.0 if ramp_steps == 0 else min(1.0, (k + 1) / float(ramp_steps))
                return look_pos + offset * frac

            crouch_summary, _ = _phase(after_stand, _crouch_target, crouch_steps)
            return {
                "setup_ok": setup_ok,
                "step_dt": step_dt,
                "nominal_height_m": nominal,
                "stand": stand_summary,
                "crouch": crouch_summary,
            }
        except Exception as exc:  # noqa: BLE001 - a body problem must still write a ground_only decision
            traceback.print_exc()
            return {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
            for leftover in (Path(run_args.out), Path(run_args.out).with_suffix(".summary.json")):
                leftover.unlink(missing_ok=True)

    for body in bodies:
        checkpoint = checkpoints.get(body, "")
        body_checks[body] = {
            "multi_mesh": _body_mode_run(body, "multi_mesh", checkpoint),
            "ground_only": _body_mode_run(body, "ground_only", checkpoint),
        }
    if original_mode is None:
        os.environ.pop(mode_var, None)
    else:
        os.environ[mode_var] = original_mode

    decision = lidar_decision(
        comparison=results["training_vs_no_cabinet"],
        cabinet_hits=results["cabinet_hits"],
        drawer_open_hits=results["drawer_open_hits"],
        body_checks=body_checks,
        limits=body_cfg,
        min_cabinet_rays=int(lidar_cfg["min_cabinet_rays"]),
        expected_rays=int(lidar_cfg["expected_rays"]),
        fallback_used=bool(results["fallback_used"]),
        fallback_reason=str(results["fallback_reason"] or ""),
        mode_requested=str(results["lidar_mode_requested"]),
        mode_current=str(results["lidar_mode"]),
    )
    decision["result_file"] = str(out_path)
    status_file = drawer_demo.write_lidar_status(decision)
    decision["status_file"] = str(status_file)
    results["lidar_decision"] = decision
    results["lidar_mode"] = decision["lidar_mode"]
    results["body_checks"] = body_checks
    print(f"[drawer-lidar] cabinet rays: {results['cabinet_hits']['pass_text']}", flush=True)
    print(
        "[drawer-lidar] sektion record pose: "
        + json.dumps(results["cabinet_pose_check"]["sektion_record_pose"], sort_keys=True),
        flush=True,
    )
    print(
        "[drawer-lidar] cabinet root pose: "
        + json.dumps(results["cabinet_pose_check"]["cabinet_root_pose"], sort_keys=True),
        flush=True,
    )

    # ---- 4) step rate / memory with several robots ----------------------------------------------
    rate_envs = max(1, int(args.rate_envs))
    rate_raw = _build_raw_env(common, args, rate_envs, drawer_configure(True))
    _reset(rate_raw)
    zeros = torch.zeros((rate_envs, _action_dim(rate_raw)), dtype=torch.float32, device=rate_raw.device)
    warm = min(3, max(1, int(args.rate_steps)))
    for _ in range(warm):
        rate_raw.step(zeros)
    t0 = time.monotonic()
    for _ in range(int(args.rate_steps)):
        rate_raw.step(zeros)
    elapsed = time.monotonic() - t0
    n_steps = max(1, int(args.rate_steps))
    mem_mb = None
    if torch.cuda.is_available():
        try:
            mem_mb = float(torch.cuda.max_memory_allocated() / 1e6)
        except Exception:  # noqa: BLE001
            mem_mb = None
    results["rate"] = {
        "num_envs": rate_envs,
        "steps": n_steps,
        "wall_clock_s": round(elapsed, 4),
        "steps_per_s": float(rate_envs * n_steps / elapsed) if elapsed > 0 else None,
        "ms_per_step": float(1000.0 * elapsed / n_steps),
        "cuda_max_memory_mb": mem_mb,
    }
    rate_raw.close()

    results["status"] = "MEASURED"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(results, sort_keys=True), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, sort_keys=True))
        return 0
    from isaaclab.app import AppLauncher

    args.enable_cameras = True
    app = AppLauncher(args).app
    try:
        return run_live(args, app)
    except BaseException as exc:
        traceback.print_exc()  # closing the app ends the process, so print first
        sys.stderr.flush()
        payload = {
            "status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}",
            "lidar_mode": "ground_only",
            "use_ground_only": True,
            "reasons": [f"drawer LiDAR check crashed: {type(exc).__name__}: {exc}"],
        }
        try:
            payload["status_file"] = str(drawer_demo.write_lidar_status(payload))
            out_path = Path(str(args.out))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        os._exit(3)
    finally:
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
