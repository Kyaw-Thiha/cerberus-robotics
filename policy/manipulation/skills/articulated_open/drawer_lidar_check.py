"""Box check for the drawer scene sensors and v4 behaviour in front of the cabinet (UNTESTED IN SIMULATOR).

Pure helpers are CPU-tested; run on the GPU box with isaaclab.sh -p (cameras enabled).
"""

from __future__ import annotations

import argparse
import json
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


def lidar_decision(
    *,
    comparison: Mapping[str, Any],
    cabinet_hits: Mapping[str, Any],
    drawer_open_hits: Mapping[str, Any],
    fallback_used: bool,
    fallback_reason: str,
    mode_requested: str,
    mode_current: str,
) -> dict[str, Any]:
    """Switch drawer jobs to ground_only when any sensor check fails; name every reason."""
    reasons: list[str] = []
    comparison_ok = (
        float(comparison["max_hit_diff_m"]) <= 0.01
        and float(comparison["max_depth_diff"]) <= 0.02
    )
    if not comparison_ok:
        reasons.append(
            f"no-cabinet readings differ from training: max_hit_diff={float(comparison['max_hit_diff_m']):.4f} m, "
            f"max_depth_diff={float(comparison['max_depth_diff']):.4f}"
        )
    cabinet_ok = (int(cabinet_hits["new_hits_with_cabinet"]) + int(cabinet_hits["rays_shifted_over_1cm"])) > 0
    if not cabinet_ok:
        reasons.append("no rays hit the cabinet or drawer")
    drawer_motion_ok = int(drawer_open_hits["n_changed"]) > 0
    if not drawer_motion_ok:
        reasons.append("no ray hits moved when the drawer opened")
    if fallback_used:
        reasons.insert(0, f"sensor build failed, fell back to ground_only: {fallback_reason}")
    use_ground_only = bool(
        fallback_used or mode_current == "ground_only" or not (comparison_ok and cabinet_ok and drawer_motion_ok)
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
            "cabinet_visible": cabinet_ok,
            "drawer_moves_hits": drawer_motion_ok,
        },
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
    ap.add_argument("--body", default="go2_arx5_joint_body_v4")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--rate-envs", type=int, default=4)
    ap.add_argument("--rate-steps", type=int, default=50)
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    ap.set_defaults(enable_cameras=True)
    return ap


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema": "cerberus.articulated_open.drawer_lidar_check/1",
        "status": "DRY_RUN",
        "label": "UNTESTED IN SIMULATOR",
        "body": str(args.body),
        "checkpoint": str(args.checkpoint),
        "out": str(args.out),
        "rate_envs": int(args.rate_envs),
        "rate_steps": int(args.rate_steps),
        "lidar_mode": dd.lidar_mode(),
        "lidar_target_list": dd.lidar_target_list(),
        "checks": [
            "no-cabinet multi-mesh readings vs training sensor",
            "cabinet/drawer ray hits and drawer-open hit motion",
            "height scan under the cabinet",
            "v4 stand/crouch/slow walk in front of the cabinet",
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
    card = common.load_card(str(args.body))
    # An older status file must not decide what this check measures.
    os.environ.setdefault(str(dd.load_config()["lidar"]["mode_env_var"]), "multi_mesh")
    results: dict[str, Any] = {
        **build_plan(args),
        "clearance": drawer_demo.clearance_report(),
        "status": "MEASURED",
        "label": "MEASURED in simulator (box check); pure helpers CPU-tested",
        "fallback_used": False,
        "fallback_reason": None,
        "lidar_mode_requested": os.environ.get("CERBERUS_DRAWER_LIDAR", "multi_mesh"),
    }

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

    # ---- 2) the real drawer scene: cabinet and drawer hits, fallback switch ------------------------
    # The skill environment puts the cabinet in front of the robot; the plain scene leaves it out of range.
    real_args = SimpleNamespace(
        skill="drawer", body=str(args.body), checkpoint=str(args.checkpoint or ""), episodes=MIN_ENVS,
        seed_list="demos_smoke", variant="script", weight_estimator="off", command_guard="off",
        object_mass_kg=None, out=str(out_path.with_name("_drawer_lidar_check_tmp.hdf5")),
        device=str(args.device), seed=int(args.seed), data_dir=None, run_inside=False,
        list_variants=False, dry_run=False, work_dir=None,
    )

    def _real_env() -> Any:
        return demo_env.RealSkillEnv(
            real_args, "drawer", [layout] * MIN_ENVS, drawer_demo.load_variant_config("script")
        )

    try:
        real_env = _real_env()
    except Exception as exc:  # noqa: BLE001 - fallback keeps the drawer job runnable
        traceback.print_exc()
        results["fallback_used"] = True
        results["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        os.environ[str(dd.load_config()["lidar"]["mode_env_var"])] = "ground_only"
        real_env = _real_env()
    results["lidar_mode"] = drawer_demo.lidar_mode()
    states, ok = real_env.reset_and_settle()
    full_raw = real_env.raw_env
    ground_z = float(_np(full_raw.scene.env_origins)[0, 2])

    def _refresh() -> np.ndarray:
        # Longer than the sensor period, so the rays are cast again while the robot stays still.
        full_raw.sim.forward()
        full_raw.scene.update(dt=1.0)
        return _hits(full_raw, "mid360")[0].copy()

    closed_hits = _refresh()
    still = changed_hits(closed_hits, _refresh(), min_delta_m=0.01)
    scan = summarize_height_scan(closed_hits, ground_z)
    # The floor is flat here, so a hit above it can only be the cabinet or the drawer.
    results["cabinet_hits"] = {
        "n_rays": int(closed_hits.shape[0]),
        "finite_hits_with_cabinet": scan["n_finite"],
        "new_hits_with_cabinet": scan["n_above_ground"],
        "rays_shifted_over_1cm": 0,
        "max_height_m": scan["max_height_m"],
        "rays_changed_with_nothing_moved": still["n_changed"],
    }
    results["height_scan_with_cabinet"] = summarize_height_scan(_hits(full_raw, "height_scanner")[0], ground_z)

    cabinet = full_raw.scene["cabinet"]
    joint_ids, _names = cabinet.find_joints(["drawer_top_joint"], preserve_order=True)
    closed_jp = torch.as_tensor(_np(cabinet.data.joint_pos).astype(np.float32).copy(), device=full_raw.device)
    open_jp = closed_jp.clone()
    open_jp[:, int(joint_ids[0])] = 0.30
    ids = torch.arange(full_raw.num_envs, dtype=torch.long, device=full_raw.device)
    cabinet.write_joint_position_to_sim_index(position=open_jp, env_ids=ids)
    open_hits = _refresh()
    cabinet.write_joint_position_to_sim_index(position=closed_jp, env_ids=ids)
    results["skipped_targets_with_cabinet"] = list(getattr(full_raw.scene["mid360"], "skipped_targets", []))
    results["drawer_open_hits"] = changed_hits(closed_hits, open_hits, min_delta_m=0.01)

    decision = lidar_decision(
        comparison=results["training_vs_no_cabinet"],
        cabinet_hits=results["cabinet_hits"],
        drawer_open_hits=results["drawer_open_hits"],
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

    # ---- 3) the body in front of the cabinet: stand, crouch, slow walk ---------------------------
    body_results: dict[str, Any] = {"body": str(args.body), "phases": {}}
    try:
        states, ok = real_env.reset_and_settle()
        body_results["setup_ok"] = bool(np.all(ok))
        look_pos = np.asarray(real_env.look_pos, dtype=float)
        look_quat = np.asarray(real_env.look_quat, dtype=float)

        def _cmd(pos: np.ndarray, lin: np.ndarray | None = None) -> Any:
            return SimpleNamespace(
                hand_pos=pos, hand_quat=look_quat, gripper=1.0,
                base_lin_vel=np.zeros(2) if lin is None else np.asarray(lin, dtype=float),
                base_yaw_rate=0.0,
            )

        phases: dict[str, tuple[list[bool], list[float]]] = {
            "stand": ([], []), "crouch": ([], []), "slow_walk": ([], []),
        }
        state = states[0]

        def _run(name: str, pos: np.ndarray, lin: np.ndarray | None, steps: int) -> None:
            nonlocal state
            for _ in range(steps):
                step_states, fallen = real_env.step([_cmd(pos, lin)] * MIN_ENVS)
                state = step_states[0]
                tilt = float(demo_env.tilt_deg_from_quat(np.asarray(step_states[0]["root_quat_world"], dtype=float)))
                phases[name][0].append(bool(fallen[0]))
                phases[name][1].append(tilt)

        _run("stand", look_pos, None, 100)
        for k in range(1, 51):
            _run("crouch", look_pos + np.array([0.05, 0.0, -0.18]) * (k / 50.0), None, 1)
        _run("crouch", look_pos + np.array([0.05, 0.0, -0.18]), None, 50)
        for k in range(1, 51):
            _run("crouch", look_pos + np.array([0.05, 0.0, -0.18]) * (1.0 - k / 50.0), None, 1)
        _run("slow_walk", look_pos, np.array([0.0, 0.08]), 100)
        _run("slow_walk", look_pos, np.array([0.0, -0.08]), 100)
        for name, (fallen, tilts) in phases.items():
            body_results["phases"][name] = summarize_phase(fallen, tilts)
    except Exception as exc:  # noqa: BLE001 - a body or camera problem must not undo the sensor decision above
        traceback.print_exc()
        body_results["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            real_env.close()
        finally:
            Path(real_args.out).unlink(missing_ok=True)
            Path(real_args.out).with_suffix(".summary.json").unlink(missing_ok=True)
    results["v4_behaviour"] = body_results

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
