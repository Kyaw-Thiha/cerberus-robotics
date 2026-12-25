#!/usr/bin/env python3
"""Terrain test: 18 cells of stairs, boxes and rough ground on the deterministic test scene.

One simulator launch runs batches of cells; ``--dry-run`` is pure CPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_terrain_test_common", Path(__file__).with_name("body_common.py"))
_terrain_cfg = _load(
    "_terrain_test_scene",
    Path(__file__).resolve().parents[1] / "plugins/jeplo_lab3/env/terrain/eval_terrains_cfg.py",
)

SENSOR_SCRIPT = "terrain_test"
RESULT_KEYS = (
    "schema",
    "script",
    "status",
    "label",
    "simulator_status",
    "config_hash",
    "goals_met",
    "missed_goals",
    "bodies",
    "wall_clock_s",
)


def load_config() -> dict[str, Any]:
    return common.load_eval_config("terrain_test.yaml")


def parse_cell_names(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    items = [raw] if isinstance(raw, str) else list(raw)
    names = [part.strip() for item in items for part in str(item).split(",") if part.strip()]
    if not names:
        raise ValueError("--cells needs at least one cell name")
    if len(set(names)) != len(names):
        raise ValueError(f"--cells has duplicates: {names}")
    return names


def resolve_cells(cfg: dict[str, Any], *, cells: Any = None, n_override: int | None = None) -> list[dict[str, Any]]:
    """Selected cells in config order with their tile, seed, n and geometry."""
    raw_by_name = {str(c["name"]): c for c in cfg["cells"]}
    names = parse_cell_names(cells)
    if names is not None:
        unknown = [name for name in names if name not in raw_by_name]
        if unknown:
            raise ValueError(f"unknown cell name(s): {unknown}; known: {sorted(raw_by_name)}")
        chosen = [raw_by_name[name] for name in raw_by_name if name in set(names)]
    else:
        chosen = list(cfg["cells"])
    n = int(cfg["n_per_cell"]) if n_override is None else int(n_override)
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if n > int(cfg["max_envs"]):
        raise ValueError(f"n {n} exceeds max_envs {cfg['max_envs']}")
    specs = {c["name"]: c for c in _terrain_cfg.cell_specs()}
    out = []
    for raw in chosen:
        name = str(raw["name"])
        spec = specs[name]
        layout = _terrain_cfg.cell_layout(
            spec, float(cfg["speed_mps"]), float(cfg["time_factor"]), float(cfg["step_dt_s"])
        )
        out.append(
            {
                **spec,
                "seed": int(raw["seed"]),
                "n": n,
                "tile_spec": _terrain_cfg.tile_spec(spec["tile"]),
                **layout,
            }
        )
    return out


def cell_offsets(cell: dict[str, Any], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Seeded start offsets (same numbers for every body): position up to 0.2 m, yaw up to 10 deg."""
    rng = np.random.default_rng(int(cell["seed"]))
    n = int(cell["n"])
    max_pos = float(cfg["start_offset_m"])
    max_yaw = math.radians(float(cfg["start_yaw_offset_deg"]))
    return {
        "x": rng.uniform(-max_pos, max_pos, n),
        "y": rng.uniform(-max_pos, max_pos, n),
        "yaw": rng.uniform(-max_yaw, max_yaw, n),
    }


def start_poses(cell: dict[str, Any], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Cell-local start poses with offsets; identical for every body."""
    off = cell_offsets(cell, cfg)
    return {
        "x": float(cell["start_x_m"]) + off["x"],
        "y": float(cell["start_y_m"]) + off["y"],
        "yaw": float(cell["start_yaw_rad"]) + off["yaw"],
        "z": np.full(int(cell["n"]), float(cell["start_z_m"]) + 0.4),
    }


def steer_np(base_xy: np.ndarray, yaw: np.ndarray, target_xy: np.ndarray, speed: float, kp: float, max_rate: float):
    """Velocity towards the target in the base frame; yaw rate = clipped yaw error."""
    d = np.asarray(target_xy, dtype=np.float64) - np.asarray(base_xy, dtype=np.float64)
    dist = np.linalg.norm(d, axis=-1, keepdims=True)
    direction = d / np.maximum(dist, 1e-6)
    desired = np.arctan2(direction[..., 1], direction[..., 0])
    err = (desired - yaw + np.pi) % (2.0 * np.pi) - np.pi
    yaw_rate = np.clip(kp * err, -max_rate, max_rate)[..., None]
    vx_w, vy_w = speed * direction[..., 0], speed * direction[..., 1]
    c, s = np.cos(yaw), np.sin(yaw)
    lin = np.stack([c * vx_w + s * vy_w, -s * vx_w + c * vy_w], axis=-1)
    return lin, yaw_rate


def batch_cells_for(cfg: dict[str, Any], cells: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group selected cells into the configured batches, keeping only cells that are selected."""
    by_name = {c["name"]: c for c in cells}
    batches = []
    used = set()
    for names in cfg["batches"]:
        group = [by_name[name] for name in names if name in by_name]
        if group:
            batches.append(group)
            used.update(c["name"] for c in group)
    for cell in cells:
        if cell["name"] not in used:
            batches.append([cell])
    envs = max((sum(int(c["n"]) for c in group) for group in batches), default=0)
    if envs > int(cfg["max_envs"]):
        raise ValueError(f"largest batch needs {envs} envs > max_envs {cfg['max_envs']}")
    return batches


def _load_scene_module(
    env_cfg: Any,
    arm_mode: str = "reach",
    body_task_config: str | None = None,
) -> None:
    """Replace the flat play terrain generator with the deterministic 18-cell scene."""
    # The generator needs the module inside its package (relative imports), not the by-path copy.
    scene = importlib.import_module("policy.locomotion.plugins.jeplo_lab3.env.terrain.eval_terrains_cfg")
    env_cfg.scene.terrain.terrain_generator = scene.make_generator_cfg()
    from policy.interfaces.body_command import arm_mode as validate_arm_mode

    env_cfg.arm_mode = validate_arm_mode(arm_mode)
    if body_task_config:
        env_cfg.config_name = str(body_task_config)
        env_cfg.body_config = None
    cfg = load_config()
    env_cfg.episode_length_s = float(cfg["episode_length_s"])
    if hasattr(env_cfg, "max_episode_length"):
        sim_dt = float(getattr(getattr(env_cfg, "sim", None), "dt", 0.005))
        decimation = int(getattr(env_cfg, "decimation", 4))
        env_cfg.max_episode_length = int(round(env_cfg.episode_length_s / (sim_dt * decimation)))


def scene_configurer(cards: Sequence[dict[str, Any]]) -> Any:
    """Env config hook for the 18-cell scene with the arm mode these bodies were trained with."""
    wanted = {(body_arm_mode(card), str(card.get("task_config") or "") or None) for card in cards}
    if len({mode for mode, _task in wanted}) != 1:
        raise ValueError("bodies with different arm modes need separate runs")
    mode, task = sorted(wanted, key=str)[0]
    return lambda env_cfg: _load_scene_module(
        env_cfg, arm_mode=mode, body_task_config=task if mode == "lock" else None)


def body_arm_mode(card: dict[str, Any]) -> str:
    """Arm mode declared by the body card, falling back to its task config's ground.arm_mode."""
    from policy.interfaces.body_command import DEFAULT_ARM_MODE, arm_mode

    if card.get("arm_mode"):
        return arm_mode(card["arm_mode"])
    task_config = card.get("task_config")
    if task_config:
        try:
            cfg = common.task_config(str(task_config))
            ground = cfg.get("ground") or {}
            if ground.get("arm_mode"):
                return arm_mode(ground["arm_mode"])
        except Exception:  # noqa: BLE001 - v2.1 task config is not a whole-body ground config
            pass
    return DEFAULT_ARM_MODE


def _policy_path(args: argparse.Namespace) -> str:
    return str(getattr(args, "policy_path", None) or "student")


def _apply_time_args(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply --time-factor (absolute) or --time-multiplier (2.5 for the S25 extra-time launch) in place."""
    multiplier = float(getattr(args, "time_multiplier", 1.0) or 1.0)
    if multiplier <= 0.0:
        raise ValueError(f"time multiplier must be positive, got {multiplier}")
    absolute = getattr(args, "time_factor", None)
    if absolute is not None:
        factor = float(absolute)
        if factor <= 0.0:
            raise ValueError(f"time factor must be positive, got {factor}")
    else:
        factor = float(cfg["time_factor"]) * multiplier
    cfg["time_factor"] = factor
    return cfg


def _cell_origins(raw_env: Any, cells: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Tile-centre origins by cell name from the generator's terrain origins."""
    generator = getattr(getattr(raw_env, "_terrain", None), "terrain_generator_class", None)
    origins = getattr(generator, "terrain_origins", None)
    names = getattr(generator, "terrain_names", None)
    if origins is None or names is None:
        raise ValueError("env terrain generator must expose terrain_origins and terrain_names")
    origins_np = np.asarray(origins, dtype=np.float64)
    names_np = np.asarray(names).reshape(origins_np.shape[0], origins_np.shape[1], -1)[..., -1]
    out = {}
    for cell in cells:
        hits = np.argwhere(names_np[0] == cell["name"])
        if hits.size == 0:
            raise ValueError(f"cell {cell['name']!r} has no column in the terrain generator")
        out[cell["name"]] = origins_np[0, int(hits[0, 0]), :2]
    return out


def _place_root_pose(raw_env: Any, torch: Any, device: Any, positions: np.ndarray, yaws: np.ndarray) -> None:
    """Write root pose and zero velocity for every env (test start pose, same for every body)."""
    n = positions.shape[0]
    quat = np.zeros((n, 4), dtype=np.float32)
    quat[:, 2] = np.sin(0.5 * yaws)
    quat[:, 3] = np.cos(0.5 * yaws)
    pose = torch.as_tensor(np.concatenate([positions, quat], axis=1), dtype=torch.float32, device=device)
    vel = torch.zeros((n, 6), dtype=torch.float32, device=device)
    robot = raw_env._robot
    if hasattr(robot, "write_root_pose_to_sim_index"):
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=None)
        robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=None)
    else:
        robot.write_root_pose_to_sim(pose, env_ids=None)
        robot.write_root_velocity_to_sim(vel, env_ids=None)


def _lateral_guard(cell: dict[str, Any]) -> tuple[float, float, float] | None:
    """Obstacle x range and half width the base may not leave while crossing (posture-free)."""
    half = 0.5 * _terrain_cfg.BOX_WIDTH_M if cell["kind"] == "box" else 0.5 * _terrain_cfg.STAIR_WIDTH_M
    if cell["kind"] == "box":
        return -0.75, 0.75, half
    if cell["kind"] == "stairs":
        if cell["mode"] == "down":
            return _terrain_cfg.STAIRS_TOP_END_M, _terrain_cfg.STAIRS_END_M, half
        finish = _terrain_cfg.STAIRS_TOP_START_M + 0.8
        return _terrain_cfg.STAIRS_START_M, finish, half
    return None


def _cell_outcomes(cell: dict[str, Any], metrics: dict[str, Any], fall_step: np.ndarray, origin: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Per-episode success / fall / finish arrays and the active-sample mask for one cell."""
    n = int(cell["n"])
    limit = int(cell["steps"])
    dt = float(cfg["step_dt_s"])
    base_xy = np.asarray(metrics["base_xy"], dtype=np.float64)[:limit, :n, :]
    rel = base_xy - np.asarray(origin, dtype=np.float64)[None, None, :]
    fx, fy = float(cell["finish_x_m"]), float(cell["finish_y_m"])
    dx, dy = float(cell["finish_dir_x"]), float(cell["finish_dir_y"])
    signed = (rel[..., 0] - fx) * dx + (rel[..., 1] - fy) * dy
    off_tile = (np.abs(rel[..., 0]) > float(cfg["tile_half_size_m"])) | (
        np.abs(rel[..., 1]) > float(cfg["tile_half_size_m"])
    )
    fall_from_env = np.asarray(fall_step, dtype=np.int64)[:n]
    first_off = np.where(off_tile.any(axis=0), off_tile.argmax(axis=0), -1)
    first_fall = np.where(fall_from_env >= 0, fall_from_env, first_off)
    both = (fall_from_env >= 0) & (first_off >= 0)
    first_fall = np.where(both, np.minimum(fall_from_env, first_off), first_fall)
    first_fall = np.where(first_fall >= limit, -1, first_fall)
    fell = first_fall >= 0
    crossed = (signed > 0.0) & ~off_tile
    first_cross = np.where(crossed.any(axis=0), crossed.argmax(axis=0), -1)
    reached = (first_cross >= 0) & ((first_fall < 0) | (first_cross <= first_fall))
    no_fall = ~fell
    timed_out = (~reached) & no_fall
    steps_idx = np.arange(limit, dtype=np.int64)[:, None]
    active = (steps_idx < limit) & ((first_fall[None, :] < 0) | (steps_idx < first_fall[None, :]))
    guard = _lateral_guard(cell)
    if guard is None:
        inside = np.zeros_like(active)
        lateral_ok = np.ones(n, dtype=bool)
    else:
        lo, hi, half_width = guard
        in_x = (rel[..., 0] >= lo) & (rel[..., 0] <= hi)
        inside = active & in_x
        any_inside = inside.any(axis=0)
        abs_y = np.where(inside, np.abs(rel[..., 1]), 0.0)
        max_abs_y = abs_y.max(axis=0)
        lateral_ok = any_inside & (max_abs_y <= half_width + 1e-9)
    success = (first_cross >= 0) & ((first_fall < 0) | (first_cross < first_fall)) & lateral_ok
    return {
        "dt": dt,
        "active": active,
        "first_fall": first_fall,
        "first_cross": first_cross,
        "success": success,
        "no_fall": no_fall,
        "reached": reached,
        "timed_out": timed_out,
        "crossing_times": first_cross[success].astype(np.float64) * dt,
        "lateral_guard": guard,
        "lateral_ok": lateral_ok,
    }


def _base_height_change(
    cell: dict[str, Any],
    metrics: dict[str, Any],
    out: dict[str, Any],
    limit: int,
    n: int,
) -> dict[str, Any] | None:
    """Information only: median base height change over successful robots from the 0.5-0.8 s settled height."""
    cols = np.flatnonzero(out["success"])
    if cols.size == 0:
        return None
    heights = np.asarray(metrics["heights"], dtype=np.float64)[:limit, :n][:, cols]
    active = out["active"][:, cols]
    i0, i1 = round(0.5 / out["dt"]), min(round(0.8 / out["dt"]) + 1, limit)
    settled = np.where(active[i0:i1], heights[i0:i1], np.nan)
    settled_med = np.full(cols.size, np.nan)
    has_win = np.isfinite(settled).any(axis=0)
    if bool(has_win.any()):
        settled_med[has_win] = np.nanmedian(settled[:, has_win], axis=0)
    signed = np.where(active, heights, np.nan)
    peak = np.full(cols.size, np.nan)
    low = np.full(cols.size, np.nan)
    has_any = np.isfinite(signed).any(axis=0)
    if bool(has_any.any()):
        peak[has_any] = np.nanmax(signed[:, has_any], axis=0)
        low[has_any] = np.nanmin(signed[:, has_any], axis=0)
    if cell["kind"] == "stairs" and cell["mode"] == "down":
        change = settled_med - low
        direction = "drop"
    else:
        change = peak - settled_med
        direction = "rise"
    valid = np.isfinite(change) & np.isfinite(settled_med)
    if not bool(valid.any()):
        return None
    return {
        "median_change_m": float(np.median(change[valid])),
        "median_settled_height_m": float(np.median(settled_med[valid])),
        "direction": direction,
        "n_success": int(valid.sum()),
        "definition": (
            "information only, not a success condition: per successful robot, change from the median "
            "base height in the 0.5-0.8 s window to the peak height (rise; or to the lowest height for "
            "down stairs), then median over successful robots"
        ),
    }


def _speed_summary(values: Any) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"median_mps": None, "p10_mps": None, "n": 0}
    return {
        "median_mps": float(np.median(arr)),
        "p10_mps": float(np.percentile(arr, 10)),
        "n": int(arr.size),
    }


def _episode_forward_speed(progress: np.ndarray, mask: np.ndarray, dt: float) -> np.ndarray:
    """Per-episode net forward progress per second while mask is active (NaN when never active)."""
    steps, n = progress.shape
    out = np.full(n, np.nan, dtype=np.float64)
    for col in range(n):
        sel = mask[:, col] & np.isfinite(progress[:, col])
        idx = np.flatnonzero(sel)
        if idx.size == 0:
            continue
        if idx.size == 1 or idx[-1] == idx[0]:
            out[col] = 0.0
        else:
            out[col] = float(
                (progress[idx[-1], col] - progress[idx[0], col])
                / ((idx[-1] - idx[0]) * dt)
            )
    return out


def _step_interval_s(cell: dict[str, Any]) -> tuple[float, float] | None:
    """Path-coordinate interval over the steps or box top; None for rough tiles."""
    kind = str(cell["kind"])
    if kind == "stairs":
        if str(cell["mode"]) == "down":
            x0, x1 = _terrain_cfg.STAIRS_TOP_END_M, _terrain_cfg.STAIRS_END_M
        else:
            x0, x1 = _terrain_cfg.STAIRS_START_M, _terrain_cfg.STAIRS_TOP_START_M
    elif kind == "box":
        x0, x1 = -0.5 * _terrain_cfg.BOX_LENGTH_M, 0.5 * _terrain_cfg.BOX_LENGTH_M
    else:
        return None
    dirx = float(cell["finish_dir_x"])
    diry = float(cell["finish_dir_y"])
    norm = math.hypot(dirx, diry)
    if norm < 1e-9:
        return None
    dirx, diry = dirx / norm, diry / norm
    start_x = float(cell["start_x_m"])
    start_y = float(cell["start_y_m"])
    if abs(dirx) >= abs(diry):
        return ((x0 - start_x) / dirx, (x1 - start_x) / dirx)
    y0 = -0.5 * _terrain_cfg.BOX_LENGTH_M if kind == "box" else x0
    y1 = 0.5 * _terrain_cfg.BOX_LENGTH_M if kind == "box" else x1
    return ((y0 - start_y) / diry, (y1 - start_y) / diry)


def _speed_fields(
    cell: dict[str, Any],
    metrics: dict[str, Any],
    out: dict[str, Any],
    origin: np.ndarray,
    limit: int,
    n: int,
    dt: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Forward (course-direction) speed from logged base progress, not horizontal velocity norm."""
    base_xy = np.asarray(metrics["base_xy"], dtype=np.float64)[:limit, :n, :]
    rel = base_xy - np.asarray(origin, dtype=np.float64)[None, None, :]
    dirx = float(cell["finish_dir_x"])
    diry = float(cell["finish_dir_y"])
    norm = math.hypot(dirx, diry)
    if norm < 1e-9:
        return None, None
    dirx, diry = dirx / norm, diry / norm
    progress = (
        (rel[..., 0] - float(cell["start_x_m"])) * dirx
        + (rel[..., 1] - float(cell["start_y_m"])) * diry
    )
    steps_idx = np.arange(limit, dtype=np.int64)[:, None]
    first_cross = out["first_cross"][None, :]
    course_mask = out["active"] & ((first_cross < 0) | (steps_idx <= first_cross))
    course_speeds = _episode_forward_speed(progress, course_mask, dt)
    course_summary = _speed_summary(course_speeds)
    interval = _step_interval_s(cell)
    if interval is None:
        return None, course_summary
    s0, s1 = interval
    lo, hi = (s0, s1) if s0 <= s1 else (s1, s0)
    steps_mask = out["active"] & (progress >= lo) & (progress <= hi)
    reached = steps_mask.any(axis=0)
    step_speeds = _episode_forward_speed(progress, steps_mask, dt)
    reached_summary = _speed_summary(step_speeds[reached])
    all_speeds = np.where(reached & np.isfinite(step_speeds), step_speeds, 0.0)
    reached_summary.update(
        {
            "median_all_mps": float(np.median(all_speeds)) if n > 0 else None,
            "share_reached_steps": float(reached.sum() / n) if n > 0 else 0.0,
            "n_reached_steps": int(reached.sum()),
            "n_total": int(n),
        }
    )
    return reached_summary, course_summary


def evaluate_cell(
    cell: dict[str, Any],
    metrics: dict[str, Any],
    fall_step: np.ndarray,
    origin: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Cell summary row plus the per-episode outcome arrays used by videos."""
    n = int(cell["n"])
    limit = int(cell["steps"])
    dt = float(cfg["step_dt_s"])
    out = _cell_outcomes(cell, metrics, fall_step, origin, cfg)
    active = out["active"]
    n_samples = int(active.sum())
    rolls = np.asarray(metrics["rolls"], dtype=np.float64)[:limit, :n]
    pitches = np.asarray(metrics["pitches"], dtype=np.float64)[:limit, :n]
    trunk = np.asarray(metrics["trunk_contact"], dtype=np.float64)[:limit, :n]
    pos_err = np.asarray(metrics["pos_err"], dtype=np.float64)[:limit, :n]
    ori_err = np.asarray(metrics["ori_err"], dtype=np.float64)[:limit, :n]
    roll_deg = np.degrees(rolls)
    pitch_deg = np.degrees(pitches)
    signed_roll = float(roll_deg[active].mean()) if n_samples else None
    mean_abs_pitch = float(np.abs(pitch_deg[active]).mean()) if n_samples else None
    trunk_share = float(trunk[active].mean()) if n_samples else None
    crossing = out["crossing_times"]
    speed_on_steps, speed_whole_course = _speed_fields(cell, metrics, out, origin, limit, n, dt)

    def wilson(count: int) -> dict[str, Any]:
        return common.wilson_report(int(count), n)

    row = {
        "name": cell["name"],
        "tile": cell["tile"],
        "kind": cell["kind"],
        "mode": cell["mode"],
        "level_m": cell.get("level_m"),
        "difficulty": cell.get("difficulty"),
        "seed": int(cell["seed"]),
        "n": n,
        "steps": limit,
        "duration_s": limit * dt,
        "start": {
            "x_m": float(cell["start_x_m"]),
            "y_m": float(cell["start_y_m"]),
            "yaw_rad": float(cell["start_yaw_rad"]),
            "z_m": float(cell["start_z_m"]),
        },
        "finish": {
            "x_m": float(cell["finish_x_m"]),
            "y_m": float(cell["finish_y_m"]),
            "dir_x": float(cell["finish_dir_x"]),
            "dir_y": float(cell["finish_dir_y"]),
        },
        "path_length_m": float(cell["path_length_m"]),
        "success": int(out["success"].sum()),
        "success_rate": float(out["success"].mean()),
        "success_wilson": wilson(int(out["success"].sum())),
        "no_fall": int(out["no_fall"].sum()),
        "no_fall_rate": float(out["no_fall"].mean()),
        "no_fall_wilson": wilson(int(out["no_fall"].sum())),
        "reached_finish": int(out["reached"].sum()),
        "reached_finish_rate": float(out["reached"].mean()),
        "reached_finish_wilson": wilson(int(out["reached"].sum())),
        "timed_out": int(out["timed_out"].sum()),
        "timed_out_rate": float(out["timed_out"].mean()),
        "timed_out_wilson": wilson(int(out["timed_out"].sum())),
        "median_crossing_time_s": float(np.median(crossing)) if crossing.size else None,
        "crossing_time_n": int(crossing.size),
        "trunk_contact_share": trunk_share,
        "signed_mean_roll_deg": signed_roll,
        "mean_abs_pitch_deg": mean_abs_pitch,
        "tilt_samples": n_samples,
        "hand_position_error_m": {
            "median": float(np.median(pos_err[active])) if n_samples else None,
            "p90": float(np.percentile(pos_err[active], 90)) if n_samples else None,
        },
        "hand_orientation_error_deg": {
            "median": float(np.median(np.degrees(ori_err[active]))) if n_samples else None,
            "p90": float(np.percentile(np.degrees(ori_err[active]), 90)) if n_samples else None,
        },
        "lateral_guard": None
        if out["lateral_guard"] is None
        else {
            "x_min_m": float(out["lateral_guard"][0]),
            "x_max_m": float(out["lateral_guard"][1]),
            "half_width_m": float(out["lateral_guard"][2]),
            "pass": int(out["lateral_ok"].sum()),
            "pass_rate": float(out["lateral_ok"].mean()),
            "pass_wilson": wilson(int(out["lateral_ok"].sum())),
        },
        "base_height_change_m": _base_height_change(cell, metrics, out, limit, n),
        "speed_on_steps": speed_on_steps,
        "speed_whole_course": speed_whole_course,
        "success_rule": (
            "crossed the finish line before any fall within the time limit and kept |y| <= obstacle "
            "half width while the base x was inside the obstacle x range"
        ),
        "terrain_cell": {"tile": cell["tile"], "origin_xy_m": [float(origin[0]), float(origin[1])]},
        "definitions": {
            "success": "base passes the finish line before any fall, within the cell time limit, without leaving the obstacle width while crossing it",
            "no_fall": "no fall (roll or pitch over fall_tilt_rad, env fall mask, or base off the tile) within the time limit",
            "reached_finish": "base passes the finish line within the time limit (a fall before the line is allowed)",
            "timed_out": "no fall and did not reach the finish line within the time limit",
            "median_crossing_time_s": "median time to cross the line over successful episodes",
            "trunk_contact_share": "share of active samples (before fall, inside the time limit) with trunk contact",
            "signed_mean_roll_deg": "mean roll over active samples, positive = +y (left) side up",
            "mean_abs_pitch_deg": "mean |pitch| over active samples, positive pitch = nose down",
            "hand_position_error_m": "base-frame distance between hand pose and the commanded stowed hand pose on active samples",
            "hand_orientation_error_deg": "angle between hand orientation and the commanded stowed hand orientation on active samples",
            "lateral_guard": "while base x is between the obstacle start and end, |y| must stay within its half width",
            "base_height_change_m": "information only: median base height change over successful robots from the settled 0.5-0.8 s height",
            "speed_on_steps": "per-episode forward progress per second (along the course direction) while the base is on the steps/box top (null for rough); median/p10 over episodes reaching the steps, plus median_all_mps (unreached episodes count as 0) and share_reached_steps",
            "speed_whole_course": "per-episode forward progress per second along the course direction over the whole cell until crossing or fall (median and p10; sideways or turning motion does not count)",
        },
    }
    return row, out


def _start_state_record(state_arrays: dict[str, np.ndarray], env_id: int) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for name in common.STATE_FIELDS:
        value = state_arrays[name][int(env_id)]
        if name in ("terrain_level", "terrain_col"):
            record[name] = int(value)
        elif name == "payload_kg":
            record[name] = float(np.asarray(value).reshape(-1)[0])
        else:
            record[name] = np.asarray(value, dtype=np.float64).tolist()
    return record


def _cell_episode_records(
    cell: dict[str, Any],
    out: dict[str, Any],
    context: dict[str, Any],
    env_offset: int,
    cfg: dict[str, Any],
) -> tuple[list[int], list[dict[str, Any]]]:
    """Pick success/failure episodes and build their replay records (start state, commands, tile)."""
    n = int(cell["n"])
    k_success, k_fail = (int(v) for v in cfg.get("video_episode_selection", [1, 1]))
    success_ids = [i for i in range(n) if bool(out["success"][i])]
    fail_ids = [i for i in range(n) if not bool(out["success"][i])]
    chosen = sorted(success_ids[:k_success] + fail_ids[:k_fail])
    steps = int(cell["steps"])
    reset_pos = np.asarray(context["reset_hand_pos"], dtype=np.float64)
    reset_quat = np.asarray(context["reset_hand_quat"], dtype=np.float64)
    lin_path = context.get("base_lin_vel_path")
    yaw_path = context.get("base_yaw_rate_path")
    if lin_path is None or yaw_path is None:
        raise ValueError("terrain video records need the recorded base command path")
    records = []
    for k in chosen:
        e = int(env_offset) + int(k)
        # reset_hand_* is per robot (N, 3/4): take this robot's row, not the whole array.
        row_pos = reset_pos[e]
        row_quat = reset_quat[e]
        hp = np.tile(row_pos, (steps, 1))
        hq = np.tile(row_quat, (steps, 1))
        label = "success" if bool(out["success"][k]) else ("fall" if bool(~out["no_fall"][k]) else "timeout")
        records.append(
            {
                "episode_id": int(k),
                "scenario": str(cell["name"]),
                "family": "terrain",
                "label": label,
                "no_fall": bool(out["no_fall"][k]),
                "success": bool(out["success"][k]),
                "reached_finish": bool(out["reached"][k]),
                "seeds": {"scenario": int(cell["seed"]), "env": int(cell["seed"]), "target_sampler": int(cell["seed"])},
                "steps": steps,
                "dt": float(cfg["step_dt_s"]),
                "start_state": _start_state_record(context["start_state"], e),
                "tile": cell["tile"],
                "terrain_cell": cell["name"],
                "cell_geometry": {
                    "origin_xy_m": cell["_origin_xy"].tolist(),
                    "lateral_x_min_m": None if _lateral_guard(cell) is None else float(_lateral_guard(cell)[0]),
                    "lateral_x_max_m": None if _lateral_guard(cell) is None else float(_lateral_guard(cell)[1]),
                    "lateral_half_width_m": None if _lateral_guard(cell) is None else float(_lateral_guard(cell)[2]),
                    "finish_x_m": float(cell["finish_x_m"]),
                    "finish_y_m": float(cell["finish_y_m"]),
                    "finish_dir_x": float(cell["finish_dir_x"]),
                    "finish_dir_y": float(cell["finish_dir_y"]),
                    "start_x_m": float(cell["start_x_m"]),
                    "start_y_m": float(cell["start_y_m"]),
                    "start_z_m": float(cell["start_z_m"]),
                    "limit_steps": steps,
                    "tile_half_size_m": float(cfg["tile_half_size_m"]),
                },
                "command": {
                    "hand_pos": hp.tolist(),
                    "hand_quat": hq.tolist(),
                    "base_lin_vel": np.asarray(lin_path[:steps, e, :], dtype=np.float64).tolist(),
                    "base_yaw_rate": np.asarray(yaw_path[:steps, e, :], dtype=np.float64).tolist(),
                    "arm_targets": None,
                    "reset_hand_pos": row_pos.tolist(),
                    "reset_hand_quat": row_quat.tolist(),
                    "static_smooth": False,
                    "move_duration_s": 1.0,
                    "initial_arm_stowed": False,
                    "payload_kg": 0.0,
                },
            }
        )
    return chosen, records


def _run_batch(
    env: Any,
    body: Any,
    card: dict[str, Any],
    group: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    body_name: str,
    out_dir: Path,
    write_logs: bool,
    record_video: bool,
) -> dict[str, Any]:
    import torch

    n_per = int(group[0]["n"])
    if any(int(c["n"]) != n_per for c in group):
        raise ValueError("cells in one batch must have the same n")
    n_scored = n_per * len(group)
    # The env is sized for the largest batch; spare robots repeat scored ones and are not counted.
    num_envs = int(env.num_envs)
    if n_scored > num_envs:
        raise ValueError(f"batch needs {n_scored} robots, env has {num_envs}")
    steps = max(int(c["steps"]) for c in group)
    torch_device = torch.device(env.device)
    origins = _cell_origins(env.unwrapped, cfg["cells"])
    poses = [start_poses(cell, cfg) for cell in group]
    world_xy = np.zeros((num_envs, 2), dtype=np.float64)
    world_yaw = np.zeros(num_envs, dtype=np.float64)
    world_z = np.zeros(num_envs, dtype=np.float64)
    target_xy = np.zeros((num_envs, 2), dtype=np.float64)
    finish_xy = np.zeros((num_envs, 2), dtype=np.float64)
    finish_dir = np.zeros((num_envs, 2), dtype=np.float64)
    beyond = float(cfg["steer"]["waypoint_beyond_finish_m"])
    for e in range(num_envs):
        gi, k = divmod(e % n_scored, n_per)
        cell = group[gi]
        origin = origins[cell["name"]]
        world_xy[e] = (origin[0] + poses[gi]["x"][k], origin[1] + poses[gi]["y"][k])
        world_yaw[e] = poses[gi]["yaw"][k]
        world_z[e] = poses[gi]["z"][k]
        fdir = np.array([cell["finish_dir_x"], cell["finish_dir_y"]], dtype=np.float64)
        fxy = np.array([origin[0] + cell["finish_x_m"], origin[1] + cell["finish_y_m"]], dtype=np.float64)
        finish_xy[e] = fxy
        finish_dir[e] = fdir
        target_xy[e] = fxy + beyond * fdir
    target_xy_t = torch.as_tensor(target_xy, dtype=torch.float32, device=torch_device)
    finish_xy_t = torch.as_tensor(finish_xy, dtype=torch.float32, device=torch_device)
    finish_dir_t = torch.as_tensor(finish_dir, dtype=torch.float32, device=torch_device)
    speed = float(cfg["speed_mps"])
    kp = float(cfg["steer"]["yaw_kp"])
    max_rate = float(cfg["steer"]["yaw_rate_max_rad_s"])

    def on_reset(raw_env: Any) -> None:
        pos = np.concatenate([world_xy, world_z[:, None]], axis=1)
        _place_root_pose(raw_env, torch, torch_device, pos, world_yaw)

    def steer(step: int, state: dict[str, Any]) -> tuple[Any, Any]:
        del step
        root_pos = torch.as_tensor(state["root_pos_w"], dtype=torch.float32, device=torch_device)
        quat = torch.as_tensor(state["root_quat_w"], dtype=torch.float32, device=torch_device)
        yaw = torch.atan2(
            2.0 * (quat[:, 3] * quat[:, 2] + quat[:, 0] * quat[:, 1]),
            1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2),
        )
        d = target_xy_t - root_pos[:, :2]
        dist = torch.linalg.norm(d, dim=-1, keepdim=True).clamp_min(1e-6)
        direction = d / dist
        desired = torch.atan2(direction[:, 1], direction[:, 0])
        err = torch.remainder(desired - yaw + math.pi, 2.0 * math.pi) - math.pi
        yaw_rate = torch.clamp(kp * err, -max_rate, max_rate).unsqueeze(-1)
        vx_w = speed * direction[:, 0]
        vy_w = speed * direction[:, 1]
        c, s = torch.cos(yaw), torch.sin(yaw)
        lin = torch.stack([c * vx_w + s * vy_w, -s * vx_w + c * vy_w], dim=-1)
        # The waypoint is 1.5 m behind the line; stop once the base has crossed the line.
        crossed = ((root_pos[:, :2] - finish_xy_t) * finish_dir_t).sum(dim=-1) >= 0.0
        lin = torch.where(crossed.unsqueeze(-1), torch.zeros_like(lin), lin)
        yaw_rate = torch.where(crossed.unsqueeze(-1), torch.zeros_like(yaw_rate), yaw_rate)
        return lin, yaw_rate

    # S23 walking_stowed style: command only the stowed HAND pose (base frame on hard ground);
    # the policy arm stays free (no set_arm_joint_targets override).
    hand_pos, hand_quat = common.stowed_hand_pose(np.zeros(6))
    command = {
        "hand_pos": np.tile(np.asarray(hand_pos, dtype=np.float32)[None], (num_envs, 1)),
        "hand_quat": np.tile(np.asarray(hand_quat, dtype=np.float32)[None], (num_envs, 1)),
        "base_lin_vel": np.zeros((num_envs, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((num_envs, 1), dtype=np.float32),
        "static_smooth": False,
        "move_duration_s": 1.0,
        "initial_arm_stowed": False,
        "payload_kg": 0.0,
    }
    raw = env.unwrapped
    trunk_fn = (lambda raw_env: raw_env._trunk_contact_ground()) if hasattr(raw, "_trunk_contact_ground") else None
    first_timeout = np.full(n_scored, -1, dtype=np.int64)

    def on_step(step: int, raw_env: Any) -> None:
        timeouts = getattr(raw_env, "reset_time_outs", None)
        if timeouts is not None:
            mask = torch.as_tensor(timeouts, dtype=torch.bool, device=torch_device).reshape(-1)[:n_scored]
            first_timeout[mask.detach().cpu().numpy() & (first_timeout < 0)] = step
    log_path = out_dir / "logs" / f"{body_name}_{group[0]['name']}_batch.npz" if write_logs else None
    run = common.run_eval_loop(
        env,
        body,
        body_name=body_name,
        node_kind="terrain_cell",
        node_id="+".join(c["name"] for c in group),
        steps=steps,
        n_score=n_scored,
        dt=float(cfg["step_dt_s"]),
        gains_spec=card["trained_leg_gains"],
        command=command,
        log_path=log_path,
        write_logs=write_logs,
        capture_metrics=True,
        capture_record=record_video,
        tilt_deg=math.degrees(float(cfg["fall_tilt_rad"])),
        drop_m=1e9,
        drop_is_fall=False,
        on_reset=on_reset,
        steer=steer,
        on_step=on_step,
        trunk_contact_fn=trunk_fn,
    )
    metrics = run["metrics"]
    context = run.get("record_context")
    # A robot that fell is already scored; the env restarting it afterwards does not matter.
    fall_step = np.asarray(run["fall_step_all"])[:n_scored]
    timed_out = (first_timeout >= 0) & ((fall_step < 0) | (first_timeout < fall_step))
    rows = {}
    for gi, cell in enumerate(group):
        sl = slice(gi * n_per, (gi + 1) * n_per)
        sub_metrics = {key: np.asarray(value)[:, sl, ...] for key, value in metrics.items()}
        cell = {**cell, "_origin_xy": origins[cell["name"]]}
        row, out = evaluate_cell(
            cell, sub_metrics, np.asarray(run["fall_step_all"])[sl], origins[cell["name"]], cfg
        )
        if record_video and context is not None:
            ids, records = _cell_episode_records(cell, out, context, gi * n_per, cfg)
            row["video_episode_ids"] = ids
            row["episode_records"] = records
        row["timeout_resets"] = int(timed_out[sl].sum())
        row.pop("_origin_xy", None)
        rows[cell["name"]] = row
    return {
        "cells": rows,
        "timeout_resets": int(timed_out.sum()),
        "log": run.get("log"),
        "steps": steps,
        "envs": n_scored,
        "batch": [c["name"] for c in group],
        "wall_clock_s": None,
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    cfg = _apply_time_args(load_config(), args)
    cells = resolve_cells(cfg, cells=getattr(args, "cells", None), n_override=getattr(args, "n_override", None))
    batches = batch_cells_for(cfg, cells)
    bodies = {}
    for name in args.body:
        card = common.load_card(name)
        bodies[name] = {
            "card": card.get("_path"),
            "checkpoint": checkpoint_for(args, name) or card["checkpoint_path"],
            "random_init": bool(args.random_init),
            "native_task_id": card["native_task_id"],
            "trained_leg_gains": card["trained_leg_gains"],
            "task_config": card.get("task_config"),
            "arm_mode": body_arm_mode(card),
            "policy_path": _policy_path(args),
        }
    scene = _terrain_cfg.triangle_count()
    batch_plans = []
    total_robot_steps = 0
    for group in batches:
        envs = sum(int(c["n"]) for c in group)
        steps = max(int(c["steps"]) for c in group)
        robot_steps = envs * steps
        total_robot_steps += robot_steps
        batch_plans.append(
            {
                "cells": [c["name"] for c in group],
                "envs": envs,
                "steps": steps,
                "robot_steps": robot_steps,
                "wall_s_estimate": 80.0 * (steps / 500.0) * (envs / 1024.0),
            }
        )
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "goals_met": False,
        "bodies": bodies,
        "config": {
            "step_dt_s": float(cfg["step_dt_s"]),
            "speed_mps": float(cfg["speed_mps"]),
            "time_factor": float(cfg["time_factor"]),
            "start_offset_m": float(cfg["start_offset_m"]),
            "start_yaw_offset_deg": float(cfg["start_yaw_offset_deg"]),
            "fall_tilt_rad": float(cfg["fall_tilt_rad"]),
            "steer": cfg["steer"],
            "seed": int(args.seed),
            "policy_path": _policy_path(args),
        },
        "scene": {
            **scene,
            "grid_m": _terrain_cfg.GRID_SCALE,
            "slope_threshold": _terrain_cfg.SLOPE_THRESHOLD,
            "step_depth_m": _terrain_cfg.STEP_DEPTH_M,
            "stair_top_length_m": _terrain_cfg.TOP_LEN_M,
            "stair_width_m": _terrain_cfg.STAIR_WIDTH_M,
            "box_width_m": _terrain_cfg.BOX_WIDTH_M,
            "goal_far_m": _terrain_cfg.GOAL_FAR_M,
        },
        "cells": [
            {
                "name": c["name"],
                "tile": c["tile"],
                "kind": c["kind"],
                "mode": c["mode"],
                "level_m": c.get("level_m"),
                "difficulty": c.get("difficulty"),
                "seed": c["seed"],
                "n": c["n"],
                "steps": c["steps"],
                "duration_s": c["steps"] * float(cfg["step_dt_s"]),
                "path_length_m": c["path_length_m"],
                "start": {
                    "x_m": c["start_x_m"],
                    "y_m": c["start_y_m"],
                    "yaw_rad": c["start_yaw_rad"],
                    "z_m": c["start_z_m"],
                },
                "finish": {
                    "x_m": c["finish_x_m"],
                    "y_m": c["finish_y_m"],
                    "dir_x": c["finish_dir_x"],
                    "dir_y": c["finish_dir_y"],
                },
            }
            for c in cells
        ],
        "batches": batch_plans,
        "robot_counts": {
            "total": sum(b["envs"] for b in batch_plans),
            "max_batch_envs": max((b["envs"] for b in batch_plans), default=0),
        },
        "robot_steps_total": int(total_robot_steps),
        "time_estimate": {
            "sim_s": float(sum(b["wall_s_estimate"] for b in batch_plans)),
            "rule": "S23: 80 s per 500 steps of a scenario of up to 1,024 robots; scales with steps and batch envs",
            "launch_overhead_s_estimate": 600,
        },
        "video_cells": list(cfg.get("video_cells", [])),
        "goals": cfg["goals"],
        "wall_clock_s": None,
    }


def checkpoint_for(args: argparse.Namespace, body: str) -> str | None:
    if not getattr(args, "checkpoint", None):
        return None
    items = args.checkpoint if isinstance(args.checkpoint, list) else [args.checkpoint]
    default = None
    per_body = {}
    for item in items:
        if "=" in str(item):
            name, path = str(item).split("=", 1)
            per_body[name] = path
        else:
            default = str(item)
    return per_body.get(body, default)


def _config_hash(
    args: argparse.Namespace, body: str, card: dict[str, Any], cfg: dict[str, Any], cells: list[dict[str, Any]]
) -> str:
    return common.config_hash(
        {
            "script": SENSOR_SCRIPT,
            "body": body,
            "card_sha": common.file_sha256(card["_path"]),
            "checkpoint": checkpoint_for(args, body) or card["checkpoint_path"],
            "random_init": bool(args.random_init),
            "seed": int(args.seed),
            "arm_mode": body_arm_mode(card),
            "policy_path": _policy_path(args),
            "time_factor": float(cfg["time_factor"]),
            "test_yaml_sha": common.file_sha256(common.CONFIGS_DIR / "terrain_test.yaml"),
            "scene": _terrain_cfg.triangle_count(),
            "cells": cells,
        }
    )


def _load_compare_module():
    path = Path(__file__).with_name("compare_table.py")
    if not path.is_file():
        return None
    return _load("_terrain_test_compare", path)


def _reference_payload(out_dir: Path, cfg: dict[str, Any], exclude: Path | None) -> dict[str, Any] | None:
    glob = str(cfg.get("goals", {}).get("compare_body_glob", "terrain_test_*_v2_1.json"))
    exclude_resolved = None if exclude is None else exclude.resolve()
    for path in sorted(Path(out_dir).glob(glob)):
        if exclude_resolved is not None and path.resolve() == exclude_resolved:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("bodies"):
            return data
    return None


def _relative_goals(
    payload: dict[str, Any], out_dir: Path, cfg: dict[str, Any], exclude: Path | None
) -> dict[str, Any]:
    reference = _reference_payload(out_dir, cfg, exclude)
    if reference is None:
        return {"status": "no_reference", "entries": {}, "missed": []}
    module = _load_compare_module()
    if module is None:
        return {"status": "no_compare_module", "entries": {}, "missed": []}
    body_cells = list(payload["bodies"].values())[0]["cells"]
    ref_cells = list(reference["bodies"].values())[0]["cells"]
    entries = module.relative_terrain_entries(body_cells, ref_cells, cfg["goals"])
    missed = module.relative_terrain_missed(entries)
    return {"status": "compared", "reference": reference.get("body"), "entries": entries, "missed": missed}


def _goal_check(payload: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Absolute v4 goals: success >= 90% on goal cells and step speed >= 0.4 m/s on 10/15 cm stairs."""
    goals = cfg.get("goals") or {}
    names = [str(v) for v in goals.get("goal_cells", [])]
    if not names:
        return {"status": "not_configured", "entries": {}, "missed": []}
    bodies = payload.get("bodies") or {}
    if not bodies:
        return {"status": "no_body", "entries": {}, "missed": []}
    cells = next(iter(bodies.values())).get("cells") or {}
    missing = [name for name in names if name not in cells]
    if missing:
        return {"status": "missing_cells", "entries": {}, "missed": [], "missing_cells": missing}
    speed_names = {str(v) for v in goals.get("goal_speed_cells", [])}
    needed_speed = [name for name in names if name in speed_names]
    for name in needed_speed:
        info = cells[name].get("speed_on_steps")
        if not isinstance(info, dict) or info.get("median_all_mps") is None:
            return {"status": "not_measured", "entries": {}, "missed": []}
    min_success = float(goals.get("goal_min_success_rate", 0.90))
    min_speed = float(goals.get("goal_min_speed_mps", 0.40))
    entries: dict[str, dict[str, Any]] = {}
    missed: list[str] = []
    for name in names:
        row = cells[name]
        success = float(row["success_rate"])
        speed = None
        speed_old = None
        share_reached = None
        if name in speed_names:
            speed_info = row.get("speed_on_steps") or {}
            speed = speed_info.get("median_all_mps")
            speed = None if speed is None else float(speed)
            speed_old = speed_info.get("median_mps")
            speed_old = None if speed_old is None else float(speed_old)
            share_reached = speed_info.get("share_reached_steps")
        ok_success = success >= min_success - 1e-12
        ok_speed = True if name not in speed_names else (speed is not None and speed >= min_speed - 1e-12)
        entries[name] = {
            "success_rate": success,
            "min_success_rate": min_success,
            "speed_on_steps_median_all_mps": speed,
            "speed_on_steps_median_mps": speed_old,
            "share_reached_steps": share_reached,
            "min_speed_mps": min_speed if name in speed_names else None,
            "passed": bool(ok_success and ok_speed),
        }
        if not ok_success:
            missed.append(f"{name}: success_rate {success:.3f} < {min_success:.2f}")
        if not ok_speed:
            speed_text = "n/a" if speed is None else f"{speed:.3f}"
            missed.append(f"{name}: speed_on_steps_median_all_mps {speed_text} < {min_speed:.2f}")
    return {"status": "measured", "entries": entries, "missed": missed}


def _abort_on_timeouts(timeout_resets: int) -> None:
    """No robot may be reset by a time-out during a cell."""
    if int(timeout_resets) > 0:
        raise RuntimeError(f"time-out resets during terrain cells: {int(timeout_resets)}")


def _compose_payload(
    args: argparse.Namespace,
    body_name: str,
    card: dict[str, Any],
    cfg: dict[str, Any],
    cells: list[dict[str, Any]],
    cell_rows: dict[str, dict[str, Any]],
    *,
    config_hash: str,
    wall_clock_s: float,
    out_dir: Path,
    out_path: Path,
    timeout_resets: int = 0,
) -> dict[str, Any]:
    ordered = {c["name"]: cell_rows[c["name"]] for c in cells if c["name"] in cell_rows}
    missing = [c["name"] for c in cells if c["name"] not in ordered]
    video_ids = {
        name: row["video_episode_ids"] for name, row in ordered.items() if row.get("video_episode_ids") is not None
    }
    body_payload = {
        "card": card.get("_path"),
        "checkpoint": checkpoint_for(args, body_name) or card["checkpoint_path"],
        "random_init": bool(args.random_init),
        "native_task_id": card["native_task_id"],
        "trained_leg_gains": card["trained_leg_gains"],
        "task_config": card.get("task_config"),
        "arm_mode": body_arm_mode(card),
        "policy_path": _policy_path(args),
        "cells": ordered,
        "video_episode_ids": video_ids,
    }
    payload = {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "PARTIAL" if missing else "MEASURED",
        "label": "MEASURED",
        "simulator_status": "RAN IN SIMULATOR",
        "config_hash": config_hash,
        "body": body_name,
        "step_dt_s": float(cfg["step_dt_s"]),
        "bodies": {body_name: body_payload},
        "timeout_resets": int(timeout_resets),
        "wall_clock_s": wall_clock_s,
    }
    relative = _relative_goals(payload, out_dir, cfg, out_path)
    payload["relative_goals"] = relative
    absolute = _goal_check(payload, cfg)
    payload["goal_check"] = absolute
    missed_goals = list(relative.get("missed", [])) if relative["status"] == "compared" else []
    if absolute["status"] == "measured":
        missed_goals.extend(absolute["missed"])
    payload["missed_goals"] = missed_goals
    absolute_ok = absolute["status"] != "measured" or not absolute["missed"]
    payload["goals_met"] = bool(
        not missing
        and relative["status"] == "compared"
        and absolute_ok
        and not payload["missed_goals"]
    )
    return payload


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", nargs="+", required=True, help="body card name(s)")
    ap.add_argument("--checkpoint", action="append", default=None, help="PATH for all bodies, or NAME=PATH")
    ap.add_argument("--cells", default=None, help="comma-separated subset of cell names")
    ap.add_argument("--n-override", type=int, default=None, help="override the per-cell robot count")
    ap.add_argument("--out-dir", "--out", dest="out_dir", default="outputs/s24_status/tests/terrain_test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-logs", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip cells already in the result JSON (same config hash)")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument(
        "--policy-path",
        choices=("student", "teacher"),
        default="student",
        help="student runs the JEPA estimator + student actor; teacher runs the privileged actor alone",
    )
    ap.add_argument("--time-factor", type=float, default=None, help="absolute time_factor override")
    ap.add_argument(
        "--time-multiplier",
        type=float,
        default=1.0,
        help="multiply the configured time_factor (2.5 runs every chosen cell with 2.5x time)",
    )
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    if args.dry_run:
        print(json.dumps(common.json_safe(build_plan(args)), indent=2, sort_keys=True))
        return 0

    cfg = _apply_time_args(load_config(), args)
    cells = resolve_cells(cfg, cells=getattr(args, "cells", None), n_override=getattr(args, "n_override", None))
    batches = batch_cells_for(cfg, cells)
    cards = {name: common.load_card(name) for name in args.body}
    identities = {name: _config_hash(args, name, cards[name], cfg, cells) for name in args.body}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_cells = set(str(v) for v in cfg.get("video_cells", []))
    max_envs = max(sum(int(c["n"]) for c in group) for group in batches) if batches else 0
    env = None
    env_key = None
    app = None
    marker = {"printed": False}

    def _on_started() -> None:
        if not marker["printed"]:
            print("[terrain_test] STARTED", flush=True)
            marker["printed"] = True

    try:
        for body_name in args.body:
            out_path = out_dir / f"terrain_test_{body_name}.json"
            completed: dict[str, dict[str, Any]] = {}
            if args.resume:
                existing = common.load_resume(out_path, identities[body_name])
                if existing is not None:
                    completed = dict(
                        ((existing.get("bodies") or {}).get(body_name) or {}).get("cells") or {}
                    )
            body_start = time.monotonic()
            timeout_total = 0
            for group in batches:
                pending = [c for c in group if c["name"] not in completed]
                if not pending:
                    continue
                arm_mode = body_arm_mode(cards[body_name])
                body_task_config = None
                if arm_mode == "lock":
                    candidate = str(cards[body_name].get("task_config") or "")
                    if candidate:
                        body_task_config = candidate
                wanted_env_key = (arm_mode, body_task_config)
                if env is not None and env_key != wanted_env_key:
                    env.close()
                    env = None
                if env is None:
                    if app is None:
                        app = common.launch_app(args, enable_cameras=False)
                    env, _raw_env = common.setup_whole_body_play(
                        args,
                        max_envs,
                        configure_cfg=lambda env_cfg, mode=arm_mode, task=body_task_config: _load_scene_module(
                            env_cfg, arm_mode=mode, body_task_config=task
                        ),
                    )
                    env_key = wanted_env_key
                device = str(env.device)
                body = common.load_body_backend(
                    body_name,
                    checkpoint=checkpoint_for(args, body_name),
                    device=device,
                    random_init=args.random_init,
                    policy_path=_policy_path(args),
                )
                common.seed_env(env, int(args.seed))
                record_video = any(c["name"] in video_cells for c in group)
                t0 = time.monotonic()
                result = _run_batch(
                    env,
                    body,
                    cards[body_name],
                    pending,
                    cfg,
                    body_name=body_name,
                    out_dir=out_dir,
                    write_logs=not args.no_logs,
                    record_video=record_video,
                )
                result["wall_clock_s"] = time.monotonic() - t0
                timeout_total += int(result.get("timeout_resets", 0))
                for name in result["batch"]:
                    row = result["cells"][name]
                    if row.get("episode_records") is not None and name not in video_cells:
                        row.pop("episode_records", None)
                        row.pop("video_episode_ids", None)
                    completed[name] = row
                payload = _compose_payload(
                    args,
                    body_name,
                    cards[body_name],
                    cfg,
                    cells,
                    completed,
                    config_hash=identities[body_name],
                    wall_clock_s=time.monotonic() - body_start,
                    out_dir=out_dir,
                    out_path=out_path,
                    timeout_resets=timeout_total,
                )
                common.write_json(out_path, payload)
                _abort_on_timeouts(timeout_total)
                print(
                    f"[terrain] {body_name} batch {'+'.join(result['batch'])}: "
                    f"cells={len(completed)}/{len(cells)} wall={result['wall_clock_s']:.2f}s",
                    flush=True,
                )
                for name in result["batch"]:
                    row = completed[name]
                    print(
                        f"[terrain] {body_name} {name}: success={row['success_rate']:.3f} "
                        f"no_fall={row['no_fall_rate']:.3f} reached={row['reached_finish_rate']:.3f} "
                        f"timed_out={row['timed_out_rate']:.3f} "
                        f"speed_steps={(row.get('speed_on_steps') or {}).get('median_mps')} "
                        f"speed_course={(row.get('speed_whole_course') or {}).get('median_mps')}",
                        flush=True,
                    )
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        if env is not None:
            env.close()
        if app is not None:
            app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
