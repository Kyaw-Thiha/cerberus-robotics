"""Build policy/locomotion/bodies/configs/command_guard.yaml (one training-based reach table).

Run with the CPU torch venv (live-IK choices during skill support collection need torch):
    PYTHONPATH=$PWD ~/.local/state/coordinate/cerberus-robotics-20261221-022641/scratch/venv_lr071/bin/python \
        policy/locomotion/bodies/build_command_guard.py

The table has least/greatest radius per height z and direction psi, plus per-height psi limits.
It is built from TRAINING targets only: pool low/high/floor, reachable pose-set perturbation balls,
look and stowed/zero poses. For each direction the gap between training height bands is linearly
filled over z; nothing extends beyond the training height or direction range. Skill points that
still fall outside are extended by their need and listed in the YAML header / report.
The bounds are lightly smoothed (support-aware) so slow paths along edges have no jumps.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_PATH = Path(__file__).resolve().parent / "configs/command_guard.yaml"
NZ, NP = 35, 31
BZ, BP, PSI_BLUR = 2, 3, 6
ENFORCE_TOL_M, ENFORCE_ITERS = 0.002, 100
KSMOOTH, OUT_PASSES = 2, 5
MIN_RADIUS_M = 0.10
NOMINAL_H = 0.38


def _load(name: str, rel: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def training_points() -> dict[str, np.ndarray]:
    """Actual training hand targets: pools, reachable pose-set balls, look, stowed, zero."""
    bc = _load("_guard_body_common", "policy/locomotion/eval/body_common.py")
    out: dict[str, np.ndarray] = {}
    pool = np.load(ROOT / "outputs/whole_body_v3/target_pool.npz")
    for family in ("low", "high", "floor"):
        out[f"pool_{family}"] = np.asarray(pool[f"{family}_pos"], dtype=float)
    cfg = bc.task_config("joint_body_v4")
    reach = cfg["targets"]["reachable"]
    poses = np.load(ROOT / "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz")["poses"]
    pos, _ = bc.arm_kinematics().forward_kinematics(poses)
    pos = np.asarray(pos, dtype=float)
    radius = float(reach["position_radius_m"])
    keep = np.abs(poses[:, 0]) <= math.radians(float(reach["joint1_limit_deg"]))
    keep &= pos[:, 0] - radius > float(cfg["targets"]["x_min_m"])
    centers = pos[keep]
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = []
    for k in range(128):
        z = 1.0 - 2.0 * (k + 0.5) / 128.0
        rad = math.sqrt(max(0.0, 1.0 - z * z))
        dirs.append([rad * math.cos(golden * k), rad * math.sin(golden * k), z])
    dirs = np.asarray(dirs)
    out["pose_centers"] = centers
    out["pose_ball"] = (centers[:, None, :] + radius * dirs[None, :, :]).reshape(-1, 3)
    look = yaml.safe_load((ROOT / str(cfg["targets"]["look_pose_file"])).read_text(encoding="utf-8"))
    rows = [bc.stowed_hand_pose([float(v) for v in q])[0]
            for q in (look.get("look_poses") or {}).values()]
    out["look"] = np.asarray(rows, dtype=float).reshape(-1, 3)
    stowed = np.asarray(bc.stowed_hand_pose(np.zeros(6))[0], dtype=float).reshape(1, 3)
    out["stowed"] = stowed
    out["zero"] = stowed.copy()
    return out


def _heading_position(layout: dict, world_pos: np.ndarray) -> np.ndarray:
    robot = np.asarray(layout["robot_pos"], dtype=float)
    rel = np.asarray(world_pos, dtype=float) - np.array([robot[0], robot[1], 0.0])
    yaw = float(layout["robot_yaw"])
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], float(world_pos[2]) - NOMINAL_H])


def skill_targets() -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Approach, grasp, lift, place and retreat points for skills, variants and counted seeds."""
    from policy.manipulation.demo_collection import scenes, skill_env
    from policy.manipulation.skills.articulated_open import drawer_demo
    from policy.manipulation.skills.counter_pick import success as counter_success
    from policy.manipulation.skills.floor_pick import success as floor_success
    from policy.manipulation.skills.object_lift import expert as lift_expert
    from policy.manipulation.skills.object_lift import grasp_chooser
    from policy.manipulation.skills.pick_place import success as place_success

    loaders = {"floor_pick": floor_success, "counter_pick": counter_success, "pick_place": place_success}
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for skill in ("floor_pick", "counter_pick", "pick_place"):
        params = loaders[skill].load_strict_success()
        for variant in lift_expert.variant_names(skill):
            cfg = lift_expert.load_variant_config(skill, variant)
            pts: dict[str, list[np.ndarray]] = {k: [] for k in (
                "approach", "grasp", "lift", "above_lift", "place", "above_place", "retreat"
            )}
            for seed in scenes.COUNTED_SEEDS:
                layout = scenes.sample_layout(skill, seed)
                local = skill_env.env_local_layout(skill, layout)
                spec = scenes.OBJECT_SPECS[local["object"]]
                obj = _heading_position(layout, layout["object_pos"])
                expert_cfg = cfg["expert"]
                zone = expert_cfg["good_zone_m"].get(skill)
                dist = math.hypot(obj[0], obj[1])
                if zone and not zone[0] <= dist <= zone[1]:
                    obj[0] += (zone[1] - dist) if dist > zone[1] else (zone[0] - dist)
                obstacles = (grasp_chooser.table_obstacle(NOMINAL_H),) if skill != "floor_pick" else ()
                scene = grasp_chooser.scene_geometry(
                    obj, float(local["object_yaw_heading"]), spec["size_m"],
                    object_shape=spec["shape"], support_z=float(layout["support_z"]) - NOMINAL_H,
                    obstacles=obstacles,
                )
                best = grasp_chooser.choose_grasp(skill, scene, cfg["chooser"]).best
                if best is None:
                    raise RuntimeError(f"no grasp for {skill} {variant} seed {seed}")
                lift_z = float(obj[2]) + float(params["lift_height_m"]) + float(expert_cfg["lift_margin_m"])
                pts["approach"].append(best.approach_start)
                pts["grasp"].append(best.grasp_pos)
                pts["lift"].append([best.grasp_pos[0], best.grasp_pos[1], lift_z])
                pts["above_lift"].append(best.grasp_pos + np.array([0.0, 0.0, 0.12]))
                if skill == "pick_place":
                    plate = np.asarray(local["plate_pos_env"], dtype=float)
                    place_z = float(plate[2]) - NOMINAL_H + 0.5 * 0.04 + 0.005
                    pts["place"].append([plate[0], plate[1], place_z])
                    pts["above_place"].append([plate[0], plate[1], lift_z])
                    pts["retreat"].append([plate[0], plate[1], place_z + 0.06])
            out[(skill, variant)] = {k: np.asarray(v, dtype=float) for k, v in pts.items() if v}
    dcfg = drawer_demo.load_config()
    handle = np.array([float(dcfg["collision"]["handle_x_closed_m"]), 0.0,
                       float(dcfg["collision"]["handle_z_m"])])
    approach = float(dcfg["script"]["approach_offset_m"])
    pull_target = float(dcfg["script"]["pull_target_fraction"]) * float(dcfg["collision"]["drawer_range_m"])
    drawer = {"pregrasp": [], "grasp": [], "pull": []}
    for seed in scenes.COUNTED_SEEDS:
        layout = scenes.sample_layout("drawer", seed)
        drawer["pregrasp"].append(_heading_position(layout, handle + np.array([approach, 0.0, 0.0])))
        drawer["grasp"].append(_heading_position(layout, handle))
        for pull in np.linspace(0.0, pull_target, 15):
            drawer["pull"].append(_heading_position(layout, handle + np.array([-pull, 0.0, 0.0])))
    drawer_arrays = {k: np.asarray(v, dtype=float) for k, v in drawer.items()}
    for variant in drawer_demo.variant_names():
        out[("drawer", str(variant))] = {k: v.copy() for k, v in drawer_arrays.items()}
    return out


def _bilinear(mat, z_grid, psi_grid, z, psi):
    zi = np.clip(np.searchsorted(z_grid, z) - 1, 0, z_grid.size - 2)
    zi = np.where(z <= z_grid[0], 0, np.where(z >= z_grid[-1], z_grid.size - 2, zi))
    pj = np.clip(np.searchsorted(psi_grid, psi) - 1, 0, psi_grid.size - 2)
    pj = np.where(psi <= psi_grid[0], 0, np.where(psi >= psi_grid[-1], psi_grid.size - 2, pj))
    t = np.clip((z - z_grid[zi]) / (z_grid[zi + 1] - z_grid[zi]), 0.0, 1.0)
    u = np.clip((psi - psi_grid[pj]) / (psi_grid[pj + 1] - psi_grid[pj]), 0.0, 1.0)
    return (mat[zi, pj] * (1 - t) * (1 - u) + mat[zi + 1, pj] * t * (1 - u)
            + mat[zi, pj + 1] * (1 - t) * u + mat[zi + 1, pj + 1] * t * u)


def _scatter_bounds(points, z_grid, psi_grid, rmin, rmax):
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    z = pts[:, 2]
    psi = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    r = np.hypot(pts[:, 0], pts[:, 1])
    zi = np.clip(np.searchsorted(z_grid, z, side="right") - 1, 0, z_grid.size - 2)
    pj = np.clip(np.searchsorted(psi_grid, psi, side="right") - 1, 0, psi_grid.size - 2)
    for di in (0, 1):
        for dj in (0, 1):
            flat = (zi + di) * psi_grid.size + (pj + dj)
            np.minimum.at(rmin.reshape(-1), flat, r)
            np.maximum.at(rmax.reshape(-1), flat, r)
    return rmin, rmax


def _fill_columns(mat, z_grid):
    out = mat.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        ok = np.isfinite(col)
        if ok.any():
            out[:, j] = np.interp(z_grid, z_grid[ok], col[ok])
    return out


def _training_base(points, z_grid, psi_grid):
    """Training envelope + per-height direction limits; missing z rows filled between bands."""
    rmin = np.full((z_grid.size, psi_grid.size), np.inf)
    rmax = np.full_like(rmin, -np.inf)
    _scatter_bounds(points, z_grid, psi_grid, rmin, rmax)
    rmin = _fill_columns(rmin, z_grid)
    rmax = _fill_columns(rmax, z_grid)
    zt = points[:, 2]
    pt = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    zi = np.clip(np.searchsorted(z_grid, zt, side="right") - 1, 0, z_grid.size - 2)
    pmin = np.full(z_grid.size, np.inf)
    pmax = np.full(z_grid.size, -np.inf)
    for di in (0, 1):
        np.minimum.at(pmin, zi + di, pt)
        np.maximum.at(pmax, zi + di, pt)
    ok = np.isfinite(pmin)
    pmin = np.interp(z_grid, z_grid[ok], pmin[ok])
    pmax = np.interp(z_grid, z_grid[ok], pmax[ok])
    for _ in range(4):
        t = np.clip((zt - z_grid[zi]) / (z_grid[zi + 1] - z_grid[zi]), 0.0, 1.0)
        lo = pmin[zi] * (1 - t) + pmin[zi + 1] * t
        hi = pmax[zi] * (1 - t) + pmax[zi + 1] * t
        badlo = pt < lo - 1e-9
        badhi = pt > hi + 1e-9
        if not (badlo.any() or badhi.any()):
            break
        for idx in np.where(badlo)[0]:
            pmin[zi[idx]] = min(pmin[zi[idx]], pt[idx] - 1e-4)
            pmin[zi[idx] + 1] = min(pmin[zi[idx] + 1], pt[idx] - 1e-4)
        for idx in np.where(badhi)[0]:
            pmax[zi[idx]] = max(pmax[zi[idx]], pt[idx] + 1e-4)
            pmax[zi[idx] + 1] = max(pmax[zi[idx] + 1], pt[idx] + 1e-4)
    for i in range(z_grid.size):
        valid = np.where((psi_grid >= pmin[i]) & (psi_grid <= pmax[i]))[0]
        if valid.size:
            for j in range(valid[0]):
                rmin[i, j], rmax[i, j] = rmin[i, valid[0]], rmax[i, valid[0]]
            for j in range(valid[-1] + 1, psi_grid.size):
                rmin[i, j], rmax[i, j] = rmin[i, valid[-1]], rmax[i, valid[-1]]
    # No output closer to the base axis than the closest training target at that height.
    dz = z_grid[1] - z_grid[0]
    radius = np.hypot(points[:, 0], points[:, 1])
    floor = np.full(z_grid.size, np.inf)
    for i, z0 in enumerate(z_grid):
        m = np.abs(zt - z0) <= dz * 1.5
        if m.any():
            floor[i] = radius[m].min()
    okf = np.isfinite(floor)
    floor = np.maximum(MIN_RADIUS_M, np.interp(z_grid, z_grid[okf], floor[okf]))
    rmin = np.maximum(rmin, floor[:, None])
    return rmin, rmax, pmin, pmax


def _extend_for_skills(skills, z_grid, psi_grid, rmin, rmax, pmin, pmax):
    """Minimal table extension for skill points outside the training envelope; returns report."""
    extensions: dict[str, dict[str, dict[str, float | int]]] = {}
    for key, groups in skills.items():
        group_ext = {}
        for name, pts in groups.items():
            count = 0
            max_dr = max_psi = max_dz = 0.0
            for p in np.asarray(pts, dtype=float).reshape(-1, 3):
                changed = False
                z = float(np.clip(p[2], z_grid[0], z_grid[-1]))
                if abs(z - p[2]) > 1e-12:
                    max_dz = max(max_dz, abs(z - p[2]))
                    changed = True
                psi = float(np.degrees(np.arctan2(p[1], p[0])))
                r = float(np.hypot(p[0], p[1]))
                zi = int(np.clip(np.searchsorted(z_grid, z, side="right") - 1, 0, z_grid.size - 2))
                t = float(np.clip((z - z_grid[zi]) / (z_grid[zi + 1] - z_grid[zi]), 0.0, 1.0))
                lo_psi = pmin[zi] * (1 - t) + pmin[zi + 1] * t
                hi_psi = pmax[zi] * (1 - t) + pmax[zi + 1] * t
                if psi < lo_psi - 1e-9 or psi > hi_psi + 1e-9:
                    max_psi = max(max_psi, max(lo_psi - psi, psi - hi_psi))
                    pmin[zi] = min(pmin[zi], psi - 1e-5)
                    pmin[zi + 1] = min(pmin[zi + 1], psi - 1e-5)
                    pmax[zi] = max(pmax[zi], psi + 1e-5)
                    pmax[zi + 1] = max(pmax[zi + 1], psi + 1e-5)
                    changed = True
                lo = float(_bilinear(rmin, z_grid, psi_grid, np.array([z]), np.array([psi]))[0])
                hi = float(_bilinear(rmax, z_grid, psi_grid, np.array([z]), np.array([psi]))[0])
                if r < lo - 1e-9 or r > hi + 1e-9:
                    max_dr = max(max_dr, lo - r, r - hi)
                    _scatter_bounds(p, z_grid, psi_grid, rmin, rmax)
                    changed = True
                if changed:
                    count += 1
            if count:
                group_ext[name] = {
                    "n": count, "n_total": len(pts), "max_need_m": round(float(max_dr), 4),
                    "max_psi_need_deg": round(float(max_psi), 4), "max_z_need_m": round(float(max_dz), 4),
                }
        if group_ext:
            extensions[f"{key[0]}/{key[1]}"] = group_ext
    rmin = np.maximum(MIN_RADIUS_M, rmin)
    rmax = np.maximum(rmax, rmin)
    return rmin, rmax, pmin, pmax, extensions


def _blur(arr: np.ndarray, iters: int, axis: int) -> np.ndarray:
    out = arr.copy()
    for _ in range(iters):
        if axis == 0:
            pad = np.pad(out, ((1, 1), (0, 0)), mode="edge")
            out = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
        else:
            pad = np.pad(out, ((0, 0), (1, 1)), mode="edge")
            out = 0.25 * pad[:, :-2] + 0.5 * pad[:, 1:-1] + 0.25 * pad[:, 2:]
    return out


def _blur1d(arr: np.ndarray, iters: int) -> np.ndarray:
    out = arr.copy()
    for _ in range(iters):
        pad = np.pad(out, (1, 1), mode="edge")
        out = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
    return out


def _basis(z, psi, z_grid, psi_grid):
    zi = np.clip(np.searchsorted(z_grid, z, side="right") - 1, 0, z_grid.size - 2)
    pj = np.clip(np.searchsorted(psi_grid, psi, side="right") - 1, 0, psi_grid.size - 2)
    t = np.clip((z - z_grid[zi]) / (z_grid[zi + 1] - z_grid[zi]), 0.0, 1.0)
    u = np.clip((psi - psi_grid[pj]) / (psi_grid[pj + 1] - psi_grid[pj]), 0.0, 1.0)
    return zi, pj, t, u


def _deposit2(field, z, psi, val, z_grid, psi_grid):
    zi, pj, t, u = _basis(z, psi, z_grid, psi_grid)
    n = psi_grid.size
    np.add.at(field.reshape(-1), zi * n + pj, val * (1 - t) * (1 - u))
    np.add.at(field.reshape(-1), (zi + 1) * n + pj, val * t * (1 - u))
    np.add.at(field.reshape(-1), zi * n + pj + 1, val * (1 - t) * u)
    np.add.at(field.reshape(-1), (zi + 1) * n + pj + 1, val * t * u)


def _deposit1(field, z, val, z_grid):
    zi = np.clip(np.searchsorted(z_grid, z, side="right") - 1, 0, z_grid.size - 2)
    t = np.clip((z - z_grid[zi]) / (z_grid[zi + 1] - z_grid[zi]), 0.0, 1.0)
    np.add.at(field, zi, val * (1 - t))
    np.add.at(field, zi + 1, val * t)


def _enforce_support(points, z_grid, psi_grid, rmin, rmax, pmin, pmax, z_lo, z_hi):
    """Smoothly enforce training+skill support points (<= ENFORCE_TOL_M) and training dir bounds."""
    pz = points[:, 2]
    px = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    pr = np.hypot(points[:, 0], points[:, 1])
    angtol = np.degrees(ENFORCE_TOL_M / np.maximum(pr, 0.2))
    zi = np.clip(np.searchsorted(z_grid, pz, side="right") - 1, 0, z_grid.size - 2)
    tz = np.clip((pz - z_grid[zi]) / (z_grid[zi + 1] - z_grid[zi]), 0.0, 1.0)
    for _ in range(ENFORCE_ITERS):
        lo_lim = pmin[zi] * (1 - tz) + pmin[zi + 1] * tz
        hi_lim = pmax[zi] * (1 - tz) + pmax[zi + 1] * tz
        need_lo = np.maximum(0.0, lo_lim - px - angtol)
        need_hi = np.maximum(0.0, px - hi_lim - angtol)
        if need_lo.any() or need_hi.any():
            dep_lo = np.zeros_like(pmin)
            dep_hi = np.zeros_like(pmax)
            m = need_lo > 0
            _deposit1(dep_lo, pz[m], need_lo[m] + 0.0005, z_grid)
            m = need_hi > 0
            _deposit1(dep_hi, pz[m], need_hi[m] + 0.0005, z_grid)
            pmin = np.maximum(z_lo, pmin - _blur1d(dep_lo, KSMOOTH))
            pmax = np.minimum(z_hi, pmax + _blur1d(dep_hi, KSMOOTH))
        p_eff = np.clip(px, np.interp(pz, z_grid, pmin), np.interp(pz, z_grid, pmax))
        lo = _bilinear(rmin, z_grid, psi_grid, pz, p_eff)
        hi = _bilinear(rmax, z_grid, psi_grid, pz, p_eff)
        need_min = np.maximum(0.0, lo - pr - ENFORCE_TOL_M)
        need_max = np.maximum(0.0, pr - hi - ENFORCE_TOL_M)
        if not (need_min.any() or need_max.any()):
            if not (need_lo.any() or need_hi.any()):
                break
            continue
        dep_min = np.zeros_like(rmin)
        dep_max = np.zeros_like(rmax)
        m = need_min > 0
        _deposit2(dep_min, pz[m], p_eff[m], need_min[m] + 0.0005, z_grid, psi_grid)
        m = need_max > 0
        _deposit2(dep_max, pz[m], p_eff[m], need_max[m] + 0.0005, z_grid, psi_grid)
        for _ in range(KSMOOTH):
            dep_min = _blur(_blur(dep_min, 1, 1), 1, 0)
            dep_max = _blur(_blur(dep_max, 1, 1), 1, 0)
        rmin = np.maximum(MIN_RADIUS_M, rmin - dep_min)
        rmax = rmax + dep_max
    return rmin, rmax, pmin, pmax


def build_table() -> dict:
    training = training_points()
    all_train = np.vstack(list(training.values()))
    z_min, z_max = float(all_train[:, 2].min()), float(all_train[:, 2].max())
    psi_train = np.degrees(np.arctan2(all_train[:, 1], all_train[:, 0]))
    psi_lo, psi_hi = float(psi_train.min()), float(psi_train.max())
    z_grid = np.linspace(z_min, z_max, NZ)
    psi_grid = np.linspace(psi_lo, psi_hi, NP)
    rmin, rmax, pmin, pmax = _training_base(all_train, z_grid, psi_grid)
    skills = skill_targets()
    rmin, rmax, pmin, pmax, extensions = _extend_for_skills(
        skills, z_grid, psi_grid, rmin, rmax, pmin, pmax
    )
    support = [all_train] + [pts for groups in skills.values() for pts in groups.values()]
    support = np.vstack(support)
    rmin = _blur(_blur(rmin, BZ, 0), BP, 1)
    rmax = _blur(_blur(rmax, BZ, 0), BP, 1)
    pmin = _blur1d(pmin, PSI_BLUR)
    pmax = _blur1d(pmax, PSI_BLUR)
    rmin, rmax, pmin, pmax = _enforce_support(
        support, z_grid, psi_grid, rmin, rmax, pmin, pmax, psi_lo, psi_hi
    )
    for _ in range(OUT_PASSES):
        rmax = np.maximum(rmax, _blur(_blur(rmax, 1, 1), 1, 0))
        rmin = np.minimum(rmin, _blur(_blur(rmin, 1, 1), 1, 0))
        rmin = np.maximum(MIN_RADIUS_M, np.minimum(rmin, rmax))
        pmin = np.maximum(psi_lo, np.minimum(pmin, _blur1d(pmin, 1)))
        pmax = np.minimum(psi_hi, np.maximum(pmax, _blur1d(pmax, 1)))
    rmin = np.round(rmin, 4)
    rmax = np.round(rmax, 4)
    pmin = np.maximum(psi_lo, np.round(pmin, 4))
    pmax = np.minimum(psi_hi, np.round(pmax, 4))
    rmin = np.maximum(MIN_RADIUS_M, np.minimum(rmin, rmax))
    return {
        "z_grid": z_grid, "psi_grid": psi_grid, "r_min": rmin, "r_max": rmax,
        "psi_min_deg": pmin, "psi_max_deg": pmax,
        "extensions": extensions,
        "training_points": training, "skill_points": skills,
    }


def write_config(path: Path, table: dict) -> None:
    z = table["z_grid"]
    psi = table["psi_grid"]
    lines = [
        "# Command guard reach table: least and greatest hand radius per height z and direction psi,",
        "# per-height direction limits and hand target speed / turn-rate limits (metres, degrees).",
        "# Built from TRAINING targets only (outputs/whole_body_v3/target_pool.npz, arm-aware",
        "# reachable pose set balls, look/stowed/zero poses); gaps between training height bands are",
        "# linearly filled per direction, with no extension beyond training heights/directions.",
        "# Rebuild with policy/locomotion/bodies/build_command_guard.py. Skill extensions needed:",
    ]
    if table["extensions"]:
        for key in sorted(table["extensions"]):
            for name, info in table["extensions"][key].items():
                lines.append(
                    f"#   {key} {name}: {info['n']}/{info['n_total']} pts outside, "
                    f"max r need {info['max_need_m']:.4f} m, max psi need "
                    f"{info['max_psi_need_deg']:.3f} deg, max z need {info['max_z_need_m']:.4f} m"
                )
    else:
        lines.append("#   none")
    lines += [
        "schema: 3",
        "reachable:",
        "  z_grid_m: [" + ", ".join(f"{v:.6f}" for v in z) + "]",
        "  psi_grid_deg: [" + ", ".join(f"{v:.6f}" for v in psi) + "]",
        "  psi_min_deg: [" + ", ".join(f"{v:.4f}" for v in table["psi_min_deg"]) + "]",
        "  psi_max_deg: [" + ", ".join(f"{v:.4f}" for v in table["psi_max_deg"]) + "]",
        "  r_min_m:",
    ]
    for row in table["r_min"]:
        lines.append("  - [" + ", ".join(f"{v:.4f}" for v in row) + "]")
    lines.append("  r_max_m:")
    for row in table["r_max"]:
        lines.append("  - [" + ", ".join(f"{v:.4f}" for v in row) + "]")
    lines += ["limits:", "  max_hand_speed_mps: 0.8", "  max_turn_rate_rad_s: 2.0"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)
    table = build_table()
    write_config(args.output, table)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes, "
          f"{table['z_grid'].size}x{table['psi_grid'].size} table, "
          f"r {table['r_min'].min():.3f}..{table['r_max'].max():.3f} m, "
          f"skill extension groups {len(table['extensions'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
