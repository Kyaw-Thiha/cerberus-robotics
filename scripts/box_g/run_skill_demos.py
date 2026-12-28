#!/usr/bin/env python3
"""Run scripted skill demos, either as a host wrapper or in-container (--run-inside)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.demo_collection import scenes, skill_runner, skill_videos
from policy.manipulation.skills.counter_pick import success as counter_success
from policy.manipulation.skills.floor_pick import success as floor_success
from policy.manipulation.skills.object_lift import expert as expert_mod
from policy.manipulation.skills.pick_place import success as pick_place_success

SKILL_PREDICATES = {
    "floor_pick": (floor_success.floor_pick_success, floor_success.load_strict_success),
    "counter_pick": (counter_success.counter_pick_success, counter_success.load_strict_success),
    "pick_place": (pick_place_success.pick_place_success, pick_place_success.load_strict_success),
}
# Extra per-step values saved in every trace, so failures can be explained without a rerun.
TRACE_KEYS = (
    "finger_force_n", "gripper_pos", "root_pos_world", "root_quat_world", "root_lin_vel_b", "root_ang_vel_b",
)
DRAWER_TRAJ_KEYS = (
    "drawer_joint_pos", "handle_pos", "handle_quat", "handle_pos_world",
    "handle_quat_world", "cabinet_pos_world", "cabinet_quat_world",
)
DIAGNOSTIC_TRACE_KEYS = ("hold_depth_m", "hold_depth_possible_m", "object_slip_m")
SETTING_KEYS = (
    "skill", "layout_skill", "variant", "seed_list", "seeds", "episodes",
    "object_mass_kg", "object_friction", "try_masses_kg", "try_frictions", "out", "name",
)


def load_settings_doc(path: str | Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read settings plus optional stop rules and ladder config carried in the same file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("settings") if isinstance(raw, Mapping) else raw
    rules = raw.get("step_rules") if isinstance(raw, Mapping) else None
    ladder_cfg = raw.get("ladder_config") if isinstance(raw, Mapping) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: settings file must hold a non-empty list")
    settings: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"{path}: setting {i} is not a mapping")
        unknown = sorted(set(item) - set(SETTING_KEYS))
        if unknown:
            raise ValueError(f"{path}: setting {i} has unknown keys {unknown}")
        entry = dict(item)
        if "episodes" in entry and entry["episodes"] is not None:
            entry["episodes"] = int(entry["episodes"])
        for key in ("object_mass_kg", "object_friction"):
            if entry.get(key) is not None:
                entry[key] = float(entry[key])
                if not entry[key] > 0.0:
                    raise ValueError(f"{path}: setting {i} {key} must be > 0")
        settings.append(entry)
    if rules is not None and not isinstance(rules, list):
        raise ValueError(f"{path}: step_rules must be a list")
    if ladder_cfg is not None and not isinstance(ladder_cfg, Mapping):
        raise ValueError(f"{path}: ladder_config must be a mapping")
    return settings, list(rules or []), dict(ladder_cfg or {})


def _setting_seeds_layouts(skill: str, setting: Mapping[str, Any]) -> tuple[list[int], list[dict[str, Any]]]:
    layout_skill = str(setting.get("layout_skill") or skill)
    seeds = list(setting.get("seeds") or [])
    if not seeds:
        seed_list = str(setting.get("seed_list") or "demos_smoke")
        episodes = int(setting.get("episodes") or len(scenes.seed_list(seed_list)))
        seeds = list(scenes.seed_list(seed_list)[:episodes])
    if not seeds:
        raise ValueError("a setting must select at least one seed")
    grip_test = skill == "grip_test" or str(setting.get("variant") or "") == "grip_test"
    if grip_test:
        layouts = [scenes.sample_grip_test_layout(layout_skill, int(seed)) for seed in seeds]
    else:
        layouts = [scenes.sample_layout(layout_skill, int(seed)) for seed in seeds]
    if layout_skill != skill:
        layouts = [{**lay, "layout_skill": layout_skill} for lay in layouts]
    # One value per try: a simulator step costs the same for 5 and for 20 robots, so all settings run side by side.
    for key, values in (("object_mass_kg", setting.get("try_masses_kg")),
                        ("object_friction", setting.get("try_frictions"))):
        if values is not None:
            if len(values) != len(layouts):
                raise ValueError(f"{len(values)} values of {key} for {len(layouts)} tries")
            layouts = [{**lay, key: float(value)} for lay, value in zip(layouts, values)]
    return seeds, layouts


def _selected_seeds(args: argparse.Namespace, limit: int | None = None) -> list[int]:
    raw = getattr(args, "seeds", None)
    if raw:
        seeds = [int(x) for x in str(raw).split(",") if str(x).strip()]
    else:
        seeds = list(scenes.seed_list(str(args.seed_list))[: int(args.episodes)])
    return seeds[: int(limit)] if limit is not None else seeds


def _drawer_demo():
    path = _REPO_ROOT / "policy/manipulation/skills/articulated_open/drawer_demo.py"
    if not path.is_file():
        raise ImportError(f"drawer run adapter not found: {path}")
    from policy.manipulation.skills.articulated_open import drawer_demo

    return drawer_demo


def _skill_predicate(skill: str):
    if skill in SKILL_PREDICATES:
        return SKILL_PREDICATES[skill]
    if skill == "drawer":
        return _drawer_demo().predicate_and_params()
    raise KeyError(f"unknown skill {skill!r}; known: {sorted(list(SKILL_PREDICATES) + ['drawer'])}")


def _drawer_variants() -> list[str]:
    path = _REPO_ROOT / "policy/manipulation/skills/articulated_open/drawer_demo.py"
    if not path.is_file():
        return []
    return list(_drawer_demo().variant_names())


def _drawer_not_run(args: argparse.Namespace, seeds: list[int], variant: str, reason: str) -> int:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out.with_suffix(".summary.json")
    summary = {
        "skill": "drawer",
        "body": str(args.body),
        "variant": variant,
        "label": skill_runner.LABEL,
        "status": "NOT_RUN",
        "reason": reason,
        "seeds": seeds,
        "episodes": [],
        "successes": 0,
        "success_rate": 0.0,
        "kept": 0,
        "lidar_mode": str(_drawer_demo().lidar_mode()),
    }
    _write_json_atomic(summary_path, summary)
    final = {
        "skill": "drawer", "body": str(args.body), "variant": variant,
        "status": "NOT_RUN", "reason": reason, "lidar_mode": summary["lidar_mode"],
        "summary": str(summary_path),
        "kept": 0, "episodes": 0, "successes": 0, "success_rate": 0.0,
    }
    print(json.dumps(final, sort_keys=True), flush=True)
    return 0


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skill")
    ap.add_argument("--list-variants", action="store_true",
                    help="print this skill's variant names as a JSON list and exit")
    ap.add_argument("--body", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="stop each episode after this many steps (default: episode max)")
    ap.add_argument("--seed-list", default="demos_smoke")
    ap.add_argument("--seeds", default=None,
                    help="comma-separated explicit seeds (overrides --seed-list)")
    ap.add_argument("--variant", default="default",
                    help="named script variant (see policy/manipulation/skills/object_lift/variants.yaml)")
    ap.add_argument("--weight-estimator", choices=("on", "off"), default="off")
    ap.add_argument("--command-guard", choices=("on", "off"), default="off")
    ap.add_argument("--object-mass-kg", type=float, default=None,
                    help="simulator-only object mass override in kg (never sent to the script)")
    ap.add_argument("--object-friction", type=float, default=None,
                    help="simulator-only object friction override (never sent to the script)")
    ap.add_argument("--settings-file", default=None,
                    help="JSON list of skill/variant/seed-list/mass/friction settings for one launch per scene")
    ap.add_argument("--grip-slip-max-m", type=float, default=None)
    ap.add_argument("--video-mode", choices=("small", "big", "off"), default="small")
    ap.add_argument("--out", default="outputs/s25_status/demos/smoke.hdf5")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-inside", action="store_true", help="internal: build the sim env inside the container")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    return ap


def _robot_env_extra(data: Any) -> dict[str, str]:
    """Map the configured host robot USD to its container path for the simulator container."""
    from scripts.box import box_jobs

    return box_jobs._robot_usd_extra_env(data)


def _inside_argv(args: argparse.Namespace) -> list[str]:
    from scripts.box import box_jobs

    out_host = Path(str(args.out)).resolve()
    out_container = box_jobs.to_container(out_host, box_jobs.host_data_dir(args))
    common = [
        "--run-inside", "--body", str(args.body),
        "--checkpoint", str(args.checkpoint),
        "--weight-estimator", str(getattr(args, "weight_estimator", "off")),
        "--command-guard", str(getattr(args, "command_guard", "off")),
        "--device", str(args.device), "--seed", str(int(args.seed)),
        "--video-mode", str(getattr(args, "video_mode", "small")),
    ]
    if getattr(args, "grip_slip_max_m", None) is not None:
        common += ["--grip-slip-max-m", str(float(args.grip_slip_max_m))]
    if getattr(args, "settings_file", None):
        settings_host = Path(str(args.settings_file)).resolve()
        settings_container = box_jobs.to_container(settings_host, box_jobs.host_data_dir(args))
        return [
            *common, "--settings-file", str(settings_container), "--out", str(out_container),
        ]
    return [
        *common, "--skill", str(args.skill), "--episodes", str(int(args.episodes)),
        *(
            ["--max-steps", str(int(args.max_steps))]
            if getattr(args, "max_steps", None) is not None else []
        ),
        "--seed-list", str(args.seed_list), "--variant", str(getattr(args, "variant", "default")),
        *(["--seeds", str(args.seeds)] if getattr(args, "seeds", None) else []),
        *(
            ["--object-mass-kg", str(float(args.object_mass_kg))]
            if getattr(args, "object_mass_kg", None) is not None else []
        ),
        *(
            ["--object-friction", str(float(args.object_friction))]
            if getattr(args, "object_friction", None) is not None else []
        ),
        "--out", str(out_container),
    ]


def _action_full(cmd: Any) -> np.ndarray:
    if cmd is None:
        return np.zeros(skill_runner.ACTION_FULL_DIM, dtype=np.float32)
    base = np.asarray(getattr(cmd, "base_lin_vel", np.zeros(2)), dtype=np.float32)
    return np.concatenate(
        [
            np.asarray(cmd.hand_pos, dtype=np.float32),
            np.asarray(cmd.hand_quat, dtype=np.float32),
            [float(cmd.gripper)],
            base,
        ]
    ).astype(np.float32)


def _state_obs(state: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "joint_pos": np.asarray(state["joint_pos"], dtype=np.float32),
        "joint_vel": np.asarray(state["joint_vel"], dtype=np.float32),
        "eef_pos": np.asarray(state["ee_pos"], dtype=np.float32),
        "eef_quat": np.asarray(state["ee_quat"], dtype=np.float32),
        "gripper_pos": np.asarray(state["gripper_pos"], dtype=np.float32),
    }


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _encode_mp4(path: Path, frames: list[np.ndarray], fps: int, ffmpeg_bin: str) -> None:
    """Encode RGB frames to H.264 mp4; raise on ffmpeg failure."""
    if not frames:
        raise ValueError("no video frames")
    h, w = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg_bin == "ffmpeg" and shutil.which("ffmpeg") is None:
        import imageio_ffmpeg  # the simulator image ships its own ffmpeg here

        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(int(fps)), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited {rc}: {stderr.strip()[-300:]}")


def _apply_object_physics(args: argparse.Namespace, env: Any,
                          layouts: Sequence[Mapping[str, Any]], summary: dict[str, Any]) -> None:
    """Resolve setting > layout > catalogue mass and friction, apply, read back, record in summary."""
    if getattr(env, "object_asset", None) is None:
        summary["applied_object_mass_kg"] = []
        summary["applied_object_friction"] = []
        return
    object_name = layouts[0].get("object") if layouts else None
    spec = scenes.OBJECT_SPECS.get(str(object_name)) if object_name is not None else None
    catalogue = None if spec is None else float(spec["mass_kg"])
    setting_mass = getattr(args, "object_mass_kg", None)
    setting_friction = getattr(args, "object_friction", None)
    layout_override = any(
        layout.get("object_mass_kg") is not None or layout.get("object_friction") is not None
        for layout in layouts
    )
    any_override = setting_mass is not None or setting_friction is not None or layout_override
    settings_launch = bool(getattr(args, "_settings_launch", False))
    apply = settings_launch or (any_override and (layout_override or setting_friction is not None))
    base = env.base_object_physics() if apply and hasattr(env, "base_object_physics") else {}
    base_masses = list(base.get("mass_kg") or [])
    base_frictions = list(base.get("friction") or [])
    masses: list[float | None] = []
    frictions: list[float | None] = []
    for index, layout in enumerate(layouts):
        lay_mass = layout.get("object_mass_kg")
        lay_friction = layout.get("object_friction")
        fallback_mass = catalogue if catalogue is not None else (
            base_masses[index] if index < len(base_masses) else None)
        fallback_friction = base_frictions[index] if index < len(base_frictions) else None
        mass = setting_mass if setting_mass is not None else (
            lay_mass if lay_mass is not None else fallback_mass)
        friction = setting_friction if setting_friction is not None else (
            lay_friction if lay_friction is not None else fallback_friction)
        masses.append(None if mass is None else float(mass))
        frictions.append(None if friction is None else float(friction))
    if apply:
        # Every settings launch re-applies explicit values so nothing carries over from the last setting.
        env.set_object_physics(masses=masses, frictions=frictions)
        readback = env.read_object_physics()
        summary["applied_object_mass_kg"] = readback["mass_kg"][: len(layouts)]
        summary["applied_object_friction"] = readback["friction"][: len(layouts)]
    elif any_override:
        summary["applied_object_mass_kg"] = masses
        summary["applied_object_friction"] = frictions
    elif hasattr(env.object_asset, "set_masses_index"):
        readback = env.read_object_physics()
        summary["applied_object_mass_kg"] = readback["mass_kg"][: len(layouts)]
        summary["applied_object_friction"] = readback["friction"][: len(layouts)]
    else:
        summary["applied_object_mass_kg"] = masses
        summary["applied_object_friction"] = frictions
    summary["object_mass_source"] = (
        "setting" if setting_mass is not None else ("layout" if layout_override else "catalogue"))
    summary["object_friction_source"] = (
        "setting" if setting_friction is not None else ("layout" if layout_override else "base"))


def _execute_one(args: argparse.Namespace, env: Any, seeds: list[int],
                 layouts: list[dict[str, Any]], *, close_env: bool = True) -> dict[str, Any]:
    """Run episodes for one setting on a built RealSkillEnv and write HDF5 plus summary."""
    import h5py

    skill = str(args.skill)
    if skill == "grip_test":
        predicate, load_params = None, None
        params = None
    else:
        predicate, load_params = _skill_predicate(skill)
        params = load_params()
    variant = str(getattr(args, "variant", "default"))
    if skill == "grip_test":
        from policy.manipulation.skills.object_lift import grasp_chooser as chooser_mod

        expert_cfg = expert_mod.load_expert_config()
        chooser_cfg = chooser_mod.load_chooser_config()
    elif skill == "drawer":
        drawer = _drawer_demo()
        unavailable = drawer.variant_unavailable(variant, args)
        if unavailable:
            reason = unavailable if isinstance(unavailable, str) else f"variant {variant!r} unavailable"
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            summary_path = out.with_suffix(".summary.json")
            summary = {
                "skill": "drawer", "body": str(args.body), "variant": variant,
                "label": skill_runner.LABEL, "status": "NOT_RUN", "reason": reason,
                "seeds": seeds, "episodes": [], "successes": 0, "success_rate": 0.0, "kept": 0,
                "lidar_mode": str(drawer.lidar_mode()),
            }
            _write_json_atomic(summary_path, summary)
            final = {
                "skill": "drawer", "body": str(args.body), "variant": variant,
                "status": "NOT_RUN", "reason": reason, "lidar_mode": summary["lidar_mode"],
                "summary": str(summary_path),
                "kept": 0, "episodes": 0, "successes": 0, "success_rate": 0.0,
            }
            print(json.dumps(final, sort_keys=True), flush=True)
            return final
        expert_cfg = drawer.load_variant_config(variant)
        chooser_cfg = None
    else:
        variant_cfg = expert_mod.load_variant_config(skill, variant)
        expert_cfg = variant_cfg["expert"]
        chooser_cfg = variant_cfg["chooser"]
    env.set_layouts(layouts)
    env_cfg = skill_env_module().load_env_config()
    max_steps = int(env_cfg["max_episode_steps"])
    if getattr(args, "max_steps", None) is not None:
        max_steps = max(1, min(max_steps, int(args.max_steps)))
    write_every = max(1, round(float(env_cfg["record_write_interval_sim_s"]) / float(env.step_dt)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out.with_suffix(".summary.json")
    h5_path = out
    _log(f"[skill-demos] skill={args.skill} body={args.body} envs={len(layouts)}")
    summary: dict[str, Any] = {
        "skill": str(args.skill),
        "body": str(args.body),
        "label": skill_runner.LABEL,
        "variant": variant,
        "weight_estimator": str(getattr(args, "weight_estimator", "off")),
        "command_guard": str(getattr(args, "command_guard", "off")),
        "object_mass_kg": (
            None if getattr(args, "object_mass_kg", None) is None else float(args.object_mass_kg)
        ),
        "object_friction": (
            None if getattr(args, "object_friction", None) is None else float(args.object_friction)
        ),
        "checkpoint": str(getattr(args, "checkpoint", "")),
        "video_mode": str(getattr(args, "video_mode", "small")),
        "seed_list": str(args.seed_list),
        "seeds": seeds,
        "setup_failures": [],
        "episodes": [],
    }

    summary["step_dt_s"] = env.step_dt
    summary["recording_dt_s"] = env.recording_dt
    summary["num_envs"] = env.num_envs
    summary["max_steps"] = int(max_steps)
    summary["object_bbox"] = None
    summary["status"] = "RUNNING"
    if skill == "drawer":
        summary["lidar_mode"] = str(_drawer_demo().lidar_mode())
    _apply_object_physics(args, env, layouts, summary)
    h5_file = h5py.File(str(h5_path), "w")
    h5_file.attrs["label"] = skill_runner.LABEL
    h5_file.attrs["study_data"] = False
    h5_file.attrs["skill"] = str(args.skill)
    h5_file.attrs["body"] = str(args.body)
    h5_file.attrs["predicate_version"] = f"{args.skill}_v1"
    written = 0
    try:
        states, setup_ok = env.reset_and_settle()
        states = list(states)[: len(layouts)]
        setup_ok = np.asarray(setup_ok, dtype=bool)[: len(layouts)]
        bbox_report = getattr(env, "object_bbox", None)
        summary["object_bbox"] = bbox_report
        if bbox_report is not None and not bool(bbox_report.get("ok", False)):
            summary["status"] = "OBJECT_BBOX_MISMATCH"
            _log(f"[skill-demos] WARNING object bbox mismatch: {bbox_report}")
        else:
            summary["status"] = "OK"
        for i, ok in enumerate(setup_ok.tolist()):
            if not ok:
                summary["setup_failures"].append({"env_index": i, "seed": seeds[i]})
                summary["episodes"].append(
                    {"env_index": i, "seed": seeds[i], "success": False, "failure_tag": "setup",
                     "steps": 0, "attempts": 0, "reason": "object not within 1 cm of its layout place"}
                )
        experts = skill_env_module().make_experts(
            str(args.skill), layouts, expert_cfg, params,
            chooser_cfg=chooser_cfg, nominal_height=float(env.nominal_height),
        )
        active = np.asarray(setup_ok, dtype=bool).copy()
        trajectories = [
            {
                "object_pos": [], "ee_pos": [], "ee_quat": [], "object_pos_world": [],
                "object_quat_world": [], "camera_pos_world": [], "camera_quat_world": [],
                "finger_contact": [], "gripper_closed": [], "fallen": [],
                **{key: [] for key in TRACE_KEYS},
                **({key: [] for key in DRAWER_TRAJ_KEYS} if skill == "drawer" else {}),
            }
            for _ in layouts
        ]
        drawer_lowers = [np.asarray(states[i].get("drawer_joint_lower", []), dtype=float) for i in range(len(layouts))]
        drawer_uppers = [np.asarray(states[i].get("drawer_joint_upper", []), dtype=float) for i in range(len(layouts))]
        plate_centers = [np.asarray(states[i].get("plate_center_world", np.zeros(3)), dtype=float) for i in range(len(layouts))]
        plate_halves = [np.asarray(states[i].get("plate_half_extents", np.zeros(2)), dtype=float) for i in range(len(layouts))]
        obs_rows: list[list[dict[str, np.ndarray]]] = [[] for _ in layouts]
        actions_full: list[list[np.ndarray]] = [[] for _ in layouts]
        phases: list[list[str]] = [[] for _ in layouts]
        cameras: list[list[np.ndarray]] = [[] for _ in layouts]
        videos: dict[int, Any] = {}
        first_video: dict[str, Any] = {"success": None, "failure": None}
        video_cfg = dict(env_cfg.get("video") or {})
        video_mode = str(getattr(args, "video_mode", "small"))
        video_fps = int(video_cfg.get("fps", 25))
        video_ffmpeg = str(video_cfg.get("ffmpeg_bin", "ffmpeg"))
        big_videos: list[str] = []
        video_checks: list[str] = []
        video_errors: list[dict[str, Any]] = []
        setup_snapshot = [states[i].copy() for i in range(len(layouts))]

        def finalize(i: int, cmd: Any, steps: int, post_fallen: bool = False) -> None:
            nonlocal written
            eep = np.asarray(trajectories[i]["ee_pos"], dtype=float)
            objp = np.asarray(trajectories[i]["object_pos"], dtype=float)
            contact = np.asarray(trajectories[i]["finger_contact"], dtype=bool)
            fallen_arr = np.asarray(trajectories[i]["fallen"], dtype=bool)
            closed = np.asarray(trajectories[i]["gripper_closed"], dtype=bool)
            if skill == "drawer":
                jp_arr = np.asarray(trajectories[i]["drawer_joint_pos"], dtype=float)
                traj = {
                    "joint_pos": jp_arr,
                    "joint_lower": drawer_lowers[i],
                    "joint_upper": drawer_uppers[i],
                    "dt": env.recording_dt,
                    "task": "drawer",
                }
                pred = predicate(traj, params) if jp_arr.shape[0] >= 2 else None
            elif skill == "pick_place":
                if objp.shape[0] >= 2:
                    # World frame: in the heading frame a resting cube "moves" whenever the robot sways.
                    cube_w = np.asarray(trajectories[i]["object_pos_world"], dtype=float)
                    vel = np.gradient(cube_w, env.recording_dt, axis=0)
                    contact_any = np.all(contact, axis=1) if contact.ndim == 2 else contact
                    traj = {
                        "cube_pos": cube_w, "cube_vel": vel, "gripper_closed": closed,
                        # The predicate uses the hand only for its distance to the cube.
                        "gripper_contact": contact_any, "ee_pos": cube_w + (eep - objp),
                        "plate_center": plate_centers[i], "plate_half_extents": plate_halves[i],
                        "dt": env.recording_dt,
                    }
                    pred = predicate(traj, params)
                else:
                    pred = None
            else:
                traj = {
                    "object_pos": objp, "ee_pos": eep,
                    "finger_contact": contact, "fallen": fallen_arr,
                    "dt": env.recording_dt,
                }
                pred = predicate(traj, params) if predicate is not None and objp.shape[0] >= 2 else None
            diag = None
            if i < len(experts):
                diagnose = getattr(experts[i], "diagnostics", None)
                if callable(diagnose):
                    try:
                        raw_diag = diagnose()
                        diag = dict(raw_diag) if isinstance(raw_diag, Mapping) else None
                    except Exception as exc:  # noqa: BLE001 - a broken diagnostics hook must not lose the try
                        diag = {"error": f"{type(exc).__name__}: {exc}"}
            if skill == "grip_test":
                slip_max = getattr(args, "grip_slip_max_m", None)
                if not isinstance(diag, Mapping):
                    grip_ok = slip_max is None
                elif slip_max is None:
                    grip_ok = True
                else:
                    slip = diag.get("object_slip_m")
                    grip_ok = (
                        isinstance(slip, (int, float)) and not isinstance(slip, bool)
                        and float(slip) <= float(slip_max)
                    )
                success = bool(cmd is not None and getattr(cmd, "success", False) and grip_ok)
            else:
                success = bool(pred is not None and getattr(pred, "strict_success", False) and cmd is not None and cmd.success)
            failure_tag = None
            if not success:
                if post_fallen:
                    failure_tag = "fall"
                elif cmd is not None and cmd.failure_tag:
                    failure_tag = cmd.failure_tag
                elif skill == "grip_test":
                    failure_tag = (
                        str((diag or {}).get("fail_reason") or "slip")
                        if isinstance(diag, Mapping) else "slip"
                    )
                elif bool(np.any(fallen_arr)):
                    failure_tag = "fall"
                elif pred is not None and skill == "pick_place":
                    if not bool(getattr(pred, "picked", True)):
                        failure_tag = "grasp"
                    elif not bool(getattr(pred, "held_through", True)):
                        failure_tag = "drop"
                    else:
                        failure_tag = "lift"
                elif pred is not None:
                    if bool(getattr(pred, "not_dropped", True)) is False:
                        failure_tag = "drop"
                    elif bool(getattr(pred, "not_fallen", True)) is False:
                        failure_tag = "fall"
                    else:
                        failure_tag = "lift"
                else:
                    failure_tag = "reach"
                if failure_tag == "setup":
                    failure_tag = "lift"
            summary["episodes"].append(
                {
                    "env_index": i, "seed": seeds[i], "success": success,
                    "failure_tag": failure_tag if not success else None,
                    "steps": int(steps), "attempts": int(getattr(cmd, "attempts", 1) if cmd else 1),
                    "reason": "" if success else str(getattr(pred, "reason", "")) if pred is not None else (
                        str((diag or {}).get("fail_reason") or failure_tag or "too few samples")
                        if isinstance(diag, Mapping) else "too few samples"
                    ),
                    "diagnostics": diag,
                }
            )
            if objp.shape[0]:
                trace_dir = h5_path.parent / "traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                diag_map = diag if isinstance(diag, Mapping) else {}
                diag_arrays = {
                    key: np.asarray(
                        np.nan if diag_map.get(key) is None else diag_map.get(key), dtype=float
                    )
                    for key in DIAGNOSTIC_TRACE_KEYS
                }
                np.savez_compressed(
                    trace_dir / f"{h5_path.stem}__{skill}_seed{seeds[i]}.npz", object_pos=objp, ee_pos=eep,
                    ee_quat=np.asarray(trajectories[i]["ee_quat"]), asked=np.asarray(actions_full[i]),
                    finger_contact=contact, object_quat_world=np.asarray(trajectories[i]["object_quat_world"]),
                    phase=np.asarray(phases[i]), success=success,
                    diagnostics_json=np.asarray(json.dumps(diag_map, sort_keys=True)),
                    **diag_arrays,
                    **{key: np.asarray(trajectories[i][key]) for key in TRACE_KEYS},
                    **({key: np.asarray(trajectories[i][key]) for key in DRAWER_TRAJ_KEYS} if skill == "drawer" else {}),
                )
            frames_i = videos.get(i)
            if video_mode == "big":
                checks = []
                if hasattr(env, "video_end_checks"):
                    checks = list(env.video_end_checks(i))
                    video_checks.extend(checks)
                if frames_i:
                    layout = layouts[i]
                    layout_skill = str(layout.get("layout_skill") or layout.get("skill") or skill)
                    try:
                        cell = scenes.layout_cell(layout_skill, layout)
                    except ValueError:
                        cell = None
                    lines = skill_videos.episode_lines(
                        str(args.body), skill, cell, diag, success, failure_tag
                    )
                    annotated = (
                        skill_videos.AnnotatedFrames(frames_i, lines)
                        if isinstance(frames_i, skill_videos.FrameBuffer)
                        else skill_videos.annotate_episode_frames(frames_i, lines)
                    )
                    tag = getattr(args, "_setting_tag", None)
                    prefix = f"{tag}__" if tag else ""
                    path = out.parent / "videos" / (
                        f"{prefix}{args.body}__{skill}__seed{seeds[i]}__{failure_tag or 'success'}.mp4"
                    )
                    try:
                        _encode_mp4(path, annotated, video_fps, video_ffmpeg)
                        big_videos.append(str(path))
                    except Exception as exc:  # noqa: BLE001
                        video_errors.append(
                            {"seed": int(seeds[i]), "error": f"{type(exc).__name__}: {exc}", "checks": checks}
                        )
                    finally:
                        if isinstance(frames_i, skill_videos.FrameBuffer):
                            frames_i.close(remove=True)
            elif frames_i:
                if success and first_video["success"] is None:
                    first_video["success"] = (seeds[i], "success", frames_i)
                elif not success and first_video["failure"] is None:
                    first_video["failure"] = (seeds[i], failure_tag or "fail", frames_i)
            if success:
                full = np.asarray(actions_full[i], dtype=np.float32)
                actions7 = np.concatenate(
                    [full[:, :3], np.zeros((full.shape[0], 3), dtype=np.float32), full[:, 7:8]], axis=1
                )
                init_state = {
                    "articulation": {
                        "robot": {
                            "joint_position": np.asarray(setup_snapshot[i]["joint_pos"], dtype=np.float32)[None, :],
                            "joint_velocity": np.asarray(setup_snapshot[i]["joint_vel"], dtype=np.float32)[None, :],
                            "root_pose": np.concatenate(
                                [setup_snapshot[i]["root_pos_world"], setup_snapshot[i]["root_quat_world"]]
                            )[None, :].astype(np.float32),
                        }
                    },
                }
                t = len(obs_rows[i])
                states_tree = {
                    "articulation": {"robot": {
                        "joint_position": np.stack([row["joint_pos"] for row in obs_rows[i]]),
                        "joint_velocity": np.stack([row["joint_vel"] for row in obs_rows[i]]),
                        "hand_pos": np.asarray(trajectories[i]["ee_pos"], dtype=np.float32),
                        "hand_quat": np.asarray(trajectories[i]["ee_quat"], dtype=np.float32),
                        # Body height, tilt and speed are policy inputs, so every step needs its own pose.
                        "root_pose": np.concatenate(
                            [trajectories[i]["root_pos_world"], trajectories[i]["root_quat_world"]], axis=1
                        ).astype(np.float32),
                        "root_lin_vel_b": np.asarray(trajectories[i]["root_lin_vel_b"], dtype=np.float32),
                        "root_ang_vel_b": np.asarray(trajectories[i]["root_ang_vel_b"], dtype=np.float32),
                    }},
                    "camera": {"wrist_cam": {
                        "pos_w": np.asarray(trajectories[i]["camera_pos_world"], dtype=np.float32),
                        "quat_w": np.asarray(trajectories[i]["camera_quat_world"], dtype=np.float32),
                    }},
                }
                if skill == "drawer":
                    handle_pos_w = np.asarray(
                        setup_snapshot[i].get("handle_pos_world", np.zeros(3)), dtype=np.float32
                    )
                    handle_quat_w = np.asarray(
                        setup_snapshot[i].get("handle_quat_world", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32
                    )
                    cab_pos_w = np.asarray(
                        setup_snapshot[i].get("cabinet_pos_world", np.zeros(3)), dtype=np.float32
                    )
                    cab_quat_w = np.asarray(
                        setup_snapshot[i].get("cabinet_quat_world", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32
                    )
                    init_state["rigid_object"] = {"skill_object": {
                        "root_pose": np.concatenate([handle_pos_w, handle_quat_w])[None, :],
                    }}
                    init_state["articulation"]["cabinet"] = {
                        "root_pose": np.concatenate([cab_pos_w, cab_quat_w])[None, :],
                        "joint_position": np.asarray(
                            setup_snapshot[i].get("drawer_joint_pos", np.zeros(1)), dtype=np.float32
                        )[None, :],
                    }
                    drawer_arrays = {
                        key: np.asarray(trajectories[i][key], dtype=np.float32)
                        for key in DRAWER_TRAJ_KEYS
                    }
                    states_tree["articulation"]["cabinet"] = {
                        "joint_position": drawer_arrays["drawer_joint_pos"],
                        "root_pos_w": drawer_arrays["cabinet_pos_world"],
                        "root_quat_w": drawer_arrays["cabinet_quat_world"],
                    }
                    states_tree["rigid_object"] = {"skill_object": {
                        "root_pos_w": drawer_arrays["handle_pos_world"],
                        "root_quat_w": drawer_arrays["handle_quat_world"],
                    }}
                    states_tree["drawer_joint_pos"] = drawer_arrays["drawer_joint_pos"]
                    states_tree["drawer"] = {
                        key: drawer_arrays[key] for key in DRAWER_TRAJ_KEYS
                    }
                else:
                    init_state["rigid_object"] = {
                        "skill_object": {
                            "root_pose": np.asarray(
                                np.concatenate([
                                    setup_snapshot[i]["object_pos_world"],
                                    scenes.object_quat_xyzw(layouts[i]["object"], float(layouts[i]["object_yaw"])),
                                ]), dtype=np.float32
                            )[None, :],
                        }
                    }
                    states_tree["rigid_object"] = {"skill_object": {
                        "root_pos_w": np.asarray(trajectories[i]["object_pos_world"], dtype=np.float32),
                        "root_quat_w": np.asarray(trajectories[i]["object_quat_world"], dtype=np.float32),
                    }}
                payload = {
                    "actions": actions7,
                    "actions_full": full,
                    "obs": {key: np.stack([row[key] for row in obs_rows[i]]) for key in skill_runner.OBS_KEYS},
                    "camera_obs": {"wrist_cam_rgb": np.stack(cameras[i], axis=0)},
                    "initial_state": init_state,
                    "states": states_tree,
                    "predicate_version": f"{args.skill}_v1",
                    "skill": str(args.skill),
                }
                skill_runner.write_episode_group(
                    h5_file, f"demo_{written}", payload, seed=seeds[i],
                    env_id=f"cerberus_{args.skill}_v1", control_dt_s=env.recording_dt,
                )
                h5_file.flush()
                written += 1
                _log(f"[skill-demos] wrote demo_{written - 1} seed={seeds[i]} T={t}")
            cameras[i].clear()
            obs_rows[i].clear()
            actions_full[i].clear()
            videos.pop(i, None)

        step = 0
        record_k = int(env.record_every_k)
        try:
            while step < max_steps and bool(active.any()):
                commands: list[Any] = [None] * len(layouts)
                done_now: dict[int, Any] = {}
                record_now = (step % record_k) == 0
                for i in range(len(layouts)):
                    if not active[i]:
                        continue
                    cmd = experts[i].step(states[i])
                    if record_now:
                        st = states[i]
                        trajectories[i]["object_pos"].append(np.asarray(st["object_pos"], dtype=float))
                        trajectories[i]["ee_pos"].append(np.asarray(st["ee_pos"], dtype=float))
                        trajectories[i]["ee_quat"].append(np.asarray(st["ee_quat"], dtype=float))
                        trajectories[i]["object_pos_world"].append(np.asarray(st["object_pos_world"], dtype=float))
                        trajectories[i]["object_quat_world"].append(
                            np.asarray(st.get("object_quat_world", [0.0, 0.0, 0.0, 1.0]), dtype=float)
                        )
                        trajectories[i]["camera_pos_world"].append(
                            np.asarray(st.get("camera_pos_world", np.zeros(3)), dtype=float)
                        )
                        trajectories[i]["camera_quat_world"].append(
                            np.asarray(st.get("camera_quat_world", [0.0, 0.0, 0.0, 1.0]), dtype=float)
                        )
                        trajectories[i]["finger_contact"].append(np.asarray(st["finger_contact"], dtype=bool))
                        for key in TRACE_KEYS:
                            trajectories[i][key].append(np.asarray(st[key], dtype=float).copy())
                        trajectories[i]["gripper_closed"].append(bool(cmd is not None and cmd.gripper < 0.0))
                        trajectories[i]["fallen"].append(bool(st["robot_fallen"]))
                        if skill == "drawer":
                            missing = [key for key in DRAWER_TRAJ_KEYS if key not in st]
                            if missing:
                                raise KeyError(f"drawer state missing per-step fields {missing}")
                            for key in DRAWER_TRAJ_KEYS:
                                trajectories[i][key].append(np.asarray(st[key], dtype=float).copy())
                        obs_rows[i].append(_state_obs(st))
                        actions_full[i].append(_action_full(cmd))
                        phases[i].append(str(getattr(cmd, "phase", "")))
                        cameras[i].append(np.asarray(st["wrist_cam_rgb"], dtype=np.uint8))
                        if "video_rgb" in st:
                            if video_mode == "big":
                                buf = videos.get(i)
                                if buf is None:
                                    buf = skill_videos.FrameBuffer(
                                        out.parent / "videos" / ".tmp" / f"{out.stem}_env{i}.frames"
                                    )
                                    videos[i] = buf
                                buf.append(st["video_rgb"])
                            else:
                                videos.setdefault(i, []).append(np.asarray(st["video_rgb"], dtype=np.uint8).copy())
                    if cmd.done:
                        done_now[i] = (cmd, len(trajectories[i]["object_pos"]))
                    else:
                        commands[i] = cmd
                for i, (cmd, steps_done) in done_now.items():
                    finalize(i, cmd, steps_done)
                    active[i] = False
                if not bool(active.any()):
                    break
                states, fallen = env.step(commands)
                states = list(states)[: len(layouts)]
                fallen = np.asarray(fallen, dtype=bool)[: len(layouts)]
                step += 1
                for i in range(len(layouts)):
                    if active[i] and bool(fallen[i]):
                        # Mark the last sample fallen before env auto-reset can overwrite it.
                        if trajectories[i]["fallen"]:
                            trajectories[i]["fallen"][-1] = True
                        finalize(i, None, len(trajectories[i]["object_pos"]), post_fallen=True)
                        active[i] = False
                if step % write_every == 0:
                    summary["kept"] = written
                    summary["finished"] = len(summary["episodes"])
                    summary["sim_time_s"] = round(step * env.step_dt, 3)
                    _write_json_atomic(summary_path, summary)
                    h5_file.flush()
            for i in range(len(layouts)):
                if active[i]:
                    finalize(i, None, len(trajectories[i]["object_pos"]))
                    active[i] = False
            summary["kept"] = written
            summary["finished"] = len(summary["episodes"])
            summary["sim_time_s"] = round(step * env.step_dt, 3)
            successes = sum(1 for e in summary["episodes"] if e["success"])
            n = len(summary["episodes"])
            summary["successes"] = successes
            summary["success_rate"] = successes / n if n else 0.0
            summary["write_every_steps"] = write_every
            summary["record_every_k"] = int(env.record_every_k)
            _write_json_atomic(summary_path, summary)
            h5_file.flush()
            # Keep video errors out of the already-written HDF5/summary results.
            summary["videos"] = []
            summary["video_errors"] = []
            if video_mode == "big":
                summary["videos"] = list(big_videos)
                summary["video_errors"] = list(video_errors)
                summary["video_checks"] = list(getattr(env, "video_check_paths", video_checks))
                _write_json_atomic(summary_path, summary)
            elif bool(video_cfg.get("enabled", False)):
                ffmpeg_bin = str(video_cfg.get("ffmpeg_bin", "ffmpeg"))
                fps = int(video_cfg.get("fps", 25))
                video_dir = out.parent / "videos"
                for role in ("success", "failure"):
                    cand = first_video.get(role)
                    if cand is None:
                        continue
                    seed, label, frames = cand
                    tag = getattr(args, "_setting_tag", None)
                    prefix = f"{tag}__" if tag else ""
                    path = video_dir / f"{prefix}{args.body}__{args.skill}__seed{seed}__{label}.mp4"
                    try:
                        _encode_mp4(path, frames, fps, ffmpeg_bin)
                        summary["videos"].append(str(path))
                    except Exception as exc:  # noqa: BLE001
                        summary["video_errors"].append(
                            {"role": role, "seed": int(seed), "label": label, "error": f"{type(exc).__name__}: {exc}"}
                        )
                _write_json_atomic(summary_path, summary)
        finally:
            h5_file.flush()
    except BaseException:
        # Closing the simulator ends the process before Python would print this.
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        try:
            h5_file.close()
        finally:
            if close_env:
                env.close()
    final = {
        "skill": str(args.skill),
        "body": str(args.body),
        "variant": variant,
        "weight_estimator": str(getattr(args, "weight_estimator", "off")),
        "command_guard": str(getattr(args, "command_guard", "off")),
        "object_mass_kg": (
            None if getattr(args, "object_mass_kg", None) is None else float(args.object_mass_kg)
        ),
        "label": skill_runner.LABEL,
        "status": summary.get("status", "OK"),
        **( {"lidar_mode": summary["lidar_mode"]} if skill == "drawer" else {} ),
        "object_bbox_ok": (
            None if summary.get("object_bbox") is None else bool(summary["object_bbox"].get("ok"))
        ),
        "summary": str(summary_path),
        "hdf5": str(h5_path) if written else None,
        "kept": written,
        "episodes": len(summary["episodes"]),
        "successes": summary.get("successes", 0),
        "success_rate": summary.get("success_rate", 0.0),
        "setup_failures": len(summary["setup_failures"]),
        "videos": summary.get("videos", []),
        "video_errors": summary.get("video_errors", []),
    }
    print(json.dumps(final, sort_keys=True), flush=True)
    return final


def execute_loop(args: argparse.Namespace, env: Any, seeds: list[int],
                 layouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Run one setting for a built RealSkillEnv and close it."""
    return _execute_one(args, env, seeds, layouts, close_env=True)


def _safe_token(text: Any) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "x"


def _setting_out_path(out_dir: Path, item: Mapping[str, Any], layouts: list[Mapping[str, Any]],
                      index: int) -> Path:
    if item.get("out"):
        return out_dir / str(item["out"])
    skill = str(item.get("skill") or "skill")
    variant = str(item.get("variant") or "default")
    seed_list = str(item.get("seed_list") or "seeds")
    obj = str(layouts[0].get("object", "")) if layouts else ""
    parts = [f"{index:02d}", skill]
    if obj:
        parts.append(obj)
    parts += [variant, seed_list]
    if item.get("object_mass_kg") is not None:
        parts.append(f"m{float(item['object_mass_kg']):g}")
    if item.get("object_friction") is not None:
        parts.append(f"f{float(item['object_friction']):g}")
    if item.get("name"):
        parts.append(_safe_token(item["name"]))
    return out_dir / ("__".join(_safe_token(p) for p in parts) + ".hdf5")


def _write_skipped_setting(args: argparse.Namespace, item: Mapping[str, Any],
                           layouts: list[Mapping[str, Any]], out_dir: Path, index: int,
                           reason: str) -> dict[str, Any]:
    skill = str(item.get("skill") or args.skill)
    item_args = copy.copy(args)
    item_args.skill = skill
    item_args.variant = str(item.get("variant") or getattr(args, "variant", "default"))
    item_args.seed_list = str(item.get("seed_list") or getattr(args, "seed_list", "seeds"))
    item_args.object_mass_kg = item.get("object_mass_kg")
    item_args.object_friction = item.get("object_friction")
    out = _setting_out_path(out_dir, {**item, "skill": skill}, layouts, index)
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = [int(l.get("seed", 0)) for l in layouts]
    summary = {
        "skill": skill, "body": str(args.body), "label": skill_runner.LABEL,
        "variant": item_args.variant, "status": "SKIPPED", "reason": str(reason),
        "seed_list": item_args.seed_list, "seeds": seeds, "episodes": [],
        "successes": 0, "kept": 0,
    }
    summary_path = out.with_suffix(".summary.json")
    _write_json_atomic(summary_path, summary)
    final = {
        "skill": skill, "body": str(args.body), "variant": item_args.variant,
        "status": "SKIPPED", "reason": str(reason), "skipped": True,
        "summary": str(summary_path), "hdf5": None, "kept": 0, "episodes": 0,
        "successes": 0, "videos": [],
    }
    print(json.dumps(final, sort_keys=True), flush=True)
    return final


def execute_settings(args: argparse.Namespace, env: Any, items: list[dict[str, Any]],
                     out_dir: Path, *, step_rules: list[dict[str, Any]] | None = None,
                     ladder_config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run settings one after another in one launch; each result file is written before the next."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rules = list(step_rules or [])
    config = dict(ladder_config or {})
    rule_idx = 0
    rule_records: list[dict[str, Any]] = []
    stop_reason = ""
    finals: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        skill = str(item.get("skill") or args.skill)
        layout_skill = str(item.get("layout_skill") or skill)
        seeds, layouts = _setting_seeds_layouts(skill, {**item, "layout_skill": layout_skill})
        if stop_reason:
            finals.append(_write_skipped_setting(args, item, layouts, out_dir, index, stop_reason))
            continue
        item_args = copy.copy(args)
        item_args.skill = skill
        item_args.variant = str(item.get("variant") or getattr(args, "variant", "default"))
        item_args.seed_list = str(item.get("seed_list") or getattr(args, "seed_list", "seeds"))
        item_args.object_mass_kg = item.get("object_mass_kg")
        item_args.object_friction = item.get("object_friction")
        item_args.out = str(_setting_out_path(out_dir, {**item, "skill": skill}, layouts, index))
        item_args._setting_tag = Path(item_args.out).stem
        env.set_layouts(layouts)
        item_args._settings_launch = True
        final = _execute_one(item_args, env, seeds, layouts, close_env=False)
        finals.append(final)
        if rules and not stop_reason:
            from scripts.box import s27_rules

            summary_path = Path(str(final.get("summary") or ""))
            summary = _read_json(summary_path) if summary_path.is_file() else {}
            rule = rules[rule_idx]
            rule_records.extend(skill_runner.summary_try_records(summary, item, config))
            next_start = (int(rules[rule_idx + 1]["start_setting"])
                          if rule_idx + 1 < len(rules) else None)
            end_of_rule = ((next_start is not None and index + 1 >= next_start)
                           or (next_start is None and index == len(items) - 1))
            decision = s27_rules.evaluate_step(str(rule["step"]), rule_records, config,
                                               int(rule["total"]))
            if bool(rule.get("report_only")):  # shown in the report, never blocks what follows
                if end_of_rule:
                    rule_idx += 1
                    rule_records = []
            elif bool(rule.get("gate")):
                if end_of_rule:
                    if decision["status"] == "passed":
                        rule_idx += 1
                        rule_records = []
                    else:
                        stop_reason = f"gate not passed: {decision['report']}"
            elif decision["status"] in ("stopped", "failed"):
                stop_reason = str(decision["report"])
            elif end_of_rule or decision["status"] == "passed":
                rule_idx += 1
                rule_records = []
    return finals


def skill_env_module():
    from policy.manipulation.demo_collection import skill_env

    return skill_env


def run_inside_settings(args: argparse.Namespace, skill_env: Any) -> int:
    from isaaclab.app import AppLauncher

    items, step_rules, ladder_config = load_settings_doc(str(args.settings_file))
    for index, item in enumerate(items):
        item.setdefault("skill", str(args.skill or ""))
        if not item["skill"]:
            raise ValueError(f"setting {index} has no skill")
        item.setdefault("variant", str(getattr(args, "variant", "default")))
        item.setdefault("seed_list", str(getattr(args, "seed_list", "seeds")))
    skills = {str(item["skill"]) for item in items}
    if len(skills) != 1:
        raise ValueError(f"one launch runs one scene type, got skills {sorted(skills)}")
    skill = str(next(iter(skills)))
    resolved = []
    objects = set()
    for item in items:
        seeds, layouts = _setting_seeds_layouts(skill, item)
        objects.add(str(layouts[0].get("object", "")))
        resolved.append((seeds, layouts))
    if len(objects) > 1:
        raise ValueError(f"one launch runs one object, got {sorted(objects)}")
    max_envs = max(len(layouts) for _seeds, layouts in resolved)
    first_layouts = list(resolved[0][1])
    while len(first_layouts) < max_envs:
        first_layouts.append(first_layouts[-1])
    launcher_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(launcher_parser)
    app_args = launcher_parser.parse_args([])
    app_args.headless = True
    app_args.enable_cameras = True
    app_args.device = str(args.device)
    app = AppLauncher(app_args).app
    env_args = copy.copy(args)
    env_skill = skill
    if skill == "grip_test":
        env_skill = str(first_layouts[0].get("layout_skill") or skill)
    env_args.skill = env_skill
    env_args.object_mass_kg = None
    env_args.object_friction = None
    try:
        if str(args.variant) == "default" and items:
            env_args.variant = str(items[0].get("variant") or "default")
        expert_cfg = (
            _drawer_demo().load_variant_config(str(env_args.variant))
            if skill == "drawer" else expert_mod.load_expert_config()
        )
        env = skill_env.RealSkillEnv(env_args, env_skill, first_layouts, expert_cfg)
        try:
            execute_settings(args, env, items, Path(args.out), step_rules=step_rules,
                             ladder_config=ladder_config)
        finally:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
    except BaseException:  # noqa: BLE001 - app.close() would exit 0 and hide the error
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


def run_inside(args: argparse.Namespace) -> int:
    from isaaclab.app import AppLauncher

    skill_env = skill_env_module()
    if getattr(args, "settings_file", None):
        return run_inside_settings(args, skill_env)
    launcher_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(launcher_parser)
    app_args = launcher_parser.parse_args([])
    app_args.headless = True
    app_args.enable_cameras = True
    app_args.device = str(args.device)
    seeds = _selected_seeds(args)
    if not seeds:
        raise ValueError("--episodes must select at least one seed")
    if str(args.skill) == "drawer":
        variant = str(getattr(args, "variant", "default"))
        drawer = _drawer_demo()
        unavailable = drawer.variant_unavailable(variant, args)
        if unavailable:
            reason = unavailable if isinstance(unavailable, str) else f"variant {variant!r} unavailable"
            return _drawer_not_run(args, seeds, variant, reason)
    app = AppLauncher(app_args).app
    layouts = [scenes.sample_layout(str(args.skill), int(seed)) for seed in seeds]
    expert_cfg = expert_mod.load_expert_config()
    env = skill_env.RealSkillEnv(args, str(args.skill), layouts, expert_cfg)
    try:
        execute_loop(args, env, seeds, layouts)
    finally:
        try:
            app.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


def run_settings(args: argparse.Namespace) -> int:
    """One container launch per scene type; all settings of that scene run inside it."""
    from scripts.box import box_jobs

    raw_items, step_rules, ladder_config = load_settings_doc(str(args.settings_file))
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for index, item in enumerate(raw_items):
        skill = str(item.get("skill") or args.skill or "")
        if not skill:
            raise SystemExit(f"setting {index} has no skill and --skill is not given")
        layout_skill = str(item.get("layout_skill") or skill)
        _seeds, layouts = _setting_seeds_layouts(skill, {**item, "layout_skill": layout_skill})
        key = (skill, str(layouts[0].get("object", "")))
        groups.setdefault(key, []).append({**item, "skill": skill, "layout_skill": layout_skill})
    if not str(args.body):
        raise SystemExit("--body is required unless --list-variants is given")
    out_arg = str(args.out)
    if out_arg.endswith((".hdf5", ".h5")):
        out_arg = str(Path(out_arg).with_suffix(""))
    work = box_jobs.work_dir_of(args)
    settings_dir = work / "settings"
    settings_dir.mkdir(parents=True, exist_ok=True)
    data = box_jobs.host_data_dir(args)
    plans: list[dict[str, Any]] = []
    body_tag = _safe_token(args.body)
    out_tag = _safe_token(Path(out_arg).name or "out")
    for gi, ((skill, obj), items) in enumerate(groups.items()):
        tag = f"{body_tag}_{out_tag}_{skill}_{obj or 'scene'}_{gi}"
        settings_host = settings_dir / f"{tag}.json"
        payload: dict[str, Any] = {"settings": items}
        if step_rules:
            payload["step_rules"] = step_rules
        if ladder_config:
            payload["ladder_config"] = ladder_config
        _write_json_atomic(settings_host, payload)
        call_args = copy.copy(args)
        call_args.settings_file = str(settings_host)
        call_args.out = out_arg
        inner = box_jobs.container_inner(
            "scripts/box_g/run_skill_demos.py", _inside_argv(call_args),
            data_dir=data, python_exe=box_jobs.ISAACLAB_SH,
            extra_env=_robot_env_extra(data),
        )
        log_path = work / "logs" / f"run_skill_demos_{tag}.log"
        plans.append({
            "scene": {"skill": skill, "object": obj},
            "settings": len(items),
            "body": str(args.body),
            "weight_estimator": str(getattr(args, "weight_estimator", "off")),
            "command_guard": str(getattr(args, "command_guard", "off")),
            "settings_file": str(settings_host),
            "out_dir": out_arg,
            "container_command": box_jobs.host_command(inner),
            "log_path": str(log_path),
            "_inner": inner,
        })
    if args.dry_run:
        print(json.dumps({"settings_file": str(args.settings_file),
                          "scene_groups": [{k: v for k, v in p.items() if k != "_inner"} for p in plans]},
                         indent=2, sort_keys=True), flush=True)
        return 0
    rc_total = 0
    for plan in plans:
        rc, _out = box_jobs.run_inner(
            f"run_skill_demos_{_safe_token(Path(plan['log_path']).stem)}",
            plan["_inner"], Path(plan["log_path"]), retries=3,
            container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
            cache_suffix=os.environ.get("CERBERUS_CACHE_SUFFIX"),
        )
        print(json.dumps({"scene": plan["scene"], "body": str(args.body), "rc": int(rc),
                          "log": plan["log_path"]}, sort_keys=True), flush=True)
        if rc != 0 and rc_total == 0:
            rc_total = int(rc)
    return rc_total


def run(args: argparse.Namespace) -> int:
    if getattr(args, "list_variants", False):
        if str(args.skill) == "drawer":
            names = _drawer_variants()
        else:
            names = list(expert_mod.load_variants(str(args.skill)))
        print(json.dumps(names), flush=True)
        return 0
    if getattr(args, "settings_file", None):
        # The host starts one container per scene; inside it the same file is executed.
        return run_inside(args) if args.run_inside else run_settings(args)
    if str(args.skill) not in SKILL_PREDICATES and str(args.skill) not in ("drawer", "grip_test"):
        raise SystemExit(f"unknown skill {args.skill!r}; known: {sorted(list(SKILL_PREDICATES) + ['drawer', 'grip_test'])}")
    if not str(args.body):
        raise SystemExit("--body is required unless --list-variants is given")
    if getattr(args, "object_mass_kg", None) is not None and float(args.object_mass_kg) <= 0.0:
        raise SystemExit("--object-mass-kg must be > 0")
    if int(args.episodes) < 1:
        raise ValueError("--episodes must be >= 1")
    seeds = _selected_seeds(args)
    if not seeds:
        raise ValueError("--seed-list must select at least one seed")
    if args.run_inside:
        return run_inside(args)
    from scripts.box import box_jobs

    data = box_jobs.host_data_dir(args)
    inner = box_jobs.container_inner(
        "scripts/box_g/run_skill_demos.py", _inside_argv(args),
        data_dir=data, python_exe=box_jobs.ISAACLAB_SH,
        extra_env=_robot_env_extra(data),
    )
    log_path = box_jobs.work_dir_of(args) / "logs" / f"run_skill_demos_{args.skill}.log"
    plan = {
        "skill": str(args.skill),
        "body": str(args.body),
        "label": skill_runner.LABEL,
        "variant": str(getattr(args, "variant", "default")),
        "weight_estimator": str(getattr(args, "weight_estimator", "off")),
        "command_guard": str(getattr(args, "command_guard", "off")),
        "object_mass_kg": (
            None if getattr(args, "object_mass_kg", None) is None else float(args.object_mass_kg)
        ),
        "episodes": int(args.episodes),
        "max_steps": None if getattr(args, "max_steps", None) is None else int(args.max_steps),
        "seed_list": str(args.seed_list),
        "seeds": seeds[:5],
        "out": str(args.out),
        "container_command": box_jobs.host_command(inner),
        "log_path": str(log_path),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
        return 0
    rc, _out = box_jobs.run_inner(
        f"run_skill_demos_{args.skill}", inner, log_path, retries=3,
        container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
        cache_suffix=os.environ.get("CERBERUS_CACHE_SUFFIX"),
    )
    print(json.dumps({"skill": str(args.skill), "body": str(args.body), "rc": int(rc),
                      "log": str(log_path)}, sort_keys=True), flush=True)
    return int(rc)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
