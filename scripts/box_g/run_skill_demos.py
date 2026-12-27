#!/usr/bin/env python3
"""Run scripted skill demos, either as a host wrapper or in-container (--run-inside)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.demo_collection import scenes, skill_runner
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
TRACE_KEYS = ("finger_force_n", "gripper_pos", "root_pos_world", "root_quat_world")
DRAWER_TRAJ_KEYS = (
    "drawer_joint_pos", "handle_pos", "handle_quat", "handle_pos_world",
    "handle_quat_world", "cabinet_pos_world", "cabinet_quat_world",
)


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
    ap.add_argument("--skill", required=True)
    ap.add_argument("--list-variants", action="store_true",
                    help="print this skill's variant names as a JSON list and exit")
    ap.add_argument("--body", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="stop each episode after this many steps (default: episode max)")
    ap.add_argument("--seed-list", default="demos_smoke")
    ap.add_argument("--variant", default="default",
                    help="named script variant (see policy/manipulation/skills/object_lift/variants.yaml)")
    ap.add_argument("--weight-estimator", choices=("on", "off"), default="off")
    ap.add_argument("--command-guard", choices=("on", "off"), default="off")
    ap.add_argument("--object-mass-kg", type=float, default=None,
                    help="simulator-only object mass override in kg (never sent to the script)")
    ap.add_argument("--out", default="outputs/s25_status/demos/smoke.hdf5")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-inside", action="store_true", help="internal: build the sim env inside the container")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    return ap


def _inside_argv(args: argparse.Namespace) -> list[str]:
    from scripts.box import box_jobs

    out_host = Path(str(args.out)).resolve()
    out_container = box_jobs.to_container(out_host, box_jobs.host_data_dir(args))
    return [
        "--run-inside", "--skill", str(args.skill), "--body", str(args.body),
        "--checkpoint", str(args.checkpoint), "--episodes", str(int(args.episodes)),
        *(
            ["--max-steps", str(int(args.max_steps))]
            if getattr(args, "max_steps", None) is not None else []
        ),
        "--seed-list", str(args.seed_list), "--variant", str(getattr(args, "variant", "default")),
        "--weight-estimator", str(getattr(args, "weight_estimator", "off")),
        "--command-guard", str(getattr(args, "command_guard", "off")),
        *(
            ["--object-mass-kg", str(float(args.object_mass_kg))]
            if getattr(args, "object_mass_kg", None) is not None else []
        ),
        "--out", str(out_container), "--device", str(args.device), "--seed", str(int(args.seed)),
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


def execute_loop(args: argparse.Namespace, env: Any, seeds: list[int], layouts: list[dict[str, Any]]) -> dict[str, Any]:
    """Run episodes for a built RealSkillEnv and write HDF5 plus summary."""
    import h5py

    skill = str(args.skill)
    predicate, load_params = _skill_predicate(skill)
    params = load_params()
    variant = str(getattr(args, "variant", "default"))
    if skill == "drawer":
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
        "checkpoint": str(getattr(args, "checkpoint", "")),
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
    h5_file = h5py.File(str(h5_path), "w")
    h5_file.attrs["label"] = skill_runner.LABEL
    h5_file.attrs["study_data"] = False
    h5_file.attrs["skill"] = str(args.skill)
    h5_file.attrs["body"] = str(args.body)
    h5_file.attrs["predicate_version"] = f"{args.skill}_v1"
    written = 0
    try:
        states, setup_ok = env.reset_and_settle()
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
        videos: dict[int, list[np.ndarray]] = {}
        first_video: dict[str, Any] = {"success": None, "failure": None}
        video_cfg = dict(env_cfg.get("video") or {})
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
                pred = predicate(traj, params) if objp.shape[0] >= 2 else None
            success = bool(pred is not None and getattr(pred, "strict_success", False) and cmd is not None and cmd.success)
            failure_tag = None
            if not success:
                if post_fallen:
                    failure_tag = "fall"
                elif cmd is not None and cmd.failure_tag:
                    failure_tag = cmd.failure_tag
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
                    "reason": "" if success else str(getattr(pred, "reason", "")) if pred is not None else "too few samples",
                }
            )
            if objp.shape[0]:
                trace_dir = h5_path.parent / "traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    trace_dir / f"{skill}_seed{seeds[i]}.npz", object_pos=objp, ee_pos=eep,
                    ee_quat=np.asarray(trajectories[i]["ee_quat"]), asked=np.asarray(actions_full[i]),
                    finger_contact=contact, object_quat_world=np.asarray(trajectories[i]["object_quat_world"]),
                    phase=np.asarray(phases[i]), success=success,
                    **{key: np.asarray(trajectories[i][key]) for key in TRACE_KEYS},
                    **({key: np.asarray(trajectories[i][key]) for key in DRAWER_TRAJ_KEYS} if skill == "drawer" else {}),
                )
            frames_i = videos.get(i)
            if frames_i:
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
            if bool(video_cfg.get("enabled", False)):
                ffmpeg_bin = str(video_cfg.get("ffmpeg_bin", "ffmpeg"))
                fps = int(video_cfg.get("fps", 25))
                video_dir = out.parent / "videos"
                for role in ("success", "failure"):
                    cand = first_video.get(role)
                    if cand is None:
                        continue
                    seed, label, frames = cand
                    path = video_dir / f"{args.body}__{args.skill}__seed{seed}__{label}.mp4"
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


def skill_env_module():
    from policy.manipulation.demo_collection import skill_env

    return skill_env


def run_inside(args: argparse.Namespace) -> int:
    from isaaclab.app import AppLauncher

    skill_env = skill_env_module()
    launcher_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(launcher_parser)
    app_args = launcher_parser.parse_args([])
    app_args.headless = True
    app_args.enable_cameras = True
    app_args.device = str(args.device)
    seeds = list(scenes.seed_list(str(args.seed_list))[: int(args.episodes)])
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


def run(args: argparse.Namespace) -> int:
    if getattr(args, "list_variants", False):
        if str(args.skill) == "drawer":
            names = _drawer_variants()
        else:
            names = list(expert_mod.load_variants(str(args.skill)))
        print(json.dumps(names), flush=True)
        return 0
    if str(args.skill) not in SKILL_PREDICATES and str(args.skill) != "drawer":
        raise SystemExit(f"unknown skill {args.skill!r}; known: {sorted(list(SKILL_PREDICATES) + ['drawer'])}")
    if not str(args.body):
        raise SystemExit("--body is required unless --list-variants is given")
    if getattr(args, "object_mass_kg", None) is not None and float(args.object_mass_kg) <= 0.0:
        raise SystemExit("--object-mass-kg must be > 0")
    if int(args.episodes) < 1:
        raise ValueError("--episodes must be >= 1")
    seeds = list(scenes.seed_list(str(args.seed_list))[: int(args.episodes)])
    if not seeds:
        raise ValueError("--seed-list must select at least one seed")
    if args.run_inside:
        return run_inside(args)
    from scripts.box import box_jobs

    data = box_jobs.host_data_dir(args)
    inner = box_jobs.container_inner(
        "scripts/box_g/run_skill_demos.py", _inside_argv(args),
        data_dir=data, python_exe=box_jobs.ISAACLAB_SH,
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
        f"run_skill_demos_{args.skill}", inner, log_path, retries=2,
        container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
    )
    print(json.dumps({"skill": str(args.skill), "body": str(args.body), "rc": int(rc),
                      "log": str(log_path)}, sort_keys=True), flush=True)
    return int(rc)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
