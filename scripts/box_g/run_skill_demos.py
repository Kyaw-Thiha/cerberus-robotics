#!/usr/bin/env python3
"""Run scripted floor_pick / counter_pick demos on a body in the whole-body play env.

Host wrapper (prints one JSON summary, runs the inner command inside the container):

  python scripts/box_g/run_skill_demos.py --skill floor_pick --body go2_arx5_joint_body_v3 \
      --checkpoint <ckpt.pt> --episodes 50 --seed-list demos_smoke --out outputs/.../floor_pick.hdf5

`--dry-run` prints the plan + container command and exits 0. `--run-inside` is the container-side
entry point: it launches Isaac Lab, builds the real skill environment, runs all episodes in parallel
and writes labelled smoke-test-only HDF5 + an atomic summary every 5 s of simulated time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.demo_collection import scenes, skill_runner
from policy.manipulation.skills.counter_pick import success as counter_success
from policy.manipulation.skills.floor_pick import success as floor_success
from policy.manipulation.skills.object_lift import expert as expert_mod

SKILL_PREDICATES = {
    "floor_pick": (floor_success.floor_pick_success, floor_success.load_strict_success),
    "counter_pick": (counter_success.counter_pick_success, counter_success.load_strict_success),
}


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skill", required=True, choices=tuple(SKILL_PREDICATES))
    ap.add_argument("--body", required=True)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed-list", default="demos_smoke")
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
        "--seed-list", str(args.seed_list), "--out", str(out_container),
        "--device", str(args.device), "--seed", str(int(args.seed)),
    ]


def _action_full(cmd: Any) -> np.ndarray:
    if cmd is None:
        return np.zeros(skill_runner.ACTION_FULL_DIM, dtype=np.float32)
    return np.concatenate(
        [
            np.asarray(cmd.hand_pos, dtype=np.float32),
            np.asarray(cmd.hand_quat, dtype=np.float32),
            [float(cmd.gripper), 0.0, 0.0],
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


def _predicate_tag(pred: Any) -> str:
    if bool(getattr(pred, "not_dropped", True)) is False:
        return "drop"
    if bool(getattr(pred, "not_fallen", True)) is False:
        return "fall"
    return "lift"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _encode_mp4(path: Path, frames: list[np.ndarray], fps: int, ffmpeg_bin: str) -> None:
    """Encode RGB uint8 frames to H.264 mp4 through ffmpeg (raises on any ffmpeg failure)."""
    if not frames:
        raise ValueError("no video frames")
    h, w = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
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
    """Run the real episode loop for an already-built RealSkillEnv and write HDF5 + summary."""
    import h5py

    predicate, load_params = SKILL_PREDICATES[str(args.skill)]
    params = load_params()
    expert_cfg = expert_mod.load_expert_config()
    env_cfg = skill_env_module().load_env_config()
    max_steps = int(env_cfg["max_episode_steps"])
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
        "seed_list": str(args.seed_list),
        "seeds": seeds,
        "setup_failures": [],
        "episodes": [],
    }

    summary["step_dt_s"] = env.step_dt
    summary["recording_dt_s"] = env.recording_dt
    summary["num_envs"] = env.num_envs
    h5_file = h5py.File(str(h5_path), "w")
    h5_file.attrs["label"] = skill_runner.LABEL
    h5_file.attrs["study_data"] = False
    h5_file.attrs["skill"] = str(args.skill)
    h5_file.attrs["body"] = str(args.body)
    h5_file.attrs["predicate_version"] = f"{args.skill}_v1"
    written = 0
    try:
        states, setup_ok = env.reset_and_settle()
        for i, ok in enumerate(setup_ok.tolist()):
            if not ok:
                summary["setup_failures"].append({"env_index": i, "seed": seeds[i]})
                summary["episodes"].append(
                    {"env_index": i, "seed": seeds[i], "success": False, "failure_tag": "setup",
                     "steps": 0, "attempts": 0, "reason": "object not within 1 cm of its layout place"}
                )
        experts = skill_env_module().make_experts(str(args.skill), layouts, expert_cfg, params)
        active = np.asarray(setup_ok, dtype=bool).copy()
        trajectories = [
            {"object_pos": [], "ee_pos": [], "finger_contact": [], "fallen": []} for _ in layouts
        ]
        obs_rows: list[list[dict[str, np.ndarray]]] = [[] for _ in layouts]
        actions_full: list[list[np.ndarray]] = [[] for _ in layouts]
        cameras: list[list[np.ndarray]] = [[] for _ in layouts]
        videos: dict[int, list[np.ndarray]] = {}
        first_video: dict[str, Any] = {"success": None, "failure": None}
        video_cfg = dict(env_cfg.get("video") or {})
        setup_snapshot = [states[i].copy() for i in range(len(layouts))]

        def finalize(i: int, cmd: Any, steps: int, post_fallen: bool = False) -> None:
            nonlocal written
            traj = {
                "object_pos": np.asarray(trajectories[i]["object_pos"], dtype=float),
                "ee_pos": np.asarray(trajectories[i]["ee_pos"], dtype=float),
                "finger_contact": np.asarray(trajectories[i]["finger_contact"], dtype=bool),
                "fallen": np.asarray(trajectories[i]["fallen"], dtype=bool),
                "dt": env.recording_dt,
            }
            pred = predicate(traj, params) if traj["object_pos"].shape[0] >= 2 else None
            success = bool(pred is not None and getattr(pred, "strict_success", False) and cmd is not None and cmd.success)
            failure_tag = None
            if not success:
                if post_fallen:
                    failure_tag = "fall"
                elif cmd is not None and cmd.failure_tag:
                    failure_tag = cmd.failure_tag
                elif pred is not None and bool(np.any(traj["fallen"])):
                    failure_tag = "fall"
                elif pred is not None:
                    failure_tag = _predicate_tag(pred)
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
                    "rigid_object": {
                        "skill_object": {
                            "root_pose": np.asarray(
                                np.concatenate([
                                    setup_snapshot[i]["object_pos_world"],
                                    [0.0, 0.0, 0.0, 1.0],
                                ]), dtype=np.float32
                            )[None, :],
                        }
                    },
                }
                t = len(obs_rows[i])
                states_tree = {"articulation": {"robot": {
                    "joint_position": np.stack([row["joint_pos"] for row in obs_rows[i]]),
                    "joint_velocity": np.stack([row["joint_vel"] for row in obs_rows[i]]),
                }}}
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
            # Free this episode's images as soon as it failed or was written.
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
                        trajectories[i]["finger_contact"].append(np.asarray(st["finger_contact"], dtype=bool))
                        trajectories[i]["fallen"].append(bool(st["robot_fallen"]))
                        obs_rows[i].append(_state_obs(st))
                        actions_full[i].append(_action_full(cmd))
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
                        # The mid-step state may already be the env's auto-reset; mark the last
                        # recorded sample as fallen and score the episode before it is overwritten.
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
            # Results (HDF5 + summary) are on disk first; video errors go in the summary only.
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
                    except Exception as exc:  # noqa: BLE001 - a video error must not lose results
                        summary["video_errors"].append(
                            {"role": role, "seed": int(seed), "label": label, "error": f"{type(exc).__name__}: {exc}"}
                        )
                _write_json_atomic(summary_path, summary)
        finally:
            h5_file.flush()
    finally:
        try:
            h5_file.close()
        finally:
            env.close()
    final = {
        "skill": str(args.skill),
        "body": str(args.body),
        "label": skill_runner.LABEL,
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
    app = AppLauncher(app_args).app
    seeds = list(scenes.seed_list(str(args.seed_list))[: int(args.episodes)])
    if not seeds:
        raise ValueError("--episodes must select at least one seed")
    layouts = [scenes.sample_layout(str(args.skill), int(seed)) for seed in seeds]
    expert_cfg = expert_mod.load_expert_config()
    env = skill_env.RealSkillEnv(args, str(args.skill), layouts, expert_cfg)
    try:
        execute_loop(args, env, seeds, layouts)
    finally:
        try:
            app.close()
        except Exception:  # noqa: BLE001 - Kit close may exit; summary is already on disk
            pass
    return 0


def run(args: argparse.Namespace) -> int:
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
        "episodes": int(args.episodes),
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
