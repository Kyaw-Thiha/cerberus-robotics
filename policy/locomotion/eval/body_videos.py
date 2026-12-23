#!/usr/bin/env python3
"""Short viewport clips picked from the body_test/body_fall JSON + logs (follows video_capture.py).

Picks 2 successes and 2 failures per body plus the best/worst fall cell; recording is UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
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


common = _load("_body_videos_common", Path(__file__).with_name("body_common.py"))
body_test_mod = _load("_body_videos_body_test", Path(__file__).with_name("body_test.py"))
fall_test_mod = _load("_body_videos_fall_test", Path(__file__).with_name("body_fall_test.py"))
arm_core = _load("_body_videos_arm_core", Path(__file__).with_name("arm_eval_core.py"))

SENSOR_SCRIPT = "body_videos"
BODY_TEST_GROUPS = (
    ("low", "low_reach"),
    ("replay_path_old", "replay_path"),
    ("walking_stowed", "walking"),
)
STANDING_BODY_TEST_GROUPS = (
    ("standing_reachable", "standing_reachable"),
    ("low", "low_reach"),
    ("replay_path_old", "replay_path"),
    ("replay_path_true", "replay_path_true"),
)
TAIL_STEPS = 10


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _log_episodes(log_path: Path | None) -> dict[int, dict[str, int]] | None:
    if log_path is None or not Path(log_path).is_file():
        return None
    with np.load(log_path, allow_pickle=False) as data:
        ids = np.asarray(data["episode_ids"]).reshape(-1)
        fell = np.asarray(data["fell"]).reshape(-1)
        fall_step = np.asarray(data["fall_step_index"]).reshape(-1)
        reason = np.asarray(data["fall_reason_code"]).reshape(-1) if "fall_reason_code" in data else np.zeros_like(ids)
    return {
        int(i): {"fell": int(f), "fall_step": int(s), "reason": int(r)}
        for i, f, s, r in zip(ids, fell, fall_step, reason)
    }


def _pick_group(
    body: str,
    source: str,
    scenario: str,
    label: str,
    row: dict[str, Any],
    out_dir: Path,
    notes: list[str],
) -> list[dict[str, Any]]:
    log_info = row.get("log") or {}
    log_path = log_info.get("path")
    episodes = _log_episodes(Path(log_path) if log_path else None)
    if episodes is None:
        notes.append(f"{body} {label}: log missing ({log_path}); no clips picked")
        return []
    successes = [i for i, info in sorted(episodes.items()) if info["fell"] == 0]
    failures = [i for i, info in sorted(episodes.items()) if info["fell"] == 1]
    if len(successes) < 2:
        notes.append(f"{body} {label}: only {len(successes)} success episode(s) in log")
    if len(failures) < 2:
        notes.append(f"{body} {label}: only {len(failures)} failure episode(s) in log")
    clips = []
    for kind, ids in (("success", successes[:2]), ("failure", failures[:2])):
        for i, episode_id in enumerate(ids):
            info = episodes[episode_id]
            name = f"{body}__{label}__{kind}_{i}"
            clips.append(
                {
                    "name": name,
                    "body": body,
                    "source": source,
                    "scenario": scenario,
                    "label": label,
                    "kind": kind,
                    "episode_id": int(episode_id),
                    "fall_step": int(info["fall_step"]),
                    "fall_reason": int(info["reason"]),
                    "log": str(log_path),
                    "out": str(out_dir / f"{name}.mp4"),
                    "status": "NOT RUN",
                }
            )
    return clips


def plan_videos(
    bodies: list[str],
    body_json_dir: str | Path,
    fall_json_dir: str | Path,
    out_dir: str | Path,
    *,
    stride: int = 2,
    fps: int = 25,
    standing_only: bool = False,
) -> dict[str, Any]:
    body_dir = Path(body_json_dir)
    fall_dir = Path(fall_json_dir)
    out = Path(out_dir)
    clips: list[dict[str, Any]] = []
    notes: list[str] = []
    sources: dict[str, Any] = {}
    for body in bodies:
        body_json_path = body_dir / f"body_test_{body}.json"
        body_json = _read_json(body_json_path)
        if body_json is not None:
            sources["body_test"] = str(body_json_path)
            payload = body_json.get("bodies", {}).get(body, body_json)
            scenarios = payload.get("scenarios", {})
            groups = STANDING_BODY_TEST_GROUPS if standing_only else BODY_TEST_GROUPS
            for scenario_name, label in groups:
                row = scenarios.get(scenario_name)
                if row is None:
                    notes.append(f"{body} {label}: scenario {scenario_name!r} missing from {body_json_path}")
                    continue
                clips += _pick_group(body, "body_test", scenario_name, label, row, out, notes)
        elif standing_only:
            # No test ran for this body (debug run): record the first episode of each standing scenario.
            notes.append(f"{body}: no body_test JSON, recording episode 0 of each standing scenario")
            for scenario_name, label in STANDING_BODY_TEST_GROUPS:
                name = f"{body}__{label}__sample_0"
                clips.append(
                    {
                        "name": name, "body": body, "source": "body_test", "scenario": scenario_name,
                        "label": label, "kind": "sample", "episode_id": 0, "fall_step": -1, "fall_reason": 0,
                        "log": None, "out": str(out / f"{name}.mp4"), "status": "NOT RUN",
                    }
                )
        else:
            notes.append(f"{body}: body_test JSON missing ({body_json_path})")
        fall_json_path = fall_dir / f"body_fall_test_{body}.json"
        fall_json = _read_json(fall_json_path)
        if fall_json is not None:
            sources["body_fall"] = str(fall_json_path)
            cells = fall_json.get("cells", {})
            if standing_only:
                cells = {
                    cid: row for cid, row in cells.items()
                    if str(row.get("column", row.get("arm", ""))) == "standing"
                }
            if cells:
                ordered = sorted(cells.items(), key=lambda kv: (float(kv[1]["no_fall_rate"]), str(kv[0])))
                best_id, best_row = ordered[-1]
                worst_id, worst_row = ordered[0]
                for label, cell_id, row in (
                    ("best_fall_cell", best_id, best_row),
                    ("worst_fall_cell", worst_id, worst_row),
                ):
                    clips += _pick_group(body, "body_fall", str(cell_id), f"{label}_{cell_id}", row, out, notes)
            else:
                notes.append(f"{body}: no fall cells in {fall_json_path}")
        else:
            notes.append(f"{body}: body_fall_test JSON missing ({fall_json_path})")
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "camera": "viewport camera via video_capture.point_viewport_at_env/capture_viewport_frame (side view as configured by the sim; one env per clip)",
        "stride": int(stride),
        "fps": int(fps),
        "standing_only": bool(standing_only),
        "bodies": list(bodies),
        "sources": sources,
        "clips": clips,
        "notes": notes,
        "videos_ok": False,
        "wall_clock_s": None,
    }


def _show_only(raw_env: Any, env_index: int) -> None:
    """Hide every other robot: many envs share one terrain tile, so their robots overlap on screen."""
    import isaaclab.sim as sim_utils

    for i in range(int(raw_env.num_envs)):
        prim = sim_utils.get_prim_at_path(f"/World/envs/env_{i}/Robot")
        sim_utils.set_prim_visibility(prim, i == int(env_index))


def _target_marker():
    """Red ball at the hand target."""
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    ball = sim_utils.SphereCfg(
        radius=0.03, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))
    )
    return VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/hand_target", markers={"ball": ball}))


def _follow(raw_env: Any, env_index: int, marker: Any) -> None:
    """Put the marker on the target and the camera close to the filmed robot."""
    import torch
    from isaaclab.utils.math import quat_apply

    state = raw_env.body_state()
    i = slice(int(env_index), int(env_index) + 1)
    root = state["root_pos_w"][i]
    marker.visualize(translations=root + quat_apply(state["root_quat_w"][i], state["target_pos_base"][i].to(root.dtype)))
    centre = root[0] + torch.tensor([0.0, 0.0, 0.10], device=root.device)
    eye = centre + torch.tensor([1.3, -1.5, 0.7], device=root.device)
    for viz in raw_env.sim.visualizers:
        if hasattr(viz, "reapply_origin"):
            # reapply_origin also moves the renderer camera, which set_camera_view alone does not.
            origin = viz.viewer_origin.to(root.device)
            viz.cfg.eye = tuple((eye - origin).tolist())
            viz.cfg.lookat = tuple((centre - origin).tolist())
            viz.reapply_origin()


def _record(
    env: Any,
    raw_env: Any,
    body: Any,
    card: dict[str, Any],
    clip: dict[str, Any],
    cfg: dict[str, Any],
    cfg_fall: dict[str, Any],
    replay: dict[str, Any],
    capability_cfg: dict[str, Any],
    *,
    stride: int,
    fps: int,
    on_started: Any = None,
    marker: Any = None,
) -> None:
    import imageio

    from policy.locomotion.core.script_utils import (
        capture_viewport_frame,
        point_viewport_at_env,
    )

    out_path = Path(clip["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    episode_index = int(clip["episode_id"])
    point_viewport_at_env(raw_env, episode_index)
    _show_only(raw_env, episode_index)
    writer = imageio.get_writer(str(out_path), fps=fps)
    frame_state = {"frames": 0}

    def on_step(step: int, raw: Any) -> None:
        if step % int(stride) == 0:
            _follow(raw, episode_index, marker)
            writer.append_data(capture_viewport_frame(raw))
            frame_state["frames"] += 1

    stop_step = None
    if clip["kind"] == "failure" and int(clip["fall_step"]) >= 0:
        stop_step = int(clip["fall_step"]) + TAIL_STEPS
    try:
        if clip["source"] == "body_test":
            scenarios = {s["name"]: s for s in body_test_mod.resolve_scenarios(cfg)}
            scenario = scenarios[clip["scenario"]]
            common.seed_env(env, int(scenario["seed"]))
            body_test_mod.run_scenario(
                env,
                body,
                card,
                scenario,
                cfg,
                replay,
                body_name=clip["body"],
                log_path=None,
                write_logs=False,
                on_step=on_step,
                stop_step=stop_step,
                on_started=on_started,
            )
        else:
            cells = {c["id"]: c for c in fall_test_mod.resolve_cells(cfg_fall)}
            cell = dict(cells[clip["scenario"]])
            cell["command_n"] = int(cell["n"])
            cell["n"] = int(env.num_envs)
            common.seed_env(env, int(cell["seed"]))
            fall_test_mod.run_cell(
                env,
                body,
                card,
                cell,
                replay=replay,
                cfg=cfg_fall,
                capability_cfg=capability_cfg,
                body_name=clip["body"],
                log_path=None,
                write_logs=False,
                on_step=on_step,
                stop_step=stop_step,
                on_started=on_started,
            )
    finally:
        writer.close()
    clip["status"] = "RECORDED"
    clip["frames"] = int(frame_state["frames"])
    clip["stopped_at_step"] = None if stop_step is None else int(stop_step)


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", nargs="+", required=True, help="body card name(s)")
    ap.add_argument("--body-json", default="outputs/s22_status/tests/body_test")
    ap.add_argument("--fall-json", default="outputs/s22_status/tests/body_fall")
    ap.add_argument("--replay-arm", default="replay_arm.npz")
    ap.add_argument("--out-dir", default="outputs/s22_status/tests/videos")
    ap.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="PATH for all bodies, or NAME=PATH per body (repeatable)",
    )
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument(
        "--standing-only",
        action="store_true",
        help="only standing_reachable/low/replay_path_old/replay_path_true and standing fall cells",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true", help="skip clips already recorded (same config hash)")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    plan = plan_videos(
        list(args.body), args.body_json, args.fall_json, args.out_dir,
        stride=args.stride, fps=args.fps, standing_only=bool(args.standing_only),
    )
    if args.dry_run:
        print(json.dumps(common.json_safe(plan), indent=2, sort_keys=True))
        return 0
    out_path = Path(args.out_dir) / "body_videos.json"
    if not plan["clips"]:
        common.write_json(out_path, {**plan, "status": "NO_CLIPS"})
        print(json.dumps(common.json_safe(plan), indent=2, sort_keys=True))
        return 0

    identity = {
        "script": SENSOR_SCRIPT,
        "bodies": list(args.body),
        "clips": [
            {k: c[k] for k in ("name", "body", "source", "scenario", "kind", "episode_id", "fall_step", "log")}
            for c in plan["clips"]
        ],
        "replay_sha": common.file_sha256(args.replay_arm),
        "checkpoints": {
            b: body_test_mod.checkpoint_for(args, b) or common.load_card(b)["checkpoint_path"] for b in args.body
        },
        "random_init": bool(args.random_init),
        "stride": int(args.stride),
        "fps": int(args.fps),
        "standing_only": bool(args.standing_only),
    }
    cfg_hash = common.config_hash(identity)
    if args.resume:
        existing = common.load_resume(out_path, cfg_hash)
        if existing is not None:
            done = {c["name"]: c for c in existing.get("clips", []) if c.get("status", "").startswith("RECORDED")}
            for clip in plan["clips"]:
                prev = done.get(clip["name"])
                if prev is not None and Path(prev["out"]).is_file():
                    clip.update(prev)
    pending = [c for c in plan["clips"] if not str(c.get("status", "")).startswith("RECORDED")]

    cfg = common.load_eval_config("body_test.yaml")
    cfg_fall = common.load_eval_config("body_fall_test.yaml")
    replay = common.load_replay_arm(args.replay_arm)
    capability_cfg = arm_core.load_capability(common.REPO_ROOT / "configs/capabilities/jeplo_adapted.yaml")
    started = time.monotonic()
    env = None
    app = None
    marker = {"printed": False}

    def _on_started() -> None:
        if not marker["printed"]:
            print("[body_videos] STARTED", flush=True)
            marker["printed"] = True

    try:
        if pending:
            app = common.launch_app(args, enable_cameras=True)
            env, raw_env = common.setup_whole_body_play(args, int(cfg["max_envs"]), capture=True)
            bodies_loaded: dict[str, tuple[Any, Any]] = {}
            for body_name in args.body:
                card = common.load_card(body_name)
                body = common.load_body_backend(
                    body_name,
                    checkpoint=body_test_mod.checkpoint_for(args, body_name),
                    device=str(env.device),
                    random_init=args.random_init,
                )
                bodies_loaded[body_name] = (body, card)
            marker_ball = _target_marker()
            for clip in pending:
                body, card = bodies_loaded[clip["body"]]
                t0 = time.monotonic()
                _record(
                    env,
                    raw_env,
                    body,
                    card,
                    clip,
                    cfg,
                    cfg_fall,
                    replay,
                    capability_cfg,
                    stride=args.stride,
                    fps=args.fps,
                    on_started=_on_started,
                    marker=marker_ball,
                )
                clip["wall_clock_s"] = time.monotonic() - t0
                remaining = [c for c in plan["clips"] if not str(c.get("status", "")).startswith("RECORDED")]
                payload = {
                    **plan,
                    "status": "PARTIAL" if remaining else "MEASURED",
                    "label": "MEASURED",
                    "simulator_status": "RAN IN SIMULATOR",
                    "config_hash": cfg_hash,
                    "videos_ok": bool(not remaining),
                    "wall_clock_s": time.monotonic() - started,
                }
                common.write_json(out_path, payload)
                print(
                    f"[video] {clip['name']}: {clip['status']} frames={clip.get('frames')} "
                    f"wall={clip['wall_clock_s']:.2f}s",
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
    remaining = [c for c in plan["clips"] if not str(c.get("status", "")).startswith("RECORDED")]
    payload = {
        **plan,
        "status": "MEASURED" if not remaining else "PARTIAL",
        "label": "MEASURED",
        "simulator_status": "RAN IN SIMULATOR",
        "config_hash": cfg_hash,
        "videos_ok": bool(not remaining),
        "wall_clock_s": time.monotonic() - started,
    }
    common.write_json(out_path, payload)
    print(f"[video] wrote {out_path} videos_ok={payload['videos_ok']} wall={payload['wall_clock_s']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
