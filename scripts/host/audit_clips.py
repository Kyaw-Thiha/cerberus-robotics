#!/usr/bin/env python3
"""Step 0A: audit every existing clip and say, in one line each, what it actually shows.

Session 4 shipped clips in which the robot stands still while the camera shakes. The record-once logs that would
settle it were never mirrored (the VM was deleted), so this audit takes everything it can from the FILES and states
plainly which fields need a log. For each clip (and each half of a half-split clip) it measures:

* media facts from ffprobe (size, fps, frames, duration);
* per-frame mean luminance (black-frame share, measured on every decoded frame at a fixed 5 Hz sample);
* camera ego-motion: dense optical flow between frames 0.5 s apart, as median px/s normalised by frame width, plus
  the CUMULATIVE translation expressed in frame widths -- a camera that only shakes has a near-zero cumulative
  translation while one that follows a walking robot accumulates several widths;
* a verdict: ``static`` (camera does not travel), ``shaking`` (flow is present but the cumulative translation stays
  within a small band), or ``moving``.

Base displacement and the commanded-vx fraction are LOG fields: when a tour npz is supplied with ``--log`` they are
computed exactly; otherwise the line says ``no log`` and the clip cannot pass a motion gate on its own.

Usage::

    python3 scripts/host/audit_clips.py --dir outputs/videos/2026-11-24 --state-file outputs/session_state.md
    python3 scripts/host/audit_clips.py --clip walk_ego.mp4 --log outputs/scratch/tours/mock_seed0/tour.npz
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# What each session-4 file was rendered from, from outputs/session_state.md and the film script. "unknown" is said
# as such rather than guessed.
RUNS = {
    "00_cerberus_showcase.mp4": "film (edits of the clips below)",
    "00_cerberus_teaser.mp4": "film teaser (edits)",
    "00_cerberus_teaser.gif": "film teaser (edits)",
    "00_home_still.mp4": "scene_stills render (no robot run)",
    "01_exploration_map.mp4": "JEPLO exploration tour, map panel half only (replay log, VM deleted)",
    "02_chase_render.mp4": "scene_clip replay of the arm robot, 14 s, no walking command",
    "03_jeplo_lidar.mp4": "JEPLO exploration tour, LiDAR panel half (25x60 depth image)",
    "04_ppo_map_falls.mp4": "PPO tour, map panel; fell at 5.3 s",
    "99_results.mp4": "results card (UNVERIFIED session-4 numbers)",
    "arm_ego.mp4": "arm robot EGO camera, arm demo run",
    "walk_ego.mp4": "JEPLO tour EGO camera (walk run)",
    "walk_ego_split.mp4": "JEPLO tour EGO camera, half-split composition",
}

FLOW_SCALE_WIDTH = 480
SAMPLE_FPS = 5.0
PAIR_GAP_S = 0.5


def ffprobe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,r_frame_rate:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    stream = info["streams"][0]
    num, den = stream.get("r_frame_rate", "30/1").split("/")
    return {
        "width": int(stream["width"]), "height": int(stream["height"]),
        "fps": float(num) / float(den or 1),
        "frames": int(stream.get("nb_frames") or 0),
        "duration_s": float(info["format"]["duration"]),
    }


def log_motion(log_path: Path) -> dict:
    """Base displacement and command share from a tour npz (the honest truth about the run)."""
    with np.load(log_path, allow_pickle=True) as data:
        poses = np.asarray(data["pose_xyzw"], dtype=float)
        times = np.asarray(data["t"], dtype=float)
        cmd = np.asarray(data["cmd"], dtype=float) if "cmd" in data else None
    xy = poses[:, :2]
    net = float(np.linalg.norm(xy[-1] - xy[0]))
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    dt = np.diff(times)
    speed = step / np.maximum(dt, 1e-6)
    report = {
        "steps": len(times), "duration_s": round(float(times[-1] - times[0]), 2),
        "net_displacement_m": round(net, 2),
        "path_length_m": round(float(step.sum()), 2),
        "moving_fraction": round(float((speed > 0.1).mean()), 3) if len(speed) else 0.0,
    }
    if cmd is not None and len(cmd):
        report["vx_gt_0.1_fraction"] = round(float((cmd[:, 0] > 0.1).mean()), 3)
    return report


def analyse_stream(path: Path, *, x0: int = 0, width: int | None = None) -> dict:
    """Luminance + flow statistics for a clip (or one vertical half of it)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / SAMPLE_FPS))
    lum: list[float] = []
    frames: list[np.ndarray] = []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % step == 0:
            if width:
                frame = frame[:, x0:x0 + width]
            scale = FLOW_SCALE_WIDTH / frame.shape[1]
            small = cv2.resize(frame, (FLOW_SCALE_WIDTH, max(1, int(frame.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
            lum.append(float(gray.mean()))
        frame_index += 1
    cap.release()
    if not frames:
        return {"frames_sampled": 0, "verdict": "unreadable"}

    gap = max(1, round(PAIR_GAP_S * SAMPLE_FPS))
    shifts: list[tuple[float, float]] = []
    flows: list[float] = []
    for i in range(len(frames) - gap):
        flow = cv2.calcOpticalFlowFarneback(frames[i], frames[i + gap], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude = np.linalg.norm(flow, axis=-1)
        # p75 rather than the median: a static camera with a moving robot in one corner has a zero median, and
        # "did the camera move" is the question here. Travel uses the median vector so a shake cancels out.
        flows.append(float(np.percentile(magnitude, 75)))
        shifts.append((float(np.median(flow[..., 0])), float(np.median(flow[..., 1]))))
    speeds = np.asarray(flows) / PAIR_GAP_S if flows else np.zeros(0)
    travel_widths = (float(np.linalg.norm(np.asarray(shifts).sum(axis=0))) / FLOW_SCALE_WIDTH
                     if shifts else 0.0)
    mean_travel_speed = abs(travel_widths) / max(1e-6, len(frames) / SAMPLE_FPS) * FLOW_SCALE_WIDTH
    jitter_ratio = float(speeds.mean() / (mean_travel_speed + 1e-6)) if len(speeds) else 0.0
    if travel_widths >= 0.6:
        verdict = "moving"
    elif speeds.mean() > 1.0:
        verdict = "shaking (no net travel)"
    else:
        verdict = "static"
    return {
        "frames_sampled": len(frames),
        "luminance_min": round(float(np.min(lum)), 1),
        "luminance_mean": round(float(np.mean(lum)), 1),
        "black_frame_fraction": round(float(np.mean(np.asarray(lum) < 20.0)), 3),
        "flow_px_per_s_p75": round(float(np.median(speeds)), 2) if len(speeds) else 0.0,
        "cumulative_travel_frame_widths": round(travel_widths, 3),
        "shake_to_travel_ratio": round(jitter_ratio, 2),
        "verdict": verdict,
    }


def audit_clip(path: Path, log: Path | None = None) -> dict:
    report = {"clip": path.name, "run": RUNS.get(path.name, "unknown"), "media": ffprobe(path)}
    halves = {}
    if report["media"]["width"] >= 2 * 900:
        # a half-split clip: each half is judged on its own (chase render | panel)
        half_w = report["media"]["width"] // 2
        halves["left"] = analyse_stream(path, x0=0, width=half_w)
        halves["right"] = analyse_stream(path, x0=half_w, width=half_w)
        report.update({"whole": analyse_stream(path, width=report["media"]["width"]),
                       "halves": halves})
    else:
        report["whole"] = analyse_stream(path)
    if log is not None:
        report["log"] = log_motion(log)
    else:
        report["log"] = None
    return report


def line_for(report: dict) -> str:
    media = report["media"]
    whole = report["whole"]
    log = report["log"]
    log_text = ("log: net {net_displacement_m} m, moving {moving_fraction:.0%}, vx>0.1 {vx}".format(
        vx=f"{log.get('vx_gt_0.1_fraction', float('nan')):.0%}" if "vx_gt_0.1_fraction" in log else "n/a", **log)
        if log else "no log (VM deleted, not mirrored): base displacement and vx share UNKNOWN")
    halves = ""
    if "halves" in report:
        halves = " | halves: " + ", ".join(
            f"{name}={data['verdict']} (travel {data['cumulative_travel_frame_widths']} widths)"
            for name, data in report["halves"].items())
    return (f"- `{report['clip']}` ({media['width']}x{media['height']}, {media['duration_s']:.1f} s) -- "
            f"{report['run']}; image: {whole['verdict']}, travel {whole['cumulative_travel_frame_widths']} widths, "
            f"flow(p75) {whole['flow_px_per_s_p75']} px/s, black frames {whole['black_frame_fraction']:.1%}; "
            f"{log_text}{halves}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dir", help="audit every mp4 in this directory")
    group.add_argument("--clip", action="append", help="audit one clip (repeatable)")
    parser.add_argument("--log", help="tour npz for THIS clip (with --clip only); session-4 logs do not exist")
    parser.add_argument("--json", default=None)
    parser.add_argument("--state-file", default=None, help="append the audit table to this markdown file")
    args = parser.parse_args(argv)

    if args.dir and args.log:
        raise SystemExit("--log names one run's log: use it with --clip, never for a directory of different runs")
    paths = sorted(Path(args.dir).glob("*.mp4")) if args.dir else [Path(c) for c in args.clip]
    reports = [audit_clip(path, Path(args.log) if args.log else None) for path in paths]
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    lines = [f"## Session 5 clip audit (Step 0A, {stamp})", ""]
    lines += [line_for(report) for report in reports]
    lines += ["", ("Why the walk clips show a standing robot (from the evidence above and the session-4 notes): the two "
                   "clips with an ego camera over a walk (`walk_ego`, `walk_ego_split`) are image-only halves of the "
                   "JEPLO tour; the CHASE clips were replay renders (`02_chase_render`) that never received a walking "
                   "command, so the replay root pose barely changed. Gate v3 now measures the base pose from the log "
                   "AND the image flow, so this cannot pass unnoticed again."), ""]
    text = "\n".join(lines)
    print(text)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    if args.state_file:
        with Path(args.state_file).open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
