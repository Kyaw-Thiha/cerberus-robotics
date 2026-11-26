#!/usr/bin/env python3
"""Pick a clip window from a tour log + a cheap probe render: furnished, long enough, and gate-clean.

Session 6 cut its chase clips by hand from the middle of the tour and still failed on a white wall at the last
sampled frame. This tool measures the actual probe frames: a window is a candidate only when

* ``clip_qa.log_motion_checks`` on the TRIMMED log passes both tiers (net >= 6 m hard; moving >= 60 percent and
  dwells <= 50 percent soft), so a window that walks worth keeping is not spent standing still;
* all five gate still frames pass the Gate v2 colour rule (luminance, std, clipping, >= 3 hue bins), so the corridor
  and the empty far-east room are excluded;
* the LAST sampled frame alone has >= 3 hue bins (furniture on screen at the end, not a door or a blank wall).

Render the probe at 1 fps and a small resolution (``scene_clip.py --fps 1 --resolution 640x360``), then render the
chosen window at full quality. ``--out-log`` writes the trimmed log the final clip must be gated against.

Usage:
  python3 scripts/host/pick_clip_window.py --clip probe.mp4 --log tour.npz --clip-start-s 0 \
      --min-duration 8 --max-duration 22 --out-json window.json --out-log tour_window.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_REPO_ROOT, _REPO_ROOT / "scripts", _REPO_ROOT / "scripts" / "host"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import clip_qa

STILL_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def decode_frames(clip: Path) -> tuple[list[np.ndarray], float]:
    import cv2

    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise RuntimeError(f"cannot read {clip}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def trim_log(log: dict, t0: float, t1: float) -> dict:
    """Slice every per-row array to [t0, t1] and rebase time to zero (the final clip starts at t0)."""
    times = np.asarray(log["t"], dtype=float)
    rows = int(np.asarray(times).shape[0])
    keep = (times >= t0 - 1e-6) & (times <= t1 + 1e-6)
    out: dict = {}
    for key, value in log.items():
        arr = np.asarray(value)
        out[key] = arr[keep] if arr.ndim >= 1 and arr.shape[0] == rows else value
    out["t"] = np.asarray(out["t"], dtype=np.float64) - float(t0)
    return out


def _mask_sidecar(clip: str | Path) -> Path:
    clip = Path(clip)
    return clip.parent / (clip.stem + ".robot_mask.npz")


def _still_at(frames: list[np.ndarray], clip_start_s: float, fps: float, at_s: float) -> np.ndarray | None:
    index = round((at_s - clip_start_s) * fps)
    if index < 0 or index >= len(frames):
        return None
    return frames[index]


def pick(frames: list[np.ndarray], fps: float, clip_start_s: float, log: dict, *,
         min_duration: float = 8.0, max_duration: float = 24.0, step: float = 0.5,
         min_last_hue_bins: int = 3) -> dict:
    times = np.asarray(log["t"], dtype=float)
    log_start, log_end = float(times[0]), float(times[-1])
    probe_end = clip_start_s + (len(frames) - 1) / max(fps, 1e-6)
    first = max(float(log_start), float(clip_start_s))
    last = min(float(log_end), float(probe_end))
    candidates: list[dict] = []
    rejected: list[str] = []
    start = first
    while start + min_duration <= last + 1e-9:
        end = min(start + max_duration, last)
        trimmed = trim_log(log, start, end)
        motion = clip_qa.log_motion_checks(trimmed)
        # both tiers: the window picker's job is the best window, not merely a deliverable one
        if not (motion["passed"] and motion["soft_passed"]):
            rejected.append(f"[{start:.1f},{end:.1f}] motion net={motion['net_displacement_m']} "
                            f"moving={motion['moving_fraction']:.0%} stationary={motion['stationary_fraction']:.0%}")
            start += step
            continue
        stills = []
        missing = False
        for fraction in STILL_FRACTIONS:
            at = start + (end - start) * fraction
            frame = _still_at(frames, clip_start_s, fps, at)
            if frame is None:
                missing = True
                break
            stills.append(clip_qa.still_checks(frame))
        if missing or not all(s["passed"] for s in stills):
            bad = [f"{int(f*100)}%" for f, s in zip(STILL_FRACTIONS, stills) if not s["passed"]]
            rejected.append(f"[{start:.1f},{end:.1f}] still check {bad}")
            start += step
            continue
        if stills[-1]["hue_bins_over_5pct"] < min_last_hue_bins:
            rejected.append(f"[{start:.1f},{end:.1f}] last frame hue bins {stills[-1]['hue_bins_over_5pct']}")
            start += step
            continue
        candidates.append({
            "start_s": round(start, 3), "end_s": round(end, 3),
            "duration_s": round(end - start, 2),
            "net_displacement_m": motion["net_displacement_m"],
            "moving_fraction": motion["moving_fraction"],
            "stationary_fraction": motion["stationary_fraction"],
            "last_hue_bins": stills[-1]["hue_bins_over_5pct"],
            "last_luminance_std": stills[-1]["luminance_std"],
        })
        start += step
    candidates.sort(key=lambda c: (c["last_hue_bins"], c["net_displacement_m"], -c["stationary_fraction"]),
                    reverse=True)
    return {
        "candidates": candidates[:10],
        "rejected": rejected[:20],
        "chosen": candidates[0] if candidates else None,
        "probe": {"frames": len(frames), "fps": round(fps, 3), "clip_start_s": clip_start_s,
                  "probe_end_s": round(probe_end, 3)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clip", required=True, help="probe render (1 fps is enough)")
    parser.add_argument("--log", required=True, help="the full tour npz")
    parser.add_argument("--clip-start-s", type=float, default=0.0,
                        help="global tour time of the probe's first frame")
    parser.add_argument("--min-duration", type=float, default=8.0)
    parser.add_argument("--max-duration", type=float, default=24.0)
    parser.add_argument("--step", type=float, default=0.5)
    parser.add_argument("--min-last-hue-bins", type=int, default=3)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-log", default=None, help="write the trimmed log for the chosen window")
    parser.add_argument("--out-masks", default=None, help="write the mask npz sliced to the chosen window")
    parser.add_argument("--out-poses", default=None, help="write the pose JSON sliced to the chosen window")
    args = parser.parse_args(argv)

    frames, fps = decode_frames(Path(args.clip))
    with np.load(args.log, allow_pickle=True) as data:
        log = {key: data[key] for key in data.files}
    report = pick(frames, fps, args.clip_start_s, log, min_duration=args.min_duration,
                  max_duration=args.max_duration, step=args.step, min_last_hue_bins=args.min_last_hue_bins)
    chosen = report["chosen"]
    if chosen:
        i0 = max(0, int(round((chosen["start_s"] - args.clip_start_s) * fps)))
        i1 = min(len(frames) - 1, int(round((chosen["end_s"] - args.clip_start_s) * fps)))
        report["window_frames"] = [i0, i1]
    if chosen and args.out_log:
        trimmed = trim_log(log, chosen["start_s"], chosen["end_s"])
        np.savez_compressed(args.out_log, **trimmed)
        report["trimmed_log"] = str(args.out_log)
    if chosen and args.out_masks:
        from common.cerberus_eval import robot_mask as rm

        masks, meta = rm.load_masks(_mask_sidecar(args.clip))
        keep = masks[i0:i1 + 1]
        np.savez_compressed(args.out_masks,
                            masks=np.packbits(keep.reshape(len(keep), -1), axis=1),
                            frame_count=np.array(len(keep), dtype=np.int64),
                            mask_width=np.array(keep.shape[2], dtype=np.int64),
                            mask_height=np.array(keep.shape[1], dtype=np.int64),
                            video_width=np.array(meta["video_width"], dtype=np.int64),
                            video_height=np.array(meta["video_height"], dtype=np.int64),
                            found=np.array([bool(m.any()) for m in keep], dtype=bool))
        report["trimmed_masks"] = args.out_masks
    if chosen and args.out_poses:
        # scene_clip names it <stem>.poses.json beside the clip
        poses_path = Path(args.clip).parent / (Path(args.clip).stem + ".poses.json")
        if not poses_path.is_file():
            raise SystemExit(f"pose log {poses_path} not found for --out-poses")
        poses = json.loads(poses_path.read_text())
        frames_pose = poses.get("frames") or []
        poses["frames"] = frames_pose[i0:i1 + 1]
        Path(args.out_poses).write_text(json.dumps(poses) + "\n")
        report["trimmed_poses"] = args.out_poses
    for candidate in report["candidates"][:5]:
        print(f"[window] {candidate['start_s']:.1f}-{candidate['end_s']:.1f}s "
              f"net={candidate['net_displacement_m']} m hue={candidate['last_hue_bins']}", flush=True)
    if chosen:
        print(f"[window] CHOSEN {chosen['start_s']:.2f}-{chosen['end_s']:.2f}s", flush=True)
    else:
        print("[window] no window passes; the tour has no furnished stretch that long", flush=True)
        for line in report["rejected"]:
            print(f"[window] reject {line}", flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    return 0 if chosen else 1


if __name__ == "__main__":
    raise SystemExit(main())
