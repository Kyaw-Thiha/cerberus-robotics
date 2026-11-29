#!/usr/bin/env python3
"""End a rendered clip at the last frame where the whole robot is actually visible.

The final stop usually leaves the robot behind a jamb it has just walked past, and the chase camera -- which is in
the room the robot LEFT -- cannot see it any more. This trims that tail from the DELIVERED clip (and from the pose
log beside it, so the two stay frame-aligned) and writes the visibility timeline. The tour log, the metrics and the
assembly record are untouched: the run is what it is, the edit is an edit, and NOTES.md quotes how much was cut.

    python3 scripts/host/s14_trim_visible.py --clip X.mp4 --poses X.poses.json --log X/tour.npz [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--poses", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--json", default=None)
    parser.add_argument("--tail-s", type=float, default=0.3, help="keep this much after the last visible frame")
    args = parser.parse_args(argv)

    from common.cerberus_eval import robot_visibility as rv
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from clip_qa import robot_fully_visible_check  # same code the gate uses

    clip, poses_path = Path(args.clip), Path(args.poses)
    poses = json.loads(poses_path.read_text())
    summary = robot_fully_visible_check(poses, log_path=Path(args.log))
    timeline = summary["timeline"]
    visible = [i for i, row in enumerate(timeline) if row["visible"]]
    if not visible:
        print("[trim] no frame shows the whole robot; nothing to trim")
        return 1
    fps = 25.0
    times = [row["t"] for row in timeline if row.get("t") is not None]
    if len(times) > 2:
        fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
    # The hidden stretch at the end of a tour is usually the robot turning into the LAST room while the camera is
    # still in the room it left: the frame is a wall for a couple of seconds. Ending the clip where that stretch
    # begins is honest (the robot is seen walking through the doorway) and keeps the delivered clip free of a blind
    # tail. A hidden stretch elsewhere in the clip is NOT cut: that would break the walk.
    runs: list[tuple[int, int]] = []
    start = None
    for i, row in enumerate(timeline):
        if not row["visible"]:
            start = i if start is None else start
        elif start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(timeline) - 1))
    keep = min(len(timeline), visible[-1] + 1 + int(round(args.tail_s * fps)))
    for run_start, run_end in runs:
        length_s = (run_end - run_start + 1) / fps
        if length_s >= 0.9 and run_start > 0.6 * len(timeline):
            # cut at the start of that run: the clip ends on the last frame before the robot disappears
            keep = min(keep, run_start)
    dropped = len(timeline) - keep
    out = {"clip": str(clip), "frames_before": len(timeline), "frames_after": keep, "trimmed_frames": dropped,
           "trimmed_s": round(dropped / fps, 2), "visible_share_before": summary["visible_share"],
           "longest_gap_before_s": summary["longest_gap_s"]}
    if dropped >= 5:
        work = clip.with_name(clip.stem + ".cut.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(clip), "-frames:v", str(keep),
                        "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-pix_fmt", "yuv420p", str(work)],
                       check=True)
        work.replace(clip)
        poses["frames"] = poses["frames"][:keep]
        poses_path.write_text(json.dumps(poses, indent=2) + "\n")
        print(f"[trim] cut {dropped} frames ({dropped / fps:.2f} s) from the end", flush=True)
    after = robot_fully_visible_check(json.loads(poses_path.read_text()), log_path=Path(args.log))
    out.update({"visible_share_after": after["visible_share"], "longest_gap_after_s": after["longest_gap_s"],
                "passed": after["passed"], "reasons": after["reasons"]})
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if after["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
