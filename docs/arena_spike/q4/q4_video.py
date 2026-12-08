#!/usr/bin/env python3
"""Q4 video launch — a SEPARATE Kit process per recording, after every experiment upload (PLAN section 7).

`q3_video.py` drives `q3_arena_run.py`, which cannot express the Q4 `procedure`/`hold` keys, so a Q4 recording goes
through `q4_run.py` with the same spec plus capture keys (`capture_dir`, `capture_width`, `capture_height`,
`capture_single`) — no new command-line flags, so the CONTRACT 3.3 runner CLI is unchanged.

Cameras: a close side view of the pads and cube and a wider view of the hand, 640x360 each, stacked (the recorder's
layout); `--single-camera` is the retry after an RTX OOM. A 0.25x slowed copy is made with ffmpeg (imageio's bundled
binary when the system one is missing). Stills written by the runner are uploaded even when the MP4 fails.

    /isaac-sim/python.sh docs/arena_spike/q4/q4_video.py --plan <dir>/video_plan.json --name K0 \
        --out-dir <dir>/video/K0 [--single-camera --width 480 --height 270]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

Q4 = Path(__file__).resolve().parent
Q3 = Q4.parent / "q3"
sys.path.insert(0, str(Q3))
sys.path.insert(0, str(Q4))

import q3_launch
import q3_video
import q4_specs as S
import upload


def log(msg: str) -> None:
    print(f"[q4v] {msg}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--r2-target", default="")
    ap.add_argument("--single-camera", action="store_true")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args(argv)
    plan = json.loads(Path(args.plan).read_text())
    entry = next((e for e in plan.get("entries") or [] if e.get("name") == args.name), None)
    if entry is None:
        log(f"{args.name} is not in the video plan")
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = {**S.runtime_spec(entry.get("spec") or {}),
            "capture_dir": str(out), "capture_width": args.width, "capture_height": args.height,
            "capture_single": bool(args.single_camera)}
    cmd = ["/isaac-sim/python.sh", str(Q4 / "q4_run.py"), "--variant", args.name,
           "--spec-json", json.dumps(spec), "--attempts", "1", "--out-dir", str(out)]
    log(f"record {args.name} single={args.single_camera} {args.width}x{args.height}")
    launch_info = q3_launch.launch_with_crash_retry(
        cmd, log_path=out / "run.log", timeout=args.timeout,
        required_artifacts=(out / "attempt_00.mp4",), max_launches=q3_launch.MAX_LAUNCHES,
        pause_s=q3_launch.PAUSE_S)
    log_text = ""
    try:
        log_text = (out / "run.log").read_text(errors="replace")[-4000:]
    except OSError:
        pass
    oom = "OUT_OF_DEVICE_MEMORY" in log_text or "vkAllocateMemory" in log_text
    videos = sorted(out.glob("attempt_*.mp4"))
    stills = sorted(out.glob("still_*.png")) + sorted((out / "stills").glob("*.png"))
    slowed = [q3_video.slow_copy(video) for video in videos]
    upload_status = "ok"
    try:
        extra = [out / "launches.json"] if (out / "launches.json").is_file() else []
        for path in videos + stills + [Path(p) for p in slowed if p] + extra:
            upload.upload_file(path, f"video/{args.name}/{path.name}", args.r2_target or None)
    except Exception as exc:  # noqa: BLE001
        upload_status = f"upload failed: {type(exc).__name__}: {exc}"
    summary = {"name": args.name, "spec": spec, "returncode": launch_info["rc"],
               "videos": [str(v) for v in videos], "stills": [str(s) for s in stills], "slowed": slowed,
               "upload": upload_status, "single_camera": bool(args.single_camera),
               "resolution": [args.width, args.height], "launch": launch_info,
               "capture_supported": bool(videos), "failure_kind": (None if videos else ("rtx_oom" if oom else "no_capture_support")),
               "note": "frames require q4_run.py to honour capture_dir/capture_* spec keys"}
    (out / "video_summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps({k: summary[k] for k in ("name", "returncode", "videos", "stills", "upload")}))
    if not videos:
        if oom:
            log("NO VIDEO: RTX OOM signature in the log; the session may retry once at lower resolution")
            return 4
        log("NO VIDEO / NOT AVAILABLE: the runner produced no attempt_*.mp4 and there is no RTX OOM signature "
            "(capture failed or unsupported); the session must not retry")
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
