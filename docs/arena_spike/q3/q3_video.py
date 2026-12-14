#!/usr/bin/env python3
"""Video launch for the E-series — a SEPARATE process per recording, after every experiment upload.

Reads `video_plan.json` (written by the driver: E4, then the best variant with a cube, then E2 when nothing held),
and records ONE attempt of one entry per process. Kit's app can only be launched once per process, so the box entry
script loops the plan. The recording runs through `q3_arena_run.py` with `--capture-dir`, so the variant's overrides
(cube size, no-cube mode, arm gains, pad friction) are applied and read back by exactly the same code as the
experiment — the video cannot show a different scene than the measurement.

Cameras: a close side view of the pads and cube (the closing axis across the frame) and a wide view of the hand and
cube, 640x360 each, stacked side by side. `--single-camera` is the retry after an RTX OOM. Three stills per attempt
(first/middle/last) are saved even when the MP4 fails. A 0.25x slowed copy is made with ffmpeg (imageio's bundled
binary if the system one is missing).

Overlays (phase labels, collider visualisation) are NOT implemented: the brief caps overlay work at 10 minutes and
this session cannot test rendering on a GPU. The videos show what the pads and cube do; they are not a diagnostic
overlay.

    /isaac-sim/python.sh docs/arena_spike/q3/q3_video.py --plan <dir>/video_plan.json --name E4 \
        --out-dir <dir>/video/E4 --asset-dir data/assets/go2_arx5 [--single-camera]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import q3_launch

ASSET_FILES = {"patched": "go2_arx5_patched.usd", "padboxes": "go2_arx5_padboxes.usd"}


def log(msg: str) -> None:
    print(f"[q3v] {msg}", flush=True)


def runtime_spec(spec: dict) -> dict:
    out = {k: v for k, v in spec.items()
           if k not in ("asset", "cube", "pick_kind", "pick_box_size_m", "name")}
    if spec.get("cube") == "none":
        out["cube_mode"] = "none"
    if spec.get("cube") == "resized":
        out["cube_edge_m"] = float(spec["cube_edge_m"])
    if spec.get("asset") == "padboxes":
        out["pad_box"] = True
    return out


def slow_copy(mp4: Path) -> str | None:
    out = mp4.with_name(mp4.stem + "_0p25x.mp4")
    exe = "ffmpeg"
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(mp4),
                               "-vf", "setpts=4.0*PTS", "-an", str(out)],
                              capture_output=True, text=True, timeout=180, check=False)
        if proc.returncode == 0 and out.is_file():
            return str(out)
        log(f"ffmpeg failed ({proc.returncode}): {(proc.stderr or '')[:300]}")
    except Exception as exc:  # noqa: BLE001
        log(f"ffmpeg unavailable: {type(exc).__name__}: {exc}")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--asset-dir", default="data/assets/go2_arx5")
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
    spec = entry.get("spec") or {}
    asset = str(Path(args.asset_dir) / ASSET_FILES.get(spec.get("asset", "patched"),
                                                       ASSET_FILES["patched"]))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    overrides = runtime_spec(spec)
    cmd = [
        "/isaac-sim/python.sh", str(HERE / "q3_arena_run.py"),
        "--variant", args.name, "--overrides", json.dumps(overrides),
        "--attempts", "1", "--out-dir", str(out),
        "--physics-dump", str(out / "physics_dump.json"),
        "--contact-normals", str(out / "contact_normals.jsonl"),
        "--asset", asset, "--pick-kind", str(spec.get("pick_kind", "arena")),
        "--capture-dir", str(out), "--capture-width", str(args.width),
        "--capture-height", str(args.height),
    ]
    if args.single_camera:
        cmd += ["--capture-single"]
    if spec.get("pick_box_size_m") is not None:
        cmd += ["--pick-box-size", str(float(spec["pick_box_size_m"]))]
    if spec.get("grasp_z_offset") is not None:
        cmd += ["--grasp-z-offset", str(float(spec["grasp_z_offset"]))]
    log(f"record {args.name} asset={Path(asset).name} single={args.single_camera}")
    # A Kit startup crash is retried by the shared policy (3 launches, 5 s apart); a written MP4 counts as success
    # even if the recorder then hangs in SimulationApp shutdown and is timed out.
    launch_info = q3_launch.launch_with_crash_retry(
        cmd, log_path=out / "run.log", timeout=args.timeout,
        required_artifacts=(out / "attempt_00.mp4",), max_launches=q3_launch.MAX_LAUNCHES,
        pause_s=q3_launch.PAUSE_S)
    rc = launch_info["rc"]
    log(f"record launches={launch_info['launch_count']} crashes={launch_info['crash_count']} "
        f"success={launch_info['success']} rc={rc}")

    videos = sorted(out.glob("attempt_*.mp4"))
    stills = sorted(out.glob("still_*.png"))
    slowed = [slow_copy(v) for v in videos]
    upload = "ok"
    try:
        import upload as up

        extra = [out / "launches.json"] if (out / "launches.json").is_file() else []
        for f in videos + stills + [Path(p) for p in slowed if p] + extra:
            up.upload_file(f, f"video/{args.name}/{f.name}", args.r2_target or None)
    except Exception as exc:  # noqa: BLE001
        upload = f"upload failed: {type(exc).__name__}: {exc}"
    summary = {"name": args.name, "spec": spec, "asset": asset, "returncode": rc,
               "videos": [str(v) for v in videos], "stills": [str(s) for s in stills], "slowed": slowed,
               "upload": upload, "single_camera": bool(args.single_camera),
               "resolution": [args.width, args.height], "launch": launch_info}
    (out / "video_summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary))
    return 0 if videos else 4


if __name__ == "__main__":
    raise SystemExit(main())
