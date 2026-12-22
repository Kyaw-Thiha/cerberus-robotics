#!/usr/bin/env python3
"""Convert pick_place HDF5 -> LeRobot v3.0 (vision video columns or privileged env-state).

Choice logged: Arena's convert_hdf5_to_lerobot.py writes v2.1 (refused by LeRobot 0.7.1) and has no path for
our camera_obs keys, so this script uses the direct pyarrow v3 writer in vision_dataset.py with ffmpeg video
encoding. A subset episode list file (25<50<100<200 by sorted episode id) is written beside the dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.datasets.obs_spec import OBS_VARIANTS, load_observation_spec
from policy.manipulation.datasets.vision_dataset import (
    DEFAULT_TASK,
    VisionDatasetError,
    iter_hdf5_episodes,
    nested_episode_lists,
    recompute_dataset_stats,
    verify_root,
    write_vision_dataset,
)

DEFAULT_SUBSET_COUNTS = (25, 50, 100, 200)


def parse_counts(value: str) -> list[int] | str | None:
    """Parse --subset-counts: 'auto' derives from available demos; '' disables lists."""
    if value is None:
        return "auto"
    text = value.strip()
    if not text:
        return None
    if text.lower() == "auto":
        return "auto"
    out = [int(v.strip()) for v in text.split(",") if v.strip()]
    return out or None


def auto_subset_counts(total_episodes: int) -> list[int]:
    """Default subset counts for the demos actually available (never exceed total_episodes)."""
    total = int(total_episodes)
    if total < 1:
        raise VisionDatasetError(f"subset count auto requires at least 1 episode, got {total}")
    counts = [c for c in DEFAULT_SUBSET_COUNTS if c <= total]
    if not counts or counts[-1] < total:
        counts.append(total)
    return counts


def count_hdf5_episodes(hdf5_path: str | Path, *, include_failed: bool = False) -> int:
    """Count convertible demos cheaply from HDF5 metadata (same success filter as iter_hdf5_episodes)."""
    import h5py

    path = Path(hdf5_path)
    with h5py.File(path, "r") as f:
        if "data" not in f:
            raise VisionDatasetError(f"{path} has no 'data' group")
        data = f["data"]
        names = [k for k in data if k.startswith("demo")]
        if not names:
            raise VisionDatasetError(f"{path} has no demos under data/")
        return sum(
            1 for name in names
            if include_failed or bool(data[name].attrs.get("success", True))
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf5", default="")
    ap.add_argument("--out-dir", default="", help="parent directory; dataset is written to <out-dir>/<repo-id>")
    ap.add_argument(
        "--recompute-stats",
        default="",
        metavar="DATASET_ROOT",
        help="rewrite only meta/stats.json for an existing converted LeRobot v3 dataset (no HDF5 needed)",
    )
    ap.add_argument("--image-samples", type=int, default=256, help="frame subsample per video for recompute-stats")
    ap.add_argument("--repo-id", default="pick_place_scripted")
    ap.add_argument("--obs-variant", choices=OBS_VARIANTS, default="vision")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--video-codec", default="libsvtav1")
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--gop", type=int, default=2)
    ap.add_argument("--include-failed", action="store_true")
    ap.add_argument(
        "--subset-counts",
        default="auto",
        help="comma list, 'auto' (default: derive from available demos), or '' to disable subset lists",
    )
    ap.add_argument("--episode-lists", default="", help="optional extra path for the nested episode list JSON")
    ap.add_argument("--report", default="")
    args = ap.parse_args(argv)

    if args.recompute_stats:
        try:
            summary = recompute_dataset_stats(Path(args.recompute_stats), max_image_samples=args.image_samples)
            if args.report:
                rp = Path(args.report)
                rp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_text(json.dumps({"status": "done", **summary}, indent=2) + "\n")
            print(json.dumps({"status": "done", **summary}, indent=2))
            return 0
        except (VisionDatasetError, ValueError, OSError, RuntimeError) as exc:
            print(f"recompute-stats failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    if not args.hdf5 or not args.out_dir:
        ap.error("--hdf5 and --out-dir are required unless --recompute-stats is used")
    report: dict = {"status": "running", "hdf5": args.hdf5, "obs_variant": args.obs_variant}
    report_path = Path(args.report) if args.report else Path(args.out_dir) / (
        f"conversion_report_{args.repo_id}_{args.obs_variant}.json"
    )
    try:
        spec = load_observation_spec()
        counts = parse_counts(args.subset_counts)
        if counts == "auto":
            counts = auto_subset_counts(
                count_hdf5_episodes(args.hdf5, include_failed=args.include_failed)
            )
        episodes = iter_hdf5_episodes(
            args.hdf5,
            spec=spec,
            obs_variant=args.obs_variant,
            default_task=args.task,
            include_failed=args.include_failed,
        )
        root = Path(args.out_dir) / args.repo_id
        written = write_vision_dataset(
            episodes,
            root,
            repo_id=args.repo_id,
            obs_variant=args.obs_variant,
            spec=spec,
            fps=args.fps,
            video_codec=args.video_codec,
            video_crf=args.crf,
            video_gop=args.gop,
            source_hdf5=args.hdf5,
            subset_counts=counts,
            task_fallback=args.task,
        )
        report["written"] = written
        report["subset_counts"] = list(counts) if counts else []
        if counts:
            lists = nested_episode_lists(counts, written["episodes"])
            if args.episode_lists:
                lp = Path(args.episode_lists)
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(json.dumps(lists, indent=2) + "\n")
                report["episode_lists_path"] = str(lp)
            else:
                report["episode_lists_path"] = str(root / "meta" / "episode_lists.json")
        report["verify"] = verify_root(root, spec=spec, obs_variant=args.obs_variant)
        if not report["verify"]["ok"]:
            raise RuntimeError("layout verification failed: " + "; ".join(report["verify"]["failures"]))
        report["status"] = "done"
        rc = 0
    except (VisionDatasetError, FileExistsError, RuntimeError, ValueError) as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()[-3000:])
        rc = 1
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "obs_variant", "written", "verify") if k in report},
                     indent=2, default=str))
    if rc:
        print(report.get("error", "conversion failed"), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
