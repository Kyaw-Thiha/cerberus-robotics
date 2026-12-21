#!/usr/bin/env python3
"""Convert drawer (articulated_open) RL-teacher HDF5 -> LeRobot v3.0 vision dataset.

Same direct pyarrow v3 + ffmpeg video writer as pick_place (vision_dataset.py); the observation spec
is skills/articulated_open/observation.yaml (vision only: wrist/global RGB + 15-d arm state, 7-d
absolute arm + gripper action). Default nested episode lists are 25/50/100/200/500 sorted ids.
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

from policy.manipulation.datasets.obs_spec import load_observation_spec
from policy.manipulation.datasets.vision_dataset import (
    VisionDatasetError,
    iter_hdf5_episodes,
    nested_episode_lists,
    recompute_dataset_stats,
    verify_root,
    write_vision_dataset,
)

DRAWER_SKILL = "articulated_open"
DEFAULT_REPO_ID = "drawer_rl_teacher"
DEFAULT_SUBSET_COUNTS = "25,50,100,200,500"


def parse_counts(value: str) -> list[int] | None:
    if not value or not value.strip():
        return None
    out = [int(v.strip()) for v in value.split(",") if v.strip()]
    return out or None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf5", default="")
    ap.add_argument("--out-dir", default="", help="parent directory; dataset is written to <out-dir>/<repo-id>")
    ap.add_argument(
        "--recompute-stats",
        default="",
        metavar="DATASET_ROOT",
        help="rewrite only meta/stats.json for an existing converted drawer LeRobot v3 dataset",
    )
    ap.add_argument(
        "--image-samples", type=int, default=256,
        help="frame subsample per video for --recompute-stats",
    )
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--fps", type=float, default=None, help="default: spec env.control_rate_hz (20)")
    ap.add_argument("--task", default="", help="fallback task string when HDF5 episode attr is absent")
    ap.add_argument("--video-codec", default="libsvtav1")
    ap.add_argument("--crf", type=int, default=30)
    ap.add_argument("--gop", type=int, default=2)
    ap.add_argument("--include-failed", action="store_true")
    ap.add_argument(
        "--subset-counts", default=DEFAULT_SUBSET_COUNTS,
        help=f"comma list (default {DEFAULT_SUBSET_COUNTS}); '' disables subset lists",
    )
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

    report: dict = {"status": "running", "hdf5": args.hdf5, "skill": DRAWER_SKILL, "obs_variant": "vision"}
    report_path = Path(args.report) if args.report else Path(args.out_dir) / (
        f"conversion_report_{args.repo_id}_vision.json"
    )
    try:
        spec = load_observation_spec(skill=DRAWER_SKILL)
        fps = float(args.fps if args.fps is not None else spec["env"]["control_rate_hz"])
        task = args.task or str(spec.get("task", "drawer"))
        counts = parse_counts(args.subset_counts)
        episodes = iter_hdf5_episodes(
            args.hdf5,
            spec=spec,
            obs_variant="vision",
            default_task=task,
            include_failed=args.include_failed,
        )
        root = Path(args.out_dir) / args.repo_id
        written = write_vision_dataset(
            episodes,
            root,
            repo_id=args.repo_id,
            obs_variant="vision",
            spec=spec,
            fps=fps,
            video_codec=args.video_codec,
            video_crf=args.crf,
            video_gop=args.gop,
            source_hdf5=args.hdf5,
            subset_counts=counts,
            task_fallback=task,
        )
        report["written"] = written
        if counts:
            lists = nested_episode_lists(counts, written["episodes"])
            report["episode_lists_path"] = str(root / "meta" / "episode_lists.json")
            report["episode_lists"] = {k: len(v) for k, v in lists.items()}
        report["verify"] = verify_root(root, spec=spec, obs_variant="vision")
        if not report["verify"]["ok"]:
            raise RuntimeError("layout verification failed: " + "; ".join(report["verify"]["failures"]))
        report["status"] = "done"
        rc = 0
    except (VisionDatasetError, FileExistsError, RuntimeError, ValueError) as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()[-3000:])
        rc = 1
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(
        {k: report[k] for k in ("status", "skill", "obs_variant", "written", "verify") if k in report},
        indent=2, default=str,
    ))
    if rc:
        print(report.get("error", "conversion failed"), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
