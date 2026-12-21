#!/usr/bin/env python3
"""D1 overfit check: 5 demos, 5,000 steps, evaluated on exactly those 5 initial states.

Trains ACT privileged (J2 type) first, then ACT vision (J1 type), 5,000 steps each on demos 0..4,
then evals each checkpoint on seeds 1000..1004 reset from the demos' recorded initial_state
(--init-demos 0,1,2,3,4). ``--dry-run`` exercises imports/argparse with a tiny synthetic input and
prints the exact train/eval commands without touching the simulator or GPU.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.algorithms.base import format_flag_args, load_package_config
from policy.manipulation.algorithms.training_configs import load_training_config
from policy.manipulation.eval.baselines import select_initial_states

ACT_CONFIG = "policy/manipulation/algorithms/act/config.yaml"
EVAL_SCRIPT = "scripts/eval_pick_place_vision.py"
KIT_RETRY = "scripts/host/kit_retry.sh"
POLICY_TYPES: tuple[dict[str, str], ...] = (
    {
        "label": "j2_privileged",
        "obs_variant": "privileged",
        "config": "policy/manipulation/algorithms/act/j2_privileged.yaml",
        "dataset_repo_id": "pick_place_scripted_privileged",
    },
    {
        "label": "j1_vision",
        "obs_variant": "vision",
        "config": "policy/manipulation/algorithms/act/j1_vision.yaml",
        "dataset_repo_id": "pick_place_scripted_vision",
    },
)


def parse_demo_ids(text: str, demos: int) -> list[int]:
    try:
        ids = [int(tok.strip()) for tok in str(text).split(",") if tok.strip()]
    except ValueError as exc:
        raise ValueError(f"--demo-ids must be comma-separated ints, got {text!r}") from exc
    if len(ids) != int(demos):
        raise ValueError(f"--demo-ids has {len(ids)} entries but --demos is {demos}")
    if any(i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"--demo-ids must be unique non-negative ints, got {ids}")
    return ids


def build_train_command(
    *,
    policy_type: Mapping[str, str],
    dataset_root: Path,
    train_out: Path,
    demo_ids: list[int],
    steps: int,
    python: str,
    device: str,
) -> list[str]:
    cfg = load_training_config(_REPO_ROOT / policy_type["config"])
    base = load_package_config(_REPO_ROOT / ACT_CONFIG)
    flags = dict(base.get("flags", {}))
    flags.update(
        {
            "steps": int(steps),
            "save_freq": int(steps),
            "policy.chunk_size": int(cfg["policy"]["chunk_size"]),
            "policy.n_action_steps": int(cfg["policy"]["n_action_steps"]),
            "dataset.episodes": "[" + ",".join(str(i) for i in demo_ids) + "]",
            "policy.push_to_hub": "false",
            "trackio.enable": "false",
            "policy.device": device,
        }
    )
    argv = [
        python,
        "-m",
        str(base.get("module", "lerobot.scripts.lerobot_train")),
        f"--dataset.root={dataset_root}",
        f"--output_dir={train_out}",
        f"--dataset.repo_id={base.get('dataset_repo_id', 'local/go2_arx5')}",
        f"--policy.type={base.get('policy_type', 'act')}",
    ]
    argv.extend(format_flag_args(flags))
    return argv


def build_eval_command(
    *,
    policy_type: Mapping[str, str],
    dataset_root: Path,
    checkpoint: Path,
    hdf5: Path,
    output_dir: Path,
    demo_ids: list[int],
    demos: int,
    steps: int,
    seed_base: int,
    parallel_envs: int,
    max_episode_steps: int,
    python: str,
    train_log: Path,
    device: str,
) -> list[str]:
    argv = [
        "bash",
        str(_REPO_ROOT / KIT_RETRY),
        "--",
        python,
        str(_REPO_ROOT / EVAL_SCRIPT),
        "--dataset",
        str(dataset_root),
        "--policy",
        "learned",
        "--checkpoint",
        str(checkpoint),
        "--obs-variant",
        str(policy_type["obs_variant"]),
        "--episodes",
        str(int(demos)),
        "--seed-base",
        str(int(seed_base)),
        "--parallel-envs",
        str(int(parallel_envs)),
        "--max-episode-steps",
        str(int(max_episode_steps)),
        "--output-dir",
        str(output_dir),
        "--cell-id",
        f"d1_{policy_type['label']}",
        "--algo",
        "act",
        "--data-source",
        "scripted",
        "--n-demos",
        str(int(demos)),
        "--steps",
        str(int(steps)),
        "--hdf5",
        str(hdf5),
        "--init-demos",
        ",".join(str(i) for i in demo_ids),
        "--no-videos",
        "--train-log",
        str(train_log),
    ]
    return argv


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    demos = int(args.demos)
    demo_ids = parse_demo_ids(args.demo_ids, demos)
    data_dir = Path(args.data_dir)
    hdf5 = Path(args.hdf5) if args.hdf5 else data_dir / "demos" / "pick_place_scripted" / "pick_place_scripted.hdf5"
    work_dir = Path(args.work_dir)
    vision_dataset = Path(args.vision_dataset) if args.vision_dataset else (
        data_dir / "lerobot" / "pick_place_scripted_vision"
    )
    privileged_dataset = Path(args.privileged_dataset) if args.privileged_dataset else (
        data_dir / "lerobot" / "pick_place_scripted_privileged"
    )
    datasets = {"privileged": privileged_dataset, "vision": vision_dataset}
    seed_base = int(args.seed_base)
    seeds = [seed_base + i for i in range(demos)]
    python = str(args.policy_python or sys.executable)
    plan: dict[str, Any] = {
        "demos": demos,
        "demo_ids": demo_ids,
        "steps": int(args.steps),
        "seeds": seeds,
        "hdf5": str(hdf5),
        "work_dir": str(work_dir),
        "policy_types": [],
    }
    for policy_type in POLICY_TYPES:
        label = policy_type["label"]
        train_out = work_dir / "train" / f"d1_{label}"
        eval_out = work_dir / "eval" / f"d1_{label}"
        checkpoint = train_out / "checkpoints" / f"{int(args.steps):06d}" / "pretrained_model"
        train_log = work_dir / "logs" / f"train_d1_{label}.log"
        plan["policy_types"].append(
            {
                "label": label,
                "obs_variant": policy_type["obs_variant"],
                "dataset_root": str(datasets[policy_type["obs_variant"]]),
                "train_out": str(train_out),
                "checkpoint": str(checkpoint),
                "eval_out": str(eval_out),
                "train_command": build_train_command(
                    policy_type=policy_type,
                    dataset_root=datasets[policy_type["obs_variant"]],
                    train_out=train_out,
                    demo_ids=demo_ids,
                    steps=int(args.steps),
                    python=python,
                    device=str(args.device),
                ),
                "eval_command": build_eval_command(
                    policy_type=policy_type,
                    dataset_root=datasets[policy_type["obs_variant"]],
                    checkpoint=checkpoint,
                    hdf5=hdf5,
                    output_dir=eval_out,
                    demo_ids=demo_ids,
                    demos=demos,
                    steps=int(args.steps),
                    seed_base=seed_base,
                    parallel_envs=int(args.parallel_envs),
                    max_episode_steps=int(args.max_episode_steps),
                    python=python,
                    train_log=train_log,
                    device=str(args.device),
                ),
            }
        )
    return plan


def synthetic_smoke(demo_ids: list[int], seeds: list[int]) -> dict[str, Any]:
    """Exercise seed mapping + tiny synthetic 5-demo input without h5py/simulator."""
    actions = np.zeros((4, 7), dtype=np.float32)
    episodes = [
        {
            "demo": f"demo_{idx}",
            "actions": actions[:2],
            "initial_state": {
                "rigid_object": {
                    "dex_cube": {
                        "root_pose": np.asarray(
                            [[1.84 + 0.001 * k, -2.50, 0.324, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32
                        )
                    }
                }
            },
        }
        for k, idx in enumerate(demo_ids)
    ]
    mapped = select_initial_states(episodes, demo_ids, seeds)
    if len(mapped) != len(seeds):
        raise RuntimeError(f"synthetic initial-state mapping produced {len(mapped)}/{len(seeds)} states")
    return {
        "synthetic_demos": len(episodes),
        "actions_shape": [int(actions.shape[0]), int(actions.shape[1])],
        "seeds": list(seeds),
        "initial_states_mapped": len(mapped),
        "first_cube_root_pose": mapped[seeds[0]]["rigid_object"]["dex_cube"]["root_pose"].tolist(),
    }


def _run(argv: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n[argv] " + " ".join(str(a) for a in argv) + "\n")
        fh.flush()
        return subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode


def _read_results(results_csv: Path, cell_id: str) -> dict[str, Any] | None:
    import csv

    if not results_csv.is_file():
        return None
    with results_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("cell_id") == cell_id:
                return row
    return None


def execute(plan: Mapping[str, Any], work_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "plan": plan,
        "results": {},
    }
    for item in plan["policy_types"]:
        label = item["label"]
        train_log = work_dir / "logs" / f"train_d1_{label}.log"
        rc = _run(item["train_command"], train_log)
        if rc != 0:
            raise RuntimeError(f"D1 train {label} failed rc={rc}; see {train_log}")
        checkpoint = Path(item["checkpoint"])
        if not checkpoint.is_dir():
            raise RuntimeError(f"D1 train {label} produced no checkpoint at {checkpoint}")
        eval_log = work_dir / "logs" / f"eval_d1_{label}.log"
        rc = _run(item["eval_command"], eval_log)
        if rc != 0:
            raise RuntimeError(f"D1 eval {label} failed rc={rc}; see {eval_log}")
        cell_id = f"d1_{label}"
        row = _read_results(Path(item["eval_out"]) / "results.csv", cell_id)
        if row is None:
            raise RuntimeError(f"D1 eval {label} wrote no results.csv row for {cell_id}")
        summary["results"][label] = {
            "successes": int(row["successes"]),
            "n_eval": int(row["n_eval"]),
            "results_csv": str(Path(item["eval_out"]) / "results.csv"),
        }
    summary["order"] = [item["label"] for item in plan["policy_types"]]
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="/workspace/cerberus-data/box_g")
    ap.add_argument("--hdf5", default="", help="source HDF5 with initial_state (default under --data-dir)")
    ap.add_argument("--vision-dataset", default="")
    ap.add_argument("--privileged-dataset", default="")
    ap.add_argument("--work-dir", default="/workspace/cerberus-data/box_g/d1_overfit")
    ap.add_argument("--demos", type=int, default=5)
    ap.add_argument("--demo-ids", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--parallel-envs", type=int, default=4)
    ap.add_argument("--max-episode-steps", type=int, default=600)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--policy-python", default="", help="python used for lerobot train/eval (default sys.executable)")
    ap.add_argument("--summary-json", default="", help="write summary JSON here (default <work-dir>/d1_summary.json)")
    ap.add_argument("--dry-run", action="store_true", help="print plan + synthetic input check; no GPU/sim")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if int(args.demos) < 1 or int(args.steps) < 1:
        raise SystemExit("--demos and --steps must be >= 1")
    plan = build_plan(args)
    if args.dry_run:
        smoke = synthetic_smoke(plan["demo_ids"], plan["seeds"])
        print(json.dumps({"dry_run": True, "plan": plan, "synthetic": smoke}, indent=2, sort_keys=True))
        return 0
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    summary = execute(plan, work_dir)
    summary_path = Path(args.summary_json) if args.summary_json else work_dir / "d1_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    for label in summary["order"]:
        result = summary["results"][label]
        print(f"[d1] {label}: successes={result['successes']}/{result['n_eval']}")
    print(f"[d1] summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
