#!/usr/bin/env python3
"""Record flat-ground joint-body v3 rollouts as precise-controller reference shards.

Uses the env's own training HandTargetSampler (stage ``full``: standing reachable/low/floor/high,
walking stowed/look/reachable, smooth moving targets) on flat terrain. Shards are written per
robot-shard and skipped on ``--resume``; ``--dry-run`` is pure CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TASK_ID = "Isaac-WholeBody-JeploLab3-v1"
BODY_TEST_YAML = "policy/locomotion/eval/configs/body_test.yaml"
FLOAT_FIELDS = {
    "arm_joint_pos": 6,
    "body_roll": 1,
    "body_pitch": 1,
    "body_height": 1,
    "base_lin_vel": 2,
    "base_yaw_rate": 1,
    "command": 10,
}
OTHER_BYTES = {"fall": 1, "episode_id": 4, "done": 1}


def _expose_cpu_packages() -> None:
    """Keep CPU dry runs importable without executing policy/locomotion/__init__.py."""
    if importlib_available("isaaclab_tasks"):
        return
    for name, rel in (
        ("policy", "policy"),
        ("policy.locomotion", "policy/locomotion"),
        ("policy.locomotion.tasks", "policy/locomotion/tasks"),
        ("policy.locomotion.tasks.precise_body_v1", "policy/locomotion/tasks/precise_body_v1"),
    ):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(REPO_ROOT / rel)]
            sys.modules[name] = module


def importlib_available(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


_expose_cpu_packages()

from policy.locomotion.tasks.precise_body_v1 import dataset as precise_dataset
from policy.locomotion.tasks.precise_body_v1 import recorder


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bytes_per_robot_step() -> int:
    return sum(dim * 4 for dim in FLOAT_FIELDS.values()) + sum(OTHER_BYTES.values())


def shard_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Everything the run will record, including the proof that no test scenario seed is used."""
    import yaml

    envs = int(args.num_envs_per_shard)
    shards = int(args.shards)
    seconds = float(args.seconds)
    rate = float(args.rate_hz)
    if envs < 1 or shards < 1 or seconds <= 0.0 or rate <= 0.0:
        raise ValueError("num-envs-per-shard, shards, seconds and rate-hz must be positive")
    if abs(rate - 50.0) > 1e-9:
        raise ValueError(f"recorder rate_hz must be 50, got {rate}")
    steps = int(round(seconds * rate))
    if steps < 1:
        raise ValueError("seconds * rate_hz must be at least one step")
    robots = envs * shards
    if robots < 2048 or robots * steps < 2048 * 3000:
        raise ValueError(
            f"need at least 2048 robots x 60 s simulated (6,144,000 robot-steps), "
            f"plan has {robots} robots x {steps} steps = {robots * steps}"
        )
    cfg = precise_dataset.load_dataset_config(args.dataset_config)
    with open(REPO_ROOT / args.config_yaml, encoding="utf-8") as handle:
        body_cfg = yaml.safe_load(handle)
    with open(REPO_ROOT / BODY_TEST_YAML, encoding="utf-8") as handle:
        test_cfg = yaml.safe_load(handle)
    test_seeds = sorted({int(s["seed"]) for s in test_cfg["scenarios"]})
    used_seeds = [args.seed + i for i in range(shards)]
    overlap = sorted(set(used_seeds) & set(test_seeds))
    if overlap:
        raise ValueError(f"recording seed(s) {overlap} collide with body_test scenario seeds {test_seeds}")
    pool = REPO_ROOT / str(body_cfg["targets"]["pool_npz"])
    look = REPO_ROOT / str(body_cfg["targets"]["look_pose_file"])
    for path in (pool, look):
        if not path.is_file():
            raise FileNotFoundError(f"training target file not found: {path}")
    stage = body_cfg["stages"][args.stage]
    shard_robot_steps = envs * steps
    raw_bytes = shard_robot_steps * _bytes_per_robot_step()
    return {
        "schema": 1,
        "body": args.body,
        "config": args.config,
        "stage": args.stage,
        "flat_ground": True,
        "out": str(Path(args.out)),
        "rate_hz": rate,
        "steps_per_shard": steps,
        "shards": shards,
        "envs_per_shard": envs,
        "robots": robots,
        "robot_steps": robots * steps,
        "seeds": used_seeds,
        "resume": not bool(getattr(args, "overwrite", False)),
        "target_pool": str(body_cfg["targets"]["pool_npz"]),
        "target_pool_sha256": _sha256(pool),
        "look_pose_file": str(body_cfg["targets"]["look_pose_file"]),
        "families": {
            "standing": dict(stage["standing_families"]),
            "moving": dict(stage["moving_families"]),
        },
        "seed_proof": {
            "test_scenario_seeds": test_seeds,
            "training_seeds_used": used_seeds,
            "disjoint": True,
            "target_source": "env HandTargetSampler with the training target pool (target_pool.npz); "
            "test target samplers and replay_arm.npz are never called",
        },
        "bytes_uncompressed_per_shard": raw_bytes,
        "bytes_uncompressed_total": raw_bytes * shards,
        "under_3gb_uncompressed": raw_bytes * shards < 3 * 1024**3,
        "smoothing_cutoffs_hz": cfg["smoothing"]["cutoffs_hz"],
    }


def _shard_stem(index: int) -> str:
    return f"rollout_shard_{index:03d}"


def _shard_complete(out_dir: Path, index: int, steps: int, envs: int) -> bool:
    npz_path = out_dir / f"{_shard_stem(index)}.npz"
    yaml_path = out_dir / f"{_shard_stem(index)}.yaml"
    if not npz_path.is_file() or not yaml_path.is_file() or npz_path.stat().st_size == 0:
        return False
    import yaml

    with open(yaml_path, encoding="utf-8") as handle:
        meta = yaml.safe_load(handle)
    if not isinstance(meta, dict):
        return False
    if int(meta.get("steps", -1)) != int(steps) or int(meta.get("num_envs", -1)) != int(envs):
        return False
    import numpy as np

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "arm_joint_pos" not in data.files:
                return False
            return tuple(data["arm_joint_pos"].shape[:2]) == (int(steps), int(envs))
    except Exception:  # noqa: BLE001 - a truncated shard is rewritten
        return False


def _write_shard_atomic(out_dir: Path, index: int, rollout: dict[str, Any]) -> tuple[Path, Path]:
    stem = _shard_stem(index)
    tmp_dir = out_dir / f".{stem}.tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    npz_tmp, yaml_tmp = recorder.write_shard(tmp_dir, stem, rollout)
    npz_path = out_dir / f"{stem}.npz"
    yaml_path = out_dir / f"{stem}.yaml"
    os.replace(npz_tmp, npz_path)
    os.replace(yaml_tmp, yaml_path)
    tmp_dir.rmdir()
    return npz_path, yaml_path


def _write_manifest(out_dir: Path, plan: dict[str, Any], completed: list[int]) -> dict[str, Any]:
    files = []
    total = 0
    for index in completed:
        npz_path = out_dir / f"{_shard_stem(index)}.npz"
        size = npz_path.stat().st_size if npz_path.is_file() else 0
        total += size
        files.append({"shard": index, "npz": npz_path.name, "bytes": size})
    manifest = {
        "schema": 1,
        "plan": plan,
        "completed_shards": completed,
        "files": files,
        "total_bytes": total,
        "total_gb": total / 1024**3,
        "under_3gb": total < 3 * 1024**3,
    }
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / "manifest.json")
    return manifest


def _config_hash(plan: dict[str, Any], body_cfg_hash: str) -> str:
    payload = {key: plan[key] for key in (
        "body", "config", "stage", "flat_ground", "families", "steps_per_shard", "envs_per_shard",
        "shards", "seeds", "target_pool_sha256", "rate_hz",
    )}
    payload["body_config_hash"] = body_cfg_hash
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _run(args: argparse.Namespace, plan: dict[str, Any]) -> int:
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from policy.locomotion.eval import body_common as common
    from policy.locomotion.plugins.jeplo_lab3.env.register import (
        WHOLE_BODY_TRAIN_TASK_ID,
        register_whole_body,
    )
    from policy.locomotion.plugins.jeplo_lab3.env.tasks.whole_body_env_cfg import (
        WholeBodyEnvCfg,
        _flat_terrain_generator,
    )
    from policy.locomotion.tasks.whole_body_v1.config import config_hash, load_config

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    body_cfg = load_config(args.config)
    flat_cfg = json.loads(json.dumps(body_cfg))
    flat_cfg["ground"]["hard_share"] = 0.0
    config_hash_text = config_hash(flat_cfg)
    env_cfg = WholeBodyEnvCfg(config_name=args.config, stage=args.stage, play=False)
    env_cfg.body_config = flat_cfg
    env_cfg.config_hash = config_hash_text
    env_cfg.scene.num_envs = int(plan["envs_per_shard"])
    env_cfg.seed = int(plan["seeds"][0])
    env_cfg.scene.terrain.terrain_generator = _flat_terrain_generator()
    if getattr(args, "device", None):
        env_cfg.sim.device = str(args.device)
    register_whole_body()
    env = gym.make(WHOLE_BODY_TRAIN_TASK_ID, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    try:
        body = common.load_body_backend(
            args.body, checkpoint=args.checkpoint, device=str(env.device)
        )
        completed: list[int] = []
        overwrite = bool(getattr(args, "overwrite", False))
        for index in range(int(plan["shards"])):
            if not overwrite and _shard_complete(
                out_dir, index, int(plan["steps_per_shard"]), int(plan["envs_per_shard"])
            ):
                print(f"[record_rollouts] skip existing shard {index}", flush=True)
                completed.append(index)
                continue
            seed = int(plan["seeds"][index])
            rollout = recorder.record_rollout(
                body,
                env,
                steps=int(plan["steps_per_shard"]),
                body_name=args.body,
                checkpoint_path=args.checkpoint,
                config_hash=config_hash_text,
                rate_hz=float(plan["rate_hz"]),
                seed=seed,
            )
            rollout["metadata"].update(
                {
                    "shard": index,
                    "seed": seed,
                    "config": args.config,
                    "stage": args.stage,
                    "flat_ground": True,
                    "target_pool_sha256": plan["target_pool_sha256"],
                }
            )
            npz_path, _yaml_path = _write_shard_atomic(out_dir, index, rollout)
            completed.append(index)
            manifest = _write_manifest(out_dir, plan, sorted(completed))
            print(
                f"[record_rollouts] shard {index} wrote {npz_path} "
                f"({npz_path.stat().st_size} bytes; total {manifest['total_bytes']} bytes)",
                flush=True,
            )
        manifest = _write_manifest(out_dir, plan, sorted(completed))
        print(
            f"[record_rollouts] DONE shards={len(completed)} total_bytes={manifest['total_bytes']} "
            f"under_3gb={manifest['under_3gb']}",
            flush=True,
        )
        return 0 if manifest["under_3gb"] else 3
    finally:
        env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", default="go2_arx5_joint_body_v3")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--config", default="joint_body_v3")
    parser.add_argument("--config-yaml", default="policy/locomotion/tasks/whole_body_v1/configs/joint_body_v3.yaml")
    parser.add_argument("--stage", default="full")
    parser.add_argument("--dataset-config", default="dataset_v1")
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-envs-per-shard", dest="num_envs_per_shard", type=int, default=512)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--rate-hz", dest="rate_hz", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--resume", action="store_true", default=True,
                        help="skip complete shards (default; crash-safe)")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="redo existing shards")
    parser.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true", default=False)
    parser.add_argument("--device", default=None)
    parser.add_argument("--headless", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv):
        args = parser.parse_args(argv)
        if args.dry_run:
            plan = shard_plan(args)
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        parser.print_help()
        return 0
    from isaaclab.app import AppLauncher

    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(parser)
    args = parser.parse_args(argv)
    plan = shard_plan(args)
    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return _run(args, plan)
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
