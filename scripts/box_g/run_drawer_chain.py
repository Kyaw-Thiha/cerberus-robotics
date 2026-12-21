#!/usr/bin/env python3
"""G4 drawer teacher chain driver: L0..L3 lab-recipe variants, eval every 50 iterations, stop at usable.

Usable = deterministic eval_teacher success_rate_33 >= 0.50; then 500 teacher rollouts are recorded.
Each variant gets a ~45 min wall-clock box. Resumable per variant via variant_result.json.
``--dry-run`` prints the full command plan on CPU. Simulator path UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

TEACHER_YAML = "policy/manipulation/skills/articulated_open/teacher.yaml"
EXPERIMENT_NAME = "s19_articulated_open_teacher"
ENTRY = "scripts/box_g/teacher_variant_entry.py"
ROLLOUT_ENTRY = "scripts/box_g/record_teacher_rollouts.py"


def _launcher(args: argparse.Namespace) -> str:
    return args.isaaclab or os.environ.get("ISAACLAB_PATH", "/workspace/isaaclab") + "/isaaclab.sh"


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    launcher = _launcher(args)
    out = Path(args.out_dir)
    variants = []
    base_cfg = yaml.safe_load((_REPO_ROOT / TEACHER_YAML).read_text(encoding="utf-8")) or {}
    for variant in common.DRAWER_VARIANT_ORDER:
        cfg = common.drawer_variant_config(base_cfg, variant)
        variant_yaml = out / "variants" / f"{variant}.yaml"
        train_cmd = [
            launcher, "-p", ENTRY, "--teacher-config", str(variant_yaml), "train",
            "--task", "drawer", "--num_envs", str(args.num_envs),
            "--max_iterations", str(args.max_iterations),
            "--epoch_iterations", str(common.DRAWER_EVAL_EVERY), "--seed", str(args.seed),
            "--experiment_name", EXPERIMENT_NAME, "--run_name", f"drawer_{variant}",
            "--out_dir", str(out / "train"),
        ]
        if args.leg_models:
            train_cmd.extend(["--leg_models", str(args.leg_models)])
        eval_cmd = [
            launcher, "-p", ENTRY, "--teacher-config", str(variant_yaml), "eval",
            "--checkpoint", "<run_dir>/model_<iter>.pt", "--task", "drawer",
            "--num_envs", str(args.eval_envs), "--steps", "600", "--seed", str(args.seed),
            "--mode", "deterministic", "--out_dir",
            str(out / "eval" / variant / "it<iter>"), "--no_video", "--headless",
        ]
        rollout_cmd = [
            launcher, "-p", ROLLOUT_ENTRY, "--checkpoint", "<usable_ckpt>",
            "--out", str(out / "rollouts" / f"{variant}_500.hdf5"),
            "--task", "drawer", "--num-rollouts", str(common.DRAWER_ROLLOUT_COUNT),
            "--num-envs", str(args.rollout_envs), "--steps", "600", "--seed", str(args.seed),
            "--teacher_config", str(variant_yaml),
        ]
        variants.append({
            "variant": variant,
            "switches": cfg["recipe"]["switches"],
            "variant_yaml": str(variant_yaml),
            "variant_minutes": float(args.variant_minutes),
            "train_command": train_cmd,
            "eval_every_iterations": common.DRAWER_EVAL_EVERY,
            "eval_command_pattern": eval_cmd,
            "usable_threshold": common.DRAWER_USABLE_RATE,
            "rollout_command": rollout_cmd,
        })
    return {"driver": "G4 drawer chain", "status": "DRY_RUN", "variants": variants,
            "label": "UNTESTED IN SIMULATOR"}


def _newest_run_dir(train_root: Path, run_name: str, since: float) -> Path | None:
    candidates = []
    if train_root.is_dir():
        for p in train_root.iterdir():
            if p.is_dir() and p.name.endswith(f"_{run_name}") and p.stat().st_mtime >= since - 1.0:
                candidates.append(p)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _stop_process(proc: subprocess.Popen, grace_s: float = 20.0) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    t0 = time.monotonic()
    while proc.poll() is None and time.monotonic() - t0 < grace_s:
        time.sleep(0.5)
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def _gpu_ok() -> bool:
    """Best-effort nvidia-smi gate before launching an eval beside training."""
    if shutil.which("nvidia-smi") is None:
        return True
    try:
        raw = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False, timeout=10,
        ).stdout
        used, total = common.parse_gpu_memory_csv(raw)
    except Exception:  # noqa: BLE001 - missing nvidia-smi in container is not fatal
        return True
    return bool(common.gpu_guard_decision(used, total, 1)["ok"])


def run_variant(args: argparse.Namespace, variant: str, plan: dict[str, Any]) -> dict[str, Any]:
    launcher = _launcher(args)
    out = Path(args.out_dir)
    variant_yaml = out / "variants" / f"{variant}.yaml"
    variant_yaml.parent.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load((_REPO_ROOT / TEACHER_YAML).read_text(encoding="utf-8")) or {}
    variant_yaml.write_text(
        yaml.safe_dump(common.drawer_variant_config(base_cfg, variant), sort_keys=False), encoding="utf-8"
    )
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    train_log = log_dir / f"train_{variant}.log"
    train_cmd = list(plan["train_command"])
    t_start = time.time()
    with open(train_log, "a", encoding="utf-8") as fh:
        fh.write("\n[argv] " + " ".join(train_cmd) + "\n")
        fh.flush()
        proc = subprocess.Popen(train_cmd, stdout=fh, stderr=subprocess.STDOUT)
        evaluated: set[str] = set()
        evals: list[dict[str, Any]] = []
        usable_ckpt: Path | None = None
        timed_out = False
        while True:
            time.sleep(5.0)
            run_dir = _newest_run_dir(out / "train" / EXPERIMENT_NAME, f"drawer_{variant}", t_start)
            if run_dir is not None:
                ckpt = common.next_checkpoint_file(run_dir, sorted(evaluated))
                if ckpt is not None:
                    evaluated.add(ckpt.name)
                    iteration = ckpt.stem.split("_")[-1]
                    eval_out = out / "eval" / variant / f"it{iteration}"
                    eval_cmd = [
                        launcher, "-p", ENTRY, "--teacher-config", str(variant_yaml), "eval",
                        "--checkpoint", str(ckpt), "--task", "drawer",
                        "--num_envs", str(args.eval_envs), "--steps", "600",
                        "--seed", str(args.seed), "--mode", "deterministic",
                        "--out_dir", str(eval_out), "--no_video", "--headless",
                    ]
                    while not _gpu_ok() and proc.poll() is None:
                        time.sleep(10.0)
                    eval_log = log_dir / f"eval_{variant}_{ckpt.name}.log"
                    with open(eval_log, "a", encoding="utf-8") as efh:
                        subprocess.run(eval_cmd, stdout=efh, stderr=subprocess.STDOUT, check=False)
                    summary_path = eval_out / "eval_teacher.json"
                    payload: dict[str, Any] = {}
                    if summary_path.is_file():
                        try:
                            payload = json.loads(summary_path.read_text(encoding="utf-8"))
                        except ValueError:
                            payload = {}
                    usable = common.drawer_usable(payload)
                    evals.append({"checkpoint": str(ckpt), "eval_json": str(summary_path), "usable": usable})
                    if usable:
                        usable_ckpt = ckpt
                        break
            if proc.poll() is not None:
                break
            if (time.time() - t_start) / 60.0 >= float(args.variant_minutes):
                timed_out = True
                _stop_process(proc)
                break
        if proc.poll() is None:
            _stop_process(proc)
        returncode = proc.poll()
    result: dict[str, Any] = {
        "variant": variant,
        "minutes": (time.time() - t_start) / 60.0,
        "timed_out": timed_out,
        "train_returncode": returncode,
        "train_log": str(train_log),
        "evals": evals,
        "usable": usable_ckpt is not None,
        "usable_checkpoint": str(usable_ckpt) if usable_ckpt else None,
    }
    if usable_ckpt is not None:
        rollout_out = out / "rollouts" / f"{variant}_500.hdf5"
        rollout_log = log_dir / f"rollouts_{variant}.log"
        rollout_cmd = [
            launcher, "-p", ROLLOUT_ENTRY, "--checkpoint", str(usable_ckpt),
            "--out", str(rollout_out), "--task", "drawer",
            "--num-rollouts", str(common.DRAWER_ROLLOUT_COUNT),
            "--num-envs", str(args.rollout_envs), "--steps", "600", "--seed", str(args.seed),
            "--teacher_config", str(variant_yaml), "--headless",
        ]
        with open(rollout_log, "a", encoding="utf-8") as rfh:
            rfh.write("\n[argv] " + " ".join(rollout_cmd) + "\n")
            rfh.flush()
            rc_rollout = subprocess.run(rollout_cmd, stdout=rfh, stderr=subprocess.STDOUT, check=False).returncode
        result.update({"rollouts_hdf5": str(rollout_out), "rollouts_rc": rc_rollout,
                       "rollouts_log": str(rollout_log)})
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", "--out-dir", dest="out_dir", required=True)
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--max_iterations", type=int, default=3000)
    ap.add_argument("--eval_envs", type=int, default=256)
    ap.add_argument("--rollout_envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--leg_models", default=None)
    ap.add_argument("--isaaclab", default=None, help="path to isaaclab.sh")
    ap.add_argument("--variant_minutes", type=float, default=common.DRAWER_VARIANT_MINUTES)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    base_cfg = yaml.safe_load((_REPO_ROOT / TEACHER_YAML).read_text(encoding="utf-8")) or {}
    launcher = _launcher(args)
    if args.dry_run:
        variants = args.variants or list(common.DRAWER_VARIANT_ORDER)
        plan_list = []
        for variant in variants:
            cfg = common.drawer_variant_config(base_cfg, variant)
            variant_yaml = out / "variants" / f"{variant}.yaml"
            train_cmd = [
                launcher, "-p", ENTRY, "--teacher-config", str(variant_yaml), "train",
                "--task", "drawer", "--num_envs", str(args.num_envs),
                "--max_iterations", str(args.max_iterations),
                "--epoch_iterations", str(common.DRAWER_EVAL_EVERY), "--seed", str(args.seed),
                "--experiment_name", EXPERIMENT_NAME, "--run_name", f"drawer_{variant}",
                "--out_dir", str(out / "train"),
            ]
            plan_list.append({
                "variant": variant, "switches": cfg["recipe"]["switches"],
                "variant_yaml": str(variant_yaml), "train_command": train_cmd,
                "eval_every_iterations": common.DRAWER_EVAL_EVERY,
                "eval_command_pattern": [
                    launcher, "-p", ENTRY, "--teacher-config", str(variant_yaml), "eval",
                    "--checkpoint", "<run_dir>/model_<iter>.pt", "--task", "drawer",
                    "--num_envs", str(args.eval_envs), "--steps", "600", "--seed", str(args.seed),
                    "--mode", "deterministic", "--out_dir", str(out / "eval" / variant / "it<iter>"),
                    "--no_video", "--headless",
                ],
                "usable_threshold": common.DRAWER_USABLE_RATE,
                "rollout_command": [
                    launcher, "-p", ROLLOUT_ENTRY, "--checkpoint", "<usable_ckpt>",
                    "--out", str(out / "rollouts" / f"{variant}_500.hdf5"), "--task", "drawer",
                    "--num-rollouts", str(common.DRAWER_ROLLOUT_COUNT),
                    "--num-envs", str(args.rollout_envs), "--steps", "600", "--seed", str(args.seed),
                    "--teacher_config", str(variant_yaml), "--headless",
                ],
                "variant_minutes": float(args.variant_minutes),
            })
        print(json.dumps({"driver": "G4 drawer chain", "status": "DRY_RUN", "variants": plan_list,
                          "label": "UNTESTED IN SIMULATOR"}, indent=2, sort_keys=True))
        return 0
    (out / "variants").mkdir(parents=True, exist_ok=True)
    names = args.variants or list(common.DRAWER_VARIANT_ORDER)
    for variant in names:
        if variant not in common.DRAWER_VARIANTS:
            print(f"[drawer_chain] unknown variant {variant!r}", file=sys.stderr)
            return 2
        result_path = out / f"variant_result_{variant}.json"
        if result_path.is_file() and not args.force:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
            print(f"[drawer_chain] {variant} already recorded (usable={prev.get('usable')}); skipping")
            if prev.get("usable"):
                break
            continue
        # Build per-variant commands matching the requested CLI knobs.
        cfg = common.drawer_variant_config(base_cfg, variant)
        variant_yaml = out / "variants" / f"{variant}.yaml"
        train_cmd = [
            launcher, "-p", ENTRY, "--teacher-config", str(variant_yaml), "train",
            "--task", "drawer", "--num_envs", str(args.num_envs),
            "--max_iterations", str(args.max_iterations),
            "--epoch_iterations", str(common.DRAWER_EVAL_EVERY), "--seed", str(args.seed),
            "--experiment_name", EXPERIMENT_NAME, "--run_name", f"drawer_{variant}",
            "--out_dir", str(out / "train"),
        ]
        plan = {"train_command": train_cmd, "switches": cfg["recipe"]["switches"]}
        result = run_variant(args, variant, plan)
        common.write_json(result_path, result)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        if result.get("usable"):
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
