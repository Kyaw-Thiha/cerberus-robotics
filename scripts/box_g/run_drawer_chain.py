#!/usr/bin/env python3
"""G4 drawer teacher chain driver: L0..L3 lab-recipe variants, eval every 50 iterations, stop at usable.

L0 is recipe lab (all switches off); L1 = L0 + staged_reset_buffer; L2 = L1 +
start_open_curriculum (training starts 0.10 m open, eval still closed start); L3 = L2 + hook
(push_or_hook) and zero handle friction, opt-in via --enable_l3 and only when --l3_evidence
(P1/audit JSON) says the gripper cannot hold the handle. Usable = deterministic eval_teacher
success_rate_33 >= 0.50; then 500 teacher rollouts are recorded. Each variant gets a ~45 min
wall-clock box. Resumable per variant via variant_result.json. ``--dry-run`` prints the full
command plan on CPU. Simulator path UNTESTED IN SIMULATOR.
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


def l3_decision(args: argparse.Namespace) -> tuple[bool, str]:
    """Gate L3 behind the opt-in flag and positive P1/audit evidence that the gripper cannot hold."""
    if not args.enable_l3:
        return False, "L3 skipped: opt-in flag --enable_l3 not set (default skipped)"
    if not args.l3_evidence:
        return False, "L3 skipped: --l3_evidence P1/audit JSON required"
    path = Path(args.l3_evidence)
    if not path.is_file():
        return False, f"L3 skipped: evidence file missing {path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return False, f"L3 skipped: evidence JSON invalid ({exc})"
    if not common.l3_gripper_unholdable_from_evidence(payload):
        return False, f"L3 skipped: P1/audit evidence does not say gripper cannot hold handle ({path})"
    return True, f"L3 enabled: P1/audit evidence says gripper cannot hold handle ({path})"


def resolve_variants(args: argparse.Namespace) -> tuple[list[str], str]:
    """Return enabled variant order; L3 included only when opted in and evidence allows it."""
    allowed, why = l3_decision(args)
    requested = list(args.variants) if args.variants is not None else list(common.DRAWER_VARIANT_ORDER)
    unknown = [v for v in requested if v not in common.DRAWER_VARIANTS]
    if unknown:
        raise ValueError(f"unknown variant(s) {unknown}; expected {list(common.DRAWER_VARIANT_ORDER)}")
    enabled = []
    for variant in requested:
        if variant == common.DRAWER_L3_VARIANT:
            if allowed:
                enabled.append(variant)
            continue
        enabled.append(variant)
    return enabled, why


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Dry-run command plan for the enabled variants (no filesystem writes)."""
    launcher = _launcher(args)
    out = Path(args.out_dir)
    variants, l3_status = resolve_variants(args)
    base_cfg = yaml.safe_load((_REPO_ROOT / TEACHER_YAML).read_text(encoding="utf-8")) or {}
    plan_list = []
    for variant in variants:
        cfg_train = common.drawer_variant_config(base_cfg, variant, eval_closed_start=False)
        cfg_eval = common.drawer_variant_config(base_cfg, variant, eval_closed_start=True)
        train_yaml = out / "variants" / f"{variant}.yaml"
        eval_yaml = out / "variants" / f"{variant}_eval_closed.yaml"
        train_cmd = [
            launcher, "-p", ENTRY, "--teacher-config", str(train_yaml), "train",
            "--task", "drawer", "--num_envs", str(args.num_envs),
            "--max_iterations", str(args.max_iterations),
            "--epoch_iterations", str(common.DRAWER_EVAL_EVERY), "--seed", str(args.seed),
            "--experiment_name", EXPERIMENT_NAME, "--run_name", f"drawer_{variant}",
            "--out_dir", str(out / "train"),
        ]
        if args.leg_models:
            train_cmd.extend(["--leg_models", str(args.leg_models)])
        eval_cmd = [
            launcher, "-p", ENTRY, "--teacher-config", str(eval_yaml), "eval",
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
            "--teacher_config", str(eval_yaml), "--headless",
        ]
        plan_list.append({
            "variant": variant,
            "switches_train": cfg_train["recipe"]["switches"],
            "switches_eval": cfg_eval["recipe"]["switches"],
            "zero_handle_friction": common.zero_handle_friction_requested(cfg_train),
            "train_yaml": str(train_yaml),
            "eval_yaml": str(eval_yaml),
            "train_command": train_cmd,
            "eval_every_iterations": common.DRAWER_EVAL_EVERY,
            "eval_command_pattern": eval_cmd,
            "usable_threshold": common.DRAWER_USABLE_RATE,
            "rollout_command": rollout_cmd,
            "variant_minutes": float(args.variant_minutes),
        })
    return {
        "driver": "G4 drawer chain", "status": "DRY_RUN", "variants": plan_list,
        "l3_status": l3_status, "label": "UNTESTED IN SIMULATOR",
    }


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


def run_variant(args: argparse.Namespace, variant: str) -> dict[str, Any]:
    launcher = _launcher(args)
    out = Path(args.out_dir)
    base_cfg = yaml.safe_load((_REPO_ROOT / TEACHER_YAML).read_text(encoding="utf-8")) or {}
    train_yaml = out / "variants" / f"{variant}.yaml"
    eval_yaml = out / "variants" / f"{variant}_eval_closed.yaml"
    train_yaml.parent.mkdir(parents=True, exist_ok=True)
    train_yaml.write_text(
        yaml.safe_dump(common.drawer_variant_config(base_cfg, variant), sort_keys=False), encoding="utf-8"
    )
    eval_yaml.write_text(
        yaml.safe_dump(common.drawer_variant_config(base_cfg, variant, eval_closed_start=True),
                       sort_keys=False), encoding="utf-8"
    )
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    train_log = log_dir / f"train_{variant}.log"
    train_cmd = [
        launcher, "-p", ENTRY, "--teacher-config", str(train_yaml), "train",
        "--task", "drawer", "--num_envs", str(args.num_envs),
        "--max_iterations", str(args.max_iterations),
        "--epoch_iterations", str(common.DRAWER_EVAL_EVERY), "--seed", str(args.seed),
        "--experiment_name", EXPERIMENT_NAME, "--run_name", f"drawer_{variant}",
        "--out_dir", str(out / "train"),
    ]
    if args.leg_models:
        train_cmd.extend(["--leg_models", str(args.leg_models)])
    t_start = time.time()
    failed = False
    with open(train_log, "a", encoding="utf-8") as fh:
        fh.write("\n[argv] " + " ".join(train_cmd) + "\n")
        fh.flush()
        train_offset = common.log_offset(train_log)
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
                        launcher, "-p", ENTRY, "--teacher-config", str(eval_yaml), "eval",
                        "--checkpoint", str(ckpt), "--task", "drawer",
                        "--num_envs", str(args.eval_envs), "--steps", "600",
                        "--seed", str(args.seed), "--mode", "deterministic",
                        "--out_dir", str(eval_out), "--no_video", "--headless",
                    ]
                    while not _gpu_ok() and proc.poll() is None:
                        time.sleep(10.0)
                    eval_log = log_dir / f"eval_{variant}_{ckpt.name}.log"
                    with open(eval_log, "a", encoding="utf-8") as efh:
                        efh.write("\n[argv] " + " ".join(eval_cmd) + "\n")
                        efh.flush()
                        eval_offset = common.log_offset(eval_log)
                        eval_rc = subprocess.run(
                            eval_cmd, stdout=efh, stderr=subprocess.STDOUT, check=False
                        ).returncode
                    eval_traceback = common.log_has_traceback_since(eval_log, eval_offset)
                    eval_failed = bool(eval_rc != 0 or eval_traceback)
                    if eval_failed:
                        failed = True
                        print(f"[drawer_chain] {variant} eval failed rc={eval_rc} "
                              f"traceback={eval_traceback}: {eval_log}", file=sys.stderr, flush=True)
                    summary_path = eval_out / "eval_teacher.json"
                    payload: dict[str, Any] = {}
                    if summary_path.is_file():
                        try:
                            payload = json.loads(summary_path.read_text(encoding="utf-8"))
                        except ValueError:
                            payload = {}
                    usable = (not eval_failed) and common.drawer_usable(payload)
                    evals.append({
                        "checkpoint": str(ckpt), "eval_json": str(summary_path), "usable": usable,
                        "eval_rc": eval_rc, "traceback_detected": eval_traceback,
                    })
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
    train_traceback = common.log_has_traceback_since(train_log, train_offset)
    if returncode == 0 and train_traceback:
        failed = True
        print(f"[drawer_chain] {variant} train traceback detected despite rc=0: {train_log}",
              file=sys.stderr, flush=True)
    elif returncode not in (0, None) and not timed_out:
        failed = True
    result: dict[str, Any] = {
        "variant": variant,
        "failed": failed,
        "traceback_detected": bool(train_traceback),
        "minutes": (time.time() - t_start) / 60.0,
        "timed_out": timed_out,
        "train_returncode": returncode,
        "train_log": str(train_log),
        "train_yaml": str(train_yaml),
        "eval_yaml": str(eval_yaml),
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
            "--teacher_config", str(eval_yaml), "--headless",
        ]
        with open(rollout_log, "a", encoding="utf-8") as rfh:
            rfh.write("\n[argv] " + " ".join(rollout_cmd) + "\n")
            rfh.flush()
            rollout_offset = common.log_offset(rollout_log)
            rc_rollout = subprocess.run(
                rollout_cmd, stdout=rfh, stderr=subprocess.STDOUT, check=False
            ).returncode
        rollout_traceback = common.log_has_traceback_since(rollout_log, rollout_offset)
        if (rc_rollout == 0 and rollout_traceback) or rc_rollout != 0:
            result["failed"] = True
            print(f"[drawer_chain] {variant} rollouts failed rc={rc_rollout} "
                  f"traceback={rollout_traceback}: {rollout_log}", file=sys.stderr, flush=True)
        result.update({"rollouts_hdf5": str(rollout_out), "rollouts_rc": rc_rollout,
                       "rollouts_traceback_detected": bool(rollout_traceback),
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
    ap.add_argument("--enable_l3", action="store_true",
                    help="opt in to L3 (hook + zero handle friction); default skipped")
    ap.add_argument("--l3_evidence", default=None,
                    help="P1/audit JSON with gripper_cannot_hold_handle=true (or verdict cannot_hold)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    try:
        variants, l3_status = resolve_variants(args)
    except ValueError as exc:
        print(f"[drawer_chain] {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        plan = build_plan(args)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    print(f"[drawer_chain] variants={variants}; {l3_status}", flush=True)
    (out / "variants").mkdir(parents=True, exist_ok=True)
    any_failed = False
    for variant in variants:
        result_path = out / f"variant_result_{variant}.json"
        if result_path.is_file() and not args.force:
            prev = json.loads(result_path.read_text(encoding="utf-8"))
            print(f"[drawer_chain] {variant} already recorded (usable={prev.get('usable')}); skipping")
            if prev.get("usable"):
                break
            continue
        result = run_variant(args, variant)
        result["l3_status"] = l3_status
        if result.get("failed"):
            any_failed = True
        common.write_json(result_path, result)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        if result.get("usable"):
            break
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
