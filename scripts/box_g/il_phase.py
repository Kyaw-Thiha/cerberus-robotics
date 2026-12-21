#!/usr/bin/env python3
"""Box G IL phase helper: convert/check (G1), train/eval monitors (G2) and final evals (G5).

Runs inside the container via ``isaaclab.sh -p`` on the box; ``--dry-run`` prints the exact plan
without touching the simulator or files. ``sys.executable`` is the container Isaac Python.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common

J1_CONFIG = "policy/manipulation/algorithms/act/j1_vision.yaml"
J2_CONFIG = "policy/manipulation/algorithms/act/j2_privileged.yaml"
ACT_CONFIG = "policy/manipulation/algorithms/act/config.yaml"
CONVERT_SCRIPT = "scripts/convert_pick_place_vision.py"
CHECK_SCRIPT = "scripts/dataset_check.py"
EVAL_SCRIPT = "scripts/eval_pick_place_vision.py"
SEED_BASE = 1000
DATASET_REPO_IDS = {"vision": "pick_place_scripted_vision", "privileged": "pick_place_scripted_privileged"}


def _print_plan(title: str, commands: list[list[str]]) -> None:
    print(f"[il_phase dry-run] {title}")
    for argv in commands:
        print("  " + " ".join(str(a) for a in argv))


def _run(argv: list[str], log_path: Path | None = None) -> int:
    print("[il_phase] " + " ".join(str(a) for a in argv), flush=True)
    if log_path is None:
        return subprocess.run(argv, check=False).returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("\n[argv] " + " ".join(str(a) for a in argv) + "\n")
        fh.flush()
        offset = common.log_offset(log_path)
        rc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
    if rc == 0 and common.log_has_traceback_since(log_path, offset):
        print(f"[il_phase] traceback detected in {log_path} despite rc=0; treating as failure",
              file=sys.stderr, flush=True)
        return 1
    return rc


def dataset_root(data_dir: Path, obs_variant: str) -> Path:
    return Path(data_dir) / "lerobot" / DATASET_REPO_IDS[obs_variant]


def hdf5_path(data_dir: Path) -> Path:
    return Path(data_dir) / "demos" / "pick_place_scripted" / "pick_place_scripted.hdf5"


def build_g1_commands(data_dir: Path, work_dir: Path) -> list[list[str]]:
    hdf5 = hdf5_path(data_dir)
    commands = []
    for variant in ("vision", "privileged"):
        repo_id = DATASET_REPO_IDS[variant]
        commands.append([
            sys.executable, CONVERT_SCRIPT,
            "--hdf5", str(hdf5),
            "--out-dir", str(Path(data_dir) / "lerobot"),
            "--repo-id", repo_id,
            "--obs-variant", variant,
            "--fps", "20",
            "--subset-counts", "25,50,100,200",
            "--report", str(work_dir / f"conversion_report_{variant}.json"),
        ])
        commands.append([
            sys.executable, CHECK_SCRIPT,
            "--lerobot", str(dataset_root(data_dir, variant)),
            "--obs-variant", variant,
            "--contact-sheet", str(work_dir / f"contact_sheet_{variant}.png"),
            "--variation-json", str(work_dir / f"variation_{variant}.json"),
        ])
    return commands


def _act_train_flags(path: str, *, steps: int, save_freq: int) -> tuple[dict[str, Any], list[str]]:
    from policy.manipulation.algorithms.base import load_package_config
    from policy.manipulation.algorithms.training_configs import load_training_config

    cfg = load_training_config(path)
    base = load_package_config(_REPO_ROOT / ACT_CONFIG)
    flags = dict(base.get("flags", {}))
    flags.update({
        "steps": int(steps),
        "save_freq": int(save_freq),
        "policy.chunk_size": int(cfg["policy"]["chunk_size"]),
        "policy.n_action_steps": int(cfg["policy"]["n_action_steps"]),
        "dataset.episodes": "[" + ",".join(str(i) for i in cfg["dataset"]["episodes"]) + "]",
        "policy.push_to_hub": "false",
        "trackio.enable": "false",
        "policy.device": "cuda",
    })
    return cfg, _flags_to_argv(flags)


def _flags_to_argv(flags: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for key in sorted(flags):
        value = flags[key]
        if value is None:
            out.append(f"--{key}")
        elif isinstance(value, bool):
            out.append(f"--{key}={'true' if value else 'false'}")
        else:
            out.append(f"--{key}={value}")
    return out


def build_train_command(config_path: str, data_dir: Path, train_out: Path, *, steps: int, save_freq: int) -> list[str]:
    from policy.manipulation.algorithms.base import load_package_config

    cfg, flag_argv = _act_train_flags(config_path, steps=steps, save_freq=save_freq)
    obs_variant = str(cfg["obs_variant"])
    root = dataset_root(data_dir, obs_variant)
    base = load_package_config(_REPO_ROOT / ACT_CONFIG)
    argv = [sys.executable, "-m", str(base.get("module", "lerobot.scripts.lerobot_train"))]
    argv.extend([
        f"--dataset.root={root}",
        f"--output_dir={train_out}",
        f"--dataset.repo_id={base.get('dataset_repo_id', 'local/go2_arx5')}",
        f"--policy.type={base.get('policy_type', 'act')}",
    ])
    argv.extend(flag_argv)
    return argv


def build_eval_command(
    *,
    dataset: Path,
    obs_variant: str,
    output_dir: Path,
    cell_id: str,
    episodes: int,
    policy: str,
    checkpoint: Path | None = None,
    algo: str = "act",
    n_demos: int = 100,
    steps: int = 0,
    train_log: Path | None = None,
) -> list[str]:
    # Kit-launching eval: wrap in the host kit_retry wrapper (startup SIGSEGV retries).
    argv = [
        "bash", str(_REPO_ROOT / "scripts/host/kit_retry.sh"), "--",
        sys.executable, EVAL_SCRIPT,
        "--dataset", str(dataset),
        "--policy", policy,
        "--obs-variant", obs_variant,
        "--episodes", str(int(episodes)),
        "--seed-base", str(SEED_BASE),
        "--parallel-envs", "8",
        "--max-episode-steps", "600",
        "--output-dir", str(output_dir),
        "--cell-id", cell_id,
        "--algo", algo,
        "--data-source", "scripted",
        "--n-demos", str(int(n_demos)),
        "--steps", str(int(steps)),
    ]
    if checkpoint is not None:
        argv.extend(["--checkpoint", str(checkpoint)])
    if train_log is not None and train_log.is_file():
        argv.extend(["--train-log", str(train_log)])
    return argv


def _write_plan(work_dir: Path, name: str, plan: Mapping[str, Any]) -> Path:
    return common.write_json(Path(work_dir) / name, plan)


# --- G1 -----------------------------------------------------------------------------------------
def cmd_g1(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    work_dir = Path(args.work_dir)
    commands = build_g1_commands(data_dir, work_dir)
    if args.dry_run:
        _print_plan("G1 convert vision+privileged and dataset_check", commands)
        return 0
    if not hdf5_path(data_dir).is_file():
        print(f"[il_phase] HDF5 missing: {hdf5_path(data_dir)}", file=sys.stderr)
        return 2
    rc = 0
    for argv in commands:
        if not args.force:
            # Resumable: skip a convert whose report already says done and a check whose JSON exists.
            if CONVERT_SCRIPT in argv:
                report = argv[argv.index("--report") + 1] if "--report" in argv else ""
                if report and Path(report).is_file():
                    try:
                        if json.loads(Path(report).read_text(encoding="utf-8")).get("status") == "done":
                            print(f"[il_phase] G1 skip convert (done): {report}")
                            continue
                    except ValueError:
                        pass
            elif CHECK_SCRIPT in argv:
                vpath = argv[argv.index("--variation-json") + 1] if "--variation-json" in argv else ""
                if vpath and Path(vpath).is_file():
                    print(f"[il_phase] G1 skip dataset_check (exists): {vpath}")
                    continue
        step_rc = _run(argv, work_dir / "logs" / "g1.log")
        if step_rc != 0:
            print(f"[il_phase] G1 command failed rc={step_rc}: {argv[1]}", file=sys.stderr)
            rc = step_rc
            break
    _write_plan(work_dir, "g1_result.json", {"phase": "G1", "rc": rc, "commands": commands})
    return rc


# --- G2 -----------------------------------------------------------------------------------------
def _parse_log_metrics(log_path: Path, steps: int, wall_s: float) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    sps = common.parse_steps_per_sec(text, fallback_steps=steps, fallback_seconds=wall_s if wall_s > 0 else 1.0)
    return {"steps": int(steps), "wall_clock_s": float(wall_s), "steps_per_second": float(sps)}


def _step_from_checkpoint_name(path: Path) -> int | None:
    import re

    for part in path.parts:
        m = re.search(r"(\d{4,})", part)
        if m:
            return int(m.group(1))
    return None


def cmd_smoke(args: argparse.Namespace) -> int:
    data_dir, work_dir = Path(args.data_dir), Path(args.work_dir)
    train_out = work_dir / "train" / "smoke_j1"
    steps = int(args.steps)
    save_freq = int(args.save_freq or steps)
    argv = build_train_command(J1_CONFIG, data_dir, train_out, steps=steps, save_freq=save_freq)
    if args.dry_run:
        _print_plan(f"G2 200-step training smoke ({steps})", [argv])
        return 0
    smoke_json = work_dir / "smoke.json"
    if smoke_json.is_file() and not args.force:
        try:
            prior = json.loads(smoke_json.read_text(encoding="utf-8"))
            if int(prior.get("rc", 1)) == 0 and float(prior.get("steps_per_second", 0)) > 0:
                print(f"[il_phase] smoke already done: {smoke_json}")
                return 0
        except ValueError:
            pass
    log_path = work_dir / "logs" / "smoke_train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    rc = _run(argv, log_path)
    wall = time.monotonic() - t0
    metrics = _parse_log_metrics(log_path, steps, wall)
    metrics.update({"rc": rc, "train_out": str(train_out), "log": str(log_path)})
    _write_plan(work_dir, "smoke.json", metrics)
    print(f"[il_phase] smoke rc={rc} steps/s={metrics['steps_per_second']:.2f} wall={wall:.1f}s", flush=True)
    if rc == 0 and common.find_pretrained_model_dir(train_out) is None:
        print("[il_phase] smoke produced no pretrained_model checkpoint", file=sys.stderr)
        return 1
    return rc


def cmd_plan_steps(args: argparse.Namespace) -> int:
    sps = args.steps_per_second
    if sps is None:
        smoke = Path(args.smoke_json or Path(args.work_dir) / "smoke.json")
        if not smoke.is_file():
            print(f"[il_phase] smoke metrics missing: {smoke}", file=sys.stderr)
            return 2
        sps = float(json.loads(smoke.read_text(encoding="utf-8"))["steps_per_second"])
    decision = common.choose_train_steps(float(sps))
    if args.steps is not None:
        decision["steps"] = int(args.steps)
        decision["deviation"] = True
        decision["reason"] = f"CLI override --steps {args.steps} (sps={sps})"
        decision["projected_hours"] = common.projected_hours(int(args.steps), float(sps))
    decision["steps_per_second"] = float(sps)
    _write_plan(Path(args.work_dir), "step_decision.json", decision)
    print(json.dumps(decision, indent=2, sort_keys=True))
    return 0


def _resolve_online_evals(
    args: argparse.Namespace, config_path: str, train_out: Path, data_dir: Path, work_dir: Path, steps: int
) -> list[dict[str, Any]]:
    cfg = yaml.safe_load((_REPO_ROOT / config_path).read_text(encoding="utf-8")) or {}
    obs = str(cfg["obs_variant"])
    evals = []
    for threshold in common.ONLINE_EVAL_STEPS:
        if steps < threshold:
            continue
        marker = work_dir / "online_evals" / f"{cfg['name']}_{threshold}.json"
        model_dir = common.find_pretrained_model_dir(train_out)
        evals.append({
            "threshold": threshold,
            "marker": str(marker),
            "cell_id": f"{cfg['name']}__online_{threshold}__ep{common.ONLINE_EVAL_EPISODES}",
            "command": build_eval_command(
                dataset=dataset_root(data_dir, obs), obs_variant=obs,
                output_dir=work_dir / "online_evals" / f"{cfg['name']}_{threshold}",
                cell_id=f"{cfg['name']}__online_{threshold}",
                episodes=common.ONLINE_EVAL_EPISODES, policy="learned",
                checkpoint=model_dir or Path("CHECKPOINT_PLACEHOLDER"), algo="act", n_demos=int(cfg["n_demos"]), steps=steps,
                train_log=work_dir / "logs" / f"train_{cfg['name']}.log",
            ),
        })
    return evals


def cmd_train(args: argparse.Namespace) -> int:
    config_path = J1_CONFIG if args.variant == "j1" else J2_CONFIG
    cfg = yaml.safe_load((_REPO_ROOT / config_path).read_text(encoding="utf-8")) or {}
    data_dir, work_dir = Path(args.data_dir), Path(args.work_dir)
    train_out = work_dir / "train" / str(cfg["name"])
    steps = int(args.steps)
    save_freq = int(args.save_freq)
    argv = build_train_command(config_path, data_dir, train_out, steps=steps, save_freq=save_freq)
    train_log = work_dir / "logs" / f"train_{cfg['name']}.log"
    online = _resolve_online_evals(args, config_path, train_out, data_dir, work_dir, steps)
    if args.dry_run:
        _print_plan(f"G2 train {cfg['name']} ({steps} steps, save_freq {save_freq})", [argv])
        for item in online:
            print(f"[il_phase dry-run] online eval at {item['threshold']} steps:")
            print("  " + " ".join(str(a) for a in item["command"]))
        return 0
    done_marker = work_dir / "train_done" / f"{cfg['name']}.json"
    if done_marker.is_file() and not args.force:
        print(f"[il_phase] {cfg['name']} already marked done: {done_marker}")
    else:
        train_out.parent.mkdir(parents=True, exist_ok=True)
        train_log.parent.mkdir(parents=True, exist_ok=True)
        existing_ckpt = common.find_pretrained_model_dir(train_out) is not None
        run_argv = list(argv)
        if existing_ckpt and args.resume:
            run_argv.append("--resume=true")
        pending = {int(item["threshold"]): item for item in online}
        evaluated: set[int] = set()
        t0 = time.monotonic()
        with open(train_log, "a", encoding="utf-8") as fh:
            fh.write("\n[argv] " + " ".join(str(a) for a in run_argv) + "\n")
            fh.flush()
            train_offset = common.log_offset(train_log)
            proc = subprocess.Popen(run_argv, stdout=fh, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                for threshold, item in pending.items():
                    if threshold in evaluated:
                        continue
                    model_dir = common.find_pretrained_model_dir(train_out)
                    if model_dir is None:
                        continue
                    step = _step_from_checkpoint_name(model_dir)
                    if step is None or step < threshold:
                        continue
                    if Path(item["marker"]).is_file() and not args.force:
                        evaluated.add(threshold)
                        continue
                    cmd = list(item["command"])
                    if model_dir is not None:
                        cmd[cmd.index("--checkpoint") + 1] = str(model_dir)
                    print(f"[il_phase] online eval at checkpoint step {step} (threshold {threshold})", flush=True)
                    rc_eval = _run(cmd, work_dir / "logs" / f"eval_online_{threshold}.log")
                    if rc_eval == 0:
                        _write_plan(work_dir, f"online_evals/{cfg['name']}_{threshold}.json",
                                    {"threshold": threshold, "checkpoint": str(model_dir), "rc": 0})
                        evaluated.add(threshold)
                time.sleep(5.0)
            rc = int(proc.returncode or 0)
        if rc == 0 and common.log_has_traceback_since(train_log, train_offset):
            print(f"[il_phase] traceback detected in {train_log} despite rc=0; treating as failure",
                  file=sys.stderr, flush=True)
            rc = 1
        wall = time.monotonic() - t0
        if rc == 0:
            _write_plan(work_dir, f"train_done/{cfg['name']}.json",
                        {"rc": 0, "steps": steps, "wall_clock_s": wall, "train_out": str(train_out),
                         "log": str(train_log)})
        else:
            print(f"[il_phase] training {cfg['name']} failed rc={rc}", file=sys.stderr)
            return rc
        # Any eval skipped because training finished fast still runs now if its checkpoint exists.
        for threshold, item in pending.items():
            if threshold in evaluated:
                continue
            model_dir = common.find_pretrained_model_dir(train_out)
            if model_dir is None:
                continue
            step = _step_from_checkpoint_name(model_dir) or 0
            if step < threshold:
                continue
            cmd = list(item["command"])
            cmd[cmd.index("--checkpoint") + 1] = str(model_dir)
            rc_eval = _run(cmd, work_dir / "logs" / f"eval_online_{threshold}.log")
            if rc_eval == 0:
                _write_plan(work_dir, f"online_evals/{cfg['name']}_{threshold}.json",
                            {"threshold": threshold, "checkpoint": str(model_dir), "rc": 0})
    # Record missing online evals as skipped (visible, never fabricated).
    for item in online:
        if not Path(item["marker"]).is_file():
            _write_plan(work_dir, f"online_evals/{cfg['name']}_{item['threshold']}_skipped.json",
                        {"threshold": item["threshold"], "reason": "checkpoint_not_saved_or_eval_failed"})
    return 0


# --- G5 -----------------------------------------------------------------------------------------
def cmd_g5(args: argparse.Namespace) -> int:
    data_dir, work_dir = Path(args.data_dir), Path(args.work_dir)
    steps = int(args.steps)
    jobs: list[list[str]] = []
    # Scripted-expert baseline first (shared seed list), on the vision dataset contract.
    jobs.append(build_eval_command(
        dataset=dataset_root(data_dir, "vision"), obs_variant="vision",
        output_dir=work_dir / "evals" / "scripted_expert",
        cell_id="scripted_expert__vision__n100__ep50",
        episodes=common.FINAL_EVAL_EPISODES, policy="scripted_expert", algo="scripted_expert",
        n_demos=100, steps=steps,
    ))
    for variant, config_path in (("vision", J1_CONFIG), ("privileged", J2_CONFIG)):
        cfg = yaml.safe_load((_REPO_ROOT / config_path).read_text(encoding="utf-8")) or {}
        train_out = work_dir / "train" / str(cfg["name"])
        model_dir = common.find_pretrained_model_dir(train_out)
        jobs.append(build_eval_command(
            dataset=dataset_root(data_dir, variant), obs_variant=variant,
            output_dir=work_dir / "evals" / str(cfg["name"]),
            cell_id=f"{cfg['name']}__final_ep50",
            episodes=common.FINAL_EVAL_EPISODES, policy="learned",
            checkpoint=model_dir or (train_out / "MISSING_CHECKPOINT"),
            algo="act", n_demos=int(cfg["n_demos"]), steps=steps,
            train_log=work_dir / "logs" / f"train_{cfg['name']}.log",
        ))
    if args.dry_run:
        _print_plan("G5 scripted_expert baseline (50 ep) then J1/J2 final evals (50 ep)", jobs)
        return 0
    for i, argv in enumerate(jobs):
        marker = work_dir / "evals" / f"G5_{i}_done.json"
        if marker.is_file() and not args.force:
            print(f"[il_phase] G5 eval {i} already done: {marker}")
            continue
        rc = _run(argv, work_dir / "logs" / f"g5_eval_{i}.log")
        _write_plan(work_dir, f"evals/G5_{i}.json", {"index": i, "rc": rc, "argv": argv})
        if rc != 0:
            return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Box G IL phase helper")
    p.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    g1 = sub.add_parser("g1")
    g1.add_argument("--data-dir", required=True)
    g1.add_argument("--work-dir", required=True)
    g1.add_argument("--force", action="store_true")
    g1.set_defaults(func=cmd_g1)
    sm = sub.add_parser("smoke")
    sm.add_argument("--data-dir", required=True)
    sm.add_argument("--work-dir", required=True)
    sm.add_argument("--steps", type=int, default=common.SMOKE_TRAIN_STEPS)
    sm.add_argument("--save-freq", type=int, default=None)
    sm.add_argument("--force", action="store_true")
    sm.set_defaults(func=cmd_smoke)
    ps = sub.add_parser("plan-steps")
    ps.add_argument("--work-dir", required=True)
    ps.add_argument("--smoke-json", default=None)
    ps.add_argument("--steps-per-second", type=float, default=None)
    ps.add_argument("--steps", type=int, default=None)
    ps.set_defaults(func=cmd_plan_steps)
    tr = sub.add_parser("train")
    tr.add_argument("--variant", choices=("j1", "j2"), required=True)
    tr.add_argument("--data-dir", required=True)
    tr.add_argument("--work-dir", required=True)
    tr.add_argument("--steps", type=int, required=True)
    tr.add_argument("--save-freq", type=int, default=10000)
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--force", action="store_true")
    tr.set_defaults(func=cmd_train)
    g5 = sub.add_parser("g5")
    g5.add_argument("--data-dir", required=True)
    g5.add_argument("--work-dir", required=True)
    g5.add_argument("--steps", type=int, default=0)
    g5.add_argument("--force", action="store_true")
    g5.set_defaults(func=cmd_g5)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in argv or "--dry_run" in argv
    argv = [a for a in argv if a not in ("--dry-run", "--dry_run")]
    args = build_parser().parse_args(argv)
    args.dry_run = dry
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
