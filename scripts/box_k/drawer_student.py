#!/usr/bin/env python3
"""Plan, result-row mapping and dry-run support for train_drawer_student.sh."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ACT_CONFIG = "policy/manipulation/algorithms/act/config.yaml"
ACT_DRAWER_CONFIG = "policy/manipulation/algorithms/act/drawer_vision.yaml"
DP_CONFIG = "policy/manipulation/algorithms/diffusion_policy/config.yaml"
DP_VISION_CONFIG = "policy/manipulation/algorithms/diffusion_policy/dp_vision.yaml"
STEPS = 100000
SAVE_FREQ = 10000
REPO_CONT = "/workspace/cerberus"
DATA_CONT = "/workspace/cerberus-data"
PYDEPS = f"{DATA_CONT}/pydeps"
PYTHONPATH = f"{REPO_CONT}:{REPO_CONT}/third_party/jeplo/training/lejepa:{PYDEPS}"
ISAACLAB_SH = "/workspace/isaaclab/isaaclab.sh"


def _load_yaml(rel: str) -> dict[str, Any]:
    with (_REPO_ROOT / rel).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return dict(data)


def _to_container(path: str, repo_root: str, host_data: str) -> str:
    p = str(path)
    r = str(Path(repo_root))
    h = str(Path(host_data))
    for base, cont in ((h, DATA_CONT), (r, REPO_CONT)):
        if p == base:
            return cont
        if p.startswith(base.rstrip("/") + "/"):
            return cont + p[len(base):]
    return p


def _to_host(path: str, repo_root: str, host_data: str) -> str:
    p = str(path)
    r = str(Path(repo_root))
    h = str(Path(host_data))
    for base, host in ((DATA_CONT, h), (REPO_CONT, r)):
        if p == base:
            return host
        if p.startswith(base.rstrip("/") + "/"):
            return host + p[len(base):]
    return p


def _episodes_list(n: int) -> str:
    return "[" + ",".join(str(i) for i in range(int(n))) + "]"


def _act_flags(rollouts: int) -> list[str]:
    base = _load_yaml(ACT_CONFIG)
    cfg = _load_yaml(ACT_DRAWER_CONFIG)
    flags = dict(base.get("flags", {}))
    flags.update({
        "steps": STEPS,
        "save_freq": SAVE_FREQ,
        "policy.chunk_size": int(cfg["policy"]["chunk_size"]),
        "policy.n_action_steps": int(cfg["policy"]["n_action_steps"]),
        "dataset.episodes": _episodes_list(rollouts),
        "policy.push_to_hub": "false",
        "trackio.enable": "false",
        "policy.device": "cuda",
    })
    out: list[str] = []
    for key in sorted(flags):
        value = flags[key]
        if isinstance(value, bool):
            out.append(f"--{key}={'true' if value else 'false'}")
        else:
            out.append(f"--{key}={value}")
    return out


def _dp_flags(rollouts: int) -> list[str]:
    # LeRobot 0.7.1 DP defaults stay unset; only validated horizon action count + run flags are passed.
    cfg = _load_yaml(DP_VISION_CONFIG)
    base = _load_yaml(DP_CONFIG)
    flags: dict[str, Any] = {
        "batch_size": 8,
        "dataset.episodes": _episodes_list(rollouts),
        "dataset.video_backend": "pyav",
        "log_freq": 200,
        "num_workers": 4,
        "policy.device": "cuda",
        "policy.n_action_steps": int(cfg["policy"]["n_action_steps"]),
        "policy.push_to_hub": "false",
        "save_checkpoint": True,
        "save_freq": SAVE_FREQ,
        "steps": STEPS,
        "trackio.enable": "false",
    }
    # Base config supplies only the common LeRobot run flags; policy defaults remain LeRobot's.
    for key in ("batch_size", "dataset.video_backend", "log_freq", "num_workers", "save_checkpoint"):
        if key in base.get("flags", {}):
            flags[key] = base["flags"][key]
    flags["steps"] = STEPS
    flags["save_freq"] = SAVE_FREQ
    out: list[str] = []
    for key in sorted(flags):
        value = flags[key]
        if isinstance(value, bool):
            out.append(f"--{key}={'true' if value else 'false'}")
        else:
            out.append(f"--{key}={value}")
    return out


def build_train_command(
    *,
    variant: str,
    rollouts: int,
    dataset: str,
    output_dir: str,
) -> list[str]:
    if variant == "act":
        policy_type = "act"
        flags = _act_flags(rollouts)
    elif variant == "dp":
        policy_type = "diffusion"
        flags = _dp_flags(rollouts)
    else:
        raise ValueError(f"variant must be act or dp, got {variant!r}")
    base_repo = str(_load_yaml(ACT_CONFIG).get("dataset_repo_id", "local/go2_arx5"))
    if variant == "dp":
        base_repo = str(_load_yaml(DP_CONFIG).get("dataset_repo_id", "local/go2_arx5"))
    return [
        f"--dataset.root={dataset}",
        f"--output_dir={output_dir}",
        f"--dataset.repo_id={base_repo}",
        f"--policy.type={policy_type}",
        *flags,
    ]


def _env_prefix(include_jepa: bool) -> str:
    env = {
        "TERM": "xterm",
        "HEADLESS": "1",
        "PYTHONPATH": PYTHONPATH,
        "ISAACLAB_PATH": "/workspace/isaaclab",
        "CERBERUS_STARTUP_WINDOW_S": "1500",
    }
    if include_jepa:
        env["MDL_SYSTEM_PATH"] = "/workspace/cerberus-data/scenes/grscenes/home/Materials"
    return "cd /workspace/cerberus && export " + " ".join(
        f"{key}={shlex.quote(value)}" for key, value in env.items()
    )


def _inner_train(argv: list[str]) -> str:
    return f"{_env_prefix(False)} && exec {ISAACLAB_SH} -p -m lerobot.scripts.lerobot_train " + " ".join(
        shlex.quote(a) for a in argv
    )


def build_eval_command(
    *,
    variant: str,
    rollouts: int,
    dataset: str,
    checkpoint: str,
    work_dir_container: str,
    run_name: str,
    base_mode: str,
    episodes: int,
    seed_base: int,
    parallel_envs: int,
    max_episode_steps: int,
    device: str,
    commit: str,
    leg_models: str,
) -> tuple[str, str, str, str]:
    algo = "act" if variant == "act" else "diffusion_policy"
    suffix = "pinned" if base_mode == "pinned" else "free"
    cell_id = f"{run_name}_{suffix}_ep{episodes}"
    eval_root = f"{work_dir_container}/eval/{run_name}"
    train_log = f"{work_dir_container}/logs/train.log"
    argv = [
        "/workspace/isaaclab/isaaclab.sh", "-p", "scripts/eval_drawer_il.py",
        "--dataset", dataset,
        "--policy", "learned",
        "--checkpoint", checkpoint,
        "--episodes", str(episodes),
        "--seed-base", str(seed_base),
        "--parallel-envs", str(parallel_envs),
        "--max-episode-steps", str(max_episode_steps),
        "--output-dir", eval_root,
        "--cell-id", cell_id,
        "--algo", algo,
        "--data-source", "rl_teacher",
        "--n-demos", str(rollouts),
        "--steps", str(STEPS),
        "--base_mode", base_mode,
        "--device", device,
        "--headless",
        "--enable_cameras",
        "--train-log", train_log,
        "--commit", commit,
    ]
    if base_mode == "free":
        argv = [
            *argv[: argv.index("--headless")],
            "--leg_models", leg_models,
            *argv[argv.index("--headless"):],
        ]
    inner = (
        f"{_env_prefix(True)} && export JEPLO_V2_MODELS={shlex.quote(leg_models)} && "
        "unset CERBERUS_LEGACY_BRIDGE && exec bash scripts/host/kit_retry.sh -- "
        + " ".join(shlex.quote(a) for a in argv)
    )
    return cell_id, eval_root, inner, train_log


def build_plan(
    *,
    variant: str,
    rollouts: int,
    dataset: str,
    output_dir: str,
    work_dir: str,
    leg_models: str,
    host_data: str,
    repo_root: str,
    episodes: int,
    seed_base: int,
    parallel_envs: int,
    max_episode_steps: int,
    device: str,
    commit: str,
    r2_prefix: str,
) -> dict[str, Any]:
    if variant not in ("act", "dp"):
        raise ValueError(f"variant must be act or dp, got {variant!r}")
    if rollouts < 1:
        raise ValueError(f"rollouts must be >= 1, got {rollouts}")
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")
    if seed_base < 0:
        raise ValueError(f"seed_base must be >= 0, got {seed_base}")
    if parallel_envs < 1:
        raise ValueError(f"parallel_envs must be >= 1, got {parallel_envs}")
    if max_episode_steps < 2:
        raise ValueError(f"max_episode_steps must be >= 2, got {max_episode_steps}")

    def _anchor(p: str) -> str:
        return p if os.path.isabs(p) else str(Path(repo_root) / p)

    run_base = f"drawer_{variant}_t300"
    run_name = run_base if rollouts == 200 else f"{run_base}_r{rollouts}"
    dataset_c = _to_container(_anchor(dataset), repo_root, host_data)
    output_c = _to_container(_anchor(output_dir), repo_root, host_data)
    work_h = _to_host(_anchor(work_dir), repo_root, host_data)
    work_c = _to_container(work_h, repo_root, host_data)
    leg_c = _to_container(_anchor(leg_models), repo_root, host_data)
    output_h = _to_host(output_c, repo_root, host_data)
    dataset_h = _to_host(dataset_c, repo_root, host_data)
    leg_h = _to_host(leg_c, repo_root, host_data)
    checkpoint_c = f"{output_c}/checkpoints/{STEPS:06d}/pretrained_model"
    checkpoint_h = _to_host(checkpoint_c, repo_root, host_data)
    train_argv = build_train_command(
        variant=variant, rollouts=rollouts, dataset=dataset_c, output_dir=output_c
    )
    train_inner = _inner_train(train_argv)
    eval_cmds: dict[str, str] = {}
    cell_ids: dict[str, str] = {}
    eval_roots: dict[str, str] = {}
    eval_roots_host: dict[str, str] = {}
    eval_logs: dict[str, str] = {}
    for base_mode in ("pinned", "free"):
        cell_id, eval_root, inner, _train_log = build_eval_command(
            variant=variant,
            rollouts=rollouts,
            dataset=dataset_c,
            checkpoint=checkpoint_c,
            work_dir_container=work_c,
            run_name=run_name,
            base_mode=base_mode,
            episodes=episodes,
            seed_base=seed_base,
            parallel_envs=parallel_envs,
            max_episode_steps=max_episode_steps,
            device=device,
            commit=commit,
            leg_models=leg_c,
        )
        cell_ids[base_mode] = cell_id
        eval_roots[base_mode] = eval_root
        eval_roots_host[base_mode] = _to_host(eval_root, repo_root, host_data)
        eval_logs[base_mode] = f"{work_h}/logs/eval_{base_mode}.log"
        eval_cmds[base_mode] = inner
    remote_root = f"{r2_prefix.rstrip('/')}/{run_name}"
    uploads = [
        {
            "name": "checkpoints",
            "local_host": output_h,
            "remote": f"{remote_root}/checkpoints",
            "command": ["python3", "scripts/box_a/r2_transfer.py", "upload", output_h,
                        f"{remote_root}/checkpoints", "--check"],
        },
        {
            "name": "results",
            "local_host": work_h,
            "remote": f"{remote_root}/results",
            "command": ["python3", "scripts/box_a/r2_transfer.py", "upload", work_h,
                        f"{remote_root}/results", "--check"],
        },
    ]
    return {
        "variant": variant,
        "rollouts": rollouts,
        "steps": STEPS,
        "episodes": episodes,
        "seed_base": seed_base,
        "parallel_envs": parallel_envs,
        "max_episode_steps": max_episode_steps,
        "run_name": run_name,
        "cell_ids": cell_ids,
        "dataset_container": dataset_c,
        "dataset_host": dataset_h,
        "output_container": output_c,
        "output_host": output_h,
        "leg_models_container": leg_c,
        "leg_models_host": leg_h,
        "commit": commit,
        "work_dir_host": work_h,
        "work_dir_container": work_c,
        "eval_root_container": eval_roots,
        "eval_root_host": eval_roots_host,
        "train_log_host": f"{work_h}/logs/train.log",
        "eval_logs_host": eval_logs,
        "checkpoint_container": checkpoint_c,
        "checkpoint_host": checkpoint_h,
        "results_csv_host": f"{work_h}/results.csv",
        "train_command_container": train_inner,
        "eval_commands_container": eval_cmds,
        "uploads": uploads,
        "events": [
            {"step": "train", "log": f"{work_h}/logs/train.log"},
            {"step": "upload_checkpoints", "remote": f"{remote_root}/checkpoints"},
            {"step": "eval_pinned", "log": eval_logs["pinned"], "cell_id": cell_ids["pinned"]},
            {"step": "append_pinned_row", "cell_id": cell_ids["pinned"]},
            {"step": "eval_free", "log": eval_logs["free"], "cell_id": cell_ids["free"]},
            {"step": "append_free_row", "cell_id": cell_ids["free"]},
            {"step": "upload_results", "remote": f"{remote_root}/results"},
        ],
        "kit_rule": "single Kit process at a time: eval_pinned then eval_free, never concurrent",
    }


def print_dry_run(plan: Mapping[str, Any]) -> None:
    print(f"[drawer_student dry-run] variant={plan['variant']} rollouts={plan['rollouts']} "
          f"steps={plan['steps']} run={plan['run_name']}")
    print(f"  dataset   {plan['dataset_container']} (host {plan['dataset_host']})")
    print(f"  output    {plan['output_container']} (host {plan['output_host']})")
    print(f"  checkpoint {plan['checkpoint_container']} (last, never best)")
    print(f"  leg_models {plan['leg_models_container']}")
    print(f"  work_dir  {plan['work_dir_host']} (container {plan['work_dir_container']})")
    print(f"  cells     {plan['cell_ids']['pinned']} ; {plan['cell_ids']['free']}")
    print("  order: train -> upload checkpoints -> eval pinned -> append pinned row -> "
          "eval free -> append free row -> upload results (one Kit process at a time)")
    print(f'[cmd] container[train] timeout=43200s: bash scripts/host/vm_container.sh "{plan["train_command_container"]}"')
    for base_mode in ("pinned", "free"):
        print(f'[cmd] container[eval_{base_mode}] timeout=7200s: bash scripts/host/vm_container.sh '
              f'"{plan["eval_commands_container"][base_mode]}"')
        cell_id = plan["cell_ids"][base_mode]
        csv_path = plan["results_csv_host"]
        args = [
            "python3", "scripts/box_k/drawer_student.py", "append-row",
            "--eval-root-host", plan["eval_root_host"][base_mode],
            "--cell-id", cell_id,
            "--results-csv", csv_path,
            "--variant", plan["variant"],
            "--rollouts", str(plan["rollouts"]),
            "--steps", str(plan["steps"]),
            "--base-mode", base_mode,
            "--commit", str(plan.get("commit", "unknown")),
        ]
        print(f"[cmd] host[append_{base_mode}]: " + " ".join(shlex.quote(a) for a in args))
    for item in plan["uploads"]:
        cmd = item["command"]
        print(f"[cmd] host[upload_{item['name']}]: " + " ".join(shlex.quote(str(a)) for a in cmd))


def append_eval_row(
    *,
    eval_root_host: str | Path,
    cell_id: str,
    results_csv: str | Path,
    variant: str,
    rollouts: int,
    steps: int,
    base_mode: str,
    commit: str,
) -> dict[str, Any]:
    from scripts.box_k import results_csv as schema

    info_path = Path(eval_root_host) / cell_id / "summary.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"eval summary not found: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("cell_id") not in (None, cell_id):
        raise ValueError(f"summary cell_id={info.get('cell_id')!r} != requested {cell_id!r}")
    old = info.get("row") or {}
    actual_base = str(info.get("base_mode", base_mode))
    if actual_base != base_mode:
        raise ValueError(f"summary base_mode={actual_base!r} != requested {base_mode!r}")
    algo = "act" if variant == "act" else "diffusion_policy"
    values = {
        "cell_id": cell_id,
        "skill": "articulated_open",
        "algo": algo,
        "obs_variant": old.get("obs_variant", "vision"),
        "data_source": old.get("data_source", "rl_teacher"),
        "n_demos": int(old.get("n_demos", rollouts)),
        "steps": int(old.get("steps", steps)),
        "seed": int(old.get("seed", 0)),
        "base_mode": actual_base,
        "interface": "joint",
        "leg_policy": "v2_onnx" if actual_base == "free" else "none",
        "n_eval": int(old.get("n_eval", info.get("n_eval", 0))),
        "successes": int(old.get("successes", 0)),
        "expert_successes": old.get("expert_successes", ""),
        "env_id": old.get("env_id", ""),
        "scene": old.get("scene", ""),
        "dataset_id": old.get("dataset_id", ""),
        "predicate_version": old.get("predicate_version", ""),
        "commit": str(old.get("commit") or commit),
        "pretrained_backbone_loaded": old.get("pretrained_backbone_loaded", ""),
        "deviations": old.get("deviations", ""),
    }
    return schema.append_row(results_csv, values)


def _make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--variant", choices=("act", "dp"), required=True)
    pl.add_argument("--rollouts", type=int, required=True)
    pl.add_argument("--dataset", required=True)
    pl.add_argument("--output-dir", required=True)
    pl.add_argument("--work-dir", required=True)
    pl.add_argument("--leg-models", required=True)
    pl.add_argument("--host-data", required=True)
    pl.add_argument("--repo-root", required=True)
    pl.add_argument("--episodes", type=int, required=True)
    pl.add_argument("--seed-base", type=int, required=True)
    pl.add_argument("--parallel-envs", type=int, required=True)
    pl.add_argument("--max-episode-steps", type=int, required=True)
    pl.add_argument("--device", required=True)
    pl.add_argument("--commit", required=True)
    pl.add_argument("--r2-prefix", required=True)
    pl.add_argument("--dry-run", action="store_true")
    ar = sub.add_parser("append-row")
    ar.add_argument("--eval-root-host", required=True)
    ar.add_argument("--cell-id", required=True)
    ar.add_argument("--results-csv", required=True)
    ar.add_argument("--variant", choices=("act", "dp"), required=True)
    ar.add_argument("--rollouts", type=int, required=True)
    ar.add_argument("--steps", type=int, required=True)
    ar.add_argument("--base-mode", choices=("pinned", "free"), required=True)
    ar.add_argument("--commit", default="unknown")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _make_parser().parse_args(argv)
    if args.cmd == "plan":
        try:
            plan = build_plan(
                variant=args.variant, rollouts=args.rollouts, dataset=args.dataset,
                output_dir=args.output_dir, work_dir=args.work_dir, leg_models=args.leg_models,
                host_data=args.host_data, repo_root=args.repo_root, episodes=args.episodes,
                seed_base=args.seed_base, parallel_envs=args.parallel_envs,
                max_episode_steps=args.max_episode_steps, device=args.device, commit=args.commit,
                r2_prefix=args.r2_prefix,
            )
        except ValueError as exc:
            print(f"drawer_student: {exc}", file=sys.stderr)
            return 2
        if args.dry_run:
            print_dry_run(plan)
        else:
            print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if args.cmd == "append-row":
        row = append_eval_row(
            eval_root_host=args.eval_root_host, cell_id=args.cell_id,
            results_csv=args.results_csv, variant=args.variant, rollouts=args.rollouts,
            steps=args.steps, base_mode=args.base_mode, commit=args.commit,
        )
        print(json.dumps(row, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
