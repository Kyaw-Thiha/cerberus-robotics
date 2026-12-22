#!/usr/bin/env python3
"""Plan, noise selection, and result-row mapping for pick_place_dart_pipeline.sh."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

ACT_CONFIG = "policy/manipulation/algorithms/act/config.yaml"
J2_CONFIG = "policy/manipulation/algorithms/act/j2_privileged.yaml"
J1_CONFIG = "policy/manipulation/algorithms/act/j1_vision.yaml"
REPO_CONT = "/workspace/cerberus"
DATA_CONT = "/workspace/cerberus-data"
PYDEPS = f"{DATA_CONT}/pydeps"
PYTHONPATH = f"{REPO_CONT}:{REPO_CONT}/third_party/jeplo/training/lejepa:{PYDEPS}"
ISAACLAB_SH = "/workspace/isaaclab/isaaclab.sh"
STAGES = ("noise", "record", "convert", "train_j2", "eval_j2", "train_j1", "eval_j1")
SMOKE_STAGE = "smoke"
DEFAULT_NOISE_LEVELS = (0.002, 0.005, 0.01)
NOISE_CHECK_EPISODES = 30
LAYOUT_JITTER_CUBE_M = 0.03
LAYOUT_JITTER_PLATE_M = 0.03
N_DEMOS = 200
TRAIN_STEPS = 100000
SAVE_FREQ = 10000
EVAL_EPISODES = 50
SEED_BASE = 1000
PARALLEL_ENVS = 8
MAX_EPISODE_STEPS = 600
DEFAULT_SEED = 1


def _load_yaml(rel: str) -> dict[str, Any]:
    with (_REPO_ROOT / rel).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return dict(data)


def _anchor(path: str, repo_root: str) -> str:
    return path if os.path.isabs(path) else str(Path(repo_root) / path)


def _to_container(path: str, repo_root: str, host_data: str) -> str:
    p = str(path)
    for base, cont in ((str(Path(host_data)), DATA_CONT), (str(Path(repo_root)), REPO_CONT)):
        if p == base:
            return cont
        if p.startswith(base.rstrip("/") + "/"):
            return cont + p[len(base):]
    return p


def _to_host(path: str, repo_root: str, host_data: str) -> str:
    p = str(path)
    for base, host in ((DATA_CONT, str(Path(host_data))), (REPO_CONT, str(Path(repo_root)))):
        if p == base:
            return host
        if p.startswith(base.rstrip("/") + "/"):
            return host + p[len(base):]
    return p


def _env_prefix() -> str:
    env = {
        "TERM": "xterm",
        "HEADLESS": "1",
        "PYTHONPATH": PYTHONPATH,
        "ISAACLAB_PATH": "/workspace/isaaclab",
        "CERBERUS_STARTUP_WINDOW_S": "1500",
    }
    return "cd /workspace/cerberus && export " + " ".join(
        f"{key}={shlex.quote(value)}" for key, value in env.items()
    )


def _inner(executable: str, args: Sequence[str]) -> str:
    return f"{_env_prefix()} && exec {executable} " + " ".join(shlex.quote(str(a)) for a in args)


def build_noise_check_inner(
    *, noise_std: float, check_out_dir: str, episodes: int, layout_jitter_cube_m: float,
    layout_jitter_plate_m: float, seed: int,
) -> str:
    args = [
        "/workspace/isaaclab/isaaclab.sh", "-p", "scripts/record_pick_place_dart.py",
        "--mode", "check", "--n_episodes", str(episodes), "--noise_std", f"{noise_std:g}",
        "--layout_jitter_cube_m", f"{layout_jitter_cube_m:g}",
        "--layout_jitter_plate_m", f"{layout_jitter_plate_m:g}",
        "--seed", str(seed), "--out-dir", check_out_dir,
    ]
    return _inner("/workspace/isaaclab/isaaclab.sh", args[1:])


def build_record_inner(
    *, n_demos: int, noise_std: float | str, demos_dir: str, layout_jitter_cube_m: float,
    layout_jitter_plate_m: float, seed: int, smoke: bool = False,
) -> str:
    noise = f"{noise_std:g}" if isinstance(noise_std, (int, float)) else str(noise_std)
    args = [
        "-p", "scripts/record_pick_place_dart.py", "--mode", "record",
        "--n_demos", "2" if smoke else str(n_demos), "--noise_std", noise,
        "--layout_jitter_cube_m", f"{layout_jitter_cube_m:g}",
        "--layout_jitter_plate_m", f"{layout_jitter_plate_m:g}",
        "--seed", str(seed), "--out-dir", demos_dir,
    ]
    if smoke:
        args.append("--smoke")
    return _inner("/workspace/isaaclab/isaaclab.sh", args)


def build_convert_inner(
    *, hdf5: str, out_dir: str, repo_id: str, obs_variant: str, report: str,
) -> str:
    args = [
        "-p", "scripts/convert_pick_place_vision.py",
        "--hdf5", hdf5, "--out-dir", out_dir, "--repo-id", repo_id,
        "--obs-variant", obs_variant, "--video-codec", "libx264",
        "--subset-counts", "25,50,100,200", "--report", report,
    ]
    return _inner("/workspace/isaaclab/isaaclab.sh", args)


def build_train_command(
    *, config_path: str, dataset: str, output_dir: str, n_demos: int = N_DEMOS,
    steps: int = TRAIN_STEPS, save_freq: int = SAVE_FREQ,
) -> list[str]:
    base = _load_yaml(ACT_CONFIG)
    cfg = _load_yaml(config_path)
    flags = dict(base.get("flags", {}))
    flags.update({
        "steps": int(steps),
        "save_freq": int(save_freq),
        "policy.chunk_size": int(cfg["policy"]["chunk_size"]),
        "policy.n_action_steps": int(cfg["policy"]["n_action_steps"]),
        "dataset.episodes": "[" + ",".join(str(i) for i in range(int(n_demos))) + "]",
        "policy.push_to_hub": "false",
        "trackio.enable": "false",
        "policy.device": "cuda",
    })
    out = [
        f"--dataset.root={dataset}",
        f"--output_dir={output_dir}",
        f"--dataset.repo_id={base.get('dataset_repo_id', 'local/go2_arx5')}",
        f"--policy.type={base.get('policy_type', 'act')}",
    ]
    for key in sorted(flags):
        value = flags[key]
        if isinstance(value, bool):
            out.append(f"--{key}={'true' if value else 'false'}")
        else:
            out.append(f"--{key}={value}")
    return out


def build_train_inner(*, config_path: str, dataset: str, output_dir: str) -> str:
    argv = build_train_command(config_path=config_path, dataset=dataset, output_dir=output_dir)
    return _inner(f"{ISAACLAB_SH} -p -m lerobot.scripts.lerobot_train", argv)


def build_eval_inner(
    *, dataset: str, obs_variant: str, checkpoint: str, eval_root: str, cell_id: str,
    train_log: str, commit: str, episodes: int = EVAL_EPISODES, seed_base: int = SEED_BASE,
    parallel_envs: int = PARALLEL_ENVS, max_episode_steps: int = MAX_EPISODE_STEPS,
    n_demos: int = N_DEMOS, steps: int = TRAIN_STEPS,
) -> str:
    args = [
        "--",
        "/workspace/isaaclab/isaaclab.sh", "-p", "scripts/eval_pick_place_vision.py",
        "--dataset", dataset, "--policy", "learned", "--obs-variant", obs_variant,
        "--episodes", str(episodes), "--seed-base", str(seed_base),
        "--parallel-envs", str(parallel_envs), "--max-episode-steps", str(max_episode_steps),
        "--output-dir", eval_root, "--cell-id", cell_id, "--algo", "act",
        "--data-source", "scripted", "--n-demos", str(n_demos), "--steps", str(steps),
        "--checkpoint", checkpoint, "--train-log", train_log, "--commit", commit,
    ]
    return _inner("bash scripts/host/kit_retry.sh", args)


def _parse_levels(text: str | Sequence[float]) -> list[float]:
    if isinstance(text, str):
        values = [float(tok.strip()) for tok in text.split(",") if tok.strip()]
    else:
        values = [float(v) for v in text]
    if not values:
        raise ValueError("noise levels must not be empty")
    for value in values:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"noise levels must be finite and >= 0, got {value!r}")
    return values


def _noise_result_path(check_root: str, level: float, seed: int) -> str:
    return str(Path(check_root) / "checks" / f"noise_{float(level):g}_seed_{seed}" / "check_result.json")


def select_noise(
    *, check_root_host: str | Path, levels: Sequence[float], n_episodes: int, seed: int,
    threshold: float = 0.9, out_path: str | Path | None = None,
) -> dict[str, Any]:
    from policy.manipulation.eval.harness import wilson_interval

    parsed_levels = _parse_levels(levels)
    if int(n_episodes) < 1:
        raise ValueError(f"n_episodes must be >= 1, got {n_episodes}")
    if not (0.0 < float(threshold) <= 1.0):
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    root = Path(check_root_host)
    records: list[dict[str, Any]] = []
    for level in parsed_levels:
        path = Path(_noise_result_path(str(root), level, int(seed)))
        if not path.is_file():
            raise FileNotFoundError(f"noise check result missing: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") not in (None, "MEASURED"):
            raise ValueError(f"noise check status={data.get('status')!r} at {path}")
        attempts = int(data.get("attempts_run", 0))
        if attempts != int(n_episodes) or not data.get("complete", False):
            raise ValueError(
                f"noise check incomplete at {path}: attempts_run={attempts} complete={data.get('complete')!r}"
            )
        successes = int(data.get("strict_successes", 0))
        if successes < 0 or successes > attempts:
            raise ValueError(f"invalid strict_successes={successes} attempts_run={attempts} at {path}")
        rate = successes / attempts if attempts else 0.0
        lo, hi = wilson_interval(successes, attempts)
        passes = rate + 1e-12 >= float(threshold)
        records.append({
            "noise_std": float(level),
            "attempts_run": attempts,
            "strict_successes": successes,
            "strict_success_rate": rate,
            "wilson95_strict": [lo, hi],
            "wilson_lo": lo,
            "wilson_hi": hi,
            "threshold": float(threshold),
            "meets_threshold": bool(passes),
            "check_result_path": str(path),
            "check_status": data.get("status", "MEASURED"),
        })
    passing = [r for r in records if r["meets_threshold"]]
    chosen = max(passing, key=lambda r: r["noise_std"]) if passing else None
    fallback = chosen is None
    chosen_noise = float(chosen["noise_std"]) if chosen is not None else 0.0
    result = {
        "schema": "cerberus.pick_place_dart.noise_selection/1",
        "threshold": float(threshold),
        "n_episodes": int(n_episodes),
        "seed": int(seed),
        "levels": records,
        "chosen_noise_std": chosen_noise,
        "chosen_level": chosen,
        "fallback_noise_zero": fallback,
        "reason": (
            "no noise level reached strict success >= threshold; using noise 0.0"
            if fallback else f"largest noise level with strict success >= {threshold:g}"
        ),
    }
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _upload_item(name: str, local_host: str, remote: str) -> dict[str, Any]:
    return {
        "name": name,
        "local_host": local_host,
        "remote": remote,
        "command": ["python3", "scripts/box_a/r2_transfer.py", "upload", local_host, remote, "--check"],
    }


def build_plan(
    *, work_dir: str, demos_dir: str, smoke_dir: str, noise_check_dir: str, datasets_parent: str,
    train_dir: str, host_data: str, repo_root: str, r2_prefix: str, noise_levels: Sequence[float],
    noise_check_episodes: int, layout_jitter_cube_m: float, layout_jitter_plate_m: float,
    seed: int, n_demos: int, episodes: int, seed_base: int, parallel_envs: int,
    max_episode_steps: int, commit: str, noise_timeout_s: int = 7200,
    record_timeout_s: int = 14400, convert_timeout_s: int = 7200,
    train_timeout_s: int = 43200, eval_timeout_s: int = 7200,
    stages: Sequence[str] | None = None,
) -> dict[str, Any]:
    if float(layout_jitter_cube_m) < 0.03 or float(layout_jitter_plate_m) < 0.03:
        raise ValueError("layout jitter must be >= 0.03 m for both cube and plate")
    if int(n_demos) < 1:
        raise ValueError(f"n_demos must be >= 1, got {n_demos}")
    levels = _parse_levels(noise_levels)
    if int(noise_check_episodes) < 1:
        raise ValueError(f"noise_check_episodes must be >= 1, got {noise_check_episodes}")
    if int(episodes) < 1 or int(seed_base) < 0 or int(parallel_envs) < 1 or int(max_episode_steps) < 2:
        raise ValueError("invalid eval parameters")

    def pair(value: str) -> tuple[str, str]:
        host = _to_host(_anchor(value, repo_root), repo_root, host_data)
        return host, _to_container(host, repo_root, host_data)

    work_h, work_c = pair(work_dir)
    demos_h, demos_c = pair(demos_dir)
    smoke_h, smoke_c = pair(smoke_dir)
    check_h, check_c = pair(noise_check_dir)
    datasets_h, datasets_c = pair(datasets_parent)
    train_h, train_c = pair(train_dir)
    vision_h, vision_c = f"{datasets_h}/pick_place_dart_vision", f"{datasets_c}/pick_place_dart_vision"
    privileged_h, privileged_c = (
        f"{datasets_h}/pick_place_dart_privileged", f"{datasets_c}/pick_place_dart_privileged"
    )
    j2_h, j2_c = f"{train_h}/j2_act_privileged", f"{train_c}/j2_act_privileged"
    j1_h, j1_c = f"{train_h}/j1_act_vision", f"{train_c}/j1_act_vision"
    hdf5_h, hdf5_c = f"{demos_h}/pick_place_dart.hdf5", f"{demos_c}/pick_place_dart.hdf5"
    smoke_hdf5_h = f"{smoke_h}/pick_place_dart.hdf5"
    eval_root_h, eval_root_c = f"{work_h}/eval", f"{work_c}/eval"
    noise_selection_h = f"{work_h}/noise_selection.json"
    chosen_noise: float | str | None = None
    noise_fallback = False
    if Path(noise_selection_h).is_file():
        try:
            selected = json.loads(Path(noise_selection_h).read_text(encoding="utf-8"))
            chosen_noise = float(selected.get("chosen_noise_std", 0.0))
            noise_fallback = bool(selected.get("fallback_noise_zero", False))
        except (ValueError, OSError):
            chosen_noise = None
    if chosen_noise is None:
        chosen_noise = "<chosen_noise>"

    noise_checks = []
    for level in levels:
        noise_checks.append({
            "noise_std": float(level),
            "log": f"{work_h}/logs/noise_check_{level:g}.log",
            "command": build_noise_check_inner(
                noise_std=level, check_out_dir=check_c, episodes=int(noise_check_episodes),
                layout_jitter_cube_m=float(layout_jitter_cube_m),
                layout_jitter_plate_m=float(layout_jitter_plate_m), seed=int(seed),
            ),
            "check_result_host": _noise_result_path(check_h, level, int(seed)),
            "timeout_s": int(noise_timeout_s),
        })
    select_cmd = [
        "python3", "scripts/box_k/pick_place_dart_pipeline.py", "select-noise",
        "--check-root-host", check_h, "--levels", ",".join(f"{v:g}" for v in levels),
        "--n-episodes", str(int(noise_check_episodes)), "--seed", str(int(seed)),
        "--threshold", "0.9", "--out", noise_selection_h,
    ]
    record_command = build_record_inner(
        n_demos=int(n_demos), noise_std=chosen_noise, demos_dir=demos_c,
        layout_jitter_cube_m=float(layout_jitter_cube_m),
        layout_jitter_plate_m=float(layout_jitter_plate_m), seed=int(seed),
    )
    smoke_command = build_record_inner(
        n_demos=2, noise_std=0.0, demos_dir=smoke_c,
        layout_jitter_cube_m=float(layout_jitter_cube_m),
        layout_jitter_plate_m=float(layout_jitter_plate_m), seed=int(seed), smoke=True,
    )
    convert_vision = build_convert_inner(
        hdf5=hdf5_c, out_dir=datasets_c, repo_id="pick_place_dart_vision",
        obs_variant="vision", report=f"{work_c}/conversion_report_vision.json",
    )
    convert_privileged = build_convert_inner(
        hdf5=hdf5_c, out_dir=datasets_c, repo_id="pick_place_dart_privileged",
        obs_variant="privileged", report=f"{work_c}/conversion_report_privileged.json",
    )
    j2_train_command = build_train_inner(
        config_path=J2_CONFIG, dataset=privileged_c, output_dir=j2_c,
    )
    j1_train_command = build_train_inner(
        config_path=J1_CONFIG, dataset=vision_c, output_dir=j1_c,
    )
    j2_ckpt_c = f"{j2_c}/checkpoints/{TRAIN_STEPS:06d}/pretrained_model"
    j1_ckpt_c = f"{j1_c}/checkpoints/{TRAIN_STEPS:06d}/pretrained_model"
    j2_ckpt_h = f"{j2_h}/checkpoints/{TRAIN_STEPS:06d}/pretrained_model"
    j1_ckpt_h = f"{j1_h}/checkpoints/{TRAIN_STEPS:06d}/pretrained_model"
    j2_cell = "j2_act_privileged_dart"
    j1_cell = "j1_act_vision_dart"
    j2_eval = build_eval_inner(
        dataset=privileged_c, obs_variant="privileged", checkpoint=j2_ckpt_c,
        eval_root=eval_root_c, cell_id=j2_cell,
        train_log=f"{work_c}/logs/train_j2_act_privileged.log", commit=commit,
        episodes=int(episodes), seed_base=int(seed_base), parallel_envs=int(parallel_envs),
        max_episode_steps=int(max_episode_steps), n_demos=int(n_demos),
    )
    j1_eval = build_eval_inner(
        dataset=vision_c, obs_variant="vision", checkpoint=j1_ckpt_c,
        eval_root=eval_root_c, cell_id=j1_cell,
        train_log=f"{work_c}/logs/train_j1_act_vision.log", commit=commit,
        episodes=int(episodes), seed_base=int(seed_base), parallel_envs=int(parallel_envs),
        max_episode_steps=int(max_episode_steps), n_demos=int(n_demos),
    )
    noise_arg = f"{chosen_noise:g}" if isinstance(chosen_noise, (int, float)) else str(chosen_noise)
    append_j2 = [
        "python3", "scripts/box_k/pick_place_dart_pipeline.py", "append-row",
        "--eval-root-host", eval_root_h, "--cell-id", j2_cell,
        "--results-csv", f"{work_h}/results.csv", "--noise-std", noise_arg,
        "--layout-jitter-cube", f"{float(layout_jitter_cube_m):g}",
        "--layout-jitter-plate", f"{float(layout_jitter_plate_m):g}",
    ]
    append_j1 = [
        "python3", "scripts/box_k/pick_place_dart_pipeline.py", "append-row",
        "--eval-root-host", eval_root_h, "--cell-id", j1_cell,
        "--results-csv", f"{work_h}/results.csv", "--noise-std", noise_arg,
        "--layout-jitter-cube", f"{float(layout_jitter_cube_m):g}",
        "--layout-jitter-plate", f"{float(layout_jitter_plate_m):g}",
    ]
    r2 = r2_prefix.rstrip("/")
    stage_defs: dict[str, Any] = {
        SMOKE_STAGE: {
            "kind": "kit", "command": smoke_command,
            "log": f"{work_h}/logs/smoke.log", "timeout_s": int(record_timeout_s),
            "expected_host": smoke_hdf5_h,
        },
        "noise": {
            "kind": "kit", "checks": noise_checks,
            "select_command": select_cmd, "selection_path_host": noise_selection_h,
        },
        "record": {
            "kind": "kit", "command": record_command,
            "log": f"{work_h}/logs/record.log", "timeout_s": int(record_timeout_s),
            "expected_host": hdf5_h,
        },
        "convert": {
            "kind": "container", "commands": [
                {"name": "vision", "command": convert_vision,
                 "log": f"{work_h}/logs/convert_vision.log", "timeout_s": int(convert_timeout_s),
                 "expected_host": f"{vision_h}/meta/info.json"},
                {"name": "privileged", "command": convert_privileged,
                 "log": f"{work_h}/logs/convert_privileged.log", "timeout_s": int(convert_timeout_s),
                 "expected_host": f"{privileged_h}/meta/info.json"},
            ],
        },
        "train_j2": {
            "kind": "container", "command": j2_train_command,
            "log": f"{work_h}/logs/train_j2_act_privileged.log", "timeout_s": int(train_timeout_s),
            "expected_host": f"{j2_ckpt_h}/config.json", "checkpoint_host": j2_ckpt_h,
        },
        "eval_j2": {
            "kind": "kit", "command": j2_eval, "log": f"{work_h}/logs/eval_j2.log",
            "timeout_s": int(eval_timeout_s), "checkpoint_host": f"{j2_ckpt_h}/config.json",
            "cell_id": j2_cell, "append_command": append_j2,
            "summary_host": f"{eval_root_h}/{j2_cell}/summary.json",
        },
        "train_j1": {
            "kind": "container", "command": j1_train_command,
            "log": f"{work_h}/logs/train_j1_act_vision.log", "timeout_s": int(train_timeout_s),
            "expected_host": f"{j1_ckpt_h}/config.json", "checkpoint_host": j1_ckpt_h,
        },
        "eval_j1": {
            "kind": "kit", "command": j1_eval, "log": f"{work_h}/logs/eval_j1.log",
            "timeout_s": int(eval_timeout_s), "checkpoint_host": f"{j1_ckpt_h}/config.json",
            "cell_id": j1_cell, "append_command": append_j1,
            "summary_host": f"{eval_root_h}/{j1_cell}/summary.json",
        },
    }
    uploads: dict[str, list[dict[str, Any]]] = {
        SMOKE_STAGE: [_upload_item("smoke", smoke_h, f"{r2}/smoke")],
        "noise": [
            _upload_item("noise_checks", check_h, f"{r2}/noise_checks"),
            _upload_item("results", work_h, f"{r2}/results"),
        ],
        "record": [_upload_item("demos", demos_h, f"{r2}/demos/pick_place_dart")],
        "convert": [
            _upload_item("vision", vision_h, f"{r2}/datasets/pick_place_dart_vision"),
            _upload_item("privileged", privileged_h, f"{r2}/datasets/pick_place_dart_privileged"),
        ],
        "train_j2": [_upload_item("checkpoints_j2", j2_h, f"{r2}/checkpoints/j2_act_privileged")],
        "eval_j2": [_upload_item("results", work_h, f"{r2}/results")],
        "train_j1": [_upload_item("checkpoints_j1", j1_h, f"{r2}/checkpoints/j1_act_vision")],
        "eval_j1": [_upload_item("results", work_h, f"{r2}/results")],
    }
    selected_stages = list(stages) if stages else list(STAGES)
    for stage in selected_stages:
        if stage not in (*STAGES, SMOKE_STAGE):
            raise ValueError(f"unknown stage {stage!r}; expected one of {list(STAGES) + [SMOKE_STAGE]}")
    return {
        "schema": "cerberus.pick_place_dart.pipeline_plan/1",
        "selected_stages": selected_stages,
        "stage_order": list(STAGES),
        "noise_levels": levels,
        "noise_check_episodes": int(noise_check_episodes),
        "layout_jitter_cube_m": float(layout_jitter_cube_m),
        "layout_jitter_plate_m": float(layout_jitter_plate_m),
        "seed": int(seed),
        "n_demos": int(n_demos),
        "episodes": int(episodes),
        "seed_base": int(seed_base),
        "parallel_envs": int(parallel_envs),
        "max_episode_steps": int(max_episode_steps),
        "chosen_noise_std": chosen_noise if isinstance(chosen_noise, (int, float)) else None,
        "chosen_noise_placeholder": chosen_noise if isinstance(chosen_noise, str) else None,
        "noise_fallback": noise_fallback,
        "r2_prefix": r2,
        "commit": commit,
        "paths": {
            "work_dir_host": work_h, "work_dir_container": work_c,
            "demos_dir_host": demos_h, "demos_dir_container": demos_c,
            "smoke_dir_host": smoke_h, "smoke_dir_container": smoke_c,
            "smoke_hdf5_host": smoke_hdf5_h,
            "noise_check_dir_host": check_h, "noise_check_dir_container": check_c,
            "noise_selection_host": noise_selection_h,
            "datasets_parent_host": datasets_h, "datasets_parent_container": datasets_c,
            "vision_dataset_host": vision_h, "vision_dataset_container": vision_c,
            "privileged_dataset_host": privileged_h, "privileged_dataset_container": privileged_c,
            "train_dir_host": train_h, "train_dir_container": train_c,
            "j2_train_host": j2_h, "j2_train_container": j2_c,
            "j1_train_host": j1_h, "j1_train_container": j1_c,
            "j2_checkpoint_host": j2_ckpt_h, "j2_checkpoint_container": j2_ckpt_c,
            "j1_checkpoint_host": j1_ckpt_h, "j1_checkpoint_container": j1_ckpt_c,
            "hdf5_host": hdf5_h, "hdf5_container": hdf5_c,
            "eval_root_host": eval_root_h, "eval_root_container": eval_root_c,
            "results_csv_host": f"{work_h}/results.csv",
            "kit_lock_host": f"{work_h}/kit.lock",
        },
        "stages": stage_defs,
        "uploads": uploads,
        "kit_rule": "Kit stages (smoke, noise, record, eval_j2, eval_j1) share a host flock; "
                    "training/convert are not Kit and do not hold the Kit lock",
    }


def print_dry_run(plan: Mapping[str, Any]) -> None:
    print(f"[pick_place_dart dry-run] stages={','.join(plan['selected_stages'])} "
          f"noise_levels={','.join(f'{v:g}' for v in plan['noise_levels'])} "
          f"jitter_cube={plan['layout_jitter_cube_m']:g} jitter_plate={plan['layout_jitter_plate_m']:g} "
          f"chosen_noise={plan['chosen_noise_std'] if plan['chosen_noise_std'] is not None else '<chosen_noise>'}")
    print(f"  work_dir  {plan['paths']['work_dir_host']} (container {plan['paths']['work_dir_container']})")
    print(f"  demos     {plan['paths']['demos_dir_container']} -> {plan['paths']['demos_dir_host']}")
    print(f"  datasets  {plan['paths']['datasets_parent_container']} -> {plan['paths']['datasets_parent_host']}")
    print(f"  train     {plan['paths']['train_dir_container']} -> {plan['paths']['train_dir_host']}")
    print("  order     noise(3x check) -> select -> record -> convert -> train_j2 -> eval_j2 -> train_j1 -> eval_j1")
    print(f"  kit rule  {plan['kit_rule']}")
    for stage in plan["selected_stages"]:
        st = plan["stages"][stage]
        if stage == SMOKE_STAGE:
            print(f"[cmd] kit[{stage}] timeout={st['timeout_s']}s: bash scripts/host/vm_container.sh "
                  f"\"{st['command']}\"")
        elif stage == "noise":
            for check in st["checks"]:
                print(f"[cmd] kit[noise_check_{check['noise_std']:g}] timeout={check['timeout_s']}s: "
                      f"bash scripts/host/vm_container.sh \"{check['command']}\"")
            print("[cmd] host[select_noise]: " + " ".join(shlex.quote(a) for a in st["select_command"]))
        elif "commands" in st:
            for item in st["commands"]:
                print(f"[cmd] container[{stage}:{item['name']}] timeout={item['timeout_s']}s: "
                      f"bash scripts/host/vm_container.sh \"{item['command']}\"")
        else:
            print(f"[cmd] container[{stage}] timeout={st['timeout_s']}s: bash scripts/host/vm_container.sh "
                  f"\"{st['command']}\"")
            if "append_command" in st:
                print("[cmd] host[append_row]: " + " ".join(shlex.quote(a) for a in st["append_command"]))
        for item in plan["uploads"].get(stage, []):
            print(f"[cmd] host[upload_{item['name']}]: " + " ".join(shlex.quote(a) for a in item["command"]))


def append_eval_row(
    *, eval_root_host: str | Path, cell_id: str, results_csv: str | Path,
    noise_std: str | float, layout_jitter_cube_m: float, layout_jitter_plate_m: float,
) -> dict[str, Any]:
    from scripts.box_k import results_csv as schema

    summary_path = Path(eval_root_host) / cell_id / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"eval summary not found: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("cell_id") not in (None, cell_id):
        raise ValueError(f"summary cell_id={summary.get('cell_id')!r} != requested {cell_id!r}")
    row = summary.get("row") or {}
    base_mode = str(summary.get("base_mode", "pinned"))
    deviations = [str(row.get("deviations", "")).strip()]
    deviations.append(
        f"dart_noise_std={noise_std};layout_jitter_cube_m={float(layout_jitter_cube_m):g};"
        f"layout_jitter_plate_m={float(layout_jitter_plate_m):g}"
    )
    values = {
        "cell_id": cell_id,
        "skill": "pick_place",
        "algo": row.get("algo", "act"),
        "obs_variant": row.get("obs_variant", ""),
        "data_source": row.get("data_source", "scripted"),
        "n_demos": int(row.get("n_demos", N_DEMOS)),
        "steps": int(row.get("steps", TRAIN_STEPS)),
        "seed": int(row.get("seed", SEED_BASE)),
        "base_mode": base_mode,
        "interface": "joint",
        "leg_policy": "v2_onnx" if base_mode == "free" else "none",
        "n_eval": int(row.get("n_eval", summary.get("n_eval", 0))),
        "successes": int(row.get("successes", 0)),
        "expert_successes": row.get("expert_successes", ""),
        "env_id": row.get("env_id", ""),
        "scene": row.get("scene", ""),
        "dataset_id": row.get("dataset_id", ""),
        "predicate_version": row.get("predicate_version", ""),
        "commit": row.get("commit", ""),
        "pretrained_backbone_loaded": row.get("pretrained_backbone_loaded", ""),
        "deviations": "; ".join(d for d in deviations if d),
    }
    return schema.append_row(results_csv, values)


def _make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--work-dir", required=True)
    pl.add_argument("--demos-dir", required=True)
    pl.add_argument("--smoke-dir", required=True)
    pl.add_argument("--noise-check-dir", required=True)
    pl.add_argument("--datasets-parent", required=True)
    pl.add_argument("--train-dir", required=True)
    pl.add_argument("--host-data", required=True)
    pl.add_argument("--repo-root", required=True)
    pl.add_argument("--r2-prefix", required=True)
    pl.add_argument("--noise-levels", required=True)
    pl.add_argument("--noise-check-episodes", type=int, required=True)
    pl.add_argument("--layout-jitter-cube", type=float, required=True)
    pl.add_argument("--layout-jitter-plate", type=float, required=True)
    pl.add_argument("--seed", type=int, required=True)
    pl.add_argument("--n-demos", type=int, required=True)
    pl.add_argument("--episodes", type=int, required=True)
    pl.add_argument("--seed-base", type=int, required=True)
    pl.add_argument("--parallel-envs", type=int, required=True)
    pl.add_argument("--max-episode-steps", type=int, required=True)
    pl.add_argument("--commit", required=True)
    pl.add_argument("--noise-timeout-s", type=int, default=7200)
    pl.add_argument("--record-timeout-s", type=int, default=14400)
    pl.add_argument("--convert-timeout-s", type=int, default=7200)
    pl.add_argument("--train-timeout-s", type=int, default=43200)
    pl.add_argument("--eval-timeout-s", type=int, default=7200)
    pl.add_argument("--stages", default=",".join(STAGES))
    pl.add_argument("--dry-run", action="store_true")
    sn = sub.add_parser("select-noise")
    sn.add_argument("--check-root-host", required=True)
    sn.add_argument("--levels", required=True)
    sn.add_argument("--n-episodes", type=int, required=True)
    sn.add_argument("--seed", type=int, required=True)
    sn.add_argument("--threshold", type=float, default=0.9)
    sn.add_argument("--out", default="")
    ar = sub.add_parser("append-row")
    ar.add_argument("--eval-root-host", required=True)
    ar.add_argument("--cell-id", required=True)
    ar.add_argument("--results-csv", required=True)
    ar.add_argument("--noise-std", required=True)
    ar.add_argument("--layout-jitter-cube", type=float, required=True)
    ar.add_argument("--layout-jitter-plate", type=float, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _make_parser().parse_args(argv)
    if args.cmd == "plan":
        stages = [s.strip() for s in str(args.stages).split(",") if s.strip()]
        try:
            plan = build_plan(
                work_dir=args.work_dir, demos_dir=args.demos_dir, smoke_dir=args.smoke_dir,
                noise_check_dir=args.noise_check_dir, datasets_parent=args.datasets_parent,
                train_dir=args.train_dir, host_data=args.host_data, repo_root=args.repo_root,
                r2_prefix=args.r2_prefix, noise_levels=_parse_levels(args.noise_levels),
                noise_check_episodes=args.noise_check_episodes,
                layout_jitter_cube_m=args.layout_jitter_cube, layout_jitter_plate_m=args.layout_jitter_plate,
                seed=args.seed, n_demos=args.n_demos, episodes=args.episodes, seed_base=args.seed_base,
                parallel_envs=args.parallel_envs, max_episode_steps=args.max_episode_steps,
                commit=args.commit, noise_timeout_s=args.noise_timeout_s,
                record_timeout_s=args.record_timeout_s, convert_timeout_s=args.convert_timeout_s,
                train_timeout_s=args.train_timeout_s, eval_timeout_s=args.eval_timeout_s, stages=stages,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"pick_place_dart_pipeline: {exc}", file=sys.stderr)
            return 2
        if args.dry_run:
            print_dry_run(plan)
        else:
            print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if args.cmd == "select-noise":
        try:
            result = select_noise(
                check_root_host=args.check_root_host, levels=_parse_levels(args.levels),
                n_episodes=args.n_episodes, seed=args.seed, threshold=args.threshold,
                out_path=args.out or None,
            )
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            print(f"pick_place_dart_pipeline: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.cmd == "append-row":
        try:
            row = append_eval_row(
                eval_root_host=args.eval_root_host, cell_id=args.cell_id,
                results_csv=args.results_csv, noise_std=args.noise_std,
                layout_jitter_cube_m=args.layout_jitter_cube,
                layout_jitter_plate_m=args.layout_jitter_plate,
            )
        except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            print(f"pick_place_dart_pipeline: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(row, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
