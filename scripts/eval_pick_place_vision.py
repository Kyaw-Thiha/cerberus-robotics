#!/usr/bin/env python3
"""Closed-loop eval CLI for pick_place vision/privileged policies and baselines.

Asserts the env contract (env id, scene, camera config, resolution, control rate) against the converted
dataset metadata before any episode. Fixed seed list is shared by every cell and the scripted expert.
Outputs per-episode JSON, results.csv row, and global|wrist mp4 for the first 3 successes / 5 failures.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.datasets.obs_spec import load_observation_spec
from policy.manipulation.eval.contract import (
    EvalContractError,
    assert_runtime_contract,
    load_dataset_contract,
)
from policy.manipulation.eval.rollout import (
    build_episode_json,
    results_row,
    run_rollout,
    upsert_results_row,
)
from policy.manipulation.eval.videos import VideoCollector
from policy.manipulation.eval.vision_sim import (
    BASE_MODES,
    P4_FALL_DROP_M,
    P4_FALL_TILT_DEG,
    ZERO_BASE_VELOCITY_COMMAND,
)

DEFAULT_CONFIG = _REPO_ROOT / "policy" / "manipulation" / "eval" / "config.yaml"


class EvalCliError(ValueError):
    """Raised for CLI argument/checkpoint contract failures."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or DEFAULT_CONFIG).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def fixed_seeds(n_episodes: int, seed_base: int) -> list[int]:
    if isinstance(n_episodes, bool) or not isinstance(n_episodes, int) or n_episodes < 1:
        raise EvalCliError(f"n_episodes must be a positive int, got {n_episodes!r}")
    if isinstance(seed_base, bool) or not isinstance(seed_base, int):
        raise EvalCliError(f"seed_base must be an int, got {seed_base!r}")
    return [seed_base + i for i in range(n_episodes)]


def parse_demo_indices(text: str) -> list[int]:
    try:
        return [int(tok.strip()) for tok in str(text).split(",") if tok.strip()]
    except ValueError as exc:
        raise EvalCliError(f"demo indices must be comma-separated ints, got {text!r}") from exc


def validate_checkpoint_path(path: str | Path) -> Path:
    """Checkpoint is always an explicit path; reject auto-selection names such as 'best'/'last'."""
    p = Path(path)
    parts = [part.lower() for part in p.parts]
    if any("best" in part for part in parts):
        raise EvalCliError(f"checkpoint path must be explicit, never a 'best' checkpoint: {p}")
    cfg = p / "config.json" if p.is_dir() else None
    if cfg is None or not cfg.is_file():
        alt = p / "pretrained_model" / "config.json"
        if not alt.is_file():
            raise EvalCliError(f"checkpoint {p} is not a pretrained_model dir (missing config.json)")
    return p


def expert_health(successes: int, n_eval: int, min_rate: float = 0.90) -> dict[str, Any]:
    rate = (successes / n_eval) if n_eval else 0.0
    return {"rate": rate, "ok": bool(n_eval > 0 and rate >= min_rate), "min_rate": float(min_rate)}


def resolve_base_mode_args(base_mode: str, leg_models: str | None) -> tuple[str, str | None]:
    """Validate CLI base-mode flags: pinned (default, unchanged) or free (needs --leg_models)."""
    if base_mode not in BASE_MODES:
        raise EvalCliError(f"--base_mode must be one of {list(BASE_MODES)}, got {base_mode!r}")
    if base_mode == "free":
        if leg_models is None or not str(leg_models).strip():
            raise EvalCliError("--leg_models is required with --base_mode free")
        return "free", str(leg_models).strip()
    return "pinned", None


def episode_fall_fields(
    adapter: Any, *, base_mode: str, seed: int, steps: int
) -> dict[str, Any]:
    """Per-episode P4 fall fields; pinned-base runs report nulls and never query robot pose."""
    if base_mode != "free":
        return {
            "base_mode": base_mode,
            "fallen": False,
            "fall_step": None,
            "initial_tilt_deg": None,
            "max_tilt_deg": None,
            "final_tilt_deg": None,
            "steps_observed": None,
        }
    stats = adapter.episode_fall_stats(int(seed), steps=int(steps))
    if stats is None:
        raise EvalContractError(f"free-base adapter returned no fall stats for seed {seed}")
    return {"base_mode": base_mode, **stats}


def attach_fall_report(records: list[dict[str, Any]], adapter: Any, *, base_mode: str) -> None:
    for record in records:
        record["fall"] = episode_fall_fields(
            adapter, base_mode=base_mode, seed=int(record["seed"]), steps=int(record["steps"])
        )


def write_episode_records_with_fall(
    out_dir: str | Path, cell_id: str, records: list[dict[str, Any]]
) -> list[Path]:
    """Write episode JSONs with the existing schema plus the per-episode fall block."""
    dir_path = Path(out_dir) / cell_id
    dir_path.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for record in records:
        doc = build_episode_json(record, cell_id=cell_id, seed=int(record["seed"]))
        doc.update(record.get("fall", {}))
        path = dir_path / f"episode_{int(record['seed'])}.json"
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def fall_report(records: list[dict[str, Any]], *, base_mode: str) -> dict[str, Any] | None:
    if base_mode != "free":
        return None
    from scripts.box_g import boxg_common as bg

    n_eval = len(records)
    falls = sum(1 for record in records if bool(record["fall"]["fallen"]))
    summary = bg.wilson_summary(n_eval - falls, n_eval)
    tilts = [float(record["fall"]["max_tilt_deg"]) for record in records]
    return {
        "fall_definition": {"tilt_deg": P4_FALL_TILT_DEG, "drop_m": P4_FALL_DROP_M},
        "falls": int(falls),
        "no_fall_rate": float(summary["rate"]),
        "no_fall_wilson_ci_95": [float(summary["wilson_lo"]), float(summary["wilson_hi"])],
        "max_tilt_percentiles_deg": bg.tilt_percentiles(tilts),
        "fall_steps_by_seed": {
            str(int(record["seed"])): record["fall"]["fall_step"] for record in records
        },
    }


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _expected_runtime_from_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    env = spec["env"]
    return {
        "env_id": env["env_id"],
        "scene": env["scene"],
        "camera_mode": env["camera_mode"],
        "camera_sensors": dict(env["camera_sensors"]),
        "image_resolution": list(env["image_resolution"]),
        "control_rate_hz": env["control_rate_hz"],
        "control_dt_s": env["control_dt_s"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="converted LeRobot v3 dataset root")
    ap.add_argument("--policy", choices=("learned", "scripted_expert", "replay"), default="learned")
    ap.add_argument("--checkpoint", default="", help="explicit pretrained_model dir (required for learned)")
    ap.add_argument("--obs-variant", choices=("vision", "privileged"), default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=None)
    ap.add_argument("--parallel-envs", type=int, default=None)
    ap.add_argument("--max-episode-steps", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="overrides max-episode-steps")
    ap.add_argument("--output-dir", default="outputs/il_eval")
    ap.add_argument("--cell-id", default="")
    ap.add_argument("--algo", default="")
    ap.add_argument("--data-source", default="scripted")
    ap.add_argument("--n-demos", type=int, default=100)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--expert-successes", default="")
    ap.add_argument("--deviations", default="")
    ap.add_argument("--train-log", default="", help="optional lerobot-train log for pretrained backbone check")
    ap.add_argument("--hdf5", default="", help="source HDF5 for --policy replay or --init-demos")
    ap.add_argument("--init-demos", default="", help="comma demo indices in --hdf5 whose initial_state resets each seed")
    ap.add_argument("--save-videos", action="store_true", default=True)
    ap.add_argument("--no-videos", dest="save_videos", action="store_false")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--commit", default="")
    ap.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="ACT temporal ensembling coefficient (e.g. 0.01; sets n_action_steps=1 before loading; off by default)",
    )
    # K1.6 pick_place free-base flags (separate block; default pinned keeps the pinned run unchanged).
    ap.add_argument(
        "--base_mode",
        "--base-mode",
        dest="base_mode",
        choices=BASE_MODES,
        default="pinned",
        help="pick_place base mode: pinned (default) or free (v2 legs, zero base velocity command)",
    )
    ap.add_argument(
        "--leg_models",
        "--leg-models",
        dest="leg_models",
        default=None,
        help="frozen arm-aware v2 ONNX model directory (required with --base_mode free)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base_mode, leg_models = resolve_base_mode_args(args.base_mode, args.leg_models)

    if args.temporal_ensemble_coeff is not None:
        if args.policy != "learned":
            raise EvalCliError("--temporal-ensemble-coeff is only supported with --policy learned")
        if not math.isfinite(args.temporal_ensemble_coeff):
            raise EvalCliError("--temporal-ensemble-coeff must be finite")

    cfg = load_config(args.config)
    ev = cfg.get("eval", {})
    episodes = int(args.episodes if args.episodes is not None else ev.get("episodes", 50))
    seed_base = int(args.seed_base if args.seed_base is not None else ev.get("seed_base", 1000))
    parallel_envs = int(args.parallel_envs if args.parallel_envs is not None else ev.get("parallel_envs", 8))
    max_steps = int(
        args.max_steps
        if args.max_steps is not None
        else args.max_episode_steps
        if args.max_episode_steps is not None
        else ev.get("max_episode_steps", 600)
    )
    seeds = fixed_seeds(episodes, seed_base)
    spec = load_observation_spec()
    deviations = [args.deviations] if args.deviations else []
    if args.leg_models and base_mode == "pinned":
        deviations.append("leg_models_ignored_with_pinned_base")
    if base_mode == "free":
        deviations.append("base_mode_free_with_v2_legs")

    # Contract checks happen before building the simulator.
    contract = load_dataset_contract(args.dataset, args.obs_variant)
    assert_runtime_contract(contract, _expected_runtime_from_spec(spec))
    obs_variant = contract["obs_variant"]
    commit = args.commit or _git_commit()
    pretrained_flag: bool | str = "n/a"
    expert_successes: int | str = args.expert_successes
    initial_states: dict[int, Any] | None = None
    if args.policy == "learned":
        if not args.checkpoint:
            raise EvalCliError("--checkpoint is required for --policy learned")
        checkpoint = validate_checkpoint_path(args.checkpoint)
        from policy.manipulation.eval.policy_loader import (
            LeRobotEvalPolicy,
            check_pretrained_backbone_log,
        )

        policy: Any = LeRobotEvalPolicy(
            checkpoint,
            obs_variant,
            device=str(ev.get("device", "cuda:0" if args.policy == "learned" else "cpu")),
            task=str(contract.get("task", "pick up the cube and place it on the plate")),
            temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        )
        pretrained_flag = bool(policy.pretrained_backbone_loaded)
        if args.train_log:
            log_check = check_pretrained_backbone_log(args.train_log)
            if not log_check["loaded"]:
                deviations.append("train_log_missing_pretrained_backbone_evidence")
            pretrained_flag = bool(pretrained_flag and log_check["loaded"])
        else:
            deviations.append("train_log_not_provided")
    elif args.policy == "scripted_expert":
        from policy.manipulation.eval.baselines import ScriptedExpertPolicy

        policy = ScriptedExpertPolicy(control_dt=contract["control_dt_s"])
        print(
            "[eval] scripted_expert spec: "
            + json.dumps(policy.effective_spec(), sort_keys=True, default=str),
            flush=True,
        )
    else:
        if not args.hdf5:
            raise EvalCliError("--hdf5 is required for --policy replay")
        from policy.manipulation.eval.baselines import (
            ReplayPolicy,
            load_replay_episodes,
            replay_maps,
        )

        replay_eps = load_replay_episodes(args.hdf5, spec)
        actions_by_seed, initial_by_seed = replay_maps(replay_eps, seeds)
        if len(initial_by_seed) < len(seeds):
            deviations.append(f"replay_initial_states_missing_for_{len(seeds) - len(initial_by_seed)}_seeds")
        if not initial_by_seed:
            raise EvalCliError("replay requested but HDF5 stores no initial_state for any episode")
        policy = ReplayPolicy(actions_by_seed)
        initial_states = initial_by_seed

    if args.init_demos:
        if args.policy == "replay":
            raise EvalCliError("--init-demos is only for learned/scripted_expert; replay already maps episodes")
        if not args.hdf5:
            raise EvalCliError("--hdf5 is required with --init-demos")
        from policy.manipulation.eval.baselines import (
            load_replay_episodes,
            select_initial_states,
        )

        demo_ids = parse_demo_indices(args.init_demos)
        if len(demo_ids) != len(seeds):
            raise EvalCliError(f"--init-demos needs one demo per seed: got {len(demo_ids)} for {len(seeds)} seeds")
        replay_eps = load_replay_episodes(args.hdf5, spec)
        try:
            initial_states = select_initial_states(replay_eps, demo_ids, seeds)
        except ValueError as exc:
            raise EvalCliError(str(exc)) from exc
        if len(initial_states) < len(seeds):
            deviations.append(f"init_states_missing_for_{len(seeds) - len(initial_states)}_seeds")
        if not initial_states:
            raise EvalCliError("--init-demos requested but HDF5 stores no initial_state for those episodes")
        deviations.append("init_states_from_hdf5_demos_" + "_".join(str(i) for i in demo_ids))

    algo = args.algo or (args.policy if args.policy != "learned" else "act")
    cell_id = args.cell_id or f"{algo}__{obs_variant}__n{args.n_demos}__steps{args.steps}__{args.policy}"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from policy.manipulation.eval.vision_sim import (
        IsaacPickPlaceEnvAdapter,
        build_vision_eval_env,
    )

    eval_cfg = {
        "parallel_envs": parallel_envs,
        "max_episode_steps": max_steps,
        "dt": contract["control_dt_s"],
        "seed": seeds[0],
        "device": str(ev.get("device", "cuda:0")),
        "base_mode": base_mode,
        "leg_models": leg_models,
    }
    state = build_vision_eval_env(eval_cfg)
    adapter = IsaacPickPlaceEnvAdapter(state, initial_states_by_seed=initial_states)
    # Snapshot the actual built env contract and abort on any mismatch with dataset metadata.
    assert_runtime_contract(contract, adapter.runtime_contract())

    collector = None
    if args.save_videos and obs_variant == "vision":
        collector = VideoCollector(
            out_dir,
            cell_id,
            fps=round(contract["control_rate_hz"]),
            max_successes=int(ev.get("video_successes", 3)),
            max_failures=int(ev.get("video_failures", 5)),
        )
    result = run_rollout(
        adapter,
        policy,
        seeds,
        max_episode_steps=max_steps,
        dt=contract["control_dt_s"],
        spec=spec,
        obs_variant=obs_variant,
        on_step=collector.on_step if collector is not None else None,
        on_episode_end=collector.on_episode_end if collector is not None else None,
        on_reset=collector.on_reset if collector is not None else None,
    )
    records = result["episodes"]
    attach_fall_report(records, adapter, base_mode=base_mode)
    write_episode_records_with_fall(out_dir, cell_id, records)
    fall_summary = fall_report(records, base_mode=base_mode)
    n_eval = len(records)
    successes = sum(1 for r in records if r["success"])
    if args.policy == "scripted_expert":
        health = expert_health(successes, n_eval, float(ev.get("expert_health_min", 0.90)))
        if not health["ok"]:
            deviations.append(f"harness_broken_expert_below_{health['min_rate']}")
        if expert_successes == "":
            expert_successes = successes
        print(f"[eval] scripted_expert rate={health['rate']:.3f} ok={health['ok']}")
    if collector is not None and collector.skipped:
        deviations.append(f"videos_skipped_{len(collector.skipped)}")
    row = results_row(
        cell_id=cell_id,
        algo=algo,
        obs_variant=obs_variant,
        data_source=args.data_source,
        n_demos=args.n_demos,
        steps=args.steps,
        seed=seed_base,
        n_eval=n_eval,
        successes=successes,
        expert_successes=expert_successes,
        env_id=contract["env_id"],
        scene=contract["scene"],
        dataset_id=contract.get("dataset_id", args.dataset),
        predicate_version=contract.get("predicate_version", ""),
        commit=commit,
        pretrained_backbone_loaded=pretrained_flag,
        deviations="; ".join(d for d in deviations if d),
    )
    upsert_results_row(out_dir / "results.csv", row)
    summary = {
        "cell_id": cell_id,
        "row": row,
        "seeds": seeds,
        "episodes": records,
        "contract": {k: contract.get(k) for k in (
            "env_id", "scene", "camera_mode", "camera_sensors", "image_resolution", "control_rate_hz",
            "control_dt_s", "obs_variant", "dataset_id", "predicate_version", "fps",
        )},
        "videos": collector.written if collector is not None else [],
        "videos_skipped": collector.skipped if collector is not None else [],
        "base_mode": base_mode,
        "leg_models": leg_models,
        "base_velocity_command": (
            [float(v) for v in ZERO_BASE_VELOCITY_COMMAND] if base_mode == "free" else None
        ),
        "fall_definition": {"tilt_deg": P4_FALL_TILT_DEG, "drop_m": P4_FALL_DROP_M},
        "fall_report": fall_summary,
    }
    (out_dir / cell_id / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({"cell_id": cell_id, "successes": successes, "n_eval": n_eval,
                      "wilson_lo": row["wilson_lo"], "wilson_hi": row["wilson_hi"]}, indent=2))
    if args.policy == "scripted_expert" and not expert_health(successes, n_eval, 0.90)["ok"]:
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EvalContractError, EvalCliError) as exc:
        print(f"[eval] ABORT: {exc}", file=sys.stderr)
        sys.exit(1)
