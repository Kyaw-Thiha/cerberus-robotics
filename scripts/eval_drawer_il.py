#!/usr/bin/env python3
"""Closed-loop eval CLI for drawer (articulated_open) vision ACT checkpoints and the RL teacher.

Asserts env contract (env id, scene, camera config, resolution, control rate, predicate) against the
converted dataset metadata before any episode. Fixed seed list is shared by every cell. Outputs
per-episode JSON, results.csv row (pick_place schema + predicate columns), and wrist|global mp4 of
the first 3 successes / 5 failures. Simulator path UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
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
from policy.manipulation.eval.drawer_rollout import (
    drawer_results_row,
    run_drawer_rollout,
    upsert_drawer_results_row,
    write_drawer_episode_records,
)
from policy.manipulation.eval.videos import VideoCollector
from policy.manipulation.skills.articulated_open.success import load_strict_success

DEFAULT_CONFIG = _REPO_ROOT / "policy" / "manipulation" / "eval" / "config.yaml"
SKILL = "articulated_open"
OBS_VARIANT = "vision"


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


def validate_lerobot_checkpoint(path: str | Path) -> Path:
    p = Path(path)
    parts = [part.lower() for part in p.parts]
    if any("best" in part for part in parts):
        raise EvalCliError(f"checkpoint path must be explicit, never a 'best' checkpoint: {p}")
    if not (p / "config.json").is_file() and not (p / "pretrained_model" / "config.json").is_file():
        raise EvalCliError(f"checkpoint {p} is not a pretrained_model dir (missing config.json)")
    return p


def validate_teacher_checkpoint(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise EvalCliError(f"teacher checkpoint file not found: {p}")
    if "best" in [part.lower() for part in p.parts]:
        raise EvalCliError(f"teacher checkpoint must be explicit, never a 'best' checkpoint: {p}")
    return p


def validate_leg_models(path: str | Path | None) -> str:
    """Validate the frozen arm-aware v2 ONNX pair required by --base_mode free."""
    if not str(path or "").strip():
        raise EvalCliError("--leg_models is required for --base_mode free")
    p = Path(str(path))
    if p.is_dir():
        ok = (p / "policy.onnx").is_file() and (p / "sensor_estimator.onnx").is_file()
    else:
        ok = p.is_file() and p.name == "sensor_estimator.onnx" and p.with_name("policy.onnx").is_file()
    if not ok:
        raise EvalCliError(
            "--leg_models must point to the frozen arm-aware v2 ONNX pair "
            f"(policy.onnx + sensor_estimator.onnx); got {path!r}"
        )
    return str(p)


FALL_EPISODE_FIELDS: tuple[str, ...] = (
    "fall", "fall_step", "no_fall", "base_tilt_max_deg", "base_tilt_p50_deg", "base_tilt_p95_deg",
)


class FallTracker:
    """Per-slot fall tracking with the same definition as P4 (boxg_common.fall_flags defaults)."""

    def __init__(self) -> None:
        self._state: dict[int, dict[str, Any]] = {}
        self._all_tilts: list[float] = []
        self._episode_max_tilts: list[float] = []

    def reset_slots(self, slot_indices: list[int]) -> None:
        for idx in slot_indices:
            self._state.pop(int(idx), None)

    @staticmethod
    def _raw_scalar(raw: Mapping[str, Any], key: str, idx: int, default: float) -> float:
        value = raw.get(key)
        if value is None:
            return float(default)
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size <= idx:
            return float(default)
        return float(arr[idx])

    def on_step(self, idx: int, step: int, raw: Mapping[str, Any]) -> None:
        from scripts.box_g import boxg_common as common

        i = int(idx)
        state = self._state.setdefault(i, {"tilts": [], "fallen": False, "fall_step": None})
        tilt = self._raw_scalar(raw, "base_tilt_deg", i, 0.0)
        root_z = self._raw_scalar(raw, "root_z", i, 0.0)
        init_z = self._raw_scalar(raw, "initial_root_z", i, root_z)
        state["tilts"].append(tilt)
        fallen_now = bool(
            common.fall_flags(
                np.array([root_z], dtype=np.float64),
                np.array([tilt], dtype=np.float64),
                initial_z=np.array([init_z], dtype=np.float64),
            )[0]
        )
        if fallen_now and not state["fallen"]:
            state["fallen"] = True
            state["fall_step"] = int(step)

    def on_episode_end(self, idx: int, record: dict[str, Any]) -> None:
        from scripts.box_g import boxg_common as common

        state = self._state.pop(int(idx), {"tilts": [], "fallen": False, "fall_step": None})
        tilts = np.asarray(state["tilts"], dtype=np.float64)
        pct = common.tilt_percentiles(tilts, percentiles=(50, 95, 100))
        fallen = bool(state["fallen"])
        record.update({
            "fall": fallen,
            "fall_step": state["fall_step"],
            "no_fall": not fallen,
            "base_tilt_max_deg": float(pct["p100"]),
            "base_tilt_p50_deg": float(pct["p50"]),
            "base_tilt_p95_deg": float(pct["p95"]),
        })
        if tilts.size:
            self._all_tilts.extend(float(v) for v in tilts)
        self._episode_max_tilts.append(float(pct["p100"]))

    def summary(self, records: list[Mapping[str, Any]], *, base_mode: str, leg_models: str | None) -> dict[str, Any]:
        from policy.manipulation.eval.harness import wilson_interval
        from scripts.box_g import boxg_common as common

        n = len(records)
        no_fall_count = sum(1 for r in records if bool(r.get("no_fall", True)))
        lo, hi = wilson_interval(no_fall_count, n) if n else (0.0, 1.0)
        defaults = common.fall_flags.__kwdefaults__ or {}
        return {
            "base_mode": base_mode,
            "leg_policy": "v2_onnx" if base_mode == "free" else "none",
            "leg_models": leg_models,
            "no_fall_count": int(no_fall_count),
            "no_fall_rate": (float(no_fall_count) / float(n)) if n else 0.0,
            "no_fall_wilson_lo": float(lo),
            "no_fall_wilson_hi": float(hi),
            "fall_count": int(n - no_fall_count),
            "fall_step_by_seed": {str(r["seed"]): r.get("fall_step") for r in records},
            "tilt_deg_percentiles": common.tilt_percentiles(self._all_tilts),
            "episode_max_tilt_deg_percentiles": common.tilt_percentiles(self._episode_max_tilts),
            "fall_definition": {
                "max_tilt_deg": defaults.get("max_tilt_deg", 45.0),
                "max_drop_m": defaults.get("max_drop_m", 0.15),
                "source": "scripts/box_g/boxg_common.py:fall_flags (same as P4)",
            },
        }


def write_drawer_episode_records_with_falls(
    out_dir: str | Path, cell_id: str, records: list[Mapping[str, Any]]
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Write drawer episode JSONs and add fall/tilt fields to each episode file."""
    paths = write_drawer_episode_records(out_dir, cell_id, records)
    docs: list[dict[str, Any]] = []
    for rec, path in zip(records, paths, strict=True):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for field in FALL_EPISODE_FIELDS:
            doc[field] = rec.get(field)
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        docs.append(doc)
    return paths, docs


def assert_predicate_parity(contract: Mapping[str, Any]) -> None:
    """Dataset predicate metadata must equal the pre-registered articulated_open strict predicate."""
    params = load_strict_success()
    contract_pred = contract.get("predicate") or {}
    if not isinstance(contract_pred, Mapping):
        raise EvalContractError("dataset contract lacks predicate mapping")
    expected = {
        "open_threshold": float(params["open_threshold"]),
        "hold_time_s": float(params["hold_time_s"]),
        "secondary_open_threshold": float(params["secondary_open_threshold"]),
    }
    for key, want in expected.items():
        got = contract_pred.get(key)
        if got is None or abs(float(got) - want) > 1e-9:
            raise EvalContractError(f"predicate metadata {key}={got!r} != pre-registered {want!r}")
    if contract.get("predicate_version") != "articulated_open_strict_v1":
        raise EvalContractError(
            f"predicate_version {contract.get('predicate_version')!r} != articulated_open_strict_v1"
        )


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


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def predicate_description(contract: Mapping[str, Any]) -> str:
    p = contract.get("predicate") or load_strict_success()
    return (
        f"articulated_open_strict_v1:open_fraction>={float(p['open_threshold'])}_held_"
        f"{float(p['hold_time_s'])}s;secondary>={float(p['secondary_open_threshold'])}"
    )


def build_parser(*, add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="converted drawer LeRobot v3 dataset root")
    ap.add_argument("--policy", choices=("learned", "teacher"), default="learned")
    ap.add_argument("--checkpoint", default="", help="explicit ACT pretrained_model dir or teacher .pt file")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed-base", type=int, default=None)
    ap.add_argument("--parallel-envs", type=int, default=None)
    ap.add_argument("--max-episode-steps", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="overrides max-episode-steps")
    ap.add_argument("--output-dir", default="outputs/il_eval_drawer")
    ap.add_argument("--cell-id", default="")
    ap.add_argument("--algo", default="")
    ap.add_argument("--data-source", default="rl_teacher")
    ap.add_argument("--n-demos", type=int, default=None)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--expert-successes", default="")
    ap.add_argument("--deviations", default="")
    ap.add_argument("--train-log", default="", help="optional lerobot-train log for pretrained backbone check")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--base_mode", choices=("pinned", "free"), default="pinned",
                    help="pinned: original fixed-base harness (default); free: v2 legs via --leg_models")
    ap.add_argument("--leg_models", default=os.environ.get("JEPLO_V2_MODELS") or "",
                    help="frozen arm-aware v2 ONNX pair (policy.onnx + sensor_estimator.onnx); free only")
    ap.add_argument("--save-videos", action="store_true", default=True)
    ap.add_argument("--no-videos", dest="save_videos", action="store_false")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--commit", default="")
    ap.add_argument("--headless", action="store_true", default=False,
                    help="Kit launcher compat flag (ignored harmlessly)")
    ap.add_argument("--enable_cameras", action="store_true", default=True,
                    help="enable Kit cameras for wrist_cam/global_cam (required; default on)")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        # Cameras are required for drawer eval; launcher arg parser may reset the default.
        ap.set_defaults(enable_cameras=True)
    return ap


def _preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Contract/predicate/checkpoint checks before importing or launching the simulator."""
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
    spec = load_observation_spec(skill=SKILL)
    contract = load_dataset_contract(args.dataset, OBS_VARIANT, skill=SKILL)
    assert_predicate_parity(contract)
    assert_runtime_contract(contract, _expected_runtime_from_spec(spec))
    if contract["obs_variant"] != OBS_VARIANT:
        raise EvalContractError(
            f"drawer eval requires vision variant, dataset has {contract['obs_variant']!r}"
        )
    if args.n_demos is None:
        info = json.loads((Path(args.dataset) / "meta" / "info.json").read_text())
        n_demos = int(info.get("total_episodes", 0))
    else:
        n_demos = int(args.n_demos)
    if args.policy == "learned":
        if not args.checkpoint:
            raise EvalCliError("--checkpoint is required for --policy learned")
        checkpoint = validate_lerobot_checkpoint(args.checkpoint)
    else:
        if not args.checkpoint:
            raise EvalCliError("--checkpoint is required for --policy teacher")
        checkpoint = validate_teacher_checkpoint(args.checkpoint)
    base_mode = str(args.base_mode)
    leg_models = validate_leg_models(args.leg_models) if base_mode == "free" else None
    return {
        "cfg": cfg,
        "ev": ev,
        "episodes": episodes,
        "seed_base": seed_base,
        "parallel_envs": parallel_envs,
        "max_steps": max_steps,
        "seeds": seeds,
        "spec": spec,
        "contract": contract,
        "n_demos": n_demos,
        "checkpoint": checkpoint,
        "base_mode": base_mode,
        "leg_models": leg_models,
        "commit": args.commit or _git_commit(),
    }


def _run_after_launch(args: argparse.Namespace, ctx: Mapping[str, Any]) -> int:
    ev = ctx["ev"]
    spec = ctx["spec"]
    contract = ctx["contract"]
    seeds = ctx["seeds"]
    n_demos = ctx["n_demos"]
    deviations = [args.deviations] if args.deviations else []
    device = str(args.device or ev.get("device", "cuda:0"))
    pretrained_flag: bool | str = "n/a"
    expert_successes: int | str = args.expert_successes
    if args.policy == "learned":
        from policy.manipulation.eval.policy_loader import (
            LeRobotEvalPolicy,
            check_pretrained_backbone_log,
        )

        policy: Any = LeRobotEvalPolicy(
            ctx["checkpoint"],
            OBS_VARIANT,
            device=device,
            task=str(contract.get("task", "drawer")),
        )
        pretrained_flag = bool(policy.pretrained_backbone_loaded)
        if args.train_log:
            log_check = check_pretrained_backbone_log(args.train_log)
            if not log_check["loaded"]:
                deviations.append("train_log_missing_pretrained_backbone_evidence")
            pretrained_flag = bool(pretrained_flag and log_check["loaded"])
        else:
            deviations.append("train_log_not_provided")

    # Imported lazily: simulator modules are unavailable on CPU-only laptops.
    from policy.manipulation.eval.drawer_sim import (
        IsaacDrawerEnvAdapter,
        build_drawer_eval_env,
        build_teacher_eval_policy,
    )

    eval_cfg = {
        "parallel_envs": ctx["parallel_envs"],
        "max_episode_steps": ctx["max_steps"],
        "dt": contract["control_dt_s"],
        "seed": seeds[0],
        "device": device,
        "resolution": int(contract["image_resolution"][0]),
        "scene": contract["scene"],
        "base_mode": ctx["base_mode"],
        "leg_models": ctx["leg_models"],
    }
    state = build_drawer_eval_env(eval_cfg)
    adapter = IsaacDrawerEnvAdapter(state)
    # Snapshot the actual built env contract and abort on any mismatch with dataset metadata.
    assert_runtime_contract(contract, adapter.runtime_contract())

    if args.policy == "teacher":
        policy = build_teacher_eval_policy(state, str(ctx["checkpoint"]), device)

    algo = args.algo or ("teacher" if args.policy == "teacher" else "act")
    if ctx["base_mode"] == "free":
        deviations.extend(["base_mode=free", "leg_policy=v2_onnx"])
    cell_id = args.cell_id or f"{algo}__{OBS_VARIANT}__n{n_demos}__steps{args.steps}__{args.policy}"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    collector = None
    if args.save_videos:
        collector = VideoCollector(
            out_dir,
            cell_id,
            fps=round(float(contract["control_rate_hz"])),
            max_successes=int(ev.get("video_successes", 3)),
            max_failures=int(ev.get("video_failures", 5)),
            order=("wrist", "global"),
        )
    fall_tracker = FallTracker()

    def _on_reset(slots: list[int]) -> None:
        fall_tracker.reset_slots(slots)
        if collector is not None:
            collector.on_reset(slots)

    def _on_step(idx: int, step: int, raw: Mapping[str, Any]) -> None:
        fall_tracker.on_step(idx, step, raw)
        if collector is not None:
            collector.on_step(idx, step, raw)

    def _on_episode_end(idx: int, record: dict[str, Any]) -> None:
        fall_tracker.on_episode_end(idx, record)
        if collector is not None:
            collector.on_episode_end(idx, record)

    result = run_drawer_rollout(
        adapter,
        policy,
        seeds,
        max_episode_steps=ctx["max_steps"],
        dt=float(contract["control_dt_s"]),
        spec=spec,
        obs_variant=OBS_VARIANT,
        task="drawer",
        on_step=_on_step,
        on_episode_end=_on_episode_end,
        on_reset=_on_reset,
    )
    records = result["episodes"]
    write_drawer_episode_records_with_falls(out_dir, cell_id, records)
    n_eval = len(records)
    successes = sum(1 for r in records if r["success"])
    successes_75 = sum(1 for r in records if r.get("reached_75"))
    if collector is not None and collector.skipped:
        deviations.append(f"videos_skipped_{len(collector.skipped)}")
    params = load_strict_success()
    row = drawer_results_row(
        cell_id=cell_id,
        algo=algo,
        obs_variant=OBS_VARIANT,
        data_source=args.data_source,
        n_demos=n_demos,
        steps=args.steps,
        seed=ctx["seed_base"],
        n_eval=n_eval,
        successes=successes,
        successes_75=successes_75,
        expert_successes=expert_successes,
        env_id=contract["env_id"],
        scene=contract["scene"],
        dataset_id=contract.get("dataset_id", args.dataset),
        predicate_version=contract.get("predicate_version", "articulated_open_strict_v1"),
        predicate=predicate_description(contract),
        open_threshold=float(params["open_threshold"]),
        hold_time_s=float(params["hold_time_s"]),
        secondary_open_threshold=float(params["secondary_open_threshold"]),
        commit=ctx["commit"],
        pretrained_backbone_loaded=pretrained_flag,
        deviations="; ".join(d for d in deviations if d),
    )
    upsert_drawer_results_row(out_dir / "results.csv", row)
    fall_metrics = fall_tracker.summary(
        records, base_mode=ctx["base_mode"], leg_models=ctx["leg_models"]
    )
    summary = {
        "cell_id": cell_id,
        "row": row,
        "base_mode": ctx["base_mode"],
        "leg_models": ctx["leg_models"],
        "fall_metrics": fall_metrics,
        "seeds": seeds,
        "episodes": records,
        "contract": {k: contract.get(k) for k in (
            "env_id", "scene", "camera_mode", "camera_sensors", "image_resolution", "control_rate_hz",
            "control_dt_s", "obs_variant", "dataset_id", "predicate_version", "predicate", "fps",
        )},
        "videos": collector.written if collector is not None else [],
        "videos_skipped": collector.skipped if collector is not None else [],
    }
    (out_dir / cell_id / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({
        "cell_id": cell_id,
        "successes": successes,
        "n_eval": n_eval,
        "reached_75": successes_75,
        "wilson_lo": row["wilson_lo"],
        "wilson_hi": row["wilson_hi"],
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre_parser = build_parser(add_launcher=False)
    pre_args, _unknown = pre_parser.parse_known_args(argv)
    ctx = _preflight(pre_args)
    try:
        parser = build_parser(add_launcher=True)
    except Exception as exc:
        raise EvalCliError(f"Isaac Sim launcher unavailable: {exc}") from exc
    args = parser.parse_args(argv)
    args.enable_cameras = True  # drawer camera rig requires Kit cameras
    # Kit app MUST start before any isaaclab.envs/sim module is imported or constructed.
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    try:
        return _run_after_launch(args, ctx)
    except BaseException:  # noqa: BLE001 - preserve traceback before Kit app.close() swallows it
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            app.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EvalContractError, EvalCliError) as exc:
        print(f"[eval] ABORT: {exc}", file=sys.stderr)
        sys.exit(1)
