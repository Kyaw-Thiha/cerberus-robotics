#!/usr/bin/env python3
"""DART-noise pick-and-place scripted demo recorder branch (reuses the Arena/Q4 scripted recorder).

Record mode adds Gaussian noise to the executed 6-D pose action, stores the clean expert action as the
``actions`` label, widens the cube/plate layout ranges, and stamps noise/layout metadata on the dataset.
Check mode runs the same noisy expert for N episodes and reports strict-predicate success so a noise level
with success >= 0.9 can be chosen. The launcher mode is the q4-compatible subprocess entry that patches
``arena_mimic_go2_arx5``/``q4_run`` from outside (no edits to the recorder). Simulator paths are
UNTESTED IN SIMULATOR on CPU; pure helpers are CPU-tested.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as _emb
from policy.manipulation.datasets.schema import validate_manifest
from policy.manipulation.eval.harness import wilson_interval

DEFAULT_CONFIG = REPO_ROOT / "configs/pick_place_demos.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "data/demos/pick_place_dart"
DEFAULT_HDF5_NAME = "pick_place_dart.hdf5"
Q4_RUNNER_PATH = REPO_ROOT / "docs/arena_spike/q4/q4_run.py"
DEFAULT_N_DEMOS = 200
DEFAULT_CHECK_EPISODES = 50
DEFAULT_HEALTH_MIN_RATE = 0.9
NOISE_ACTION_DIMS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
_LAYOUT_RANGE_NAMES = (
    "PICK_X_RANGE",
    "PICK_Y_RANGE",
    "PLATE_X_RANGE",
    "PLATE_Y_RANGE",
)
DEFAULT_LAYOUT_RANGES = {
    name: (float(getattr(_emb, name)[0]), float(getattr(_emb, name)[1]))
    for name in _LAYOUT_RANGE_NAMES
}


# ---------------------------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------------------------
def add_action_noise(action: Any, noise_std: float, rng: np.random.Generator) -> Any:
    """Return ``action`` with N(0, noise_std) added to the first 6 (pose-delta) dims; gripper unchanged."""
    std = float(noise_std)
    if not math.isfinite(std) or std < 0.0:
        raise ValueError(f"noise_std must be finite and >= 0, got {noise_std!r}")
    is_torch = hasattr(action, "detach") and hasattr(action, "device")
    if is_torch:
        arr = action.detach().cpu().numpy()
    else:
        arr = np.asarray(action)
    if arr.ndim < 1 or arr.shape[-1] < len(NOISE_ACTION_DIMS) + 1:
        raise ValueError(f"action must have last dim >= 7, got shape {arr.shape}")
    out = arr.astype(np.float64, copy=True)
    if std > 0.0:
        out[..., list(NOISE_ACTION_DIMS)] += rng.normal(
            0.0, std, size=arr.shape[:-1] + (len(NOISE_ACTION_DIMS),)
        )
    if is_torch:
        import torch

        return torch.as_tensor(out, device=action.device, dtype=action.dtype)
    return out.astype(arr.dtype, copy=False)


def jittered_layout_ranges(
    layout_jitter_cube_m: float, layout_jitter_plate_m: float
) -> dict[str, tuple[float, float]]:
    """Expand the recorder's default cube/plate ranges by the two jitter half-widths (metres)."""
    cube = float(layout_jitter_cube_m)
    plate = float(layout_jitter_plate_m)
    for name, value in (("layout_jitter_cube_m", cube), ("layout_jitter_plate_m", plate)):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return {
        "PICK_X_RANGE": (
            DEFAULT_LAYOUT_RANGES["PICK_X_RANGE"][0] - cube,
            DEFAULT_LAYOUT_RANGES["PICK_X_RANGE"][1] + cube,
        ),
        "PICK_Y_RANGE": (
            DEFAULT_LAYOUT_RANGES["PICK_Y_RANGE"][0] - cube,
            DEFAULT_LAYOUT_RANGES["PICK_Y_RANGE"][1] + cube,
        ),
        "PLATE_X_RANGE": (
            DEFAULT_LAYOUT_RANGES["PLATE_X_RANGE"][0] - plate,
            DEFAULT_LAYOUT_RANGES["PLATE_X_RANGE"][1] + plate,
        ),
        "PLATE_Y_RANGE": (
            DEFAULT_LAYOUT_RANGES["PLATE_Y_RANGE"][0] - plate,
            DEFAULT_LAYOUT_RANGES["PLATE_Y_RANGE"][1] + plate,
        ),
    }


def apply_layout_jitter(
    layout_jitter_cube_m: float, layout_jitter_plate_m: float
) -> dict[str, tuple[float, float]]:
    """Patch the Arena embodiment module's PoseRange globals read by ``kitchen_geometry``."""
    ranges = jittered_layout_ranges(layout_jitter_cube_m, layout_jitter_plate_m)
    for name, values in ranges.items():
        setattr(_emb, name, values)
    return ranges


class DartEnvProxy:
    """Env proxy that executes a noisy action while the recorder stores the clean expert action label."""

    _OWN = {
        "_env",
        "_noise_std",
        "_rng",
        "_clean_action",
        "_executed_action",
        "step",
    }

    def __init__(self, env: Any, *, noise_std: float, rng: np.random.Generator) -> None:
        std = float(noise_std)
        if not math.isfinite(std) or std < 0.0:
            raise ValueError(f"noise_std must be finite and >= 0, got {noise_std!r}")
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_noise_std", std)
        object.__setattr__(self, "_rng", rng)
        object.__setattr__(self, "_clean_action", None)
        object.__setattr__(self, "_executed_action", None)
        self._patch_recorder_actions()

    @property
    def unwrapped(self) -> DartEnvProxy:
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._env, name, value)

    def _patch_recorder_actions(self) -> None:
        """Make the pre-step actions recorder see the clean label while the env steps the noisy action."""
        env = self._env
        recorder_manager = getattr(env, "recorder_manager", None)
        original_record_pre_step = getattr(recorder_manager, "record_pre_step", None)
        if recorder_manager is None or not callable(original_record_pre_step):
            return
        action_manager = getattr(env, "action_manager", None)

        def record_pre_step_with_clean_label() -> Any:
            buf = getattr(action_manager, "_action", None) if action_manager is not None else None
            clean = self._clean_action
            if clean is None or buf is None:
                return original_record_pre_step()
            saved = buf.clone() if hasattr(buf, "clone") else np.array(buf, copy=True)
            try:
                if hasattr(buf, "to") and hasattr(clean, "to"):
                    buf[...] = clean.to(device=buf.device, dtype=buf.dtype)
                else:
                    buf[...] = clean
                return original_record_pre_step()
            finally:
                buf[...] = saved

        recorder_manager.record_pre_step = record_pre_step_with_clean_label

    def step(self, action: Any) -> Any:
        clean = action
        noisy = add_action_noise(clean, self._noise_std, self._rng)
        object.__setattr__(self, "_clean_action", clean)
        object.__setattr__(self, "_executed_action", noisy)
        return self._env.step(noisy)


def dart_metadata(
    *,
    noise_std: float,
    layout_jitter_cube_m: float,
    layout_jitter_plate_m: float,
    seed: int,
    n_demos: int | None = None,
) -> dict[str, Any]:
    ranges = jittered_layout_ranges(layout_jitter_cube_m, layout_jitter_plate_m)
    meta: dict[str, Any] = {
        "data_source": "scripted",
        "variant": "dart_noise",
        "action_label": "expert_clean",
        "action_executed": "expert_clean_plus_gaussian_noise",
        "noise_std": float(noise_std),
        "noise_dims": list(NOISE_ACTION_DIMS),
        "layout_jitter_cube_m": float(layout_jitter_cube_m),
        "layout_jitter_plate_m": float(layout_jitter_plate_m),
        "layout_ranges": {name: list(values) for name, values in ranges.items()},
        "seed": int(seed),
        "strict_place_flow": True,
    }
    if n_demos is not None:
        meta["n_demos"] = int(n_demos)
    return meta


def _open_h5_default():
    import h5py

    return h5py.File


def stamp_dart_metadata(
    dataset_path: str | Path | None,
    manifest_path: str | Path | None,
    metadata: dict[str, Any],
    *,
    open_h5: Any = None,
) -> dict[str, Any]:
    """Attach noise_std/layout jitter metadata to every HDF5 episode/root and to the dataset manifest."""
    path = Path(dataset_path) if dataset_path is not None else None
    stamped = 0
    root_stamped = False
    if path is not None and path.is_file():
        opener = _open_h5_default() if open_h5 is None else open_h5
        with opener(path, "a") as fh:
            attrs = fh.attrs
            attrs["data_source"] = str(metadata["data_source"])
            attrs["noise_std"] = float(metadata["noise_std"])
            attrs["layout_jitter_cube_m"] = float(metadata["layout_jitter_cube_m"])
            attrs["layout_jitter_plate_m"] = float(metadata["layout_jitter_plate_m"])
            attrs["dart_metadata"] = json.dumps(metadata, sort_keys=True)
            root_stamped = True
            if "data" in fh:
                data = fh["data"]
                for key in data:
                    episode = data[key]
                    ep_attrs = getattr(episode, "attrs", None)
                    if ep_attrs is None:
                        continue
                    ep_attrs["data_source"] = str(metadata["data_source"])
                    ep_attrs["noise_std"] = float(metadata["noise_std"])
                    ep_attrs["layout_jitter_cube_m"] = float(metadata["layout_jitter_cube_m"])
                    ep_attrs["layout_jitter_plate_m"] = float(metadata["layout_jitter_plate_m"])
                    ep_attrs["dart_metadata"] = json.dumps(metadata, sort_keys=True)
                    stamped += 1
    manifest_updated = False
    if manifest_path is not None and Path(manifest_path).is_file():
        mpath = Path(manifest_path)
        doc = yaml.safe_load(mpath.read_text(encoding="utf-8")) or {}
        if not isinstance(doc, dict):
            raise ValueError(f"manifest {mpath} is not a mapping")
        doc["noise_std"] = float(metadata["noise_std"])
        doc["layout_jitter_cube_m"] = float(metadata["layout_jitter_cube_m"])
        doc["layout_jitter_plate_m"] = float(metadata["layout_jitter_plate_m"])
        doc["data_source_metadata"] = metadata
        validate_manifest(doc)
        mpath.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
        manifest_updated = True
    return {
        "episodes_stamped": stamped,
        "root_stamped": root_stamped,
        "manifest_updated": manifest_updated,
    }


def summarize_check(
    report: dict[str, Any] | None,
    trace_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    n_episodes: int,
    noise_std: float,
    layout_jitter_cube_m: float,
    layout_jitter_plate_m: float,
    seed: int,
    threshold: float = DEFAULT_HEALTH_MIN_RATE,
) -> dict[str, Any]:
    """Strict-predicate success summary for a noisy-expert check shard."""
    import collect_scripted_demos as csd

    attempts = csd._report_attempts(report) if isinstance(report, dict) else None
    attempts = list(attempts or [])
    evaluated = (
        csd.evaluate_shard_report(report or {}, trace_rows, cfg)
        if report is not None
        else {"success_attempts": [], "accepted_positions": [], "rejected": [], "scores": []}
    )
    attempts_run = len(attempts)
    n_used = attempts_run if attempts_run > 0 else int(n_episodes)
    strict_successes = len(evaluated["accepted_positions"])
    rate = float(strict_successes) / float(n_used) if n_used > 0 else 0.0
    lo, hi = wilson_interval(strict_successes, n_used) if n_used > 0 else (0.0, 1.0)
    return {
        "schema": "cerberus.pick_place_dart.check/1",
        "noise_std": float(noise_std),
        "layout_jitter_cube_m": float(layout_jitter_cube_m),
        "layout_jitter_plate_m": float(layout_jitter_plate_m),
        "seed": int(seed),
        "n_episodes_target": int(n_episodes),
        "attempts_run": attempts_run,
        "complete": bool(attempts_run == int(n_episodes)),
        "recorder_successes": len(evaluated["success_attempts"]),
        "strict_successes": strict_successes,
        "strict_success_rate": rate,
        "wilson95_strict": [float(lo), float(hi)],
        "threshold": float(threshold),
        "meets_threshold": bool(rate >= float(threshold) and attempts_run > 0),
        "strict_predicate": "pick_place strict predicate (scripts/collect_scripted_demos.py evaluate_shard_report)",
        "rejected": evaluated.get("rejected", []),
    }


# ---------------------------------------------------------------------------------------------------------
# q4-run launcher mode (in-process monkeypatch, run by the box/Kit python)
# ---------------------------------------------------------------------------------------------------------
def _load_q4_runner():
    q4_dir = Q4_RUNNER_PATH.parent
    if str(q4_dir) not in sys.path:
        sys.path.insert(0, str(q4_dir))
    name = "_q4_run_dart"
    spec = importlib.util.spec_from_file_location(name, Q4_RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load q4 runner from {Q4_RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _launcher_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--spec-json", required=True)
    ap.add_argument("--attempts", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pick-kind", default="arena")
    ap.add_argument("--procedure", default=None)
    args, extra = ap.parse_known_args(argv)
    if extra:
        raise SystemExit(f"unexpected launcher args: {extra}")
    spec = json.loads(args.spec_json or "{}")
    noise_std = float(spec.get("dart_noise_std", 0.0))
    cube_j = float(spec.get("layout_jitter_cube_m", 0.0))
    plate_j = float(spec.get("layout_jitter_plate_m", 0.0))
    seed = int(spec.get("seed", 1))
    ranges = apply_layout_jitter(cube_j, plate_j)

    import gymnasium as gym

    rng = np.random.default_rng(seed)
    original_make = gym.make

    def make_dart_env(*a: Any, **k: Any) -> DartEnvProxy:
        env = original_make(*a, **k)
        inner = getattr(env, "unwrapped", env)
        return DartEnvProxy(inner, noise_std=noise_std, rng=rng)

    gym.make = make_dart_env
    print(
        f"[dart] launcher noise_std={noise_std} layout_jitter_cube_m={cube_j} "
        f"layout_jitter_plate_m={plate_j} seed={seed} ranges={json.dumps(ranges)}",
        flush=True,
    )
    q4 = _load_q4_runner()
    q4_spec = {
        key: value
        for key, value in spec.items()
        if key not in ("dart_noise_std", "layout_jitter_cube_m", "layout_jitter_plate_m")
    }
    q4_argv = [
        "--variant",
        args.variant,
        "--spec-json",
        json.dumps(q4_spec, sort_keys=True, separators=(",", ":")),
        "--attempts",
        str(int(args.attempts)),
        "--out-dir",
        args.out_dir,
        "--pick-kind",
        args.pick_kind,
    ]
    if args.procedure is not None:
        q4_argv += ["--procedure", args.procedure]
    return int(q4.main(q4_argv))


# ---------------------------------------------------------------------------------------------------------
# Record / check CLI (orchestrates the existing collect_scripted_demos.py pipeline)
# ---------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _dart_spec_patch(csd: Any, dart_fields: dict[str, Any]):
    original = csd.build_place_spec

    def build_place_spec_with_dart(cfg: dict[str, Any], *, grasp_yaw_deg: float | None = None):
        spec = original(cfg, grasp_yaw_deg=grasp_yaw_deg)
        spec.update(dart_fields)
        return spec

    csd.build_place_spec = build_place_spec_with_dart
    try:
        yield
    finally:
        csd.build_place_spec = original


def _load_csd():
    import collect_scripted_demos as csd

    return csd


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("record", "check"), default="record")
    p.add_argument("--out-dir", default=None, help=f"output directory (default: {DEFAULT_OUT_DIR})")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--n_demos", "--n-demos", dest="n_demos", type=int, default=DEFAULT_N_DEMOS)
    p.add_argument("--n_episodes", "--n-episodes", dest="n_episodes", type=int, default=DEFAULT_CHECK_EPISODES)
    p.add_argument("--noise_std", "--noise-std", dest="noise_std", type=float, default=0.0)
    p.add_argument(
        "--layout_jitter_cube_m",
        "--layout-jitter-cube-m",
        dest="layout_jitter_cube_m",
        type=float,
        default=0.0,
    )
    p.add_argument(
        "--layout_jitter_plate_m",
        "--layout-jitter-plate-m",
        dest="layout_jitter_plate_m",
        type=float,
        default=0.0,
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--python", default=None)
    p.add_argument("--created-with", default="record_pick_place_dart.py")
    p.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if int(args.n_demos) < 1:
        raise ValueError(f"--n_demos must be >= 1, got {args.n_demos}")
    if int(args.n_episodes) < 1:
        raise ValueError(f"--n_episodes must be >= 1, got {args.n_episodes}")
    if not math.isfinite(float(args.noise_std)) or float(args.noise_std) < 0.0:
        raise ValueError(f"--noise_std must be finite and >= 0, got {args.noise_std}")
    for name in ("layout_jitter_cube_m", "layout_jitter_plate_m"):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"--{name} must be finite and >= 0, got {value!r}")
    if args.seed is not None and int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")


def _load_work_cfg(csd: Any, args: argparse.Namespace) -> tuple[dict[str, Any], Path, int]:
    cfg = copy.deepcopy(csd.load_demos_config(csd.resolve_path(args.config)))
    cfg["data_source"] = "scripted"
    cfg["hdf5_name"] = DEFAULT_HDF5_NAME
    cfg["manifest_name"] = "manifest.yaml"
    cfg["state_name"] = "collection_state.json"
    cfg["recorder"]["launcher_script"] = str(Path(__file__).resolve())
    out_root = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR
    seed = int(args.seed) if args.seed is not None else int(cfg["recorder"].get("seed", 1))
    return cfg, out_root, seed


def _dart_fields(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    return {
        "dart_noise_std": float(args.noise_std),
        "layout_jitter_cube_m": float(args.layout_jitter_cube_m),
        "layout_jitter_plate_m": float(args.layout_jitter_plate_m),
        "seed": int(seed),
    }


def _record_mode(args: argparse.Namespace) -> int:
    csd = _load_csd()
    cfg, out_root, seed = _load_work_cfg(csd, args)
    fields = _dart_fields(args, seed)
    with _dart_spec_patch(csd, fields):
        if args.dry_run:
            plan = csd.dry_run_plan(cfg, int(args.n_demos), out_root, python=args.python)
            payload = {
                "schema": "cerberus.pick_place_dart.record_plan/1",
                "status": "DRY_RUN",
                "label": "NOT RUN",
                "mode": "record",
                "n_demos": int(args.n_demos),
                "noise_std": float(args.noise_std),
                "layout_jitter_cube_m": float(args.layout_jitter_cube_m),
                "layout_jitter_plate_m": float(args.layout_jitter_plate_m),
                "seed": seed,
                "out_dir": str(out_root),
                "hdf5_path": str(out_root / cfg["hdf5_name"]),
                "env": {"CERBERUS_STRICT_PLACE_FLOW": "1"},
                "layout_ranges": {
                    k: list(v)
                    for k, v in jittered_layout_ranges(
                        args.layout_jitter_cube_m, args.layout_jitter_plate_m
                    ).items()
                },
                "collection_plan": plan,
            }
            print(json.dumps(payload, indent=2, sort_keys=True, default=str))
            return 0
        os.environ["CERBERUS_STRICT_PLACE_FLOW"] = "1"
        summary = csd.run_collection(
            cfg,
            int(args.n_demos),
            out_root,
            created_with=str(args.created_with),
            python=args.python,
        )
    metadata = dart_metadata(
        noise_std=args.noise_std,
        layout_jitter_cube_m=args.layout_jitter_cube_m,
        layout_jitter_plate_m=args.layout_jitter_plate_m,
        seed=seed,
        n_demos=int(args.n_demos),
    )
    metadata["recorded_episodes"] = int(summary["n_episodes"])
    dataset_path = summary.get("dataset_path") or str(out_root / cfg["hdf5_name"])
    manifest_path = summary.get("manifest_path")
    stamped = stamp_dart_metadata(dataset_path, manifest_path, metadata)
    meta_path = out_root / "dart_metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result = {
        "schema": "cerberus.pick_place_dart.record/1",
        "status": summary["status"],
        "mode": "record",
        "summary": summary,
        "dart_metadata": metadata,
        "metadata_stamp": stamped,
        "metadata_path": str(meta_path),
    }
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if int(summary["n_episodes"]) >= int(args.n_demos) else 1


def _check_mode(args: argparse.Namespace) -> int:
    csd = _load_csd()
    cfg, out_root, seed = _load_work_cfg(csd, args)
    fields = _dart_fields(args, seed)
    check_root = out_root / "checks" / f"noise_{float(args.noise_std):g}_seed_{seed}"
    shard_dir = check_root / "shard_000"
    with _dart_spec_patch(csd, fields):
        q4_cmd = csd.build_q4_command(
            cfg, int(args.n_episodes), shard_dir, python=args.python
        )
        launch_cmd = csd.build_launch_command(cfg, q4_cmd)
        spec = csd.build_place_spec(cfg)
    if args.dry_run:
        payload = {
            "schema": "cerberus.pick_place_dart.check_plan/1",
            "status": "DRY_RUN",
            "label": "NOT RUN",
            "mode": "check",
            "n_episodes": int(args.n_episodes),
            "noise_std": float(args.noise_std),
            "layout_jitter_cube_m": float(args.layout_jitter_cube_m),
            "layout_jitter_plate_m": float(args.layout_jitter_plate_m),
            "seed": seed,
            "check_dir": str(check_root),
            "shard_dir": str(shard_dir),
            "env": {"CERBERUS_STRICT_PLACE_FLOW": "1"},
            "spec": spec,
            "q4_command": q4_cmd,
            "launch_command": launch_cmd,
        }
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0
    shard_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CERBERUS_STRICT_PLACE_FLOW"] = "1"
    proc = subprocess.run(
        launch_cmd, env=csd.launch_env(cfg), check=False
    )
    report = csd.read_report(shard_dir / "report.json")
    trace = csd.read_trace_rows(shard_dir / "trace.jsonl")
    result = summarize_check(
        report,
        trace,
        cfg,
        n_episodes=int(args.n_episodes),
        noise_std=args.noise_std,
        layout_jitter_cube_m=args.layout_jitter_cube_m,
        layout_jitter_plate_m=args.layout_jitter_plate_m,
        seed=seed,
    )
    result.update(
        {
            "status": "MEASURED" if proc.returncode == 0 and report else "FAILED",
            "launch_returncode": int(proc.returncode),
            "check_dir": str(check_root),
            "shard_dir": str(shard_dir),
        }
    )
    out_path = check_root / "check_result.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if int(proc.returncode) == 0 else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--variant" in argv and "--spec-json" in argv and "--out-dir" in argv:
        return _launcher_main(argv)
    args = build_parser().parse_args(argv)
    validate_args(args)
    if args.mode == "check":
        return _check_mode(args)
    return _record_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
