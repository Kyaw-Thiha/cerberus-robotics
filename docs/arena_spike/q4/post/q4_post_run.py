#!/usr/bin/env python3
"""Box-side step runner for PLAN Rung 4's second half: seed -> annotate -> generate -> convert.

Launched by ``docs/arena_spike/q4/post/q4_post_acceptance.sh`` inside the image, one step per call. Every Kit step
goes through ``docs/arena_spike/q3/q3_launch.py::launch_with_crash_retry`` (the same startup-crash retry the ladder
uses): this process is the launcher, a child of itself (``--worker``) is the Kit launch, so a startup crash is
retried without re-running the step's bookkeeping.

Steps and where they come from:

* ``seed``     -- ``q4_run.py --variant POST_SEED`` at the committed spec, 10 attempts, successes exported to
                  ``demos.hdf5``. This is the real Arena record path; ``demos.hdf5`` is written by the recorder's
                  own ``ActionStateRecorderManagerCfg`` (EXPORT_SUCCEEDED_ONLY). The recorder argv comes from
                  ``q4_run._recorder_args`` (imported, not copied); the run itself is ``q4_run.py``.
* ``annotate`` -- the recorder's in-process port of Lab's ``annotate_demos.py`` auto mode (``--engine inprocess``),
                  with two runtime shims this module adds and logs:
                    (1) the committed physics overrides, via ``q4_physics.apply_physics_overrides`` before
                        ``gym.make`` and ``install_runtime_physics`` after it -- the same two calls ``q4_run.py``
                        makes, so replay runs in the physics the demos were recorded in;
                    (2) ``env.reset_to(..., env_ids=None)`` -> an explicit id tensor, because Lab 3.0 normalises
                        None to ``slice(None)`` (``manager_based_env.py:463-493``) and Arena's
                        ``ResetBackgroundPhysics`` rejects a slice (``isaaclab_arena/terms/events.py:191``).
* ``generate`` -- Lab's ``generate_dataset.py`` through the Arena interop callback, with the reset-safe factory from
                  ``post/q4_reset_env.py`` swapped into ``--external_environment_class_path`` (bare ``env.reset()``
                  at ``generate_dataset.py:162`` would otherwise hit the same slice bug).
* ``convert``  -- ``post/hdf5_to_lerobot.py`` on the generated HDF5 (direct v3.0 writer; ``lerobot`` is absent from
                  the image, ``docs/arena_mimic_check.md:564``).
* ``version``  -- ``post/lerobot_version.py`` (records which codebase version the target needs).

Usage (inside the image, cwd=/workspace/cerberus):
    /isaac-sim/python.sh docs/arena_spike/q4/post/q4_post_run.py --step seed \
        --config /workspace/cerberus-data/s17/q4/committed_config.json \
        --data-dir /workspace/cerberus-data/s17/q4/post [...]

Exit codes: 0 step passed; 1 step failed; 2 bad arguments / committed config not passed; 3 Kit startup crash x3.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

POST = Path(__file__).resolve().parent
REPO = POST.parents[3]
Q4 = POST.parent
Q3 = REPO / "docs" / "arena_spike" / "q3"
for _p in (str(REPO), str(Q4), str(Q3), str(POST)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

KIT_STEPS = ("seed", "annotate", "generate")
# INFERRED from EST_H in q4_ladder_driver.py:49 (pipeline 0.07 h per 3-trial variant) and the W2a run lengths
# (10 scripted attempts, 7/10 annotated, 20 generated in 155 attempts). Only used to refuse a launch that cannot fit.
EST_H = {"seed": 0.25, "annotate": 0.25, "generate": 0.60, "convert": 0.03, "version": 0.01}
TIMEOUT_S = {"seed": 1800.0, "annotate": 2400.0, "generate": 5400.0}
RESET_SAFE_ENV = "docs.arena_spike.q4.post.q4_reset_env:PostResetSafeEnvironment"


# ---------------------------------------------------------------------------------------------------------
# Committed config -> recorder / runner arguments
# ---------------------------------------------------------------------------------------------------------
def load_committed(config_path: str | Path) -> dict:
    """The committed variant spec from ``committed_config.json`` (``q4_ladder_driver.write_acceptance``)."""
    doc = json.loads(Path(config_path).read_text())
    if not doc.get("passed"):
        raise SystemExit(f"committed_config {config_path} says passed={doc.get('passed')!r}: "
                         "post-acceptance must not run unless acceptance passed (5 of 10 HELD)")
    spec = doc.get("spec")
    if not isinstance(spec, dict) or not spec:
        raise SystemExit(f"committed_config {config_path} has no spec")
    return spec


def runtime_spec(spec: dict) -> dict:
    """Strip driver-only keys exactly as the runner does (``q4_specs.runtime_spec``)."""
    import q4_specs

    return q4_specs.runtime_spec(dict(spec))


def seed_dir(data_dir: str | Path) -> Path:
    return Path(data_dir) / "seed"


def recorder_argv(spec: dict, attempts: int, out_dir: str | Path) -> list[str]:
    """The recorder argv ``q4_run.py`` will build for this spec -- through its own function, never a copy."""
    import q4_run

    class _Args:
        pass

    args = _Args()
    args.attempts = attempts
    args.out_dir = str(out_dir)
    args.pick_kind = "arena"
    return q4_run._recorder_args(args, runtime_spec(spec))


def seed_argv(spec: dict, attempts: int, out_dir: str | Path) -> list[str]:
    """The exact ``q4_run.py`` command for the seed demos (physics overrides live inside that runner)."""
    return [sys.executable, str(Q4 / "q4_run.py"), "--variant", "POST_SEED",
            "--spec-json", json.dumps(runtime_spec(spec)), "--attempts", str(attempts),
            "--out-dir", str(out_dir)]


def annotate_argv(spec: dict, config: dict) -> list[str]:
    """Recorder argv for the in-process annotate port (no lab_command: ``--engine inprocess``)."""
    return ["annotate", "--headless", "--overwrite", "--num_envs", "1",
            "--input_file", str(Path(config["seed_dir"]) / "demos.hdf5"),
            "--output_file", str(Path(config["annotated_dir"]) / "demos.hdf5"),
            "--engine", "inprocess", "--report", str(Path(config["annotated_dir"]) / "report.json")]


def generate_argv(config: dict) -> list[str]:
    argv = ["generate", "--headless", "--num_envs", "4",
            "--input_file", str(Path(config["annotated_dir"]) / "demos.hdf5"),
            "--output_file", str(Path(config["generated_dir"]) / "demos.hdf5"),
            "--generation_num_trials", str(config["generation_trials"]),
            "--min_generated", str(config["generation_trials"]),
            "--accept_timeout", "--overwrite",
            "--timeout_s", str(config["timeout_s"]),
            "--report", str(Path(config["generated_dir"]) / "report.json")]
    if config.get("arena_root"):
        argv += ["--arena_root", str(config["arena_root"])]
    return argv


# ---------------------------------------------------------------------------------------------------------
# Runtime shims (importable on the laptop; each takes its heavy dependency inside)
# ---------------------------------------------------------------------------------------------------------
def env_ids_for(env, env_ids=None, arange=None):
    """``None``/``slice`` -> explicit id sequence on the env's device; anything else passes through.

    Lab 3.0 turns a missing ``env_ids`` into ``slice(None)`` (``manager_based_env.py:463-493``) and Arena's
    ``ResetBackgroundPhysics`` rejects it (``isaaclab_arena/terms/events.py:191``). ``arange`` is injectable so the
    laptop can test this without torch.
    """
    base = getattr(env, "unwrapped", env)
    if not isinstance(env_ids, slice) and env_ids is not None:
        return env_ids
    if arange is None:
        import torch

        arange = lambda n, **kw: torch.arange(n, dtype=torch.long, **kw)
    ids = arange(int(base.num_envs), device=base.device)
    return ids if env_ids is None else ids[env_ids]


def install_reset_to_shim(env, arange=None) -> bool:
    """Instance-level shim; returns True when installed (the annotate path calls ``env.reset_to(..., None)``)."""
    if getattr(env, "q4_reset_to_shim", False):
        return False
    original = env.reset_to

    def _reset_to(state, env_ids=None, *args, **kwargs):
        return original(state, env_ids_for(env, env_ids, arange), *args, **kwargs)

    env.reset_to = _reset_to
    env.q4_reset_to_shim = True
    return True


def install_physics_hooks(spec: dict, report: dict) -> None:
    """Patch the recorder for this process: physics overrides before make, runtime install + reset shim after."""
    import gymnasium as gym
    import q4_physics

    import scripts.arena_mimic_go2_arx5 as rec

    asset = q4_physics.asset_for(spec) if spec else ""
    if asset:
        os.environ["CERBERUS_GO2_ARX5_USD"] = asset
        os.environ["CERBERUS_FUSED_USD"] = asset
    report["asset"] = asset
    report["applied"] = {}
    report["runtime"] = {}
    original_compose = rec._compose_env

    def compose_with_q4(rec_args, mimic):
        name, env_cfg, env_kwargs = original_compose(rec_args, mimic)
        report["applied"] = q4_physics.apply_physics_overrides(env_cfg, spec)
        print(f"[post] overrides applied: {json.dumps(report['applied'])[:800]}", flush=True)
        return name, env_cfg, env_kwargs

    rec._compose_env = compose_with_q4

    original_make = gym.make

    def make_with_install(*a, **k):
        wrapped = original_make(*a, **k)
        env = wrapped.unwrapped
        report["runtime"] = q4_physics.install_runtime_physics(env, spec)
        report["reset_to_shim"] = install_reset_to_shim(env)
        return wrapped

    gym.make = make_with_install
    rec.TRACE_META = {"procedure": "pick_pipeline", "variant": "POST_ANNOTATE",
                      "hold_mode": str(spec.get("hold", "as_run"))}


def finish_with_step_doc(rec, step_out: Path, doc: dict, artifact: Path, min_demos: int) -> None:
    """The recorder hard-exits (``_finish`` -> ``os._exit``), so the step document must be written *there*.

    Wraps ``rec._finish``: writes ``step_out/step.json`` with the HDF5 summary, then exits 0 only when the recorder
    passed and the file has at least ``min_demos`` demos.
    """
    original = rec._finish

    def finish(code):
        final = 1
        try:
            demos = hdf5_summary(artifact)
            ok = int(code or 0) == 0 and int(demos.get("num_demos", 0)) >= min_demos
            doc.update(returncode=int(code or 0), demos=demos, ok=ok)
            _write_json(step_out / "step.json", doc)
            final = 0 if ok else 1
        except BaseException:  # noqa: BLE001 - never block the exit
            traceback.print_exc()
        finally:
            original(final)

    rec._finish = finish


def install_reset_safe_generate(report: dict) -> None:
    """Point Lab's ``--external_environment_class_path`` at the reset-safe factory (``post/q4_reset_env.py``)."""
    import scripts.arena_mimic_go2_arx5 as rec

    original = rec.lab_command

    def lab_command_with_reset_safe(args, stage):
        cmd = original(args, stage)
        if stage == "generate" and "--external_environment_class_path" in cmd:
            index = cmd.index("--external_environment_class_path")
            cmd[index + 1] = RESET_SAFE_ENV
            report["external_environment_class_path"] = RESET_SAFE_ENV
        return cmd

    rec.lab_command = lab_command_with_reset_safe


# ---------------------------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------------------------
def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def hdf5_summary(path: Path) -> dict:
    """Demo count, per-demo sample count and success flags, env_name -- read straight from the file."""
    try:
        import h5py
    except ImportError as exc:
        return {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}
    if not path.is_file():
        return {"path": str(path), "error": "missing"}
    with h5py.File(path, "r") as f:
        data = f["data"]
        names = sorted((k for k in data if k.startswith("demo")),
                       key=lambda k: (0, int(k.rsplit("_", 1)[-1])) if k.rsplit("_", 1)[-1].isdigit() else (1, k))
        try:
            env_args = json.loads(data.attrs.get("env_args", "{}"))
        except (TypeError, ValueError):
            env_args = {}
        return {"path": str(path), "bytes": path.stat().st_size, "num_demos": len(names), "demos": names,
                "num_samples": [int(data[k].attrs.get("num_samples", 0)) for k in names],
                "success": [bool(data[k].attrs.get("success", False)) for k in names], "env_args": env_args}


def worker(step: str, args) -> int:
    config = {"seed_dir": seed_dir(args.data_dir), "annotated_dir": Path(args.data_dir) / "annotated",
              "generated_dir": Path(args.data_dir) / "generated", "generation_trials": args.generation_trials,
              "timeout_s": args.timeout_s, "arena_root": args.arena_root}
    spec = load_committed(args.config)
    step_out = Path(args.data_dir) / step
    step_out.mkdir(parents=True, exist_ok=True)
    doc: dict = {"step": step, "committed_config": str(args.config), "spec": spec}
    try:
        if step == "seed":
            config["seed_dir"].mkdir(parents=True, exist_ok=True)
            spec_seed = dict(spec)
            spec_seed["stills"] = False  # demos do not need stills; cameras cost VRAM (logged decision)
            doc["recorder_argv"] = recorder_argv(spec_seed, args.attempts, config["seed_dir"])
            cmd = seed_argv(spec_seed, args.attempts, config["seed_dir"])
            doc["cmd"] = cmd
            with (step_out / "seed.log").open("w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout_s,
                                    check=False).returncode
            doc["returncode"] = rc
            doc["demos"] = hdf5_summary(config["seed_dir"] / "demos.hdf5")
            _write_json(step_out / "step.json", doc)
            return 0 if rc == 0 and doc["demos"].get("num_demos", 0) > 0 else 1

        if step == "annotate":
            install_physics_hooks(spec, doc)
            import scripts.arena_mimic_go2_arx5 as rec

            argv = annotate_argv(spec, config)
            argv[argv.index("--report") + 1] = str(step_out / "report.json")
            doc["argv"] = argv
            finish_with_step_doc(rec, step_out, doc, config["annotated_dir"] / "demos.hdf5", 1)
            rc = rec.main(argv)  # never returns: _finish hard-exits (see finish_with_step_doc)
            return 0 if rc in (0, None) else 1

        if step == "generate":
            install_reset_safe_generate(doc)
            import scripts.arena_mimic_go2_arx5 as rec

            argv = generate_argv(config)
            doc["argv"] = argv
            finish_with_step_doc(rec, step_out, doc, config["generated_dir"] / "demos.hdf5",
                                 config["generation_trials"])
            rc = rec.main(argv)  # never returns: _finish hard-exits
            return 0 if rc in (0, None) else 1

        if step == "convert":
            from hdf5_to_lerobot import main as convert_main

            generated = config["generated_dir"] / "demos.hdf5"
            argv = ["--hdf5", str(generated), "--out-dir", str(Path(args.data_dir) / "lerobot"),
                    "--repo-id", args.repo_id, "--fps", str(args.fps), "--backend", args.lerobot_backend,
                    "--clone", args.lerobot_clone, "--report", str(step_out / "conversion.json")]
            doc["argv"] = argv
            rc = convert_main(argv)
            doc["returncode"] = rc
            _write_json(step_out / "step.json", doc)
            return 0 if rc == 0 else 1

        if step == "version":
            import lerobot_version

            argv = ["--clone", args.lerobot_clone, "--expect", args.expect_lerobot,
                    "--json", str(step_out / "lerobot_version.json")]
            doc["argv"] = argv
            rc = lerobot_version.main(argv)
            doc["returncode"] = rc
            _write_json(step_out / "step.json", doc)
            return 0 if rc == 0 else 1

        raise SystemExit(f"unknown step {step!r}")
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - the step document is the deliverable
        doc.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-3000:])
        _write_json(step_out / "step.json", doc)
        traceback.print_exc()
        return 1


def launch(step: str, args) -> int:
    """Wrap one Kit step in the crash retry; the launcher never runs Kit in this process."""
    import q4_budget
    from q3_launch import launch_with_crash_retry

    step_out = Path(args.data_dir) / step
    step_out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
    budget = None
    if args.session_start_epoch is not None:
        budget = q4_budget.Budget(args.session_start_epoch, args.cap_h, args.cap_usd)
        if not budget.can_start(EST_H[step]):
            free = {"remaining_h": round(budget.remaining_h(), 4), "remaining_usd": round(budget.remaining_usd(), 4)}
            _write_json(step_out / "launch.json", {"step": step, "skipped_by_budget": True, "budget": free,
                                                   "estimate_h": EST_H[step]})
            print(f"[post] SKIP {step}: only {free['remaining_h']} h / ${free['remaining_usd']} left, "
                  f"estimate {EST_H[step]} h", flush=True)
            return 75
    # No required artefacts: the worker hard-exits with the recorder's own code (os._exit, no shutdown hang), and a
    # startup crash is still recognised by its log signature. Artefacts in a reused directory cannot fake success.
    record = launch_with_crash_retry(cmd, log_path=step_out / "run.log", timeout=args.timeout_s,
                                     required_artifacts=(), budget=budget, retry_est_h=EST_H[step])
    record.update(step=step, estimate_h=EST_H[step])
    _write_json(step_out / "launch.json", record)
    print(f"[post] {step}: success={record['success']} launches={record['launch_count']} "
          f"crashes={record['crash_count']} rc={record['rc']}", flush=True)
    if record.get("crashed_all"):
        return 3
    return 0 if record.get("success") else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=(*KIT_STEPS, "convert", "version"))
    ap.add_argument("--config", required=True, help="committed_config.json from the ladder")
    ap.add_argument("--data-dir", required=True, help="host-mounted data dir, e.g. /workspace/cerberus-data/s17/q4/post")
    ap.add_argument("--attempts", type=int, default=10, help="seed demos: attempts (and successes wanted)")
    ap.add_argument("--generation-trials", type=int, default=20)
    ap.add_argument("--timeout-s", type=float, default=None)
    ap.add_argument("--arena-root", default="", help="Arena checkout with its Lab submodule (generate only)")
    ap.add_argument("--fps", type=int, default=20, help="LeRobot fps (our control rate: 0.01 s x 5)")
    ap.add_argument("--repo-id", default="cerberus/post_kitchen_go2_arx5")
    ap.add_argument("--lerobot-backend", default="auto", choices=("auto", "direct", "lerobot"))
    ap.add_argument("--lerobot-clone", default="", help="lerobot checkout for the version probe ('' on the box)")
    ap.add_argument("--expect-lerobot", default="v3.0")
    ap.add_argument("--session-start-epoch", type=float, default=None)
    ap.add_argument("--cap-h", type=float, default=2.5)
    ap.add_argument("--cap-usd", type=float, default=2.7)
    ap.add_argument("--worker", action="store_true", help="run the step directly (the launcher's child)")
    ap.add_argument("--dry-run", action="store_true", help="print the launch/child command, run nothing")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.timeout_s = args.timeout_s or TIMEOUT_S.get(args.step, 1800.0)
    if args.dry_run:
        worker_cmd = [sys.executable, str(Path(__file__).resolve()),
                      *[a for a in sys.argv[1:] if a != "--dry-run"], "--worker"]
        doc = {"step": args.step, "estimate_h": EST_H[args.step],
               "launcher": ("q3_launch.launch_with_crash_retry" if args.step in KIT_STEPS else "none (no Kit)"),
               "worker": worker_cmd}
        print(json.dumps(doc, indent=2))
        return 0
    load_committed(args.config)  # fail before any launch if acceptance did not pass
    if args.worker or args.step not in KIT_STEPS:
        return worker(args.step, args)
    return launch(args.step, args)


if __name__ == "__main__":
    sys.exit(main())
