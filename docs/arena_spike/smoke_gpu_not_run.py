#!/usr/bin/env python3
"""Optional GPU smoke test for the Arena + Mimic path. STATUS: NOT RUN.

Session 17's shared ledger (`~/cerberus-results/hyperstack/ledger.jsonl`) had no line for Track Q
and no cap field, so the optional GPU section of the handoff did not apply and no VM was rented.
This file is the ready script the handoff asks for: it answers, for one short session,

    does the fixed-base Go2 + ARX5 draft import, build, step, render one frame, and does a Mimic
    annotation step start?

with an existing Arena embodiment (franka) and with our committed one (go2) as controls, so a
failure in the draft is attributable. No training, no demo generation.

Run on a pod, inside the container, from the repo root:

    python docs/arena_spike/smoke_gpu_not_run.py --report data/reports/s17q/draft_smoke.json

Preconditions: Arena at release/0.4.0 (`docs/arena_spike/spike_w2_commands.sh arena`), Lab v3.0.0,
LW_API_ENDPOINT=https://api-dev.lightwheel.net. Budget: ~15 min of kit start + 2 env builds.

Lessons from earlier pods that this script obeys:
  * write the report before any teardown -- `SimulationApp.close()` can hang for >10 min and ends
    the process with exit 0, which made failed runs look green (docs/arena_integration_log.md);
  * `faulthandler` watchdog, because a PhysX warmup stall prints nothing;
  * one camera on one env (W1's render phase needed exactly that to fire PHYSICS_READY).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CHECKS = ("import", "build_draft", "build_control", "step", "render", "mimic_annotate_start")


def _report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, default=str))
    tmp.replace(path)


def _versions() -> dict:
    import importlib.metadata as md

    out = {}
    for name in ("isaaclab", "isaaclab_mimic", "isaaclab_arena", "isaacsim", "lightwheel-sdk", "torch"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    for key, path in (("arena_sha", "/workspace/IsaacLab-Arena"), ("lab_sha", "/workspace/isaaclab")):
        try:
            out[key] = Path(path, ".git/HEAD").read_text().strip()
        except OSError:
            out[key] = None
    return out


def _fixed_base_moved(env, tol: float = 0.01) -> tuple[bool, float]:
    """A fixed-base articulation's root must not move. Returns (moved, max displacement)."""
    import torch

    from common.cerberus_compat.isaac_data import as_tensor

    robot = env.scene["robot"]
    pos = as_tensor(robot.data.root_pos_w)
    drift = torch.linalg.vector_norm(pos - pos[0:1], dim=-1).max().item()
    return bool(drift > tol), float(drift)


def run(args: argparse.Namespace) -> dict:
    report: dict = {
        "status": "running",
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": _versions(),
        "args": vars(args),
        "checks": {name: False for name in CHECKS},
        "notes": [],
    }
    _report(Path(args.report), report)

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher({"headless": True, "enable_cameras": True, "device": args.device})
    simulation_app = app_launcher.app
    report["checks"]["import"] = True
    _report(Path(args.report), report)

    from common.cerberus_description.embodiment import (
        EmbodimentCfg,  # noqa: F401  (type only)
    )
    from common.cerberus_worlds import registry
    from common.cerberus_worlds.arena_assets import (
        go2_arx5_embodiment,  # committed embodiment
    )

    backend = registry.get_backend("arena")
    scene = backend.load_scene(args.kitchen)
    report["scene"] = {"id": args.kitchen, "repr": repr(scene)[:400]}
    _report(Path(args.report), report)

    # --- control: an embodiment that already ran (W2a/W2b used it) --------------------------------
    control_ok = False
    try:
        control = backend.build_env(
            scene=scene,
            embodiment=go2_arx5_embodiment.GO2_ARX5_EMBODIMENT,
            task=None,
            num_envs=args.num_envs,
        )
        for _ in range(args.steps):
            control.step(control.action_space.sample() * 0.0)
        moved, drift = _fixed_base_moved(control)
        report["control"] = {"built": True, "fixed_base_moved": moved, "drift_m": drift}
        control_ok = not moved
        report["checks"]["build_control"] = control_ok
    except BaseException as exc:  # noqa: BLE001
        report["control"] = {"built": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-2000:]}
    _report(Path(args.report), report)

    # --- draft embodiment ------------------------------------------------------------------------
    draft_env = None
    try:
        # Loaded by path: docs/ is documentation, not an importable package.
        import importlib.util

        draft_path = REPO_ROOT / "docs" / "arena_spike" / "go2_arx5_arena_embodiment.py"
        spec = importlib.util.spec_from_file_location("s17q_draft_embodiment", draft_path)
        draft = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(draft)  # type: ignore[union-attr]
        draft_class = draft.build()
        from isaaclab_arena.assets.registries import AssetRegistry
        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
        from isaaclab_arena.environments.isaaclab_arena_environment import (
            IsaacLabArenaEnvironment,
        )

        from common.cerberus_worlds.arena_assets.go2_embodiment import get_arena_classes

        arena_env = IsaacLabArenaEnvironment(
            name="s17q_draft_smoke",
            scene=scene,
            embodiment=AssetRegistry().get_asset_by_name(draft.REGISTRY_NAME)(),
            task=get_arena_classes()["WaypointReachTask"](),
        )
        builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=args.num_envs, solve_relations=False))
        draft_env = builder.make_registered()
        report["checks"]["build_draft"] = True
        report["draft_class"] = draft_class.__name__
    except BaseException as exc:  # noqa: BLE001
        report["draft"] = {"built": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-2000:]}
    _report(Path(args.report), report)

    # --- step, fixed base, and one rendered frame -------------------------------------------------
    if draft_env is not None:
        try:
            zero = draft_env.action_space.sample() * 0.0
            t0 = time.time()
            for _ in range(args.steps):
                draft_env.step(zero)
            moved, drift = _fixed_base_moved(draft_env)
            report["step"] = {
                "steps": args.steps,
                "wall_s": round(time.time() - t0, 2),
                "fixed_base_moved": moved,
                "drift_m": drift,
                "action_dim": int(draft_env.action_space.shape[-1]),
            }
            # The stowed arm must stay put under a zero relative-IK command (W2a: 7.6e-5 rad).
            from common.cerberus_compat.isaac_data import as_tensor

            robot = draft_env.scene["robot"]
            arm_ids, _ = robot.find_joints(list(draft.ARX5_ARM_JOINTS), preserve_order=True)
            arm = as_tensor(robot.data.joint_pos)[:, arm_ids]
            report["step"]["arm_drift_rad"] = float((arm - arm[0:1]).abs().max().item())
            report["checks"]["step"] = (not moved) and report["step"]["action_dim"] == 7
        except BaseException as exc:  # noqa: BLE001
            report["step"] = {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-2000:]}
        _report(Path(args.report), report)

        try:
            import isaaclab.sim as sim_utils
            from isaaclab.sensors import CameraCfg

            cam_cfg = CameraCfg(
                prim_path="/World/s17q_cam",
                update_period=0.0,
                height=128,
                width=128,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, focus_distance=1.5, clipping_range=(0.1, 40.0)),
                offset=CameraCfg.OffsetCfg(pos=(2.5, -1.5, 1.4), rot=(0.0, 0.0, 0.866, 0.5), convention="ros"),
            )
            from isaaclab.sensors import Camera

            cam = Camera(cam_cfg)
            draft_env.sim.step(render=True)
            cam.update(draft_env.physics_dt)
            rgb = cam.data.output.get("rgb")
            report["render"] = {
                "shape": list(rgb.shape) if rgb is not None else None,
                "mean": float(rgb.float().mean().item()) if rgb is not None else None,
                "nonzero": bool(rgb is not None and float(rgb.float().std().item()) > 0.0),
            }
            report["checks"]["render"] = bool(report["render"]["nonzero"])
        except BaseException as exc:  # noqa: BLE001
            report["render"] = {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-2000:]}
        _report(Path(args.report), report)

        # --- does a Mimic annotation step start? --------------------------------------------------
        try:
            from isaaclab.envs import ManagerBasedRLMimicEnv

            is_mimic = isinstance(draft_env.unwrapped, ManagerBasedRLMimicEnv)
            subtasks = list(getattr(draft_env.unwrapped.cfg, "subtask_configs", {}) or {})
            signals = None
            if hasattr(draft_env.unwrapped, "get_subtask_term_signals"):
                try:
                    signals = {k: str(v) for k, v in (draft_env.unwrapped.get_subtask_term_signals() or {}).items()}
                except NotImplementedError:
                    signals = "not implemented (manual annotation only)"
            report["mimic"] = {
                "is_manager_based_mimic_env": is_mimic,
                "subtask_configs": subtasks,
                "term_signals": signals,
            }
            report["checks"]["mimic_annotate_start"] = bool(is_mimic and subtasks)
        except BaseException as exc:  # noqa: BLE001
            report["mimic"] = {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-2000:]}
        _report(Path(args.report), report)

    report["status"] = "done"
    report["passed"] = all(report["checks"].values())
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _report(Path(args.report), report)
    # Report is on disk before teardown; close() may hang or exit 0, so never let it decide the code.
    try:
        simulation_app.close()
    finally:
        os._exit(0 if report["passed"] else 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", default="data/reports/s17q/draft_smoke.json")
    parser.add_argument(
        "--kitchen",
        default="lightwheel:1:1",
        help="scene id; lightwheel:<layout 1-10>:<style 1-10>. One kitchen per run: a fixed-base robot has no navigation.",
    )
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--watchdog_s", type=float, default=600.0)
    args = parser.parse_args(argv)

    if args.watchdog_s > 0:
        import faulthandler

        faulthandler.enable()
        faulthandler.dump_traceback_later(args.watchdog_s, repeat=True, exit=False)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
