#!/usr/bin/env python3
"""Session 17 item 1: the smallest job that loads the deployment env and a policy, and says PASS out loud.

Why this exists: three jobs in session 16 (the PPO closed-loop dump, the speed sweep and the scripted grasp) died
with no traceback at or just after the policy's first step, while the tour on the same VM, image and scene ran. A
failure that leaves nothing behind cost a whole session. This script is the first job on every future VM, and it is
also the bisection tool that found the cause: every stage prints one flushed line with its wall clock and memory, so
the log always shows the last stage that started, and ``--stage`` / ``--no-lidar`` / ``--app-style`` swap one
component at a time between the working tour path and a dying job.

Stages
------
``app``      launch Kit through ``AppLauncher`` (``--app-style parser|namespace``: the tour's parser args, or the
             bare ``Namespace`` the sweep and the dump use)
``build``    build the locomotion Play task in the scene (``policy.locomotion.eval.scene_env.build_loco_env``)
``load``     load one policy through the deployment loader for its kind
``steps``    ``--steps`` policy steps on a zero command (the settle loop every failing job starts with)
``episode``  ``--episode-seconds`` of the command ``--vx, --vy, --wz``; this is the "moving" phase the sweep died in

Every stage is a hard gate: the run stops at the first failure and writes ``smoke.json`` saying which stage and why,
so the queue can judge it by artifact instead of by exit code.

Policy kinds
------------
``adapted`` / ``released`` / ``slow``  JEPLO through ``JeploIsaacBackend`` (needs the ``jeplo_lidar`` ray caster)
``ppo``                                ONNX actor through ``OnnxVecPolicy`` (no ray caster)
``torch``                              a ``.pt`` checkpoint through ``scene_env.load_policy`` (the grasp's path)

    # inside the Isaac container
    /workspace/isaaclab/isaaclab.sh -p scripts/smoke_policy_path.py --scene grscenes:ID --start -3.75,0.73,0 \\
        --policy adapted --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx --out-dir OUT/smoke

Exit code 0 = PASS, 1 = a stage failed, 2 = the app could not start at all.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "scripts", REPO / "scripts" / "host"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

STAGES = ("app", "build", "load", "steps", "episode")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", required=True, help="x,y[,yaw] spawn")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--policy", default="adapted", choices=("adapted", "released", "slow", "ppo", "torch"))
    parser.add_argument("--models", default=None, help="JEPLO models dir (adapted/released/slow)")
    parser.add_argument("--policy-onnx", default=None, help="ONNX actor for --policy ppo")
    parser.add_argument("--checkpoint", default="policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt",
                        help="a .pt checkpoint for --policy torch (the grasp's loader)")
    parser.add_argument("--embodiment", default="go2_arx5", choices=("go2", "go2_arx5"))
    parser.add_argument("--steps", type=int, default=50, help="zero-command steps in the 'steps' stage")
    parser.add_argument("--episode-seconds", type=float, default=4.0, help="moving phase length (50 Hz steps)")
    parser.add_argument("--vx", type=float, default=0.6)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--stop-after", default="episode", choices=STAGES, help="run stages up to and including this")
    parser.add_argument("--no-lidar", action="store_true", help="do not add the JEPLO ray caster to the env")
    parser.add_argument("--env", default="scene", choices=("scene", "flat"),
                        help="'scene' = the GRScenes house (deployment); 'flat' = the same Play task on its own "
                             "generated flat terrain, i.e. the training environment with no house geometry. The pair "
                             "separates policy tracking from the house getting in the way")
    parser.add_argument("--app-style", default="parser", choices=("parser", "namespace"),
                        help="'parser' = the tour's launch args; 'namespace' = the bare Namespace the sweep/dump use")
    parser.add_argument("--preimport", default="none", choices=("none", "numpy", "torch"),
                        help="import this BEFORE AppLauncher: the two scripts that die after the env build "
                             "(s14_ppo_diag.py, scene_arm_grasp.py) both import numpy at module level, and a BLAS "
                             "thread pool that exists before Kit forks is the standing suspect")
    parser.add_argument("--record", default=None,
                        help="write a per-step npz here (cached obs, fresh obs, action, joint targets, joint "
                             "positions, root pose) in the layout analyze_ppo_diag.py reads")
    parser.add_argument("--imports", default="none", choices=("none", "grasp"),
                        help="after the app starts, import the module list a failing job imports, one flushed line "
                             "each: 'grasp' is scripts/scene_arm_grasp.py's list in its own order")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return -1.0


def _gpu_mb() -> tuple[float, float]:
    """(used, total) device memory in MB; (-1, -1) when torch or CUDA is not up yet."""
    try:
        import torch

        if not torch.cuda.is_available():
            return -1.0, -1.0
        free, total = torch.cuda.mem_get_info()
        return round((total - free) / 2**20, 1), round(total / 2**20, 1)
    except Exception:  # noqa: BLE001 - diagnostics must never be the thing that fails
        return -1.0, -1.0


class Journal:
    """One flushed line per stage plus a JSON record; the log and the file must agree."""

    def __init__(self, out: Path, args: argparse.Namespace) -> None:
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.perf_counter()
        self.records: list[dict] = []
        self.args = args

    def stage(self, name: str, state: str, **extra) -> None:
        used, total = _gpu_mb()
        row = {"stage": name, "state": state, "elapsed_s": round(time.perf_counter() - self.t0, 2),
               "rss_mb": _rss_mb(), "gpu_used_mb": used, "gpu_total_mb": total, **extra}
        self.records.append(row)
        print(f"[smoke] {name} {state} t={row['elapsed_s']}s rss={row['rss_mb']}MB "
              f"gpu={used}/{total}MB" + "".join(f" {k}={v}" for k, v in extra.items()), flush=True)

    def write(self, verdict: str, **extra) -> None:
        payload = {"verdict": verdict, "policy": self.args.policy, "embodiment": self.args.embodiment,
                   "app_style": self.args.app_style, "lidar": not self.args.no_lidar,
                   "scene": self.args.scene, "start": self.args.start, "records": self.records, **extra}
        (self.out / "smoke.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def launch_app(args: argparse.Namespace, journal: Journal):
    """Start Kit the way the tour does, or the way the sweep/dump do (``--app-style``)."""
    from isaaclab.app import AppLauncher

    if args.app_style == "namespace":
        namespace = argparse.Namespace(headless=True, device="cuda:0", enable_cameras=True, livestream=0,
                                        kit_args="")
    else:
        from common.cerberus_compat.launcher import add_launcher_args

        parser = argparse.ArgumentParser()
        add_launcher_args(parser)
        namespace = parser.parse_args(["--headless"])  # this Lab line has no --enable_cameras flag
    journal.stage("app", "start", style=args.app_style)
    app = AppLauncher(namespace).app
    for _ in range(5):
        app.update()
    journal.stage("app", "ok")
    return app


#: the import list of scripts/scene_arm_grasp.py, in its own order (that script died here without a traceback)
GRASP_IMPORTS = ("imageio", "torch", "isaaclab.assets", "isaaclab.sim", "common.cerberus_description.go2_arx5_spec",
                 "common.cerberus_eval.camera_rig", "common.cerberus_eval.atomic_io", "planning.skills",
                 "policy.locomotion.eval.scene_env")


def probe_imports(args: argparse.Namespace, journal: Journal) -> None:
    """Import the failing job's modules one at a time, so the log shows which one never returns."""
    if args.imports == "none":
        return
    import importlib

    journal.stage("imports", "start", list=args.imports)
    for name in GRASP_IMPORTS:
        journal.stage("imports", "start", module=name)
        importlib.import_module(name)
        journal.stage("imports", "ok", module=name)
    journal.stage("imports", "done")


def build_env(args: argparse.Namespace, journal: Journal):
    from policy.locomotion.eval import scene_env as se

    parts = [float(v) for v in args.start.split(",")]
    yaw = parts[2] if len(parts) > 2 else 0.0
    extra = {}
    if not args.no_lidar and args.policy in ("adapted", "released", "slow"):
        from scripts.jeplo_nav import jeplo_lidar_sensors

        # on the generated flat terrain the only mesh to cast at is the terrain root
        extra = jeplo_lidar_sensors(args.embodiment,
                                    mesh_prim_path="/World/scan_proxy" if args.env == "scene" else "/World/ground")
    task = se.task_for_embodiment(args.embodiment)
    journal.stage("build", "start", task=task, env=args.env, sensors=",".join(extra) or "-")
    if args.env == "flat":
        env, scene = se.build_flat_env(task=task, num_envs=1, episode_length_s=180.0, seed=args.seed,
                                       extra_sensors=extra)
    else:
        env, scene = se.build_loco_env(args.scene, [(parts[0], parts[1], yaw, 0.0)], task=task, seed=args.seed,
                                       episode_length_s=180.0, with_cameras=False, extra_sensors=extra)
    journal.stage("build", "ok", usd=str(scene.get("usd_path", ""))[-40:] or "flat")
    return env, se


def load_policy(args: argparse.Namespace, env, se, journal: Journal):
    """Return a ``command_dict -> None`` stepper for one policy kind."""
    import torch

    journal.stage("load", "start", kind=args.policy)
    if args.policy in ("adapted", "released", "slow"):
        from scripts.jeplo_nav import JeploIsaacBackend

        models = args.models or ("third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported"
                                 if args.policy == "released" else None)
        if not models:
            raise SystemExit("--models is required for the adapted/slow JEPLO policies")
        os.environ["JEPLO_MODELS"] = str(models)
        backend = JeploIsaacBackend(env, se)

        def step(cmd: dict) -> None:
            backend.step([cmd])

        label = f"JEPLO {args.policy} ({Path(models).name})"
    elif args.policy == "ppo":
        from scripts.host.onnx_policy import OnnxVecPolicy

        if not args.policy_onnx:
            raise SystemExit("--policy-onnx is required for --policy ppo")
        hook = se.VelocityCommandHook(env)
        policy = OnnxVecPolicy(args.policy_onnx)

        def step(cmd: dict) -> None:
            hook.apply(torch.tensor([[float(cmd["vx"]), float(cmd["vy"]), float(cmd["wz"])]],
                                    device=env.unwrapped.device))
            action = policy(se.fresh_observations(env))
            step.last_action = action[0].detach().cpu().numpy()
            env.step(action)

        step.last_action = None
        label = "PPO ONNX actor"
    else:  # torch: the grasp's loader, a .pt checkpoint through the rsl-rl runner
        hook = se.VelocityCommandHook(env)
        policy = se.load_policy(env, task=se.task_for_embodiment(args.embodiment), checkpoint=args.checkpoint)

        def step(cmd: dict) -> None:
            hook.apply(torch.tensor([[float(cmd["vx"]), float(cmd["vy"]), float(cmd["wz"])]],
                                    device=env.unwrapped.device))
            action = policy(se.fresh_observations(env))
            step.last_action = action[0].detach().cpu().numpy()
            env.step(action)

        step.last_action = None
        label = f"torch {Path(args.checkpoint).name}"
    journal.stage("load", "ok", label=label)
    return step, label


def run_stage(journal: Journal, name: str, steps: int, step, command: dict, env, record: dict | None = None) -> dict:
    """Step the policy ``steps`` times; print the first and last step so a death dates itself inside the stage."""
    journal.stage(name, "start", steps=steps)
    robot = env.unwrapped.scene["robot"]
    start = robot.data.root_pos_w[0, :2].detach().cpu().numpy().copy()
    for i in range(steps):
        step(command)
        if record is not None:
            import numpy as np

            data = robot.data
            target = getattr(data, "joint_pos_target", None)
            last = getattr(step, "last_action", None)
            record.setdefault("action", []).append(np.asarray(last if last is not None else np.zeros(12),
                                                              dtype=np.float32))
            record.setdefault("joint_pos", []).append(data.joint_pos[0].detach().cpu().numpy())
            record.setdefault("joint_pos_target", []).append(
                target[0].detach().cpu().numpy() if target is not None else np.zeros(0))
            record.setdefault("root_pos", []).append(data.root_pos_w[0].detach().cpu().numpy())
            if i == 0:  # the observation the policy is fed, for the command-index check


                obs = env.unwrapped.observation_manager.compute()
                leaves = []

                def _walk(o):
                    import torch as _t

                    if isinstance(o, dict):
                        for v in o.values():
                            _walk(v)
                    elif hasattr(o, "detach"):
                        leaves.append(o.detach().reshape(1, -1) if o.dim() <= 1 else o.detach())
                _walk(obs)
                import torch as _t

                flat = _t.cat(leaves, dim=-1)
                row = flat[0] if flat.dim() > 1 else flat
                record.setdefault("obs_window", []).append(row.cpu().numpy())
        if i in (0, steps - 1):
            journal.stage(name, f"step{i}", steps=steps)
    end = env.unwrapped.scene["robot"].data.root_pos_w[0, :2].detach().cpu().numpy()
    travelled = float(((end - start) ** 2).sum() ** 0.5)
    journal.stage(name, "ok", steps=steps, travelled_m=round(travelled, 3))
    return {"steps": steps, "travelled_m": round(travelled, 3)}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    journal = Journal(out, args)
    # a native crash (SIGSEGV/SIGABRT) dumps a Python stack before the process dies; SIGTERM too, so a kill by a
    # watchdog or a timeout leaves the reason in the log instead of an empty tail
    faulthandler.enable(all_threads=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            faulthandler.register(sig, all_threads=True, chain=True)
        except (AttributeError, ValueError):
            pass
    limit = STAGES.index(args.stop_after)
    print(f"[smoke] pid={os.getpid()} policy={args.policy} stages={'<=' + args.stop_after} argv={sys.argv[1:]}",
          flush=True)
    if args.preimport != "none":
        journal.stage("preimport", "start", module=args.preimport)
        __import__(args.preimport)
        journal.stage("preimport", "ok", module=args.preimport)
    app = None
    try:
        app = launch_app(args, journal)
        if limit < STAGES.index("build"):
            journal.write("PASS_APP")
            return 0
        probe_imports(args, journal)
        env, se = build_env(args, journal)
        if limit < STAGES.index("load"):
            journal.write("PASS_BUILD")
            return 0
        step, label = load_policy(args, env, se, journal)
        if limit < STAGES.index("steps"):
            journal.write("PASS_LOAD", label=label)
            return 0
        record: dict = {}
        zero = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        run_stage(journal, "steps", args.steps, step, zero, env)
        if limit < STAGES.index("episode"):
            journal.write("PASS_STEPS", label=label)
            return 0
        moving = {"vx": float(args.vx), "vy": float(args.vy), "wz": float(args.wz)}
        steps = max(1, round(float(args.episode_seconds) / 0.02))
        run_stage(journal, "episode", steps, step, moving, env, record if args.record else None)
        if args.record and record:
            import numpy as np

            robot = env.unwrapped.scene["robot"]
            np.savez_compressed(
                args.record,
                action=np.asarray(record["action"], dtype=np.float32),
                joint_pos=np.asarray(record["joint_pos"], dtype=np.float32),
                joint_pos_target=np.asarray(record["joint_pos_target"], dtype=np.float32),
                root_pos=np.asarray(record["root_pos"], dtype=np.float32),
                joint_names=np.asarray(list(robot.data.joint_names), dtype=object),
                cached_cmd_window=np.asarray(record.get("obs_window") or [np.zeros(235)], dtype=np.float32),
                fresh_cmd_window=np.asarray(record.get("obs_window") or [np.zeros(235)], dtype=np.float32))
            journal.stage("record", "ok", path=str(args.record))
        journal.write("PASS", label=label, command=moving, episode_steps=steps)
        print(f"SMOKE PASS {label}: {args.steps} zero-command steps + {steps} steps at "
              f"({moving['vx']}, {moving['vy']}, {moving['wz']})", flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001 - the whole point is to record why a stage died
        tb = traceback.format_exc()
        print(f"[smoke] FAILED: {type(exc).__name__}: {exc}\n{tb}", flush=True)
        journal.write("FAIL", error=f"{type(exc).__name__}: {exc}", traceback=tb)
        # SimulationApp.close() in the finally below exits 0 and would turn a failed stage into a green job: leave
        # with the failure code before it runs (the same trap scripts/tests/test_app_close_guard.py guards elsewhere)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        if app is not None:
            try:
                app.close()
            except Exception:  # noqa: BLE001 - closing a dead app is not a verdict
                pass


if __name__ == "__main__":
    raise SystemExit(main())
