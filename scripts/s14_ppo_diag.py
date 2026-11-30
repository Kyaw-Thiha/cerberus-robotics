#!/usr/bin/env python3
"""Session 14 item 5: why does the deployed PPO policy walk 1.14 m in 26 s when the training reward is good?

The runtime parity check already AGREES (obs width, scan slice), so the remaining candidates are the ones a parity
check cannot see: the command that actually reaches the observation (stale, zeroed, reordered, scaled), the
previous-action term, observation clipping, the action scale, and the dynamics. This script dumps the closed loop
from the deployment pipeline so those can be read off the record instead of guessed:

* the command tensor written into the env, and where it shows up in the observation vector (searched by VALUE, so a
  moved or rescaled command cannot hide behind an index assumption);
* the same observation computed fresh and the one the policy is actually fed (`get_observations()` returns the cached
  reset value on this stack -- a policy fed a stale zero command stands still);
* the action, the joint position targets and the achieved joint positions;
* the root travel, so "it did not walk" is measured, not inferred.

Modes
-----
``dump``      the fused Go2 + ARX5 body in the house, constant vx = --vx, no planner (the deployment path).
``dump-go2``  the plain 12-joint Go2, same command (b: fused body or dynamics?).
``controls``  the height scan replaced by a flat zero scan and by the floor-only proxy (d).

    # inside the Isaac container
    /workspace/isaaclab/isaaclab.sh -p scripts/s14_ppo_diag.py --scene grscenes:ID --start -3.75,0.73,0 \\
        --onnx /workspace/cerberus-data/s12b/ppo/go2_ppo_payload_v1_candidate.onnx --mode dump \\
        --out-dir /workspace/cerberus-data/s14/ppo_diag
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "scripts", REPO / "scripts" / "host"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", required=True, help="x,y[,yaw] on open floor")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", default="dump", choices=("dump", "dump-go2", "controls"))
    parser.add_argument("--vx", type=float, default=0.5)
    parser.add_argument("--vy", type=float, default=0.137, help="an off-axis component to make the search unambiguous")
    parser.add_argument("--wz", type=float, default=0.217)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--embodiment", default="go2_arx5")
    parser.add_argument("--spec", default=None, help="obs_spec.json (the training spec, for the report)")
    return parser


def _flatten_obs(obj):
    """One flat (B, D) tensor from whatever the observation API returns (tensor, or dicts nested any depth)."""
    import torch

    leaves = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
        elif hasattr(o, "detach"):
            leaves.append(o.detach().reshape(1, -1) if o.dim() <= 1 else o.detach().reshape(o.shape[0], -1))
        elif hasattr(o, "reshape"):
            import numpy as np

            a = np.asarray(o)
            leaves.append(torch.as_tensor(a.reshape(1, -1)))

    walk(obj)
    if not leaves:
        raise TypeError(f"no tensor leaves in the observation ({type(obj)})")
    return torch.cat(leaves, dim=-1)


def obs_vector(obs):
    """The frame's observation as one flat tensor (see ``_flatten_obs`` for why: the API returns nested dicts)."""
    return _flatten_obs(obs)


def find_command_window(vec: np.ndarray, values: tuple[float, float, float], *, tol: float = 5e-3) -> dict:
    """Locate the (vx, vy, wz) triple inside one observation vector by VALUE, and report its context."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    hits = []
    for i in range(max(0, v.size - 3)):
        window = v[i:i + 3]
        if all(abs(float(window[k]) - values[k]) <= tol for k in range(3)):
            hits.append(i)
    out = {"searched": list(values), "indices": hits, "width": int(v.size)}
    if hits:
        i = hits[0]
        out["at_index"] = i
        out["window"] = [round(float(x), 4) for x in v[i:i + 4]]
        out["neighbours"] = [round(float(x), 4) for x in v[max(0, i - 3):i + 6]]
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import argparse as _argparse

    from isaaclab.app import AppLauncher

    # cameras OFF: this job renders nothing, and enable_cameras drags the RTX/MDL material system into the build
    # (measured session 17: 80 s build without it, 450+ s with it on this scene, 26 GB RSS instead of 7 GB)
    print("[ppo-diag] stage=app_launcher start", flush=True)
    app = AppLauncher(_argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False,
                                          livestream=0, kit_args="")).app
    print("[ppo-diag] stage=app_launcher ok", flush=True)
    for _ in range(5):
        app.update()
    print("[ppo-diag] stage=app_update ok", flush=True)
    try:
        return _run(args, out)
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


def _run(args, out: Path) -> int:
    print("[ppo-diag] stage=run_enter", flush=True)
    import torch

    from policy.locomotion.eval import scene_env as se
    print("[ppo-diag] stage=run_imports ok", flush=True)
    from scripts.host.onnx_policy import OnnxVecPolicy

    embodiment = "go2" if args.mode == "dump-go2" else args.embodiment
    parts = [float(v) for v in args.start.split(",")]
    yaw = parts[2] if len(parts) > 2 else 0.0
    task = se.task_for_embodiment(embodiment)
    env, _scene = se.build_loco_env(args.scene, [(parts[0], parts[1], yaw, 0.0)], task=task, seed=args.seed,
                                    episode_length_s=600.0, with_cameras=False)
    robot = env.unwrapped.scene["robot"]
    device = env.unwrapped.device
    hook = se.VelocityCommandHook(env)
    policy = OnnxVecPolicy(args.onnx)
    om = env.unwrapped.observation_manager

    command = {"vx": float(args.vx), "vy": float(args.vy), "wz": float(args.wz)}
    for _ in range(20):  # settle with a zero command, like the tour does
        hook.apply(torch.zeros((1, 3), device=device))
        env.step(policy(se.fresh_observations(env)))

    rows: dict[str, list] = {k: [] for k in (
        "t", "cached_cmd_window", "fresh_cmd_window", "action", "joint_pos_target", "joint_pos", "root_pos",
        "root_quat_xyzw", "obs_min", "obs_max", "obs_clipped_share", "fresh_vs_cached_max_abs")}
    first = None
    start_xy = None
    for step in range(int(args.steps)):
        hook.apply(torch.tensor([[command["vx"], command["vy"], command["wz"]]], device=device))
        cached = obs_vector(env.get_observations()).clone()
        fresh = obs_vector(se.fresh_observations(env)).clone()
        action = policy(cached)
        env.step(action)
        data = robot.data
        pos = data.root_pos_w[0].detach().cpu().numpy()
        if start_xy is None:
            start_xy = pos[:2].copy()
        cv = cached[0].detach().cpu().numpy().reshape(-1) if cached.ndim > 1 else cached.detach().cpu().numpy()
        fv = fresh[0].detach().cpu().numpy().reshape(-1) if fresh.ndim > 1 else fresh.detach().cpu().numpy()
        if first is None:
            first = {"cached": cv.tolist(), "fresh": fv.tolist(), "joint_names": list(data.joint_names)}
        rows["t"].append(step * 0.02)
        rows["cached_cmd_window"].append(cv[9:13].tolist() if cv.size >= 13 else [])
        rows["fresh_cmd_window"].append(fv[9:13].tolist() if fv.size >= 13 else [])
        rows["action"].append(action[0].detach().cpu().numpy().tolist())
        try:
            rows["joint_pos_target"].append(data.joint_pos_target[0].detach().cpu().numpy().tolist())
        except AttributeError:
            rows["joint_pos_target"].append([])
        rows["joint_pos"].append(data.joint_pos[0].detach().cpu().numpy().tolist())
        rows["root_pos"].append(pos.tolist())
        rows["root_quat_xyzw"].append(data.root_quat_w[0].detach().cpu().numpy().tolist())
        rows["obs_min"].append(float(fv.min()))
        rows["obs_max"].append(float(fv.max()))
        clip = getattr(om, "group_obs_term_cfgs", None)
        rows["obs_clipped_share"].append(float(np.isclose(np.abs(fv), 1.0, atol=1e-3).mean()))
        rows["fresh_vs_cached_max_abs"].append(float(np.abs(fv - cv).max()) if fv.size == cv.size else -1.0)
        if step % 25 == 0:
            pos_xy = pos[:2]
            travelled = float(np.linalg.norm(pos_xy - start_xy))
            print(f"[ppo-diag] step {step}: travelled {travelled:.2f} m, cached[9:13]={np.round(cv[9:13], 3).tolist()} "
                  f"fresh[9:13]={np.round(fv[9:13], 3).tolist()} |fresh-cached|max="
                  f"{rows['fresh_vs_cached_max_abs'][-1]:.4f}", flush=True)

    arrays = {k: np.asarray(v, dtype=object if k in ("joint_pos", "joint_pos_target", "action") else np.float32)
              for k, v in rows.items()}
    np.savez_compressed(out / f"{args.mode}.npz", **arrays)
    search = find_command_window(np.asarray(first["fresh"], dtype=np.float64),
                                 (command["vx"], command["vy"], command["wz"]))
    search_cached = find_command_window(np.asarray(first["cached"], dtype=np.float64),
                                        (command["vx"], command["vy"], command["wz"]))
    travelled = float(np.linalg.norm(np.asarray(rows["root_pos"])[-1][:2] - np.asarray(rows["root_pos"])[0][:2]))
    summary = {
        "mode": args.mode,
        "embodiment": embodiment,
        "command": command,
        "obs_width": len(first["fresh"]),
        "command_window_fresh": search,
        "command_window_cached": search_cached,
        "fresh_vs_cached_max_abs_first": float(np.abs(np.asarray(first["fresh"]) - np.asarray(first["cached"])).max())
        if len(first["fresh"]) == len(first["cached"]) else None,
        "fresh_vs_cached_max_abs_median": float(np.median(rows["fresh_vs_cached_max_abs"])),
        "obs_clipped_share_median": float(np.median(rows["obs_clipped_share"])),
        "action_abs_mean": float(np.abs(np.asarray(rows["action"], dtype=np.float64)).mean()),
        "travelled_m": round(travelled, 3),
        "steps": int(args.steps),
        "seconds": round(0.02 * int(args.steps), 2),
        "achieved_m_s": round(travelled / max(0.02 * int(args.steps), 1e-6), 3),
    }
    if args.spec:
        try:
            spec = json.loads(Path(args.spec).read_text())
            summary["training_spec_command_ranges"] = spec.get("command_ranges") or spec.get("commands")
            summary["training_spec_action_scale"] = spec.get("action_scale")
        except (OSError, ValueError) as exc:
            summary["training_spec_error"] = f"{type(exc).__name__}: {exc}"
    (out / f"{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
