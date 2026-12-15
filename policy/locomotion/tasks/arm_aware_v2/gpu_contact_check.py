#!/usr/bin/env python3
"""GPU-only reachable-pose-set generator with a contact-rejection hook.

UNTESTED IN SIMULATOR. Pure helper ``contact_reject_mask`` is CPU-tested; the Isaac Lab part runs on the
GPU box (Box A). It builds the pose set with ``reachable_pose_set.build_reachable_pose_set`` and passes a
``contact_check(q_batch) -> keep_mask`` that poses the robot in chunks, steps physics briefly, reads the
arm-link contact forces from the scene's existing ``contact_forces`` sensor, and rejects poses whose
arm-link contact force exceeds the YAML threshold (``reachable_pose_set.contact_reject_threshold_n``).

Usage (inside the v6-ga container):
    /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/gpu_contact_check.py \\
        --headless --out-dir outputs/arm_aware_v2/reachable_pose_set
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def contact_reject_mask(force_norms, threshold_n: float):
    """Pure helper: keep poses whose max (arm-link) contact force norm is <= threshold (N)."""
    import numpy as np

    arr = np.asarray(force_norms, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if not np.isfinite(arr).all():
        raise ValueError("contact force norms must be finite")
    if float(threshold_n) < 0.0:
        raise ValueError("threshold_n must be >= 0")
    return arr <= float(threshold_n)


def _build_parser() -> argparse.ArgumentParser:
    from policy.cli_common import add_launcher_args

    parser = argparse.ArgumentParser(description="Generate the v2 reachable pose set with the contact hook.")
    parser.add_argument("--config", type=Path, default=_REPO / "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--chunk", type=int, default=64)
    add_launcher_args(parser)
    parser.set_defaults(enable_cameras=True)
    return parser


def _make_scene_contact_check(env, *, threshold_n: float, chunk_size: int):
    """Build the q_batch -> keep_mask callable from a live v2 env (GPU, UNTESTED IN SIMULATOR)."""
    import numpy as np
    import torch

    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        ARX5_BODY_NAMES,
    )

    raw = env.unwrapped
    asset = raw.scene["robot"]
    sensor = raw.scene["contact_forces"]
    joint_ids, joint_names = asset.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    arm_joint_ids = torch.as_tensor(joint_ids, device=raw.device, dtype=torch.long)
    # ContactSensor exposes the body names it watches; fall back to all sensor bodies only if the arm
    # names cannot be matched (then log it clearly — this rig is UNTESTED).
    body_names = list(getattr(sensor, "body_names", []) or [])
    if body_names:
        arm_body_indices = [i for i, name in enumerate(body_names) if name in ARX5_BODY_NAMES or name == "eef_link"]
        if not arm_body_indices:
            raise RuntimeError(
                f"contact sensor bodies {body_names} contain no ARX5 arm bodies; cannot build the arm contact hook"
            )
    else:
        print("[contact-hook] WARNING: contact sensor has no body_names; using all sensor bodies", flush=True)
        arm_body_indices = None
    arm_body_idx = torch.as_tensor(arm_body_indices, device=raw.device, dtype=torch.long) if arm_body_indices else None
    n = int(raw.num_envs)
    if chunk_size < 1 or chunk_size > n:
        chunk_size = n
    default_joint_pos = as_tensor(asset.data.default_joint_pos).clone()
    default_root_pose = as_tensor(asset.data.default_root_state)[:, :7].clone()
    zeros_vel = torch.zeros((n, 6), device=raw.device, dtype=torch.float32)
    zeros_joint_vel = torch.zeros((n, default_joint_pos.shape[1]), device=raw.device, dtype=torch.float32)

    def contact_check(q_batch) -> np.ndarray:
        q_np = np.asarray(q_batch, dtype=np.float32)
        keep = np.ones(q_np.shape[0], dtype=bool)
        for start in range(0, q_np.shape[0], chunk_size):
            end = min(start + chunk_size, q_np.shape[0])
            k = end - start
            joint_pos = default_joint_pos.clone()
            joint_pos[:k, arm_joint_ids] = torch.as_tensor(q_np[start:end], device=raw.device, dtype=default_joint_pos.dtype)
            asset.write_root_pose_to_sim(default_root_pose)
            asset.write_root_velocity_to_sim(zeros_vel)
            asset.write_joint_state_to_sim(joint_pos, zeros_joint_vel)
            raw.scene.write_data_to_sim()
            raw.sim.step(render=False)
            raw.scene.update(dt=raw.physics_dt)
            forces = as_tensor(sensor.data.net_forces_w).to(device=raw.device, dtype=torch.float32)
            if arm_body_idx is not None:
                forces = forces[:, arm_body_idx, :]
            norms = torch.linalg.norm(forces, dim=-1).max(dim=-1).values[:k]
            keep[start:end] = contact_reject_mask(norms.detach().cpu().numpy(), threshold_n)[:k]
        return keep

    return contact_check


def run(args) -> int:
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        import gymnasium as gym

        import policy.locomotion  # noqa: F401
        from common.cerberus_compat.cfg_registry import load_env_cfg
        from policy.locomotion.tasks.arm_aware_v2 import reachable_pose_set as rps
        from policy.locomotion.tasks.arm_aware_v2.config import load_config

        cfg = load_config(args.config)
        env_cfg = load_env_cfg("Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2")
        env_cfg.scene.num_envs = int(args.chunk)
        env = gym.make("Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2", cfg=env_cfg)
        threshold_n = float(cfg["reachable_pose_set"]["contact_reject_threshold_n"])
        hook = _make_scene_contact_check(env, threshold_n=threshold_n, chunk_size=int(args.chunk))
        result = rps.build_reachable_pose_set(cfg, contact_check=hook, seed=args.seed)
        npz_path, json_path = rps.save_reachable_pose_set(args.out_dir, result)
        print(f"[contact-hook] wrote {npz_path} {json_path} counts={result['manifest']['counts']}")
        env.close()
        return 0
    finally:
        simulation_app.close()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
