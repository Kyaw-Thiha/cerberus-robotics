"""Frozen arm-aware v2 leg-policy bridge: drives the 12 Go2 leg joints from the base velocity command."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
_PLUGIN_ROOT = REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3"


def _import_deploy():
    plugin = str(_PLUGIN_ROOT)
    if plugin not in sys.path:
        sys.path.insert(0, plugin)
    from deploy import jepa_encoder_infer as je
    from deploy import lidar_to_depth_image as l2d

    return je, l2d


def leg_observation(
    *,
    base_ang_vel: Sequence[float],
    projected_gravity: Sequence[float],
    command_xyz: Sequence[float],
    leg_pos: Mapping[str, float],
    leg_vel: Mapping[str, float],
    arm_pos: Mapping[str, float],
    arm_vel: Mapping[str, float],
    dcpc: Sequence[float],
    depth: np.ndarray,
) -> dict[str, Any]:
    """Observation dict expected by ``LegPolicyRunner.act``."""
    cmd = np.asarray(command_xyz, dtype=np.float32).reshape(3)
    return {
        "base_ang_vel": np.asarray(base_ang_vel, dtype=np.float32).reshape(3),
        "projected_gravity": np.asarray(projected_gravity, dtype=np.float32).reshape(3),
        "command": {"vx": float(cmd[0]), "vy": float(cmd[1]), "wz": float(cmd[2])},
        "joint_pos": {str(k): float(v) for k, v in leg_pos.items()},
        "joint_vel": {str(k): float(v) for k, v in leg_vel.items()},
        "arm_joint_pos": {str(k): float(v) for k, v in arm_pos.items()},
        "arm_joint_vel": {str(k): float(v) for k, v in arm_vel.items()},
        "dcpc": np.asarray(dcpc, dtype=np.float32).reshape(5),
        "depth": np.asarray(depth, dtype=np.float32),
    }


class FrozenLegBridge:
    """Per-env frozen leg-policy runners over one shared ONNX session pair."""

    def __init__(
        self,
        models_dir: str | Path | None,
        num_envs: int,
        *,
        default_joint_pos: Mapping[str, float] | None = None,
        arm_default_joint_pos: Mapping[str, float] | None = None,
        seed: int = 0,
        sessions_factory: Any = None,
    ) -> None:
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        self.num_envs = int(num_envs)
        je, l2d = _import_deploy()
        if sessions_factory is None:
            if not models_dir:
                raise ValueError(
                    "frozen leg policy models_dir is required (JEPLO v2 exported ONNX pair: "
                    "policy.onnx + sensor_estimator.onnx)"
                )
            sessions_factory = lambda: je.open_onnx_sessions(models_dir, arm_aware=True)
        encoder, actor = sessions_factory()
        self.joint_order = tuple(je.JOINT_ORDER)
        self.arm_joint_names = tuple(je.ARM_JOINT_NAMES)
        self._runners = [
            je.LegPolicyRunner(
                encoder,
                actor,
                arm_aware=True,
                default_joint_pos=default_joint_pos,
                arm_default_joint_pos=arm_default_joint_pos,
                arm_pos_scale=1.0,
                arm_vel_scale=1.0,
                dcpc_scale=1.0,
                arm_occlusion=False,  # skip per-env 1500-ray mask (~4 ms/env-step)
            )
            for _ in range(self.num_envs)
        ]
        self._depth_accumulators = [
            l2d.SphericalDepthAccumulator(seed=int(seed) + i) for i in range(self.num_envs)
        ]
        self._depth_latest = [
            acc.depth_image.astype("float32") for acc in self._depth_accumulators
        ]

    def reset(self, env_ids: Sequence[int] | np.ndarray | None = None) -> None:
        ids = range(self.num_envs) if env_ids is None else [int(i) for i in env_ids]
        for i in ids:
            self._runners[i].reset()
            self._depth_accumulators[i].reset()
            self._depth_latest[i] = self._depth_accumulators[i].depth_image.astype("float32")

    def update_depth(
        self,
        env_idx: int,
        hits_world: Any,
        sensor_pos_w: Sequence[float],
        sensor_quat_xyzw: Sequence[float],
        step_counter: int,
    ) -> np.ndarray:
        published = self._depth_accumulators[int(env_idx)].update_hits(
            np.asarray(hits_world, dtype=np.float64),
            np.asarray(sensor_pos_w, dtype=np.float64),
            np.asarray(sensor_quat_xyzw, dtype=np.float64),
            int(step_counter),
        )
        if published is not None:
            self._depth_latest[int(env_idx)] = np.asarray(published, dtype="float32")
        return self.depth_image(env_idx)

    def depth_image(self, env_idx: int) -> np.ndarray:
        return self._depth_latest[int(env_idx)].astype("float32", copy=True)

    def act(self, env_idx: int, observation: Mapping[str, Any]) -> dict[str, Any]:
        return self._runners[int(env_idx)].act(observation)

    def act_many(self, observations: Sequence[Mapping[str, Any]]) -> np.ndarray:
        """Run every env's runner and stack ``joint_targets_array`` into ``(num_envs, 12)``."""
        if len(observations) != self.num_envs:
            raise ValueError(
                f"expected {self.num_envs} observations, got {len(observations)}"
            )
        targets = [
            self.act(i, obs)["joint_targets_array"] for i, obs in enumerate(observations)
        ]
        return np.stack(targets, axis=0).astype(np.float32)

    @property
    def estimator_calls(self) -> int:
        return int(sum(r.estimator_calls for r in self._runners))

    @property
    def actor_calls(self) -> int:
        return int(sum(r.actor_calls for r in self._runners))


__all__ = ["FrozenLegBridge", "leg_observation"]
