"""Separate-body backend: leg policy + batched live whole-body IK for the arm and body pose.

Same ``reset``/``act`` protocol as the joint body. Inputs are the policy observation (legs), the
10-D hand-pose/base-velocity command and measured body pose sensors; outputs are 18 joint targets.
The arm is driven directly by IK (``drives_arm_directly``), and the IK's preferred body pose is
exposed as ``body_command`` for the env so the legs follow the IK's roll, pitch and height.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

_BASE_PATH = Path(__file__).with_name("base.py")
_JOINT_PATH = Path(__file__).with_name("joint_body.py")


def _load_module(name: str, path: Path):
    module = __import__("sys").modules.get(name)
    if module is None:
        import importlib.util
        import sys

        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


_body_base = _load_module("_whole_body_bodies_base", _BASE_PATH)
_joint = _load_module("_whole_body_bodies_joint", _JOINT_PATH)


class SeparateBody(_joint.JointBodyV1):
    card_name = "go2_arx5_separate_body_practice"
    drives_arm_directly = True
    uses_body_sensors = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._ik = None
        self._nominal_height = None
        self.body_command = None
        self.last_ik: dict[str, Any] | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        super()._ensure_loaded()
        from policy.ik.live_ik import LiveBodyIK

        task_name = str(self.card.get("task_config", "separate_body_v2"))
        self._ik = LiveBodyIK(task_config=task_name, device=str(self.device))
        self._nominal_height = float(self._ik.nominal_height)
        self.body_command = None

    def reset(self, env_ids: Any = None) -> None:
        super().reset(env_ids)
        if self._ik is not None:
            self._ik.reset(env_ids)
        if self.body_command is not None:
            ids = None if env_ids is None else (
                env_ids.tolist() if hasattr(env_ids, "tolist") else list(env_ids)
            )
            if ids is None:
                self.body_command[:, :2] = 0.0
                self.body_command[:, 2] = self._nominal_height
            elif ids:
                import torch

                idx = torch.tensor([int(i) for i in ids], dtype=torch.long, device=self.body_command.device)
                self.body_command[idx, :2] = 0.0
                self.body_command[idx, 2] = self._nominal_height

    def _extract_sensors(self, obs: Any, sensors: Any, policy_obs: Any, n: int):
        import torch

        sensor_map = None
        if sensors is not None:
            sensor_map = sensors
        elif obs is not None and hasattr(obs, "keys"):
            try:
                keys = list(obs.keys())
            except Exception:  # noqa: BLE001 - exotic mapping
                keys = []
            if "sensors" in keys:
                sensor_map = obs["sensors"]

        def _as_tensor(value: Any) -> torch.Tensor:
            t = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            t = t.to(device=self.device, dtype=torch.float32)
            if t.ndim == 0:
                return t.expand(n)
            t = t.reshape(-1)
            if t.numel() == 1:
                return t.expand(n)
            if t.numel() != n:
                raise ValueError(f"sensor has {t.numel()} rows for batch {n}")
            return t

        arm_q = None
        if isinstance(sensor_map, Mapping) and {"body_roll", "body_pitch", "body_height"} <= set(sensor_map):
            roll = _as_tensor(sensor_map["body_roll"])
            pitch = _as_tensor(sensor_map["body_pitch"])
            height = _as_tensor(sensor_map["body_height"])
            if sensor_map.get("arm_joint_pos") is not None:
                aq = sensor_map["arm_joint_pos"]
                aq_t = aq if isinstance(aq, torch.Tensor) else torch.as_tensor(aq)
                aq_t = aq_t.to(device=self.device, dtype=torch.float32)
                if aq_t.ndim == 1:
                    aq_t = aq_t.reshape(1, -1)
                if aq_t.shape[0] == 1 and n > 1:
                    aq_t = aq_t.expand(n, -1)
                if aq_t.shape != (n, 6):
                    raise ValueError(f"arm_joint_pos sensor must be ({n},6), got {tuple(aq_t.shape)}")
                arm_q = aq_t
            lock = sensor_map.get("arm_locked")
            if lock is not None:
                lock_t = _as_tensor(lock).to(torch.long)
            else:
                mode = sensor_map.get("arm_mode") if isinstance(sensor_map.get("arm_mode"), str) else None
                if mode is not None:
                    lock_t = torch.full((n,), 1 if mode == "lock" else 0, dtype=torch.long, device=self.device)
                else:
                    lock_t = self._default_lock(n)
        else:
            # Fallback without plumbed sensors: measured tilt from projected gravity, nominal height.
            frame = policy_obs.to(device=self.device, dtype=torch.float32)[:, :77]
            gx, gy, gz = frame[:, 3], frame[:, 4], frame[:, 5]
            pitch = torch.asin(gx.clamp(-1.0, 1.0))
            roll = torch.atan2(-gy, -gz)
            height = torch.full((n,), float(self._nominal_height), dtype=torch.float32, device=self.device)
            lock_t = self._default_lock(n)
            arm_q = frame[:, 45:51]
        return roll, pitch, height, lock_t, arm_q

    def _default_lock(self, n: int):
        import torch

        mode = str(self.card.get("arm_mode", "reach"))
        return torch.full((n,), 1 if mode == "lock" else 0, dtype=torch.long, device=self.device)

    def _write_body_command_obs(self, policy_obs: Any, out: dict[str, Any]) -> Any:
        """Put this step's IK body pose into the current observation frames the leg policy reads."""
        import torch

        modified = policy_obs.clone()
        values = torch.stack(
            [out["body_roll"], out["body_pitch"], out["body_height"] - float(self._nominal_height)], dim=-1
        ).to(device=modified.device, dtype=modified.dtype)
        sl = self._layout.frame_slices["hand_pos_err"]
        modified[:, sl.start:sl.stop] = values
        priv_start = self._layout.obs_proprio_hist_dim + self._layout.height_scan_dim
        priv_hand = self._layout.priv_slices["hand"]
        priv_slice = slice(priv_start + priv_hand.start, priv_start + priv_hand.start + 3)
        if priv_slice.stop <= modified.shape[1]:
            modified[:, priv_slice] = values
        critic_start = self._layout.obs_critic_proprio_range[0]
        critic_slice = slice(critic_start + sl.start, critic_start + sl.stop)
        if critic_slice.stop <= modified.shape[1]:
            modified[:, critic_slice] = values
        return modified

    def act(self, obs: Any, command: Any, sensors: Any = None) -> Any:
        import torch

        if not self._loaded:
            self._ensure_loaded()
        policy_obs, _depth = _body_base.split_observation(obs)
        policy_obs_t = torch.as_tensor(policy_obs, dtype=torch.float32, device=self.device)
        n = policy_obs_t.shape[0]
        cmd = _body_base.normalize_command(command, torch, n, self.device)
        roll, pitch, height, locked, arm_q = self._extract_sensors(obs, sensors, policy_obs_t, n)
        out = self._ik.solve(
            cmd[:, 0:3], cmd[:, 3:7], roll, pitch, height, arm_mode=locked, measured_arm=arm_q
        )
        self.body_command = torch.stack([out["body_roll"], out["body_pitch"], out["body_height"]], dim=-1)
        self.last_ik = out
        # Run the IK before the leg network and show the legs this step's IK body command.
        patched_policy_obs = self._write_body_command_obs(policy_obs_t, out)
        if isinstance(obs, Mapping):
            patched_obs = dict(obs)
            patched_obs["policy"] = patched_policy_obs
        elif obs is None or not hasattr(obs, "keys"):
            patched_obs = patched_policy_obs
        else:
            try:
                patched_obs = {key: obs[key] for key in obs.keys()}
                patched_obs["policy"] = patched_policy_obs
            except Exception:  # noqa: BLE001 - exotic mapping
                patched_obs = patched_policy_obs
        base_targets = super().act(patched_obs, command)
        targets = base_targets.clone()
        targets[:, 12:] = out["arm_joint_pos"].clamp(min=self._soft_low, max=self._soft_high)
        return targets

__all__ = ["SeparateBody"]
