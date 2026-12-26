"""Per-robot payload mass estimate from arm torques, added to the arm gravity help."""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from common.cerberus_description.go2_arx5_spec import GRIPPER_JOINT_NAMES

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(__file__).with_name("configs") / "weight_estimator.yaml"


@dataclass(frozen=True)
class WeightEstimatorConfig:
    """Switch, output limits, filter and slow/closed gate values."""

    enabled: bool
    max_kg: float
    filter_time_s: float
    max_rate_kg_s: float
    arm_slow_rad_s: float
    gripper_closed_min_m: float
    gripper_closed_below_m: float
    gripper_open_above_m: float


def _parse_switch(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("on", "off"):
        return value == "on"
    raise ValueError(f"weight estimator enabled must be 'on', 'off' or a bool, got {value!r}")


def load_config(path: str | Path | None = None, *, enabled: str | bool | None = None) -> WeightEstimatorConfig:
    """Load the YAML config; ``enabled`` overrides the switch when given."""
    p = CONFIG_PATH if path is None else Path(path)
    with open(p, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: weight estimator config must be a mapping")
    switch = raw["enabled"] if enabled is None else enabled
    cfg = WeightEstimatorConfig(
        enabled=_parse_switch(switch),
        max_kg=float(raw["max_kg"]),
        filter_time_s=float(raw["filter_time_s"]),
        max_rate_kg_s=float(raw["max_rate_kg_s"]),
        arm_slow_rad_s=float(raw["arm_slow_rad_s"]),
        gripper_closed_min_m=float(raw["gripper_closed_min_m"]),
        gripper_closed_below_m=float(raw["gripper_closed_below_m"]),
        gripper_open_above_m=float(raw["gripper_open_above_m"]),
    )
    if cfg.max_kg <= 0.0:
        raise ValueError(f"max_kg must be > 0, got {cfg.max_kg}")
    if cfg.filter_time_s <= 0.0:
        raise ValueError(f"filter_time_s must be > 0, got {cfg.filter_time_s}")
    if cfg.max_rate_kg_s <= 0.0:
        raise ValueError(f"max_rate_kg_s must be > 0, got {cfg.max_rate_kg_s}")
    if cfg.arm_slow_rad_s < 0.0:
        raise ValueError(f"arm_slow_rad_s must be >= 0, got {cfg.arm_slow_rad_s}")
    if not 0.0 <= cfg.gripper_closed_min_m < cfg.gripper_closed_below_m < cfg.gripper_open_above_m:
        raise ValueError(
            "gripper thresholds need 0 <= min < closed_below < open_above, got "
            f"{cfg.gripper_closed_min_m} / {cfg.gripper_closed_below_m} / {cfg.gripper_open_above_m}"
        )
    return cfg


def _gravity_module():
    name = "_weight_estimator_gravity"
    module = sys.modules.get(name)
    if module is None:
        path = REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/gravity.py"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def _tensor(value: Any) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        proxy = getattr(value, "torch", None)
        if proxy is not None and not callable(proxy):
            value = proxy
        else:
            value = torch.as_tensor(value)
    return value


def _ids(value: Any, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.long, device=device).reshape(-1)


class WeightEstimator:
    """Holds one filtered payload estimate per robot; feed its output into the arm gravity help.

    State is per robot and only the reset rows are cleared. With the switch off every output is zero.
    """

    def __init__(self, config: WeightEstimatorConfig | None = None, *, urdf_path: str | Path | None = None) -> None:
        self.config = load_config() if config is None else config
        self.urdf_path = None if urdf_path is None else Path(urdf_path)
        self._kg: torch.Tensor | None = None

    def reset(self, env_ids: Any = None) -> None:
        """Clear estimate rows for ``env_ids`` (all robots when None)."""
        if self._kg is None:
            return
        if env_ids is None:
            self._kg.zero_()
            return
        ids = _ids(env_ids, self._kg.device)
        if ids.numel():
            self._kg[ids] = 0.0

    def update(self, robot: Any, arm_joint_ids: Any, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate from the robot's simulated joint state and applied torque; returns (kg, scale)."""
        data = robot.data
        joint_pos = _tensor(data.joint_pos)
        joint_vel = _tensor(data.joint_vel)
        motor_torque = _tensor(data.applied_torque)
        base_quat = _tensor(data.root_quat_w)
        names = tuple(str(n) for n in robot.joint_names)
        missing = [n for n in GRIPPER_JOINT_NAMES if n not in names]
        if missing:
            raise ValueError(f"robot joint names are missing gripper joints {missing}")
        finger_ids = [names.index(n) for n in GRIPPER_JOINT_NAMES]
        arm_ids = _ids(arm_joint_ids, joint_pos.device)
        n = joint_pos.shape[0]
        return self.update_values(
            arm_q=joint_pos[:, arm_ids],
            arm_vel=joint_vel[:, arm_ids],
            finger_q=joint_pos[:, finger_ids],
            base_quat=base_quat[:n],
            motor_torque=motor_torque[:, arm_ids],
            dt=dt,
        )

    def update_values(
        self,
        *,
        arm_q: torch.Tensor,
        arm_vel: torch.Tensor,
        finger_q: torch.Tensor,
        base_quat: torch.Tensor,
        motor_torque: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One control step on tensors: payload kg (N,) and gravity-help scale (N,)."""
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        arm_q = _tensor(arm_q).to(torch.float32)
        arm_vel = _tensor(arm_vel).to(device=arm_q.device, dtype=torch.float32)
        finger_q = _tensor(finger_q).to(device=arm_q.device, dtype=torch.float32)
        base_quat = _tensor(base_quat).to(device=arm_q.device, dtype=torch.float32)
        motor_torque = _tensor(motor_torque).to(device=arm_q.device, dtype=torch.float32)
        n = arm_q.shape[0]
        if self._kg is None or self._kg.shape[0] != n or self._kg.device != arm_q.device:
            self._kg = torch.zeros(n, device=arm_q.device, dtype=torch.float32)
        cfg = self.config
        ones = torch.ones(n, device=arm_q.device, dtype=torch.float32)
        if not cfg.enabled:
            return torch.zeros_like(self._kg), ones

        gravity = _gravity_module()
        extra: dict[str, Any] = {} if self.urdf_path is None else {"urdf_path": self.urdf_path}
        # motor_torque is the applied torque including the help already written; subtracting the
        # unclipped arm-only torque leaves the payload's holding torque.
        tau_arm = gravity.arm_point_load_torques(arm_q, finger_q, base_quat, 0.0, **extra)
        tau_unit = gravity.arm_point_load_torques(arm_q, finger_q, base_quat, 1.0, **extra) - tau_arm
        denom = (tau_unit * tau_unit).sum(dim=-1)
        kg_raw = ((motor_torque - tau_arm) * tau_unit).sum(dim=-1) / denom.clamp_min(1e-6)
        kg_raw = kg_raw.clamp(0.0, cfg.max_kg)

        finger = finger_q.mean(dim=-1)
        finger_max = finger_q.max(dim=-1).values
        # An object between the fingers holds them above the empty-closed stop; empty and open both fade to zero.
        closed = (finger >= cfg.gripper_closed_min_m) & (finger_max <= cfg.gripper_closed_below_m)
        empty_or_open = (finger < cfg.gripper_closed_min_m) | (finger_max >= cfg.gripper_open_above_m)
        slow = arm_vel.abs().amax(dim=-1) <= cfg.arm_slow_rad_s
        active = closed & slow & (denom > 1e-6)
        target = torch.where(active, kg_raw, torch.where(empty_or_open, torch.zeros_like(kg_raw), self._kg))

        alpha = 1.0 - math.exp(-dt / cfg.filter_time_s)
        max_step = cfg.max_rate_kg_s * dt
        step = (alpha * (target - self._kg)).clamp(-max_step, max_step)
        self._kg = (self._kg + step).clamp(0.0, cfg.max_kg)
        return self._kg, ones


__all__ = ["CONFIG_PATH", "WeightEstimator", "WeightEstimatorConfig", "load_config"]
