"""EE-pose + base-velocity controller interface (Lab differential IK).

Command = [ee_dpos(3), ee_drot axis-angle(3), gripper(1), vx, vy, wz].
The first 7 values map onto the EXISTING Lab action layout
(``action[0:3]`` position delta, ``action[3:6]`` rotation axis-angle, ``action[6]`` gripper,
waypoints.py docstring lines 6-15); the sanitized JEPLO base velocity is appended at ``[7:10]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from policy.interfaces.base import (
    ControllerInterface,
    base_limits_dict,
    float_list,
    load_capabilities_for,
    load_interface_config,
    sanitize_base_velocity,
)

COMMAND_NAMES: tuple[str, ...] = (
    "ee_dx",
    "ee_dy",
    "ee_dz",
    "ee_rx",
    "ee_ry",
    "ee_rz",
    "gripper",
    "vx",
    "vy",
    "wz",
)


class EePoseBaseVel(ControllerInterface):
    name = "ee_pose_base_vel"

    def __init__(
        self,
        capabilities: str | None = None,
        config_path: str | None = None,
    ) -> None:
        cfg = load_interface_config(config_path or self.name)
        self.config = cfg
        self.capabilities = load_capabilities_for(capabilities or str(cfg["capabilities"]))
        command = cfg["command"]
        self.pos_limit_m = float(command["ee_dpos"]["limit_norm_m"])
        self.rot_limit_rad = float(command["ee_drot"]["limit_norm_rad"])
        self.gripper_min = float(command["gripper"]["min"])
        self.gripper_max = float(command["gripper"]["max"])

    def command_spec(self) -> dict[str, Any]:
        return {
            "interface": self.name,
            "names": list(COMMAND_NAMES),
            "dims": [3, 3, 1, 3],
            "groups": ["ee_dpos", "ee_drot", "gripper", "base_vel"],
            "limits": {
                "ee_dpos_norm_m": self.pos_limit_m,
                "ee_drot_norm_rad": self.rot_limit_rad,
                "gripper": [self.gripper_min, self.gripper_max],
                "base_vel": base_limits_dict(self.capabilities),
            },
            "capabilities": self.capabilities.name,
        }

    def validate(self, cmd: Any) -> np.ndarray:
        arr = float_list(cmd, len(COMMAND_NAMES), "ee_pose_base_vel command")
        pos_norm = float(np.linalg.norm(arr[0:3]))
        if pos_norm > self.pos_limit_m + 1e-9:
            raise ValueError(
                f"ee_dpos norm {pos_norm:.6f} m exceeds limit {self.pos_limit_m} m"
            )
        rot_norm = float(np.linalg.norm(arr[3:6]))
        if rot_norm > self.rot_limit_rad + 1e-9:
            raise ValueError(
                f"ee_drot norm {rot_norm:.6f} rad exceeds limit {self.rot_limit_rad} rad"
            )
        grip = float(arr[6])
        if not (self.gripper_min - 1e-9 <= grip <= self.gripper_max + 1e-9):
            raise ValueError(
                f"gripper {grip} outside [{self.gripper_min}, {self.gripper_max}]"
            )
        return arr

    def sanitized_base_velocity(self, cmd: Any) -> np.ndarray:
        arr = self.validate(cmd)
        return sanitize_base_velocity(arr[7], arr[8], arr[9], self.capabilities)

    def to_env_action(
        self, cmd: Any, state: Mapping[str, Any] | None = None
    ) -> np.ndarray:
        arr = self.validate(cmd)
        base = sanitize_base_velocity(arr[7], arr[8], arr[9], self.capabilities)
        return np.concatenate([arr[0:7], base]).astype(float)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": "controller_interface",
            "command": self.command_spec(),
            "env_action": {
                "dim": 10,
                "layout": [
                    "action[0:3] ee_dpos (Lab DiffIK position action)",
                    "action[3:6] ee_drot axis-angle (Lab DiffIK rotation action)",
                    "action[6] gripper (+1 open, -1 close)",
                    "action[7:10] JEPLO-sanitized base velocity [vx, vy, wz]",
                ],
            },
            "base_rules": "JEPLO: nonzero planar speed < min_nonzero_speed -> 0; hard zero stop; caps clipped",
            "notes": "priority leg policy consumes the base velocity; arm controller consumes action[0:7]",
        }
