"""Structured "arm joint targets + base velocity" controller interface.

The module filename stays ``structured_arm_rollpitch.py`` from the plan, but the implemented
interface is arm joint targets (the six ARX5 joints, supplied by NAME) + gripper + base velocity,
with arm-mount roll/pitch FIXED AT 0. Roll/pitch is NOT a trained command in v2.

DCPC-from-FK: ``dcpc_goal_from_fk(q_arm)`` computes the arm forward-kinematics TCP position of the
commanded joint targets. This DCPC goal is INFERRED (kinematics only) until the GPU joint-target
run passes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from common.cerberus_description.go2_arx5_spec import (
    ARX5_ARM_JOINTS,
    ARX5_JOINT_LIMITS_RAD,
)
from policy.interfaces.arx5_kinematics import (
    KinematicChain,
    fk_position,
    load_arx5_chain,
)
from policy.interfaces.base import (
    ControllerInterface,
    base_limits_dict,
    load_capabilities_for,
    load_interface_config,
    named_values,
    sanitize_base_velocity,
)

BASE_CHANNELS: tuple[str, ...] = ("gripper", "vx", "vy", "wz")
COMMAND_NAMES: tuple[str, ...] = (*ARX5_ARM_JOINTS, *BASE_CHANNELS)


class StructuredArmRollPitch(ControllerInterface):
    name = "structured_arm_rollpitch"

    def __init__(
        self,
        capabilities: str | None = None,
        config_path: str | None = None,
        joint_order: Sequence[str] | None = None,
        chain_path: str | None = None,
        urdf_path: str | None = None,
    ) -> None:
        cfg = load_interface_config(config_path or "structured_arm_targets")
        self.config = cfg
        self.capabilities = load_capabilities_for(capabilities or str(cfg["capabilities"]))
        order = tuple(joint_order) if joint_order is not None else ARX5_ARM_JOINTS
        if len(order) != len(ARX5_ARM_JOINTS) or set(order) != set(ARX5_ARM_JOINTS):
            raise ValueError(
                f"joint_order must be a permutation of {list(ARX5_ARM_JOINTS)}, got {list(order)}"
            )
        self.joint_order = order
        self.gripper_min = float(cfg["command"]["gripper"]["min"])
        self.gripper_max = float(cfg["command"]["gripper"]["max"])
        self.roll_pitch_deg = tuple(float(v) for v in cfg.get("roll_pitch_deg", [0.0, 0.0]))
        self.lower = {j: float(ARX5_JOINT_LIMITS_RAD[j][0]) for j in ARX5_ARM_JOINTS}
        self.upper = {j: float(ARX5_JOINT_LIMITS_RAD[j][1]) for j in ARX5_ARM_JOINTS}
        self.chain: KinematicChain = load_arx5_chain(chain_path=chain_path, urdf_path=urdf_path)

    def command_spec(self) -> dict[str, Any]:
        return {
            "interface": self.name,
            "names": list(COMMAND_NAMES),
            "dims": [6, 1, 3],
            "groups": ["arm_joint_targets", "gripper", "base_vel"],
            "joint_order": list(self.joint_order),
            "limits": {
                "arm_joint_targets": {
                    j: [self.lower[j], self.upper[j]] for j in ARX5_ARM_JOINTS
                },
                "gripper": [self.gripper_min, self.gripper_max],
                "base_vel": base_limits_dict(self.capabilities),
            },
            "roll_pitch_deg": list(self.roll_pitch_deg),
            "capabilities": self.capabilities.name,
        }

    def _to_named(self, cmd: Any) -> dict[str, float]:
        if isinstance(cmd, Mapping):
            values = named_values(cmd, COMMAND_NAMES, "structured_arm_rollpitch command")
        else:
            # Sequence order: the configured joint_order, then gripper, vx, vy, wz.
            seq = list(cmd) if isinstance(cmd, Sequence) and not isinstance(cmd, (str, bytes)) else None
            if seq is None or len(seq) != len(COMMAND_NAMES):
                raise ValueError(
                    f"structured_arm_rollpitch command must be a mapping or a sequence of "
                    f"{len(COMMAND_NAMES)} numbers, got {cmd!r}"
                )
            names = (*self.joint_order, *BASE_CHANNELS)
            values = named_values(seq, names, "structured_arm_rollpitch command")
        return values

    def _validated_values(self, cmd: Any) -> dict[str, float]:
        values = self._to_named(cmd)
        grip = values["gripper"]
        if not (self.gripper_min - 1e-9 <= grip <= self.gripper_max + 1e-9):
            raise ValueError(
                f"gripper {grip} outside [{self.gripper_min}, {self.gripper_max}]"
            )
        # Joint targets are clamped to the spec limits in to_env_action; only require finite values.
        if not all(np.isfinite(values[j]) for j in ARX5_ARM_JOINTS):
            raise ValueError("arm joint targets must be finite")
        return values

    def validate(self, cmd: Any) -> np.ndarray:
        values = self._validated_values(cmd)
        return np.array([values[n] for n in COMMAND_NAMES], dtype=float)

    def clamp_joint_targets(self, cmd: Any) -> dict[str, float]:
        values = self._validated_values(cmd)
        return {
            j: float(min(max(values[j], self.lower[j]), self.upper[j]))
            for j in ARX5_ARM_JOINTS
        }

    def to_env_action(
        self, cmd: Any, state: Mapping[str, Any] | None = None
    ) -> np.ndarray:
        values = self._validated_values(cmd)
        targets = {
            j: float(min(max(values[j], self.lower[j]), self.upper[j]))
            for j in ARX5_ARM_JOINTS
        }
        out_order = ARX5_ARM_JOINTS
        if state is not None and state.get("arm_joint_names") is not None:
            out_order = tuple(str(n) for n in state["arm_joint_names"])
            if len(out_order) != len(ARX5_ARM_JOINTS) or set(out_order) != set(ARX5_ARM_JOINTS):
                raise ValueError(
                    f"state['arm_joint_names'] must be a permutation of "
                    f"{list(ARX5_ARM_JOINTS)}, got {list(out_order)}"
                )
        joints_out = np.array([targets[j] for j in out_order], dtype=float)
        grip = float(min(max(values["gripper"], self.gripper_min), self.gripper_max))
        base = sanitize_base_velocity(
            values["vx"], values["vy"], values["wz"], self.capabilities
        )
        return np.concatenate([joints_out, [grip], base]).astype(float)

    def dcpc_goal_from_fk(self, q_arm: Mapping[str, Any] | Sequence[float]) -> np.ndarray:
        """DCPC goal = forward kinematics of the commanded arm joints (INFERRED, kinematics only)."""
        if isinstance(q_arm, Mapping):
            values = named_values(
                q_arm, ARX5_ARM_JOINTS, "q_arm"
            )
        else:
            seq = list(q_arm) if isinstance(q_arm, Sequence) and not isinstance(q_arm, (str, bytes)) else None
            if seq is None or len(seq) != len(ARX5_ARM_JOINTS):
                raise ValueError(
                    f"q_arm must be a mapping or a sequence of {len(ARX5_ARM_JOINTS)} numbers"
                )
            values = named_values(seq, self.joint_order, "q_arm")
        return fk_position(self.chain, {j: values[j] for j in ARX5_ARM_JOINTS})

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": "controller_interface",
            "command": self.command_spec(),
            "env_action": {
                "dim": 10,
                "layout": [
                    "action[0:6] arm joint position targets (order = state['arm_joint_names'] or spec order)",
                    "action[6] gripper (+1 open, -1 close)",
                    "action[7:10] JEPLO-sanitized base velocity [vx, vy, wz]",
                ],
            },
            "roll_pitch_deg": list(self.roll_pitch_deg),
            "notes": (
                "arm-mount roll/pitch fixed at 0 and NOT a trained command in v2; "
                "DCPC-from-FK is INFERRED until the GPU joint-target run passes"
            ),
        }
