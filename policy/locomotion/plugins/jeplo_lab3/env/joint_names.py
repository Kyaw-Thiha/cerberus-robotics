# Copyright (c) 2026 Cerberus (glue only; plugin GPL-3.0, see README.md).
"""Joint/body name contracts for the JEPLO Lab 3.0 env port (pure python, CPU-import-safe).

Names only — runtime order on the fused GO2_ARX5 robot interleaves arm joints between the leg
groups, so every tensor slice is selected by these names via ``find_joints``/``find_sensors``.
"""

from __future__ import annotations

from collections.abc import Sequence

# JEPLO's policy joint order (go2_parkour/tasks/go2_loco_env.py:62-75): all hips, all thighs, all calves.
POLICY_JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)
POLICY_JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(POLICY_JOINT_NAMES)}

ARM_JOINT_NAMES: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
ARM_JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(ARM_JOINT_NAMES)}
FEET_NAMES: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")

# 19 contact-force channels for the JEPLO 50-D privileged block in the ASSUMED JEPLO order: base,
# Head_upper, Head_lower (the two head links are absent on the fused GO2_ARX5 USD, zero-padded by
# select_indices_or_zero_pad), 4 hips, 4 thighs, 4 calves, 4 feet.  INFERRED/ASSUMED: this order is
# verified only against the URDF body list (base, Head_upper, Head_lower, FL/FR/RL/RR_hip, ...) and
# the type-major joint order; JEPLO's own code records only `# (num_envs, 19)` and resolves feet by
# name.  Box A step 3c prints `contact_sensor.body_names` (and env/smoke_arm_aware.py records them in
# its JSON) to check it; if the real sensor order differs, reorder before the warm start
# (`weight_expansion` tags) or zero the 19 columns on warm start.  Arm-body contact forces
# (ARM_CONTACT_BODY_NAMES) go into the privileged arm block (see layout_spec ARM_PRIV_EXTRA_TERMS)
# and are scaled by 0.01 like the 19-slot block.
JEPLO_CONTACT_BODY_NAMES: tuple[str, ...] = (
    "base",
    "Head_upper",
    "Head_lower",
    "FL_hip",
    "FR_hip",
    "RL_hip",
    "RR_hip",
    "FL_thigh",
    "FR_thigh",
    "RL_thigh",
    "RR_thigh",
    "FL_calf",
    "FR_calf",
    "RL_calf",
    "RR_calf",
    "FL_foot",
    "FR_foot",
    "RL_foot",
    "RR_foot",
)
# Arm-body contact forces (privileged arm block addition, separate from the JEPLO 19 slots).
ARM_CONTACT_BODY_NAMES: tuple[str, ...] = ("base_link", "eef_link")


def select_indices_or_zero_pad(available_names: Sequence[str], desired_names: Sequence[str]) -> list[int]:
    """Indices into ``available_names`` for each desired name; ``-1`` when the body is absent.

    Pure python so the mapping rule is CPU-testable. Callers gather available rows at the
    non-negative entries and leave zero rows at ``-1`` entries (preserves output width).
    """
    lookup = {name: i for i, name in enumerate(available_names)}
    return [lookup.get(name, -1) for name in desired_names]


__all__ = [
    "ARM_CONTACT_BODY_NAMES",
    "ARM_JOINT_INDEX",
    "ARM_JOINT_NAMES",
    "FEET_NAMES",
    "JEPLO_CONTACT_BODY_NAMES",
    "POLICY_JOINT_INDEX",
    "POLICY_JOINT_NAMES",
    "select_indices_or_zero_pad",
]
