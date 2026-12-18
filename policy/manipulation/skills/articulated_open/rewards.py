"""Pure reward math for the articulated_open RL teacher (DoorMan stage-gated rewards).

First-pass values in ``teacher.yaml`` are INFERRED starting points citing the Isaac Lab 3.0
``Isaac-Open-Drawer-Franka`` cabinet env (``isaaclab_tasks.core.cabinet``): approach_ee_handle 2.0
(threshold 0.2), align_ee_handle 0.5, align_grasp_around_handle 0.125, grasp_handle 0.5
(threshold 0.03), open_drawer_bonus 7.5, multi_stage_open_drawer 1.0, action_rate_l2 -0.01,
joint_vel_l2 -0.0001 (``cabinet_env_cfg.py`` RewardsCfg, lines 280-317), plus DoorMan-style
stage-conditioned hold/unlatch terms.

Numpy functions are the CPU-tested source of truth; ``torch_term_value`` mirrors them for the Isaac
Lab reward manager (imported lazily; tested in the torch CPU venv). All functions operate on arrays
with the env axis leading and return a float array/tensor of shape (num_envs,).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from common.cerberus_description.go2_arx5_spec import GRIPPER_OPEN_M

APPROACH_THRESHOLD_M = 0.20  # Lab cabinet RewardsCfg approach_ee_handle threshold
GRASP_THRESHOLD_M = 0.03  # Lab cabinet RewardsCfg grasp_handle threshold
HANDLE_DISTANCE_M = 0.10  # INFERRED stage ee_at_handle proximity (teacher_env default)
OPEN_THRESHOLD_FALLBACK = 0.33  # skill.yaml strict_success.open_threshold

STAGE_TERM_NAMES = (
    "approach_ee_handle",
    "align_ee_handle",
    "grasp_handle",
    "align_grasp_around_handle",
    "stage_progress",
    "joint_vel_l2",
    "hold_bonus",
    "success_hold",
    "unlatch_turn",
    "handle_contact_bonus",
)


def approach_ee_handle(distance, threshold: float = APPROACH_THRESHOLD_M):
    """Lab cabinet mdp.approach_ee_handle: (1/(1+d^2))^2, doubled within threshold."""
    d = np.asarray(distance, dtype=np.float64)
    base = np.power(1.0 / (1.0 + d * d), 2)
    return np.where(d <= float(threshold), 2.0 * base, base)


def align_ee_handle(ee_x, ee_z, handle_x, handle_y):
    """Lab cabinet mdp.align_ee_handle on EE/handle frame axes (..., 3)."""
    ex = np.asarray(ee_x, dtype=np.float64)
    ez = np.asarray(ee_z, dtype=np.float64)
    hx = np.asarray(handle_x, dtype=np.float64)
    hy = np.asarray(handle_y, dtype=np.float64)
    align_z = np.sum(ez * (-hx), axis=-1)
    align_x = np.sum(ex * (-hy), axis=-1)
    return 0.5 * (np.sign(align_z) * align_z**2 + np.sign(align_x) * align_x**2)


def align_grasp_around_handle(handle_z, left_z, right_z):
    """Lab cabinet mdp.align_grasp_around_handle: left finger above, right finger below."""
    hz = np.asarray(handle_z, dtype=np.float64)
    lz = np.asarray(left_z, dtype=np.float64)
    rz = np.asarray(right_z, dtype=np.float64)
    return (rz < hz) & (lz > hz)


def grasp_handle(
    distance,
    threshold: float = GRASP_THRESHOLD_M,
    gripper_joint_pos=0.0,
    open_joint_pos: float = GRIPPER_OPEN_M,
):
    """Lab cabinet mdp.grasp_handle: is_close * sum(open_joint_pos - gripper_joint_pos)."""
    d = np.asarray(distance, dtype=np.float64)
    q = np.asarray(gripper_joint_pos, dtype=np.float64)
    is_close = d <= float(threshold)
    deficit = np.sum(float(open_joint_pos) - q, axis=-1)
    return is_close.astype(np.float64) * deficit


def stage_progress(joint_fraction, open_threshold: float = OPEN_THRESHOLD_FALLBACK):
    """DoorMan-style stage progress: 0 at closed, 1 at the 33% open threshold."""
    frac = np.asarray(joint_fraction, dtype=np.float64)
    return np.clip(frac / float(open_threshold), 0.0, 1.0)


def joint_vel_l2(joint_vel):
    """Lab cabinet mdp.joint_vel_l2: sum of squared joint velocities over joints."""
    v = np.asarray(joint_vel, dtype=np.float64)
    return np.sum(np.square(v), axis=-1)


def action_rate_l2(action, prev_action):
    """Lab cabinet mdp.action_rate_l2: sum of squared action differences."""
    a = np.asarray(action, dtype=np.float64)
    pa = np.asarray(prev_action, dtype=np.float64)
    return np.sum(np.square(a - pa), axis=-1)


def hold_bonus(joint_fraction, open_threshold: float = OPEN_THRESHOLD_FALLBACK):
    """Hold-stage bonus: pays while the joint is at/above the open threshold."""
    frac = np.asarray(joint_fraction, dtype=np.float64)
    return (frac >= float(open_threshold) - 1e-12).astype(np.float64)


def success_hold(predicate_satisfied):
    """Success bonus where the 33%-held-1s predicate is satisfied."""
    return np.asarray(predicate_satisfied, dtype=bool).astype(np.float64)


def unlatch_turn(turn_fraction):
    """Door unlatch/turn progress: 0 untouched, 1 fully unlatched/turned."""
    tf = np.asarray(turn_fraction, dtype=np.float64)
    return np.clip(tf, 0.0, 1.0)


def handle_contact_bonus(grasp_acquired):
    """Door handle-contact bonus proxy (1 while grasped/contacting the handle)."""
    return np.asarray(grasp_acquired, dtype=bool).astype(np.float64)


def stage_gate(stage_idx, stage_index: int):
    """Boolean gate: True only for envs currently in ``stage_index``."""
    return np.asarray(stage_idx, dtype=np.int64) == int(stage_index)


def gated_value(raw_value, stage_idx, stage_index: int):
    """Zero a raw term value outside its stage."""
    raw = np.asarray(raw_value, dtype=np.float64)
    gate = stage_gate(stage_idx, stage_index).astype(np.float64)
    return raw * gate


def term_from_inputs(term_name: str, inputs: Mapping[str, Any]):
    """Evaluate a stage term's pure value from a state-input mapping (CPU)."""
    if term_name == "approach_ee_handle":
        return approach_ee_handle(inputs["distance"], inputs.get("threshold", APPROACH_THRESHOLD_M))
    if term_name == "align_ee_handle":
        return align_ee_handle(
            inputs["ee_x"], inputs["ee_z"], inputs["handle_x"], inputs["handle_y"]
        )
    if term_name == "align_grasp_around_handle":
        return align_grasp_around_handle(
            inputs["handle_z"], inputs["left_z"], inputs["right_z"]
        )
    if term_name == "grasp_handle":
        return grasp_handle(
            inputs["distance"],
            inputs.get("threshold", GRASP_THRESHOLD_M),
            inputs.get("gripper_joint_pos", 0.0),
            inputs.get("open_joint_pos", GRIPPER_OPEN_M),
        )
    if term_name == "stage_progress":
        return stage_progress(inputs["joint_fraction"], inputs["open_threshold"])
    if term_name == "joint_vel_l2":
        return joint_vel_l2(inputs["joint_vel"])
    if term_name == "hold_bonus":
        return hold_bonus(inputs["joint_fraction"], inputs["open_threshold"])
    if term_name == "success_hold":
        return success_hold(inputs["predicate_satisfied"])
    if term_name == "unlatch_turn":
        return unlatch_turn(inputs["turn_fraction"])
    if term_name == "handle_contact_bonus":
        return handle_contact_bonus(inputs["grasp_acquired"])
    raise ValueError(f"unknown stage reward term {term_name!r}; known: {list(STAGE_TERM_NAMES)}")


def torch_term_value(term_name: str, inputs: Mapping[str, Any]):
    """Torch mirror of :func:`term_from_inputs` for Lab's vsim reward manager."""
    import torch

    if term_name == "approach_ee_handle":
        d = torch.as_tensor(inputs["distance"], dtype=torch.float32)
        base = torch.pow(1.0 / (1.0 + d * d), 2)
        return torch.where(d <= float(inputs.get("threshold", APPROACH_THRESHOLD_M)), 2.0 * base, base)
    if term_name == "align_ee_handle":
        ex = torch.as_tensor(inputs["ee_x"], dtype=torch.float32)
        ez = torch.as_tensor(inputs["ee_z"], dtype=torch.float32)
        hx = torch.as_tensor(inputs["handle_x"], dtype=torch.float32)
        hy = torch.as_tensor(inputs["handle_y"], dtype=torch.float32)
        align_z = torch.sum(ez * (-hx), dim=-1)
        align_x = torch.sum(ex * (-hy), dim=-1)
        return 0.5 * (torch.sign(align_z) * align_z**2 + torch.sign(align_x) * align_x**2)
    if term_name == "align_grasp_around_handle":
        hz = torch.as_tensor(inputs["handle_z"], dtype=torch.float32)
        lz = torch.as_tensor(inputs["left_z"], dtype=torch.float32)
        rz = torch.as_tensor(inputs["right_z"], dtype=torch.float32)
        return ((rz < hz) & (lz > hz)).to(torch.float32)
    if term_name == "grasp_handle":
        d = torch.as_tensor(inputs["distance"], dtype=torch.float32)
        q = torch.as_tensor(inputs.get("gripper_joint_pos", 0.0), dtype=torch.float32)
        is_close = (d <= float(inputs.get("threshold", GRASP_THRESHOLD_M))).to(torch.float32)
        deficit = torch.sum(
            float(inputs.get("open_joint_pos", GRIPPER_OPEN_M)) - q, dim=-1
        )
        return is_close * deficit
    if term_name == "stage_progress":
        frac = torch.as_tensor(inputs["joint_fraction"], dtype=torch.float32)
        return torch.clamp(frac / float(inputs["open_threshold"]), 0.0, 1.0)
    if term_name == "joint_vel_l2":
        v = torch.as_tensor(inputs["joint_vel"], dtype=torch.float32)
        return torch.sum(torch.square(v), dim=-1)
    if term_name == "hold_bonus":
        frac = torch.as_tensor(inputs["joint_fraction"], dtype=torch.float32)
        return (frac >= float(inputs["open_threshold"]) - 1e-12).to(torch.float32)
    if term_name == "success_hold":
        return torch.as_tensor(inputs["predicate_satisfied"], dtype=torch.bool).to(torch.float32)
    if term_name == "unlatch_turn":
        return torch.clamp(torch.as_tensor(inputs["turn_fraction"], dtype=torch.float32), 0.0, 1.0)
    if term_name == "handle_contact_bonus":
        return torch.as_tensor(inputs["grasp_acquired"], dtype=torch.bool).to(torch.float32)
    raise ValueError(f"unknown stage reward term {term_name!r}; known: {list(STAGE_TERM_NAMES)}")


__all__ = [
    "APPROACH_THRESHOLD_M",
    "GRASP_THRESHOLD_M",
    "HANDLE_DISTANCE_M",
    "OPEN_THRESHOLD_FALLBACK",
    "STAGE_TERM_NAMES",
    "action_rate_l2",
    "align_ee_handle",
    "align_grasp_around_handle",
    "approach_ee_handle",
    "gated_value",
    "grasp_handle",
    "handle_contact_bonus",
    "hold_bonus",
    "joint_vel_l2",
    "stage_gate",
    "stage_progress",
    "success_hold",
    "term_from_inputs",
    "torch_term_value",
    "unlatch_turn",
]
