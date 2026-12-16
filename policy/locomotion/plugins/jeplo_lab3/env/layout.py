# Copyright (c) 2026 Cerberus (glue; plugin GPL-3.0, see README.md).
"""Env-facing adapter over the single-source layout contract (non-GPL).

The authoritative layout is ``policy/locomotion/jeplo_layout/layout_spec.py`` (pure python,
not JEPLO-derived; the plugin imports it, never the reverse).  This module ONLY adds the
rich per-term/per-column naming the env uses:

- ``FLAT_V1_LAYOUT`` — JEPLO ``go2_parkour`` (45-D frame x 10, 300 height, 50 privileged,
  45 critic proprio = 845);
- ``ARM_AWARE_V2_LAYOUT`` — arm-aware v2 (62-D frame = 45 + 6 arm pos + 6 arm vel + 5 DCPC,
  history 10; privileged 50 + 17 + 2 arm-contact = 69; critic proprio 62 = 1051).

Every offset/dim/range/term width comes from ``layout_spec.ObservationLayout``; term names are
the spec's ``BASE_PROPRIO_TERMS`` / ``PRIV_TERMS`` / ``ARM_EXTRA_TERMS`` names.  No torch /
isaaclab imports here.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

try:  # normal package import (GPU box, venv with root conftest stubs)
    from policy.locomotion.jeplo_layout import layout_spec as _spec
except ModuleNotFoundError as _exc:  # CPU laptop: policy.locomotion.__init__ needs isaaclab_tasks
    if _exc.name not in ("isaaclab_tasks", "gymnasium", "isaaclab", "isaaclab.envs", "torch"):
        raise
    _SPEC_PATH = Path(__file__).resolve().parents[3] / "jeplo_layout" / "layout_spec.py"
    import sys as _sys

    _spec_obj = importlib.util.spec_from_file_location("_jeplo_layout_spec_for_env", _SPEC_PATH)
    _spec = importlib.util.module_from_spec(_spec_obj)
    _sys.modules[_spec_obj.name] = _spec
    _spec_obj.loader.exec_module(_spec)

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
ARM_JOINT_NAMES: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
FOOT_NAMES: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
CONTACT_BODY_NAMES: tuple[str, ...] = (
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
ARM_CONTACT_BODY_NAMES: tuple[str, ...] = ("base_link", "eef_link")
DCPC_COLUMN_NAMES: tuple[str, ...] = (
    "dcpc.ee_goal_minus_ee_pos_x",
    "dcpc.ee_goal_minus_ee_pos_y",
    "dcpc.ee_goal_minus_ee_pos_z",
    "dcpc.ee_goal_minus_ee_pos_norm",
    "dcpc.yoshikawa_manipulability",
)

_SPEC_MODULE = _spec

# Column-name generators per spec term name (dimension must equal spec's width).
_FRAME_COLUMNS: dict[str, tuple[str, ...]] = {
    "base_ang_vel": ("base_ang_vel.x", "base_ang_vel.y", "base_ang_vel.z"),
    "projected_gravity": (
        "projected_gravity.x",
        "projected_gravity.y",
        "projected_gravity.z",
    ),
    "cmd_lin_vel": ("velocity_command.vx", "velocity_command.vy"),
    "cmd_ang_vel": ("velocity_command.wz",),
    "leg_joint_pos": tuple(f"leg_joint_pos.{n}" for n in POLICY_JOINT_NAMES),
    "leg_joint_vel": tuple(f"leg_joint_vel.{n}" for n in POLICY_JOINT_NAMES),
    "prev_actions": tuple(f"previous_action.{n}" for n in POLICY_JOINT_NAMES),
    "arm_joint_pos": tuple(f"arm_joint_pos.{n}" for n in ARM_JOINT_NAMES),
    "arm_joint_vel": tuple(f"arm_joint_vel.{n}" for n in ARM_JOINT_NAMES),
    "dcpc": DCPC_COLUMN_NAMES,
}
_PRIV_COLUMNS: dict[str, tuple[str, ...]] = {
    "base_lin_vel": ("base_lin_vel.x", "base_lin_vel.y", "base_lin_vel.z"),
    "foot_clearance": tuple(f"foot_clearance.{n}" for n in FOOT_NAMES),
    "feet_contact": tuple(f"feet_contact.{n}" for n in FOOT_NAMES),
    "terrain_flat_one_hot": ("terrain_flat.flat", "terrain_flat.non_flat"),
    "contact_forces": tuple(f"contact_force.{n}" for n in CONTACT_BODY_NAMES),
    "applied_torque": tuple(f"applied_torque.{n}" for n in POLICY_JOINT_NAMES),
    "stiffness": ("leg_stiffness",),
    "damping": ("leg_damping",),
    "physics_parameters": (
        "physics_parameters.0",
        "physics_parameters.1",
        "physics_parameters.2",
    ),
    "delta_masses": ("delta_mass",),
    "arm_joint_pos": tuple(f"priv_arm_joint_pos.{n}" for n in ARM_JOINT_NAMES),
    "arm_joint_vel": tuple(f"priv_arm_joint_vel.{n}" for n in ARM_JOINT_NAMES),
    "dcpc": tuple(f"priv_{c}" for c in DCPC_COLUMN_NAMES),
    "arm_contact_forces": tuple(f"arm_contact_force.{n}" for n in ARM_CONTACT_BODY_NAMES),
}


@dataclass(frozen=True)
class FrameTerm:
    """A named contiguous block of columns inside one frame/block vector."""

    name: str
    start: int
    stop: int

    def __post_init__(self):
        if self.stop <= self.start:
            raise ValueError(f"term {self.name!r}: stop ({self.stop}) must be > start ({self.start})")

    @property
    def dim(self) -> int:
        return self.stop - self.start

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class FrameLayout:
    """Named term blocks + per-column names for one contiguous vector."""

    terms: tuple[FrameTerm, ...]
    column_names: tuple[str, ...]

    def __post_init__(self):
        if not self.terms:
            raise ValueError("FrameLayout needs at least one term")
        cursor = 0
        seen_terms: set[str] = set()
        for term in self.terms:
            if term.start != cursor:
                raise ValueError(
                    f"terms not contiguous: {term.name!r} starts at {term.start}, expected {cursor}"
                )
            if term.name in seen_terms:
                raise ValueError(f"duplicate term name {term.name!r}")
            seen_terms.add(term.name)
            cursor = term.stop
        if len(self.column_names) != cursor:
            raise ValueError(f"column_names length {len(self.column_names)} != frame dim {cursor}")
        if len(set(self.column_names)) != len(self.column_names):
            raise ValueError("column_names must be unique")

    @property
    def dim(self) -> int:
        return self.terms[-1].stop

    def term(self, name: str) -> FrameTerm:
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(f"unknown term {name!r}; available: {[t.name for t in self.terms]}")

    def term_slice(self, name: str) -> slice:
        return self.term(name).slice

    def column_slice(self, column_name: str) -> slice:
        try:
            index = self.column_names.index(column_name)
        except ValueError as exc:
            raise KeyError(f"unknown column {column_name!r}") from exc
        return slice(index, index + 1)

    def column_names_of(self, term_name: str) -> tuple[str, ...]:
        term = self.term(term_name)
        return tuple(self.column_names[term.start : term.stop])


@dataclass(frozen=True)
class ObservationLayout:
    """Adapter around ``layout_spec.ObservationLayout`` with named frame/block terms."""

    name: str
    arm_aware: bool
    frame: FrameLayout
    history_length: int
    height_scan_dim: int
    privileged: FrameLayout
    critic_proprio: FrameLayout
    spec: object = None

    def __post_init__(self):
        if self.history_length <= 0:
            raise ValueError("history_length must be > 0")
        if self.height_scan_dim <= 0:
            raise ValueError("height_scan_dim must be > 0")
        if self.spec is None:
            raise ValueError("ObservationLayout requires a layout_spec instance")
        if self.proprio_history_slice.start != 0:
            raise ValueError("proprio history must start at 0")
        if self.height_scan_slice.start != self.proprio_history_dim:
            raise ValueError("height scan block not contiguous after proprio history")
        if self.privileged_slice.start != self.height_scan_slice.stop:
            raise ValueError("privileged block not contiguous after height scan")
        if self.critic_proprio_slice.start != self.privileged_slice.stop:
            raise ValueError("critic proprio block not contiguous after privileged")
        if self.observation_space != self.spec.total_obs_dim:
            raise ValueError(
                f"adapted observation_space {self.observation_space} != layout_spec {self.spec.total_obs_dim}"
            )

    # ---- top-level block slices (all from layout_spec ranges) -----------------------------
    @property
    def frame_dim(self) -> int:
        return self.frame.dim

    @property
    def proprio_history_dim(self) -> int:
        return self.spec.obs_proprio_hist_range[1]

    @property
    def proprio_history_slice(self) -> slice:
        start, stop = self.spec.obs_proprio_hist_range
        return slice(start, stop)

    @property
    def height_scan_slice(self) -> slice:
        start, stop = self.spec.obs_height_scan_range
        return slice(start, stop)

    @property
    def privileged_slice(self) -> slice:
        start, stop = self.spec.obs_priv_range
        return slice(start, stop)

    @property
    def critic_proprio_slice(self) -> slice:
        start, stop = self.spec.obs_critic_proprio_range
        return slice(start, stop)

    @property
    def observation_space(self) -> int:
        return self.spec.observation_space

    def top_level_terms(self) -> tuple[FrameTerm, ...]:
        return (
            FrameTerm("proprio_history", self.proprio_history_slice.start, self.proprio_history_slice.stop),
            FrameTerm("height_scan", self.height_scan_slice.start, self.height_scan_slice.stop),
            FrameTerm("privileged", self.privileged_slice.start, self.privileged_slice.stop),
            FrameTerm("critic_proprio", self.critic_proprio_slice.start, self.critic_proprio_slice.stop),
        )

    def block(self, name: str) -> FrameLayout:
        if name == "frame":
            return self.frame
        if name == "privileged":
            return self.privileged
        if name == "critic_proprio":
            return self.critic_proprio
        raise KeyError(f"unknown block {name!r}")

    def legacy_ranges(self) -> Mapping[str, tuple[int, int]]:
        """Top-level slices in the JEPLO cfg naming style (start, stop) pairs."""
        return {
            "obs_proprio_hist_range": self.spec.obs_proprio_hist_range,
            "obs_height_scan_range": self.spec.obs_height_scan_range,
            "obs_priv_range": self.spec.obs_priv_range,
            "obs_critic_proprio_range": self.spec.obs_critic_proprio_range,
        }

    @classmethod
    def flat_v1(cls) -> ObservationLayout:
        spec_layout = _spec.jeplo_v1_layout()
        frame = _frame_from_spec(_spec.BASE_PROPRIO_TERMS, _FRAME_COLUMNS)
        return cls(
            name="flat_v1_jeplo_lab3",
            arm_aware=False,
            frame=frame,
            history_length=spec_layout.history_length,
            height_scan_dim=spec_layout.height_scan_dim,
            privileged=_frame_from_spec(_spec.PRIV_TERMS, _PRIV_COLUMNS),
            critic_proprio=frame,
            spec=spec_layout,
        )

    @classmethod
    def arm_aware_v2(cls) -> ObservationLayout:
        spec_layout = _spec.arm_aware_layout()
        frame = _frame_from_spec(_spec.BASE_PROPRIO_TERMS + _spec.ARM_EXTRA_TERMS, _FRAME_COLUMNS)
        return cls(
            name="arm_aware_v2_jeplo_lab3",
            arm_aware=True,
            frame=frame,
            history_length=spec_layout.history_length,
            height_scan_dim=spec_layout.height_scan_dim,
            privileged=_frame_from_spec(
                _spec.PRIV_TERMS + _spec.ARM_EXTRA_TERMS + _spec.ARM_PRIV_EXTRA_TERMS,
                _PRIV_COLUMNS,
            ),
            critic_proprio=frame,
            spec=spec_layout,
        )


def _frame_from_spec(terms, columns_by_term: Mapping[str, tuple[str, ...]]) -> FrameLayout:
    frame_terms: list[FrameTerm] = []
    columns: list[str] = []
    start = 0
    for name, dim in terms:
        if name not in columns_by_term:
            raise KeyError(f"no column names for layout_spec term {name!r}")
        cols = tuple(columns_by_term[name])
        if len(cols) != int(dim):
            raise ValueError(
                f"term {name!r}: {len(cols)} column names for spec width {dim}"
            )
        stop = start + len(cols)
        frame_terms.append(FrameTerm(name, start, stop))
        columns.extend(cols)
        start = stop
    return FrameLayout(tuple(frame_terms), tuple(columns))


FLAT_V1_LAYOUT: ObservationLayout = ObservationLayout.flat_v1()
ARM_AWARE_V2_LAYOUT: ObservationLayout = ObservationLayout.arm_aware_v2()


def layout_for(arm_aware: bool) -> ObservationLayout:
    """Return the layout for the flat (False) or arm-aware (True) task variant."""
    return ARM_AWARE_V2_LAYOUT if arm_aware else FLAT_V1_LAYOUT


ARM_INTERFACES: tuple[str, ...] = ("ik", "joint_targets")


def layout_for_task(arm_aware: bool, arm_interface: str = "ik") -> ObservationLayout:
    """Layout for any task variant; the arm interface never changes the observation layout."""
    if arm_interface not in ARM_INTERFACES:
        raise ValueError(f"arm_interface must be one of {ARM_INTERFACES}, got {arm_interface!r}")
    return layout_for(bool(arm_aware))


# Convenient slice constants for consumers.
ARM_POS_SLICE = ARM_AWARE_V2_LAYOUT.frame.term_slice("arm_joint_pos")
ARM_VEL_SLICE = ARM_AWARE_V2_LAYOUT.frame.term_slice("arm_joint_vel")
DCPC_SLICE = ARM_AWARE_V2_LAYOUT.frame.term_slice("dcpc")
FRAME_DIM = ARM_AWARE_V2_LAYOUT.frame_dim
HISTORY_LENGTH = ARM_AWARE_V2_LAYOUT.history_length

__all__ = [
    "ARM_AWARE_V2_LAYOUT",
    "ARM_CONTACT_BODY_NAMES",
    "ARM_INTERFACES",
    "ARM_JOINT_NAMES",
    "ARM_POS_SLICE",
    "ARM_VEL_SLICE",
    "CONTACT_BODY_NAMES",
    "DCPC_COLUMN_NAMES",
    "DCPC_SLICE",
    "FLAT_V1_LAYOUT",
    "FOOT_NAMES",
    "FRAME_DIM",
    "HISTORY_LENGTH",
    "POLICY_JOINT_NAMES",
    "FrameLayout",
    "FrameTerm",
    "ObservationLayout",
    "layout_for",
    "layout_for_task",
]
