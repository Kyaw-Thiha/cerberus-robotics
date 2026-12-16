# Copyright (c) 2026 Cerberus (glue; plugin GPL-3.0, see README.md).
"""Single source of truth for the JEPLO Lab 3.0 observation layout (pure python, CPU-import-safe).

Two layouts are defined:
- ``FLAT_V1_LAYOUT`` — exact reproduction of JEPLO `go2_parkour` (45-D frame x 10 history,
  300-D height scan, 50-D privileged, 45-D noise-free critic proprio = 845-D policy obs);
- ``ARM_AWARE_V2_LAYOUT`` — the arm-aware extension (62-D frame = 45-D JEPLO + arm joint pos (6,
  by joint name) + arm joint vel (6) + DCPC 5-D; same history 10; 300-D height scan; privileged 50
  + 17-D arm block = 67; critic proprio 62 = 1049-D policy obs).

The rl/ package and the weight-expansion helper import this module for names and contiguous slices.
No torch / isaaclab imports here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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
    "base_link",
    "eef_link",
)
DCPC_COLUMN_NAMES: tuple[str, ...] = (
    "dcpc.ee_goal_minus_ee_pos_x",
    "dcpc.ee_goal_minus_ee_pos_y",
    "dcpc.ee_goal_minus_ee_pos_z",
    "dcpc.ee_goal_minus_ee_pos_norm",
    "dcpc.yoshikawa_manipulability",
)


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
            raise ValueError(
                f"column_names length {len(self.column_names)} != frame dim {cursor}"
            )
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
    """Full observation contract: per-frame layout, history, height scan, privileged, critic."""

    name: str
    arm_aware: bool
    frame: FrameLayout
    history_length: int
    height_scan_dim: int
    privileged: FrameLayout
    critic_proprio: FrameLayout

    def __post_init__(self):
        if self.history_length <= 0:
            raise ValueError("history_length must be > 0")
        if self.height_scan_dim <= 0:
            raise ValueError("height_scan_dim must be > 0")
        # top-level slices must be contiguous starting at 0
        if self.proprio_history_slice.start != 0:
            raise ValueError("proprio history must start at 0")
        if self.height_scan_slice.start != self.proprio_history_dim:
            raise ValueError("height scan block not contiguous after proprio history")
        if self.privileged_slice.start != self.height_scan_slice.stop:
            raise ValueError("privileged block not contiguous after height scan")
        if self.critic_proprio_slice.start != self.privileged_slice.stop:
            raise ValueError("critic proprio block not contiguous after privileged")

    # ---- top-level block slices
    @property
    def frame_dim(self) -> int:
        return self.frame.dim

    @property
    def proprio_history_dim(self) -> int:
        return self.frame_dim * self.history_length

    @property
    def proprio_history_slice(self) -> slice:
        return slice(0, self.proprio_history_dim)

    @property
    def height_scan_slice(self) -> slice:
        start = self.proprio_history_dim
        return slice(start, start + self.height_scan_dim)

    @property
    def privileged_slice(self) -> slice:
        start = self.height_scan_slice.stop
        return slice(start, start + self.privileged.dim)

    @property
    def critic_proprio_slice(self) -> slice:
        start = self.privileged_slice.stop
        return slice(start, start + self.critic_proprio.dim)

    @property
    def observation_space(self) -> int:
        return self.critic_proprio_slice.stop

    def top_level_terms(self) -> tuple[FrameTerm, ...]:
        return (
            FrameTerm("proprio_history", *self.proprio_history_slice.indices(self.observation_space)[:2]),
            FrameTerm("height_scan", *self.height_scan_slice.indices(self.observation_space)[:2]),
            FrameTerm("privileged", *self.privileged_slice.indices(self.observation_space)[:2]),
            FrameTerm("critic_proprio", *self.critic_proprio_slice.indices(self.observation_space)[:2]),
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
            "obs_proprio_hist_range": (self.proprio_history_slice.start, self.proprio_history_slice.stop),
            "obs_height_scan_range": (self.height_scan_slice.start, self.height_scan_slice.stop),
            "obs_priv_range": (self.privileged_slice.start, self.privileged_slice.stop),
            "obs_critic_proprio_range": (self.critic_proprio_slice.start, self.critic_proprio_slice.stop),
        }

    @classmethod
    def flat_v1(cls) -> ObservationLayout:
        return cls(
            name="flat_v1_jeplo_lab3",
            arm_aware=False,
            frame=_base_frame(arm_aware=False),
            history_length=10,
            height_scan_dim=300,
            privileged=_privileged(arm_aware=False),
            critic_proprio=_base_frame(arm_aware=False),
        )

    @classmethod
    def arm_aware_v2(cls) -> ObservationLayout:
        frame = _base_frame(arm_aware=True)
        return cls(
            name="arm_aware_v2_jeplo_lab3",
            arm_aware=True,
            frame=frame,
            history_length=10,
            height_scan_dim=300,
            privileged=_privileged(arm_aware=True),
            critic_proprio=frame,
        )


def _base_frame(arm_aware: bool) -> FrameLayout:
    terms: list[tuple[str, tuple[str, ...]]] = [
        ("base_ang_vel", ("base_ang_vel.x", "base_ang_vel.y", "base_ang_vel.z")),
        ("projected_gravity", ("projected_gravity.x", "projected_gravity.y", "projected_gravity.z")),
        ("velocity_commands", ("velocity_command.vx", "velocity_command.vy", "velocity_command.wz")),
        ("leg_joint_pos", tuple(f"leg_joint_pos.{n}" for n in POLICY_JOINT_NAMES)),
        ("leg_joint_vel", tuple(f"leg_joint_vel.{n}" for n in POLICY_JOINT_NAMES)),
        ("previous_actions", tuple(f"previous_action.{n}" for n in POLICY_JOINT_NAMES)),
    ]
    if arm_aware:
        terms.extend(
            [
                ("arm_joint_pos", tuple(f"arm_joint_pos.{n}" for n in ARM_JOINT_NAMES)),
                ("arm_joint_vel", tuple(f"arm_joint_vel.{n}" for n in ARM_JOINT_NAMES)),
                ("dcpc", DCPC_COLUMN_NAMES),
            ]
        )
    return _frame_from_blocks(terms)


def _privileged(arm_aware: bool) -> FrameLayout:
    terms: list[tuple[str, tuple[str, ...]]] = [
        ("base_lin_vel", ("base_lin_vel.x", "base_lin_vel.y", "base_lin_vel.z")),
        ("foot_clearance", tuple(f"foot_clearance.{n}" for n in FOOT_NAMES)),
        ("feet_contact", tuple(f"feet_contact.{n}" for n in FOOT_NAMES)),
        ("terrain_flat_one_hot", ("terrain_flat.flat", "terrain_flat.non_flat")),
        ("contact_forces", tuple(f"contact_force.{n}" for n in CONTACT_BODY_NAMES)),
        ("applied_torque", tuple(f"applied_torque.{n}" for n in POLICY_JOINT_NAMES)),
        ("leg_stiffness", ("leg_stiffness",)),
        ("leg_damping", ("leg_damping",)),
        ("physics_parameters", ("physics_parameters.0", "physics_parameters.1", "physics_parameters.2")),
        ("delta_mass", ("delta_mass",)),
    ]
    if arm_aware:
        terms.extend(
            [
                ("arm_joint_pos", tuple(f"priv_arm_joint_pos.{n}" for n in ARM_JOINT_NAMES)),
                ("arm_joint_vel", tuple(f"priv_arm_joint_vel.{n}" for n in ARM_JOINT_NAMES)),
                ("dcpc", tuple(f"priv_{c}" for c in DCPC_COLUMN_NAMES)),
            ]
        )
    return _frame_from_blocks(terms)


def _frame_from_blocks(blocks: list[tuple[str, tuple[str, ...]]]) -> FrameLayout:
    terms: list[FrameTerm] = []
    columns: list[str] = []
    start = 0
    for name, cols in blocks:
        stop = start + len(cols)
        terms.append(FrameTerm(name, start, stop))
        columns.extend(cols)
        start = stop
    return FrameLayout(tuple(terms), tuple(columns))


FLAT_V1_LAYOUT: ObservationLayout = ObservationLayout.flat_v1()
ARM_AWARE_V2_LAYOUT: ObservationLayout = ObservationLayout.arm_aware_v2()


def layout_for(arm_aware: bool) -> ObservationLayout:
    """Return the layout for the flat (False) or arm-aware (True) task variant."""
    return ARM_AWARE_V2_LAYOUT if arm_aware else FLAT_V1_LAYOUT


# Convenient slice constants for consumers.
ARM_POS_SLICE = ARM_AWARE_V2_LAYOUT.frame.term_slice("arm_joint_pos")
ARM_VEL_SLICE = ARM_AWARE_V2_LAYOUT.frame.term_slice("arm_joint_vel")
DCPC_SLICE = ARM_AWARE_V2_LAYOUT.frame.term_slice("dcpc")
FRAME_DIM = ARM_AWARE_V2_LAYOUT.frame_dim
HISTORY_LENGTH = ARM_AWARE_V2_LAYOUT.history_length

__all__ = [
    "ARM_AWARE_V2_LAYOUT",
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
]
