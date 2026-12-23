"""Observation layout for the whole-body (legs + arm) joint controller (pure Python).

NOT derived from JEPLO (GPL-3.0). Extends ``layout_spec.arm_aware_layout`` (the v2.1 layout) with
the 15-D hand block appended to every history frame, the privileged block and the critic proprio
block. The first 62 columns of each frame keep the v2.1 column tags; the privileged block keeps
the v2.1 69 tags first, then the hand block, then payload mass, hand force and mode.

The frozen JEPA LiDAR estimator keeps the v2.1 input: only the first 62 columns of each frame
and the 12 leg actions.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from .layout_spec import (
    ARM_EXTRA_DIM,
    BASE_PROPRIO_DIM,
    ColumnLayout,
    arm_aware_layout,
)

# Per-frame hand block: hand position error 3, hand rotation error (6D) 6, arm prev actions 6.
HAND_TERMS: tuple[tuple[str, int], ...] = (
    ("hand_pos_err", 3),
    ("hand_rot_err", 6),
    ("arm_prev_actions", 6),
)
HAND_DIM = 15
assert sum(d for _, d in HAND_TERMS) == HAND_DIM

# Extra privileged-only terms appended after the hand block.
WB_PRIV_EXTRA_TERMS: tuple[tuple[str, int], ...] = (
    ("payload_mass", 1),
    ("hand_force", 3),
    ("mode", 1),
)
WB_PRIV_EXTRA_DIM = 5
assert sum(d for _, d in WB_PRIV_EXTRA_TERMS) == WB_PRIV_EXTRA_DIM

JOINT_BODY_FRAME_DIM = BASE_PROPRIO_DIM + ARM_EXTRA_DIM + HAND_DIM
assert JOINT_BODY_FRAME_DIM == 77

# Number of hand columns in the privileged block (the frame hand block is reused unchanged).
PRIV_HAND_DIM = HAND_DIM
# Frozen JEPA estimator input: the first 62 columns of each frame.
ESTIMATOR_FRAME_DIM = BASE_PROPRIO_DIM + ARM_EXTRA_DIM
assert ESTIMATOR_FRAME_DIM == 62


def _term_tags(namespace: str, terms: Sequence[tuple[str, int]], prefix: tuple = ()) -> list[tuple]:
    tags: list[tuple] = []
    for term, dim in terms:
        for i in range(dim):
            tags.append((*prefix, namespace, term, i))
    return tags


@dataclass(frozen=True)
class WholeBodyLayout:
    """Dims, flat-vector ranges and semantic column tags of the joint-body observation."""

    history_length: int = 10
    height_scan_dim: int = 300
    teacher_latent_dim: int = 192
    jepa_feature_dim: int = 512

    def __post_init__(self) -> None:
        if self.history_length <= 0:
            raise ValueError(f"history_length must be positive, got {self.history_length}")
        if self.height_scan_dim <= 0:
            raise ValueError(f"height_scan_dim must be positive, got {self.height_scan_dim}")
        base = arm_aware_layout(
            history_length=self.history_length, height_scan_dim=self.height_scan_dim
        )
        base.check_consistency()
        object.__setattr__(self, "_base", base)

    # ---- primitive dims -------------------------------------------------------------------
    @property
    def frame_dim(self) -> int:
        return JOINT_BODY_FRAME_DIM

    @property
    def proprio_hist_dim(self) -> int:
        return self.frame_dim * self.history_length

    @property
    def priv_dim(self) -> int:
        return self._base.priv_dim + PRIV_HAND_DIM + WB_PRIV_EXTRA_DIM

    @property
    def critic_proprio_dim(self) -> int:
        return self.frame_dim

    @property
    def total_obs_dim(self) -> int:
        return self.proprio_hist_dim + self.height_scan_dim + self.priv_dim + self.critic_proprio_dim

    @property
    def observation_space(self) -> int:
        return self.total_obs_dim

    # ---- per-frame slices (offsets within one 77-D frame) ---------------------------------
    @property
    def frame_slices(self) -> dict[str, slice]:
        return {
            "base_proprio": slice(0, BASE_PROPRIO_DIM),
            "arm_extra": slice(BASE_PROPRIO_DIM, ESTIMATOR_FRAME_DIM),
            "hand_pos_err": slice(62, 65),
            "hand_rot_err": slice(65, 71),
            "arm_prev_actions": slice(71, 77),
            "hand": slice(62, 77),
        }

    # ---- privileged slices (offsets within the privileged block) --------------------------
    @property
    def priv_slices(self) -> dict[str, slice]:
        base_hand = self.priv_dim - PRIV_HAND_DIM - WB_PRIV_EXTRA_DIM
        payload = base_hand + PRIV_HAND_DIM
        return {
            "base_priv": slice(0, 50),
            "arm_extra": slice(50, 67),
            "arm_contact_forces": slice(67, 69),
            "hand": slice(base_hand, base_hand + PRIV_HAND_DIM),
            "payload_mass": slice(payload, payload + 1),
            "hand_force": slice(payload + 1, payload + 4),
            "mode": slice(payload + 4, payload + 5),
        }

    # ---- flat observation vector ranges ---------------------------------------------------
    @property
    def obs_proprio_hist_range(self) -> tuple[int, int]:
        return (0, self.proprio_hist_dim)

    @property
    def obs_height_scan_range(self) -> tuple[int, int]:
        start = self.proprio_hist_dim
        return (start, start + self.height_scan_dim)

    @property
    def obs_priv_range(self) -> tuple[int, int]:
        start = self.obs_height_scan_range[1]
        return (start, start + self.priv_dim)

    @property
    def obs_critic_proprio_range(self) -> tuple[int, int]:
        start = self.obs_priv_range[1]
        return (start, start + self.critic_proprio_dim)

    @property
    def obs_curr_proprio_range(self) -> tuple[int, int]:
        return (0, self.frame_dim)

    # JEPLO-style aliases used by the existing actor-critic code.
    @property
    def obs_proprio_range(self) -> tuple[int, int]:
        return self.obs_curr_proprio_range

    @property
    def obs_proprio_dim(self) -> int:
        return self.frame_dim

    @property
    def obs_proprio_hist_dim(self) -> int:
        return self.proprio_hist_dim

    @property
    def obs_height_scan_dim(self) -> int:
        return self.height_scan_dim

    @property
    def obs_priv_dim(self) -> int:
        return self.priv_dim

    @property
    def obs_critic_proprio_dim(self) -> int:
        return self.critic_proprio_dim

    @property
    def teacher_actor_input_dim(self) -> int:
        return self.frame_dim + self.teacher_latent_dim

    @property
    def student_actor_input_dim(self) -> int:
        return self.frame_dim + self.teacher_latent_dim

    @property
    def critic_input_dim(self) -> int:
        return self.total_obs_dim

    # ---- frozen estimator input -----------------------------------------------------------
    @property
    def estimator_prop_hist_dim(self) -> int:
        return ESTIMATOR_FRAME_DIM * self.history_length

    # ---- semantic column layouts for first-layer expansion --------------------------------
    def proprio_history_columns(self) -> ColumnLayout:
        base = self._base.proprio_history_columns().columns
        tags: list[Hashable] = []
        for frame in range(self.history_length):
            start = frame * ESTIMATOR_FRAME_DIM
            tags.extend(base[start : start + ESTIMATOR_FRAME_DIM])
            tags.extend(_term_tags("hand", HAND_TERMS, prefix=("frame", frame)))
        return ColumnLayout("proprio_history", tuple(tags))

    def current_proprio_columns(self) -> ColumnLayout:
        tags = self._base.current_proprio_columns().columns + tuple(_term_tags("current_hand", HAND_TERMS))
        return ColumnLayout("current_proprio", tags)

    def privileged_columns(self) -> ColumnLayout:
        tags = (
            self._base.privileged_columns().columns
            + tuple(_term_tags("priv_hand", HAND_TERMS))
            + tuple(_term_tags("priv_body", WB_PRIV_EXTRA_TERMS))
        )
        return ColumnLayout("privileged", tags)

    def critic_proprio_columns(self) -> ColumnLayout:
        tags = self._base.critic_proprio_columns().columns + tuple(
            _term_tags("critic_hand", HAND_TERMS)
        )
        return ColumnLayout("critic_proprio", tags)

    def height_scan_columns(self) -> ColumnLayout:
        return self._base.height_scan_columns()

    def latent_columns(self, dim: int | None = None, name: str = "latent") -> ColumnLayout:
        dim = self.teacher_latent_dim if dim is None else int(dim)
        return self._base.latent_columns(dim=dim, name=name)

    def high_feature_columns(self, dim: int | None = None) -> ColumnLayout:
        return self._base.high_feature_columns(dim=dim)

    def actor_input_columns(self) -> ColumnLayout:
        current = self.current_proprio_columns()
        latent = self.latent_columns(dim=self.teacher_latent_dim, name="teacher_or_student_latent")
        return ColumnLayout("actor_input", current.columns + latent.columns)

    def critic_input_columns(self) -> ColumnLayout:
        cols = (
            self.proprio_history_columns().columns
            + self.privileged_columns().columns
            + self.critic_proprio_columns().columns
            + self.height_scan_columns().columns
        )
        return ColumnLayout("critic_input", cols)

    def proprio_encoder_input_columns(self) -> ColumnLayout:
        return ColumnLayout("proprio_hist_encoder_input", self.proprio_history_columns().columns)

    def priv_encoder_input_columns(self) -> ColumnLayout:
        return ColumnLayout("priv_encoder_input", self.privileged_columns().columns)

    def height_map_encoder_input_columns(self) -> ColumnLayout:
        return self.height_scan_columns()

    def estimator_prop_hist_columns(self) -> ColumnLayout:
        base = self._base.proprio_history_columns().columns
        tags: list[Hashable] = []
        for frame in range(self.history_length):
            start = frame * ESTIMATOR_FRAME_DIM
            tags.extend(base[start : start + ESTIMATOR_FRAME_DIM])
        return ColumnLayout("estimator_prop_hist_input", tuple(tags))

    # ---- serialization / validation -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "layout": "whole_body_v1",
            "history_length": self.history_length,
            "frame_dim": self.frame_dim,
            "proprio_hist_dim": self.proprio_hist_dim,
            "height_scan_dim": self.height_scan_dim,
            "priv_dim": self.priv_dim,
            "critic_proprio_dim": self.critic_proprio_dim,
            "total_obs_dim": self.total_obs_dim,
            "teacher_actor_input_dim": self.teacher_actor_input_dim,
            "critic_input_dim": self.critic_input_dim,
            "estimator_prop_hist_dim": self.estimator_prop_hist_dim,
            "obs_proprio_hist_range": list(self.obs_proprio_hist_range),
            "obs_height_scan_range": list(self.obs_height_scan_range),
            "obs_priv_range": list(self.obs_priv_range),
            "obs_critic_proprio_range": list(self.obs_critic_proprio_range),
            "obs_curr_proprio_range": list(self.obs_curr_proprio_range),
        }

    def check_consistency(self) -> None:
        expected = self.proprio_hist_dim + self.height_scan_dim + self.priv_dim + self.critic_proprio_dim
        if self.observation_space != expected or self.total_obs_dim != expected:
            raise ValueError(f"observation ranges do not close: {self.observation_space} != {expected}")
        widths = (
            ("proprio_history", self.proprio_history_columns(), self.proprio_hist_dim),
            ("privileged", self.privileged_columns(), self.priv_dim),
            ("critic_input", self.critic_input_columns(), self.critic_input_dim),
            ("actor_input", self.actor_input_columns(), self.teacher_actor_input_dim),
            ("estimator_prop_hist", self.estimator_prop_hist_columns(), self.estimator_prop_hist_dim),
        )
        for name, layout, width in widths:
            if layout.dim != width:
                raise ValueError(f"{name} column layout width mismatch: {layout.dim} != {width}")
            layout.index()


def joint_body_layout(*, history_length: int = 10, height_scan_dim: int = 300) -> WholeBodyLayout:
    """Whole-body v1 observation layout: 77-D frame x 10, priv 89, critic proprio 77, total 1236."""
    layout = WholeBodyLayout(history_length=history_length, height_scan_dim=height_scan_dim)
    layout.check_consistency()
    return layout


def build_hand_block(hand_pos_err, hand_rot_err, arm_prev_actions):
    """Concatenate the 3-D pos error, 6-D rot error and 6-D scaled arm prev actions along dim -1."""
    try:
        import torch

        if isinstance(hand_pos_err, torch.Tensor):
            return torch.cat([hand_pos_err, hand_rot_err, arm_prev_actions], dim=-1)
    except ImportError:
        pass
    import numpy as np

    return np.concatenate([hand_pos_err, hand_rot_err, arm_prev_actions], axis=-1)


__all__ = [
    "ESTIMATOR_FRAME_DIM",
    "HAND_DIM",
    "HAND_TERMS",
    "JOINT_BODY_FRAME_DIM",
    "PRIV_HAND_DIM",
    "WB_PRIV_EXTRA_DIM",
    "WB_PRIV_EXTRA_TERMS",
    "WholeBodyLayout",
    "build_hand_block",
    "joint_body_layout",
]
