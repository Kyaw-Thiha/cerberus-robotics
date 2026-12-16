"""Single-source observation layout for the JEPLO CTS policy on Lab 3.0 (pure Python).

NOT derived from JEPLO (GPL-3.0). This module is the pure-numpy/stdlib definition of:

* the JEPLO v1 observation vector (45-D proprio per frame x 10 frames, 300 height scan, 50
  privileged, 45 critic proprio; total 845) as read out of
  ``third_party/jeplo/training/go2_parkour/go2_parkour/tasks/go2_loco_env.py:611-671`` and
  ``go2_loco_env_cfg.py:248-265``; and
* the arm-aware v2 target layout (62-D per frame = 45 base + 6 arm joint pos + 6 arm joint vel
  + 5 DCPC, history 10; identical arm 17-D blocks appended to the privileged and critic
  proprio blocks; plus 2-D arm-body contact forces (base_link/eef_link) appended to the
  privileged arm block; privileged 69; total 1051).

  The 19 JEPLO contact-force slots are kept in JEPLO order (base, Head_upper, Head_lower,
  4 hips, 4 thighs, 4 calves, 4 feet).  The fused GO2_ARX5 model has no head links, so the
  Head_upper/Head_lower slots are zero-padded; arm-body contact forces live in the arm block
  of the privileged vector (`arm_contact_forces`).

The target env port (``policy/locomotion/plugins/jeplo_lab3/env/layout.py``, another track)
should use this module as its single source until/unless it provides an identical
``ObservationLayout``. Every consumer in the RL plugin reads ranges/dims from here, never
hard-coded offsets.

Column tags for first-layer expansion live in :class:`ColumnLayout`: each column has a
hashable semantic tag shared between the v1 and arm-aware layouts, so
``jeplo_layout.weight_expansion.expand_first_layer`` can move old columns to their new
positions and leave genuinely new arm columns zero.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

# Per-frame JEPLO v1 proprioception terms (45 dims), in go2_loco_env.py:611-623 order.
BASE_PROPRIO_TERMS: tuple[tuple[str, int], ...] = (
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("cmd_lin_vel", 2),
    ("cmd_ang_vel", 1),
    ("leg_joint_pos", 12),
    ("leg_joint_vel", 12),
    ("prev_actions", 12),
)
BASE_PROPRIO_DIM = 45
assert sum(d for _, d in BASE_PROPRIO_TERMS) == BASE_PROPRIO_DIM

# Arm-aware additions appended per frame (arm joint pos 6 by name, arm joint vel 6, DCPC 5).
ARM_EXTRA_TERMS: tuple[tuple[str, int], ...] = (
    ("arm_joint_pos", 6),
    ("arm_joint_vel", 6),
    ("dcpc", 5),
)
ARM_EXTRA_DIM = 17
assert sum(d for _, d in ARM_EXTRA_TERMS) == ARM_EXTRA_DIM

# Arm-body contact forces, privileged-only (appended to the arm block of the privileged vector).
ARM_PRIV_EXTRA_TERMS: tuple[tuple[str, int], ...] = (("arm_contact_forces", 2),)
ARM_PRIV_EXTRA_DIM = 2
assert sum(d for _, d in ARM_PRIV_EXTRA_TERMS) == ARM_PRIV_EXTRA_DIM

# Privileged block (50 dims), go2_loco_env.py:648-658 order.
PRIV_TERMS: tuple[tuple[str, int], ...] = (
    ("base_lin_vel", 3),
    ("foot_clearance", 4),
    ("feet_contact", 4),
    ("terrain_flat_one_hot", 2),
    ("contact_forces", 19),
    ("applied_torque", 12),
    ("stiffness", 1),
    ("damping", 1),
    ("physics_parameters", 3),
    ("delta_masses", 1),
)
PRIV_DIM = 50
assert sum(d for _, d in PRIV_TERMS) == PRIV_DIM

# Teacher/student latent width fed into the actor: 3 heads x 64 (actor_critic_teacher.py:64-66,
# actor_critic_teacher_cts.py:20-57,111-121).
TEACHER_LATENT_DIM = 192
# JEPA estimator feature (latent_pred_hidden_dim = 512) and its depth/proprio latents.
JEPA_FEATURE_DIM = 512
DEPTH_LATENT_DIM = 64
PROP_HIST_LATENT_DIM = 32
# StudentJepaEncoder per-branch latent width (actor_critic_teacher_cts.py:22,24).
STUDENT_FUSION_LATENT_DIM = 256


@dataclass(frozen=True)
class ColumnLayout:
    """Ordered columns of one network input layer, identified by unique semantic tags.

    ``columns[i]`` is the tag of input column ``i``. Tags that appear in both an old (v1)
    and a new (arm-aware) layout map to their moved positions during first-layer expansion;
    tags present only in the new layout are "new inputs" and receive zero columns.
    """

    name: str
    columns: tuple[Hashable, ...]

    @property
    def dim(self) -> int:
        return len(self.columns)

    def index(self) -> dict[Hashable, int]:
        index: dict[Hashable, int] = {}
        for i, tag in enumerate(self.columns):
            if tag in index:
                raise ValueError(f"duplicate column tag {tag!r} in layout {self.name!r}")
            index[tag] = i
        return index


def _term_tags(namespace: str, terms: Sequence[tuple[str, int]], prefix: tuple = ()) -> list[tuple]:
    tags: list[tuple] = []
    for term, dim in terms:
        for i in range(dim):
            tags.append((*prefix, namespace, term, i))
    return tags


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class ObservationLayout:
    """Offsets/dims of the flat JEPLO observation vector plus its depth group.

    Arm-aware (v2) adds the 17-D arm block per proprio frame, to the privileged block and to
    the critic noise-free proprio block. ``height_scan_dim`` is unchanged between v1 and v2.
    """

    arm_aware: bool = False
    history_length: int = 10
    base_proprio_dim: int = BASE_PROPRIO_DIM
    arm_extra_dim: int = ARM_EXTRA_DIM
    arm_priv_extra_dim: int = ARM_PRIV_EXTRA_DIM
    height_scan_dim: int = 300
    base_priv_dim: int = PRIV_DIM
    teacher_latent_dim: int = TEACHER_LATENT_DIM
    jepa_feature_dim: int = JEPA_FEATURE_DIM

    def __post_init__(self) -> None:
        _validate_positive_int("history_length", self.history_length)
        _validate_positive_int("base_proprio_dim", self.base_proprio_dim)
        _validate_positive_int("height_scan_dim", self.height_scan_dim)
        _validate_positive_int("base_priv_dim", self.base_priv_dim)
        _validate_positive_int("teacher_latent_dim", self.teacher_latent_dim)
        _validate_positive_int("jepa_feature_dim", self.jepa_feature_dim)
        if self.base_proprio_dim != BASE_PROPRIO_DIM:
            raise ValueError(
                f"base_proprio_dim must follow the JEPLO 45-D proprio contract, got {self.base_proprio_dim}"
            )
        if self.arm_extra_dim != ARM_EXTRA_DIM:
            raise ValueError(f"arm_extra_dim must be 17 (6+6+5), got {self.arm_extra_dim}")
        if self.arm_priv_extra_dim != ARM_PRIV_EXTRA_DIM:
            raise ValueError(
                f"arm_priv_extra_dim must be 2 (arm_contact_forces), got {self.arm_priv_extra_dim}"
            )
        if self.base_priv_dim != PRIV_DIM:
            raise ValueError(f"base_priv_dim must follow the JEPLO 50-D privileged contract, got {self.base_priv_dim}")

    # ---- primitive dims -------------------------------------------------------------------
    @property
    def frame_dim(self) -> int:
        """Proprio dims per history frame: 45 (v1) or 62 (arm-aware)."""
        return self.base_proprio_dim + (self.arm_extra_dim if self.arm_aware else 0)

    @property
    def proprio_hist_dim(self) -> int:
        return self.frame_dim * self.history_length

    @property
    def priv_dim(self) -> int:
        if not self.arm_aware:
            return self.base_priv_dim
        return self.base_priv_dim + self.arm_extra_dim + self.arm_priv_extra_dim

    @property
    def critic_proprio_dim(self) -> int:
        return self.frame_dim

    @property
    def total_obs_dim(self) -> int:
        return self.proprio_hist_dim + self.height_scan_dim + self.priv_dim + self.critic_proprio_dim

    # ---- observation vector ranges (JEPLO env layout order) --------------------------------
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
    def observation_space(self) -> int:
        return self.obs_critic_proprio_range[1]

    # JEPLO names used by ActorCriticTeacher(CTS): current newest frame range.
    @property
    def obs_curr_proprio_range(self) -> tuple[int, int]:
        return (0, self.frame_dim)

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

    # Actor/critic input widths (actor_critic_teacher.py:68-82).
    @property
    def teacher_actor_input_dim(self) -> int:
        # current proprio + 3 x 64 teacher encodings
        return self.frame_dim + self.teacher_latent_dim

    @property
    def student_actor_input_dim(self) -> int:
        # current proprio + 3 x 64 student latent heads
        return self.frame_dim + self.teacher_latent_dim

    @property
    def critic_input_dim(self) -> int:
        # hist + priv + critic proprio + height == total_obs_dim
        return self.total_obs_dim

    # ---- semantic column layouts for first-layer expansion --------------------------------
    def proprio_history_columns(self) -> ColumnLayout:
        tags: list[tuple] = []
        for frame in range(self.history_length):
            tags.extend(_term_tags("proprio", BASE_PROPRIO_TERMS, prefix=("frame", frame)))
            if self.arm_aware:
                tags.extend(_term_tags("arm", ARM_EXTRA_TERMS, prefix=("frame", frame)))
        return ColumnLayout("proprio_history", tuple(tags))

    def current_proprio_columns(self) -> ColumnLayout:
        tags = _term_tags("current", BASE_PROPRIO_TERMS)
        if self.arm_aware:
            tags += _term_tags("current_arm", ARM_EXTRA_TERMS)
        return ColumnLayout("current_proprio", tuple(tags))

    def privileged_columns(self) -> ColumnLayout:
        tags = _term_tags("priv", PRIV_TERMS)
        if self.arm_aware:
            tags += _term_tags("priv_arm", ARM_EXTRA_TERMS)
            tags += _term_tags("priv_arm", ARM_PRIV_EXTRA_TERMS)
        return ColumnLayout("privileged", tuple(tags))

    def critic_proprio_columns(self) -> ColumnLayout:
        tags = _term_tags("critic_proprio", BASE_PROPRIO_TERMS)
        if self.arm_aware:
            tags += _term_tags("critic_proprio_arm", ARM_EXTRA_TERMS)
        return ColumnLayout("critic_proprio", tuple(tags))

    def height_scan_columns(self) -> ColumnLayout:
        return ColumnLayout("height_scan", tuple(("height", i) for i in range(self.height_scan_dim)))

    def latent_columns(self, dim: int | None = None, name: str = "latent") -> ColumnLayout:
        dim = self.teacher_latent_dim if dim is None else _validate_positive_int("latent dim", dim)
        return ColumnLayout(name, tuple(("latent", i) for i in range(dim)))

    def high_feature_columns(self, dim: int | None = None) -> ColumnLayout:
        dim = self.jepa_feature_dim if dim is None else _validate_positive_int("high_feature dim", dim)
        return ColumnLayout("high_feature", tuple(("high_feature", i) for i in range(dim)))

    def actor_input_columns(self) -> ColumnLayout:
        current = self.current_proprio_columns()
        latent = self.latent_columns(dim=self.teacher_latent_dim, name="teacher_or_student_latent")
        return ColumnLayout("actor_input", current.columns + latent.columns)

    def critic_input_columns(self) -> ColumnLayout:
        """Critic input order from actor_critic_teacher.py:154-166: hist, priv, proprio, height."""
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
        return ColumnLayout("estimator_prop_hist_input", self.proprio_history_columns().columns)

    # ---- serialization / validation -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "arm_aware": self.arm_aware,
            "history_length": self.history_length,
            "base_proprio_dim": self.base_proprio_dim,
            "arm_extra_dim": self.arm_extra_dim,
            "arm_priv_extra_dim": self.arm_priv_extra_dim,
            "frame_dim": self.frame_dim,
            "proprio_hist_dim": self.proprio_hist_dim,
            "height_scan_dim": self.height_scan_dim,
            "priv_dim": self.priv_dim,
            "critic_proprio_dim": self.critic_proprio_dim,
            "total_obs_dim": self.total_obs_dim,
            "teacher_actor_input_dim": self.teacher_actor_input_dim,
            "critic_input_dim": self.critic_input_dim,
            "obs_proprio_hist_range": list(self.obs_proprio_hist_range),
            "obs_height_scan_range": list(self.obs_height_scan_range),
            "obs_priv_range": list(self.obs_priv_range),
            "obs_critic_proprio_range": list(self.obs_critic_proprio_range),
            "obs_curr_proprio_range": list(self.obs_curr_proprio_range),
        }

    def check_consistency(self) -> None:
        """Raise ValueError if ranges/dims do not close; also checks column-layout widths."""
        expected = self.proprio_hist_dim + self.height_scan_dim + self.priv_dim + self.critic_proprio_dim
        if self.observation_space != expected or self.total_obs_dim != expected:
            raise ValueError(
                f"observation ranges do not close: observation_space={self.observation_space}, "
                f"sum={expected}"
            )
        if self.proprio_history_columns().dim != self.proprio_hist_dim:
            raise ValueError("proprio_history column layout width mismatch")
        if self.privileged_columns().dim != self.priv_dim:
            raise ValueError("privileged column layout width mismatch")
        if self.critic_input_columns().dim != self.critic_input_dim:
            raise ValueError("critic_input column layout width mismatch")
        if self.actor_input_columns().dim != self.teacher_actor_input_dim:
            raise ValueError("actor_input column layout width mismatch")
        # Every column layout index must be valid (unique tags).
        for layout in (
            self.proprio_history_columns(),
            self.current_proprio_columns(),
            self.privileged_columns(),
            self.critic_proprio_columns(),
            self.height_scan_columns(),
            self.actor_input_columns(),
            self.critic_input_columns(),
        ):
            layout.index()

    @classmethod
    def from_dict(cls, data: Mapping) -> ObservationLayout:
        return cls(
            arm_aware=bool(data.get("arm_aware", False)),
            history_length=int(data.get("history_length", 10)),
            height_scan_dim=int(data.get("height_scan_dim", 300)),
            arm_priv_extra_dim=int(data.get("arm_priv_extra_dim", ARM_PRIV_EXTRA_DIM)),
        )

    @classmethod
    def from_env_cfg(cls, env_cfg) -> ObservationLayout:
        """Build from a JEPLO-style env cfg (attrs ``num_obs_hist``/``obs_*``) or a config mapping.

        A Lab 3.0 ported env cfg may carry ``arm_aware`` and the same JEPLO attributes; if the
        env cfg exposes neither, a JEPLO v1 layout is assumed only when its
        ``obs_proprio_dim == 45`` and arm-aware when ``obs_proprio_dim == 62``.
        """
        if isinstance(env_cfg, Mapping):
            arm_aware = bool(env_cfg.get("arm_aware", env_cfg.get("obs_proprio_dim") == 62))
            hist = int(env_cfg.get("num_obs_hist", env_cfg.get("history_length", 10)))
            height = int(env_cfg.get("obs_height_scan_dim", env_cfg.get("height_scan_dim", 300)))
            return cls(arm_aware=arm_aware, history_length=hist, height_scan_dim=height)
        arm_aware_attr = getattr(env_cfg, "arm_aware", None)
        proprio_dim = getattr(env_cfg, "obs_proprio_dim", None)
        arm_aware = bool(arm_aware_attr) if arm_aware_attr is not None else proprio_dim == 62
        hist = int(getattr(env_cfg, "num_obs_hist", 10))
        height = int(getattr(env_cfg, "obs_height_scan_dim", 300))
        layout = cls(arm_aware=arm_aware, history_length=hist, height_scan_dim=height)
        # Validate if the cfg carries JEPLO dimension attributes.
        for attr, expected in (
            ("obs_proprio_dim", layout.frame_dim),
            ("obs_proprio_hist_dim", layout.proprio_hist_dim),
            ("obs_height_scan_dim", layout.height_scan_dim),
            ("obs_priv_dim", layout.priv_dim),
            ("obs_critic_proprio_dim", layout.critic_proprio_dim),
        ):
            value = getattr(env_cfg, attr, None)
            if value is not None and int(value) != expected:
                raise ValueError(f"env_cfg.{attr}={value} does not match layout {expected}")
        return layout


def jeplo_v1_layout(*, history_length: int = 10, height_scan_dim: int = 300) -> ObservationLayout:
    """The released/adapted JEPLO v1 layout: 45-D frame x 10, 845 total (arm stowed)."""
    layout = ObservationLayout(arm_aware=False, history_length=history_length, height_scan_dim=height_scan_dim)
    layout.check_consistency()
    return layout


def arm_aware_layout(*, history_length: int = 10, height_scan_dim: int = 300) -> ObservationLayout:
    """Arm-aware v2 target layout: 62-D frame x 10, 1051 total (45+17 per frame; priv 50+17+2)."""
    layout = ObservationLayout(arm_aware=True, history_length=history_length, height_scan_dim=height_scan_dim)
    layout.check_consistency()
    return layout


__all__ = [
    "ARM_EXTRA_DIM",
    "ARM_EXTRA_TERMS",
    "ARM_PRIV_EXTRA_DIM",
    "ARM_PRIV_EXTRA_TERMS",
    "BASE_PROPRIO_DIM",
    "BASE_PROPRIO_TERMS",
    "DEPTH_LATENT_DIM",
    "JEPA_FEATURE_DIM",
    "PRIV_DIM",
    "PRIV_TERMS",
    "PROP_HIST_LATENT_DIM",
    "STUDENT_FUSION_LATENT_DIM",
    "TEACHER_LATENT_DIM",
    "ColumnLayout",
    "ObservationLayout",
    "arm_aware_layout",
    "jeplo_v1_layout",
]
