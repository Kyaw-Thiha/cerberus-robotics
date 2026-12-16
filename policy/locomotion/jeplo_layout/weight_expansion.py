"""Non-GPL first-layer weight expansion helpers (pure numpy).

NOT derived from JEPLO (GPL-3.0).

Used to warm-start a JEPLO v1 policy/estimator checkpoint into the arm-aware v2 architecture
without changing outputs on old-layout inputs: every old input column is copied to the column
index with the same semantic tag in the new layout and every genuinely new input column
(arm joint pos/vel + DCPC appended per frame, etc.) gets weight column ZERO. Biases and all
later layers are unchanged (their shapes do not change).

The layout objects are duck-typed: they must expose ``columns`` (a sequence of unique hashable
tags; ``jeplo_layout.layout_spec.ColumnLayout`` satisfies this) and a ``dim`` property (or be a
tuple/list of tags).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping

import numpy as np


def _layout_columns(layout) -> tuple[Hashable, ...]:
    if hasattr(layout, "columns"):
        columns = tuple(layout.columns)
    elif isinstance(layout, (tuple, list)):
        columns = tuple(layout)
    else:
        raise TypeError(
            f"layout must be a ColumnLayout (has .columns) or a sequence of column tags, got {type(layout).__name__}"
        )
    seen: set[Hashable] = set()
    for tag in columns:
        if tag in seen:
            raise ValueError(f"duplicate column tag {tag!r} in layout")
        seen.add(tag)
    return columns


def _layout_name(layout, default: str) -> str:
    return str(getattr(layout, "name", default))


def first_layer_column_map(old_layout, new_layout) -> dict[int, int]:
    """Map old column index -> new column index by matching semantic tags.

    Raises ValueError if an old column tag is absent from the new layout (columns may move or
    stay, but old inputs cannot be dropped silently).
    """
    old_columns = _layout_columns(old_layout)
    new_columns = _layout_columns(new_layout)
    new_index = {tag: i for i, tag in enumerate(new_columns)}
    mapping: dict[int, int] = {}
    missing: list[Hashable] = []
    for old_index, tag in enumerate(old_columns):
        if tag not in new_index:
            missing.append(tag)
        else:
            mapping[old_index] = new_index[tag]
    if missing:
        preview = missing[:5]
        raise ValueError(
            f"{len(missing)} old column(s) from layout {_layout_name(old_layout, 'old')!r} are absent from "
            f"new layout {_layout_name(new_layout, 'new')!r}, e.g. {preview}. Cannot expand without dropping inputs."
        )
    return mapping


def expand_first_layer(old_weight, old_layout, new_layout) -> np.ndarray:
    """Return a new first-layer weight matrix with old columns copied to their new positions.

    Args:
        old_weight: 2-D array-like of shape ``(out_features, old_layout.dim)``.
        old_layout: semantic column layout of ``old_weight`` (``ColumnLayout``/tag sequence).
        new_layout: semantic column layout of the result.

    Returns:
        ``numpy.ndarray`` of shape ``(out_features, new_layout.dim)``, same dtype as
        ``old_weight``; columns not matched from ``old_layout`` are exactly zero.
    """
    weight = np.asarray(old_weight)
    if weight.ndim != 2:
        raise ValueError(f"old_weight must be a 2-D matrix, got shape {weight.shape}")
    old_columns = _layout_columns(old_layout)
    new_columns = _layout_columns(new_layout)
    if weight.shape[1] != len(old_columns):
        raise ValueError(
            f"old_weight has {weight.shape[1]} columns but old_layout {_layout_name(old_layout, 'old')!r} "
            f"has {len(old_columns)} columns"
        )
    mapping = first_layer_column_map(old_layout, new_layout)
    expanded = np.zeros((weight.shape[0], len(new_columns)), dtype=weight.dtype)
    for old_index, new_index in mapping.items():
        expanded[:, new_index] = weight[:, old_index]
    return expanded


def remap_state_dict_arrays(
    state_dict: Mapping[str, np.ndarray],
    layer_layouts: Mapping[str, tuple[object, object]],
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Expand the listed first-layer weight keys inside a numpy state-dict mapping.

    ``layer_layouts`` maps a state-dict weight key (e.g. ``"actor.0.weight"``) to
    ``(old_column_layout, new_column_layout)``. Keys not listed are copied through unchanged
    (as ``np.array(value, copy=True)`` when array-like; opaque values are kept). Returns
    ``(new_state_dict, expanded_keys)``.
    """
    new_state_dict: dict[str, np.ndarray] = {}
    expanded_keys: list[str] = []
    for key, value in state_dict.items():
        if key in layer_layouts:
            old_layout, new_layout = layer_layouts[key]
            new_state_dict[key] = expand_first_layer(value, old_layout, new_layout)
            expanded_keys.append(key)
        elif isinstance(value, np.ndarray):
            new_state_dict[key] = np.array(value, copy=True)
        else:
            new_state_dict[key] = value
    missing_keys = [key for key in layer_layouts if key not in state_dict]
    if missing_keys:
        raise KeyError(f"state_dict is missing layer weight keys required for expansion: {missing_keys}")
    return new_state_dict, expanded_keys


def arm_aware_expansion_specs(old_layout, new_layout) -> dict[str, tuple[object, object]]:
    """Weight-key -> (old column layout, new column layout) for the JEPLO v1 -> arm-aware v2 warm start.

    ``old_layout``/``new_layout`` are ``ObservationLayout`` instances (e.g. ``jeplo_v1_layout()``
    and ``arm_aware_layout()``). The first-layer weights whose input width changes are:
    actor (current proprio 45->62), critic (845->1051 = +170 history arm, +19 privileged
    arm/arm-contact, +17 critic-proprio arm), proprio history encoders (450->620), priv encoder
    (50->69 = +17 arm + 2 arm-contact), student proprio encoder (450->620) and the estimator's
    prop_hist encoder (450->620). The 19 JEPLO-order contact-force columns keep their v1 tags
    (positions unchanged within the 50-D base privileged block); the 2 arm-contact columns are
    new and receive zero weight columns. The height encoder/student high-feature encoder inputs
    are unchanged and are not listed (their tensors load as-is).
    """
    pairs = {
        "actor.0.weight": (old_layout.actor_input_columns(), new_layout.actor_input_columns()),
        "critic.0.weight": (old_layout.critic_input_columns(), new_layout.critic_input_columns()),
        "proprio_hist_encoder.0.weight": (
            old_layout.proprio_encoder_input_columns(),
            new_layout.proprio_encoder_input_columns(),
        ),
        "priv_encoder.0.weight": (
            old_layout.priv_encoder_input_columns(),
            new_layout.priv_encoder_input_columns(),
        ),
        "student_encoder.proprio_encoder.0.weight": (
            old_layout.proprio_encoder_input_columns(),
            new_layout.proprio_encoder_input_columns(),
        ),
        "prop_hist_encoder.0.weight": (
            old_layout.estimator_prop_hist_columns(),
            new_layout.estimator_prop_hist_columns(),
        ),
    }
    return pairs


__all__ = [
    "arm_aware_expansion_specs",
    "expand_first_layer",
    "first_layer_column_map",
    "remap_state_dict_arrays",
]
