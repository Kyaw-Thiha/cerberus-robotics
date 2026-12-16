"""Torch-free checkpoint key mapping / shape planning for the JEPLO CTS port.

NOT dependent on torch/numpy: values are opaque handles (tensors/arrays) or plain shape tuples;
only keys and shapes are inspected.

Vocabulary
----------
* **JEPLO format** (what JEPLO's ``OnPolicyRunnerTeacherCTS.save`` writes, and what the real v1
  checkpoints ``ckpt_model_15750.pt`` / ``ckpt_model_16199.pt`` contain): top-level
  ``model_state_dict`` with JEPLO policy keys (``actor.*``, ``critic.*``,
  ``proprio_hist_encoder.*``, ``height_map_encoder.*``, ``priv_encoder.*``,
  ``student_encoder.*``, ``std``/``log_std``) plus ``estimator_state_dict`` (JEPLO estimator keys)
  and the optimizer / iteration / curriculum keys. "Split" here means the policy and sensor
  estimator state dicts are stored in two top-level dicts, not one combined module.
* **rsl-rl-lib 5.5.1 split format** (what stock ``PPO.save`` / ``OnPolicyRunner.save`` write):
  ``actor_state_dict`` (``mlp.<i>.{weight,bias}`` + ``distribution.std_param``), ``critic_state_dict``,
  ``optimizer_state_dict``, ``iter``, ``infos`` (Lab 3.0 also uses ``student_state_dict`` /
  ``teacher_state_dict`` for distillation; see data/ref/rsl_rl_5.5.1/rsl_rl/algorithms/ppo.py:374-384,
  data/ref/IsaacLab-v3.0.0/source/isaaclab_rl/isaaclab_rl/rsl_rl/distillation_cfg.py).

This module converts both ways, validates shapes against the JEPLO architecture, and never imports
torch. Torch-dependent loading lives in the runner/train entry.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

JEPLO_FORMAT_CTS = "jeplo_cts"
JEPLO_FORMAT_TEACHER = "jeplo_teacher"
RSL_RL_SPLIT = "rsl_rl_split"
FORMAT_UNKNOWN = "unknown"

POLICY_GROUP_PREFIXES: dict[str, str] = {
    "actor": "actor.",
    "critic": "critic.",
    "proprio_hist_encoder": "proprio_hist_encoder.",
    "height_map_encoder": "height_map_encoder.",
    "priv_encoder": "priv_encoder.",
    "student_encoder": "student_encoder.",
}
POLICY_GROUPS = tuple(POLICY_GROUP_PREFIXES)
DISTRIBUTION_KEYS = ("std", "log_std")
JEPLO_SAVE_TOP_LEVEL_KEYS = (
    "model_state_dict",
    "optimizer_state_dict",
    "student_encoder_optimizer_state_dict",
    "estimator_state_dict",
    "estimator_optimizer_state_dict",
    "iter",
    "completed_iterations",
    "curriculum_state",
    "tot_timesteps",
    "infos",
)
RSL_RL_SPLIT_MODEL_KEYS = ("actor_state_dict", "critic_state_dict", "student_state_dict", "teacher_state_dict")


class CheckpointFormatError(ValueError):
    """Checkpoint keys/shapes do not match any supported layout."""


class CheckpointShapeError(ValueError):
    """A state dict's keys/shapes do not match the expected architecture."""


def shape_of(value) -> tuple[int, ...]:
    """Return a shape tuple from a tensor/array (``.shape``) or a plain tuple/list of ints."""
    if hasattr(value, "shape"):
        return tuple(int(s) for s in value.shape)
    if isinstance(value, (tuple, list)) and all(isinstance(s, int) for s in value):
        return tuple(int(s) for s in value)
    raise TypeError(f"cannot read a shape from {type(value).__name__}; pass a tensor/array or a shape tuple")


def shapes_of(state_dict: Mapping[str, object]) -> dict[str, tuple[int, ...]]:
    """Return ``{key: shape}`` for a plain state-dict-like mapping."""
    return {key: shape_of(value) for key, value in state_dict.items()}


# --------------------------------------------------------------------------------------
# JEPLO policy state-dict split/merge
# --------------------------------------------------------------------------------------


def split_jeplo_policy_state_dict(policy_sd: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """Split a JEPLO policy state dict into named groups (relative keys inside each group)."""
    groups: dict[str, dict[str, object]] = {name: {} for name in POLICY_GROUPS}
    groups["distribution"] = {}
    other: dict[str, object] = {}
    for key, value in policy_sd.items():
        matched = False
        for group, prefix in POLICY_GROUP_PREFIXES.items():
            if key.startswith(prefix):
                groups[group][key[len(prefix) :]] = value
                matched = True
                break
        if matched:
            continue
        if key in DISTRIBUTION_KEYS:
            groups["distribution"][key] = value
        else:
            other[key] = value
    if other:
        groups["other"] = other
    return groups


def merge_jeplo_policy_state_dict(groups: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    """Inverse of :func:`split_jeplo_policy_state_dict`."""
    state_dict: dict[str, object] = {}
    for group, prefix in POLICY_GROUP_PREFIXES.items():
        for relative_key, value in groups.get(group, {}).items():
            state_dict[prefix + relative_key] = value
    for key, value in groups.get("distribution", {}).items():
        if key not in DISTRIBUTION_KEYS:
            raise CheckpointFormatError(f"unknown distribution key {key!r}")
        state_dict[key] = value
    for key, value in groups.get("other", {}).items():
        if key in state_dict:
            raise CheckpointFormatError(f"duplicate key {key!r} while merging policy groups")
        state_dict[key] = value
    return state_dict


def jeplo_policy_to_rsl_rl_split(policy_sd: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """Convert JEPLO policy keys into an rsl-rl-lib 5.5.1-style split checkpoint dict.

    ``actor.*`` / ``critic.*`` map to ``mlp.<i>.*`` inside ``actor_state_dict`` /
    ``critic_state_dict``; JEPLO's ``std`` -> ``distribution.std_param`` (``log_std`` ->
    ``distribution.log_std_param``). JEPLO-only sub-networks (the three teacher encoders and
    ``student_encoder``) have no stock 5.5.1 MLPModel home and are carried in extra
    ``encoder_state_dict`` / ``student_encoder_state_dict`` entries so the conversion is lossless
    for our runner.
    """
    groups = split_jeplo_policy_state_dict(policy_sd)
    actor_sd: dict[str, object] = {}
    for key, value in groups["actor"].items():
        if not key.startswith("actor."):
            actor_sd["mlp." + key] = value
        else:
            actor_sd[key] = value
    for key, value in groups["distribution"].items():
        actor_sd[{"std": "distribution.std_param", "log_std": "distribution.log_std_param"}[key]] = value
    critic_sd: dict[str, object] = {}
    for key, value in groups["critic"].items():
        critic_sd[key if key.startswith("critic.") else "mlp." + key] = value

    encoders_sd: dict[str, object] = {}
    for group in ("proprio_hist_encoder", "height_map_encoder", "priv_encoder"):
        prefix = POLICY_GROUP_PREFIXES[group]
        for key, value in groups[group].items():
            encoders_sd[prefix + key] = value
    student_sd: dict[str, object] = {}
    for key, value in groups["student_encoder"].items():
        student_sd["student_encoder." + key] = value

    out: dict[str, dict[str, object]] = {
        "actor_state_dict": actor_sd,
        "critic_state_dict": critic_sd,
    }
    if encoders_sd:
        out["encoder_state_dict"] = encoders_sd
    if student_sd:
        out["student_encoder_state_dict"] = student_sd
    if groups.get("other"):
        out["other_state_dict"] = dict(groups["other"])
    return out


def _convert_mlp_state_dict(sd: Mapping[str, object], target_prefix: str) -> dict[str, object]:
    """Map rsl-rl 5 ``mlp.*``/``distribution.*``/``obs_normalizer.*`` keys to JEPLO ``actor.*``/``std``."""
    out: dict[str, object] = {}
    for key, value in sd.items():
        if key.startswith("mlp."):
            out[target_prefix + key[len("mlp.") :]] = value
        elif key == "distribution.std_param":
            out["std"] = value
        elif key == "distribution.log_std_param":
            out["log_std"] = value
        elif key.startswith("obs_normalizer."):
            # Carried losslessly under a distinct prefix; the JEPLO policy has no normalizer
            # (empirical_normalization=false) and validation will flag it unless dropped.
            out[target_prefix + key] = value
        elif key.startswith(target_prefix) or key in DISTRIBUTION_KEYS:
            out[key] = value
        elif key.startswith("distribution."):
            raise CheckpointFormatError(f"unsupported distribution state key {key!r}")
        else:
            raise CheckpointFormatError(f"unrecognised key {key!r} in {target_prefix} state dict")
    return out


def rsl_rl_split_to_jeplo(split: Mapping[str, object]) -> dict[str, object]:
    """Convert an rsl-rl-lib 5.5.1 split checkpoint mapping into JEPLO policy state-dict keys.

    Accepts a full checkpoint or a bare split mapping. ``teacher_state_dict`` (distillation)
    is used as the actor source if ``actor_state_dict`` is absent (the teacher policy is the
    same actor architecture).
    """
    out: dict[str, object] = {}
    actor_sd = split.get("actor_state_dict", split.get("teacher_state_dict"))
    if actor_sd is not None:
        out.update(_convert_mlp_state_dict(actor_sd, "actor."))
    critic_sd = split.get("critic_state_dict")
    if critic_sd is not None:
        out.update(_convert_mlp_state_dict(critic_sd, "critic."))
    for key, value in split.get("encoder_state_dict", {}).items():
        if not key.startswith(("proprio_hist_encoder.", "height_map_encoder.", "priv_encoder.")):
            raise CheckpointFormatError(f"unexpected encoder key {key!r}")
        out[key] = value
    for key, value in split.get("student_encoder_state_dict", {}).items():
        if key.startswith("student_encoder."):
            out[key] = value
        else:
            out["student_encoder." + key] = value
    for key, value in split.get("other_state_dict", {}).items():
        out[key] = value
    if not out:
        raise CheckpointFormatError("mapping contains no actor/critic/encoder/student state dicts")
    return out


def classify_checkpoint(loaded: Mapping[str, object]) -> str:
    """Classify a loaded checkpoint dict as jeplo_cts / jeplo_teacher / rsl_rl_split / unknown."""
    if not isinstance(loaded, Mapping):
        return FORMAT_UNKNOWN
    if "model_state_dict" in loaded:
        model_sd = loaded["model_state_dict"]
        is_cts = "student_encoder_optimizer_state_dict" in loaded or (
            isinstance(model_sd, Mapping)
            and any(str(key).startswith("student_encoder.") for key in model_sd)
        )
        return JEPLO_FORMAT_CTS if is_cts else JEPLO_FORMAT_TEACHER
    if any(key in loaded for key in RSL_RL_SPLIT_MODEL_KEYS):
        return RSL_RL_SPLIT
    return FORMAT_UNKNOWN


def extract_policy_state_dict(loaded: Mapping[str, object]) -> dict[str, object]:
    """Return a JEPLO-keyed policy state dict from either supported checkpoint format."""
    fmt = classify_checkpoint(loaded)
    if fmt in (JEPLO_FORMAT_CTS, JEPLO_FORMAT_TEACHER):
        model_sd = loaded["model_state_dict"]
        if not isinstance(model_sd, Mapping):
            raise CheckpointFormatError("model_state_dict is not a mapping")
        return dict(model_sd)
    if fmt == RSL_RL_SPLIT:
        return rsl_rl_split_to_jeplo(loaded)
    raise CheckpointFormatError(
        "unrecognised checkpoint format: expected 'model_state_dict' (JEPLO) or "
        "'actor_state_dict'/'critic_state_dict' (rsl-rl-lib 5.x split)"
    )


def extract_estimator_state_dict(loaded: Mapping[str, object]) -> dict[str, object] | None:
    """Return the JEPLO sensor-estimator state dict if present, else None."""
    estimator_sd = loaded.get("estimator_state_dict")
    if estimator_sd is None:
        return None
    if not isinstance(estimator_sd, Mapping):
        raise CheckpointFormatError("estimator_state_dict is not a mapping")
    return dict(estimator_sd)


# --------------------------------------------------------------------------------------
# Expected shapes (JEPLO architecture)
# --------------------------------------------------------------------------------------


def _linear_shapes(prefix: str, in_dim: int, hidden_dims: Iterable[int], out_dim: int | None) -> dict:
    shapes: dict[str, tuple[int, ...]] = {}
    index = 0
    current = int(in_dim)
    for hidden in hidden_dims:
        hidden = int(hidden)
        shapes[f"{prefix}.{index}.weight"] = (hidden, current)
        shapes[f"{prefix}.{index}.bias"] = (hidden,)
        current = hidden
        index += 2
    if out_dim is not None:
        shapes[f"{prefix}.{index}.weight"] = (int(out_dim), current)
        shapes[f"{prefix}.{index}.bias"] = (int(out_dim),)
    return shapes


def expected_jeplo_policy_shapes(
    *,
    actor_input_dim: int,
    critic_input_dim: int,
    proprio_hist_dim: int,
    height_scan_dim: int,
    priv_dim: int,
    jepa_feature_dim: int,
    num_actions: int,
    actor_hidden_dims: Iterable[int] = (512, 256, 128),
    critic_hidden_dims: Iterable[int] = (512, 256, 128),
    student_proprio_hist_dim: int | None = None,
    noise_std_key: str = "std",
    encoder_hidden_dims: Iterable[int] = (256, 128),
    encoder_out_dim: int = 64,
    student_hidden_dims: Iterable[int] = (512, 256),
    student_branch_out_dims: Iterable[int] = (128, 128),
    student_fusion_hidden_dims: Iterable[int] = (512, 256),
    teacher_latent_dims: Iterable[int] = (64, 64, 64),
) -> dict[str, tuple[int, ...]]:
    """Expected policy state-dict shapes for the JEPLO ActorCriticTeacher(CTS) architecture."""
    shapes: dict[str, tuple[int, ...]] = {}
    shapes.update(_linear_shapes("actor", actor_input_dim, actor_hidden_dims, num_actions))
    shapes.update(_linear_shapes("critic", critic_input_dim, critic_hidden_dims, 1))
    shapes.update(_linear_shapes("proprio_hist_encoder", proprio_hist_dim, encoder_hidden_dims, encoder_out_dim))
    shapes.update(_linear_shapes("height_map_encoder", height_scan_dim, encoder_hidden_dims, encoder_out_dim))
    shapes.update(_linear_shapes("priv_encoder", priv_dim, encoder_hidden_dims, encoder_out_dim))

    high_out, proprio_out = tuple(student_branch_out_dims)
    shapes.update(
        _linear_shapes(
            "student_encoder.high_feat_encoder", jepa_feature_dim, student_hidden_dims, high_out
        )
    )
    student_proprio = proprio_hist_dim if student_proprio_hist_dim is None else int(student_proprio_hist_dim)
    shapes.update(
        _linear_shapes(
            "student_encoder.proprio_encoder", student_proprio, student_hidden_dims, proprio_out
        )
    )
    fusion_hidden = tuple(int(h) for h in student_fusion_hidden_dims)
    shapes.update(_linear_shapes("student_encoder.fusion", high_out + proprio_out, fusion_hidden, None))
    fusion_last = fusion_hidden[-1]
    for head_index, output_dim in enumerate(teacher_latent_dims):
        shapes[f"student_encoder.latent_heads.{head_index}.0.weight"] = (int(output_dim), fusion_last)
        shapes[f"student_encoder.latent_heads.{head_index}.0.bias"] = (int(output_dim),)

    if noise_std_key:
        if noise_std_key not in DISTRIBUTION_KEYS:
            raise ValueError(f"noise_std_key must be one of {DISTRIBUTION_KEYS}, got {noise_std_key!r}")
        shapes[noise_std_key] = (int(num_actions),)
    return shapes


def expected_jeplo_estimator_shapes(
    *,
    prop_hist_dim: int,
    num_depth_channels: int,
    action_hist_dim: int,
    depth_image_shape: tuple[int, int] = (32, 64),
    patch_size: tuple[int, int] = (4, 8),
    embed_dim: int = 128,
    depth_blocks: int = 6,
    num_heads: int = 4,
    mlp_ratio: float = 2.0,
    out_dim: int = 64,
    hidden_mlp_dims: Iterable[int] = (512, 256),
    prop_hist_latent_dim: int = 32,
    action_hidden_dims: Iterable[int] = (256, 128),
    action_hist_latent_dim: int = 32,
    latent_pred_hidden_dim: int = 512,
    depth_latent_dim: int = 64,
    predictor_hidden_dims: Iterable[int] = (512, 256),
    sigreg_knots: int = 17,
) -> dict[str, tuple[int, ...]]:
    """Expected sensor-estimator state-dict shapes (SmallViT + GRU + predictors + lejepa buffers)."""
    if embed_dim % num_heads != 0:
        raise ValueError("embed_dim must be divisible by num_heads")
    H, W = depth_image_shape
    pH, pW = patch_size
    if H % pH or W % pW:
        raise ValueError("depth_image_shape must be divisible by patch_size")
    grid_h, grid_w = H // pH, W // pW
    if embed_dim % 4:
        raise ValueError("embed_dim must be divisible by 4 for the 2D sin-cos positional embedding")
    head_dim = embed_dim // num_heads
    mlp_hidden = int(embed_dim * mlp_ratio)

    shapes: dict[str, tuple[int, ...]] = {}
    shapes["depth_encoder.patch_embed.weight"] = (embed_dim, num_depth_channels, pH, pW)
    shapes["depth_encoder.patch_embed.bias"] = (embed_dim,)
    shapes["depth_encoder.cls_token"] = (1, 1, embed_dim)
    shapes["depth_encoder.cls_pos_embed"] = (1, 1, embed_dim)
    for i in range(depth_blocks):
        base = f"depth_encoder.blocks.{i}"
        shapes[f"{base}.norm1.weight"] = (embed_dim,)
        shapes[f"{base}.norm1.bias"] = (embed_dim,)
        shapes[f"{base}.qkv.weight"] = (3 * embed_dim, embed_dim)
        shapes[f"{base}.qkv.bias"] = (3 * embed_dim,)
        shapes[f"{base}.q_norm.weight"] = (head_dim,)
        shapes[f"{base}.q_norm.bias"] = (head_dim,)
        shapes[f"{base}.k_norm.weight"] = (head_dim,)
        shapes[f"{base}.k_norm.bias"] = (head_dim,)
        shapes[f"{base}.proj.weight"] = (embed_dim, embed_dim)
        shapes[f"{base}.proj.bias"] = (embed_dim,)
        shapes[f"{base}.norm2.weight"] = (embed_dim,)
        shapes[f"{base}.norm2.bias"] = (embed_dim,)
        shapes[f"{base}.mlp.0.weight"] = (mlp_hidden, embed_dim)
        shapes[f"{base}.mlp.0.bias"] = (mlp_hidden,)
        shapes[f"{base}.mlp.2.weight"] = (embed_dim, mlp_hidden)
        shapes[f"{base}.mlp.2.bias"] = (embed_dim,)
    shapes["depth_encoder.norm.weight"] = (embed_dim,)
    shapes["depth_encoder.norm.bias"] = (embed_dim,)
    shapes["depth_encoder.head.0.weight"] = (out_dim, embed_dim)
    shapes["depth_encoder.head.0.bias"] = (out_dim,)
    shapes["depth_encoder.head.1.weight"] = (out_dim,)
    shapes["depth_encoder.head.1.bias"] = (out_dim,)
    shapes["depth_encoder.head.1.running_mean"] = (out_dim,)
    shapes["depth_encoder.head.1.running_var"] = (out_dim,)
    shapes["depth_encoder.head.1.num_batches_tracked"] = ()
    # grid_h/grid_w only affect the non-persistent pos_embed buffer (not in state_dict).
    assert grid_h > 0 and grid_w > 0

    shapes.update(
        _linear_shapes("prop_hist_encoder", prop_hist_dim, hidden_mlp_dims, prop_hist_latent_dim)
    )
    shapes.update(
        _linear_shapes("action_hist_encoder", action_hist_dim, action_hidden_dims, action_hist_latent_dim)
    )
    gru_input = depth_latent_dim + prop_hist_latent_dim
    shapes["pred_gru.weight_ih"] = (3 * latent_pred_hidden_dim, gru_input)
    shapes["pred_gru.weight_hh"] = (3 * latent_pred_hidden_dim, latent_pred_hidden_dim)
    shapes["pred_gru.bias_ih"] = (3 * latent_pred_hidden_dim,)
    shapes["pred_gru.bias_hh"] = (3 * latent_pred_hidden_dim,)
    predictor_input = latent_pred_hidden_dim + action_hist_latent_dim
    shapes.update(
        _linear_shapes("latent_predictor", predictor_input, predictor_hidden_dims, depth_latent_dim)
    )
    shapes.update(
        _linear_shapes(
            "prop_latent_predictor", predictor_input, predictor_hidden_dims, prop_hist_latent_dim
        )
    )
    shapes["sigreg_loss.global_step"] = ()
    shapes["sigreg_loss.univariate_test.t"] = (sigreg_knots,)
    shapes["sigreg_loss.univariate_test.phi"] = (sigreg_knots,)
    shapes["sigreg_loss.univariate_test.weights"] = (sigreg_knots,)
    return shapes


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def validate_state_dict(
    state_dict: Mapping[str, object], expected_shapes: Mapping[str, tuple[int, ...]]
) -> dict[str, object]:
    """Compare a state dict's keys/shapes against expected shapes.

    Returns a report ``{"missing": [...], "unexpected": [...], "shape_mismatches": {key: (actual, expected)},
    "ok": bool}`` without raising.
    """
    actual_keys = set(state_dict)
    expected_keys = set(expected_shapes)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    mismatches: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for key in sorted(actual_keys & expected_keys):
        actual_shape = shape_of(state_dict[key])
        expected_shape = tuple(int(s) for s in expected_shapes[key])
        if actual_shape != expected_shape:
            mismatches[key] = (actual_shape, expected_shape)
    return {
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatches": mismatches,
        "ok": not missing and not unexpected and not mismatches,
    }


def assert_state_dict_matches(
    state_dict: Mapping[str, object],
    expected_shapes: Mapping[str, tuple[int, ...]],
    *,
    name: str = "state_dict",
    allow_missing: Iterable[str] = (),
    allow_unexpected: Iterable[str] = (),
) -> dict[str, object]:
    """Raise :class:`CheckpointShapeError` with a readable report unless the state dict matches."""
    report = validate_state_dict(state_dict, expected_shapes)
    missing = [key for key in report["missing"] if key not in set(allow_missing)]
    unexpected = [key for key in report["unexpected"] if key not in set(allow_unexpected)]
    if missing or unexpected or report["shape_mismatches"]:
        details = []
        if missing:
            details.append(f"missing {len(missing)}: {missing[:8]}{'...' if len(missing) > 8 else ''}")
        if unexpected:
            details.append(f"unexpected {len(unexpected)}: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
        if report["shape_mismatches"]:
            items = list(report["shape_mismatches"].items())[:8]
            details.append(
                "shape mismatches: "
                + ", ".join(f"{key} actual={a} expected={e}" for key, (a, e) in items)
            )
        raise CheckpointShapeError(f"{name} does not match expected JEPLO architecture: " + "; ".join(details))
    return report



def _expanded_first_layer_keys(
    state_dict: Mapping[str, object],
    old_shapes: Mapping[str, tuple[int, ...]],
    new_shapes: Mapping[str, tuple[int, ...]],
    *,
    name: str,
) -> tuple[str, list[str]]:
    old_report = validate_state_dict(state_dict, old_shapes)
    new_report = validate_state_dict(state_dict, new_shapes)
    if new_report["ok"]:
        return "same_layout", []
    if not old_report["ok"]:
        raise CheckpointShapeError(
            f"{name} state dict matches neither the old nor the new layout shapes: "
            f"vs old missing={old_report['missing'][:5]} unexpected={old_report['unexpected'][:5]} "
            f"mismatches={list(old_report['shape_mismatches'].items())[:5]}; "
            f"vs new missing={new_report['missing'][:5]} unexpected={new_report['unexpected'][:5]} "
            f"mismatches={list(new_report['shape_mismatches'].items())[:5]}"
        )
    if new_report["missing"] or new_report["unexpected"]:
        raise CheckpointShapeError(
            f"{name} state dict keys do not match the new layout key set "
            f"(missing={new_report['missing'][:5]}, unexpected={new_report['unexpected'][:5]})"
        )
    expanded = sorted(new_report["shape_mismatches"])
    for key in expanded:
        old_shape = tuple(old_shapes[key])
        new_shape = tuple(new_shapes[key])
        if len(old_shape) != 2 or len(new_shape) != 2 or old_shape[0] != new_shape[0]:
            raise CheckpointShapeError(
                f"cannot warm-start {name} key {key!r}: only 2-D first-layer weights with the same output "
                f"width can be expanded, got old={old_shape}, new={new_shape}"
            )
    return "expand", expanded


def plan_layout_warm_start(
    policy_state_dict: Mapping[str, object],
    estimator_state_dict: Mapping[str, object] | None,
    *,
    old_policy_shapes: Mapping[str, tuple[int, ...]],
    new_policy_shapes: Mapping[str, tuple[int, ...]],
    old_estimator_shapes: Mapping[str, tuple[int, ...]] | None = None,
    new_estimator_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> dict[str, object]:
    """Torch-free plan for loading a JEPLO checkpoint into a possibly widened layout.

    Validates the state dict shapes against the old (v1) and new (arm-aware) shape plans and
    classifies every changed key as an expandable 2-D first-layer weight (same output width,
    changed input width). No arrays are touched here; train entry applies
    ``jeplo_layout.weight_expansion.expand_first_layer`` using the returned key lists.
    """
    policy_mode, expanded = _expanded_first_layer_keys(
        policy_state_dict, old_policy_shapes, new_policy_shapes, name="policy"
    )
    expanded_estimator: list[str] = []
    estimator_mode = "absent"
    if estimator_state_dict is not None:
        if old_estimator_shapes is None or new_estimator_shapes is None:
            raise CheckpointShapeError("estimator shapes are required to plan estimator warm start")
        estimator_mode, expanded_estimator = _expanded_first_layer_keys(
            estimator_state_dict, old_estimator_shapes, new_estimator_shapes, name="estimator"
        )
    if policy_mode == "same_layout" and estimator_mode in ("same_layout", "absent"):
        mode = "same_layout"
    else:
        mode = "expand"
    return {
        "mode": mode,
        "policy_mode": policy_mode,
        "estimator_mode": estimator_mode,
        "expanded_keys": expanded,
        "expanded_estimator_keys": expanded_estimator,
        "unchanged_keys": sorted(set(policy_state_dict) - set(expanded)),
        "unchanged_estimator_keys": (
            sorted(set(estimator_state_dict) - set(expanded_estimator))
            if estimator_state_dict is not None
            else []
        ),
    }

__all__ = [
    "DISTRIBUTION_KEYS",
    "FORMAT_UNKNOWN",
    "JEPLO_FORMAT_CTS",
    "JEPLO_FORMAT_TEACHER",
    "JEPLO_SAVE_TOP_LEVEL_KEYS",
    "POLICY_GROUPS",
    "POLICY_GROUP_PREFIXES",
    "RSL_RL_SPLIT",
    "RSL_RL_SPLIT_MODEL_KEYS",
    "CheckpointFormatError",
    "CheckpointShapeError",
    "assert_state_dict_matches",
    "classify_checkpoint",
    "expected_jeplo_estimator_shapes",
    "expected_jeplo_policy_shapes",
    "extract_estimator_state_dict",
    "extract_policy_state_dict",
    "jeplo_policy_to_rsl_rl_split",
    "merge_jeplo_policy_state_dict",
    "plan_layout_warm_start",
    "rsl_rl_split_to_jeplo",
    "shape_of",
    "shapes_of",
    "split_jeplo_policy_state_dict",
    "validate_state_dict",
]
