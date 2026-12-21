"""Training-config allowlist validator for the four S19 pick_place IL configs (pure Python)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from policy.manipulation.datasets.obs_spec import (
    ACTION_KEY,
    ENV_STATE_KEY,
    STATE_KEY,
    load_observation_spec,
)

_HERE = Path(__file__).resolve().parent
DEFAULTS_PATH = _HERE / "lerobot071_defaults.yaml"
CONFIG_PATHS: tuple[Path, ...] = (
    _HERE / "act" / "j1_vision.yaml",
    _HERE / "act" / "j2_privileged.yaml",
    _HERE / "diffusion_policy" / "dp_vision.yaml",
    _HERE / "diffusion_policy" / "dp_privileged.yaml",
)
DRAWER_ACT_CONFIG_PATH: Path = _HERE / "act" / "drawer_vision.yaml"
ALL_CONFIG_PATHS: tuple[Path, ...] = CONFIG_PATHS + (DRAWER_ACT_CONFIG_PATH,)
ALLOWED_POLICY_KEYS = {
    "act": {"input_features", "output_features", "chunk_size", "n_action_steps"},
    "diffusion_policy": {"input_features", "output_features", "n_action_steps"},
}
ALLOWED_TOP_KEYS = {"name", "algo", "obs_variant", "n_demos", "steps", "dataset", "policy"}
ALLOWED_DATASET_KEYS = {"episodes"}
POLICY_TYPE = {"act": "act", "diffusion_policy": "diffusion"}


class TrainingConfigError(ValueError):
    """Raised when a training config changes anything outside the card's allowlist."""


def load_defaults(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or DEFAULTS_PATH).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def expected_features(obs_variant: str, spec: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (input_features, output_features) with channel-first VISUAL shapes for LeRobot 0.7.1."""
    spec = spec or load_observation_spec()
    variant = spec["variants"][obs_variant]
    inputs: dict[str, Any] = {}
    for key, ft in variant["features"].items():
        if ft.get("lerobot_dtype") == "video":
            h, w, c = [int(v) for v in ft["shape"]]
            inputs[key] = {"type": "VISUAL", "shape": [c, h, w]}
        elif key == ENV_STATE_KEY:
            inputs[key] = {"type": "ENV", "shape": [int(v) for v in ft["shape"]]}
        elif key == STATE_KEY:
            inputs[key] = {"type": "STATE", "shape": [int(v) for v in ft["shape"]]}
    outputs = {ACTION_KEY: {"type": "ACTION", "shape": [int(spec["action"]["dim"])]}}
    return inputs, outputs


def validate_training_config(cfg: Mapping[str, Any], defaults: Mapping[str, Any] | None = None) -> None:
    """Validate that only the allowlisted fields differ from LeRobot 0.7.1 defaults."""
    defaults = defaults or load_defaults()
    if not isinstance(cfg, Mapping):
        raise TrainingConfigError("training config must be a mapping")
    unknown_top = set(cfg) - ALLOWED_TOP_KEYS
    if unknown_top:
        raise TrainingConfigError(f"top-level keys outside allowlist: {sorted(unknown_top)}")
    for key in ("name", "algo", "obs_variant", "n_demos", "steps", "dataset", "policy"):
        if key not in cfg:
            raise TrainingConfigError(f"training config lacks {key!r}")
    algo = cfg["algo"]
    if algo not in ALLOWED_POLICY_KEYS:
        raise TrainingConfigError(f"algo must be act or diffusion_policy, got {algo!r}")
    variant = cfg["obs_variant"]
    if variant not in ("vision", "privileged"):
        raise TrainingConfigError(f"obs_variant must be vision or privileged, got {variant!r}")
    if isinstance(cfg["n_demos"], bool) or not isinstance(cfg["n_demos"], int) or cfg["n_demos"] < 1:
        raise TrainingConfigError(f"n_demos must be a positive int, got {cfg['n_demos']!r}")
    if int(cfg["steps"]) != int(defaults["train"]["steps"]):
        raise TrainingConfigError(f"steps {cfg['steps']} != installed 0.7.1 default {defaults['train']['steps']}")
    dataset = cfg["dataset"]
    if not isinstance(dataset, Mapping) or set(dataset) - ALLOWED_DATASET_KEYS:
        raise TrainingConfigError(f"dataset may only override episodes, got {dataset!r}")
    episodes = dataset.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != cfg["n_demos"]:
        raise TrainingConfigError("dataset.episodes must be a list of length n_demos")
    if episodes != list(range(len(episodes))):
        raise TrainingConfigError("dataset.episodes must be the sorted prefix 0..n_demos-1")
    policy = cfg["policy"]
    if not isinstance(policy, Mapping):
        raise TrainingConfigError("policy must be a mapping")
    unknown_policy = set(policy) - ALLOWED_POLICY_KEYS[algo]
    if unknown_policy:
        raise TrainingConfigError(f"policy keys outside allowlist for {algo}: {sorted(unknown_policy)}")
    inputs, outputs = expected_features(variant)
    if policy.get("input_features") != inputs:
        raise TrainingConfigError(
            f"input_features do not match {variant} spec: {policy.get('input_features')!r} != {inputs!r}"
        )
    if policy.get("output_features") != outputs:
        raise TrainingConfigError("output_features must be action with shape [7]")
    if algo == "act":
        if int(policy.get("chunk_size", -1)) != 40 or int(policy.get("n_action_steps", -1)) != 40:
            raise TrainingConfigError("ACT chunk_size and n_action_steps must be 40 (2 s at 20 Hz)")
    else:
        if int(policy.get("n_action_steps", -1)) != 40:
            raise TrainingConfigError("DP n_action_steps must be 40 (2 s at 20 Hz)")
        default_horizon = int(defaults["diffusion"]["horizon"])
        if default_horizon - int(defaults["diffusion"]["n_obs_steps"]) + 1 < 40:
            raise TrainingConfigError("DP default horizon cannot satisfy n_action_steps=40")


def load_training_config(path: str | Path, *, defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    validate_training_config(cfg, defaults)
    return dict(cfg)


def resolved_config(cfg: Mapping[str, Any], defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge the 0.7.1 defaults with a validated config and return the full resolved mapping."""
    defaults = defaults or load_defaults()
    validate_training_config(cfg, defaults)
    algo = cfg["algo"]
    policy_key = POLICY_TYPE[algo]
    policy = dict(defaults[policy_key])
    policy.update(cfg["policy"])
    dataset = dict(defaults["dataset"])
    dataset.update(cfg["dataset"])
    train = dict(defaults["train"])
    train["steps"] = int(cfg["steps"])
    return {"name": cfg["name"], "algo": algo, "obs_variant": cfg["obs_variant"],
            "train": train, "dataset": dataset, "policy": policy}


def policy_config_kwargs(cfg: Mapping[str, Any], *, defaults: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Keyword arguments for LeRobot's ACTConfig/DiffusionConfig (features as plain dicts)."""
    resolved = resolved_config(cfg, defaults)
    policy = dict(resolved["policy"])
    return {"type": POLICY_TYPE[resolved["algo"]], **policy}


def make_lerobot_policy_config(cfg: Mapping[str, Any]):
    """Instantiate the real LeRobot 0.7.1 policy config (lazy heavy import; requires lerobot)."""
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

    kwargs = policy_config_kwargs(cfg)
    policy_type = kwargs.pop("type")
    input_features = {
        key: PolicyFeature(type=FeatureType(ft["type"]), shape=tuple(int(v) for v in ft["shape"]))
        for key, ft in kwargs.pop("input_features").items()
    }
    output_features = {
        key: PolicyFeature(type=FeatureType(ft["type"]), shape=tuple(int(v) for v in ft["shape"]))
        for key, ft in kwargs.pop("output_features").items()
    }
    cls = ACTConfig if policy_type == "act" else DiffusionConfig
    config = cls(input_features=input_features, output_features=output_features, **kwargs)
    config.validate_features()
    return config
