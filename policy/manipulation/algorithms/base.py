"""One algorithm interface and pure-python helpers shared by all adapters.

``ImitationAlgorithm`` is the single contract: ``name``, ``required_dataset_fields()``,
``build_train_command(dataset_path, out_dir, config) -> list[str]`` (pure, never executes),
``train(...)`` (executes via subprocess, lazily imported), ``build_eval_policy(checkpoint)``
(lazy) and ``describe()``.  The registry has no silent default: ``get_algorithm(name)`` raises
``ValueError`` for an unknown or missing name.

No torch/lerobot/h5py/isaaclab imports at module level; adapters import heavy libraries only
inside the callables they return or inside ``train``.
"""

from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from policy.manipulation.datasets.schema import (
    REQUIRED_FIELDS,
    DatasetManifest,
    load_manifest_for_dataset,
)

ALGORITHM_PACKAGE = __name__.rsplit(".", 1)[0]

_BUILTINS: dict[str, str] = {
    "act": "policy.manipulation.algorithms.act:ActAlgorithm",
    "diffusion_policy": "policy.manipulation.algorithms.diffusion_policy:DiffusionPolicyAlgorithm",
    "bc": "policy.manipulation.algorithms.bc:BcAlgorithm",
    "groot": "policy.manipulation.algorithms.groot:GrootAlgorithm",
    "ppo_teacher": "policy.manipulation.algorithms.ppo_teacher:PpoTeacherAlgorithm",
    "dagger_student": "policy.manipulation.algorithms.dagger_student:DaggerStudentAlgorithm",
}
_REGISTRY: dict[str, str] = dict(_BUILTINS)
_INSTANCES: dict[str, ImitationAlgorithm] = {}


class ImitationAlgorithm(ABC):
    """Abstract base for every imitation/teacher/student algorithm adapter."""

    name: str = ""

    def __init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"{type(self).__name__} must define a non-empty class-level name")

    def required_dataset_fields(self) -> tuple[str, ...]:
        """Manifest fields the paired dataset must have (defaults to the schema's required fields)."""
        return REQUIRED_FIELDS

    @abstractmethod
    def build_train_command(
        self,
        dataset_path: str | Path,
        out_dir: str | Path,
        config: Mapping[str, Any] | None = None,
    ) -> list[str]:
        """Return the training argv (pure; never executes anything)."""

    def train(
        self,
        dataset_path: str | Path,
        out_dir: str | Path,
        config: Mapping[str, Any] | None = None,
        *,
        run: Callable[..., Any] | None = None,
        check: bool = True,
    ) -> Any:
        """Build and execute the training command. ``subprocess`` is imported lazily."""
        argv = self.build_train_command(dataset_path, out_dir, config)
        if run is None:
            run = subprocess.run
        return run(argv, check=check)

    @abstractmethod
    def build_eval_policy(self, checkpoint: str | Path) -> Callable[..., Any]:
        """Return a callable policy for ``checkpoint``; heavy imports stay lazy inside it."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Metadata used by the support matrix (no heavy imports)."""


# --- shared pure helpers -------------------------------------------------------------------------


def load_package_config(module_file: str | Path, filename: str = "config.yaml") -> dict[str, Any]:
    """Load ``<adapter package>/<filename>`` (YAML) — all hyperparameters/flags live there."""
    path = Path(module_file).with_name(filename)
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"algorithm config {path} must be a mapping")
    return cfg


def merge_config(default_cfg: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Shallow override of top-level keys; ``flags`` mappings are merged instead of replaced."""
    out = dict(default_cfg)
    if not overrides:
        return out
    for key, value in overrides.items():
        if (
            key == "flags"
            and isinstance(value, Mapping)
            and isinstance(out.get("flags"), Mapping)
        ):
            flags = dict(out["flags"])
            flags.update(value)
            out["flags"] = flags
        else:
            out[key] = value
    return out


def format_flag_args(flags: Mapping[str, Any] | None) -> list[str]:
    """Deterministically format a flag mapping as argv tokens.

    - ``None`` -> presence flag ``--key``
    - ``bool`` -> ``--key=true|false``
    - list/tuple -> ``--key v1 v2 ...``
    - scalar -> ``--key=value``
    Keys are sorted for deterministic argv.
    """
    if not flags:
        return []
    argv: list[str] = []
    for key in sorted(flags):
        value = flags[key]
        if value is None:
            argv.append(f"--{key}")
        elif isinstance(value, bool):
            argv.append(f"--{key}={'true' if value else 'false'}")
        elif isinstance(value, (list, tuple)):
            argv.append(f"--{key}")
            argv.extend(str(item) for item in value)
        else:
            argv.append(f"--{key}={value}")
    return argv


def require_manifest(
    dataset_path: str | Path, config: Mapping[str, Any] | None
) -> DatasetManifest:
    """Validate/return the dataset manifest (explicit ``config['manifest']`` or on disk).

    Raises ``ManifestError`` (ValueError) when the manifest is absent or lacks ``data_source``.
    """
    manifest = config.get("manifest") if config else None
    return load_manifest_for_dataset(dataset_path, manifest=manifest)


def described(
    algorithm: ImitationAlgorithm,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Common ``describe()`` payload with status/label from the adapter config."""
    return {
        "name": algorithm.name,
        "description": cfg.get("description", ""),
        "status": cfg.get("status", "UNVERIFIED"),
        "required_dataset_fields": list(algorithm.required_dataset_fields()),
    }


def build_lerobot_train_command(
    cfg: Mapping[str, Any],
    dataset_path: str | Path,
    out_dir: str | Path,
) -> list[str]:
    """Deterministic LeRobot training argv for act/diffusion adapters (flag set UNVERIFIED on CPU).

    LeRobot 0.7.1 ships no ``lerobot-train`` console script, so configs use
    ``executable: python`` plus ``module: lerobot.scripts.lerobot_train``.
    """
    executable = str(cfg.get("executable", "lerobot-train"))
    argv = [executable]
    module = cfg.get("module")
    if module:
        argv.extend(["-m", str(module)])
    argv.extend(
        [
            f"--dataset.root={dataset_path}",
            f"--output_dir={out_dir}",
            f"--dataset.repo_id={cfg.get('dataset_repo_id', 'local/go2_arx5')}",
            f"--policy.type={cfg['policy_type']}",
        ]
    )
    argv.extend(format_flag_args(cfg.get("flags")))
    return argv


# --- registry (no silent default) ------------------------------------------------------------------



def load_lerobot_policy(checkpoint: str | Path) -> Callable[[Any], Any]:
    """Load a LeRobot policy from a ``pretrained_model`` checkpoint directory (lazy imports).

    LeRobot ``0.4.1-3`` (the local clone) has no ``make_policy_from_pretrained``; it provides
    ``PreTrainedConfig.from_pretrained`` + ``get_policy_class(cfg.type).from_pretrained``. Newer
    releases may expose ``make_policy_from_pretrained``; prefer it when present and fall back to
    the config/class API otherwise.
    """
    try:
        from lerobot.policies.factory import make_policy_from_pretrained
    except (ImportError, AttributeError):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class

        cfg = PreTrainedConfig.from_pretrained(checkpoint)
        policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    else:
        policy = make_policy_from_pretrained(checkpoint)
    policy.eval()
    # LeRobot 0.7.1 keeps normalization in the checkpoint's saved pre/post-processor pipelines, not in
    # the policy module; load them and apply around select_action (older checkpoints fall back to raw).
    preprocessor = postprocessor = None
    try:
        from lerobot.processor import (
            load_pretrained_policy_processors,
            policy_output_to_transition,
            transition_to_policy_action,
        )

        preprocessor, postprocessor = load_pretrained_policy_processors(checkpoint)
    except Exception:  # noqa: BLE001 - old checkpoints without saved processors keep raw select_action
        preprocessor = postprocessor = None

    def act(observation: Any) -> Any:
        batch = preprocessor(observation) if preprocessor is not None else observation
        out = policy.select_action(batch)
        if postprocessor is not None:
            out = postprocessor(transition_to_policy_action(policy_output_to_transition(out)))
        return out

    reset = getattr(policy, "reset", None)
    if callable(reset):
        act.reset = reset  # type: ignore[attr-defined]
    return act


def register_algorithm(name: str, factory: str | Callable[[], ImitationAlgorithm]) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("algorithm name must be a non-empty string")
    if name in _REGISTRY:
        raise ValueError(f"algorithm {name!r} is already registered")
    _REGISTRY[name] = factory if isinstance(factory, str) else f"{factory.__module__}:{factory.__qualname__}"


def available_algorithms() -> list[str]:
    return sorted(_REGISTRY)


def get_algorithm(name: str) -> ImitationAlgorithm:
    """Resolve an algorithm explicitly by name; unknown/missing names raise ``ValueError``."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"no algorithm name given; available: {available_algorithms()}")
    if name not in _REGISTRY:
        raise ValueError(f"unknown algorithm {name!r}; available: {available_algorithms()}")
    if name not in _INSTANCES:
        factory = _REGISTRY[name]
        if isinstance(factory, str):
            import importlib

            module_name, _, attr = factory.partition(":")
            cls = getattr(importlib.import_module(module_name), attr)
            _INSTANCES[name] = cls()
        else:
            _INSTANCES[name] = factory()
    return _INSTANCES[name]


def _reset_for_tests() -> None:
    """Restore built-in algorithm registrations and drop cached instances."""
    _REGISTRY.clear()
    _REGISTRY.update(_BUILTINS)
    _INSTANCES.clear()
