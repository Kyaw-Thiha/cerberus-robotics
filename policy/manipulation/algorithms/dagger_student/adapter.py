"""DAgger student adapter: RSL-RL ``Distillation``/``StudentTeacher`` config builder (config only)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from policy.manipulation.algorithms._lazy import LazyEvalPolicy
from policy.manipulation.algorithms.base import (
    ImitationAlgorithm,
    described,
    format_flag_args,
    load_package_config,
    merge_config,
    require_manifest,
)

_REQUIRED_DISTILLATION_KEYS = (
    "obs_groups",
    "student",
    "teacher",
    "algorithm",
    "legacy_policy",
)


def _load_rsl_rl_policy(checkpoint: str) -> Callable[[Any], Any]:
    import torch  # lazy

    policy = torch.load(checkpoint, map_location="cpu", weights_only=False)

    def act(observation: Any) -> Any:
        return policy(observation)

    return act


def build_distillation_cfg(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the RSL-RL runner config dict (student/teacher/algorithm + legacy StudentTeacher policy)."""
    default = load_package_config(Path(__file__))
    cfg = merge_config(default, config)
    dist = cfg.get("distillation")
    if not isinstance(dist, Mapping):
        raise ValueError("dagger_student config is missing the 'distillation' mapping")
    missing = [key for key in _REQUIRED_DISTILLATION_KEYS if key not in dist]
    if missing:
        raise ValueError(f"dagger_student distillation config is missing key(s): {missing}")
    return {
        "obs_groups": dict(dist["obs_groups"]),
        "student": dict(dist["student"]),
        "teacher": dict(dist["teacher"]),
        "algorithm": dict(dist["algorithm"]),
        "policy": dict(dist["legacy_policy"]),
    }


class DaggerStudentAlgorithm(ImitationAlgorithm):
    name = "dagger_student"

    def __init__(self) -> None:
        super().__init__()
        self._default_cfg = load_package_config(__file__)

    def build_train_command(
        self,
        dataset_path: str | Path,
        out_dir: str | Path,
        config: Mapping[str, Any] | None = None,
    ) -> list[str]:
        require_manifest(dataset_path, config)
        cfg = merge_config(self._default_cfg, config)
        python = str(cfg.get("python", "python"))
        entrypoint = str(cfg["entrypoint"])
        argv = [
            python,
            entrypoint,
            "--task",
            str(cfg["task"]),
            str(cfg.get("dataset_flag", "--dataset")),
            str(dataset_path),
            str(cfg.get("output_flag", "--experiment_name")),
            str(out_dir),
        ]
        argv.extend(format_flag_args(cfg.get("flags")))
        return argv

    def build_eval_policy(self, checkpoint: str | Path) -> Callable[..., Any]:
        return LazyEvalPolicy(checkpoint, _load_rsl_rl_policy)

    def describe(self) -> dict[str, Any]:
        out = described(self, self._default_cfg)
        out["distillation_keys"] = list(_REQUIRED_DISTILLATION_KEYS)
        return out
