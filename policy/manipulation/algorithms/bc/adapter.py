"""BC adapter wrapping Isaac Lab's robomimic ``train.py`` (thin command builder)."""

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


def _load_robomimic_policy(checkpoint: str) -> Callable[[Any], Any]:
    from robomimic.utils.file_utils import policy_from_checkpoint  # lazy

    policy, _ = policy_from_checkpoint(ckpt_path=checkpoint)

    def act(observation: Any) -> Any:
        return policy(observation)

    return act


class BcAlgorithm(ImitationAlgorithm):
    name = "bc"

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
            "--dataset",
            str(dataset_path),
            "--algo",
            str(cfg["algo"]),
            "--log_dir",
            str(out_dir),
            "--name",
            str(cfg.get("name", "bc")),
        ]
        argv.extend(format_flag_args(cfg.get("flags")))
        return argv

    def build_eval_policy(self, checkpoint: str | Path) -> Callable[..., Any]:
        return LazyEvalPolicy(checkpoint, _load_robomimic_policy)

    def describe(self) -> dict[str, Any]:
        return described(self, self._default_cfg)
