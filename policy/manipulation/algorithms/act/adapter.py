"""ACT adapter (thin ``lerobot-train`` command builder; flag set UNVERIFIED)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from policy.manipulation.algorithms._lazy import LazyEvalPolicy
from policy.manipulation.algorithms.base import (
    ImitationAlgorithm,
    build_lerobot_train_command,
    described,
    load_package_config,
    merge_config,
    require_manifest,
)


def _load_lerobot_policy(checkpoint: str) -> Callable[[Any], Any]:
    from lerobot.policies.factory import (
        make_policy_from_pretrained,  # lazy: lerobot/torch absent on CPU
    )

    policy = make_policy_from_pretrained(checkpoint)

    def act(observation: Any) -> Any:
        return policy.select_action(observation)

    return act


class ActAlgorithm(ImitationAlgorithm):
    name = "act"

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
        return build_lerobot_train_command(cfg, dataset_path, out_dir)

    def build_eval_policy(self, checkpoint: str | Path) -> Callable[..., Any]:
        return LazyEvalPolicy(checkpoint, _load_lerobot_policy)

    def describe(self) -> dict[str, Any]:
        return described(self, self._default_cfg)
