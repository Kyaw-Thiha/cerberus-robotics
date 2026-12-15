"""Isaac-GR00T N1.6 adapter (thin finetune command builder from Arena 0.4.0 docs; hardware fit NOT RUN)."""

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


def _load_gr00t_policy(checkpoint: str) -> Callable[[Any], Any]:
    # Lazy: GR00T lives in the Isaac-GR00T uv env / policy server, not on the CPU laptop.
    from gr00t.eval.run_gr00t_server import (
        make_policy,  # type: ignore[import-not-found]
    )

    return make_policy(checkpoint)


class GrootAlgorithm(ImitationAlgorithm):
    name = "groot"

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
        runner = list(cfg.get("runner", ["uv", "run", "python"]))
        entrypoint = str(cfg["entrypoint"])
        argv = [
            *[str(token) for token in runner],
            entrypoint,
            f"--dataset-path={dataset_path}",
            f"--output-dir={out_dir}",
        ]
        argv.extend(format_flag_args(cfg.get("flags")))
        return argv

    def build_eval_policy(self, checkpoint: str | Path) -> Callable[..., Any]:
        return LazyEvalPolicy(checkpoint, _load_gr00t_policy)

    def describe(self) -> dict[str, Any]:
        out = described(self, self._default_cfg)
        out["hardware_fit"] = self._default_cfg.get("hardware_fit", "NOT RUN")
        out["pinned_commit"] = self._default_cfg.get("pinned_commit")
        return out
