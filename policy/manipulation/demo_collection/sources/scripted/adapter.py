"""Scripted demo source: thin wrapper around ``scripts/record_scripted_demos_go2_arx5.py``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from policy.manipulation.demo_collection.sources.base import (
    DemoSource,
    format_cli_flags,
    run_argv,
    stamp_episode_data_source,
    task_id_for_skill,
    write_dataset_manifest,
)

_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def _load_cfg() -> dict[str, Any]:
    with _CONFIG_PATH.open() as f:
        return yaml.safe_load(f) or {}


class ScriptedSource(DemoSource):
    name = "scripted"
    data_source = "scripted"

    def __init__(self) -> None:
        super().__init__()
        self._cfg = _load_cfg()

    def build_command(
        self,
        skill: str,
        n: int,
        seed: int,
        out_dir: str | Path,
        *,
        python: str | None = None,
    ) -> list[str]:
        """Pure argv builder for the existing scripted recorder (defaults from its own parser)."""
        supported = self._cfg.get("supported_skills", [])
        if skill not in supported:
            raise ValueError(
                f"scripted source supports {supported}; got skill {skill!r}"
            )
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        out = Path(out_dir)
        hdf5_path = out / f"{skill}_scripted.hdf5"
        report_path = out / f"{skill}_scripted_report.json"
        argv = [
            str(python or self._cfg.get("python", "python")),
            str(self._cfg["script"]),
            "--task",
            task_id_for_skill(skill),
            "--num_demos",
            str(n),
            "--seed",
            str(int(seed)),
            "--output",
            str(hdf5_path),
            "--report",
            str(report_path),
        ]
        argv.extend(format_cli_flags(self._cfg.get("flags")))
        return argv

    def collect(
        self,
        skill: str,
        n: int,
        seed: int,
        out_dir: str | Path,
        *,
        runner: Callable[[list[str]], Any] | None = None,
        open_h5: Callable[[Path, str], Any] | None = None,
        python: str | None = None,
    ) -> dict[str, Any]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        argv = self.build_command(skill, n, seed, out, python=python)
        result = run_argv(argv, runner=runner)
        hdf5_path = out / f"{skill}_scripted.hdf5"
        predicate_version = None
        stamped = stamp_episode_data_source(
            hdf5_path,
            self.data_source,
            predicate_version or _default_predicate_version(),
            open_h5=open_h5,
        )
        manifest_path = write_dataset_manifest(
            out,
            data_source=self.data_source,
            skill=skill,
            task=task_id_for_skill(skill),
            n_episodes=n,
        )
        return {
            "name": self.name,
            "data_source": self.data_source,
            "skill": skill,
            "n_episodes": n,
            "argv": argv,
            "result": result,
            "episodes_stamped": stamped,
            "manifest_path": str(manifest_path),
        }


def _default_predicate_version() -> str:
    from policy.manipulation.demo_collection.sources.base import load_sources_config

    return str(load_sources_config().get("manifest", {}).get("predicate_version", "pick_place_strict_v1"))
