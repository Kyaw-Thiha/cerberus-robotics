"""RL teacher demo source adapter slot (NOT RUN; no teacher rollout recorder exists yet)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from policy.manipulation.demo_collection.sources.base import (
    DemoSource,
    run_argv,
    stamp_episode_data_source,
    write_dataset_manifest,
)

_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def _load_cfg() -> dict[str, Any]:
    with _CONFIG_PATH.open() as f:
        return yaml.safe_load(f) or {}


class RlTeacherSource(DemoSource):
    name = "rl_teacher"
    data_source = "rl_teacher"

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
        checkpoint: str | Path,
        python: str | None = None,
    ) -> list[str]:
        """Pure argv builder for a teacher rollout recorder (entrypoint is a configured placeholder)."""
        supported = self._cfg.get("supported_skills", [])
        if skill not in supported:
            raise ValueError(f"rl_teacher source supports {supported}; got skill {skill!r}")
        if not str(checkpoint).strip():
            raise ValueError("rl_teacher requires a teacher checkpoint path")
        out = Path(out_dir)
        return [
            str(python or self._cfg.get("python", "python")),
            str(self._cfg["entrypoint"]),
            "--checkpoint",
            str(checkpoint),
            "--skill",
            str(skill),
            "--num_demos",
            str(int(n)),
            "--seed",
            str(int(seed)),
            "--output",
            str(out / f"{skill}_rl_teacher.hdf5"),
        ]

    def collect(
        self,
        skill: str,
        n: int,
        seed: int,
        out_dir: str | Path,
        *,
        checkpoint: str | Path | None = None,
        runner: Callable[[list[str]], Any] | None = None,
        open_h5: Callable[[Path, str], Any] | None = None,
        python: str | None = None,
    ) -> dict[str, Any]:
        if checkpoint is None:
            raise ValueError(
                "rl_teacher slot: pass checkpoint=... (no trained teacher exists yet; status NOT RUN)"
            )
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        argv = self.build_command(skill, n, seed, out, checkpoint=checkpoint, python=python)
        result = run_argv(argv, runner=runner)
        hdf5_path = out / f"{skill}_rl_teacher.hdf5"
        stamped = stamp_episode_data_source(
            hdf5_path, self.data_source, _predicate_version(), open_h5=open_h5
        )
        manifest_path = write_dataset_manifest(
            out,
            data_source=self.data_source,
            skill=skill,
            task=f"{skill}_rl_teacher",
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


def _predicate_version() -> str:
    from policy.manipulation.demo_collection.sources.base import load_sources_config

    return str(load_sources_config().get("manifest", {}).get("predicate_version", "pick_place_strict_v1"))
