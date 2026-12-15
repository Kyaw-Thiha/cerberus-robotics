"""Mimic demo source: thin wrapper over existing ``scripts/arena_mimic_go2_arx5.py`` annotate+generate."""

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
    write_dataset_manifest,
)

_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def _load_cfg() -> dict[str, Any]:
    with _CONFIG_PATH.open() as f:
        return yaml.safe_load(f) or {}


class MimicSource(DemoSource):
    name = "mimic"
    data_source = "mimic"

    def __init__(self) -> None:
        super().__init__()
        self._cfg = _load_cfg()

    def build_commands(
        self,
        skill: str,
        n: int,
        seed: int,
        out_dir: str | Path,
        *,
        input_file: str | Path | None = None,
        python: str | None = None,
    ) -> list[list[str]]:
        """Pure argv builder for annotate then generate (existing Arena Mimic script)."""
        supported = self._cfg.get("supported_skills", [])
        if skill not in supported:
            raise ValueError(f"mimic source supports {supported}; got skill {skill!r}")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        out = Path(out_dir)
        annotated = out / f"{skill}_annotated.hdf5"
        generated = out / f"{skill}_mimic.hdf5"
        source_hdf5 = str(input_file if input_file is not None else self._cfg["input_file"])
        py = str(python or self._cfg.get("python", "python"))
        script = str(self._cfg["script"])
        common = ["--seed", str(int(seed)), *format_cli_flags(self._cfg.get("flags"))]
        annotate_cmd = [
            py,
            script,
            "annotate",
            "--input_file",
            source_hdf5,
            "--output_file",
            str(annotated),
            *common,
        ]
        # scripts/arena_mimic_go2_arx5.py rejects seed == generation_num_trials (Lab token-set check).
        gen_seed = int(seed) + 1 if int(seed) == int(n) else int(seed)
        generate_cmd = [
            py,
            script,
            "generate",
            "--input_file",
            str(annotated),
            "--output_file",
            str(generated),
            "--generation_num_trials",
            str(n),
            "--seed",
            str(gen_seed),
            *format_cli_flags(self._cfg.get("flags")),
        ]
        return [annotate_cmd, generate_cmd]

    def collect(
        self,
        skill: str,
        n: int,
        seed: int,
        out_dir: str | Path,
        *,
        input_file: str | Path | None = None,
        runner: Callable[[list[str]], Any] | None = None,
        open_h5: Callable[[Path, str], Any] | None = None,
        python: str | None = None,
    ) -> dict[str, Any]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        commands = self.build_commands(skill, n, seed, out, input_file=input_file, python=python)
        results = [run_argv(cmd, runner=runner) for cmd in commands]
        hdf5_path = out / f"{skill}_mimic.hdf5"
        stamped = stamp_episode_data_source(
            hdf5_path, self.data_source, _predicate_version(), open_h5=open_h5
        )
        manifest_path = write_dataset_manifest(
            out,
            data_source=self.data_source,
            skill=skill,
            task=f"{skill}_mimic",
            n_episodes=n,
        )
        return {
            "name": self.name,
            "data_source": self.data_source,
            "skill": skill,
            "n_episodes": n,
            "commands": commands,
            "results": results,
            "episodes_stamped": stamped,
            "manifest_path": str(manifest_path),
        }


def _predicate_version() -> str:
    from policy.manipulation.demo_collection.sources.base import load_sources_config

    return str(load_sources_config().get("manifest", {}).get("predicate_version", "pick_place_strict_v1"))
