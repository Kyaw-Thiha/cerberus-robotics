"""External demo source adapter slot: copies an external HDF5 and stamps ``data_source='external'``."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from policy.manipulation.demo_collection.sources.base import (
    DemoSource,
    load_sources_config,
    stamp_episode_data_source,
    write_dataset_manifest,
)


class ExternalSource(DemoSource):
    name = "external"
    data_source = "external"

    def collect(
        self,
        skill: str,
        n: int,
        seed: int,
        out_dir: str | Path,
        *,
        source_hdf5: str | Path | None = None,
        open_h5: Callable[[Path, str], Any] | None = None,
    ) -> dict[str, Any]:
        """Import ``source_hdf5`` (required) into ``out_dir`` and write attrs + manifest."""
        if source_hdf5 is None:
            raise ValueError(
                "external source slot: pass source_hdf5=... (external dataset path); status NOT RUN"
            )
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        source = Path(source_hdf5)
        if not source.is_file():
            raise FileNotFoundError(f"external source_hdf5 not found: {source}")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / f"{skill}_external.hdf5"
        if source.resolve() != dest.resolve():
            shutil.copyfile(source, dest)
        stamped = stamp_episode_data_source(
            dest, self.data_source, _predicate_version(), open_h5=open_h5
        )
        manifest_path = write_dataset_manifest(
            out,
            data_source=self.data_source,
            skill=skill,
            task=f"{skill}_external",
            n_episodes=n,
        )
        return {
            "name": self.name,
            "data_source": self.data_source,
            "skill": skill,
            "n_episodes": n,
            "output": str(dest),
            "episodes_stamped": stamped,
            "manifest_path": str(manifest_path),
        }


def _predicate_version() -> str:
    return str(load_sources_config().get("manifest", {}).get("predicate_version", "pick_place_strict_v1"))
