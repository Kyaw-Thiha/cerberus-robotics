"""Source adapters: how to find, check and preprocess one dataset's scene.

A source adapter answers exactly three questions and nothing else:

1. **where is the scene** (``resolve``) -- folder, the USD the loader should read, the material/MDL root;
2. **what has to be present for it to be real** (``required_trees``) -- the "assets missing" verdict comes from here,
   measured in the ``fetch_check`` stage;
3. **what preprocessing does the dataset need** (``preprocess``) -- in place, idempotent, reported.

Adding a source is therefore a new file in ``sources/`` implementing :class:`SourceAdapter` and one line in
:func:`get_source`. No stage changes. See ``docs/scene_compiler.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.cerberus_worlds.compiler.types import SceneRef


@dataclass
class SourceResolution:
    """What an adapter found on disk for one scene."""

    scene: SceneRef
    folder: Path
    present: bool
    usd_path: Path | None = None            # the layer the loader reads (navigation variant for GRScenes)
    interaction_usd: Path | None = None     # the layer door prims live in, when the dataset has one
    mdl_path: Path | None = None            # MDL_SYSTEM_PATH root
    units_hint: str = ""
    notes: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene": self.scene.to_dict(),
            "folder": str(self.folder),
            "present": self.present,
            "usd_path": str(self.usd_path) if self.usd_path else None,
            "interaction_usd": str(self.interaction_usd) if self.interaction_usd else None,
            "mdl_path": str(self.mdl_path) if self.mdl_path else None,
            "units_hint": self.units_hint,
            "notes": list(self.notes),
            "missing": list(self.missing),
        }


class SourceAdapter:
    """Base class. Subclasses fill in the three questions above."""

    name = ""

    def resolve(self, scene: SceneRef, *, root: Path | None = None) -> SourceResolution:
        raise NotImplementedError

    def required_trees(self, scene: SceneRef, *, root: Path | None = None) -> dict[str, Path]:
        """Directories that must be non-empty for the scene's references to resolve (checked, never created)."""
        return {}

    def preprocess(self, scene: SceneRef, *, root: Path | None = None, force: bool = False) -> dict[str, Any]:
        """Dataset-specific preprocessing, in place. Returns what it did (empty dict = nothing needed)."""
        return {}

    def discover(self, *, root: Path | None = None) -> list[SceneRef]:
        """Every scene of this source the dataset root knows about (present or not)."""
        raise NotImplementedError


def get_source(name: str) -> SourceAdapter:
    """Adapter by dataset name (``grscenes``, ``lightwheel_arena``). Raises with the available names."""
    if name == "grscenes":
        from common.cerberus_worlds.compiler.sources.grscenes import GrScenesSource

        return GrScenesSource()
    if name == "lightwheel_arena":
        from common.cerberus_worlds.compiler.sources.lightwheel_arena import (
            LightwheelArenaSource,
        )

        return LightwheelArenaSource()
    available: list[str] = []
    try:
        from common.cerberus_worlds.compiler.sources.grscenes import GrScenesSource

        available.append(GrScenesSource.name)
    except ImportError:  # pragma: no cover - cannot happen in a complete install
        pass
    try:
        from common.cerberus_worlds.compiler.sources.lightwheel_arena import (
            LightwheelArenaSource,
        )

        available.append(LightwheelArenaSource.name)
    except ImportError:  # pragma: no cover
        pass
    raise ValueError(f"unknown scene source {name!r} (available: {', '.join(sorted(available))})")
