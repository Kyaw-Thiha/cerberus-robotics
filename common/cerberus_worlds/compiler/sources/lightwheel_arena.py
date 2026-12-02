"""Lightwheel / RoboCasa / LIBERO kitchens — DOCUMENTED STUB, on purpose.

These scenes are loaded through ``arena_backend`` (Isaac Lab Arena's ``Scene`` abstraction), not through a plain USD
file, so they never needed the derivation this compiler exists for: Arena's own builder gives the env a simulation-ready
stage, and the Lightwheel kitchens are single-room manipulation scenes with a pre-authored collider set.

What a real adapter would have to do, in the three adapter questions:

``resolve``
    Resolve ``lightwheel:<layout>/<style>`` through ``common/cerberus_worlds/arena_assets`` to the Arena scene id and
    report the SDK-downloaded asset root (the SDK fetches per-layout assets on first use: 57-112 MB measured), plus
    ``present`` from whether those assets are already in the Arena cache.
``required_trees``
    The Arena asset cache directory for that layout (``arena_backend`` downloads it on first ``make_registered``).
``preprocess``
    ``ArenaEnvBuilder`` builds the stage inside Isaac; there is no offline preprocess. A compiler run for these scenes
    would therefore be Tier 2 only.

Until that is written, ``get_source("lightwheel_arena")`` returns this class and every method raises with the reason
instead of half-working: a scene compiled from the wrong loader is worse than a scene that says it was not compiled.
``docs/worlds.md`` records that this stays shelved.
"""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

from common.cerberus_worlds.compiler.sources import SourceAdapter, SourceResolution
from common.cerberus_worlds.compiler.types import SceneRef

REASON = ("Lightwheel scenes load through arena_backend (Isaac Lab Arena), not a plain USD file: they need no compiled "
          "package. Use `WORLD_BACKEND=arena` with `grscenes`-style scene ids from arena_backend.list_scenes().")


class LightwheelArenaSource(SourceAdapter):
    name = "lightwheel_arena"

    def resolve(self, scene: SceneRef, *, root: Path | None = None) -> SourceResolution:
        self._refuse()

    def required_trees(self, scene: SceneRef, *, root: Path | None = None) -> dict[str, Path]:
        self._refuse()

    def preprocess(self, scene: SceneRef, *, root: Path | None = None, force: bool = False) -> dict:
        self._refuse()

    def discover(self, *, root: Path | None = None) -> list[SceneRef]:
        self._refuse()

    @staticmethod
    def _refuse() -> NoReturn:
        raise NotImplementedError(f"lightwheel_arena source adapter is a stub: {REASON}")
