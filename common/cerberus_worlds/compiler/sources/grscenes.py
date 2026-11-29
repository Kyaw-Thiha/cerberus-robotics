"""GRScenes-100 source adapter.

The dataset ships one folder per scene (``<root>/grscenes/<category>/scenes/<id>_usd``) holding
``start_result_navigation.usd`` (what we drive in), ``start_result_interaction.usd`` (the layer that carries the door
prims and the articulated furniture) and ``metadata.json``, with ``Materials/`` and ``models/`` symlinks up two levels
into two shared trees. GRScenes is centimetre-authored and Z-up; ``scene_geometry.metric_scene_usd`` writes the
metre-scale wrapper.

Preprocessing: GRScenes' own tool is ``preprocess.py -n`` (navigation) / ``-i`` (interaction). It is pinned to Isaac
Sim 4.2 and we do not run it (see ``docs/scene_compiler.md`` §"The Sim 4.2 question"): everything it does that we need
(metre scale, the MDL material root, the USD closure) is done by this compiler's own stages against the same USD files,
and every scene loads on Sim 6.2 in the merged stack. So ``preprocess`` reports "nothing to do" instead of silently
depending on a 4.2-only tool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.cerberus_worlds.compiler.sources import SourceAdapter, SourceResolution
from common.cerberus_worlds.compiler.types import SceneRef

NAV_USD = "start_result_navigation.usd"
INTERACTION_USD = "start_result_interaction.usd"
METADATA_JSON = "metadata.json"
CATEGORIES = ("home", "commercial")


class GrScenesSource(SourceAdapter):
    """The GRScenes-100 layout: the resolver the world backend already uses, wrapped with the compiler's questions."""

    name = "grscenes"

    def resolve(self, scene: SceneRef, *, root: Path | None = None) -> SourceResolution:
        folder = scene.folder(root)
        present = folder.is_dir()
        usd = folder / NAV_USD
        if not usd.is_file():
            raw = folder / "start_result_raw.usd"
            usd = raw if raw.is_file() else usd
        interaction = folder / INTERACTION_USD
        missing = [p.name for p in (usd, folder / METADATA_JSON) if not p.is_file()]
        notes: list[str] = []
        if usd.is_file() and usd.name != NAV_USD:
            notes.append(f"navigation layer absent; falling back to {usd.name}")
        return SourceResolution(
            scene=scene,
            folder=folder,
            present=present and usd.is_file(),
            usd_path=usd if usd.is_file() else None,
            interaction_usd=interaction if interaction.is_file() else None,
            mdl_path=self._materials_dir(folder),
            units_hint="centimetres (GRScenes stages are not authored in metres; metric wrapper required)",
            notes=notes,
            missing=missing,
        )

    def _materials_dir(self, folder: Path) -> Path | None:
        """The shared ``Materials`` tree this scene's ``Materials`` symlink points into."""
        for candidate in (folder, *list(folder.parents)[:3]):
            materials = candidate / "Materials"
            if materials.is_dir():
                return materials
        return None

    def required_trees(self, scene: SceneRef, *, root: Path | None = None) -> dict[str, Path]:
        """The shared trees the scene's references resolve into (``models``, ``Materials``), beside the scene folder."""
        folder = scene.folder(root)  # <root>/<source>/<category>/scenes/<id>_usd
        base = folder.parent.parent  # <root>/<source>/<category> -- where the shared trees live
        return {"models": base / "models", "materials": base / "Materials"}

    def preprocess(self, scene: SceneRef, *, root: Path | None = None, force: bool = False) -> dict[str, Any]:
        """Nothing to run: see the module docstring (the dataset's 4.2-pinned preprocess is not used)."""
        return {"ran": False, "reason": "GRScenes preprocess.py is pinned to Isaac Sim 4.2 and is not needed for "
                                        "metre-scale/metre-wrapper/metadata; the compiler stages do that work"}

    def discover(self, *, root: Path | None = None) -> list[SceneRef]:
        """Every scene folder present under either category (sorted). Absent categories contribute nothing."""
        from common.cerberus_worlds.compiler.types import scenes_root

        base = Path(root) if root is not None else scenes_root()
        found: list[SceneRef] = []
        for category in CATEGORIES:
            scenes_dir = base / self.name / category / "scenes"
            if not scenes_dir.is_dir():
                continue
            for folder in sorted(scenes_dir.iterdir()):
                if folder.is_dir() and (folder / NAV_USD).is_file():
                    found.append(SceneRef(scene_id=folder.name, source=self.name, category=category))
        return found
