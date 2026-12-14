"""``plain_usd`` loads a compiled package: the render layer, the proxies, the grid, the doors and the rooms.

The point of these tests is the seam the whole track exists for: a scene id must resolve to its compiled package without
any caller changing, and a scene with no package must keep loading from the raw dataset exactly as before.
"""

from __future__ import annotations

import yaml

from common.cerberus_worlds.backends.plain_usd_backend import PlainUsdBackend
from common.cerberus_worlds.compiler.pipeline import run_scene
from common.cerberus_worlds.compiler.tests.synth import make_scene_root
from common.cerberus_worlds.compiler.types import Profile, SceneRef


def _compiled_backend(tmp_path, *, scene_id="LOAD00000000000000000000001_usd", compile_it=True):
    root, scene_id = make_scene_root(tmp_path, scene_id=scene_id)
    if compile_it:
        manifest = run_scene(SceneRef(scene_id, "grscenes", "home"), Profile.load(), tier=1, root=root,
                             compiled=tmp_path / "compiled")
        assert manifest.status == "complete", manifest.blocking_failure()
    return PlainUsdBackend(scenes_root=root, compiled_root=tmp_path / "compiled"), scene_id, root


def test_scene_id_resolves_to_its_compiled_package(tmp_path, monkeypatch):
    monkeypatch.delenv("CERBERUS_SCENE_USD_OVERRIDE", raising=False)
    backend, scene_id, _ = _compiled_backend(tmp_path)
    package = backend.compiled_package(f"grscenes:{scene_id}")
    assert package is not None
    assert package.usable

    info = backend.describe_scene(f"grscenes:{scene_id}")
    assert info["variant"] == "compiled"
    assert info["usd_path"] == str(package.render_layer)
    assert info["scan_proxy"] == str(package.lidar_proxy)
    assert info["occupancy_npz"] == str(package.occupancy_npz)
    assert info["compiled_status"] == "complete"


def test_load_scene_returns_the_proxies_grid_doors_rooms_and_a_measured_spawn(tmp_path, monkeypatch):
    monkeypatch.delenv("CERBERUS_SCENE_USD_OVERRIDE", raising=False)
    backend, scene_id, _ = _compiled_backend(tmp_path)
    scene = backend.load_scene(f"grscenes:{scene_id}")
    assert scene["compiled"] is True
    for key in ("usd_path", "scan_proxy", "floor_proxy", "collision_proxy", "occupancy_npz", "doors_yaml",
                "rooms_yaml", "render_layer", "compiled_root"):
        assert scene.get(key), key
    # the spawn is the occupancy's own roomiest free cell, not (0, 0)
    with open(scene["occupancy_npz"].replace("occupancy.npz", "occupancy.meta.yaml"), encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
    spawn = meta["spawn_candidates"][0]
    assert scene["spawn_pose"][:2] == (spawn["x"], spawn["y"])
    # the doors/rooms files the planner reads are the package's own
    with open(scene["doors_yaml"], encoding="utf-8") as fh:
        doors = yaml.safe_load(fh)
    assert doors["count"] >= 1


def test_a_scene_without_a_package_loads_from_the_raw_dataset(tmp_path, monkeypatch):
    monkeypatch.delenv("CERBERUS_SCENE_USD_OVERRIDE", raising=False)
    backend, scene_id, _ = _compiled_backend(tmp_path, compile_it=False)
    assert backend.compiled_package(f"grscenes:{scene_id}") is None
    info = backend.describe_scene(f"grscenes:{scene_id}")
    assert info["variant"] in ("navigation", "raw")
    assert info.get("render_layer") is None
    scene = backend.load_scene(f"grscenes:{scene_id}")
    assert scene["compiled"] is False
    assert scene["usd_path"].endswith(".usd")


def test_use_compiled_false_ignores_an_existing_package(tmp_path, monkeypatch):
    monkeypatch.delenv("CERBERUS_SCENE_USD_OVERRIDE", raising=False)
    backend, scene_id, _ = _compiled_backend(tmp_path)
    backend.use_compiled = False
    info = backend.describe_scene(f"grscenes:{scene_id}")
    assert info["variant"] != "compiled"
    assert backend.load_scene(f"grscenes:{scene_id}")["compiled"] is False


def test_prepare_scene_env_skips_the_mdl_path_for_a_compiled_scene(tmp_path, monkeypatch):
    monkeypatch.delenv("CERBERUS_SCENE_USD_OVERRIDE", raising=False)
    monkeypatch.delenv("MDL_SYSTEM_PATH", raising=False)
    backend, scene_id, _ = _compiled_backend(tmp_path)
    backend.prepare_scene_env(f"grscenes:{scene_id}")
    import os

    assert "MDL_SYSTEM_PATH" not in os.environ
