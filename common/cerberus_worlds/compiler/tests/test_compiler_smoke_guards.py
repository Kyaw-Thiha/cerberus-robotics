"""CPU tests for the smoke script's two refusals (no Isaac, no GPU).

Both were real faults: a queue smoked a scene whose package belonged to another scene (`--scene` was not even accepted),
and a package whose stages stopped early was driven as if complete. The guards are pure, which is the point - they can be
tested in a second instead of being discovered on a GPU box.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from common.cerberus_worlds.compiler.types import (
    REQUIRED_FILES,
    CompiledScene,
    Manifest,
    SceneRef,
    StageResult,
)

_PATH = Path(__file__).resolve().parents[4] / "scripts" / "host" / "compiler_smoke.py"


def _load_smoke():
    spec = importlib.util.spec_from_file_location("_compiler_smoke_under_test", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


smoke = _load_smoke()


def _package(tmp_path: Path, scene="S1_usd", complete=True) -> CompiledScene:
    root = tmp_path / "pkg"
    root.mkdir()
    m = Manifest(scene=SceneRef(scene, "grscenes", "commercial"), profile_name="p", profile_hash="h",
                 compiler_version="test")
    for name in ("fetch_check", "inspect", "materials", "band_geometry", "proxies", "occupancy", "doors_rooms",
                 "validate", "report"):
        m.record(StageResult(name, "ok"))
    m.save(root / "manifest.json")
    if complete:
        for name in REQUIRED_FILES:
            (root / name).write_bytes(b"x")
        np.savez(root / "occupancy.npz", grid=np.zeros((2, 2), dtype=np.int8), resolution_m=np.asarray(0.05))
        (root / "doors.yaml").write_text(yaml.safe_dump({"doors": []}), encoding="utf-8")
        (root / "rooms.yaml").write_text(yaml.safe_dump({"rooms": []}), encoding="utf-8")
    return CompiledScene.open(root)


def test_scene_flag_is_accepted_and_cross_checked(tmp_path: Path) -> None:
    args = smoke.parse_args(["--package", str(tmp_path), "--out", str(tmp_path / "s.json"),
                             "--scene", "grscenes:S1_usd"])
    assert args.scene == "grscenes:S1_usd"
    package = _package(tmp_path)
    smoke.guard_package(package, "grscenes:S1_usd", str(tmp_path))  # matching scene: no raise


def test_a_mismatched_scene_is_refused(tmp_path: Path) -> None:
    package = _package(tmp_path)
    with pytest.raises(SystemExit, match="does not match"):
        smoke.guard_package(package, "grscenes:OTHER_usd", str(tmp_path))


def test_an_incomplete_package_is_refused_before_launch(tmp_path: Path) -> None:
    package = _package(tmp_path, complete=False)
    with pytest.raises(SystemExit, match="is incomplete"):
        smoke.guard_package(package, None, str(tmp_path))


def test_no_scene_argument_still_checks_completeness(tmp_path: Path) -> None:
    package = _package(tmp_path)
    smoke.guard_package(package, None, str(tmp_path))  # complete and no --scene: allowed
