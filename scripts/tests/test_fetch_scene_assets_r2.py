"""Tests for the per-scene R2 asset fetcher: the key mapping that doubled ``models/``, and the link repair."""

from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "host" / "fetch_scene_assets_r2.py"


def load_module():
    spec = importlib.util.spec_from_file_location("fetch_scene_assets_r2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


fetch = load_module()


def test_category_root_keeps_the_dataset_relative_path():
    assert fetch.relative_key("models/layout/others/column/x/instance.usd", "worlds/grscenes/home") == \
        "models/layout/others/column/x/instance.usd"
    assert fetch.relative_key("Materials/DayMaterial.mdl", "worlds/grscenes/home") == "Materials/DayMaterial.mdl"


def test_models_root_does_not_double_the_component():
    """The session-17 failure: the root already ended in ``models``, the list still began with ``models/``."""
    assert fetch.relative_key("models/layout/others/column/x/instance.usd", "CR2:b/worlds/grscenes/home/models") == \
        "layout/others/column/x/instance.usd"
    assert fetch.relative_key("models/x.usd", "worlds/grscenes/home/models") == "x.usd"


def test_root_component_that_is_only_a_string_prefix_is_not_stripped():
    # ``models_extra`` starts with ``models`` but is not the root's component; it must be left alone.
    assert fetch.relative_key("models_extra/x.usd", "worlds/grscenes/home/models") == "models_extra/x.usd"


def test_materials_root():
    assert fetch.relative_key("Materials/DayMaterial.mdl", "worlds/grscenes/home/Materials") == "DayMaterial.mdl"


def test_absolute_and_trailing_slashes_are_normalised():
    assert fetch.relative_key("/models/a/b.usd/", "/worlds/grscenes/home/") == "models/a/b.usd"


def test_ensure_links_creates_scene_and_per_model_materials_links(tmp_path):
    root = tmp_path / "home"
    (root / "Materials").mkdir(parents=True)
    (root / "Materials" / "DayMaterial.mdl").write_text("x")
    model = root / "models" / "object" / "cup" / "abc"
    model.mkdir(parents=True)
    (model / "instance.usd").write_text("#usda 1.0\n")
    scene = root / "scenes" / "S_usd"
    scene.mkdir(parents=True)
    (scene / "start_result_navigation.usd").write_text("#usda 1.0\n")

    made = fetch.ensure_links(root)
    assert made == 3  # scene models, scene Materials, model Materials
    assert (scene / "models").resolve() == (root / "models").resolve()
    assert (scene / "Materials").resolve() == (root / "Materials").resolve()
    link = model / "Materials"
    assert link.is_symlink() and (link / "DayMaterial.mdl").is_file()
    # idempotent
    assert fetch.ensure_links(root) == 0


def test_fetch_pass_uses_the_source_root_and_the_key_list(tmp_path):
    """The list holds keys relative to the source root; the two are passed separately (the fix)."""
    log = tmp_path / "argv.txt"
    fake = tmp_path / "fake_rclone"
    fake.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {log}\n')
    fake.chmod(0o755)
    dest = tmp_path / "dest"
    listfile = tmp_path / "keys.txt"
    fetch.fetch_pass(["models/a/instance.usd"], source_root="CR2:b/worlds/grscenes/home",
                     dest=dest, listfile=listfile, rclone=str(fake))
    argv = log.read_text().splitlines()
    assert argv[0] == "copy"
    assert "--files-from-raw" in argv
    assert argv[argv.index("--files-from-raw") + 1] == str(listfile)
    assert "CR2:b/worlds/grscenes/home" in argv
    # the key must not be pasted onto the root anywhere
    assert not any("home/models/a" in a for a in argv)
    assert listfile.read_text().splitlines() == ["models/a/instance.usd"]


def test_count_instance_usd(tmp_path):
    assert fetch.count_instance_usd(tmp_path / "none") == 0
    for rel in ("models/object/cup/a/instance.usd", "models/layout/door/b/instance.usd"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True)
        p.write_text("x")
    assert fetch.count_instance_usd(tmp_path / "models") == 2


def test_move_into_place_undoes_the_archive_wrapper(tmp_path):
    """A fetched model must end at <dest>/models/..., not <dest>/commercial_scenes/models/... (the store's 906)."""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location("grscenes_list", HERE.parent / "host" / "grscenes_list_and_extract.py")
    gl = _ilu.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gl)

    dest = tmp_path / "commercial"
    wrapped = dest / "commercial_scenes" / "models" / "object" / "cup" / "abc"
    wrapped.mkdir(parents=True)
    (wrapped / "instance.usd").write_text("x")
    (dest / "commercial_scenes" / "Materials").mkdir(parents=True)
    (dest / "commercial_scenes" / "Materials" / "DayMaterial.mdl").write_text("x")
    # an existing model at the correct place must not be overwritten
    existing = dest / "models" / "object" / "cup" / "abc" / "instance.usd"
    existing.parent.mkdir(parents=True)
    existing.write_text("original")

    moved = gl.move_into_place(dest)
    assert moved == 1  # the Materials file; the model already existed at the destination
    assert existing.read_text() == "original"
    assert (dest / "Materials" / "DayMaterial.mdl").is_file()
    # a duplicate left under the wrapper is kept, not deleted: the move only fills gaps
