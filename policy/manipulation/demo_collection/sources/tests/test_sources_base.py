"""Tests for DemoSource/base HDF5 writer, attrs/manifest writing and source registry."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.datasets.schema import load_manifest
from policy.manipulation.demo_collection.sources import available_sources, get_source
from policy.manipulation.demo_collection.sources.base import (
    DemoSource,
    load_sources_config,
    stamp_episode_data_source,
    task_id_for_skill,
    validate_data_source,
    write_dataset_manifest,
    write_episode_hdf5,
)
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    FakeH5File,
    make_open_h5,
)

ROOT = Path(__file__).resolve().parents[5]


def test_import_is_heavy_free():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import policy.manipulation.demo_collection.sources.base\n"
        "import policy.manipulation.demo_collection.sources.camera_recorder\n"
        "import policy.manipulation.demo_collection.sources\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('torch', 'h5py', 'lerobot', 'isaaclab', 'isaacsim', 'huggingface_hub')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_write_episode_hdf5_writes_attrs_and_data(tmp_path):
    open_h5 = make_open_h5()
    obs = {"joint_pos": np.zeros((4, 3)), "eef_pos": np.ones((4, 3))}
    actions = np.arange(28).reshape(4, 7)
    summary = write_episode_hdf5(
        tmp_path / "ep.hdf5",
        obs,
        actions,
        data_source="scripted",
        success=True,
        predicate_version="pick_place_strict_v1",
        camera_keys=["wrist_cam_rgb"],
        episode_key="demo_0",
        open_h5=open_h5,
    )
    f = open_h5.store[str(tmp_path / "ep.hdf5")]
    episode = f["data"]["demo_0"]
    assert episode.attrs["data_source"] == "scripted"
    assert episode.attrs["success"] is True
    assert episode.attrs["predicate_version"] == "pick_place_strict_v1"
    assert episode.attrs["camera_keys"] == ["wrist_cam_rgb"]
    assert episode["actions"].shape == (4, 7)
    assert episode["obs"]["joint_pos"].shape == (4, 3)
    assert summary["data_source"] == "scripted"
    assert summary["actions_shape"] == [4, 7]
    assert summary["obs_shapes"] == {"joint_pos": [4, 3], "eef_pos": [4, 3]}


@pytest.mark.parametrize("bad", ["", "unknown", None, "synthetic"])
def test_write_episode_hdf5_refuses_unknown_data_source(tmp_path, bad):
    calls = []

    def open_h5(path, mode):
        calls.append(path)
        return FakeH5File(path, mode)

    with pytest.raises(ValueError, match="data_source"):
        write_episode_hdf5(
            tmp_path / "ep.hdf5",
            {"joint_pos": np.zeros((2, 3))},
            np.zeros((2, 7)),
            data_source=bad,
            success=True,
            predicate_version="v1",
            camera_keys=[],
            open_h5=open_h5,
        )
    assert calls == []


def test_write_episode_hdf5_validates_inputs(tmp_path):
    open_h5 = make_open_h5()
    with pytest.raises(ValueError, match="success"):
        write_episode_hdf5(
            tmp_path / "ep.hdf5", {}, np.zeros((2, 7)), "scripted", 1, "v1", [], open_h5=open_h5
        )
    with pytest.raises(ValueError, match="predicate_version"):
        write_episode_hdf5(
            tmp_path / "ep.hdf5", {}, np.zeros((2, 7)), "scripted", True, "", [], open_h5=open_h5
        )
    with pytest.raises(ValueError, match="actions"):
        write_episode_hdf5(
            tmp_path / "ep.hdf5", {}, np.zeros((0, 7)), "scripted", True, "v1", [], open_h5=open_h5
        )


def test_write_episode_hdf5_overwrites_existing_episode(tmp_path):
    open_h5 = make_open_h5()
    path = tmp_path / "ep.hdf5"
    write_episode_hdf5(
        path, {"a": np.zeros((2, 3))}, np.zeros((2, 7)), "mimic", True, "v1", [], open_h5=open_h5
    )
    write_episode_hdf5(
        path, {"b": np.ones((3, 4))}, np.ones((3, 7)), "external", False, "v2", ["cam"], open_h5=open_h5
    )
    episode = open_h5.store[str(path)]["data"]["demo_0"]
    assert episode.attrs["data_source"] == "external"
    assert episode.attrs["success"] is False
    assert "a" not in episode["obs"] and "b" in episode["obs"]
    assert episode["actions"].shape == (3, 7)


def test_stamp_episode_data_source(tmp_path):
    path = tmp_path / "demos.hdf5"
    path.write_bytes(b"")  # ensure Path.exists() is true
    store = {}
    open_h5 = make_open_h5(store)
    root = open_h5(path, "a")
    data = root.create_group("data")
    for key in ("demo_0", "demo_1"):
        data.create_group(key)
    assert stamp_episode_data_source(path, "scripted", "pick_place_strict_v1", open_h5=open_h5) == 2
    for key in ("demo_0", "demo_1"):
        assert data[key].attrs["data_source"] == "scripted"
        assert data[key].attrs["predicate_version"] == "pick_place_strict_v1"


def test_stamp_episode_data_source_missing_file_returns_zero(tmp_path):
    assert stamp_episode_data_source(tmp_path / "missing.hdf5", "mimic", "v1") == 0


def test_stamp_episode_data_source_refuses_unknown(tmp_path):
    with pytest.raises(ValueError, match="data_source"):
        stamp_episode_data_source(tmp_path / "x.hdf5", "bogus", "v1")


def test_write_dataset_manifest_validates_and_includes_data_source(tmp_path):
    path = write_dataset_manifest(
        tmp_path, data_source="scripted", skill="pick_place", task=task_id_for_skill("pick_place"), n_episodes=3
    )
    manifest = load_manifest(path)
    assert manifest.data_source == "scripted"
    assert manifest.skill == "pick_place"
    assert manifest.n_episodes == 3
    assert manifest.success_only is True
    assert manifest.action_dim == load_sources_config()["manifest"]["action_dim"]
    assert manifest.fps == load_sources_config()["manifest"]["fps"]
    with pytest.raises(ValueError, match="data_source"):
        write_dataset_manifest(
            tmp_path, data_source="bogus", skill="pick_place", task="t", n_episodes=1
        )


def test_task_id_for_skill_known_and_unknown():
    assert task_id_for_skill("pick_place") == "Cerberus-Go2Arx5-Stack-Cube-IK-Rel-v0"
    with pytest.raises(ValueError, match="no task id"):
        task_id_for_skill("no_such_skill")


def test_demo_source_rejects_unknown_data_source():
    class BadSource(DemoSource):
        name = "bad"
        data_source = "bogus"

        def collect(self, skill, n, seed, out_dir, **kwargs):
            return {}

    with pytest.raises(ValueError, match="data_source"):
        BadSource()
    assert validate_data_source("mimic") == "mimic"


def test_source_registry_has_all_five_and_no_silent_default():
    assert available_sources() == ["external", "human_teleop", "mimic", "rl_teacher", "scripted"]
    for name in available_sources():
        source = get_source(name)
        assert isinstance(source, DemoSource)
        assert source.name == name
        assert source.data_source == name
    with pytest.raises(ValueError, match="unknown demo source"):
        get_source("unknown")
    with pytest.raises(ValueError):
        get_source("")
