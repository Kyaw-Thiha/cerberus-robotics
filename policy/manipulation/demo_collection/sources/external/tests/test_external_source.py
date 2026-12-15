"""Contract tests for the external demo source slot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from policy.manipulation.datasets.schema import load_manifest
from policy.manipulation.demo_collection.sources.external import ExternalSource
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_external_config_is_not_run_slot():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["status"] == "NOT RUN"


def test_external_requires_source_hdf5(tmp_path):
    source = ExternalSource()
    with pytest.raises(ValueError, match="source_hdf5"):
        source.collect("pick_place", 1, 1, tmp_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        source.collect("pick_place", 1, 1, tmp_path, source_hdf5=tmp_path / "missing.hdf5")


def test_external_collect_copies_stamps_and_writes_manifest(tmp_path):
    source = ExternalSource()
    src = tmp_path / "external_source.hdf5"
    src.write_bytes(b"fake-hdf5-bytes")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    dest = out_dir / "pick_place_external.hdf5"
    open_h5 = make_open_h5()
    open_h5(dest, "a").create_group("data").create_group("demo_0")
    summary = source.collect(
        "pick_place", 2, 1, out_dir, source_hdf5=src, open_h5=open_h5
    )
    assert dest.is_file() and dest.read_bytes() == b"fake-hdf5-bytes"
    assert summary["episodes_stamped"] == 1
    assert open_h5.store[str(dest)]["data"]["demo_0"].attrs["data_source"] == "external"
    manifest = load_manifest(Path(summary["manifest_path"]))
    assert manifest.data_source == "external"
    assert manifest.n_episodes == 2
    with pytest.raises(ValueError, match="positive int"):
        source.collect("pick_place", 0, 1, out_dir, source_hdf5=src)


def test_external_does_not_break_with_real_episode_shape(tmp_path):
    # episode written with write_episode_hdf5 round-trips through external import
    from policy.manipulation.demo_collection.sources.base import write_episode_hdf5

    src = tmp_path / "ep.hdf5"
    src.write_bytes(b"")
    open_h5 = make_open_h5()
    write_episode_hdf5(
        src, {"joint_pos": np.zeros((2, 3))}, np.zeros((2, 7)), "scripted", True, "v1", [], open_h5=open_h5
    )
    out_dir = tmp_path / "out"
    dest = out_dir / "pick_place_external.hdf5"
    open_h5(dest, "a").create_group("data").create_group("demo_0")
    source = ExternalSource()
    summary = source.collect("pick_place", 1, 1, out_dir, source_hdf5=src, open_h5=open_h5)
    assert summary["episodes_stamped"] == 1
