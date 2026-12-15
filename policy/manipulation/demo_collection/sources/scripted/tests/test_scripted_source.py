"""Contract tests for the scripted demo source wrapper."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.datasets.schema import load_manifest
from policy.manipulation.demo_collection.sources.scripted import ScriptedSource
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)

ROOT = Path(__file__).resolve().parents[6]


def test_scripted_build_command_is_deterministic(tmp_path):
    source = ScriptedSource()
    cmd1 = source.build_command("pick_place", 3, 7, tmp_path)
    cmd2 = source.build_command("pick_place", 3, 7, tmp_path)
    assert cmd1 == cmd2
    joined = " ".join(cmd1)
    assert "scripts/record_scripted_demos_go2_arx5.py" in joined
    assert "--task Cerberus-Go2Arx5-Stack-Cube-IK-Rel-v0" in joined
    assert "--num_demos 3" in joined
    assert "--seed 7" in joined
    assert str(tmp_path / "pick_place_scripted.hdf5") in joined
    assert "--headless" in cmd1
    assert cmd1[0] == "python"


def test_scripted_rejects_unsupported_skill_and_bad_n(tmp_path):
    source = ScriptedSource()
    with pytest.raises(ValueError, match="supports"):
        source.build_command("articulated_open", 1, 1, tmp_path)
    with pytest.raises(ValueError, match="positive int"):
        source.build_command("pick_place", 0, 1, tmp_path)


def test_scripted_collect_stamps_attrs_and_writes_manifest(tmp_path):
    source = ScriptedSource()
    open_h5 = make_open_h5()
    hdf5_path = tmp_path / "pick_place_scripted.hdf5"
    hdf5_path.write_bytes(b"")
    root = open_h5(hdf5_path, "a")
    data = root.create_group("data")
    data.create_group("demo_0").create_dataset("actions", data=np.zeros((2, 7)))
    data.create_group("demo_1")

    seen = []

    def fake_runner(argv):
        seen.append(argv)
        return "ran"

    summary = source.collect("pick_place", 2, 5, tmp_path, runner=fake_runner, open_h5=open_h5)
    assert seen == [source.build_command("pick_place", 2, 5, tmp_path)]
    assert summary["data_source"] == "scripted"
    assert summary["n_episodes"] == 2
    assert summary["episodes_stamped"] == 2
    assert root["data"]["demo_0"].attrs["data_source"] == "scripted"
    assert root["data"]["demo_1"].attrs["data_source"] == "scripted"
    manifest = load_manifest(Path(summary["manifest_path"]))
    assert manifest.data_source == "scripted"
    assert manifest.skill == "pick_place"
    assert manifest.n_episodes == 2


def test_scripted_module_import_is_heavy_free():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from policy.manipulation.demo_collection.sources.scripted import ScriptedSource\n"
        "ScriptedSource()\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'h5py', 'isaaclab', 'isaacsim')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
