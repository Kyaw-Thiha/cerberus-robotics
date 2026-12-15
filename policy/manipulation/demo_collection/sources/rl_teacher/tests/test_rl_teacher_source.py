"""Contract tests for the RL teacher demo source slot."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from policy.manipulation.datasets.schema import load_manifest
from policy.manipulation.demo_collection.sources.rl_teacher import RlTeacherSource
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_rl_teacher_config_is_not_run_slot():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["status"] == "NOT RUN"
    assert cfg["entrypoint"].startswith("TODO_")


def test_rl_teacher_build_command_deterministic(tmp_path):
    source = RlTeacherSource()
    cmd1 = source.build_command("pick_place", 2, 3, tmp_path, checkpoint="ckpt.pt")
    cmd2 = source.build_command("pick_place", 2, 3, tmp_path, checkpoint="ckpt.pt")
    assert cmd1 == cmd2
    joined = " ".join(cmd1)
    assert "--checkpoint ckpt.pt" in joined
    assert "--num_demos 2" in joined
    assert "--seed 3" in joined
    assert str(tmp_path / "pick_place_rl_teacher.hdf5") in joined
    with pytest.raises(ValueError, match="checkpoint"):
        source.build_command("pick_place", 2, 3, tmp_path, checkpoint="")
    cmd_art = source.build_command("articulated_open", 2, 3, tmp_path, checkpoint="ckpt.pt")
    assert "articulated_open_rl_teacher.hdf5" in " ".join(cmd_art)
    with pytest.raises(ValueError, match="supports"):
        source.build_command("push_block", 2, 3, tmp_path, checkpoint="ckpt.pt")


def test_rl_teacher_collect_requires_checkpoint(tmp_path):
    source = RlTeacherSource()
    with pytest.raises(ValueError, match="checkpoint"):
        source.collect("pick_place", 1, 1, tmp_path)
    assert not (tmp_path / "manifest.yaml").exists()


def test_rl_teacher_collect_with_injected_runner(tmp_path):
    source = RlTeacherSource()
    open_h5 = make_open_h5()
    hdf5_path = tmp_path / "pick_place_rl_teacher.hdf5"
    hdf5_path.write_bytes(b"")
    open_h5(hdf5_path, "a").create_group("data").create_group("demo_0")
    seen = []

    def fake_runner(argv):
        seen.append(argv)
        return "ok"

    summary = source.collect(
        "pick_place", 2, 4, tmp_path, checkpoint="ckpt.pt", runner=fake_runner, open_h5=open_h5
    )
    assert seen == [source.build_command("pick_place", 2, 4, tmp_path, checkpoint="ckpt.pt")]
    assert summary["episodes_stamped"] == 1
    assert open_h5.store[str(hdf5_path)]["data"]["demo_0"].attrs["data_source"] == "rl_teacher"
    manifest = load_manifest(Path(summary["manifest_path"]))
    assert manifest.data_source == "rl_teacher"
