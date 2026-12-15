"""Contract tests for the Mimic demo source wrapper."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from policy.manipulation.datasets.schema import load_manifest
from policy.manipulation.demo_collection.sources.mimic import MimicSource
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_mimic_config_labels_reference_run_not_run():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["status"] == "UNVERIFIED"
    assert cfg["reference_run"] == "NOT RUN"


def test_mimic_build_commands_annotate_then_generate(tmp_path):
    source = MimicSource()
    cmds1 = source.build_commands("pick_place", 4, 2, tmp_path, input_file="seeds.hdf5")
    cmds2 = source.build_commands("pick_place", 4, 2, tmp_path, input_file="seeds.hdf5")
    assert cmds1 == cmds2 and len(cmds1) == 2
    annotate, generate = cmds1
    assert annotate[0] == "python" and annotate[1] == "scripts/arena_mimic_go2_arx5.py"
    assert annotate[2] == "annotate" and "--auto" not in annotate
    assert "--input_file seeds.hdf5" in " ".join(annotate)
    assert str(tmp_path / "pick_place_annotated.hdf5") in " ".join(annotate)
    assert generate[2] == "generate"
    assert str(tmp_path / "pick_place_annotated.hdf5") in " ".join(generate)
    assert str(tmp_path / "pick_place_mimic.hdf5") in " ".join(generate)
    assert "--generation_num_trials 4" in " ".join(generate)
    assert "--headless" in annotate and "--headless" in generate


def test_mimic_generate_seed_differs_when_equal_to_trials(tmp_path):
    source = MimicSource()
    annotate, generate = source.build_commands("pick_place", 4, 4, tmp_path, input_file="seeds.hdf5")
    assert "--seed 4" in " ".join(annotate)
    assert "--seed 5" in " ".join(generate)
    annotate2, generate2 = source.build_commands("pick_place", 4, 1, tmp_path, input_file="seeds.hdf5")
    assert "--seed 1" in " ".join(generate2)


def test_mimic_rejects_unsupported_skill_and_bad_n(tmp_path):
    source = MimicSource()
    with pytest.raises(ValueError, match="supports"):
        source.build_commands("articulated_open", 1, 1, tmp_path)
    with pytest.raises(ValueError, match="positive int"):
        source.build_commands("pick_place", 0, 1, tmp_path)


def test_mimic_collect_runs_both_commands_and_writes_manifest(tmp_path):
    source = MimicSource()
    open_h5 = make_open_h5()
    hdf5_path = tmp_path / "pick_place_mimic.hdf5"
    hdf5_path.write_bytes(b"")
    open_h5(hdf5_path, "a").create_group("data").create_group("demo_0")
    seen = []

    def fake_runner(argv):
        seen.append(argv)
        return "ok"

    summary = source.collect(
        "pick_place", 3, 9, tmp_path, input_file="seeds.hdf5", runner=fake_runner, open_h5=open_h5
    )
    assert seen == source.build_commands("pick_place", 3, 9, tmp_path, input_file="seeds.hdf5")
    assert summary["episodes_stamped"] == 1
    assert open_h5.store[str(hdf5_path)]["data"]["demo_0"].attrs["data_source"] == "mimic"
    manifest = load_manifest(Path(summary["manifest_path"]))
    assert manifest.data_source == "mimic"
    assert manifest.n_episodes == 3
