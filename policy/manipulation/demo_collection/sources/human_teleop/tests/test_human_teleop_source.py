"""Contract tests for the human teleop slot (NOT RUN)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from policy.manipulation.demo_collection.sources.human_teleop import HumanTeleopSource

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_human_teleop_config_is_not_run():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["status"] == "NOT RUN"


def test_human_teleop_collect_is_a_slot(tmp_path):
    source = HumanTeleopSource()
    assert source.describe() == {"name": "human_teleop", "data_source": "human_teleop"}
    with pytest.raises(NotImplementedError, match="NOT RUN"):
        source.collect("pick_place", 1, 1, tmp_path)
    assert not (tmp_path / "manifest.yaml").exists()
