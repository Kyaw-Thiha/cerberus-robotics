"""CPU tests for the JEPLO push-recovery helpers (task lookup, grid/schema, command sampling)."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS = Path(__file__).resolve().parent
_EVAL = _TESTS.parent
_REPO = _EVAL.parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


jp = _load("_push_recovery_jeplo_for_test", _EVAL / "push_recovery_jeplo.py")
core = _load("_arm_eval_core_for_prj_test", _EVAL / "arm_eval_core.py")


def test_registered_ids_match_env_register_single_source():
    src = (_REPO / "policy/locomotion/plugins/jeplo_lab3/env/register.py").read_text(encoding="utf-8")
    ids = jp.registered_jeplo_task_ids()
    assert len(ids) == 6
    for task_id in ids:
        assert task_id in src
    assert "Isaac-Go2-Arx5-JeploLab3-Play-v1" in ids
    assert "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2" in ids
    # evidence: the other (policy.locomotion auto-registered) registry uses a different task family
    assert "Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2" not in ids


def test_task_lookup_resolves_play_aliases_and_rejects_unknown():
    assert jp.is_jeplo_task_id("Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2")
    assert jp.is_jeplo_task_id("Isaac-Go2-Arx5-JeploLab3-Play")
    assert not jp.is_jeplo_task_id("Isaac-Velocity-Flat-Unitree-Go2-Cerberus-Play-v0")
    assert not jp.is_jeplo_task_id(None)
    assert jp.resolve_jeplo_task_id("Isaac-Go2-Arx5-JeploLab3-Play-v1") == "Isaac-Go2-Arx5-JeploLab3-Play-v1"
    # short Play (missing -v1) alias -> registered id (the NameNotFound lookup failure)
    assert jp.resolve_jeplo_task_id("Isaac-Go2-Arx5-JeploLab3-Play") == "Isaac-Go2-Arx5-JeploLab3-Play-v1"
    assert (
        jp.resolve_jeplo_task_id("Isaac-Go2-Arx5-JeploLab3-ArmAware-Play")
        == "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2"
    )
    assert (
        jp.resolve_jeplo_task_id("Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2-JointTargets")
        == "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2-JointTargets"
    )
    with pytest.raises(ValueError, match="unknown JEPLO task id"):
        jp.resolve_jeplo_task_id("Isaac-Go2-Arx5-JeploLab3-Play-v9")
    with pytest.raises(ValueError, match="not a JEPLO"):
        jp.resolve_jeplo_task_id("Isaac-Velocity-Flat-Unitree-Go2-Cerberus-Play-v0")


def test_task_spec_layout_and_interface():
    v1 = jp.jeplo_task_spec("Isaac-Go2-Arx5-JeploLab3-Play-v1")
    assert v1["layout_mode"] == "v1" and v1["arm_aware"] is False and v1["arm_interface"] == "ee_ik"
    v2 = jp.jeplo_task_spec("Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2")
    assert v2["layout_mode"] == "v2" and v2["arm_aware"] is True and v2["arm_interface"] == "ee_ik"
    jt = jp.jeplo_task_spec("Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2-JointTargets")
    assert jt["arm_interface"] == "joint_targets" and jt["layout_mode"] == "v2"


def test_grid_summary_schema_round_trips_to_baseline_curve_keys(tmp_path):
    cells = jp.build_grid("0,40,80,120,160,200", [0, 4, 8], 2)
    assert len(cells) == 18  # 6 magnitudes x 3 terrain levels
    assert cells[0] == (0.0, 0)
    assert cells[-1] == (200.0, 8)
    recovered = [1 if i % 3 else 0 for i in range(len(cells) * 2)]
    rows = jp.summarize_cells(cells, 2, recovered)
    assert len(rows) == 18
    assert set(rows[0]) == {"magnitude_n", "terrain_level", "trials", "successes", "success_rate"}
    assert rows[0]["magnitude_n"] == 0.0 and rows[0]["terrain_level"] == 0
    csv_path = tmp_path / "curve.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["magnitude_n", "terrain_level", "trials", "successes", "success_rate"]
        )
        w.writeheader()
        w.writerows(rows)
    curve = core.load_push_recovery_curve_csv(csv_path)
    assert len(curve) == 18
    assert "0.0N@level0" in curve and "200.0N@level8" in curve
    # flat sweep keeps the existing loader key schema
    flat_rows = jp.summarize_cells(jp.build_grid("0,40", None, 1), 1, [1, 0])
    assert flat_rows[0]["terrain_level"] == "flat"
    with pytest.raises(ValueError):
        jp.build_grid("0", [0], 0)
    with pytest.raises(ValueError):
        jp.summarize_cells(cells, 2, [1])


def test_sample_commands_uniform_with_floor_and_determinism():
    cmds = jp.sample_push_recovery_commands(2000, seed=7, min_speed=0.5)
    assert cmds.shape == (2000, 3)
    np.testing.assert_array_equal(cmds, jp.sample_push_recovery_commands(2000, seed=7, min_speed=0.5))
    assert not np.array_equal(cmds, jp.sample_push_recovery_commands(2000, seed=8, min_speed=0.5))
    speed = np.linalg.norm(cmds[:, :2], axis=1)
    assert np.all(speed >= 0.5 - 1e-12)
    assert np.all(np.abs(cmds) <= 1.0 + 1e-12)
    # floor=0 keeps zero/standing commands possible
    raw = jp.sample_push_recovery_commands(2000, seed=7, min_speed=0.0, standing_fraction=0.02)
    assert np.any(np.all(raw == 0.0, axis=1))


def test_box_patch_push_recovery_eval_cameras_and_layout_field():
    src = (_EVAL / "push_recovery_eval.py").read_text(encoding="utf-8")
    assert "layout.name" not in src
    assert "args_cli.enable_cameras = False" in src
    assert 'conflict_handler="resolve"' in src
