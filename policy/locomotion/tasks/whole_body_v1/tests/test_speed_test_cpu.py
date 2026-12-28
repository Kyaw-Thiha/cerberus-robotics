"""speed_test.py CPU checks: cells, summaries, dry-run plan and output schema."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[5]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


speed_test = _load("_speed_test_cpu_module", _REPO / "policy/locomotion/eval/speed_test.py")


def test_cells_and_env_count():
    cfg = speed_test.load_config()
    cells = speed_test.speed_cells(cfg, 64)
    keys = [cell["key"] for cell in cells]
    assert keys == [
        "forward_0p1", "backward_0p1", "sideways_0p1",
        "forward_0p2", "backward_0p2", "sideways_0p2",
        "forward_0p3", "backward_0p3", "sideways_0p3",
        "forward_0p5", "backward_0p5", "sideways_0p5",
    ]
    assert len(cells) == 12
    assert speed_test.env_count(cfg, 64) == 13 * 64
    assert cells[0]["dir_xy"] == (1.0, 0.0)
    assert cells[1]["dir_xy"] == (-1.0, 0.0)
    assert cells[2]["dir_xy"] == (0.0, 1.0)


def test_summarize_speed_and_drift():
    vel = np.zeros((10, 4), dtype=np.float64)
    vel[5:, 0] = 0.2
    vel[5:, 1] = 0.3
    vel[5:, 2] = 1.0  # falls at step 7
    vel[5:, 3] = -0.1
    fall = np.array([-1, -1, 7, -1])
    out = speed_test.summarize_speed(vel, fall, settle_step=5)
    assert out["n"] == 4
    assert out["mean"] == pytest.approx(np.mean([0.2, 0.3, 1.0, -0.1]))
    assert out["sd"] == pytest.approx(np.std([0.2, 0.3, 1.0, -0.1]))
    start = np.array([[0.0, 0.0, 0.3], [0.0, 0.0, 0.3]], dtype=np.float64)
    end = np.array([[0.03, 0.04, 0.3], [0.0, 0.0, 0.3]], dtype=np.float64)
    drift = speed_test.summarize_drift(start, end, np.array([-1, 3]))
    assert drift["n"] == 1
    assert drift["mean_m"] == pytest.approx(0.05)
    assert drift["median_m"] == pytest.approx(0.05)
    assert drift["max_m"] == pytest.approx(0.05)


def test_dry_run_plan_schema_and_options(capsys):
    rc = speed_test.main(
        ["--body", "go2_arx5_joint_body_v6", "--robots-per-cell", "8", "--checkpoint", "x.pt", "--dry-run"]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["script"] == "speed_test"
    assert plan["status"] == "DRY_RUN"
    assert plan["body"] == "go2_arx5_joint_body_v6"
    assert plan["checkpoint"] == "x.pt"
    assert plan["robots_per_cell"] == 8
    assert plan["num_envs"] == 13 * 8
    assert set(plan["cells"]) == {"forward_0p1", "forward_0p5", "backward_0p3", "sideways_0p2", "forward_0p2",
                                  "backward_0p1", "sideways_0p1", "forward_0p3", "backward_0p2",
                                  "sideways_0p3", "backward_0p5", "sideways_0p5"}
    for cell in plan["cells"].values():
        assert set(cell) == {"direction", "asked", "mean", "sd", "n", "falls"}
    assert set(plan["standing_drift"]) == {"mean_m", "sd_m", "n", "falls"}
    assert plan["reach"] is not None
    rc = speed_test.main(
        ["--body", "go2_arx5_separate_body_practice_v2", "--robots-per-cell", "4", "--no-reach", "--dry-run"]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["reach"] is None
    assert plan["num_envs"] == 13 * 4
