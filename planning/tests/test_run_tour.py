import json

import numpy as np
import pytest

from scripts.run_tour import main


@pytest.mark.parametrize("planner", ["lattice_hull", "astar_se2_simple"])
def test_run_tour_writes_labelled_outputs_and_swaps_backend_by_flag(tmp_path, planner):
    rc = main(["--planner", planner, "--capabilities", "jeplo", "--scene", "corridor_house", "--goals", "2",
               "--out", str(tmp_path)])
    assert rc == 0
    plan = json.loads((tmp_path / "plan.json").read_text())
    assert plan["label"] == "harness, not simulator" and plan["planner"] == planner and plan["map_source"] == "synthetic"
    assert plan["capabilities_response_source"] in ("measured", "assumed")
    data = np.load(tmp_path / "commands.npz")
    cmd = data["cmd"]
    nz = np.abs(cmd[:, :2])
    assert ((nz == 0) | (nz >= 0.5 - 1e-6)).all()  # no planar command in the JEPLO forbidden gap
    assert str(data["label"]) == "harness, not simulator"
