"""Read-back tests: an override that silently did not apply must abort the run (Track Q3)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q3_readback as R


def observed(*, pad_friction=2.0, combine="max", asset="go2_arx5_padboxes.usd",
             stiffness=3000.0, contact=0.01):
    mat = {"static_friction": pad_friction, "dynamic_friction": pad_friction, "combine": combine}
    return {
        "robot": {"usd_path": f"/workspace/cerberus/data/assets/go2_arx5/{asset}",
                  "layer": "/x/world.usda"},
        "pads": {
            "link7": {"colliders": [{"path": "/World/envs/env_0/Robot/.../link7/colliders/c",
                                     "approximation": "convexHull", "contact_offset": contact,
                                     "rest_offset": 0.0, "material": dict(mat)}]},
            "link8": {"colliders": [{"path": "/World/envs/env_0/Robot/.../link8/colliders/c",
                                     "approximation": "convexHull", "contact_offset": contact,
                                     "rest_offset": 0.0, "material": dict(mat)}]},
        },
        "cube": {"colliders": [{"material": {"static_friction": 2.0, "dynamic_friction": 2.0,
                                             "combine": "max"}}]},
        "drives": {"arx5_gripper": {"stiffness": [stiffness, stiffness], "damping": [300.0, 300.0],
                                    "effort": [150.0, 150.0]}},
        "sim": {"dt": 0.01, "decimation": 5,
                "solver": {"solver_position_iteration_count": 64, "solver_velocity_iteration_count": 16}},
    }


REQUESTED = {"asset": "/workspace/cerberus/data/assets/go2_arx5/go2_arx5_padboxes.usd",
             "pad_friction": 2.0, "cube_friction": 2.0, "combine": "max",
             "contact_offset": 0.01, "drive_stiffness": 3000.0, "drive_damping": 300.0,
             "drive_effort": 150.0, "dt": 0.01, "decimation": 5, "solver": True}


def test_matching_observations_pass():
    out = R.verify(REQUESTED, observed())
    assert out["ok"] and not out["problems"]


def test_dropped_pad_friction_aborts():
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUESTED, observed(pad_friction=5.0))  # the Q2 default survived: override never applied
    assert "pad_friction" in str(err.value)


def test_dropped_asset_aborts():
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUESTED, observed(asset="go2_arx5.usd"))
    assert "asset" in str(err.value)


def test_dropped_combine_aborts():
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUESTED, observed(combine=None))
    assert "combine" in str(err.value)


def test_dropped_drive_aborts():
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUESTED, observed(stiffness=1000.0))
    assert "drive_stiffness" in str(err.value)


def test_dropped_contact_offset_aborts():
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUESTED, observed(contact=0.02))
    assert "contact_offset" in str(err.value)


def test_missing_material_is_a_mismatch_not_a_pass():
    obs = observed()
    obs["pads"]["link7"]["colliders"][0]["material"] = None
    with pytest.raises(R.ReadbackError):
        R.verify(REQUESTED, obs)


def test_verify_does_not_mutate_inputs():
    req = copy.deepcopy(REQUESTED)
    obs = observed()
    before = copy.deepcopy(obs)
    R.verify(req, obs)
    assert req == REQUESTED and obs == before
