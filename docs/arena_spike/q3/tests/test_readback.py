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


# --- E-series gates --------------------------------------------------------------------------------------------
def test_arm_drive_scale_pass_and_dropped():
    obs = observed()
    for name, gains in R._arm_baseline().items():
        obs["drives"][name] = {"stiffness": gains["stiffness"] * 3.0,
                               "damping": gains["damping"] * 3.0,
                               "effort": 20.0}
    req = {"arm_drive_scale": 3.0}
    assert R.verify(req, obs)["ok"]
    obs["drives"]["arx5_joint3"]["damping"] = 3.0  # one arm group did not scale
    with pytest.raises(R.ReadbackError) as err:
        R.verify(req, obs)
    assert "arm_drive_scale" in str(err.value)


def test_arm_scale_does_not_accept_a_scaled_gripper():
    obs = observed(stiffness=3000.0)  # gripper at 3x instead of the arm
    for name, gains in R._arm_baseline().items():
        obs["drives"][name] = {"stiffness": gains["stiffness"] * 3.0,
                               "damping": gains["damping"] * 3.0, "effort": 20.0}
    req = {"arm_drive_scale": 3.0, "drive_stiffness": 1000.0}
    with pytest.raises(R.ReadbackError):
        R.verify(req, obs)


def test_cube_mode_none_pass_and_an_enabled_full_size_cube_aborts():
    obs = observed()
    obs["cube"] = {"colliders": [{"collision_enabled": False}], "kinematic": True}
    assert R.verify({"cube_mode": "none"}, obs)["ok"]
    # the second mechanism: collision override missed, but the object was shrunk to 1 mm
    obs["cube"] = {"colliders": [{"collision_enabled": True}], "kinematic": True, "edge_m": 0.001}
    assert R.verify({"cube_mode": "none"}, obs)["ok"]
    obs["cube"] = {"colliders": [{"collision_enabled": True}], "kinematic": True, "edge_m": 0.052}
    with pytest.raises(R.ReadbackError):
        R.verify({"cube_mode": "none"}, obs)


def test_cube_edge_pass_and_wrong_size_aborts():
    obs = observed()
    obs["cube"] = {"colliders": [], "edge_m": 0.0401}
    assert R.verify({"cube_edge_m": 0.04}, obs)["ok"]
    obs["cube"] = {"colliders": [], "edge_m": 0.052}
    with pytest.raises(R.ReadbackError) as err:
        R.verify({"cube_edge_m": 0.04}, obs)
    assert "cube_edge_m" in str(err.value)
