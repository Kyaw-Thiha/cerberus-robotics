"""CPU gate for the pad-box asset read-back (Track Q3 review item 3).

Opens the REAL `data/assets/go2_arx5/go2_arx5_padboxes.usd` with usd-core and runs the same `verify()` the box
runs, so "the read-back gate passes for the pad-box asset" is a measured CPU result, not a claim. The negative cases
mutate the observed geometry the way a bad build would (thin box, box shifted off the pad face, hull left active).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "docs/arena_spike/q3"))

pytest.importorskip("pxr")
import q3_readback as R
from pxr import Usd

ASSET = REPO / "data/assets/go2_arx5/go2_arx5_padboxes.usd"
REQUEST = {"asset": str(ASSET), "pad_box": True, "pad_box_min_thickness_m": 0.005}


@pytest.fixture(scope="module")
def observed():
    if not ASSET.is_file():
        pytest.skip(f"{ASSET} not built (run make_pad_box_asset.py)")
    stage = Usd.Stage.Open(str(ASSET))
    assert stage is not None
    return R.observe_stage(stage, requested_asset=str(ASSET))


def test_padbox_asset_passes_the_gate(observed):
    out = R.verify(REQUEST, observed)
    assert out["ok"], out["problems"]
    for link, face in R.PAD_FACE_INNER_Y.items():
        cols = observed["pads"][link]["colliders"]
        boxes = [c for c in cols if c["type"] == "Cube"]
        assert len(boxes) == 1, cols
        box = boxes[0]
        assert box["scale"][1] >= 0.005 - 1e-6
        inner = box["translate"][1] - (box["scale"][1] / 2.0 if face > 0 else -box["scale"][1] / 2.0)
        assert abs(inner - face) <= 1e-6
        assert box["active"] is True


def test_box_dims_and_pose_are_logged_next_to_the_wedge(observed):
    import json

    report = json.loads((REPO / "docs/arena_spike/q3/artifact_padboxes.json").read_text())
    for link in ("link7", "link8"):
        pad = report["pads"][link]
        assert pad["size_m"][1] >= 0.005
        assert pad["inner_face_y"] == pytest.approx(R.PAD_FACE_INNER_Y[link], abs=1e-6)
        assert pad["replaced_hull"]["slice_at_pad_tip_m"]["thickness_m"] == pytest.approx(0.0026)
        assert pad["replaced_hull"]["slice_15mm_back_m"]["thickness_m"] == pytest.approx(0.0191)


def test_a_thin_box_aborts(observed):
    obs = copy.deepcopy(observed)
    for link in ("link7", "link8"):
        for c in obs["pads"][link]["colliders"]:
            if c["type"] == "Cube":
                c["scale"][1] = 0.004
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUEST, obs)
    assert "thickness" in str(err.value)


def test_a_box_off_the_pad_face_aborts(observed):
    obs = copy.deepcopy(observed)
    for link in ("link7", "link8"):
        for c in obs["pads"][link]["colliders"]:
            if c["type"] == "Cube":
                c["translate"][1] += 0.003  # 3 mm inboard
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUEST, obs)
    assert "inner_face_aligned" in str(err.value)


def test_an_active_hull_aborts(observed):
    obs = copy.deepcopy(observed)
    obs["pads"]["link7"]["colliders"].append(
        {"type": "Mesh", "approximation": "convexHull", "active": True, "material": None}
    )
    with pytest.raises(R.ReadbackError) as err:
        R.verify(REQUEST, obs)
    assert "hull_inactive" in str(err.value)


def test_cube_edge_uses_the_z_extent_under_yaw():
    """The pick pose is yaw-only, so a 45 deg yaw inflates the world x/y AABB but not z."""
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    cube = UsdGeom.Cube.Define(stage, "/World/envs/env_0/dex_cube")
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.AddScaleOp().Set(Gf.Vec3f(0.04, 0.04, 0.04))
    xf.AddRotateZOp().Set(45.0)
    obs = R.observe_stage(stage)
    assert obs["cube"]["edge_m"] == pytest.approx(0.04, abs=1e-6)
    assert obs["cube"]["extents_m"][0] > 0.05  # the AABB really was inflated


def test_instanceable_robot_and_cube_colliders_are_seen(tmp_path):
    """The Arena robot/cube are instanceable; Stage A's read-back found 0 colliders until instance proxies were
    traversed (box evidence: evidence/stage_a/Z0p0/readback.json). This pins the fix on a synthetic instance."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    src_path = tmp_path / "src.usda"
    src = Usd.Stage.CreateNew(str(src_path))
    robot = UsdGeom.Xform.Define(src, "/Robot")
    link = UsdGeom.Xform.Define(src, "/Robot/link7")
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    box = UsdGeom.Cube.Define(src, "/Robot/link7/colliders/link7_pad_box")
    box.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(box.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(0.0635, -0.024398, -0.001057))
    xf.AddScaleOp().Set(Gf.Vec3f(0.015, 0.005, 0.018328))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    cube = UsdGeom.Xform.Define(src, "/Cube")
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    cube_geom = UsdGeom.Cube.Define(src, "/Cube/geom")
    cube_geom.CreateSizeAttr(0.04)
    UsdPhysics.CollisionAPI.Apply(cube_geom.GetPrim())
    src.GetRootLayer().Save()

    stage = Usd.Stage.CreateInMemory()
    r = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    r.GetPrim().GetReferences().AddReference(str(src_path), "/Robot")
    r.GetPrim().SetInstanceable(True)
    c = UsdGeom.Xform.Define(stage, "/World/envs/env_0/dex_cube")
    c.GetPrim().GetReferences().AddReference(str(src_path), "/Cube")
    c.GetPrim().SetInstanceable(True)
    obs = R.observe_stage(stage)
    assert [x["type"] for x in obs["pads"]["link7"]["colliders"]] == ["Cube"]
    assert obs["pads"]["link7"]["colliders"][0]["scale"][1] == pytest.approx(0.005, abs=1e-6)
    assert obs["cube"]["colliders"], "cube colliders must be visible through the instance"
    assert obs["cube"]["edge_m"] == pytest.approx(0.04, abs=1e-5)
