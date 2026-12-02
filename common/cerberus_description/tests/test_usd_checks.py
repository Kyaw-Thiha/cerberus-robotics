"""CPU tests for the fused-asset grasp checks (usd-core only; no Isaac, no GPU)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics

from common.cerberus_description import go2_arx5_spec as spec
from common.cerberus_description import usd_checks

REPO_ASSET = Path(
    os.environ.get(
        "CERBERUS_FUSED_USD",
        Path(__file__).resolve().parents[3] / "data" / "assets" / "go2_arx5" / "go2_arx5.usd",
    )
)


def _body(stage, path: str, with_collider: bool, translate=(0.0, 0.0, 0.0)):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim)
    UsdPhysics.MassAPI(prim).CreateMassAttr(0.0648)
    UsdGeom.Xformable(prim).AddTranslateOp().Set(tuple(translate))
    if with_collider:
        cube = UsdGeom.Cube.Define(stage, f"{path}/collider").GetPrim()
        UsdGeom.Cube(cube).CreateSizeAttr(0.02)
        UsdPhysics.CollisionAPI.Apply(cube)
    return prim


def _stage_with_arm(fingers_have_colliders: bool, tcp_x: float = 0.0636):
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/robot").GetPrim()
    stage.SetDefaultPrim(root)
    for name in usd_checks.ARM_BODIES:
        is_finger = name in ("link7", "link8")
        _body(stage, f"/robot/{name}", with_collider=(not is_finger) or fingers_have_colliders)
    # pad positions as separate bodies: putting them under link7/link8 would give those bodies a collider even
    # in the "fingers have none" case, which is the case the test exists for
    _body(stage, "/robot/pad7", with_collider=True, translate=(0.0, 0.044, 0.0))
    _body(stage, "/robot/pad8", with_collider=True, translate=(0.0, -0.044, 0.0))
    _body(stage, "/robot/eef_link", with_collider=False, translate=(tcp_x, 0.0, 0.0))
    return stage


def test_bodies_without_colliders_are_reported_by_name():
    stage = _stage_with_arm(fingers_have_colliders=False)
    bodies = usd_checks.bodies_and_colliders(stage)
    assert bodies["link7"].has_collision is False
    assert bodies["link1"].has_collision is True


def test_verify_flags_finger_without_collider(tmp_path):
    stage = _stage_with_arm(fingers_have_colliders=False)
    path = tmp_path / "arm.usd"
    stage.GetRootLayer().Export(str(path))
    result = usd_checks.verify_grasp_asset(path, pads=("pad7", "pad8"))
    assert result["ok"] is False
    assert any("link7" in f and "no collider" in f for f in result["failures"])
    assert any("link8" in f for f in result["failures"])


def test_tcp_offset_is_measured_in_metres(tmp_path):
    stage = _stage_with_arm(fingers_have_colliders=True, tcp_x=0.0636)
    path = tmp_path / "arm.usd"
    stage.GetRootLayer().Export(str(path))
    result = usd_checks.verify_grasp_asset(path, pads=("pad7", "pad8"))
    grasp = result["grasp"]
    assert grasp["tcp_to_pad_mid_m"] == pytest.approx(0.0636, abs=0.002)
    # 6.4 cm beyond the pad planes is over the 6 cm limit -> a failure, which is the point of the check
    assert any("pad centres" in f for f in result["failures"])


def test_tcp_at_pad_midpoint_passes(tmp_path):
    stage = _stage_with_arm(fingers_have_colliders=True, tcp_x=0.0)
    path = tmp_path / "arm.usd"
    stage.GetRootLayer().Export(str(path))
    result = usd_checks.verify_grasp_asset(path, pads=("pad7", "pad8"))
    assert result["grasp"]["tcp_to_pad_mid_m"] == pytest.approx(0.0, abs=0.002)
    assert result["ok"] is True


@pytest.mark.skipif(not REPO_ASSET.exists(), reason="fused asset not present (gitignored)")
def test_shipped_asset_is_documented_broken():
    """Regression test for the 2026-10-05 asset: the arm has no colliders, so no grasp can ever work.

    If this test starts failing because the asset was re-converted with its meshes, that is good news: update
    it to assert `ok is True` and keep the TCP-offset assertion below.
    """
    result = usd_checks.verify_grasp_asset(REPO_ASSET)
    failing_bodies = {name for name in usd_checks.ARM_BODIES
                      if not result["bodies"].get(name, {}).get("has_collision", True)}
    assert failing_bodies == set(usd_checks.ARM_BODIES)
    assert any("no collider" in f for f in result["failures"])
    # and the independent second defect: the TCP prim sits 6.4 cm ahead of the pad mid-point
    assert result["grasp"]["tcp_to_pad_mid_m"] == pytest.approx(
        abs(spec.TCP_TO_PAD_MID_OFFSET_XYZ_M[0]), abs=spec.TCP_TO_PAD_MID_TOLERANCE_M
    )


def test_tcp_offset_constant_matches_the_measured_asset():
    """The embodiment commands `eef_link + offset`; the offset must equal the measured pad mid-point."""
    assert len(spec.TCP_TO_PAD_MID_OFFSET_XYZ_M) == 3
    dx, dy, dz = spec.TCP_TO_PAD_MID_OFFSET_XYZ_M
    # the pads differ only in Y (the finger axis), so the offset must be along X with no Y component
    assert abs(dy) < 1e-3
    assert dx < 0, "the pads are behind the TCP prim, so the offset is negative in +X"
    # the correction is exactly the defect this fix exists for: the uncorrected TCP was beyond the 6 cm limit
    # (see usd_checks.TCP_TO_PAD_MID_MAX_M), so the offset must be at least that far
    assert abs(dx) > usd_checks.TCP_TO_PAD_MID_MAX_M


def test_finger_limits_are_the_ones_the_gripper_action_assumes():
    assert spec.GRIPPER_OPEN_M == 0.044 and spec.GRIPPER_CLOSED_M == 0.0
    assert spec.GRIPPER_JOINT_NAMES == ("joint7", "joint8")
