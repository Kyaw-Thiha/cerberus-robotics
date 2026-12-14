"""The contact probe's prim lookup: direct cfg path, and the stage-wide fallback that box 1204088 needed."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics
from q3_contacts import PadCubeContacts


def make_stage():
    stage = Usd.Stage.CreateInMemory()
    robot = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    link = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot/Geometry/link7")
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    box = UsdGeom.Cube.Define(stage, "/World/envs/env_0/Robot/Geometry/link7/colliders/box")
    box.CreateSizeAttr(1.0)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    cube = UsdGeom.Xform.Define(stage, "/World/envs/env_0/dex_cube")
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    cb = UsdGeom.Cube.Define(stage, "/World/envs/env_0/dex_cube/collisions")
    cb.CreateSizeAttr(1.0)
    UsdPhysics.CollisionAPI.Apply(cb.GetPrim())
    return stage


def fake_env(robot_path: str, cube_path: str):
    cfg = lambda p: SimpleNamespace(cfg=SimpleNamespace(prim_path=p))
    return SimpleNamespace(scene={"robot": cfg(robot_path), "dex_cube": cfg(cube_path)})


def test_direct_paths_resolve():
    stage = make_stage()
    env = fake_env("{ENV_REGEX_NS}/Robot", "{ENV_REGEX_NS}/dex_cube")
    pad = PadCubeContacts._find_prim(env, stage, "link7", robot=True)
    cube = PadCubeContacts._find_prim(env, stage, "dex_cube")
    assert str(pad.GetPath()) == "/World/envs/env_0/Robot/Geometry/link7"
    assert str(cube.GetPath()) == "/World/envs/env_0/dex_cube"


def test_stage_scan_fallback_when_cfg_path_is_unresolved():
    """Box 1204088: the probe reported cube=None and pads=[None, None] although both prims existed."""
    stage = make_stage()
    env = fake_env("/does/not/exist", "/also/not/here")
    pad = PadCubeContacts._find_prim(env, stage, "link7", robot=True)
    cube = PadCubeContacts._find_prim(env, stage, "dex_cube")
    assert str(pad.GetPath()) == "/World/envs/env_0/Robot/Geometry/link7"
    assert str(cube.GetPath()) == "/World/envs/env_0/dex_cube"
