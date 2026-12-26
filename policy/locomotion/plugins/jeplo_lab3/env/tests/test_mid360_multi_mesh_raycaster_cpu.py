"""CPU tests for the multi-mesh Mid360 ray caster (static checks + target-skip logic)."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_SENSOR_DIR = Path(__file__).resolve().parents[1] / "sensor"
_FILE = _SENSOR_DIR / "mid360_multi_mesh_raycaster.py"


def _load_with_fakes():
    pkg = types.ModuleType("_mm_fake")
    pkg.__path__ = []
    sensor = types.ModuleType("_mm_fake.sensor")
    sensor.__path__ = []
    sys.modules.setdefault("_mm_fake", pkg)
    sys.modules.setdefault("_mm_fake.sensor", sensor)

    utils = types.ModuleType("isaaclab")
    utils_math = types.ModuleType("isaaclab.utils")
    sys.modules.setdefault("isaaclab", utils)
    sys.modules.setdefault("isaaclab.utils", utils_math)
    warp_mod = types.ModuleType("isaaclab.utils.warp")
    warp_mod.ProxyArray = object
    sys.modules.setdefault("isaaclab.utils.warp", warp_mod)

    class _FakePhysxMultiMesh:
        def _build_mesh_records(self, target_cfg, plan, dummy_mesh_id):
            raise RuntimeError("no meshes matched")

    physx = types.ModuleType("isaaclab_physx")
    physx_sensors = types.ModuleType("isaaclab_physx.sensors")
    physx_rc = types.ModuleType("isaaclab_physx.sensors.ray_caster")
    physx_mm = types.ModuleType("isaaclab_physx.sensors.ray_caster.multi_mesh_ray_caster")
    physx_mm.MultiMeshRayCaster = _FakePhysxMultiMesh
    for name, mod in (
        ("isaaclab_physx", physx),
        ("isaaclab_physx.sensors", physx_sensors),
        ("isaaclab_physx.sensors.ray_caster", physx_rc),
        ("isaaclab_physx.sensors.ray_caster.multi_mesh_ray_caster", physx_mm),
    ):
        sys.modules.setdefault(name, mod)

    livox = types.ModuleType("_mm_fake.sensor.livox_scan_generator")

    class _DummyLivox:
        def __init__(self, *args, **kwargs):
            pass

    livox.LivoxScanGenerator = _DummyLivox
    sys.modules["_mm_fake.sensor.livox_scan_generator"] = livox
    mid = types.ModuleType("_mm_fake.sensor.mid360_raycaster")

    class _DummyMid360:
        @staticmethod
        def _apply_offset(self, ray_starts, ray_directions):
            return None

    mid.Mid360RayCaster = _DummyMid360
    sys.modules["_mm_fake.sensor.mid360_raycaster"] = mid

    spec = importlib.util.spec_from_file_location("_mm_fake.sensor.mid360_multi_mesh_raycaster", _FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_multi_mesh_mid360_shares_pattern_and_keeps_training_class():
    src = _FILE.read_text(encoding="utf-8")
    assert "UNTESTED IN SIMULATOR" in src
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Mid360MultiMeshRayCaster":
            bases = [ast.unparse(b) for b in node.bases]
            assert bases == ["_PhysxMultiMeshRayCaster"], bases
    assert "from .livox_scan_generator import LivoxScanGenerator" in src
    assert "Mid360RayCaster._apply_offset" in src
    assert "sample_ray_angles" not in src  # scan pattern math stays in the shared generator
    training = (_SENSOR_DIR / "mid360_raycaster.py").read_text(encoding="utf-8")
    assert "class Mid360RayCaster" in training and "MultiMesh" not in training


def test_missing_target_is_skipped_and_recorded_not_fatal():
    mod = _load_with_fakes()
    caster = object.__new__(mod.Mid360MultiMeshRayCaster)
    caster._num_envs = 2
    target = SimpleNamespace(prim_expr="{ENV_REGEX_NS}/Cabinet/drawer_top", track_mesh_transforms=True)
    records, dummy, tracked = caster._build_mesh_records(target, None, 5)
    assert records == [[], []]
    assert dummy == 5
    assert tracked == []
    assert target.track_mesh_transforms is False
    assert caster.skipped_targets and "drawer_top" in caster.skipped_targets[0]["prim_expr"]
    assert "no meshes matched" in caster.skipped_targets[0]["reason"]


def test_present_target_records_pass_through():
    mod = _load_with_fakes()

    class _OkParent(mod._PhysxMultiMeshRayCaster):
        def _build_mesh_records(self, target_cfg, plan, dummy_mesh_id):
            return [[(1, (0, 0, 0), (0, 0, 0, 1))]], dummy_mesh_id or 1, ["tracked/expr"]

    caster = object.__new__(mod.Mid360MultiMeshRayCaster)
    caster._num_envs = 1
    target = SimpleNamespace(prim_expr="/World/ground", track_mesh_transforms=False)
    # Call the override with the fake parent method temporarily in its MRO cell via monkeypatch of the base.
    base = mod._PhysxMultiMeshRayCaster
    old = base._build_mesh_records
    base._build_mesh_records = _OkParent._build_mesh_records
    try:
        records, dummy, tracked = caster._build_mesh_records(target, None, 0)
    finally:
        base._build_mesh_records = old
    assert records[0] and dummy == 1 and tracked == ["tracked/expr"]
    assert caster.skipped_targets == []
