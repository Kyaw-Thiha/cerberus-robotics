"""CPU checks that the finger collider replacement changes only link7/link8 collision geometry."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics

from common.cerberus_description import finger_colliders as fc
from common.cerberus_description import go2_arx5_spec as spec

OLD_USD = spec.default_fused_usd_path()
NEW_USD = OLD_USD.with_name(OLD_USD.stem + "_fingers" + OLD_USD.suffix)
BODY_PATHS = {
    link: (
        "/go2_arx5/Geometry/base/base_link/link1/link2/link3/link4/link5/link6/" + link
    )
    for link in spec.ARX5_FINGER_LINKS
}


@pytest.fixture(scope="module")
def usd_pair(tmp_path_factory):
    if not OLD_USD.exists():
        pytest.skip(f"fused robot USD not present: {OLD_USD}")
    new = NEW_USD
    if not new.exists():
        new = tmp_path_factory.mktemp("finger_usd") / NEW_USD.name
        fc.build_finger_usd(OLD_USD, new)
    return OLD_USD, new


def _snapshot(stage) -> dict:
    snap = {}
    for prim in stage.TraverseAll():
        if prim.IsInstanceProxy():
            continue
        attrs = {a.GetName(): repr(a.Get()) for a in prim.GetAttributes()}
        rels = {
            r.GetName(): tuple(sorted(str(t) for t in r.GetTargets()))
            for r in prim.GetRelationships()
        }
        meta = {}
        for key in (
            "references",
            "payload",
            "inherits",
            "specializes",
            "instanceable",
            "kind",
            "documentation",
            "customData",
        ):
            value = prim.GetMetadata(key)
            if value is None:
                continue
            if hasattr(value, "GetAddedOrExplicitItems"):
                meta[key] = repr(tuple(str(item) for item in value.GetAddedOrExplicitItems()))
            else:
                meta[key] = repr(value)
        snap[str(prim.GetPath())] = {
            "type": prim.GetTypeName(),
            "specifier": str(prim.GetSpecifier()),
            "active": prim.IsActive(),
            "applied": tuple(sorted(prim.GetAppliedSchemas())),
            "attrs": attrs,
            "rels": rels,
            "meta": meta,
        }
    return snap


def _finger_prototype_paths(stage) -> dict[str, str]:
    paths = {}
    for link, body_path in BODY_PATHS.items():
        body = stage.GetPrimAtPath(body_path)
        instance = body.GetChild(f"{link}_1") if body else None
        refs = instance.GetMetadata("references") if instance and instance.IsValid() else None
        items = refs.GetAddedOrExplicitItems() if refs is not None else []
        assert items, f"{link}: collision instance has no prototype reference"
        paths[link] = str(items[0].primPath.AppendChild(link))
    return paths


def _assert_only_finger_collision_changed(old_path: Path, new_path: Path) -> None:
    old_stage = Usd.Stage.Open(str(old_path))
    new_stage = Usd.Stage.Open(str(new_path))
    assert old_stage is not None and new_stage is not None
    old = _snapshot(old_stage)
    new = _snapshot(new_stage)
    prototypes = _finger_prototype_paths(old_stage)
    box_prefixes = tuple(f"{BODY_PATHS[link]}/finger_collider_" for link in BODY_PATHS)

    removed = sorted(set(old) - set(new))
    assert not removed, f"prims removed: {removed[:5]}"
    added = sorted(set(new) - set(old))
    for path in added:
        assert path.startswith(box_prefixes), f"unexpected added prim: {path}"
        assert new[path]["type"] == "Cube"
        assert "PhysicsCollisionAPI" in new[path]["applied"]

    for path in sorted(set(old) & set(new)):
        if path in prototypes.values():
            for key in ("type", "specifier", "active", "applied", "rels", "meta"):
                assert old[path][key] == new[path][key], f"{path}: {key} changed"
            old_attrs = dict(old[path]["attrs"])
            new_attrs = dict(new[path]["attrs"])
            assert old_attrs.pop("physics:collisionEnabled", None) == "True"
            assert new_attrs.pop("physics:collisionEnabled", None) == "False"
            assert old_attrs == new_attrs, f"{path}: collateral attribute change"
            continue
        assert old[path] == new[path], f"unrelated change at {path}"

    for link, body_path in BODY_PATHS.items():
        body = new_stage.GetPrimAtPath(body_path)
        active = []
        inactive = []
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            (inactive if enabled is False else active).append(prim)
        assert len(inactive) == 1 and inactive[0].IsA(UsdGeom.Mesh)
        assert active, f"{link}: no active collider"
        assert all(prim.IsA(UsdGeom.Cube) for prim in active)
        assert all(prim.GetPath().pathString.startswith(body_path + "/finger_collider_") for prim in active)
        for prim in active:
            purpose = UsdGeom.Imageable(prim).ComputePurpose()
            visibility = UsdGeom.Imageable(prim).ComputeVisibility()
            assert purpose == UsdGeom.Tokens.guide or visibility == UsdGeom.Tokens.invisible


def _finger_mesh_triangles(stage, link: str) -> np.ndarray:
    _body, collider = fc._finger_body_and_collider(stage, link)
    points, faces = fc._mesh_geometry(collider)
    return points[faces]


def _box_bounds(boxes: list) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (np.asarray(center) - np.asarray(half), np.asarray(center) + np.asarray(half))
        for center, half in boxes
    ]


def _slice_triangles_x(triangles: np.ndarray, x: float):
    return fc._slice_bounds(triangles, 0, float(x))


def _quat(value) -> tuple[float, float, float, float]:
    imaginary = value.GetImaginary()
    return (float(value.GetReal()), float(imaginary[0]), float(imaginary[1]), float(imaginary[2]))


def test_only_finger_collision_geometry_changes(usd_pair):
    old, new = usd_pair
    _assert_only_finger_collision_changed(old, new)


def test_mass_properties_bodies_joints_and_materials_are_unchanged(usd_pair):
    old, new = usd_pair
    old_stage = Usd.Stage.Open(str(old))
    new_stage = Usd.Stage.Open(str(new))

    def bodies(stage):
        out = {}
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.IsInstanceProxy():
                continue
            mass_api = UsdPhysics.MassAPI(prim)
            out[prim.GetName()] = {
                "path": str(prim.GetPath()),
                "mass": float(mass_api.GetMassAttr().Get()),
                "mass_authored": mass_api.GetMassAttr().HasAuthoredValue(),
                "com": tuple(float(v) for v in mass_api.GetCenterOfMassAttr().Get()),
                "com_authored": mass_api.GetCenterOfMassAttr().HasAuthoredValue(),
                "inertia": tuple(float(v) for v in mass_api.GetDiagonalInertiaAttr().Get()),
                "inertia_authored": mass_api.GetDiagonalInertiaAttr().HasAuthoredValue(),
                "axes": _quat(mass_api.GetPrincipalAxesAttr().Get()),
                "axes_authored": mass_api.GetPrincipalAxesAttr().HasAuthoredValue(),
                "density": float(mass_api.GetDensityAttr().Get() or 0.0),
            }
        return out

    old_bodies, new_bodies = bodies(old_stage), bodies(new_stage)
    assert old_bodies.keys() == new_bodies.keys()
    assert len(old_bodies) == 27
    for name in old_bodies:
        for key in ("path", "mass", "mass_authored", "com", "com_authored", "inertia", "inertia_authored",
                    "axes", "axes_authored", "density"):
            assert old_bodies[name][key] == new_bodies[name][key], f"{name}: {key} changed"
        assert old_bodies[name]["mass_authored"]

    # Explicit finite mass, centre of mass, inertia and zero density keep collider shape out of the mass model.
    for link in spec.ARX5_FINGER_LINKS:
        body = old_bodies[link]
        assert body["mass_authored"] and body["com_authored"] and body["inertia_authored"] and body["axes_authored"]
        assert math.isfinite(body["mass"]) and body["mass"] > 0
        assert all(math.isfinite(v) for v in body["com"] + body["inertia"] + body["axes"])
        assert body["density"] == 0.0

    total_mass_old = sum(body["mass"] for body in old_bodies.values())
    total_mass_new = sum(body["mass"] for body in new_bodies.values())
    assert total_mass_old == pytest.approx(total_mass_new, abs=1e-12)

    def overall_com(stage, body_map):
        total = 0.0
        weighted = np.zeros(3)
        for name, body in body_map.items():
            if not all(math.isfinite(v) for v in body["com"]):
                continue
            prim = stage.GetPrimAtPath(body["path"])
            world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            com_world = np.asarray(world.Transform(tuple(body["com"])), dtype=float)
            weighted += body["mass"] * com_world
            total += body["mass"]
        return weighted / total

    com_old = overall_com(old_stage, old_bodies)
    com_new = overall_com(new_stage, new_bodies)
    assert np.allclose(com_old, com_new, atol=1e-12, rtol=0.0)

    joint_types = {
        "PhysicsRevoluteJoint",
        "PhysicsPrismaticJoint",
        "PhysicsFixedJoint",
        "PhysicsSphericalJoint",
    }
    old_joints = sorted(
        str(p.GetPath()) for p in old_stage.Traverse() if p.GetTypeName() in joint_types
    )
    new_joints = sorted(
        str(p.GetPath()) for p in new_stage.Traverse() if p.GetTypeName() in joint_types
    )
    assert old_joints == new_joints and old_joints
    old_drives = sorted(
        str(p.GetPath()) for p in old_stage.Traverse() if p.HasAPI(UsdPhysics.DriveAPI)
    )
    new_drives = sorted(
        str(p.GetPath()) for p in new_stage.Traverse() if p.HasAPI(UsdPhysics.DriveAPI)
    )
    assert old_drives == new_drives and old_drives
    # Every authored material and every material binding lives outside the finger bodies; snapshot equality covers them.


def test_finger_boxes_cover_contact_faces_within_one_millimetre(usd_pair):
    old, _new = usd_pair
    stage = Usd.Stage.Open(str(old))
    boxes_by_link = fc.finger_boxes(stage)
    gap_limit = spec.FINGER_COLLIDER_MAX_GAP_M
    for link in spec.ARX5_FINGER_LINKS:
        boxes = _box_bounds(boxes_by_link[link])
        triangles = _finger_mesh_triangles(stage, link)
        x_min, x_max = triangles[:, :, 0].min(), triangles[:, :, 0].max()
        origin_y = spec.ARX5_FINGER_JOINT_ORIGINS_LINK6[fc._FINGER_JOINT_BY_LINK[link]][1]
        inner_index = 0 if origin_y > 0 else 1
        max_profile_error = 0.0
        for x in np.linspace(x_min + 1e-6, x_max - 1e-6, 400):
            mesh = _slice_triangles_x(triangles, x)
            if mesh is None:
                continue
            covering = [box for box in boxes if box[0][0] - 1e-9 <= x <= box[1][0] + 1e-9]
            assert covering, f"{link}: x={x} not covered by boxes"
            box = max(covering, key=lambda item: min(item[1][0], x) - max(item[0][0], x))
            inner_bound = box[0][1] if inner_index == 0 else box[1][1]
            assert abs(inner_bound - mesh[inner_index]) <= gap_limit + 1e-6, f"{link}: inner gap at x={x}"
            max_profile_error = max(
                max_profile_error,
                abs(box[0][1] - mesh[0]),
                abs(box[1][1] - mesh[1]),
                abs(box[0][2] - mesh[2]),
                abs(box[1][2] - mesh[3]),
            )

        pad_start = x_max - spec.ARX5_FINGER_PAD_DEPTH_M
        mesh_start = _slice_triangles_x(triangles, pad_start + 1e-6)
        mesh_end = _slice_triangles_x(triangles, x_max - 1e-6)
        assert mesh_start is not None and mesh_end is not None
        flat_value = mesh_start[inner_index]
        assert abs(mesh_end[inner_index] - flat_value) <= 1e-6
        flat_boxes = [
            box for box in boxes if box[1][0] > pad_start + 1e-9 and box[0][0] < x_max - 1e-9
        ]
        assert flat_boxes
        for box in flat_boxes:
            assert box[0][0] >= pad_start - 1e-6
            inner_value = box[0][1] if inner_index == 0 else box[1][1]
            assert abs(inner_value - flat_value) <= 1e-6
        assert max_profile_error <= gap_limit + 1e-6

def test_build_is_reproducible(usd_pair, tmp_path):
    old, _new = usd_pair
    first = tmp_path / "first.usd"
    second = tmp_path / "second.usd"
    counts_first = fc.build_finger_usd(old, first)
    counts_second = fc.build_finger_usd(old, second)
    assert counts_first == counts_second
    assert first.read_bytes() == second.read_bytes()


def test_comparison_rejects_unrelated_attribute_change(usd_pair, tmp_path):
    old, new = usd_pair
    mutated = tmp_path / "mutated.usd"
    shutil.copyfile(new, mutated)
    stage = Usd.Stage.Open(str(mutated))
    joint = stage.GetPrimAtPath("/go2_arx5/Physics/joint7")
    attr = joint.GetAttribute("physics:lowerLimit")
    assert attr is not None
    attr.Set(float(attr.Get()) + 0.001)
    stage.Save()
    with pytest.raises(AssertionError):
        _assert_only_finger_collision_changed(old, mutated)
