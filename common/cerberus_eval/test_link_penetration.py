"""The per-link penetration audit measures against real triangles: a synthetic wall and robot prove the math."""

from __future__ import annotations

import numpy as np
import pytest

from common.cerberus_eval import link_penetration as lp

pxr = pytest.importorskip("pxr")


def _cube_mesh(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    pts = np.asarray([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return pts, faces


def write_wall_usd(path, lo=(-1.0, 0.4, 0.0), hi=(1.0, 0.6, 1.0)):
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(root)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Meshes/wall_test")
    pts, faces = _cube_mesh(lo, hi)
    mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in pts])
    idx, counts = [], []
    for f in faces:
        idx += list(f)
        counts.append(len(f))
    mesh.GetFaceVertexIndicesAttr().Set(idx)
    mesh.GetFaceVertexCountsAttr().Set(counts)
    stage.GetRootLayer().Save()
    return str(path)


def write_urdf(path, parent_xyz=(0.0, 0.0, 0.0), child_xyz=(0.5, 0.0, 0.0)):
    path.write_text(f"""<?xml version="1.0"?>
<robot name="t">
  <link name="base">
    <collision><geometry><box size="0.4 0.2 0.1"/></geometry></collision>
  </link>
  <link name="arm">
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="arm_mount" type="fixed">
    <parent link="base"/><child link="arm"/>
    <origin xyz="{child_xyz[0]} {child_xyz[1]} {child_xyz[2]}"/>
  </joint>
</robot>
""")
    return str(path)


def test_scene_triangles_are_in_world_space(tmp_path):
    usd = write_wall_usd(tmp_path / "scene.usd", lo=(-1.0, 0.4, 0.0), hi=(1.0, 0.6, 1.0))
    tris, paths, tri_prim, bounds = lp.scene_triangles(usd)
    assert paths and len(tris) == 12 and bounds.shape == (len(paths), 6)
    assert tris.min() >= -1.0001 and tris.max() <= 1.0001


def test_fk_places_the_link_at_the_joint_origin(tmp_path):
    model = lp.UrdfModel(write_urdf(tmp_path / "r.urdf", child_xyz=(0.5, 0.0, 0.0)))
    poses = lp.forward_kinematics(model, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), {})
    r, t = poses["arm"]
    assert np.allclose(t, [0.5, 0.0, 0.0]) and np.allclose(r, np.eye(3))
    # a 90 degree yaw of the root moves the arm link to +y
    q = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    poses = lp.forward_kinematics(model, np.zeros(3), q, {})
    assert np.allclose(poses["arm"][1], [0.0, 0.5, 0.0], atol=1e-9)


def test_points_inside_the_wall_are_reported_with_a_depth(tmp_path):
    usd = write_wall_usd(tmp_path / "scene.usd", lo=(-1.0, 0.4, 0.0), hi=(1.0, 0.6, 1.0))
    tris, _, tri_prim, bounds = lp.scene_triangles(usd)
    grid = lp.TriangleGrid(tris, cell_m=0.5, tri_prim=tri_prim, prim_bounds=bounds)
    inside_pts = np.asarray([[0.0, 0.5, 0.5]])   # middle of the 0.2 m thick wall
    outside_pts = np.asarray([[0.0, 0.0, 0.5]])
    inside, depth, method = lp.penetration_of_points(inside_pts, grid)
    assert inside[0] and 0.09 < depth[0] <= 0.1 + 1e-6 and method[0] in ("parity", "parity+normal")
    inside, depth, method = lp.penetration_of_points(outside_pts, grid)
    assert not inside[0] and depth[0] == 0.0


def test_audit_frame_blames_the_link_that_crossed_the_wall(tmp_path):
    usd = write_wall_usd(tmp_path / "scene.usd", lo=(-1.0, 0.4, 0.0), hi=(1.0, 0.6, 1.0))
    model = lp.UrdfModel(write_urdf(tmp_path / "r.urdf"))
    tris, _, tri_prim, bounds = lp.scene_triangles(usd)
    grid = lp.TriangleGrid(tris, tri_prim=tri_prim, prim_bounds=bounds)
    far = lp.audit_frame(model, grid, [0.0, 0.0, 0.3], [0, 0, 0, 1], {})
    assert far["arm"]["depth_m"] == 0.0
    hit = lp.audit_frame(model, grid, [0.0, 0.5, 0.3], [0, 0, 0, 1], {})
    assert hit["arm"]["contact"], hit
    assert hit["arm"]["depth_m"] > 0.0
    assert lp.link_group("FR_thigh") == "leg" and lp.link_group("link3") == "arm"


def test_joint_values_are_matched_by_name_not_position(tmp_path):
    urdf = tmp_path / "r.urdf"
    urdf.write_text("""<?xml version="1.0"?>
<robot name="t">
  <link name="base"/>
  <link name="arm"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <joint name="joint1" type="revolute">
    <parent link="base"/><child link="arm"/><origin xyz="0.5 0 0"/><axis xyz="0 0 1"/>
  </joint>
</robot>
""")
    model = lp.UrdfModel(urdf)
    names = np.asarray(["FL_hip", "joint1"])
    values = np.asarray([1.2, np.pi / 2])
    poses = lp.forward_kinematics(model, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), lp.joint_value_map(names, values))
    # joint1 is the SECOND value (pi/2): its frame turns x into y. A positional reader would have used 1.2 rad.
    assert np.allclose(poses["arm"][1], [0.5, 0.0, 0.0], atol=1e-9)
    assert np.allclose(poses["arm"][0] @ np.asarray([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)


def test_a_foot_under_a_door_header_is_not_inside_the_wall(tmp_path):
    """The first real run's false positive: parity through an open header 2.5 m above the foot."""
    usd = write_wall_usd(tmp_path / "header.usd", lo=(-2.0, 0.4, 2.2), hi=(2.0, 0.6, 2.6))
    tris, _, tri_prim, bounds = lp.scene_triangles(usd)
    grid = lp.TriangleGrid(tris, tri_prim=tri_prim, prim_bounds=bounds)
    foot = np.asarray([[0.0, 0.5, 0.02]])          # under the header, on the floor
    inside, depth, method = lp.penetration_of_points(foot, grid)
    assert not inside[0] and depth[0] == 0.0
    in_header = np.asarray([[0.0, 0.5, 2.4]])      # between the header faces
    inside, depth, _ = lp.penetration_of_points(in_header, grid)
    assert inside[0] and depth[0] > 0.0
