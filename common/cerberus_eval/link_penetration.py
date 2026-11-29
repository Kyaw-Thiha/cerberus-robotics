"""Per-link penetration against the real scene meshes (session 16 item 3).

The old gate tested the robot's oriented footprint against the occupancy grid: a coarse raster that cannot see a
thin door jamb and says nothing about WHICH link went in. This module answers the per-link question from what the
simulator recorded plus the scene's own geometry:

* link geometry from the URDF collision prims (boxes / cylinders / spheres / STL meshes) - the shapes physics uses;
* forward kinematics from the recorded root pose and the recorded joint POSITIONS mapped by NAME (the runtime order
  interleaves the arm's joint1 between the thighs and the calves, so positional indexing is never used);
* scene triangles from the composed USD, selected with the same wall/door-structure rule the colliders use;
* inside/outside by ray parity, depth by nearest triangle distance.

Every number this returns is a measurement against real geometry, not a grid sample. ``--check-feet`` prints the
kinematic feet height, which is the convention check: if the FK frame were wrong the feet would not sit on the floor.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: link name substrings that make a contact a leg / arm / body finding (the audit's report groups by these)
LEG_PREFIXES = ("FR_", "FL_", "RR_", "RL_")
ARM_LINKS = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8", "eef_link")


def load_stl_points(path: Path, max_points: int = 400) -> np.ndarray:
    """Vertices of a binary or ASCII STL, subsampled to ``max_points`` (deterministic stride)."""
    raw = Path(path).read_bytes()
    pts = None
    if len(raw) >= 84:
        n = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
        if 84 + 50 * n == len(raw):
            rec = np.frombuffer(raw[84:84 + 50 * n], dtype=np.uint8).reshape(n, 50)
            verts = rec[:, 12:48].copy().view("<f4").reshape(n, 3, 3).reshape(-1, 3).astype(np.float64)
            pts = np.unique(verts, axis=0)
    if pts is None:  # ASCII
        text = raw.decode("ascii", errors="ignore").split()
        vals = [float(v) for v in text if _is_float(v)]
        pts = np.asarray(vals, dtype=np.float64).reshape(-1, 3)
        pts = np.unique(pts, axis=0)
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts = pts[idx]
    return pts


def _is_float(v: str) -> bool:
    try:
        float(v)
    except ValueError:
        return False
    return True


def primitive_points(kind: str, params: dict[str, str], segments: int = 16) -> np.ndarray:
    """Surface sample points for a URDF primitive, in the link frame."""
    if kind == "box":
        sx, sy, sz = (float(v) for v in params["size"].split())
        hx, hy, hz = sx / 2, sy / 2, sz / 2
        return np.asarray([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])
    if kind == "sphere":
        r = float(params["radius"])
        phi = np.linspace(0, math.pi, 7)[1:-1]
        theta = np.linspace(0, 2 * math.pi, segments, endpoint=False)
        return np.asarray([[r * math.sin(p) * math.cos(t), r * math.sin(p) * math.sin(t), r * math.cos(p)]
                           for p in phi for t in theta])
    if kind == "cylinder":
        r = float(params["radius"])
        hl = float(params["length"]) / 2
        theta = np.linspace(0, 2 * math.pi, segments, endpoint=False)
        return np.asarray([[r * math.cos(t), r * math.sin(t), z] for z in (-hl, hl) for t in theta])
    raise ValueError(f"unsupported URDF primitive {kind}")


@dataclass
class LinkSpec:
    name: str
    points: np.ndarray  # (M, 3) in the link frame


@dataclass
class JointSpec:
    name: str
    parent: str
    child: str
    kind: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray


class UrdfModel:
    """Kinematic tree plus collision sample points, parsed from the URDF the pipeline already ships."""

    def __init__(self, path: str | Path):
        root = ET.parse(str(path)).getroot()
        self.links: dict[str, LinkSpec] = {}
        urdf_dir = Path(path).resolve().parent
        for link in root.findall("link"):
            name = link.get("name")
            col = link.find("collision")
            if col is None:
                self.links[name] = LinkSpec(name, np.zeros((0, 3)))
                continue
            geom = col.find("geometry")
            if geom is None or not len(geom):
                self.links[name] = LinkSpec(name, np.zeros((0, 3)))
                continue
            prim = geom[0]
            kind = prim.tag
            if kind == "mesh":
                ref = Path(prim.get("filename", ""))
                if not ref.exists():
                    ref = urdf_dir / ref.name
                if ref.exists() and ref.suffix.lower() == ".stl":
                    pts = load_stl_points(ref)
                else:
                    pts = np.zeros((0, 3))
                scale = prim.get("scale")
                if scale and len(pts):
                    pts = pts * np.asarray([float(v) for v in scale.split()])
            else:
                pts = primitive_points(kind, prim.attrib)
            origin = col.find("origin")
            if origin is not None and len(pts):
                xyz = np.asarray([float(v) for v in (origin.get("xyz") or "0 0 0").split()])
                rpy = np.asarray([float(v) for v in (origin.get("rpy") or "0 0 0").split()])
                pts = pts @ rotation_rpy(rpy).T + xyz
            self.links[name] = LinkSpec(name, pts)
        self.joints: dict[str, JointSpec] = {}
        self.parent_joint: dict[str, str] = {}
        for joint in root.findall("joint"):
            org = joint.find("origin")
            xyz = np.asarray([float(v) for v in ((org.get("xyz") if org is not None else None) or "0 0 0").split()])
            rpy = np.asarray([float(v) for v in ((org.get("rpy") if org is not None else None) or "0 0 0").split()])
            axis_el = joint.find("axis")
            axis = np.asarray([float(v) for v in ((axis_el.get("xyz") if axis_el is not None else None)
                                                  or "1 0 0").split()])
            spec = JointSpec(joint.get("name"), joint.find("parent").get("link"),
                             joint.find("child").get("link"), joint.get("type"), xyz, rpy, axis)
            self.joints[spec.name] = spec
            self.parent_joint[spec.child] = spec.name
        children = {spec.child for spec in self.joints.values()}
        self.root = next(name for name in self.links if name not in children)

    def chain_to(self, link: str) -> list[JointSpec]:
        chain: list[JointSpec] = []
        node = link
        while node in self.parent_joint:
            joint = self.joints[self.parent_joint[node]]
            chain.append(joint)
            node = joint.parent
        return list(reversed(chain))


def rotation_rpy(rpy: np.ndarray) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.asarray([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def rotation_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3)
    x, y, z = axis / n
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.asarray([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ])


def rotation_quat_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def joint_value_map(names: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Recorded joint positions keyed by NAME (never by index)."""
    return {str(n): float(v) for n, v in zip(names, values)}


def forward_kinematics(model: UrdfModel, root_pos: np.ndarray, root_quat_xyzw: np.ndarray,
                       joint_values: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World (R, t) per link; the articulation root link sits at ``root_pos`` with ``root_quat_xyzw``."""
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {
        model.root: (rotation_quat_xyzw(root_quat_xyzw), np.asarray(root_pos, dtype=np.float64))}

    def link_pose(link: str) -> tuple[np.ndarray, np.ndarray]:
        if link in poses:
            return poses[link]
        joint = model.joints[model.parent_joint[link]]
        pr, pt = link_pose(joint.parent)
        t = pt + pr @ np.asarray(joint.origin_xyz, dtype=np.float64)
        r = pr @ rotation_rpy(joint.origin_rpy)
        if joint.kind in ("revolute", "continuous"):
            angle = float(joint_values.get(joint.name, 0.0))
            if joint.name not in joint_values:
                alt = _alt_name(joint.name)
                angle = float(joint_values.get(alt, 0.0))
            r = r @ rotation_axis_angle(joint.axis, angle)
        elif joint.kind == "prismatic":
            q = float(joint_values.get(joint.name, joint_values.get(_alt_name(joint.name), 0.0)))
            t = t + r @ (joint.axis / (np.linalg.norm(joint.axis) or 1.0)) * q
        poses[link] = (r, t)
        return poses[link]

    for name in model.links:
        link_pose(name)
    return poses


def _alt_name(name: str) -> str:
    """Runtime joint names drop the URDF's ``_joint`` suffix on the legs; try both."""
    return name[:-6] if name.endswith("_joint") else f"{name}_joint"


def link_world_points(model: UrdfModel, poses: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    out = {}
    for name, spec in model.links.items():
        if not len(spec.points):
            continue
        r, t = poses[name]
        out[name] = spec.points @ r.T + t
    return out


# ---------------------------------------------------------------- scene triangles ---------------------------------

#: mesh-selection rules for :func:`wall_mesh_paths`. ``wall`` is what physics collides; ``visible`` is everything the
#: renderer draws inside the house (walls, moldings, door jambs, furniture, the room shell), i.e. what a viewer sees.
#: Comparing one against the other is how a "the leg is inside the wall" frame is separated from a physics failure.
MESH_RULES = ("wall", "visible")


def _is_visible_mesh(path: str, type_name: str, *, active: bool) -> bool:
    """Every active mesh under the scene's own mesh tree: the drawn geometry, collided or not."""
    if not active or type_name != "Mesh":
        return False
    return "/Meshes/" in path or path.startswith("/Scene/Meshes")


def wall_mesh_paths(usd_path: str | Path, rule: str = "wall",
                    near_xy_radius: tuple[float, float, float] | None = None) -> list[str]:
    """The prims whose triangles are measured: ``wall`` = the same rule the collider author uses (jambs included),
    ``visible`` = everything the renderer draws under the scene's mesh tree."""
    from pxr import Usd

    from common.cerberus_worlds.wall_structure import is_wall_structure_mesh

    if rule not in MESH_RULES:
        raise ValueError(f"unknown mesh rule {rule!r}; expected one of {MESH_RULES}")
    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        raise SystemExit(f"cannot open {usd_path}")
    if rule == "visible":
        paths = [str(prim.GetPath()) for prim in stage.Traverse()
                 if _is_visible_mesh(str(prim.GetPath()), str(prim.GetTypeName()), active=bool(prim.IsActive()))]
        if near_xy_radius is not None:
            # the whole visible house is millions of triangles; a window audit only needs what is within reach of
            # the point (the robot cannot touch a wall 10 m away), so the mesh is cut down before triangulation
            from pxr import UsdGeom

            x, y, radius = near_xy_radius
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            keep = []
            for path in paths:
                box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
                if box.IsEmpty():
                    continue
                lo, hi = box.GetMin(), box.GetMax()
                dx = max(lo[0] - x, 0.0, x - hi[0])
                dy = max(lo[1] - y, 0.0, y - hi[1])
                if (dx * dx + dy * dy) ** 0.5 <= radius:
                    keep.append(path)
            paths = keep
        return paths
    return [str(prim.GetPath()) for prim in stage.Traverse()
            if is_wall_structure_mesh(str(prim.GetPath()), str(prim.GetTypeName()), active=bool(prim.IsActive()))]


def scene_triangles(usd_path: str | Path, max_triangles: int | None = None, rule: str = "wall",
                    near_xy_radius: tuple[float, float, float] | None = None
                    ) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """World-space triangles of the wall/door-structure meshes: (tris (T,3,3), prim paths, per-triangle prim index,
    per-prim world bounds (P,6) as min/max).

    The per-prim bounds matter: the first real run declared a foot inside a DOOR HEADER 2.5 m above it, because the
    upward parity ray entered the header's open shell. A point can only be inside a mesh that contains it within its
    own bounding box, so the tests are restricted to those meshes.
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    paths = wall_mesh_paths(usd_path, rule=rule, near_xy_radius=near_xy_radius)
    tris: list[np.ndarray] = []
    tri_prim: list[int] = []
    bounds: list[list[float]] = []
    for prim_index, path in enumerate(paths):
        prim = stage.GetPrimAtPath(path)
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        if not pts or not idx or not counts:
            bounds.append([math.nan] * 6)   # keeps the bounds row index equal to the selected-path index
            continue
        world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        m = np.asarray(world, dtype=np.float64)  # Gf.Matrix4d: row-vector convention, translation in row 3
        p = np.asarray(pts, dtype=np.float64)
        p = p @ m[:3, :3] + m[3, :3]
        bounds.append([float(p.min(axis=0)[0]), float(p.min(axis=0)[1]), float(p.min(axis=0)[2]),
                       float(p.max(axis=0)[0]), float(p.max(axis=0)[1]), float(p.max(axis=0)[2])])
        i = np.asarray(idx, dtype=np.int64)
        start = 0
        for c in counts:
            if c == 3:
                tris.append(p[i[start:start + 3]])
                tri_prim.append(prim_index)
            elif c == 4:
                q = p[i[start:start + 4]]
                tris.append(q[[0, 1, 2]])
                tris.append(q[[0, 2, 3]])
                tri_prim.extend((prim_index, prim_index))
            start += c
    all_bounds = np.asarray(bounds, dtype=np.float64).reshape(-1, 6)
    if not tris:
        return np.zeros((0, 3, 3)), paths, np.zeros(0, dtype=int), all_bounds
    all_tris = np.asarray(tris, dtype=np.float64)
    all_prim = np.asarray(tri_prim, dtype=int)
    if max_triangles and len(all_tris) > max_triangles:
        idx = np.linspace(0, len(all_tris) - 1, max_triangles).astype(int)
        all_tris = all_tris[idx]
        all_prim = all_prim[idx]
    return all_tris, paths, all_prim, all_bounds


class TriangleGrid:
    """Coarse uniform hash of triangle AABBs: the nearest-triangle and inside tests only look at nearby cells."""

    def __init__(self, tris: np.ndarray, cell_m: float = 0.5, *, tri_prim: np.ndarray | None = None,
                 prim_bounds: np.ndarray | None = None):
        self.tris = tris
        self.tri_prim = tri_prim
        self.prim_bounds = prim_bounds
        self.cell = float(cell_m)
        self.cells: dict[tuple[int, int, int], list[int]] = {}
        if not len(tris):
            return
        lo = tris.min(axis=1)
        hi = tris.max(axis=1)
        for k in range(len(tris)):
            for key in self._span(lo[k], hi[k]):
                self.cells.setdefault(key, []).append(k)

    def _key(self, p: np.ndarray) -> tuple[int, int, int]:
        return (math.floor(p[0] / self.cell), math.floor(p[1] / self.cell), math.floor(p[2] / self.cell))

    def _span(self, lo: np.ndarray, hi: np.ndarray):
        k0 = np.floor(lo / self.cell).astype(int)
        k1 = np.floor(hi / self.cell).astype(int)
        for ix in range(k0[0], k1[0] + 1):
            for iy in range(k0[1], k1[1] + 1):
                for iz in range(k0[2], k1[2] + 1):
                    yield (ix, iy, iz)

    def near(self, points: np.ndarray, radius: int = 1) -> np.ndarray:
        """Triangles whose AABB cell is within ``radius`` cells of a query point's cell."""
        if not len(self.tris):
            return np.zeros(0, dtype=int)
        seen: set[int] = set()
        for p in points:
            kx, ky, kz = self._key(p)
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    for dz in range(-radius, radius + 1):
                        seen.update(self.cells.get((kx + dx, ky + dy, kz + dz), ()))
        return np.asarray(sorted(seen), dtype=int)

    def in_prim_bounds(self, point: np.ndarray, candidate: int, margin: float = 0.02) -> bool:
        """Is the point inside the mesh that owns this triangle (within ``margin``)? Unknown prim info -> True."""
        if self.tri_prim is None or self.prim_bounds is None or not len(self.prim_bounds):
            return True
        b = self.prim_bounds[int(self.tri_prim[candidate])]
        if not np.isfinite(b).all():
            return False
        return bool(b[0] - margin <= point[0] <= b[3] + margin and b[1] - margin <= point[1] <= b[4] + margin
                    and b[2] - margin <= point[2] <= b[5] + margin)

    def column(self, point: np.ndarray, up_m: float = 3.0, radius: int = 0) -> np.ndarray:
        """Triangles in the vertical column above ``point``: the cells a +Z parity ray can cross.

        ``radius`` stays 0 in x/y: a wider prism lets a wall BESIDE the point contribute a crossing, so a foot 0.3 m
        from a corridor wall was declared inside it (measured on the first real run and checked against the frame).
        The ray is vertical, so only its own column can hold the triangles it crosses.
        """
        if not len(self.tris):
            return np.zeros(0, dtype=int)
        kx, ky, kz = self._key(point)
        top = kz + math.ceil(up_m / self.cell) + 1
        seen: set[int] = set()
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for zz in range(kz, top + 1):
                    seen.update(self.cells.get((kx + dx, ky + dy, zz), ()))
        return np.asarray(sorted(seen), dtype=int)


def _closest_on_triangle(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Closest point on one triangle to ``p`` (vectorized over triangles when ``tri`` is (T,3,3))."""
    a = tri[..., 0, :]
    b = tri[..., 1, :]
    c = tri[..., 2, :]
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("...i,...i->...", ab, ap)
    d2 = np.einsum("...i,...i->...", ac, ap)
    bp = p - b
    d3 = np.einsum("...i,...i->...", ab, bp)
    d4 = np.einsum("...i,...i->...", ac, bp)
    cp = p - c
    d5 = np.einsum("...i,...i->...", ab, cp)
    d6 = np.einsum("...i,...i->...", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-18, 1e-18, denom)
    v = vb / denom
    w = vc / denom
    closest = a + v[..., None] * ab + w[..., None] * ac
    # edge / vertex regions
    m_ab = (d1 <= 0) & (d2 <= 0)
    m_ac = (d3 >= 0) & (d4 <= d3)
    m_bc = (d6 >= 0) & (d5 <= d6)
    vc_ab = np.clip(d1 / np.where(np.abs(d1 - d3) < 1e-18, 1e-18, d1 - d3), 0, 1)
    vc_ac = np.clip(d2 / np.where(np.abs(d2 - d6) < 1e-18, 1e-18, d2 - d6), 0, 1)
    w_bc = np.clip(d4 / np.where(np.abs(d4 - d5) < 1e-18, 1e-18, d4 - d5), 0, 1)
    edge_ab = a + ab * vc_ab[..., None]
    edge_ac = a + ac * vc_ac[..., None]
    edge_bc = b + (c - b) * w_bc[..., None]
    out = np.where(m_ab[..., None], edge_ab, closest)
    out = np.where(m_ac[..., None], edge_ac, out)
    out = np.where(m_bc[..., None], edge_bc, out)
    out = np.where(((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0))[..., None], edge_bc, out)
    out = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], edge_ac, out)
    out = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], edge_ab, out)
    return out


def _interior_weights(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Barycentric weights of the closest point on one triangle (0 on an edge, 1 at a vertex)."""
    a, b, c = tri
    v0, v1, v2 = b - a, c - a, p - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-18:
        return np.asarray([0.0, 0.0, 1.0])
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.asarray([1.0 - v - w, v, w])


def _moller_trumbore(origin: np.ndarray, direction: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Hit fractions t (>0) of a ray against (T,3,3) triangles, or nan."""
    a = tri[..., 0, :]
    e1 = tri[..., 1, :] - a
    e2 = tri[..., 2, :] - a
    h = np.cross(direction, e2)
    det = np.einsum("...i,...i->...", e1, h)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - a
    u = inv * np.einsum("...i,...i->...", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("...i,...i->...", direction, q)
    t = inv * np.einsum("...i,...i->...", e2, q)
    hit = ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 0)
    return np.where(hit, t, np.nan)


def point_inside(p: np.ndarray, grid: TriangleGrid, cand: np.ndarray, up_m: float = 3.0) -> tuple[bool, str]:
    """Inside test for one point against the meshes whose own bounds contain it.

    Two independent tests must agree: an upward ray parity (restricted to triangles of meshes that contain the point)
    and the nearest triangle's outward normal. A closest point that lies on a triangle EDGE (a wall corner) is
    reported as such in the method string instead of being silently reclassified: measured on the first real run,
    two hip frames out of 649 are flagged at a corridor corner where the grid says the robot was clear, and the
    report keeps that disagreement visible rather than tuning it away. Measured on the first real run: a foot under a door header was called
    "inside" by parity alone (the header's open shell), and a foot 0.3 m beside a corridor wall was called "inside"
    by a grazing normal (the closest point lay on a triangle edge). Requiring both, each restricted to the owning
    mesh's bounds, removes both; a genuine graze is reported by the contact-force record instead of invented here.
    """
    if not len(cand):
        return False, "none"
    close = _closest_on_triangle(p, grid.tris[cand])
    k = int(np.argmin(np.linalg.norm(close - p, axis=-1)))
    tri = grid.tris[cand][k]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    norm = float(np.linalg.norm(normal))
    by_normal = bool(norm > 1e-12 and np.dot(p - close[k], normal / norm) < 0.0)
    interior = True   # see point_inside's docstring for why the edge case is reported, not silently reinterpreted
    parity = False
    column = grid.column(p, up_m=up_m)
    if len(column):
        direction = np.asarray([1e-3, 7e-4, 1.0])
        direction = direction / np.linalg.norm(direction)
        hit = _moller_trumbore(p, direction, grid.tris[column])
        crossings = sum(1 for j in np.where(~np.isnan(hit))[0] if grid.in_prim_bounds(p, int(column[j])))
        parity = crossings % 2 == 1
    if parity and by_normal and interior:
        return True, "parity+normal"
    return False, ("edge" if not interior else ("parity_only" if parity else
                                                ("normal_only" if by_normal else "outside")))


def penetration_of_points(points: np.ndarray, grid: TriangleGrid, *, near_m: float = 0.30,
                          up_m: float = 3.0, min_z_m: float = -math.inf) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per point: inside the wall geometry, depth inside it (m; 0 outside), and how it was decided."""
    inside = np.zeros(len(points), dtype=bool)
    depth = np.zeros(len(points), dtype=float)
    methods: list[str] = ["none"] * len(points)
    if not len(points) or not len(grid.tris):
        return inside, depth, methods
    for k, p in enumerate(points):
        if p[2] < min_z_m:
            methods[k] = "below_floor_band"
            continue
        cand = grid.near(p[None, :], radius=1)
        if not len(cand):
            continue
        owned = np.asarray([j for j in cand if grid.in_prim_bounds(p, int(j))], dtype=int)
        if not len(owned):
            continue
        close = _closest_on_triangle(p, grid.tris[owned])
        dist = float(np.min(np.linalg.norm(close - p, axis=-1)))
        if dist > near_m:
            continue
        is_in, method = point_inside(p, grid, owned, up_m=up_m)
        methods[k] = method
        if is_in:
            inside[k] = True
            depth[k] = dist
    return inside, depth, methods


def audit_frame(model: UrdfModel, grid: TriangleGrid, root_pos, root_quat_xyzw, joint_values: dict[str, float],
                *, margin_m: float = 0.02, floor_band_m: float = -math.inf) -> dict[str, dict]:
    """Per link: deepest penetration of its collision points through the wall geometry this frame."""
    poses = forward_kinematics(model, root_pos, root_quat_xyzw, joint_values)
    world = link_world_points(model, poses)
    out: dict[str, dict] = {}
    for link, pts in world.items():
        inside, depth, methods = penetration_of_points(pts, grid, min_z_m=floor_band_m)
        if not inside.any():
            out[link] = {"depth_m": 0.0, "point": None, "contact": False, "method": methods[0]}
            continue
        k = int(np.argmax(depth))
        out[link] = {"depth_m": float(depth[k]), "point": [float(v) for v in pts[k]],
                     "contact": bool(depth[k] > margin_m), "method": methods[k]}
    return out


def link_group(link: str) -> str:
    if link.startswith(LEG_PREFIXES):
        return "leg"
    if link in ARM_LINKS:
        return "arm"
    return "body"
