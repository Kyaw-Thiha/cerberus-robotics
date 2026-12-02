"""Streaming geometry primitives for the compiler stages.

Every function here works **prim by prim** and never concatenates a whole scene: that is the difference between this
module and ``common/cerberus_worlds/scene_geometry.gather_world_triangles`` (which builds one array of every triangle in
the scene -- the 51.7 M-triangle / 155 M-face failure of session 16). ``gather_world_triangles`` is still the right tool
for one clean merged mesh of a *small* scene; the compiler uses this instead.

Conventions (identical to ``gather_world_triangles``, so the two agree where both run):

* world matrices are USD's row-vector convention (``p' = p @ M``), so ``world = local @ M[:3, :3] + M[3, :3]``;
* winding is flipped when the mesh's ``orientation`` (leftHanded) disagrees with a mirroring transform, so triangle
  normals keep pointing out;
* empty meshes (``points``/``faceVertexCounts``/``faceVertexIndices`` None or zero-length) are skipped and *counted*:
  GRScenes homes have thousands of them, and that count is a manifest number, not a silent filter.

``pxr`` and ``numpy`` are imported inside the functions so this module imports without either (the CLI's ``--dry-run``
path must work on a machine with no USD library).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MeshPrim:
    """One Mesh prim's usable geometry in world metres: ``points`` (N,3) float64, ``tris`` (M,3) int32."""

    path: str
    points: Any
    tris: Any
    skipped: bool = False

    @property
    def n_faces(self) -> int:
        return len(self.tris)


@dataclass
class StreamStats:
    """What a stream touched: the numbers a manifest reports."""

    prims_seen: int = 0
    meshes_seen: int = 0
    meshes_empty: int = 0
    meshes_in_band: int = 0
    faces_in_band: int = 0
    vertices_in_band: int = 0
    prim_tags: dict[str, int] = field(default_factory=dict)

    def add_tag(self, tag: str, faces: int = 0) -> None:
        self.prim_tags[tag] = self.prim_tags.get(tag, 0) + 1
        if faces:
            self.prim_tags[f"{tag}_faces"] = self.prim_tags.get(f"{tag}_faces", 0) + faces

    def to_dict(self) -> dict[str, Any]:
        return {
            "prims_seen": self.prims_seen,
            "meshes_seen": self.meshes_seen,
            "meshes_empty": self.meshes_empty,
            "meshes_in_band": self.meshes_in_band,
            "faces_in_band": self.faces_in_band,
            "vertices_in_band": self.vertices_in_band,
            "prim_tags": dict(sorted(self.prim_tags.items())),
        }


def triangulate_faces(counts, indices):
    """Fan-triangulate a USD polygon mesh -> (M, 3) int32 (re-exported from ``scene_geometry``: one implementation)."""
    from common.cerberus_worlds.scene_geometry import triangulate_faces as _impl

    return _impl(counts, indices)


def world_matrix(prim, xform_cache) -> Any:
    """4x4 local-to-world matrix of ``prim`` (USD row-vector convention)."""
    import numpy as np

    m = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64).reshape(4, 4)
    return m


def mesh_world_geometry(prim, xform_cache) -> tuple[Any, Any] | None:
    """``(points_world, tris)`` in the prim's own units, or None for an unusable mesh (empty or degenerate)."""
    import numpy as np
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if pts is None or counts is None or indices is None or len(pts) == 0 or len(counts) == 0:
        return None
    tris = triangulate_faces(np.asarray(counts), np.asarray(indices))
    if len(tris) == 0:
        return None
    m = world_matrix(prim, xform_cache)
    world = np.asarray(pts, dtype=np.float64) @ m[:3, :3] + m[3, :3]
    if (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (np.linalg.det(m[:3, :3]) < 0):
        tris = tris[:, [0, 2, 1]]
    return world, tris.astype(np.int32)


def local_bounds_world_box(prim, xform_cache) -> tuple[Any, Any] | None:
    """Axis-aligned world box of a mesh's LOCAL extent under its transform, without reading its points.

    Reads ``extent`` when the mesh authors one (GRScenes meshes do not, in general) and otherwise the points'
    min/max; the caller passes this only for the cheap pre-filter, so a missing extent costs one point read.
    """
    import numpy as np
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    extent = mesh.GetExtentAttr().Get()
    if extent is None or len(extent) != 2:
        pts = mesh.GetPointsAttr().Get()
        if pts is None or len(pts) == 0:
            return None
        arr = np.asarray(pts, dtype=np.float64)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
    else:
        lo, hi = np.asarray(extent[0], dtype=np.float64), np.asarray(extent[1], dtype=np.float64)
    m = world_matrix(prim, xform_cache)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    world = corners @ m[:3, :3] + m[3, :3]
    return world.min(axis=0), world.max(axis=0)


def prim_world_bound(stage, prim) -> tuple[Any, Any] | None:
    """World bounding box of any prim via ``UsdGeom.BBoxCache`` (cheap, cached by USD)."""
    import numpy as np
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    try:
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    except Exception:  # noqa: BLE001 - a broken prim must not stop a scan
        return None
    if rng.IsEmpty():
        return None
    return np.asarray(rng.GetMin(), dtype=np.float64), np.asarray(rng.GetMax(), dtype=np.float64)


def iter_mesh_prims(stage, root: str = "/", skip_names: frozenset[str] = frozenset()) -> Iterator[Any]:
    """Every Mesh prim under ``root``, instance proxies included, pruning subtrees named in ``skip_names``."""
    from pxr import Usd, UsdGeom

    start = stage.GetPseudoRoot() if root == "/" else stage.GetPrimAtPath(root)
    if not start or not start.IsValid():
        raise RuntimeError(f"scene root {root!r} not found on the stage")
    prims = iter(Usd.PrimRange(start, Usd.TraverseInstanceProxies()))
    for prim in prims:
        if prim.GetName() in skip_names:
            prims.PruneChildren()
            continue
        if prim.IsA(UsdGeom.Mesh):
            yield prim


def triangle_z_range(tris_z: Any):
    """``(min_z, max_z)`` per triangle from an (M, 3) array of triangle vertex z."""
    import numpy as np

    return np.min(tris_z, axis=1), np.max(tris_z, axis=1)


def triangle_areas(points: Any, tris: Any) -> Any:
    """Area of every triangle (metres^2)."""
    import numpy as np

    tri = np.asarray(points, dtype=np.float64)[np.asarray(tris, dtype=np.int64)]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def compact(points: Any, tris: Any) -> tuple[Any, Any]:
    """Drop vertices no triangle uses (keeps a mesh small after a filter removed most of its faces)."""
    import numpy as np

    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    if len(tris) == 0:
        return points[:0], tris.reshape(0, 3)
    used, inverse = np.unique(tris, return_inverse=True)
    return points[used], inverse.reshape(-1, 3).astype(np.int32)


@dataclass
class DecimationResult:
    """What a decimation did, so a budget overflow is reported with numbers instead of "too heavy"."""

    points: Any
    tris: Any
    faces_in: int
    faces_out: int
    min_area_kept_m2: float
    threshold_applied: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "faces_in": self.faces_in,
            "faces_out": self.faces_out,
            "kept_fraction": round(self.faces_out / max(self.faces_in, 1), 4),
            "min_area_kept_m2": self.min_area_kept_m2,
            "threshold_applied": self.threshold_applied,
        }


def decimate_by_area(points: Any, tris: Any, max_faces: int, *, min_area_m2: float = 0.0) -> DecimationResult:
    """Keep the largest triangles until ``max_faces``, deterministically.

    Deterministic ordering matters: two compiles of the same scene must produce the same package, or the cache key is a
    lie. Ties on area are broken by triangle index, and the kept set is the first ``max_faces`` of the
    ``(area desc, index asc)`` order.

    Rationale for area (not distance or clustering): the consumers rasterise at 5 cm and ray-cast 1500 rays, so a
    triangle smaller than a cell cannot change a cell's occupancy, while a wall quad can. Dropping the smallest
    triangles is therefore the loss that costs the least and is the cheapest to explain.
    """
    import numpy as np

    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    faces_in = len(tris)
    if faces_in == 0:
        return DecimationResult(points[:0], tris.reshape(0, 3), 0, 0, 0.0, False)
    areas = triangle_areas(points, tris)
    order = np.lexsort((np.arange(faces_in), -areas))
    keep = order[: max(1, max_faces)]
    keep = np.sort(keep)  # keep output triangle order stable/readable
    cut_area = float(areas[order[min(max_faces, faces_in) - 1]]) if faces_in > max_faces else 0.0
    kept = tris[keep]
    if min_area_m2 > 0.0:
        big = areas[keep] >= min_area_m2
        kept = kept[big]
        cut_area = max(cut_area, float(min_area_m2))
    out_points, out_tris = compact(points, kept)
    return DecimationResult(out_points, out_tris, faces_in, len(out_tris),
                            round(cut_area, 8), faces_in > max_faces or min_area_m2 > 0.0)


# ---------------------------------------------------------------------------------------------------------
# prim classification (band_geometry's tags)
# ---------------------------------------------------------------------------------------------------------
#: A prim whose horizontal extent is bigger than this is the dataset's BACKDROP, not scene structure. GRScenes ships a
#: ~516 m shell around every scene (measured on the house: bounds +/-258.175 m, and its bottom face at z = -252 m won
#: the floor vote before this rule existed). Real rooms are tens of metres at most. The render layer keeps it -- the
#: renderer needs it -- but the band mesh, the proxies, the grid extent and the floor vote must not.
BACKDROP_MIN_EXTENT_M = 100.0


def is_backdrop(points_min, points_max, limit_m: float = BACKDROP_MIN_EXTENT_M) -> bool:
    """True when a prim's horizontal extent makes it a scene-scale shell rather than an object."""
    return bool(max(points_max[0] - points_min[0], points_max[1] - points_min[1]) > limit_m)


#: Name keywords -> tag. GRScenes prim names are derived from the asset library ("Wall_...", "Cabinet_..."), so the
#: keywords are a strong signal where they fire; geometry decides when they do not. This is a HEURISTIC and the report
#: says so (see ``docs/scene_compiler.md``).
NAME_TAGS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("door",), "door"),
    (("window", "glass"), "window"),
    (("wall", "partition"), "wall"),
    (("floor", "ground", "carpet"), "floor"),
    (("ceiling", "roof"), "ceiling"),
    (("stair", "step", "riser"), "stairs"),
    (("cabinet", "wardrobe", "shelf", "bookcase", "drawer"), "storage"),
    (("table", "desk", "counter", "island", "bed", "sofa", "chair"), "furniture"),
    (("bottle", "cup", "plate", "bowl", "pan", "pot", "book", "box", "can", "jar", "toy", "tray"), "clutter"),
)


def name_tag(path: str) -> str | None:
    """The first name keyword that matches ``path`` (lower-cased), or None."""
    low = path.lower()
    for words, tag in NAME_TAGS:
        if any(w in low for w in words):
            return tag
    return None


def geometry_tag(points: Any, tris: Any, *, floor_z: float, band: tuple[float, float]) -> str:
    """Classify a mesh by its own shape when its name says nothing: floor / wall / high_up / clutter / furniture."""
    import numpy as np

    tri = np.asarray(points, dtype=np.float64)[np.asarray(tris, dtype=np.int64)]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(normal, axis=1)
    total = float(area.sum()) or 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        nz = normal[:, 2] / np.maximum(np.linalg.norm(normal, axis=1), 1e-12)
    up = float(area[nz >= 0.9].sum()) / total
    vertical = float(area[np.abs(nz) <= 0.5].sum()) / total
    zmin = float(tri[:, :, 2].min())
    zmax = float(tri[:, :, 2].max())
    span_xy = tri[:, :, :2].reshape(-1, 2)
    extent = float(max(np.ptp(span_xy[:, 0]), np.ptp(span_xy[:, 1])))
    volume_proxy = extent * extent * max(zmax - zmin, 1e-3)
    if zmin >= floor_z + band[1]:
        return "high_up"
    if up >= 0.6 and abs(zmin - floor_z) <= 0.15 and extent >= 1.0:
        return "floor"
    if vertical >= 0.6 and extent >= 0.5:
        return "wall"
    if volume_proxy <= 0.05:
        return "clutter"
    return "furniture"
