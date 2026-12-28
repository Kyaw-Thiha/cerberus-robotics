"""Fit collision boxes to the X5A finger meshes and write a copy of the fused robot USD."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from common.cerberus_description import go2_arx5_spec as spec

_FINGER_JOINT_BY_LINK = {f.link: name for name, f in spec.ARX5_FINGER_SPECS.items()}


def _mesh_geometry(prim) -> tuple[np.ndarray, np.ndarray]:
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    if np.all(counts == 3):
        faces = indices.reshape(-1, 3)
    else:
        faces = []
        start = 0
        for count in counts:
            fan = indices[start : start + count]
            faces.extend((fan[0], fan[i], fan[i + 1]) for i in range(1, count - 1))
            start += count
        faces = np.asarray(faces, dtype=int)
    return points, faces


def _finger_body_and_collider(stage, link: str):
    from pxr import Usd, UsdGeom, UsdPhysics

    for prim in stage.Traverse():
        if prim.GetName() != link or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        colliders = []
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if not child.IsA(UsdGeom.Mesh) or not child.HasAPI(UsdPhysics.CollisionAPI):
                continue
            enabled = UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get()
            if enabled is not False:
                colliders.append(child)
        if len(colliders) != 1:
            raise ValueError(f"{link}: expected one active mesh collider, found {len(colliders)}")
        return prim, colliders[0]
    raise ValueError(f"{link}: rigid body not found")


def _connected_components(points: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    parent = np.arange(len(points), dtype=int)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for tri in faces:
        a, b, c = find(int(tri[0])), find(int(tri[1])), find(int(tri[2]))
        parent[b] = a
        parent[c] = a
    roots = np.asarray([find(i) for i in range(len(points))])
    components = []
    for root in np.unique(roots):
        mask = np.all(roots[faces] == root, axis=1)
        if mask.any():
            components.append(points[faces[mask]])
    return components


def _group_by_x_overlap(components: list[np.ndarray]) -> list[np.ndarray]:
    entries = sorted(
        ((float(c[:, :, 0].min()), float(c[:, :, 0].max()), c) for c in components),
        key=lambda item: item[0],
    )
    groups: list[dict] = []
    for lo, hi, component in entries:
        if groups and lo < groups[-1]["hi"] - 1e-6:
            groups[-1]["hi"] = max(groups[-1]["hi"], hi)
            groups[-1]["parts"].append(component)
        else:
            groups.append({"hi": hi, "parts": [component]})
    return [np.concatenate(group["parts"], axis=0) for group in groups]


def _slice_bounds(triangles: np.ndarray, axis: int, value: float) -> np.ndarray | None:
    coords = triangles[:, :, axis]
    selected = triangles[(value >= coords.min(1) - 1e-9) & (value <= coords.max(1) + 1e-9)]
    if len(selected) == 0:
        return None
    a, b, c = selected[:, 0], selected[:, 1], selected[:, 2]
    points = []
    for p, q in ((a, b), (b, c), (c, a)):
        dp, dq = p[:, axis] - value, q[:, axis] - value
        cross = ((dp > 1e-10) & (dq < -1e-10)) | ((dp < -1e-10) & (dq > 1e-10))
        if cross.any():
            t = dp[cross] / (dp[cross] - dq[cross])
            points.append(p[cross] + t[:, None] * (q[cross] - p[cross]))
        on = np.abs(dp) < 1e-10
        if on.any():
            points.append(p[on])
    if not points:
        return None
    hit = np.concatenate(points)
    other = [i for i in range(3) if i != axis]
    return np.asarray(
        [
            hit[:, other[0]].min(),
            hit[:, other[0]].max(),
            hit[:, other[1]].min(),
            hit[:, other[1]].max(),
        ],
        dtype=float,
    )


def _flat_tip_barrier(triangles: np.ndarray, inner_sign: int) -> float | None:
    """Start of the constant inner-face plateau at the fingertip, so slices never straddle it."""
    coordinates = np.unique(np.round(triangles[:, :, 0], 9))
    inner_index = 0 if inner_sign < 0 else 1
    hits = []
    for x in coordinates:
        row = _slice_bounds(triangles, 0, float(x))
        if row is not None:
            hits.append((float(x), row[inner_index]))
    if not hits:
        return None
    terminal = hits[-1][1]
    start = len(hits) - 1
    while start > 0 and abs(hits[start - 1][1] - terminal) <= 1e-7:
        start -= 1
    return hits[start][0] if start < len(hits) - 1 else None


def _slice_boxes(
    triangles: np.ndarray, axis: int, gap_m: float, barriers: list[float]
) -> list[tuple[np.ndarray, np.ndarray]]:
    other = [i for i in range(3) if i != axis]
    low, high = triangles[:, :, axis].min(), triangles[:, :, axis].max()
    grid = set(np.round(np.linspace(low, high, 600), 9))
    grid.update(float(x) for x in np.unique(np.round(triangles[:, :, axis], 9)))
    grid.update(round(v, 9) for v in barriers if low < v < high)
    coordinates = np.asarray(sorted(grid))

    cells = []
    for start, end in zip(coordinates[:-1], coordinates[1:]):
        if end - start < 1e-12:
            continue
        samples = [
            _slice_bounds(triangles, axis, start + (end - start) * fraction)
            for fraction in (0.001, 0.5, 0.999)
        ]
        samples = [sample for sample in samples if sample is not None]
        if not samples:
            continue
        array = np.asarray(samples)
        cells.append((start, end, array.min(0), array.max(0)))

    boxes = []
    index = 0
    while index < len(cells):
        start, end, lo, hi = cells[index]
        cursor = index
        while cursor + 1 < len(cells) and abs(cells[cursor + 1][0] - end) < 1e-9:
            next_start = cells[cursor + 1][0]
            if any(abs(next_start - barrier) < 1e-9 for barrier in barriers):
                break
            next_lo = np.minimum(lo, cells[cursor + 1][2])
            next_hi = np.maximum(hi, cells[cursor + 1][3])
            if np.any(next_hi - next_lo > 2.0 * gap_m + 1e-12):
                break
            lo, hi = next_lo, next_hi
            end = cells[cursor + 1][1]
            cursor += 1
        box_min = np.zeros(3)
        box_max = np.zeros(3)
        box_min[axis], box_max[axis] = start, end
        box_min[other[0]], box_max[other[0]] = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
        box_min[other[1]], box_max[other[1]] = 0.5 * (lo[2] + hi[2]), 0.5 * (lo[3] + hi[3])
        boxes.append((box_min, box_max))
        index = cursor + 1
    return boxes


def finger_boxes(stage, gap_m: float = spec.FINGER_COLLIDER_MAX_GAP_M) -> dict[str, list]:
    """Collision boxes (centre, half extents) in each finger link frame, fitted to its collider mesh."""
    from pxr import Usd, UsdGeom

    result: dict[str, list] = {}
    for link, joint in _FINGER_JOINT_BY_LINK.items():
        body, collider = _finger_body_and_collider(stage, link)
        points, faces = _mesh_geometry(collider)
        body_to_world = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        mesh_to_world = UsdGeom.Xformable(collider).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        mesh_to_body = mesh_to_world * body_to_world.GetInverse()
        points = np.asarray(
            [mesh_to_body.Transform(tuple(float(v) for v in point)) for point in points], dtype=float
        )
        components = _connected_components(points, faces)
        origin_y = spec.ARX5_FINGER_JOINT_ORIGINS_LINK6[joint][1]
        inner_sign = -1 if origin_y > 0 else 1

        boxes = []
        for group in _group_by_x_overlap(components):
            extent = group.reshape(-1, 3).max(0) - group.reshape(-1, 3).min(0)
            axis = int(np.argmax(extent))
            if axis != 0:
                # The thin rear crossbar keeps one box; only the long finger body is sliced.
                boxes.append((group.reshape(-1, 3).min(0), group.reshape(-1, 3).max(0)))
                continue
            barrier = _flat_tip_barrier(group, inner_sign)
            boxes.extend(_slice_boxes(group, 0, gap_m, [barrier] if barrier is not None else []))

        boxes.sort(key=lambda item: (round(float(item[0][0]), 9), round(float(item[0][1]), 9)))
        result[link] = [
            (tuple(float(v) for v in (lo + hi) * 0.5), tuple(float(v) for v in (hi - lo) * 0.5))
            for lo, hi in boxes
        ]
    return result


def _prototype_collider(stage, body, link: str, collider):
    instance = body.GetChild(f"{link}_1")
    references = instance.GetMetadata("references") if instance and instance.IsValid() else None
    items = references.GetAddedOrExplicitItems() if references is not None else []
    if items:
        path = items[0].primPath.AppendChild(link)
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            return prim
    return collider


def _copy_collider_settings(old_prim, new_prim) -> None:
    from pxr import Sdf, Usd, UsdShade

    for attr in old_prim.GetAttributes():
        name = attr.GetName()
        if name.startswith("physxCollision:") or name.startswith("physx:"):
            value = attr.Get()
            if value is not None:
                new_prim.CreateAttribute(name, attr.GetTypeName(), False).Set(value)
    for rel in old_prim.GetRelationships():
        name = rel.GetName()
        if name.startswith("material:binding") or name.startswith("physics:collisionGroup"):
            targets = rel.GetTargets()
            if targets:
                if name.startswith("material:binding"):
                    UsdShade.MaterialBindingAPI.Apply(new_prim)
                new_rel = new_prim.CreateRelationship(name, False)
                new_rel.SetTargets(targets)


def build_finger_usd(
    source: str | Path, destination: str | Path, gap_m: float = spec.FINGER_COLLIDER_MAX_GAP_M
) -> dict[str, int]:
    """Copy `source` to `destination`, replacing only the link7/link8 mesh colliders with fitted boxes."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    source = Path(source)
    destination = Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must be different files")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".building" + destination.suffix)
    shutil.copyfile(source, temporary)
    try:
        stage = Usd.Stage.Open(str(temporary))
        if stage is None:
            raise ValueError(f"cannot open {source}")
        boxes_by_link = finger_boxes(stage, gap_m)
        counts = {}
        for link, boxes in boxes_by_link.items():
            body, old_collider = _finger_body_and_collider(stage, link)
            prototype = _prototype_collider(stage, body, link, old_collider)
            UsdPhysics.CollisionAPI(prototype).GetCollisionEnabledAttr().Set(False)
            for child in list(body.GetChildren()):
                if child.GetName().startswith("finger_collider_"):
                    stage.RemovePrim(child.GetPath())
            for index, (center, half) in enumerate(boxes):
                path = body.GetPath().AppendChild(f"finger_collider_{index:02d}")
                cube = UsdGeom.Cube.Define(stage, path)
                cube.CreateSizeAttr(1.0)
                cube.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
                xformable = UsdGeom.Xformable(cube.GetPrim())
                xformable.AddTranslateOp().Set(Gf.Vec3d(*center))
                xformable.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
                xformable.AddScaleOp().Set(Gf.Vec3f(*(2.0 * float(v) for v in half)))
                UsdGeom.Imageable(cube.GetPrim()).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
                collision = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                collision.CreateCollisionEnabledAttr(True)
                _copy_collider_settings(old_collider, cube.GetPrim())
            counts[link] = len(boxes)
        stage.Save()
        del stage
        os.replace(temporary, destination)
        return counts
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
