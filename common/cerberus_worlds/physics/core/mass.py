"""Mass from volume x density. ASSIGNED, not measured: see docs/physics_binder.md.

The volume is a triangle-sum over the mesh, so it is only as good as the mesh being closed; a hole makes it wrong.
That is acceptable for a manipulation scene whose masses are assigned by category anyway, and the payload clamp keeps
a bad estimate from producing an unpickable boulder.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _triangles(counts: Sequence[int], indices: Sequence[int]) -> Iterable[tuple[int, int, int]]:
    offset = 0
    for count in counts:
        count = int(count)
        if count < 3:
            offset += count
            continue
        first = int(indices[offset])
        for k in range(1, count - 1):
            yield first, int(indices[offset + k]), int(indices[offset + k + 1])
        offset += count


def volume_from_polygons(
    points: Sequence[Sequence[float]],
    face_vertex_counts: Sequence[int],
    face_vertex_indices: Sequence[int],
) -> float:
    """Absolute enclosed volume in the points' units (fan-triangulated polygons, signed-tetra sum)."""
    total = 0.0
    for i, j, k in _triangles(face_vertex_counts, face_vertex_indices):
        a = points[i]
        b = points[j]
        c = points[k]
        total += _dot(a, _cross(b, c))
    return abs(total) / 6.0


def estimate_mass(
    volume_m3: float,
    category: str,
    catalog: dict,
    payload_clamp_kg: float,
) -> dict:
    """Mass = volume x density, category override, clamped to the payload limit.

    Returns the numbers the overlay and the table record, including whether the clamp fired.
    """
    defaults = catalog.get("defaults", {})
    entry = catalog.get("categories", {}).get(category, {})
    density = float(entry.get("density_kg_m3", defaults.get("density_kg_m3", 400.0)))
    raw = max(0.0, float(volume_m3)) * density
    mass = min(raw, float(payload_clamp_kg))
    return {
        "volume_m3": round(max(0.0, float(volume_m3)), 9),
        "density_kg_m3": density,
        "mass_unclamped_kg": round(raw, 6),
        "mass_kg": round(max(mass, 1e-4), 6),
        "clamped": bool(raw > payload_clamp_kg),
        "payload_clamp_kg": float(payload_clamp_kg),
    }
