"""Rules that need no USD: caps, mass, shape decisions, adapters' naming."

These run anywhere (CI included). The USD tests are in test_physics_binder.py and skip without usd-core.
"""

from __future__ import annotations

from common.cerberus_worlds.physics.adapters.grscenes import category_from_path
from common.cerberus_worlds.physics.core.mass import estimate_mass, volume_from_polygons
from common.cerberus_worlds.physics.core.shapes import decide_shape
from common.cerberus_worlds.physics.core.targets import Limits, Target, apply_limits

CATALOG = {
    "defaults": {"density_kg_m3": 400.0, "static_friction": 0.6, "dynamic_friction": 0.5},
    "categories": {"cup": {"density_kg_m3": 1000.0, "collider_hint": "convexDecomposition"}},
}


def test_volume_of_unit_cube():
    points = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    counts = [4, 4, 4, 4, 4, 4]
    indices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    assert abs(volume_from_polygons(points, counts, indices) - 1.0) < 1e-9


def test_mass_clamp_fires():
    info = estimate_mass(1.0, "cup", CATALOG, payload_clamp_kg=2.0)
    assert info["clamped"] is True
    assert info["mass_kg"] == 2.0
    assert info["mass_unclamped_kg"] == 1000.0


def test_mass_uses_category_density():
    info = estimate_mass(0.0005, "cup", CATALOG, payload_clamp_kg=2.0)
    assert abs(info["mass_kg"] - 0.5) < 1e-9


def test_shape_category_hint_wins():
    decision = decide_shape("cup", (0.1, 0.1, 0.12), 0.9, {}, CATALOG)
    assert decision.approximation == "convexDecomposition"


def test_shape_falls_back_to_fill_ratio():
    boxy = decide_shape("widget", (0.1, 0.1, 0.1), 0.8, {}, {})
    assert boxy.approximation == "box"
    hollow = decide_shape("widget", (0.1, 0.1, 0.1), 0.05, {}, {})
    assert hollow.approximation == "convexDecomposition"


def test_limits_cap_per_category_and_total():
    targets = [Target(f"/Root/{i}/bottle", "bottle") for i in range(5)]
    targets += [Target(f"/Root/{i}/cup", "cup") for i in range(3)]
    limits = Limits(max_targets=6, max_colliders=100, per_category_cap={"bottle": 2}, default_category_cap=5)
    kept, report = apply_limits(targets, limits)
    assert report["kept"] == 5
    assert report["dropped_by_category_cap"] == {"bottle": 3}
    assert len([t for t in kept if t.category == "bottle"]) == 2


def test_limits_are_deterministic():
    targets = [Target(f"/Root/{i}", "cup") for i in [3, 1, 2]]
    kept, _ = apply_limits(targets, Limits(max_targets=2, default_category_cap=10))
    assert [t.prim_path for t in kept] == ["/Root/1", "/Root/2"]


def test_grscenes_category_from_path():
    assert category_from_path("/Root/Meshes/Furnitures/cup/model_abc_0") == "cup"
    assert category_from_path("/Root/Meshes/BaseAnimation/cabinet/model_abc_0") == "cabinet"
    assert category_from_path("/Root/Meshes/Animation/pot/model_abc_0") == "pot"
