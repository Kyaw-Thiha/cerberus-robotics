"""The wall-collider selection rule (stage-free)."""

from __future__ import annotations

from scripts.host.author_wall_colliders import is_wall_mesh


def test_wall_mesh_is_selected():
    assert is_wall_mesh("/Scene/Meshes/walls/wall_12", "Mesh")


def test_non_mesh_is_not_selected():
    assert not is_wall_mesh("/Scene/Meshes/walls/wall_12", "Xform")


def test_inactive_door_panel_is_skipped():
    assert not is_wall_mesh("/Scene/Meshes/walls/wall_12", "Mesh", active=False)


def test_door_and_window_prims_are_skipped():
    assert not is_wall_mesh("/Scene/Meshes/walls/door_frame", "Mesh")
    assert not is_wall_mesh("/Scene/Meshes/walls/window_3", "Mesh")


def test_floor_and_furniture_are_skipped():
    assert not is_wall_mesh("/Scene/Meshes/floor/floor_0", "Mesh")
    assert not is_wall_mesh("/Scene/Meshes/furnitures/sofa", "Mesh")
