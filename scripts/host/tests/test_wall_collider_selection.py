"""The wall-collider selection rule (stage-free)."""

from __future__ import annotations

from scripts.host.author_wall_colliders import is_wall_mesh


def test_wall_mesh_is_selected():
    assert is_wall_mesh("/Scene/Meshes/walls/wall_12", "Mesh")


def test_non_mesh_is_not_selected():
    assert not is_wall_mesh("/Scene/Meshes/walls/wall_12", "Xform")


def test_inactive_door_panel_is_skipped():
    assert not is_wall_mesh("/Scene/Meshes/walls/wall_12", "Mesh", active=False)


def test_door_and_window_panels_are_skipped():
    assert not is_wall_mesh("/Scene/Meshes/walls/door_3/panel", "Mesh")
    assert not is_wall_mesh("/Scene/Meshes/walls/window_3/glass", "Mesh")
    assert not is_wall_mesh("/Scene/Meshes/walls/door_handle", "Mesh")


def test_door_jamb_and_frame_prims_get_colliders():
    # session 16 item 3: thin jambs were the blind spot of the grid-derived cuboids, so they are structure
    assert is_wall_mesh("/Scene/Meshes/walls/door_frame", "Mesh")
    assert is_wall_mesh("/Scene/Meshes/doors/door_3/jamb_left", "Mesh")
    assert is_wall_mesh("/Scene/Meshes/doors/door_3/casing", "Mesh")


def test_floor_and_furniture_are_skipped():
    assert not is_wall_mesh("/Scene/Meshes/floor/floor_0", "Mesh")
    assert not is_wall_mesh("/Scene/Meshes/furnitures/sofa", "Mesh")
