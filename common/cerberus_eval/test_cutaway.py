"""The dollhouse ceiling rule is pure: named ceilings and high, wide slabs are hidden; furniture never is."""

from __future__ import annotations

from common.cerberus_eval.cutaway import PrimBox, is_ceiling_name, select_ceiling


def _box(path, z_min, z_max, area=12.0, type_name="Mesh"):
    return PrimBox(path, type_name, z_min, z_max, area)


def test_named_ceiling_is_selected_regardless_of_height():
    assert is_ceiling_name("/World/Room_1/Ceiling_04")
    assert select_ceiling([_box("/World/Room_1/Ceiling_04", 2.6, 2.7)]) == ["/World/Room_1/Ceiling_04"]


def test_high_wide_slab_is_selected_when_unnamed():
    assert select_ceiling([_box("/World/Mesh_918", 2.45, 2.55, area=20.0)]) == ["/World/Mesh_918"]


def test_furniture_and_low_slabs_are_kept():
    assert select_ceiling([_box("/World/Kitchen/table_top", 0.72, 0.75, area=1.6),
                           _box("/World/shelf_upper", 1.9, 2.1, area=0.8),
                           _box("/World/wall_3", 0.0, 2.7, area=9.0)]) == []


def test_non_mesh_is_never_hidden():
    assert select_ceiling([_box("/World/Ceiling_group", 2.6, 2.7, type_name="Xform")]) == []


def test_dollhouse_preset_rides_above_the_walls_and_rejects_typos():
    from common.cerberus_eval.camera_rig import DOLLHOUSE_CANDIDATES, DEFAULT_CANDIDATES, preset_candidates

    assert preset_candidates("dollhouse") is DOLLHOUSE_CANDIDATES
    assert preset_candidates("chase") is DEFAULT_CANDIDATES
    assert min(c.height_m for c in DOLLHOUSE_CANDIDATES) >= 2.4
    try:
        preset_candidates("dollhose")
    except KeyError as exc:
        assert "unknown camera preset" in str(exc)
    else:
        raise AssertionError("a misspelt preset must not fall back silently")
