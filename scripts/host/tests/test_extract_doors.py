import extract_doors as ed
import yaml


def test_unit_axis_is_the_thin_horizontal_side():
    assert ed.unit_axis(0.9, 0.05) == ((0.0, 1.0), 0.9, 0.05)  # wide in x -> normal is +y
    assert ed.unit_axis(0.04, 0.8) == ((1.0, 0.0), 0.8, 0.04)
    assert ed.unit_axis(0.7, 0.7)[1] == 0.7


def test_degenerate_box_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        ed.unit_axis(0.0, 0.0)


def test_door_record_from_a_box():
    prim = {
        "path": "/World/Instance/BaseAnimation/door/model_abc_0",
        "bounds_min": [1.0, 2.0, 0.0],
        "bounds_max": [1.9, 2.05, 2.1],
        "joints": ["/World/Instance/BaseAnimation/door/RevoluteJoint"],
    }
    rec = ed.door_record(prim)
    assert rec["id"] == "door_model_abc_0"
    assert rec["center_xy"] == [1.45, 2.025]
    assert rec["normal"] == [0.0, 1.0]
    assert rec["width_m"] == 0.9
    assert rec["thickness_m"] == 0.05
    assert rec["height_m"] == 2.1
    assert rec["passable"] is True
    assert rec["joint"] == "/World/Instance/BaseAnimation/door/RevoluteJoint"


def test_narrow_panel_is_reported_but_not_passable():
    prim = {"path": "/World/cabinet/door/x", "bounds_min": [0, 0, 0], "bounds_max": [0.3, 0.02, 0.6], "joints": []}
    rec = ed.door_record(prim)
    assert rec["passable"] is False
    assert rec["joint"] is None


def test_unique_ids_disambiguate_repeats():
    recs = [{"id": "door_a"}, {"id": "door_a"}, {"id": "door_b"}]
    out = ed.unique_ids(recs)
    assert [r["id"] for r in out] == ["door_a", "door_a_2", "door_b"]


def test_document_round_trips_through_yaml(tmp_path):
    recs = [{"id": "d1", "center_xy": [0.0, 1.0], "normal": [1.0, 0.0], "width_m": 0.9, "thickness_m": 0.05,
             "height_m": 2.0, "bbox": [[0, 1, 0], [1, 2, 2]], "joint": None, "passable": True}]
    doc = ed.document(tmp_path / "s.usd", recs)
    path = tmp_path / "doors.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    back = yaml.safe_load(path.read_text())
    assert back["count"] == 1
    assert back["passable_count"] == 1
    assert back["doors"][0]["center_xy"] == [0.0, 1.0]
    assert back["schema_version"] == ed.SCHEMA_VERSION
