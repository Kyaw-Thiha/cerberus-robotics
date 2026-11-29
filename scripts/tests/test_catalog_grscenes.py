import argparse
import json

import catalog_grscenes as cat
import fetch_grscenes_to_r2 as fetch


def test_model_kind_reads_the_kind_segment():
    assert cat.model_kind("models/layout/articulated/window/3520c3/instance.usd") == "window"
    assert cat.model_kind("models/object/others/desk/abc/instance.usd") == "desk"
    assert cat.model_kind("Materials/Textures/a_normal.png") is None
    assert cat.model_kind("models/instance.usd") is None


def test_kind_histogram_counts_instances_most_common_first():
    paths = [
        "models/layout/articulated/window/a/instance.usd",
        "models/layout/articulated/door/b/instance.usd",
        "models/object/others/desk/c/instance.usd",
        "models/object/others/desk/d/instance.usd",
        "Materials/Textures/x.png",
    ]
    assert cat.kind_histogram(paths) == {"desk": 2, "window": 1, "door": 1}
    assert list(cat.kind_histogram(paths)) == ["desk", "window", "door"]


def test_catalog_reports_every_scene_with_its_kinds(tmp_path, monkeypatch):
    members = [
        fetch.Member("c/scenes/A_usd/start_result_navigation.usd", 1200),
        fetch.Member("c/scenes/B_usd/start_result_raw.usd", 800),
        fetch.Member("c/scenes/A_usd/metadata.json", 10),
        fetch.Member("c/scenes/B_usd/metadata.json", 10),
    ]
    meta = {
        "A_usd": {"models": ["models/object/others/shelf/x/instance.usd"], "materials": ["m1", "m2"]},
        "B_usd": {
            "models": ["models/object/others/shelf/y/instance.usd", "models/object/others/desk/z/instance.usd"],
            "materials": [],
        },
    }
    monkeypatch.setattr(fetch, "fetch_hf_info", lambda **_: {"sha": "deadbeef", "sizes": {}})
    monkeypatch.setattr(fetch, "open_archive", lambda *a, **k: object())
    monkeypatch.setattr(fetch, "list_members", lambda arc: members)
    monkeypatch.setattr(fetch, "extract_needed", lambda *a, **k: 0)
    monkeypatch.setattr(fetch, "read_scene_metadata", lambda d, root, sid: meta[sid])

    args = argparse.Namespace(category="commercial", stage=str(tmp_path))
    rows = cat.catalog(args)
    assert [r["scene_id"] for r in rows] == ["B_usd", "A_usd"]  # smallest navigation usd first
    assert rows[0]["navigation_usd_bytes"] == 800
    assert rows[0]["kinds"] == {"desk": 1, "shelf": 1}
    assert rows[1]["materials"] == 2


def test_cli_writes_json(monkeypatch, tmp_path, capsys):
    rows = [{"scene_id": "A_usd", "navigation_usd_bytes": 5, "model_instances": 1, "materials": 0,
             "kinds": {"desk": 1}}]
    monkeypatch.setattr(cat, "catalog", lambda args: rows)
    monkeypatch.setattr("pod_guard.require_pod", lambda who: None)
    out = tmp_path / "c.json"
    assert cat.main(["--out", str(out), "--stage", str(tmp_path)]) == 0
    assert json.loads(out.read_text()) == rows
    assert "A_usd" in capsys.readouterr().out
