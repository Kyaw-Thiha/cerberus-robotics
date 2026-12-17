import json
from pathlib import Path

import check_scene_assets as chk
import pytest


def test_tree_summary_counts_files_and_bytes(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.usd").write_bytes(b"12345")
    (tmp_path / "y.mdl").write_bytes(b"123")
    out = chk.tree_summary(tmp_path)
    assert out["files"] == 2
    assert out["bytes"] == 8
    assert chk.tree_summary(tmp_path / "missing")["files"] == 0


class _Asset:
    def __init__(self, path):
        self.path = path


class _Deps:
    def __init__(self, paths):
        self.unresolvedAssets = [_Asset(p) for p in paths]


def test_unresolved_reports_groups_by_extension():
    out = chk.unresolved_reports(_Deps(["k/tex_a.png", "k/tex_b.png", "k/m.mdl", "noext"]))
    assert out["count"] == 4
    assert out["by_extension"] == {"<none>": 1, ".mdl": 1, ".png": 2}
    assert out["sample"] == sorted(["k/tex_a.png", "k/tex_b.png", "k/m.mdl", "noext"])


def _write_scene(root: Path, scene_id="S1_usd", category="commercial"):
    folder = root / "grscenes" / category / "scenes" / scene_id
    folder.mkdir(parents=True)
    (folder / "start_result_navigation.usd").write_text("#usda 1.0\n")
    return folder


def _args(monkeypatch, scene_root, extra=(), dry_run=False):
    import argparse

    return argparse.Namespace(scene="grscenes:S1_usd", scenes_root=str(scene_root), extra_usd=list(extra),
                              out=None, dry_run=dry_run, max_triangles=chk.MAX_TRIANGLES,
                              max_proxy_faces=chk.MAX_PROXY_FACES)


def test_check_flags_an_empty_models_tree(monkeypatch, tmp_path):
    folder = _write_scene(tmp_path)
    (tmp_path / "grscenes" / "commercial" / "Materials").mkdir(parents=True)
    (tmp_path / "grscenes" / "commercial" / "Materials" / "m.mdl").write_text("x")
    monkeypatch.setattr(chk, "usd_closure", lambda p: {"usd": str(p), "layers": 1, "assets": 0,
                                                       "unresolved": {"count": 0, "by_extension": {}, "sample": []}})
    report = chk.check(_args(monkeypatch, tmp_path))
    assert report["passed"] is False
    assert any("models/ tree is EMPTY" in p for p in report["problems"])
    assert str(folder) == report["folder"]


def test_check_flags_unresolved_assets_and_zero_occupancy(monkeypatch, tmp_path):
    folder = _write_scene(tmp_path)
    cat = tmp_path / "grscenes" / "commercial"
    (cat / "Materials").mkdir()
    (cat / "Materials" / "m.mdl").write_text("x")
    (cat / "models").mkdir()
    (cat / "models" / "instance.usd").write_text("x")
    monkeypatch.setattr(chk, "usd_closure", lambda p: {"usd": str(p), "layers": 2, "assets": 9,
                                                       "unresolved": {"count": 3, "by_extension": {".png": 3},
                                                                      "sample": ["a.png"]}})
    monkeypatch.setattr(chk, "occupancy_summary", lambda f: {"path": "x", "free_fraction": 0.0, "shape": [1, 1]})
    report = chk.check(_args(monkeypatch, tmp_path))
    assert report["passed"] is False
    assert "3 USD asset path(s) do not resolve" in " ".join(report["problems"])
    assert any("free_fraction" in p for p in report["problems"])


def test_check_passes_a_complete_tree(monkeypatch, tmp_path):
    _write_scene(tmp_path)
    cat = tmp_path / "grscenes" / "commercial"
    (cat / "Materials").mkdir()
    (cat / "Materials" / "m.mdl").write_text("x")
    (cat / "models").mkdir()
    (cat / "models" / "instance.usd").write_text("x")
    monkeypatch.setattr(chk, "usd_closure", lambda p: {"usd": str(p), "layers": 2, "assets": 9,
                                                       "unresolved": {"count": 0, "by_extension": {}, "sample": []}})
    monkeypatch.setattr(chk, "occupancy_summary", lambda f: {"path": "x", "free_fraction": 0.42, "shape": [1, 1]})
    report = chk.check(_args(monkeypatch, tmp_path))
    assert report["passed"] is True
    assert report["problems"] == []


def test_cli_dry_run_needs_no_pxr(tmp_path, capsys):
    _write_scene(tmp_path)
    assert chk.main(["--scene", "grscenes:S1_usd", "--scenes-root", str(tmp_path), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["folder"].endswith("S1_usd")


def test_main_returns_one_on_failure(monkeypatch, tmp_path, capsys):
    _write_scene(tmp_path)
    monkeypatch.setattr(chk, "check", lambda args: {"passed": False, "problems": ["x"]})
    args = _args(monkeypatch, tmp_path)
    monkeypatch.setattr("argparse.ArgumentParser.parse_args", lambda self, argv=None: args)
    assert chk.main([]) == 1


@pytest.mark.parametrize("free_fraction,ok", [(0.0, False), (0.0499, False), (0.05, True), (0.4153, True)])
def test_free_fraction_threshold(free_fraction, ok):
    assert (free_fraction >= chk.MIN_FREE_FRACTION) is ok


def test_heavy_scene_is_flagged(monkeypatch, tmp_path):
    _write_scene(tmp_path)
    cat = tmp_path / "grscenes" / "commercial"
    (cat / "Materials").mkdir()
    (cat / "Materials" / "m.mdl").write_text("x")
    (cat / "models").mkdir()
    (cat / "models" / "instance.usd").write_text("x")
    monkeypatch.setattr(chk, "usd_closure", lambda p: {"usd": str(p), "layers": 2, "assets": 9,
                                                       "unresolved": {"count": 0, "by_extension": {}, "sample": []},
                                                       "mesh_prims": 25700, "triangles": 51_700_000})
    scene_dir = tmp_path / "grscenes" / "commercial" / "scenes" / "S1_usd"
    (scene_dir / "scan_proxy.usd").write_text("#usda 1.0\n")
    monkeypatch.setattr(chk, "proxy_faces", lambda p: 155_000_000)
    monkeypatch.setattr(chk, "occupancy_summary", lambda f: None)
    report = chk.check(_args(monkeypatch, tmp_path))
    assert report["passed"] is False
    joined = " ".join(report["problems"])
    assert "HEAVY" in joined and "51,700,000 triangles" in joined
    assert "155,000,000 faces" in joined


def test_light_scene_is_not_flagged(monkeypatch, tmp_path):
    _write_scene(tmp_path)
    cat = tmp_path / "grscenes" / "commercial"
    (cat / "Materials").mkdir()
    (cat / "Materials" / "m.mdl").write_text("x")
    (cat / "models").mkdir()
    (cat / "models" / "instance.usd").write_text("x")
    monkeypatch.setattr(chk, "usd_closure", lambda p: {"usd": str(p), "layers": 2, "assets": 9,
                                                       "unresolved": {"count": 0, "by_extension": {}, "sample": []},
                                                       "mesh_prims": 900, "triangles": 3_000_000})
    monkeypatch.setattr(chk, "proxy_faces", lambda p: 4_000_000)
    monkeypatch.setattr(chk, "occupancy_summary", lambda f: {"path": "x", "free_fraction": 0.5, "shape": [1, 1]})
    assert chk.check(_args(monkeypatch, tmp_path))["passed"] is True


def test_unresolved_reports_accepts_plain_list_and_tuple_dependency_result(monkeypatch):
    import sys
    import types

    out = chk.unresolved_reports([_Asset("k/tex_a.png")])
    assert out == {"count": 1, "by_extension": {".png": 1}, "sample": ["k/tex_a.png"]}

    class _FakeUsdUtils:
        @staticmethod
        def ComputeAllDependencies(path):
            assert path == "scene.usd"
            return ([_Asset("layer.usd")], [_Asset("a.png"), _Asset("b.mdl")], [])

    fake_pxr = types.ModuleType("pxr")
    fake_pxr.UsdUtils = _FakeUsdUtils
    monkeypatch.setitem(sys.modules, "pxr", fake_pxr)
    monkeypatch.setattr(chk, "geometry_weight", lambda p: {"mesh_prims": 7, "triangles": 42})
    report = chk.usd_closure(Path("scene.usd"))
    assert report["layers"] == 1 and report["assets"] == 2
    assert report["mesh_prims"] == 7 and report["triangles"] == 42
    assert report["unresolved"] == {"count": 0, "by_extension": {}, "sample": []}


def test_geometry_weight_and_proxy_faces_are_reported_not_crashing(tmp_path):
    # real pxr on a trivial USD when available; otherwise the empty-file path must still answer zeros
    usd = tmp_path / "empty.usd"
    usd.write_text("#usda 1.0\n")
    pytest.importorskip("pxr")
    w = chk.geometry_weight(usd)
    assert w["mesh_prims"] == 0 and w["triangles"] == 0
    assert chk.proxy_faces(usd) == 0
