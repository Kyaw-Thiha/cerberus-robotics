"""Cache keys, ``.done`` markers and budget guards: the parts that decide what re-runs and what aborts."""

from __future__ import annotations

import json

import pytest

from common.cerberus_worlds.compiler.budget import Budget, BudgetExceeded, StageGuard
from common.cerberus_worlds.compiler.cache import (
    MARKER_SUFFIX,
    StageCache,
    source_fingerprint,
    stage_key,
)


def _key(**over):
    base = {"compiler_version": "1.0.0", "profile_hash": "p", "source_hash": "s", "stage": "inspect"}
    base.update(over)
    return stage_key(**base)


def test_stage_key_changes_with_every_input_that_matters():
    base = _key()
    assert base == _key()  # deterministic
    assert base != _key(profile_hash="p2")
    assert base != _key(source_hash="s2")
    assert base != _key(compiler_version="2.0.0")
    assert base != _key(stage="proxies")
    assert base != _key(upstream_keys={"band_geometry": "k1"})
    assert base != _key(options={"lite": True})


def test_source_fingerprint_hashes_content_not_names(tmp_path):
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "start_result_navigation.usd").write_text("#usda 1.0\n")
    first, records = source_fingerprint(scene)
    assert [r["name"] for r in records] == ["start_result_navigation.usd"]
    assert len(first) == 32

    (scene / "start_result_navigation.usd").write_text("#usda 1.0\n# changed\n")
    second, _ = source_fingerprint(scene)
    assert second != first

    (scene / "metadata.json").write_text("{}\n")
    third, records = source_fingerprint(scene)
    assert third != second
    assert len(records) == 2


def test_source_fingerprint_of_a_missing_folder_is_stable(tmp_path):
    assert source_fingerprint(tmp_path / "nope")[0] == source_fingerprint(tmp_path / "nope")[0]


def test_stage_cache_marks_writes_and_clears(tmp_path):
    cache = StageCache(tmp_path)
    (tmp_path / "occupancy.npz").write_bytes(b"x")
    assert not cache.is_fresh("occupancy", "k1")
    cache.write("occupancy", "k1", {"result": {"status": "ok", "seconds": 1.0}})
    assert cache.is_fresh("occupancy", "k1")
    assert not cache.is_fresh("occupancy", "k2")
    assert cache.read("occupancy")["result"]["status"] == "ok"

    cache.clear("occupancy", products=("occupancy.npz",))
    assert not cache.is_fresh("occupancy", "k1")
    assert not (tmp_path / "occupancy.npz").exists()


def test_a_half_written_marker_is_treated_as_missing(tmp_path):
    cache = StageCache(tmp_path)
    cache.dir.mkdir(parents=True)
    cache.marker_path("inspect").write_text('{"key": "k1", "res')
    assert cache.read("inspect") is None
    assert not cache.is_fresh("inspect", "k1")


def test_cache_clear_all_leaves_products_alone(tmp_path):
    cache = StageCache(tmp_path)
    (tmp_path / "bands").mkdir()
    cache.write("a", "k", {})
    cache.write("b", "k", {})
    cache.clear_all()
    assert cache.read("a") is None and cache.read("b") is None
    assert (tmp_path / "bands").is_dir()


def test_budget_face_limits_come_from_the_profile_names():
    budget = Budget(face_limits={"max_depth_proxy_faces": 10, "max_band_faces": 20})
    assert budget.face_limit("depth_proxy") == 10
    assert budget.face_limit("max_band_faces") == 20
    with pytest.raises(KeyError):
        budget.face_limit("collision")


def test_stage_guard_aborts_when_the_ram_budget_is_impossible():
    guard = StageGuard("band_geometry", Budget(max_peak_ram_gb=0.000001, max_stage_seconds=0.0, sample_interval_s=0.0),
                       where="/World/Shelf")
    with pytest.raises(BudgetExceeded) as exc:
        _ballast = bytearray(80 * 1024 * 1024)  # 80 MiB, well over a 1 KiB budget
        del _ballast
        guard.checkpoint()
    message = str(exc.value)
    assert "band_geometry" in message and "peak RSS" in message and "/World/Shelf" in message


def test_stage_guard_aborts_on_the_wall_clock():
    guard = StageGuard("proxies", Budget(max_peak_ram_gb=0.0, max_stage_seconds=0.000001, sample_interval_s=0.0))
    with pytest.raises(BudgetExceeded, match="wall clock"):
        guard.checkpoint()


def test_stage_guard_reports_a_peak_and_keeps_the_last_location():
    guard = StageGuard("inspect", Budget(max_peak_ram_gb=0.0, max_stage_seconds=0.0, sample_interval_s=0.0))
    guard.set_where("/World/A")
    guard.checkpoint()
    guard.set_where("/World/B")
    guard.checkpoint()
    assert guard.where == "/World/B"
    assert guard.peak_mib > 0.0
    assert guard.checks >= 2


def test_budget_exceeded_message_is_a_measurement():
    with pytest.raises(BudgetExceeded) as exc:
        raise BudgetExceeded("band_geometry", "band faces", 9.7e6, 8.0e6, "faces", "/World/Floor")
    text = str(exc.value)
    assert "9,700,000.0 faces" in text and "8,000,000.0 faces" in text and "/World/Floor" in text


def test_pipeline_writes_one_marker_per_successful_stage(tmp_path):
    cache = StageCache(tmp_path)
    cache.write("fetch_check", "k", {"result": {"status": "ok"}})
    markers = sorted(p.name for p in cache.dir.glob(f"*{MARKER_SUFFIX}"))
    assert markers == ["fetch_check.done"]
    assert json.loads(cache.marker_path("fetch_check").read_text())["key"] == "k"
