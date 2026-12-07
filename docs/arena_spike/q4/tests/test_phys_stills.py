"""Tests for ``q4_stills.StillsRecorder``: the three labels, lazy cameras, and every failure contained.

The hard rule is CONTRACT 3.5: a still must never cost a trial. So each failure mode below (a raising camera, a
missing PNG writer, a failing render, an empty frame) must return ``{"ok": False, ...}`` and leave the recorder
usable. The success path writes real PNGs through the real writer (Pillow is installed on this laptop).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
for _p in (REPO, REPO / "docs/arena_spike/q4", REPO / "docs/arena_spike/q3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import q4_stills


class FakeSim:
    def __init__(self, fail: bool = False):
        self.calls = 0
        self.fail = fail

    def render(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("RTX out of memory")


class FakeEnv:
    def __init__(self, render_fail: bool = False):
        self.sim = FakeSim(render_fail)


class FakeRig:
    def __init__(self, fail: bool = False, empty: bool = False):
        self.calls = 0
        self.fail = fail
        self.empty = empty

    def capture(self, name="work"):
        self.calls += 1
        if self.fail:
            raise MemoryError("CUDA out of memory (fake)")
        if self.empty:
            return np.zeros((0, 0, 3), dtype=np.uint8)
        return np.full((18, 32, 3), 128, dtype=np.uint8)


def factory(rig):
    created = {"n": 0}

    def make(env, width, height):
        created["n"] += 1
        return rig

    return make, created


def test_success_writes_the_three_expected_pngs(tmp_path):
    rig = FakeRig()
    make, created = factory(rig)
    env = FakeEnv()
    rec = q4_stills.StillsRecorder(env, tmp_path, attempt=7, rig_factory=make)
    for label in q4_stills.LABELS:
        result = rec.capture(label)
        assert result["ok"], result
        assert Path(result["path"]).is_file()
        assert Path(result["path"]).name == f"attempt_07_{label}.png"
    assert created["n"] == 1, "cameras are created once, lazily"
    assert rig.calls == 3
    assert env.sim.calls == 3, "render before each capture, like the recorder"
    assert rec.summary()["ok"], rec.summary()


def test_camera_is_created_lazily_only_on_first_capture(tmp_path):
    make, created = factory(FakeRig())
    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=1, rig_factory=make)
    assert created["n"] == 0 and rec.camera_created is False
    rec.capture("pregrasp")
    assert created["n"] == 1 and rec.camera_created is True


def test_disabled_recorder_captures_nothing_and_creates_no_camera(tmp_path):
    make, created = factory(FakeRig())
    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=2, enabled=False, rig_factory=make)
    result = rec.capture("pregrasp")
    assert result["ok"] is False and result.get("skipped") is True
    assert created["n"] == 0 and rec.camera_created is False
    assert not (tmp_path / "stills").exists()


def test_raising_camera_is_contained_and_reported(tmp_path):
    make, _ = factory(FakeRig(fail=True))
    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=3, rig_factory=make)
    result = rec.capture("close_end")
    assert result["ok"] is False
    assert "MemoryError" in result["error"]
    assert rec.camera_error and "MemoryError" in rec.camera_error
    assert rec.summary()["ok"] is False
    # and a later capture must still be attempted, never raise
    assert rec.capture("lift_top")["ok"] is False


def test_missing_png_writer_is_contained(tmp_path, monkeypatch):
    def refuse(path, frame):
        raise ImportError("no imageio and no Pillow (fake)")

    monkeypatch.setattr(q4_stills, "_write_png", refuse)
    make, _ = factory(FakeRig())
    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=4, rig_factory=make)
    result = rec.capture("pregrasp")
    assert result["ok"] is False and "ImportError" in result["error"]
    assert any("ImportError" in item["error"] for item in rec.errors)


def test_failing_render_does_not_stop_the_capture(tmp_path):
    make, _ = factory(FakeRig())
    rec = q4_stills.StillsRecorder(FakeEnv(render_fail=True), tmp_path, attempt=5, rig_factory=make)
    result = rec.capture("pregrasp")
    assert result["ok"] is True
    assert "render" in (rec.camera_error or "")
    assert Path(result["path"]).is_file()


def test_empty_frame_is_an_error_not_a_png(tmp_path):
    make, _ = factory(FakeRig(empty=True))
    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=6, rig_factory=make)
    result = rec.capture("lift_top")
    assert result["ok"] is False and "empty frame" in result["error"]
    assert not (tmp_path / "stills" / "attempt_06_lift_top.png").exists()


def test_rig_factory_failure_is_contained(tmp_path):
    def explode(env, width, height):
        raise RuntimeError("CameraRig unavailable")

    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=8, rig_factory=explode)
    result = rec.capture("pregrasp")
    assert result["ok"] is False and "CameraRig unavailable" in result["error"]


def test_invalid_label_is_refused_without_creating_a_camera(tmp_path):
    make, created = factory(FakeRig())
    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=9, rig_factory=make)
    result = rec.capture("../escape")
    assert result["ok"] is False and "invalid label" in result["error"]
    assert created["n"] == 0


def test_context_manager_closes_cleanly(tmp_path):
    make, _ = factory(FakeRig())
    with q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=10, rig_factory=make) as rec:
        rec.capture("pregrasp")
    assert rec.summary()["ok"]


def test_real_writer_produces_a_readable_png(tmp_path):
    path = tmp_path / "frame.png"
    q4_stills._write_png(path, np.zeros((12, 20, 3), dtype=np.uint8))
    assert path.is_file() and path.stat().st_size > 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("label", q4_stills.LABELS)
def test_every_contract_label_is_accepted(label, tmp_path):
    make, _ = factory(FakeRig())
    rec = q4_stills.StillsRecorder(FakeEnv(), tmp_path, attempt=11, rig_factory=make)
    assert rec.capture(label)["ok"] is True
