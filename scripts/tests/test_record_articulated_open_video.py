"""CPU tests for the articulated_open video script pure helpers/preflight (no Isaac Lab)."""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import pytest


def _mod():
    scripts_dir = str(Path(__file__).resolve().parents[1])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("record_articulated_open_video")


def _fake_models(tmp_path):
    d = tmp_path / "leg"
    d.mkdir()
    (d / "policy.onnx").write_bytes(b"x")
    (d / "sensor_estimator.onnx").write_bytes(b"x")
    return d


def test_video_script_has_no_box_absolute_path():
    mod = _mod()
    text = Path(mod.__file__).read_text(encoding="utf-8")
    assert "/workspace/cerberus" not in text


def test_validate_video_args_and_preflight(tmp_path, monkeypatch):
    mod = _mod()
    parser = mod.build_parser()
    models = _fake_models(tmp_path)
    ckpt = tmp_path / "model_9.pt"
    ckpt.write_bytes(b"x")
    args = parser.parse_args(
        ["--checkpoint", str(ckpt), "--out_dir", str(tmp_path / "vid"), "--leg_models", str(models)]
    )
    mod.validate_video_args(args)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg")
    mod.preflight_video(args)

    with pytest.raises(ValueError, match="steps"):
        mod.validate_video_args(parser.parse_args(["--untrained", "--out_dir", "x", "--steps", "0"]))
    with pytest.raises(ValueError, match="checkpoint or --untrained"):
        mod.validate_video_args(parser.parse_args(["--out_dir", "x"]))
    with pytest.raises(SystemExit, match="ffmpeg"):
        monkeypatch.setattr(shutil, "which", lambda name: None)
        mod.preflight_video(args)


def test_build_ffmpeg_command():
    mod = _mod()
    cmd = mod.build_ffmpeg_command("out/frames", "out/clip.mp4", 25)
    assert cmd[0] == "ffmpeg"
    assert "25" in cmd
    assert "libx264" in cmd and "yuv420p" in cmd
    assert cmd[-1] == "out/clip.mp4"
    assert cmd[cmd.index("-i") + 1] == str(Path("out/frames") / "frame_%04d.jpg")
