"""CPU tests for jump_video.py viewport capture setup and blank-frame refusal."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[4]
_EVAL = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fake_frame() -> np.ndarray:
    frame = np.zeros((60, 100, 3), dtype=np.uint8)
    frame[:, :50, 0] = 200
    frame[:, 50:, 1] = 150
    return frame


def _install_fakes(monkeypatch, jv, *, capture_frame, wait_ok=True):
    calls = {}

    class FakeEnv:
        device = "cpu"

        def close(self):
            calls["closed"] = True

    def setup(args, num_envs, capture=False, configure_cfg=None):
        calls["setup"] = {"num_envs": int(num_envs), "capture": bool(capture)}
        return FakeEnv(), SimpleNamespace()

    def run_eval_loop(env, body, **kwargs):
        on_step = kwargs["on_step"]
        on_step(0, env)
        on_step(1, env)
        return {}

    fake_common = SimpleNamespace(
        setup_whole_body_play=setup,
        load_body_backend=lambda *a, **k: object(),
        draw_training_hand_targets=lambda *a, **k: {
            "hand_pos": np.zeros((jv.NUM_ENVS, 3), dtype=np.float64),
            "hand_quat": np.tile([0.0, 0.0, 0.0, 1.0], (jv.NUM_ENVS, 1)),
        },
        run_eval_loop=run_eval_loop,
    )
    _, videos = jv.common, jv.videos
    monkeypatch.setattr(jv, "common", fake_common)
    monkeypatch.setattr(videos, "_show_only", lambda raw, idx: None)
    monkeypatch.setattr(videos, "_update_scene", lambda raw, idx, markers, cfg: None)
    import policy.locomotion.core.script_utils as script_utils

    monkeypatch.setattr(script_utils, "point_viewport_at_env", lambda raw, idx: None)
    monkeypatch.setattr(script_utils, "wait_for_viewport", lambda raw, *a, **k: wait_ok)
    monkeypatch.setattr(script_utils, "capture_viewport_frame", lambda raw: capture_frame())
    return calls


def _args():
    return SimpleNamespace(
        duration_s=0.04, settle_s=0.02, jump_m=0.02, seed=5, stride=1,
        checkpoint=None, random_init=False,
    )


def _cfg():
    return {"video": {"stride": 1}, "fall_thresholds": {"tilt_deg": 45.0, "drop_m": 0.15}}


def _card():
    return {"card": "x", "task_config": "t", "trained_leg_gains": {}}


def test_jump_video_enables_capture_visualizer_and_records_frames(monkeypatch):
    jv = _load("_jump_video_capture_test", _EVAL / "jump_video.py")
    calls = _install_fakes(monkeypatch, jv, capture_frame=_fake_frame)
    frames = jv._record_body(
        _args(), _card(), _cfg(), body_name="body_a", train_args=_args(), markers={}
    )
    assert calls["setup"]["capture"] is True
    assert calls["setup"]["num_envs"] == jv.NUM_ENVS
    assert len(frames) == 2
    assert frames[0].shape == (60, 100, 3)
    assert calls.get("closed") is True


def test_jump_video_refuses_blank_frames(monkeypatch):
    jv = _load("_jump_video_capture_test", _EVAL / "jump_video.py")
    _install_fakes(monkeypatch, jv, capture_frame=lambda: np.zeros((60, 100, 3), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="blank"):
        jv._record_body(
            _args(), _card(), _cfg(), body_name="body_a", train_args=_args(), markers={}
        )
    jv = _load("_jump_video_capture_test2", _EVAL / "jump_video.py")
    _install_fakes(monkeypatch, jv, capture_frame=_fake_frame, wait_ok=False)
    with pytest.raises(RuntimeError, match="blank"):
        jv._record_body(
            _args(), _card(), _cfg(), body_name="body_a", train_args=_args(), markers={}
        )
