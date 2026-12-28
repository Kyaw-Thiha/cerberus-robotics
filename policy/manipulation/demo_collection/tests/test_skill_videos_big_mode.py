"""CPU end-to-end test of run_skill_demos --video-mode big using the geometric fake env."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from policy.manipulation.demo_collection import scenes, skill_env
from policy.manipulation.demo_collection.tests import test_e2e_skill_env as e2e
from policy.manipulation.skills.object_lift import expert as expert_mod
from scripts.box_g import run_skill_demos as runner


def test_big_video_mode_saves_per_seed_mp4_and_png_checks(monkeypatch):
    e2e._install_fake_isaaclab(monkeypatch)
    base = Path(tempfile.gettempdir()) / "cerberus_skill_videos_big"
    base.mkdir(parents=True, exist_ok=True)
    out = base / "floor_pick.hdf5"
    for p in (out.parent / "videos").glob("**/*"):
        if p.is_file():
            p.unlink()
    fake_common = e2e.FakeCommon()
    orig_setup = fake_common.setup_whole_body_play

    def setup(args, num_envs, capture=False, configure_cfg=None):
        env, raw = orig_setup(args, num_envs, capture=capture, configure_cfg=configure_cfg)
        if str(getattr(args, "video_mode", "small")) == "big":
            for name, value in (("video_cam_robot", 60), ("video_cam_hand", 170)):
                rgb = np.zeros((int(num_envs), 720, 1280, 3), dtype=np.uint8)
                rgb[:, :16, :16, :] = value
                rgb[:, 100:120, 200:260, :] = 220
                cam = e2e.FakeCamera(raw, rgb)
                cam.refresh()
                raw.scene._entities[name] = cam
        return env, raw

    fake_common.setup_whole_body_play = setup
    monkeypatch.setattr(skill_env, "_load_body_common", lambda: fake_common)
    args = e2e._args("floor_pick", 2, out, seed_list="demos_smoke", weight_estimator="off")
    args.video_mode = "big"
    seeds = [scenes.SMOKE_SEEDS[0], scenes.SMOKE_SEEDS[1]]
    layouts = [scenes.sample_layout("floor_pick", s) for s in seeds]
    env = skill_env.RealSkillEnv(args, "floor_pick", layouts, expert_mod.load_expert_config())
    encoded = []

    def fake_encode(path, frames, fps, ffmpeg_bin):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"mp4")
        encoded.append((str(path), int(fps), [np.asarray(f).shape for f in frames]))

    monkeypatch.setattr(runner, "_encode_mp4", fake_encode)
    final = runner.execute_loop(args, env, seeds, layouts)
    assert len(encoded) == 2
    assert all(shape == (720, 2560, 3) for _name, _fps, shapes in encoded for shape in set(shapes))
    assert {Path(name).name for name, _fps, _shapes in encoded} == {
        f"fake_body__floor_pick__seed{seeds[0]}__success.mp4",
        f"fake_body__floor_pick__seed{seeds[1]}__success.mp4",
    }
    summary = json.loads(Path(final["summary"]).read_text())
    assert len(summary["videos"]) == 2
    assert summary["video_errors"] == []
    checks = sorted(Path(p).name for p in summary["video_checks"])
    for seed in seeds:
        for stage in ("start", "grasp", "end"):
            for view in ("robot", "hand"):
                assert f"floor_pick_seed{seed}_{stage}_{view}.png" in checks
    assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in summary["video_checks"])
