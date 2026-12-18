"""CPU tests for scripts/collect_scripted_demos.py (pure planner, strict scoring, merge/resume)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import collect_scripted_demos as csd
import numpy as np
import pytest

from policy.manipulation.datasets.schema import load_manifest
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "pick_place_demos.yaml"


def tiny_cfg(**overrides):
    cfg = csd.load_demos_config(CONFIG)
    cfg.update(overrides)
    return cfg


def strict_trace(attempt=0, *, break_lift=False):
    """Synthetic trace rows that satisfy the pre-registered strict pick_place predicate."""
    pick = [0.0, 0.0, 0.30]
    lift_z = 0.335 if break_lift else 0.36
    rows = []
    step = 0
    # approach (open, no contact)
    for _ in range(2):
        rows.append(_row(attempt, step, pick, [0.0, 0.0, 0.0], [0.0, 0.0, 0.30], 1.0, [0.0, 0.0]))
        step += 1
    # grasp + held lift/transport/descent (closed, contact)
    held = [
        ([0.0, 0.0, 0.30], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, lift_z], [0.0, 0.0, 0.0]),
        ([0.10, 0.0, lift_z], [0.0, 0.0, 0.0]),
        ([0.10, 0.0, 0.30], [0.0, 0.0, 0.0]),
    ]
    for cube, vel in held:
        ee = [cube[0] + 0.01, cube[1], cube[2]]
        rows.append(_row(attempt, step, cube, vel, ee, -1.0, [1.0, 1.0]))
        step += 1
    # release + rest on plate for >= 1.0 s (20 samples at 0.05 s)
    rest = [0.10, 0.0, 0.325]  # plate top 0.305 + object_height 0.04 / 2
    for _ in range(21):
        rows.append(_row(attempt, step, rest, [0.0, 0.0, 0.0], [0.10, 0.0, 0.36], 1.0, [0.0, 0.0]))
        step += 1
    return rows


def _row(attempt, step, cube, cube_vel, ee, gripper_action, forces):
    return {
        "attempt": attempt,
        "step": step,
        "phase": "held" if gripper_action < 0 else "open",
        "cube_pos_w": cube,
        "cube_lin_vel_w": cube_vel,
        "eef_pos_w": ee,
        "gripper_action": gripper_action,
        "contact_normal_force_n": forces,
        "contact_status": "ok",
    }


def report_for(attempts):
    return {"passed": True, "attempts": attempts, "progress": {"recorded": len(attempts)}}


def seed_hdf5(path, open_h5, demo_keys, *, cameras=True, resolution=224):
    """Populate the fake backend with a shard HDF5 containing demo groups."""
    path.write_bytes(b"")
    root = open_h5(path, "a")
    data = root.create_group("data")
    for key in demo_keys:
        ep = data.create_group(key)
        ep.attrs["success"] = True
        ep.attrs["num_samples"] = 4
        ep.create_dataset("actions", data=np.zeros((4, 7), dtype=np.float32))
        obs = ep.create_group("obs")
        obs.create_dataset("joint_pos", data=np.zeros((4, 20), dtype=np.float32))
        if cameras:
            cams = ep.create_group("camera_obs")
            cams.create_dataset(
                "wrist_cam_rgb", data=np.zeros((4, resolution, resolution, 3), dtype=np.uint8)
            )
            cams.create_dataset(
                "wrist_cam_depth", data=np.zeros((4, resolution, resolution, 1), dtype=np.float32)
            )
            cams.create_dataset(
                "global_cam_rgb", data=np.zeros((4, resolution, resolution, 3), dtype=np.uint8)
            )
    return root


# --- config & pure planning ------------------------------------------------------------------------------------
def test_shipped_config_defaults_and_place_fix():
    cfg = csd.load_demos_config(CONFIG)
    assert cfg["demos"] == [25, 50, 100, 200]
    assert cfg["eval"]["episodes"] >= 20
    assert cfg["eval"]["parallel_envs_min"] >= 8
    pf = cfg["recorder"]["place_fix"]
    assert pf["grasp_yaw_deg"] == 0.0
    assert pf["asset"] == "padboxes" and pf["pad_box_thickness_mm"] == 5.0
    assert (pf["drive_stiffness"], pf["drive_damping"], pf["drive_effort"]) == (1000.0, 100.0, 50.0)
    assert pf["hold"] == "as_run"
    assert cfg["camera"]["resolution"] == 224
    assert cfg["predicate_version"] == "pick_place_strict_v1"
    assert cfg["recorder"]["legacy_stack_script"] == "scripts/record_scripted_demos_go2_arx5.py"
    assert cfg["recorder"]["attempts_per_demo"] == 1
    assert cfg["launch"]["startup_window_s"] == 1500


@pytest.mark.parametrize(
    "patch, match",
    [
        ({"data_source": "bogus"}, "data_source"),
        ({"demos": [0]}, "demos"),
        ({"eval": {"episodes_min": 5, "parallel_envs_min": 8, "episodes": 30}}, "episodes_min"),
        ({"eval": {"episodes_min": 20, "parallel_envs_min": 4, "episodes": 30}}, "parallel_envs_min"),
        ({"eval": {"episodes_min": 20, "parallel_envs_min": 8, "episodes": 10}}, "episodes"),
    ],
)
def test_config_validation_rejects_bad_values(patch, match):
    cfg = tiny_cfg()
    cfg.update(patch)
    with pytest.raises(ValueError, match=match):
        csd.validate_demos_config(cfg)


def test_place_spec_and_q4_command():
    cfg = tiny_cfg()
    spec = csd.build_place_spec(cfg)
    assert spec["grasp_yaw_deg"] == 0.0
    assert spec["asset"] == "padboxes" and spec["pad_box_thickness_mm"] == 5.0
    assert spec["hold"] == "as_run" and spec["procedure"] == "pick_pipeline"
    assert spec["enable_cameras"] is True and spec["camera_mode"] == "fixed"
    assert spec["camera_resolution"] == 224 and spec["stills"] is False
    assert spec["grasp_forward_offset_m"] == 0.0 and spec["place_forward_offset_m"] == 0.0
    cmd = csd.build_q4_command(cfg, 80, "/tmp/shard", python="/isaac-sim/python.sh")
    assert cmd[0] == "/isaac-sim/python.sh"
    assert cmd[1] == "docs/arena_spike/q4/q4_run.py"
    assert cmd[cmd.index("--attempts") + 1] == "80"
    assert cmd[cmd.index("--out-dir") + 1] == "/tmp/shard"
    inner = json.loads(cmd[cmd.index("--spec-json") + 1])
    assert inner == spec
    launch = csd.build_launch_command(cfg, cmd)
    assert launch[1].endswith("scripts/host/kit_retry.py")
    assert launch[launch.index("--") + 1 :] == cmd
    with pytest.raises(ValueError):
        csd.build_q4_command(cfg, 0, "/tmp/x")


def test_dry_run_plan_resume_and_attempt_budget():
    cfg = tiny_cfg()
    plan = csd.dry_run_plan(cfg, 25, "/tmp/out", existing=0)
    assert plan["remaining"] == 25
    assert plan["attempts_next_shard"] == 25 * 1 + 5
    assert plan["dataset_path"].endswith("pick_place_scripted.hdf5")
    assert plan["camera_spec_shapes"]["wrist_cam_rgb"] == [224, 224, 3]
    assert plan["camera_recorder_keys"] == ["wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb"]
    assert plan["camera_desired_not_in_rig"] == ["global_cam_depth"]
    resumed = csd.dry_run_plan(cfg, 25, "/tmp/out", existing=25)
    assert resumed["remaining"] == 0 and resumed["q4_command"] == []


# --- strict predicate scoring ----------------------------------------------------------------------------------
def test_strict_score_accepts_good_trace():
    cfg = tiny_cfg()
    attempt = {"index": 0, "status": "success", "plate": [0.10, 0.0, 0.30]}
    score = csd.score_attempt_trace(attempt, strict_trace(0), cfg)
    assert score["scored"] is True and score["strict_success"] is True
    assert score["criteria"]["picked"] and score["criteria"]["rests_on_plate"]


def test_strict_score_rejects_short_lift_and_missing_contact():
    cfg = tiny_cfg()
    attempt = {"index": 0, "status": "success", "plate": [0.10, 0.0, 0.30]}
    bad = csd.score_attempt_trace(attempt, strict_trace(0, break_lift=True), cfg)
    assert bad["scored"] is True and bad["strict_success"] is False
    assert bad["criteria"]["lifted"] is False
    no_contact_rows = strict_trace(0)
    for row in no_contact_rows:
        row["contact_status"] = "unavailable: no probe"
        row["contact_normal_force_n"] = None
    missing = csd.score_attempt_trace(attempt, no_contact_rows, cfg)
    assert missing["scored"] is False and missing["strict_success"] is False
    assert "contact unavailable" in missing["reason"]


def test_evaluate_shard_reads_real_recorder_progress_attempts_schema():
    """Real arena_mimic/q4 reports store attempts under report['progress']['attempts']."""
    cfg = tiny_cfg()
    report = {
        "passed": True,
        "progress": {
            "recorded": 1,
            "attempts": [
                {"index": 0, "status": "script_failed"},
                {"index": 1, "status": "success", "plate": [0.10, 0.0, 0.30]},
            ],
        },
        "metrics": {"attempt_status_counts": {"script_failed": 1, "success": 1}},
    }
    out = csd.evaluate_shard_report(report, strict_trace(1), cfg)
    assert out["success_attempts"] == [1]
    assert out["accepted_positions"] == [0]
    assert out["scores"][0]["strict_success"] is True


def test_score_shard_cli_scores_real_progress_report(tmp_path, capsys):
    shard = tmp_path / "shard_000"
    shard.mkdir()
    report = {
        "progress": {
            "attempts": [
                {"index": 0, "status": "success", "plate": [0.10, 0.0, 0.30]},
                {"index": 1, "status": "max_episode_steps"},
            ]
        }
    }
    (shard / "report.json").write_text(json.dumps(report))
    (shard / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in strict_trace(0)) + "\n")
    rc = csd.main(["--config", str(CONFIG), "--score-shard", str(shard)])
    assert rc == 0
    scored = json.loads(capsys.readouterr().out)
    assert scored["strict_success"] == 1
    assert scored["attempts_reported"] == 2
    assert scored["success_attempts"] == [0]


def test_evaluate_shard_accepts_only_strict_success_attempts():
    cfg = tiny_cfg()
    report = report_for(
        [
            {"index": 0, "status": "script_failed"},
            {"index": 1, "status": "success", "plate": [0.10, 0.0, 0.30]},
            {"index": 2, "status": "success", "plate": [0.10, 0.0, 0.30]},
        ]
    )
    trace = strict_trace(1) + strict_trace(2, break_lift=True)
    out = csd.evaluate_shard_report(report, trace, cfg)
    assert out["success_attempts"] == [1, 2]
    assert out["accepted_positions"] == [0]
    assert out["rejected"][0]["export_position"] == 1


# --- HDF5 merge / camera gate / manifest ----------------------------------------------------------------------
def test_merge_copies_only_strict_camera_complete_episodes_and_stamps_attrs(tmp_path):
    cfg = tiny_cfg()
    open_h5 = make_open_h5()
    shard = tmp_path / "shard.hdf5"
    dataset = tmp_path / "dataset.hdf5"
    seed_hdf5(shard, open_h5, ["demo_0", "demo_1"])
    result = csd.merge_shard_into_dataset(shard, dataset, [0], cfg, open_h5=open_h5)
    assert result["merged"] == ["demo_0"]
    dest = open_h5.store[str(dataset)]["data"]["demo_0"]
    assert dest.attrs["data_source"] == "scripted"
    assert dest.attrs["success"] is True and dest.attrs["strict_success"] is True
    assert dest.attrs["predicate_version"] == "pick_place_strict_v1"
    assert dest.attrs["num_samples"] == 4
    assert "wrist_cam_rgb" in dest["camera_obs"]
    assert dest["actions"].shape == (4, 7)
    assert csd.count_dataset_episodes(dataset, open_h5=open_h5) == 1


def test_merge_rejects_episode_without_required_cameras(tmp_path):
    cfg = tiny_cfg()
    open_h5 = make_open_h5()
    shard = tmp_path / "shard.hdf5"
    dataset = tmp_path / "dataset.hdf5"
    seed_hdf5(shard, open_h5, ["demo_0"], cameras=False)
    result = csd.merge_shard_into_dataset(shard, dataset, [0], cfg, open_h5=open_h5)
    assert result["merged"] == []
    assert "camera_obs missing" in result["rejected"][0]["reason"]
    assert csd.count_dataset_episodes(dataset, open_h5=open_h5) == 0


def test_merge_rejects_wrong_camera_resolution(tmp_path):
    cfg = tiny_cfg()
    open_h5 = make_open_h5()
    shard = tmp_path / "shard.hdf5"
    dataset = tmp_path / "dataset.hdf5"
    seed_hdf5(shard, open_h5, ["demo_0"], resolution=128)
    result = csd.merge_shard_into_dataset(shard, dataset, [0], cfg, open_h5=open_h5)
    assert result["merged"] == [] and "resolution" in result["rejected"][0]["reason"]


def test_ingest_shard_writes_dataset_episode(tmp_path):
    cfg = tiny_cfg()
    open_h5 = make_open_h5()
    shard_dir = tmp_path / "shard_000"
    shard_dir.mkdir()
    seed_hdf5(shard_dir / "demos.hdf5", open_h5, ["demo_0"])
    (shard_dir / "report.json").write_text(
        json.dumps(report_for([{"index": 0, "status": "success", "plate": [0.10, 0.0, 0.30]}]))
    )
    (shard_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(r) for r in strict_trace(0)) + "\n"
    )
    dataset = tmp_path / "dataset.hdf5"
    result = csd.ingest_shard(shard_dir, dataset, cfg, open_h5=open_h5)
    assert result["scored"] is True and result["merged"] == ["demo_0"]
    assert result["accepted_positions"] == [0]
    assert csd.count_dataset_episodes(dataset, open_h5=open_h5) == 1


def test_manifest_has_data_source_cameras_and_224_shape(tmp_path):
    cfg = tiny_cfg()
    csd.write_collection_manifest(tmp_path, cfg, n_episodes=3, created_with="git:abc")
    manifest = load_manifest(tmp_path / "manifest.yaml")
    assert manifest.data_source == "scripted"
    assert manifest.camera_keys == ("wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb")
    assert manifest.image_shape == (224, 224, 3)
    assert manifest.n_episodes == 3 and manifest.predicate_version == "pick_place_strict_v1"
    assert manifest.created_with == "git:abc"


# --- resumable collection loop with fake runner ----------------------------------------------------------------
def _write_shard(shard_dir: Path, open_h5, *, attempts: list[dict], trace_rows: list[dict]):
    shard_dir.mkdir(parents=True, exist_ok=True)
    demo_keys = [f"demo_{i}" for i in range(sum(1 for a in attempts if a["status"] == "success"))]
    if demo_keys:
        seed_hdf5(shard_dir / "demos.hdf5", open_h5, demo_keys)
    (shard_dir / "report.json").write_text(json.dumps(report_for(attempts)))
    (shard_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(r) for r in trace_rows) + ("\n" if trace_rows else "")
    )


def test_run_collection_is_resumable_and_writes_manifest(tmp_path):
    cfg = tiny_cfg()
    open_h5 = make_open_h5()
    out = tmp_path / "out"
    good_report = [{"index": 0, "status": "success", "plate": [0.10, 0.0, 0.30]}]
    bad_report = [{"index": 1, "status": "success", "plate": [0.10, 0.0, 0.30]}]
    calls = []

    def fake_runner(command, env):
        calls.append((command, env))
        shard_num = len(calls) - 1
        shard_dir = out / "shards" / f"shard_{shard_num:03d}"
        if shard_num == 0:
            # first shard: only the non-strict attempt -> merges 0
            _write_shard(shard_dir, open_h5, attempts=bad_report, trace_rows=strict_trace(1, break_lift=True))
        else:
            _write_shard(shard_dir, open_h5, attempts=good_report, trace_rows=strict_trace(0))
        return 0

    # shard 0 yields demo_0 (export pos 0) that is non-strict; fake HDF5 has one exported episode
    summary = csd.run_collection(cfg, 1, out, runner=fake_runner, open_h5=open_h5)
    assert len(calls) == 2
    assert calls[0][0][1].endswith("scripts/host/kit_retry.py")
    assert calls[0][1]["CERBERUS_MAX_LAUNCHES"] == "10"
    assert summary["n_episodes"] == 1 and summary["status"] == "MEASURED"
    assert Path(summary["manifest_path"]).is_file()
    manifest = load_manifest(summary["manifest_path"])
    assert manifest.data_source == "scripted" and manifest.n_episodes == 1
    state = json.loads((out / "collection_state.json").read_text())
    assert len(state["launches"]) == 2 and len(state["merged_shards"]) == 2

    # second invocation: already at target, runner must not be called again
    def fail_runner(command, env):
        raise AssertionError("runner called although target already reached")

    again = csd.run_collection(cfg, 1, out, runner=fail_runner, open_h5=open_h5)
    assert again["n_episodes"] == 1 and again["launches"] == 2


def test_module_import_is_heavy_free():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
        "import collect_scripted_demos\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('torch', 'h5py', 'isaaclab', 'isaaclab_arena', 'isaacsim', 'omni', 'pxr')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
