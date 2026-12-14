"""HDF5 -> LeRobot v3.0 converter: round trips on the two REAL Arena fixtures and on a SYNTHETIC ARX5-shaped file.

Needs ``h5py`` (and ``pyarrow``); the repo environment has neither h5py nor pytest's h5py, so this module skips with a
reason there and runs inside ``/tmp/q4post-venv`` (h5py + numpy + pyarrow + pandas, system site-packages for numpy and
pyarrow). The two fixtures are real ``generate_dataset.py`` outputs with the same flat obs terms our recorder writes
(``~/cerberus-q-scratch/arena-min/isaaclab_arena/tests/test_data/``); the synthetic file is labelled SYNTHETIC and
shapes the ARX5: action dim 7, obs terms joint_pos/joint_vel/eef_pos/eef_quat/gripper_pos (state dim 27).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

h5py = pytest.importorskip("h5py", reason="h5py missing: run this file in /tmp/q4post-venv (see the status file)")
pytest.importorskip("pyarrow", reason="pyarrow missing")

Q4 = Path(__file__).resolve().parents[1]
POST = Q4 / "post"
if str(POST) not in sys.path:
    sys.path.insert(0, str(POST))

import hdf5_to_lerobot as C

FIXTURES = Path("/home/kevin/cerberus-q-scratch/arena-min/isaaclab_arena/tests/test_data")
SEQ = FIXTURES / "test_sequential_task_mimic_data_generation.hdf5"
GR1 = FIXTURES / "test_demo_gr1_open_microwave.hdf5"
CLONE = Path("/home/kevin/Documents/Projects/lerobot")

pytestmark = pytest.mark.skipif(not SEQ.is_file(), reason="Arena test fixtures not on this machine")


def synthetic(path: Path) -> Path:
    """A small SYNTHETIC Mimic file shaped like the ARX5 (action 7; obs terms as the recorder writes them)."""
    import numpy as np

    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "go2_arx5_kitchen_pick_and_place", "type": 2,
                                             "sim_args": {"dt": 0.01, "decimation": 5, "num_envs": 1}})
        for index, (frames, success) in enumerate(((216, True), (180, True), (90, False))):
            demo = data.create_group(f"demo_{index}")
            demo.attrs["num_samples"] = frames
            demo.attrs["success"] = success
            demo.create_dataset("actions", data=rng.normal(size=(frames, 7)).astype("float32"))
            demo.create_dataset("processed_actions", data=rng.normal(size=(frames, 8)).astype("float32"))
            obs = demo.create_group("obs")
            obs.create_dataset("actions", data=rng.normal(size=(frames, 7)).astype("float32"))
            dims = {"joint_pos": 9, "joint_vel": 9, "eef_pos": 3, "eef_quat": 4, "gripper_pos": 2}
            for key, dim in dims.items():
                obs.create_dataset(key, data=rng.normal(size=(frames, dim)).astype("float32"))
            datagen = obs.create_group("datagen_info")
            datagen.create_dataset("eef_pose", data=np.eye(4).reshape(1, 4, 4))
    return path


def test_synthetic_arx5_file_round_trip(tmp_path):
    source = synthetic(tmp_path / "SYNTHETIC_arx5.hdf5")
    mimic = C.read_mimic(source)
    assert mimic["action_dim"] == 7 and mimic["state_dim"] == 27
    assert len(mimic["episodes"]) == 2, "the success=false demo is skipped by default"
    assert mimic["skipped"] == [{"demo": "demo_2", "reason": "success attr false"}]

    out = C.write_direct(mimic, tmp_path / "ds", "cerberus/synthetic", fps=20, robot_type="go2_arx5")
    assert out["episodes"] == 2 and out["frames"] == 396
    root = tmp_path / "ds"
    verdict = C.verify_root(root)
    assert verdict["ok"], verdict["failures"]

    import pyarrow.parquet as pq

    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    assert data.num_rows == 396
    assert data.column("index").to_pylist() == list(range(396))
    assert data.column("episode_index").to_pylist()[:3] == [0, 0, 0]
    episodes = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet")
    assert episodes.column("length").to_pylist() == [216, 180]
    assert episodes.column("dataset_from_index").to_pylist() == [0, 216]
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["features"]["action"]["shape"] == [7]
    assert info["features"]["observation.state"]["shape"] == [27]
    assert info["data_path"] == C.DATA_PATH


def test_failed_demo_can_be_included_on_request(tmp_path):
    source = synthetic(tmp_path / "SYNTHETIC_arx5.hdf5")
    mimic = C.read_mimic(source, include_failed=True)
    assert len(mimic["episodes"]) == 3
    assert mimic["episodes"][-1]["success"] is False


def test_real_sequential_fixture_round_trip(tmp_path):
    mimic = C.read_mimic(SEQ)
    assert mimic["action_dim"] == 7
    assert len(mimic["episodes"]) == 2
    C.write_direct(mimic, tmp_path / "seq", "cerberus/fixture_seq", fps=50, robot_type="go2_arx5")
    verdict = C.verify_root(tmp_path / "seq", C.expected_from_clone(C.clone_constants(CLONE)))
    assert verdict["ok"], verdict["failures"]


def test_real_gr1_fixture_round_trip(tmp_path):
    mimic = C.read_mimic(GR1)
    assert mimic["action_dim"] == 36
    C.write_direct(mimic, tmp_path / "gr1", "cerberus/fixture_gr1", fps=10, robot_type="gr1")
    verdict = C.verify_root(tmp_path / "gr1")
    assert verdict["ok"], verdict["failures"]


def test_tasks_parquet_reads_back_as_an_index(tmp_path):
    pd = pytest.importorskip("pandas")
    source = synthetic(tmp_path / "SYNTHETIC_arx5.hdf5")
    C.write_direct(C.read_mimic(source, task="pick the cube"), tmp_path / "ds", "cerberus/tasks", fps=20,
                   robot_type="go2_arx5")
    tasks = pd.read_parquet(tmp_path / "ds/meta/tasks.parquet")
    assert list(tasks.index) == ["pick the cube"]
    assert list(tasks.columns) == ["task_index"]


def test_verification_catches_a_missing_stats_file(tmp_path):
    source = synthetic(tmp_path / "SYNTHETIC_arx5.hdf5")
    C.write_direct(C.read_mimic(source), tmp_path / "ds", "cerberus/broken", fps=20, robot_type="go2_arx5")
    (tmp_path / "ds/meta/stats.json").unlink()
    verdict = C.verify_root(tmp_path / "ds")
    assert not verdict["ok"] and any("stats.json" in failure for failure in verdict["failures"])


def test_clone_constants_match_the_written_layout(tmp_path):
    if not (CLONE / "src/lerobot/datasets/lerobot_dataset.py").is_file():
        pytest.skip("lerobot clone not on this machine")
    consts = C.clone_constants(CLONE)
    assert consts["CODEBASE_VERSION"] == "v3.0"
    expected = C.expected_from_clone(consts)
    assert expected["codebase_version"] == "v3.0"
    assert expected["data_path"] == C.DATA_PATH
    assert expected["chunks_size"] == 1000


def test_lerobot_backend_fails_cleanly_when_lerobot_is_absent(tmp_path):
    try:
        import lerobot  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("lerobot is importable here; the absence path does not apply")
    source = synthetic(tmp_path / "SYNTHETIC_arx5.hdf5")
    rc = C.main(["--hdf5", str(source), "--out-dir", str(tmp_path / "out"), "--repo-id", "cerberus/x",
                 "--backend", "lerobot", "--report", str(tmp_path / "report.json")])
    report = json.loads((tmp_path / "report.json").read_text())
    assert rc == 1 and report["status"] == "failed"
    assert "lerobot" in report["error"]


def test_step_doc_is_written_before_the_recorder_hard_exit(tmp_path):
    """``rec._finish`` calls os._exit, so the step document must be produced inside the patched finish."""
    import q4_post_run as P

    source = synthetic(tmp_path / "SYNTHETIC_arx5.hdf5")

    class Rec:
        def _finish(self, code):
            raise SystemExit(code)

    step_out = tmp_path / "annotate"
    rec = Rec()
    doc = {"step": "annotate"}
    P.finish_with_step_doc(rec, step_out, doc, source, 1)
    with pytest.raises(SystemExit) as exit_info:
        rec._finish(0)
    assert exit_info.value.code == 0
    written = json.loads((step_out / "step.json").read_text())
    assert written["ok"] is True and written["demos"]["num_demos"] == 3

    rec2 = Rec()
    doc2 = {"step": "generate"}
    P.finish_with_step_doc(rec2, step_out, doc2, source, 20)
    with pytest.raises(SystemExit) as exit_info:
        rec2._finish(0)
    assert exit_info.value.code == 1, "3 demos is not the 20 the generate step asks for"
    assert json.loads((step_out / "step.json").read_text())["ok"] is False


def test_obs_terms_under_a_policy_group_are_the_fallback(tmp_path):
    """A file recorded with concatenate_terms=True keeps the terms under obs/policy/; convert it, do not fail."""
    flat = synthetic(tmp_path / "SYNTHETIC_flat.hdf5")
    nested = tmp_path / "SYNTHETIC_nested.hdf5"
    with h5py.File(flat, "r") as src, h5py.File(nested, "w") as dst:
        dst.attrs.update(src.attrs)
        data = dst.create_group("data")
        data.attrs.update(src["data"].attrs)
        for name in src["data"]:
            demo = src["data"][name]
            out = data.create_group(name)
            out.attrs.update(demo.attrs)
            for key in demo:
                if key != "obs":
                    demo.copy(key, out)
            obs = out.create_group("obs")
            policy = obs.create_group("policy")
            for key in demo["obs"]:
                if key != "datagen_info":
                    demo["obs"].copy(key, policy)
    mimic = C.read_mimic(nested)
    assert mimic["state_dim"] == 27
    assert len(mimic["episodes"]) == 2
