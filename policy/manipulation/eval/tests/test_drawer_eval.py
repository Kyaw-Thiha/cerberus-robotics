"""CPU tests for drawer eval: contract/predicate parity, rollout queues, scoring, videos, results."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.datasets import obs_spec, vision_dataset
from policy.manipulation.datasets.tests.synthetic_hdf5 import (
    write_synthetic_drawer_hdf5,
)
from policy.manipulation.eval import (
    contract,
    drawer_rollout,
    drawer_sim,
    obs_builder,
    videos,
)
from scripts import eval_drawer_il as eval_cli

ROOT = Path(__file__).resolve().parents[4]


def _need_h5_pyarrow_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    for mod in ("h5py", "pyarrow"):
        if __import__("importlib").util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed in this env")


def _make_drawer_dataset(tmp_path: Path, counts=(4, 5, 6)) -> Path:
    _need_h5_pyarrow_ffmpeg()
    hdf5 = write_synthetic_drawer_hdf5(tmp_path / "drawer.hdf5", counts=counts)
    root = tmp_path / "out" / "drawer_rl_teacher"
    spec = obs_spec.load_observation_spec(skill="articulated_open")
    vision_dataset.write_vision_dataset(
        vision_dataset.iter_hdf5_episodes(hdf5, spec=spec, obs_variant="vision"),
        root, repo_id="drawer_rl_teacher", obs_variant="vision", spec=spec, fps=20.0,
        video_codec="mpeg4", source_hdf5=str(hdf5), subset_counts=[1, 2, 3],
    )
    return root


def _drawer_raw(batch: int, q=None, *, frames: bool = False, frame_size: int = 32, done=None) -> dict:
    q = np.zeros(batch, dtype=np.float32) if q is None else np.asarray(q, dtype=np.float32)
    raw = {
        "joint_pos": np.zeros((batch, 20), dtype=np.float32),
        "gripper_pos": np.zeros((batch, 2), dtype=np.float32),
        "eef_pos": np.zeros((batch, 3), dtype=np.float32),
        "eef_quat": np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], np.float32), (batch, 1)),
        "drawer_joint_pos": q,
        "joint_lower": 0.0,
        "joint_upper": 0.4,
    }
    if frames:
        wrist = np.zeros((batch, frame_size, frame_size, 3), dtype=np.uint8)
        wrist[..., 0] = 200
        wrist[..., 1] = 20
        glob = np.zeros((batch, frame_size, frame_size, 3), dtype=np.uint8)
        glob[..., 2] = 200
        glob[..., 1] = 20
        raw["images"] = {"wrist_cam_rgb": wrist, "global_cam_rgb": glob}
    if done is not None:
        raw["done"] = np.asarray(done, dtype=bool)
    return raw


def test_drawer_contract_load_predicate_parity_and_abort(tmp_path):
    root = _make_drawer_dataset(tmp_path)
    loaded = contract.load_dataset_contract(root)
    assert loaded["skill"] == "articulated_open"
    assert loaded["obs_variant"] == "vision"
    assert loaded["env_id"] == "Cerberus-Go2Arx5-ArticulatedOpen-v0"
    assert loaded["camera_sensors"] == {"wrist": "wrist_cam", "global": "global_cam"}
    assert loaded["image_resolution"] == [224, 224]
    assert loaded["control_rate_hz"] == 20
    assert loaded["control_dt_s"] == 0.05
    assert loaded["predicate_version"] == "articulated_open_strict_v1"
    assert loaded["predicate"]["open_threshold"] == 0.33
    assert loaded["predicate"]["hold_time_s"] == 1.0
    assert loaded["predicate"]["secondary_open_threshold"] == 0.75
    assert loaded["data_source"] == "rl_teacher"
    eval_cli.assert_predicate_parity(loaded)
    spec = obs_spec.load_observation_spec(skill="articulated_open")
    runtime = eval_cli._expected_runtime_from_spec(spec)
    assert runtime == {
        "env_id": "Cerberus-Go2Arx5-ArticulatedOpen-v0",
        "scene": "lab_cabinet_drawer",
        "camera_mode": "fixed",
        "camera_sensors": {"wrist": "wrist_cam", "global": "global_cam"},
        "image_resolution": [224, 224],
        "control_rate_hz": 20,
        "control_dt_s": 0.05,
    }
    contract.assert_runtime_contract(loaded, runtime)
    for key, badval in (("env_id", "other"), ("scene", "other_scene"),
                        ("camera_sensors", {"wrist": "wrist_cam"}),
                        ("image_resolution", [128, 128]), ("control_rate_hz", 10.0)):
        bad = dict(runtime)
        bad[key] = badval
        with pytest.raises(contract.EvalContractError, match=key):
            contract.assert_runtime_contract(loaded, bad)
    bad_pred = json.loads(json.dumps(loaded))
    bad_pred["predicate"]["hold_time_s"] = 0.5
    with pytest.raises(contract.EvalContractError, match="hold_time_s"):
        eval_cli.assert_predicate_parity(bad_pred)
    bad_ver = json.loads(json.dumps(loaded))
    bad_ver["predicate_version"] = "other"
    with pytest.raises(contract.EvalContractError, match="predicate_version"):
        eval_cli.assert_predicate_parity(bad_ver)
    # CLI aborts on predicate metadata mismatch before importing/building the simulator.
    contract_file = root / "meta" / "cerberus_contract.json"
    doc = json.loads(contract_file.read_text())
    doc["predicate"]["open_threshold"] = 0.5
    contract_file.write_text(json.dumps(doc))
    with pytest.raises(contract.EvalContractError, match="open_threshold"):
        eval_cli.main(["--dataset", str(root), "--policy", "learned"])


def test_drawer_eval_observation_builder_shapes_rgb_order():
    spec = obs_spec.load_observation_spec(skill="articulated_open")
    raw = _drawer_raw(2, frames=True)
    raw["images"]["wrist_cam_rgb"][..., :] = np.asarray([10, 20, 30], dtype=np.uint8)
    raw["images"]["global_cam_rgb"][..., :] = np.asarray([200, 100, 50], dtype=np.uint8)
    with pytest.raises(obs_builder.ObservationBuilderError, match="resolution"):
        obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="vision")
    # 224x224 frames are required by the drawer spec.
    raw = _drawer_raw(2, frames=False)
    raw["images"] = {
        "wrist_cam_rgb": np.full((2, 224, 224, 3), [10, 20, 30], dtype=np.uint8),
        "global_cam_rgb": np.full((2, 224, 224, 3), [200, 100, 50], dtype=np.uint8),
    }
    obs = obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="vision")
    assert obs_builder.assert_eval_observation(obs, spec=spec, obs_variant="vision") == []
    wrist = obs["observation.images.wrist"]
    assert wrist.shape == (2, 3, 224, 224) and wrist.dtype == np.float32
    assert float(wrist.min()) >= 0.0 and float(wrist.max()) <= 1.0
    assert wrist[0, 0, 0, 0] == pytest.approx(10 / 255.0, abs=1e-6)
    assert wrist[0, 1, 0, 0] == pytest.approx(20 / 255.0, abs=1e-6)
    assert wrist[0, 2, 0, 0] == pytest.approx(30 / 255.0, abs=1e-6)
    glob = obs["observation.images.global"]
    assert glob[0, 0, 0, 0] == pytest.approx(200 / 255.0, abs=1e-6)
    assert glob[0, 2, 0, 0] == pytest.approx(50 / 255.0, abs=1e-6)


def test_drawer_predicate_scoring_and_failure_tags():
    dt = 0.05

    def score(q):
        slot = drawer_rollout._DrawerSlot(0)
        slot.joint_lower, slot.joint_upper = 0.0, 0.4
        slot.joint_pos = list(np.asarray(q, dtype=float))
        return drawer_rollout.score_drawer_trajectory(slot, dt=dt)

    # starts closed, reaches >=33% (0.132 m) and holds 1.0 s: 21 consecutive samples span 20*0.05=1.0 s
    ok = score([0.0] * 5 + [0.14] * 21)
    assert ok["success"] is True and ok["failure_tag"] == "success"
    assert ok["reached_33"] is True and ok["reached_75"] is False
    assert ok["held_s"] == pytest.approx(1.0)
    assert ok["max_fraction"] == pytest.approx(0.35)
    # 75% secondary flag (0.32/0.40 = 0.80 >= 0.75), still a success
    sec = score([0.0] * 5 + [0.32] * 21)
    assert sec["success"] is True and sec["reached_75"] is True
    assert sec["max_fraction"] == pytest.approx(0.80)
    # never reaches 33%
    not_opened = score([0.0] * 5 + [0.1] * 25)
    assert not_opened["success"] is False and not_opened["failure_tag"] == "not_opened"
    # reaches 33% but holds only 10 intervals = 0.45 s < 1.0 s
    short = score([0.0] * 5 + [0.14] * 10)
    assert short["success"] is False and short["failure_tag"] == "not_held_1s"
    assert short["held_s"] == pytest.approx(0.45)
    # already open at start fails the start guard even if held long enough
    started = score([0.14] * 25)
    assert started["success"] is False and started["failure_tag"] == "started_open"


class _FakeDrawerEnv:
    def __init__(self, num_envs: int, early_done: dict[int, int] | None = None) -> None:
        self.num_envs = num_envs
        self.early_done = early_done or {}
        self.slot = [{"seed": 0, "step": 0, "q": 0.0, "done": True, "applied": []} for _ in range(num_envs)]
        self.history: dict[int, list[np.ndarray]] = {}

    def _obs(self) -> dict:
        q = np.asarray([s["q"] for s in self.slot], dtype=np.float32)
        raw = _drawer_raw(self.num_envs, q=q, frames=True, frame_size=224)
        done = np.zeros(self.num_envs, dtype=bool)
        for i, s in enumerate(self.slot):
            seed = int(s["seed"])
            raw["joint_pos"][i, 8] = float(seed) * 0.01 + 0.0001 * s["step"]
            limit = self.early_done.get(seed)
            if not s["done"] and limit is not None and s["step"] >= limit:
                s["done"] = True
            done[i] = bool(s["done"])
        raw["done"] = done
        return raw

    def reset_slots(self, slot_indices, seeds):
        for slot, seed in zip(slot_indices, seeds, strict=True):
            self.slot[slot] = {"seed": int(seed), "step": 0, "q": 0.0, "done": False, "applied": []}
            self.history[int(seed)] = []
        return self._obs()

    def step(self, actions):
        for i, s in enumerate(self.slot):
            if s["done"]:
                continue
            act = np.asarray(actions[i], dtype=np.float32).copy()
            s["applied"].append(act)
            self.history[s["seed"]].append(act)
            s["q"] = min(0.4, s["q"] + max(0.0, float(act[0])))
            s["step"] += 1
        return self._obs()


class _DummyDrawerChunkPolicy:
    chunk = 4

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        state = obs["observation.state"]
        batch = state.shape[0]
        out = np.zeros((batch, self.chunk, 7), dtype=np.float32)
        seed = state[:, 0] * 100.0
        for t in range(self.chunk):
            out[:, t, 0] = 0.02 + 0.001 * seed + 0.0001 * t
            out[:, t, 6] = 1.0
        return out


def test_drawer_parallel_rollout_matches_sequential_with_early_resets():
    seeds = [1, 2, 3, 4, 5, 6]
    early = {2: 3, 5: 2}
    max_steps = 6

    def run(parallel: int):
        env = _FakeDrawerEnv(parallel, early_done=early)
        policy = _DummyDrawerChunkPolicy()
        res = drawer_rollout.run_drawer_rollout(
            env, policy, seeds, max_episode_steps=max_steps, dt=0.05, task="drawer",
        )
        return res, {seed: [a.copy() for a in arr] for seed, arr in env.history.items()}

    res_par, applied_par = run(len(seeds))
    records_seq = []
    applied_seq: dict[int, list[np.ndarray]] = {}
    for seed in seeds:
        env = _FakeDrawerEnv(1, early_done=early)
        policy = _DummyDrawerChunkPolicy()
        res = drawer_rollout.run_drawer_rollout(
            env, policy, [seed], max_episode_steps=max_steps, dt=0.05, task="drawer",
        )
        records_seq.extend(res["episodes"])
        applied_seq[seed] = [a.copy() for a in env.history[seed]]
    assert [r["seed"] for r in res_par["episodes"]] == seeds
    assert [r["seed"] for r in records_seq] == seeds
    for seed in seeds:
        n_steps = early.get(seed, max_steps)
        assert len(applied_par[seed]) == n_steps
        assert len(applied_seq[seed]) == n_steps
        for a_par, a_seq in zip(applied_par[seed], applied_seq[seed], strict=True):
            assert np.allclose(a_par, a_seq)
        # first action after reset derives from the NEW seed observation (seed encoded in joint_pos[8])
        assert applied_seq[seed][0][0] == pytest.approx(0.02 + 0.001 * seed, abs=1e-4)
    for rp, rs in zip(res_par["episodes"], records_seq, strict=True):
        assert rp == rs
        assert "failure_tag" in rp and "held_s" in rp and "max_fraction" in rp


def test_drawer_results_row_schema_and_csv(tmp_path):
    row = drawer_rollout.drawer_results_row(
        cell_id="act__vision__n500__steps100000__learned",
        algo="act", obs_variant="vision", data_source="rl_teacher", n_demos=500, steps=100000,
        seed=1000, n_eval=50, successes=20, successes_75=5, expert_successes=36,
        env_id="Cerberus-Go2Arx5-ArticulatedOpen-v0", scene="lab_cabinet_drawer",
        dataset_id="drawer_rl_teacher", predicate_version="articulated_open_strict_v1",
        predicate="articulated_open_strict_v1:open_fraction>=0.33_held_1.0s;secondary>=0.75",
        open_threshold=0.33, hold_time_s=1.0, secondary_open_threshold=0.75,
        commit="abc", pretrained_backbone_loaded=True,
    )
    assert tuple(row) == drawer_rollout.DRAWER_RESULTS_COLUMNS
    assert set(drawer_rollout.RESULTS_COLUMNS) < set(drawer_rollout.DRAWER_RESULTS_COLUMNS)
    assert row["success_rate_33"] == pytest.approx(0.4)
    assert row["success_rate_75"] == pytest.approx(0.1)
    assert row["successes_75"] == 5
    assert 0.0 <= row["wilson_lo"] <= row["success_rate_33"] <= row["wilson_hi"] <= 1.0
    csv_path = tmp_path / "results.csv"
    drawer_rollout.upsert_drawer_results_row(csv_path, row)
    row2 = dict(row, cell_id="teacher__vision", successes=36, successes_75=9)
    drawer_rollout.upsert_drawer_results_row(csv_path, row2)
    drawer_rollout.upsert_drawer_results_row(csv_path, dict(row, successes=21))
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["cell_id"] for r in rows] == ["teacher__vision", row["cell_id"]]
    assert rows[1]["successes"] == "21"
    assert rows[1]["predicate"].startswith("articulated_open_strict_v1")
    assert "predicate" in rows[0] and "hold_time_s" in rows[0]


def test_drawer_episode_json_includes_predicate_fields(tmp_path):
    records = [{
        "seed": 1000, "success": True, "reached_33": True, "reached_75": False,
        "failure_tag": "success", "max_fraction": 0.5, "held_s": 1.25,
        "step_first_33": 12, "step_first_75": None, "steps": 40, "reason": "ok",
    }]
    paths = drawer_rollout.write_drawer_episode_records(tmp_path, "cell", records)
    doc = json.loads(paths[0].read_text())
    assert doc["seed"] == 1000 and doc["success"] is True and doc["reached_75"] is False
    assert doc["predicate_version"] == "articulated_open_strict_v1"
    assert doc["max_fraction"] == 0.5 and doc["held_s"] == 1.25
    assert doc["step_first_33"] == 12 and doc["failure_tag"] == "success"


def test_pick_place_video_default_order_unchanged_and_drawer_order_wrist_global(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    seen = []
    for order, cell in ((("global", "wrist"), "pick_cell"), (("wrist", "global"), "drawer_cell")):
        collector = videos.VideoCollector(
            tmp_path / cell, "cell", fps=20, max_successes=1, max_failures=0, order=order,
        )
        for _ in range(3):
            collector.on_step(0, 1, _drawer_raw(1, frames=True))
        collector.on_episode_end(0, {"seed": 1000, "success": True, "failure_tag": "success"})
        assert len(collector.written) == 1
        path = Path(collector.written[0])
        assert path.is_file() and path.stat().st_size > 0
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=False,
        )
        assert proc.returncode == 0
        frame = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(32, 64, 3)
        left, right = frame[:, :32], frame[:, 32:]
        seen.append((order, float(left[..., 0].mean()), float(right[..., 2].mean())))
    # global|wrist: left is blue-ish global, right is red-ish wrist; wrist|global reverses.
    # explicit pixel-order proof on the decoded first frame colors
    _, pick_left_r, pick_right_b = seen[0]
    _, drawer_left_r, drawer_right_b = seen[1]
    assert drawer_left_r > 100.0 and pick_left_r < 100.0
    assert drawer_right_b > 100.0


def test_drawer_checkpoint_and_seed_validation(tmp_path):
    assert eval_cli.fixed_seeds(3, 1000) == [1000, 1001, 1002]
    with pytest.raises(eval_cli.EvalCliError):
        eval_cli.fixed_seeds(0, 1000)
    teacher_ckpt = tmp_path / "model_98.pt"
    teacher_ckpt.write_bytes(b"x")
    assert eval_cli.validate_teacher_checkpoint(teacher_ckpt) == teacher_ckpt
    with pytest.raises(eval_cli.EvalCliError):
        eval_cli.validate_teacher_checkpoint(tmp_path / "missing.pt")
    ckpt = tmp_path / "pretrained_model"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    assert eval_cli.validate_lerobot_checkpoint(ckpt) == ckpt
    best = tmp_path / "best" / "pretrained_model"
    best.mkdir(parents=True)
    (best / "config.json").write_text("{}")
    with pytest.raises(eval_cli.EvalCliError):
        eval_cli.validate_lerobot_checkpoint(best)


def test_drawer_camera_output_conversion_shapes():
    arr = np.zeros((2, 4, 4, 3), dtype=np.float32)
    arr[..., 0] = 1.0
    arr[..., 2] = 0.5
    out = drawer_sim._camera_rgb_array(arr, 2, "wrist_cam", resolution=4)
    assert out.shape == (2, 4, 4, 3) and out.dtype == np.uint8
    assert int(out[0, 0, 0, 0]) == 255 and int(out[0, 0, 0, 1]) == 0
    # Single-env HxWxC accepted only for num_envs=1 (recorder never broadcasts one frame to N envs).
    out1 = drawer_sim._camera_rgb_array(
        np.zeros((4, 4, 4), dtype=np.uint8), 1, "global_cam", resolution=4
    )
    assert out1.shape == (1, 4, 4, 3)
    with pytest.raises(contract.EvalContractError, match="batch"):
        drawer_sim._camera_rgb_array(np.zeros((1, 4, 4, 3), dtype=np.uint8), 3, "global_cam", resolution=4)
    # RGBA drops alpha; HxW grayscale repeats to 3 channels; wrong resolution/channels fail.
    out_rgba = drawer_sim._camera_rgb_array(
        np.zeros((1, 4, 4, 4), dtype=np.uint8), 1, "global_cam", resolution=4
    )
    assert out_rgba.shape == (1, 4, 4, 3)
    out2 = drawer_sim._camera_rgb_array(
        np.zeros((4, 4, 1), dtype=np.uint8), 1, "global_cam", resolution=4
    )
    assert out2.shape == (1, 4, 4, 3)
    with pytest.raises(contract.EvalContractError, match="resolution"):
        drawer_sim._camera_rgb_array(np.zeros((2, 4, 4, 3), dtype=np.uint8), 2, "global_cam", resolution=8)
    with pytest.raises(contract.EvalContractError, match="RGB conversion"):
        drawer_sim._camera_rgb_array(np.zeros((2, 4, 4, 2), dtype=np.uint8), 2, "global_cam", resolution=4)


def test_grab_drawer_cameras_and_teacher_policy_adapter():
    class _FakeData:
        def __init__(self, arr):
            self.output = {"rgb": arr}

    class _FakeSensor:
        def __init__(self, arr):
            self.data = _FakeData(arr)

    class _FakeScene:
        def __getitem__(self, key):
            if key == "wrist_cam":
                return _FakeSensor(np.full((2, 224, 224, 3), 40, dtype=np.uint8))
            if key == "global_cam":
                return _FakeSensor(np.full((2, 224, 224, 3), 90, dtype=np.uint8))
            raise KeyError(key)

    class _FakeSim:
        def render(self):
            raise RuntimeError("no renderer in CPU test")

    class _FakeEnv:
        num_envs = 2
        scene = _FakeScene()
        sim = _FakeSim()

    frames = drawer_sim._grab_drawer_cameras(_FakeEnv(), resolution=224)
    assert set(frames) == {"wrist_cam_rgb", "global_cam_rgb"}
    assert frames["wrist_cam_rgb"].shape == (2, 224, 224, 3)
    assert int(frames["wrist_cam_rgb"].mean()) == 40
    assert int(frames["global_cam_rgb"].mean()) == 90
    with pytest.raises(contract.EvalContractError, match="resolution"):
        drawer_sim._grab_drawer_cameras(_FakeEnv(), resolution=128)

    class _FakeNoCam:
        num_envs = 1
        sim = _FakeSim()

        class scene:
            def __getitem__(self, key):
                raise KeyError(key)

    with pytest.raises(contract.EvalContractError, match="no .* camera sensor"):
        drawer_sim._grab_drawer_cameras(_FakeNoCam(), resolution=224)
    # Teacher policy adapter: first 7 dims of the 10-D PPO output, TensorDict wrapped for the policy.
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensordict")

    class _FakePPO:
        def __call__(self, obs):
            assert tuple(obs.batch_size) == (2,)
            assert tuple(obs["policy"].shape) == (2, 3)
            out = torch.zeros((2, 10), dtype=torch.float32)
            out[:, 6] = -1.0
            return out

    policy = drawer_sim.TeacherEvalPolicy(_FakePPO(), device="cpu")
    assert policy.uses_raw_obs is True
    policy.reset_slots([0, 1], [1, 2])
    action = policy({"teacher_obs": {"policy": np.zeros((2, 3), dtype=np.float32)}})
    assert action.shape == (2, 7)
    assert np.allclose(action[:, 6], -1.0)


def test_drawer_eval_cli_launches_kit_before_sim_and_guards_app_close():
    import ast

    src = (ROOT / "scripts" / "eval_drawer_il.py").read_text()
    tree = ast.parse(src)
    # Top-level imports must stay pure (no isaaclab/simulator or drawer_sim import).
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all("isaaclab" not in a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("isaaclab"), mod
            assert mod != "policy.manipulation.eval.drawer_sim", mod
    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [n for n in ast.walk(main_fn) if isinstance(n, ast.Call)]
    app_line = None
    run_line = None
    for call in calls:
        name = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "id", "")
        if name == "AppLauncher":
            app_line = call.lineno
        if name == "_run_after_launch":
            run_line = call.lineno
    assert app_line is not None and run_line is not None and app_line < run_line
    assert "from isaaclab.app import AppLauncher" in src
    # app.close() is inside the exact traceback-preserving guard (never exits 0 on failure).
    assert "except BaseException:" in src and "traceback.print_exc()" in src
    assert "os._exit(3)" in src and "sys.stdout.flush()" in src and "sys.stderr.flush()" in src
    assert "args.enable_cameras = True" in src


def test_drawer_build_env_reuses_recorder_construction(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from scripts.box_g import record_teacher_rollouts as rec

    seen = {}

    class _FakeEnv:
        step_dt = 0.05

        def __init__(self):
            self.cfg = SimpleNamespace(episode_length_s=0.0)

    class _FakeCfg:
        cameras_enabled = True
        scene = SimpleNamespace(wrist_cam=object(), global_cam=object())
        episode_length_s = 0.0

    def fake_create_env(args, *, num_envs, effective_cfg_path, effective_cfg):
        seen["args"] = args
        seen["num_envs"] = num_envs
        seen["effective_cfg_path"] = Path(effective_cfg_path)
        seen["effective_cfg"] = effective_cfg
        return _FakeEnv(), _FakeCfg()

    monkeypatch.setattr(rec, "_create_env", fake_create_env)
    cfg_dir = tmp_path / "eff"
    state = drawer_sim.build_drawer_eval_env({
        "parallel_envs": 8, "max_episode_steps": 600, "dt": 0.05, "seed": 1000,
        "device": "cuda:0", "resolution": 224, "scene": "lab_cabinet_drawer",
        "effective_config_dir": cfg_dir,
    })
    assert seen["num_envs"] == 8
    assert seen["args"].steps == 600 and seen["args"].task == "drawer"
    assert seen["args"].leg_models is None and seen["args"].device == "cuda:0"
    assert seen["effective_cfg_path"] == cfg_dir / "teacher_effective.yaml"
    eff = __import__("yaml").safe_load(seen["effective_cfg_path"].read_text())
    assert eff["recipe"]["cameras"] is True
    assert eff["recipe"]["switches"]["start_open_curriculum"] is False
    assert eff["recipe"]["pin_base"] is True
    assert state["env_id"] == rec.TASK_ID_DRAWER
    assert state["camera_sensors"] == {"wrist": "wrist_cam", "global": "global_cam"}
    assert state["effective_teacher_config"] == str(cfg_dir / "teacher_effective.yaml")
    # Horizon extends one step past max_steps so Kit does not auto-reset on the final eval step.
    assert state["env_cfg"].episode_length_s == pytest.approx(601 * 0.05)
    assert state["env"].cfg.episode_length_s == pytest.approx(601 * 0.05)
    assert state["contract_dt"] == 0.05 and state["dt"] == 0.05
    # A non-pinned recipe is refused before env construction.
    bad = tmp_path / "teacher_unpinned.yaml"
    raw = __import__("yaml").safe_load(
        (ROOT / "policy/manipulation/skills/articulated_open/teacher.yaml").read_text()
    )
    raw["recipe"]["pin_base"] = False
    bad.write_text(__import__("yaml").safe_dump(raw, sort_keys=False))
    seen.clear()
    with pytest.raises(contract.EvalContractError, match="pin_base"):
        drawer_sim.build_drawer_eval_env({
            "parallel_envs": 8, "max_episode_steps": 600, "seed": 1000,
            "teacher_config": str(bad), "effective_config_dir": tmp_path / "bad_eff",
        })
    assert not seen
