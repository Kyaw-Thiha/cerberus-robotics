"""CPU tests for the vision eval harness: contract, obs builder, parallel rollout, baselines, videos."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.datasets import obs_spec, vision_dataset
from policy.manipulation.datasets.obs_spec import selected_camera_resolution
from policy.manipulation.datasets.tests.synthetic_hdf5 import write_synthetic_hdf5
from policy.manipulation.eval import (
    baselines,
    contract,
    obs_builder,
    policy_loader,
    rollout,
    videos,
    vision_sim,
)
from scripts import eval_pick_place_vision as eval_cli


def _raw_obs_batch(batch: int, base: float = 0.0, frames: bool = False) -> dict:
    raw = {
        "joint_pos": np.zeros((batch, 20), dtype=np.float32),
        "gripper_pos": np.zeros((batch, 2), dtype=np.float32),
        "eef_pos": np.tile(np.asarray([base, 0.1, 0.3], dtype=np.float32), (batch, 1)),
        "eef_quat": np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (batch, 1)),
        "cube_pos": np.tile(np.asarray([1.84, -2.50, 0.32], dtype=np.float32), (batch, 1)),
        "cube_vel": np.zeros((batch, 3), dtype=np.float32),
        "eef_pos_full": np.tile(np.asarray([1.84, -2.50, 0.32], dtype=np.float32), (batch, 1)),
        "plate_center": np.tile(np.asarray([1.82, -2.68, 0.311], dtype=np.float32), (batch, 1)),
        "plate_half_extents": np.tile(np.asarray([0.05, 0.05], dtype=np.float32), (batch, 1)),
        "gripper_contact": np.zeros(batch, dtype=bool),
        "cube_quat": np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (batch, 1)),
        "cube_pose": np.tile(np.asarray([1.84, -2.50, 0.32, 0, 0, 0, 1], dtype=np.float32), (batch, 1)),
        "plate_pose": np.tile(np.asarray([1.82, -2.68, 0.306, 0, 0, 0, 1], dtype=np.float32), (batch, 1)),
    }
    raw["joint_pos"][:, 8] = base
    if frames:
        arr = np.zeros((batch, selected_camera_resolution(), selected_camera_resolution(), 3), dtype=np.uint8)
        arr[..., 0] = 10
        arr[..., 1] = 20
        arr[..., 2] = 30
        raw["images"] = {"wrist_cam_rgb": arr}
    return raw


def test_obs_builder_vision_shapes_rgb_order_and_range():
    spec = obs_spec.load_observation_spec()
    raw = _raw_obs_batch(2, base=0.5, frames=True)
    obs = obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="vision")
    assert set(obs) == {"observation.state", "observation.images.wrist"}
    assert obs["observation.state"].shape == (2, 15)
    assert obs["observation.state"].dtype == np.float32
    wrist = obs["observation.images.wrist"]
    assert wrist.shape == (2, 3, selected_camera_resolution(), selected_camera_resolution()) and wrist.dtype == np.float32
    # RGB order preserved: R=10/255, G=20/255, B=30/255 (no BGR swap), range in [0,1]
    assert wrist[0, 0, 0, 0] == pytest.approx(10 / 255.0, abs=1e-6)
    assert wrist[0, 1, 0, 0] == pytest.approx(20 / 255.0, abs=1e-6)
    assert wrist[0, 2, 0, 0] == pytest.approx(30 / 255.0, abs=1e-6)
    assert float(wrist.min()) >= 0.0 and float(wrist.max()) <= 1.0
    assert "observation.images.global" not in obs
    legacy = _raw_obs_batch(1, frames=True)
    legacy["images"]["global_cam_rgb"] = legacy["images"]["wrist_cam_rgb"].copy()
    with pytest.raises(obs_builder.ObservationBuilderError, match="ARM-mounted only"):
        obs_builder.build_eval_observation_batch(legacy, spec=spec, obs_variant="vision")
    assert obs_builder.assert_eval_observation(obs, spec=spec, obs_variant="vision") == []


def test_obs_builder_privileged_env_state_base_frame():
    spec = obs_spec.load_observation_spec()
    raw = _raw_obs_batch(1)
    obs = obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="privileged")
    assert set(obs) == {"observation.state", "observation.environment_state"}
    env_state = obs["observation.environment_state"]
    assert env_state.shape == (1, 14)
    assert env_state[0, :3] == pytest.approx([0.34, 0.10, -0.015], abs=1e-5)
    assert env_state[0, 7:10] == pytest.approx([0.32, -0.08, -0.029], abs=1e-5)
    assert obs_builder.assert_eval_observation(obs, spec=spec, obs_variant="privileged") == []


def test_obs_builder_rejects_bad_dtype_and_resolution():
    spec = obs_spec.load_observation_spec()
    raw = _raw_obs_batch(1, frames=True)
    raw["images"]["wrist_cam_rgb"] = raw["images"]["wrist_cam_rgb"].astype(np.float32)
    with pytest.raises(obs_builder.ObservationBuilderError, match="uint8"):
        obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="vision")


def test_contract_assertions_and_abort():
    spec = obs_spec.load_observation_spec()
    runtime = eval_cli._expected_runtime_from_spec(spec)
    text = json.dumps(runtime)
    contract_obj = dict(json.loads(text))
    contract_obj["dataset_id"] = "ds"
    contract_obj["predicate_version"] = "pick_place_strict_v1"
    contract.assert_runtime_contract(contract_obj, runtime)
    bad = dict(runtime)
    bad["image_resolution"] = [128, 128]
    with pytest.raises(contract.EvalContractError, match="image_resolution"):
        contract.assert_runtime_contract(contract_obj, bad)
    bad2 = dict(runtime)
    bad2["env_id"] = "other_env"
    with pytest.raises(contract.EvalContractError, match="env_id"):
        contract.assert_runtime_contract(contract_obj, bad2)
    bad3 = dict(runtime)
    bad3["control_rate_hz"] = 10.0
    with pytest.raises(contract.EvalContractError, match="control_rate_hz"):
        contract.assert_runtime_contract(contract_obj, bad3)
    # Dataset metadata stores the CLI ref while vision_sim reports the resolved Arena scene id.
    resolved = dict(runtime)
    resolved["scene"] = "lightwheel_kitchen_one_wall_coastal"
    assert contract_obj["scene"] == "lightwheel:1:1"
    contract.assert_runtime_contract(contract_obj, resolved)
    contract.assert_runtime_contract(resolved, contract_obj)  # both sides normalized
    real_mismatch = dict(resolved)
    real_mismatch["scene"] = "lightwheel_kitchen_one_wall_farmhouse1"
    with pytest.raises(contract.EvalContractError, match="scene"):
        contract.assert_runtime_contract(contract_obj, real_mismatch)


def test_load_dataset_contract_from_converted_dataset(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("pyarrow")
    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    root = tmp_path / "out" / "pick_place_privileged"
    eps = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="privileged")
    vision_dataset.write_vision_dataset(
        eps, root, repo_id="pick_place_privileged", obs_variant="privileged",
        fps=20.0, source_hdf5=str(hdf5),
    )
    loaded = contract.load_dataset_contract(root)
    assert loaded["obs_variant"] == "privileged"
    assert loaded["env_id"] == "go2_arx5_kitchen_pick_and_place"
    assert loaded["scene"] == "lightwheel:1:1"
    assert loaded["control_rate_hz"] == 20
    assert loaded["image_resolution"] == [selected_camera_resolution()] * 2
    assert loaded["camera_sensors"] == {"wrist": "wrist_cam"}
    assert loaded["predicate_version"] == "pick_place_strict_v1"


class _FakeEnv:
    """Deterministic tiny env: state evolves from seed + action; some seeds finish early."""

    def __init__(self, num_envs: int, early_done: dict[int, int] | None = None) -> None:
        self.num_envs = num_envs
        self.early_done = early_done or {}
        self.slot: list[dict] = [
            {"seed": 0, "step": 0, "done": True, "applied": []} for _ in range(num_envs)
        ]
        self.history: dict[int, list[np.ndarray]] = {}

    def _obs(self) -> dict:
        b = self.num_envs
        raw = _raw_obs_batch(b)
        done = np.zeros(b, dtype=bool)
        for i, s in enumerate(self.slot):
            seed = s["seed"]
            raw["joint_pos"][i, 8] = float(seed) * 0.01 + 0.001 * s["step"]
            raw["eef_pos"][i] = [float(seed) * 0.1, 0.2, 0.3 + 0.01 * s["step"]]
            raw["cube_pos"][i] = [float(seed) * 0.1, 0.2, 0.3 + 0.01 * s["step"]]
            raw["cube_pose"][i, :3] = raw["cube_pos"][i]
            limit = self.early_done.get(seed)
            if not s["done"] and limit is not None and s["step"] >= limit:
                s["done"] = True
            if s["done"]:
                done[i] = True
        raw["done"] = done
        return raw

    def reset_slots(self, slot_indices, seeds):
        for slot, seed in zip(slot_indices, seeds, strict=True):
            self.slot[slot] = {"seed": int(seed), "step": 0, "done": False, "applied": []}
            self.history[int(seed)] = []
        return self._obs()

    def step(self, actions):
        for i, s in enumerate(self.slot):
            if s["done"]:
                continue
            act = np.asarray(actions[i], dtype=np.float32).copy()
            s["applied"].append(act)
            self.history[s["seed"]].append(act)
            s["step"] += 1
        return self._obs()


class _DummyChunkPolicy:
    """Chunk policy: chunk value derives from the current observation (seed encoded in state[0])."""

    chunk = 4

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, obs):
        self.calls += 1
        state = obs["observation.state"]
        batch = state.shape[0]
        out = np.zeros((batch, self.chunk, 7), dtype=np.float32)
        for t in range(self.chunk):
            out[:, t, 0] = state[:, 0] * 100.0 + t
            out[:, t, 6] = 1.0
        return out


def test_parallel_rollout_matches_sequential_and_no_stale_queue_after_early_finish():
    seeds = [1, 2, 3, 4, 5, 6, 7, 8]
    early = {2: 3, 5: 2}  # slots finish early and pick up the next seed mid-run
    max_steps = 6

    def run(parallel: int, early_map: dict[int, int]):
        env = _FakeEnv(parallel, early_done=early_map)
        policy = _DummyChunkPolicy()
        res = rollout.run_rollout(
            env, policy, seeds, max_episode_steps=max_steps, obs_variant="privileged",
        )
        applied = {seed: [a.copy() for a in arrs] for seed, arrs in env.history.items()}
        return res, applied

    res8, applied8 = run(8, early)
    # sequential: one env, run all seeds with same early-done map
    res1_list = []
    applied1: dict[int, list] = {}
    for seed in seeds:
        env = _FakeEnv(1, early_done=early)
        policy = _DummyChunkPolicy()
        res = rollout.run_rollout(env, policy, [seed], max_episode_steps=max_steps, obs_variant="privileged")
        res1_list.extend(res["episodes"])
        applied1[seed] = [a.copy() for a in env.slot[0]["applied"]]
    assert len(res8["episodes"]) == len(seeds)
    assert [r["seed"] for r in res8["episodes"]] == seeds
    assert [r["seed"] for r in res1_list] == seeds
    for seed in seeds:
        n_steps = early.get(seed, max_steps)
        assert len(applied8[seed]) == n_steps
        assert len(applied1[seed]) == n_steps
        for a8, a1 in zip(applied8[seed], applied1[seed], strict=True):
            assert np.allclose(a8, a1), (seed, a8, a1)
        # first action after reset must be derived from the new seed's obs (x=seed/10 -> *100 = seed*10)
        assert applied1[seed][0][0] == pytest.approx(float(seed), abs=1e-4)
    for r8, r1 in zip(res8["episodes"], res1_list, strict=True):
        assert r8 == r1


def test_action_queue_per_env_clear_and_chunk():
    q = rollout.ActionQueue()
    q.push_chunk(np.arange(14, dtype=np.float32).reshape(2, 7))
    assert len(q) == 2
    assert q.pop()[0] == 0.0
    assert q.pop()[6] == 13.0
    assert q.pop() is None
    q.push_chunk(np.ones(7, dtype=np.float32))
    q.clear()
    assert len(q) == 0


def test_failure_tags_from_predicate_subflags():
    from types import SimpleNamespace

    def res(**kw):
        base = {
            "strict_success": False, "picked": True, "held_through": True, "released": True,
            "rests_on_plate": False, "lifted": True, "transported": True, "descended": True,
        }
        base.update(kw)
        return SimpleNamespace(**base)

    assert rollout._failure_tag(res(strict_success=True, rests_on_plate=True)) == "success"
    assert rollout._failure_tag(res(picked=False)) == "no_grasp"
    assert rollout._failure_tag(res(held_through=False)) == "dropped"
    assert rollout._failure_tag(res(rests_on_plate=False)) == "placed_outside"
    assert rollout._failure_tag(res(lifted=False, rests_on_plate=True)) == "other"
    assert rollout._failure_tag(res(released=False)) == "timeout"


def test_score_trajectory_grasp_and_drop_steps():
    slot = rollout._Slot(0)
    slot.cube_pos = [np.asarray([0.0, 0.0, 0.0])] * 4
    slot.cube_vel = [np.zeros(3)] * 4
    slot.ee_pos = [np.asarray([0.0, 0.0, 0.0])] * 4
    slot.closed = [False, True, True, True]
    slot.contact = [False, True, False, False]
    slot.step = 4
    # manually simulate first grasp index 1 and drop index 2 via helper semantics
    slot.first_grasp = 1
    slot.first_drop = 2
    out = rollout.score_trajectory(
        slot, np.asarray([0.0, 0.0, 0.0]), np.asarray([0.05, 0.05]), 0.05,
        predicate_fn=lambda traj: type("R", (), {
            "strict_success": False, "picked": True, "held_through": False, "released": False,
            "rests_on_plate": False, "lifted": False, "transported": False, "descended": False,
            "reason": "x",
        })(),
    )
    assert out["failure_tag"] == "dropped"
    assert out["step_first_grasp"] == 1 and out["step_first_drop"] == 2


def test_results_row_and_episode_json(tmp_path):
    row = rollout.results_row(
        cell_id="c1", algo="act", obs_variant="vision", data_source="scripted", n_demos=100,
        steps=100000, seed=1000, n_eval=50, successes=20, expert_successes=50,
        env_id="go2_arx5_kitchen_pick_and_place", scene="lightwheel:1:1", dataset_id="ds",
        predicate_version="pick_place_strict_v1", commit="abc123", pretrained_backbone_loaded=True,
        deviations="",
    )
    assert list(row.keys()) == list(rollout.RESULTS_COLUMNS)
    assert row["wilson_lo"] < 0.4 < row["wilson_hi"]
    csv_path = rollout.upsert_results_row(tmp_path / "results.csv", row)
    row2 = dict(row, cell_id="c2", successes=30)
    rollout.upsert_results_row(csv_path, row2)
    lines = csv_path.read_text().strip().splitlines()
    assert len(lines) == 3
    paths = rollout.write_episode_records(tmp_path, "c1", [
        {"seed": 1000, "success": True, "failure_tag": "success", "step_first_grasp": 10,
         "step_first_drop": None, "steps": 600, "reason": "ok"}
    ])
    doc = json.loads(paths[0].read_text())
    assert doc["seed"] == 1000 and doc["success"] is True
    assert doc["step_first_grasp"] == 10 and doc["step_first_drop"] is None


def test_checkpoint_path_validation_and_backbone_checks(tmp_path):
    with pytest.raises(eval_cli.EvalCliError, match="best"):
        eval_cli.validate_checkpoint_path(tmp_path / "checkpoints" / "best" / "pretrained_model")
    ckpt = tmp_path / "ckpt" / "pretrained_model"
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text(json.dumps({"pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1"}))
    assert eval_cli.validate_checkpoint_path(ckpt) == ckpt
    assert policy_loader.checkpoint_pretrained_backbone_loaded(ckpt) is True
    log = tmp_path / "train.log"
    log.write_text("Creating policy\n'pretrained_backbone_weights': 'ResNet18_Weights.IMAGENET1K_V1'\n")
    check = policy_loader.check_pretrained_backbone_log(log)
    assert check["loaded"] is True
    assert check["predicted_backbone"] == "ResNet18_Weights.IMAGENET1K_V1"
    assert eval_cli.expert_health(45, 50) == {"rate": 0.9, "ok": True, "min_rate": 0.9}
    assert eval_cli.expert_health(44, 50)["ok"] is False


def test_baselines_replay_and_scripted_expert_action_shape():
    actions_by_seed = {7: np.arange(21, dtype=np.float32).reshape(3, 7)}
    replay = baselines.ReplayPolicy(actions_by_seed)
    replay.reset_slots([0], [7])
    raw = _raw_obs_batch(1)
    assert np.allclose(replay(raw)[0], actions_by_seed[7][0])
    assert np.allclose(replay(raw)[0], actions_by_seed[7][1])
    assert np.allclose(replay(raw)[0], actions_by_seed[7][2])
    hold = replay(raw)[0]
    assert hold[6] == 1.0 and np.allclose(hold[:6], 0.0)

    expert = baselines.ScriptedExpertPolicy()
    raw = _raw_obs_batch(1)
    raw["plate_center"][0] = [1.82, -2.68, 0.311]
    raw["eef_pos"][0] = [1.5, -2.6, 0.5]
    out = expert(raw)
    assert out.shape == (1, 7)
    assert out[0, 6] == 1.0  # ABOVE_PICK holds gripper open
    expert.reset_slots([0], [1])
    assert baselines.axis_angle_from_quat(np.asarray([0.0, 0.0, 0.0, 1.0])).tolist() == [0.0, 0.0, 0.0]


def test_video_collector_quota_and_side_by_side(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    collector = videos.VideoCollector(tmp_path, "cell0", fps=20, max_successes=3, max_failures=5)
    successes = 0
    failures = 0
    for ep in range(12):
        slot = ep % 2
        raw = _raw_obs_batch(1, frames=True)
        for _ in range(3):
            collector.on_step(slot, 1, raw)
        record = {"seed": 1000 + ep, "success": ep % 3 == 0, "failure_tag": "no_grasp"}
        if record["success"]:
            successes += 1
        else:
            failures += 1
        collector.on_episode_end(slot, record)
    assert collector.successes_written == min(3, successes)
    assert collector.failures_written == min(5, failures)
    assert len(collector.written) == collector.successes_written + collector.failures_written
    assert all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in collector.written)
    selected = videos.select_video_episodes(
        [{"seed": 1, "success": True, "failure_tag": "success"},
         {"seed": 2, "success": False, "failure_tag": "no_grasp"},
         {"seed": 3, "success": True, "failure_tag": "success"}],
        max_successes=1, max_failures=1,
    )
    assert [r["seed"] for r in selected] == [1, 2]

def test_effective_eval_spec_reports_padboxes_and_flags():
    eff = vision_sim.effective_eval_spec({
        "parallel_envs": 4, "max_episode_steps": 600, "dt": 0.05, "seed": 1000,
        "device": "cuda:0",
    })
    assert eff["asset_basename"] == "go2_arx5_padboxes.usd"
    assert eff["asset"].endswith("go2_arx5_padboxes.usd")
    assert eff["pad_box_thickness_mm"] == 5.0
    assert eff["drive_stiffness"] == 1000.0
    assert eff["drive_damping"] == 100.0
    assert eff["drive_effort"] == 50.0
    assert eff["hold"] == "as_run"
    assert eff["grasp_yaw_deg"] == 0.0
    assert eff["grasp_pitch_deg"] == 90.0
    assert eff["strict_place_flow"] is True
    assert eff["strict_place_half_extents_m"] == [0.05, 0.05]
    assert eff["strict_place_z_tol_m"] == 0.015
    assert eff["strict_place_rest_s"] == 1.0
    assert eff["camera_mode"] == "arm"
    assert eff["camera_resolution"] == selected_camera_resolution()
    assert eff["enable_cameras"] is True
    assert eff["pre_settle_steps"] == 10
    assert eff["parallel_envs"] == 4
    assert eff["max_episode_steps"] == 600
    assert eff["seed"] == 1000
    line = vision_sim.format_effective_spec_line(eff)
    assert line.startswith("[eval] effective spec: ")
    doc = json.loads(line.split(": ", 1)[1])
    assert doc["asset_basename"] == "go2_arx5_padboxes.usd"
    assert doc["strict_place_flow"] is True


def test_scripted_expert_effective_spec_matches_recorder_flags():
    sp = baselines.ScriptedExpertPolicy(control_dt=0.05).effective_spec()
    assert sp["hold_mode"] == "as_run"
    assert sp["grasp_yaw_deg"] == 0.0
    assert sp["grasp_pitch_deg"] == 90.0
    assert sp["strict_place_flow"] is True
    assert sp["strict_place_half_extents_m"] == [0.05, 0.05]
    assert sp["strict_place_z_tol_m"] == 0.015
    assert sp["strict_rest_s"] == 1.0
    assert sp["max_phase_steps"] == 300
    assert sp["pre_settle_steps"] == 10
    assert sp["control_dt"] == 0.05
    assert sp["cube_size"] == 0.04


def test_scripted_expert_presettle_uses_fresh_obs_and_keeps_per_slot_state():
    stale = _raw_obs_batch(2)
    # A stale end-effector orientation from the previous episode (top-down pitch 90 deg).
    stale["eef_quat"][:] = [0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)]
    stale["eef_pos"][:] = [1.5, -2.6, 0.5]
    expert = baselines.ScriptedExpertPolicy(pre_settle_steps=3)
    expert.reset_slots([0, 1], [1000, 1001])
    hold = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for _ in range(3):
        out = expert(stale)
        assert np.allclose(out, np.tile(hold, (2, 1)))
        assert expert._slots == {}
    fresh = _raw_obs_batch(2)
    fresh["eef_pos"][:] = [1.5, -2.6, 0.5]
    fresh["cube_pos"][1] = [1.85, -2.50, 0.32]
    fresh["plate_center"][1] = [1.84, -2.60, 0.311]
    out = expert(fresh)
    assert out.shape == (2, 7)
    assert set(expert._slots) == {0, 1}
    assert expert._slots[0]["machine"] is not expert._slots[1]["machine"]
    # q_des is built from the FRESH identity eef_quat, not the stale top-down one.
    q_des_expected = baselines.quat_mul(
        baselines.quat_from_axis_angle((0.0, 0.0, 1.0), 0.0),
        baselines.quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(90.0)),
    )
    assert np.allclose(expert._slots[0]["q_des"], q_des_expected, atol=1e-6)
    machine0 = expert._slots[0]["machine"]
    expert.reset_slots([1], [1002])
    assert expert._slots[0]["machine"] is machine0
    assert 1 not in expert._slots
    out = expert(fresh)
    assert np.allclose(out[1], hold)  # slot 1 is pre-settling again
    assert expert._slots[0]["machine"] is machine0  # slot 0 keeps its independent machine


def test_offset_targets_forward_matches_recorder_helper():
    pick, place = baselines.offset_targets_forward(
        [1.84, -2.50, 0.32], [1.84, -2.60, 0.291], (1.50, -2.60), 0.01, 0.02
    )
    norm = math.hypot(0.34, 0.10)
    ux, uy = 0.34 / norm, 0.10 / norm
    assert pick == pytest.approx([1.84 - 0.01 * ux, -2.50 - 0.01 * uy, 0.32])
    assert place == pytest.approx([1.84 - 0.03 * ux, -2.60 - 0.03 * uy, 0.291])


def test_env_adapter_reset_slots_converts_numpy_initial_state_to_torch():
    torch = pytest.importorskip("torch")

    class _Data:
        def __init__(self, pos, quat):
            self.root_pos_w = torch.tensor([pos], dtype=torch.float32)
            self.root_lin_vel_w = torch.zeros((1, 3), dtype=torch.float32)
            self.root_quat_w = torch.tensor([quat], dtype=torch.float32)

    class _Asset:
        def __init__(self, pos, quat):
            self.data = _Data(pos, quat)

    class _Scene:
        def __init__(self):
            self.env_origins = torch.zeros((1, 3), dtype=torch.float32)
            self._assets = {
                "dex_cube": _Asset([1.84, -2.50, 0.324], [0.0, 0.0, 0.0, 1.0]),
                "go2_arx5_plate": _Asset([1.84, -2.60, 0.306], [0.0, 0.0, 0.0, 1.0]),
            }
            self.writes = 0

        def __getitem__(self, key):
            return self._assets[key]

        def write_data_to_sim(self):
            self.writes += 1

    class _Sim:
        def __init__(self):
            self.forwards = 0

        def forward(self):
            self.forwards += 1

    class _ObservationManager:
        def __init__(self):
            self.calls = 0

        def compute(self):
            self.calls += 1
            return {
                "policy": {
                    "joint_pos": torch.zeros((1, 20), dtype=torch.float32),
                    "gripper_pos": torch.zeros((1, 2), dtype=torch.float32),
                    "eef_pos": torch.tensor([[1.7, -2.6, 0.56]], dtype=torch.float32),
                    "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32),
                }
            }

    class _Probe:
        def contact(self, i):
            return False

    class _Env:
        """Mimics IsaacLab scene.reset_to: every state leaf is cloned as a tensor."""

        def __init__(self):
            self.device = torch.device("cpu")
            self.scene = _Scene()
            self.sim = _Sim()
            self.observation_manager = _ObservationManager()
            self.resets = []

        def reset_to(self, state, env_ids, is_relative=False):
            seen = {}

            def walk(node, path=""):
                if isinstance(node, dict):
                    for key, value in node.items():
                        walk(value, f"{path}/{key}")
                    return
                cloned = node.clone()  # raises AttributeError for numpy leaves
                assert torch.is_tensor(cloned) and cloned.device == self.device
                seen[path] = cloned

            walk(state)
            self.resets.append((seen, env_ids.tolist(), is_relative))

    env = _Env()
    state = {
        "num_envs": 1,
        "env": env,
        "pick_name": "dex_cube",
        "plate_name": "go2_arx5_plate",
        "plate_half_extents": [0.05, 0.05],
        "plate_thickness_m": 0.01,
        "env_id": "go2_arx5_kitchen_pick_and_place",
        "scene": "lightwheel:1:1",
        "camera_mode": "arm",
        "camera_sensors": {"wrist": "wrist_cam"},
        "image_resolution": [selected_camera_resolution()] * 2,
        "control_rate_hz": 20.0,
        "dt": 0.05,
        "probe": _Probe(),
    }
    initial = {
        "articulation": {
            "robot": {
                "root_pose": np.asarray([[1.5, -2.6, 0.329, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                "root_velocity": np.zeros((1, 6), dtype=np.float32),
                "joint_position": np.zeros((1, 20), dtype=np.float32),
                "joint_velocity": np.zeros((1, 20), dtype=np.float32),
            }
        },
        "rigid_object": {
            "dex_cube": {
                "root_pose": np.asarray([[1.842, -2.501, 0.324, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                "root_velocity": np.zeros((1, 6), dtype=np.float32),
            },
            "go2_arx5_plate": {
                "root_pose": np.asarray([[1.825, -2.686, 0.306, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                "root_velocity": np.zeros((1, 6), dtype=np.float32),
            },
        },
    }
    adapter = vision_sim.IsaacPickPlaceEnvAdapter(state, initial_states_by_seed={1000: initial})
    raw = adapter.reset_slots([0], [1000])
    assert len(env.resets) == 1
    seen, env_ids, is_relative = env.resets[0]
    assert env_ids == [0] and is_relative is True
    assert set(seen) == {
        "/articulation/robot/root_pose",
        "/articulation/robot/root_velocity",
        "/articulation/robot/joint_position",
        "/articulation/robot/joint_velocity",
        "/rigid_object/dex_cube/root_pose",
        "/rigid_object/dex_cube/root_velocity",
        "/rigid_object/go2_arx5_plate/root_pose",
        "/rigid_object/go2_arx5_plate/root_velocity",
    }
    assert torch.allclose(
        seen["/rigid_object/dex_cube/root_pose"],
        torch.tensor([[1.842, -2.501, 0.324, 0.0, 0.0, 0.0, 1.0]]),
    )
    assert raw["cube_pos"].shape == (1, 3)
    assert env.scene.writes == 1 and env.sim.forwards == 1 and env.observation_manager.calls == 1


def _quat_tilt_deg(deg: float) -> list[float]:
    half = math.radians(deg) / 2.0
    return [0.0, math.sin(half), 0.0, math.cos(half)]


def _free_base_state(
    *,
    poses: list[tuple[float, list[float]]],
    base_mode: str = "free",
    leg_models: str | None = "/tmp/legs_v2",
    base_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    torch = pytest.importorskip("torch")

    class _AssetData:
        def __init__(self) -> None:
            self.root_pos_w = torch.zeros((1, 3), dtype=torch.float32)
            self.root_lin_vel_w = torch.zeros((1, 3), dtype=torch.float32)
            self.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)

    class _RobotData:
        def __init__(self) -> None:
            self.root_pos_w = torch.tensor([[1.5, -2.6, 0.33]], dtype=torch.float32)
            self.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)

    class _Asset:
        def __init__(self, pos: list[float], quat: list[float]) -> None:
            self.data = _AssetData()
            self.data.root_pos_w = torch.tensor([pos], dtype=torch.float32)
            self.data.root_quat_w = torch.tensor([quat], dtype=torch.float32)

    robot_data = _RobotData()

    class _Robot:
        data = robot_data

    class _Scene:
        def __init__(self) -> None:
            self.env_origins = torch.zeros((1, 3), dtype=torch.float32)
            self._assets = {
                "dex_cube": _Asset([1.84, -2.50, 0.324], [0.0, 0.0, 0.0, 1.0]),
                "go2_arx5_plate": _Asset([1.84, -2.60, 0.306], [0.0, 0.0, 0.0, 1.0]),
                "robot": _Robot(),
            }
            self.writes = 0

        def __getitem__(self, key: str):
            return self._assets[key]

        def write_data_to_sim(self) -> None:
            self.writes += 1

    class _Sim:
        def __init__(self) -> None:
            self.forwards = 0

        def forward(self) -> None:
            self.forwards += 1

    class _ObservationManager:
        def compute(self):
            return {
                "policy": {
                    "joint_pos": torch.zeros((1, 20), dtype=torch.float32),
                    "gripper_pos": torch.zeros((1, 2), dtype=torch.float32),
                    "eef_pos": torch.tensor([[1.7, -2.6, 0.56]], dtype=torch.float32),
                    "eef_quat": torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32),
                }
            }

    class _Probe:
        def contact(self, i: int) -> bool:
            return False

    class _Env:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.scene = _Scene()
            self.sim = _Sim()
            self.observation_manager = _ObservationManager()
            self.probe = _Probe()
            self.step_idx = 0

        def _reset_idx(self, ids) -> None:
            self.step_idx = 0

        def step(self, action) -> dict:
            index = min(self.step_idx, len(poses) - 1)
            z, quat = poses[index]
            self.step_idx += 1
            robot_data.root_pos_w = torch.tensor([[0.0, 0.0, float(z)]], dtype=torch.float32)
            robot_data.root_quat_w = torch.tensor([quat], dtype=torch.float32)
            return self.observation_manager.compute()

    env = _Env()
    return {
        "num_envs": 1,
        "env": env,
        "pick_name": "dex_cube",
        "plate_name": "go2_arx5_plate",
        "plate_half_extents": [0.05, 0.05],
        "plate_thickness_m": 0.01,
        "env_id": "go2_arx5_kitchen_pick_and_place",
        "scene": "lightwheel:1:1",
        "camera_mode": "arm",
        "camera_sensors": {"wrist": "wrist_cam"},
        "image_resolution": [selected_camera_resolution()] * 2,
        "control_rate_hz": 20.0,
        "dt": 0.05,
        "probe": env.probe,
        "base_mode": base_mode,
        "leg_models": leg_models,
        "base_velocity_command": list(base_cmd),
    }


def test_pick_place_cli_base_mode_flags_and_validation():
    parser = eval_cli.build_parser()
    default = parser.parse_args(["--dataset", "ds"])
    assert default.base_mode == "pinned" and default.leg_models is None
    free = parser.parse_args(
        ["--dataset", "ds", "--base_mode", "free", "--leg_models", "/models/v2"]
    )
    assert free.base_mode == "free" and free.leg_models == "/models/v2"
    alias = parser.parse_args(
        ["--dataset", "ds", "--base-mode", "free", "--leg-models", "/models/v2"]
    )
    assert alias.base_mode == "free" and alias.leg_models == "/models/v2"
    assert eval_cli.resolve_base_mode_args("pinned", "/models/v2") == ("pinned", None)
    assert eval_cli.resolve_base_mode_args("free", "/models/v2") == ("free", "/models/v2")
    with pytest.raises(eval_cli.EvalCliError, match="leg_models"):
        eval_cli.resolve_base_mode_args("free", None)
    with pytest.raises(eval_cli.EvalCliError, match="leg_models"):
        eval_cli.resolve_base_mode_args("free", "   ")
    with pytest.raises(SystemExit):
        parser.parse_args(["--dataset", "ds", "--base_mode", "bogus"])


def test_effective_eval_spec_free_base_config_zero_command_and_gap():
    pinned = vision_sim.effective_eval_spec({})
    assert pinned["base_mode"] == "pinned"
    assert pinned["leg_models"] is None
    assert pinned["base_velocity_command"] is None
    assert pinned["fall_definition"] == {"tilt_deg": 45.0, "drop_m": 0.15}
    free = vision_sim.effective_eval_spec(
        {"base_mode": "free", "leg_models": "/models/v2", "parallel_envs": 4}
    )
    assert free["base_mode"] == "free" and free["leg_models"] == "/models/v2"
    assert free["base_velocity_command"] == [0.0, 0.0, 0.0]
    assert free["parallel_envs"] == 4
    with pytest.raises(contract.EvalContractError, match="leg_models"):
        vision_sim.effective_eval_spec({"base_mode": "free"})
    with pytest.raises(contract.EvalContractError, match="leg_models"):
        vision_sim.build_vision_eval_env({"base_mode": "free"})
    with pytest.raises(contract.EvalContractError, match="NOT RUN-ready"):
        vision_sim.build_vision_eval_env({"base_mode": "free", "leg_models": "/models/v2"})


def test_pick_place_adapter_free_base_tracks_fall_step_tilt_and_episode_json(tmp_path):
    poses = [
        (0.33, _quat_tilt_deg(20.0)),
        (0.33, _quat_tilt_deg(60.0)),
        (0.10, [0.0, 0.0, 0.0, 1.0]),
    ]
    adapter = vision_sim.IsaacPickPlaceEnvAdapter(_free_base_state(poses=poses))
    assert adapter.base_mode == "free" and adapter.leg_models == "/tmp/legs_v2"
    assert adapter.base_velocity_command.tolist() == [0.0, 0.0, 0.0]
    adapter.reset_slots([0], [1000])
    for _ in range(3):
        adapter.step(np.zeros((1, 7), dtype=np.float32))

    stats = adapter.episode_fall_stats(1000, steps=3)
    assert stats is not None and stats["fallen"] is True
    assert stats["fall_step"] == 2
    assert stats["initial_tilt_deg"] == pytest.approx(0.0, abs=1e-4)
    assert stats["max_tilt_deg"] == pytest.approx(60.0, abs=1e-3)
    assert stats["final_tilt_deg"] == pytest.approx(0.0, abs=1e-4)
    assert stats["steps_observed"] == 3
    early = adapter.episode_fall_stats(1000, steps=1)
    assert early is not None and early["fallen"] is False and early["fall_step"] is None
    assert early["max_tilt_deg"] == pytest.approx(20.0, abs=1e-3)

    drop_adapter = vision_sim.IsaacPickPlaceEnvAdapter(
        _free_base_state(poses=[(0.17, [0.0, 0.0, 0.0, 1.0])])
    )
    drop_adapter.reset_slots([0], [1001])
    drop_adapter.step(np.zeros((1, 7), dtype=np.float32))
    drop = drop_adapter.episode_fall_stats(1001, steps=1)
    assert drop is not None and drop["fallen"] is True and drop["fall_step"] == 1
    assert drop["max_tilt_deg"] == pytest.approx(0.0, abs=1e-6)

    records = [{
        "seed": 1000, "success": False, "failure_tag": "no_grasp", "step_first_grasp": None,
        "step_first_drop": None, "steps": 3, "reason": "",
    }]
    eval_cli.attach_fall_report(records, adapter, base_mode="free")
    paths = eval_cli.write_episode_records_with_fall(tmp_path, "cell_free", records)
    doc = json.loads(paths[0].read_text())
    assert doc["seed"] == 1000 and doc["base_mode"] == "free"
    assert doc["fallen"] is True and doc["fall_step"] == 2
    assert doc["max_tilt_deg"] == pytest.approx(60.0, abs=1e-3)
    assert doc["final_tilt_deg"] == pytest.approx(0.0, abs=1e-4)
    report = eval_cli.fall_report(records, base_mode="free")
    assert report is not None and report["falls"] == 1
    assert report["no_fall_rate"] == 0.0
    assert report["fall_steps_by_seed"] == {"1000": 2}
    assert report["fall_definition"] == {"tilt_deg": 45.0, "drop_m": 0.15}

    pinned_records = [{
        "seed": 1000, "success": True, "failure_tag": "success", "step_first_grasp": 1,
        "step_first_drop": None, "steps": 3, "reason": "",
    }]
    eval_cli.attach_fall_report(pinned_records, adapter, base_mode="pinned")
    pinned_doc_fields = pinned_records[0]["fall"]
    assert pinned_doc_fields["fallen"] is False and pinned_doc_fields["fall_step"] is None
    assert pinned_doc_fields["max_tilt_deg"] is None
    assert eval_cli.fall_report(pinned_records, base_mode="pinned") is None
    pinned_adapter = vision_sim.IsaacPickPlaceEnvAdapter(
        _free_base_state(poses=poses, base_mode="pinned", leg_models=None)
    )
    assert pinned_adapter.episode_fall_stats(1000, steps=1) is None


def test_pick_place_adapter_free_base_requires_leg_models_and_zero_base_command():
    poses = [(0.33, [0.0, 0.0, 0.0, 1.0])]
    with pytest.raises(contract.EvalContractError, match="leg_models"):
        vision_sim.IsaacPickPlaceEnvAdapter(_free_base_state(poses=poses, leg_models=None))
    with pytest.raises(contract.EvalContractError, match="zero base velocity"):
        vision_sim.IsaacPickPlaceEnvAdapter(
            _free_base_state(poses=poses, base_cmd=(0.1, 0.0, 0.0))
        )


def test_legacy_global_dataset_contract_and_checkpoint_fail_with_clear_message(tmp_path):
    from policy.manipulation.eval import policy_loader

    root = tmp_path / "legacy_dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 20.0, "features": {}}))
    (root / "meta" / "cerberus_contract.json").write_text(json.dumps({
        "skill": "pick_place",
        "obs_variant": "vision",
        "env_id": "go2_arx5_kitchen_pick_and_place",
        "scene": "lightwheel:1:1",
        "camera_mode": "arm",
        "camera_sensors": {"wrist": "wrist_cam", "global": "global_cam"},
        "image_resolution": [selected_camera_resolution()] * 2,
        "control_rate_hz": 20.0,
        "control_dt_s": 0.05,
        "action_dim": 7,
        "state_dim": 15,
        "predicate_version": "pick_place_strict_v1",
    }))
    with pytest.raises(contract.EvalContractError, match="ARM-mounted only"):
        contract.load_dataset_contract(root)

    ckpt = tmp_path / "legacy_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({
        "type": "act",
        "input_features": {
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, selected_camera_resolution(), selected_camera_resolution()]},
            "observation.images.global": {"type": "VISUAL", "shape": [3, selected_camera_resolution(), selected_camera_resolution()]},
            "observation.state": {"type": "STATE", "shape": [15]},
        },
    }))
    with pytest.raises(policy_loader.PolicyLoadError, match="ARM-mounted only"):
        policy_loader.assert_checkpoint_arm_camera_only(ckpt)
    wrapper = policy_loader.LeRobotEvalPolicy(ckpt, "vision", device="cpu")
    with pytest.raises(policy_loader.PolicyLoadError, match="ARM-mounted only"):
        wrapper._ensure_loaded()

    ok = tmp_path / "arm_ckpt"
    ok.mkdir()
    (ok / "config.json").write_text(json.dumps({
        "type": "act",
        "input_features": {
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, selected_camera_resolution(), selected_camera_resolution()]},
            "observation.state": {"type": "STATE", "shape": [15]},
        },
    }))
    policy_loader.assert_checkpoint_arm_camera_only(ok)
