"""CPU tests for the arm trajectory bank (synthetic HDF5 and LeRobot parquet fixtures)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PKG_DIR = Path(__file__).resolve().parents[2] / "policy" / "locomotion" / "arm_trajectory_bank"


def _load_package():
    name = "arm_trajectory_bank"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, PKG_DIR / "__init__.py", submodule_search_locations=[str(PKG_DIR)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pkg = _load_package()
bank = importlib.import_module("arm_trajectory_bank.bank")
builder = importlib.import_module("arm_trajectory_bank.builder")


def _arm_order(permuted: bool = False) -> list[str]:
    order = list(bank.DEFAULT_RUNTIME_JOINT_ORDER)
    if permuted:
        i, j = order.index("joint1"), order.index("joint2")
        order[i], order[j] = order[j], order[i]
    return order


def _write_hdf5(
    path: Path,
    *,
    n_demos: int = 2,
    length: int = 5,
    permuted_order: bool = False,
    include_eef: bool = True,
    include_phases: bool = False,
    include_joint_vel: bool = True,
    drawer: bool = False,
) -> Path:
    h5py = pytest.importorskip("h5py")
    order = _arm_order(permuted_order)
    with h5py.File(path, "w") as fh:
        data = fh.create_group("data")
        data.attrs["env_args"] = json.dumps(
            {"env_args": {"sim_args": {"dt": 0.01, "decimation": 5}}}
        )
        if permuted_order:
            data.attrs["runtime_joint_order"] = json.dumps(order)
        for ep in range(n_demos):
            demo = data.create_group(f"demo_{ep}")
            demo.attrs["success"] = True
            demo.attrs["data_source"] = "scripted"
            t = np.arange(length, dtype=np.float32)
            joint_pos = np.zeros((length, 20), dtype=np.float32)
            joint_vel = np.zeros((length, 20), dtype=np.float32)
            for k, name in enumerate(bank.JOINT_NAMES, start=1):
                idx = order.index(name)
                # joint1 moves at constant 2 rad/s (0.1 rad per 0.05 s); others ramp per demo.
                joint_pos[:, idx] = (0.1 * k + 0.02 * ep) + 0.1 * k * t
                joint_vel[:, idx] = 0.5 * k + 0.1 * ep
            if drawer:
                actions = np.zeros((length, 7), dtype=np.float32)
                actions[:, :6] = joint_pos[:, [order.index(n) for n in bank.JOINT_NAMES]] + 0.01
                actions[:, 6] = 1.0
            else:
                actions = np.zeros((length, 7), dtype=np.float32)
                actions[:, :6] = 0.001 * np.arange(6)
                actions[:, 6] = np.where(t < length // 2, 1.0, -1.0)
            demo.create_dataset("actions", data=actions)
            obs = demo.create_group("obs")
            obs.create_dataset("joint_pos", data=joint_pos)
            if include_joint_vel:
                obs.create_dataset("joint_vel", data=joint_vel)
            obs.create_dataset("gripper_pos", data=np.full((length, 2), 0.02 + 0.01 * ep, np.float32))
            if include_eef:
                obs.create_dataset(
                    "eef_pos",
                    data=np.tile(np.asarray([1.6, -2.6, 0.5], np.float32), (length, 1)),
                )
                obs.create_dataset(
                    "eef_quat",
                    data=np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], np.float32), (length, 1)),
                )
            if include_phases:
                demo.create_dataset("phases", data=np.asarray(["pick", "lift", "move", "place", "hold"][:length], dtype="S"))
            states = demo.create_group("states").create_group("articulation").create_group("robot")
            root = np.tile(np.asarray([1.5, -2.6, 0.335, 0, 0, 0, 1], np.float32), (length, 1))
            states.create_dataset("root_pose", data=root)
    return path


def _write_lerobot(root: Path, *, fps: int = 20, n_episodes: int = 2, length: int = 4) -> Path:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": fps}))
    data_dir = root / "data" / "chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)
    episode_index, frame_index, timestamps, states, actions = [], [], [], [], []
    for ep in range(n_episodes):
        for t in range(length):
            state = np.zeros(15, dtype=np.float32)
            state[0:6] = np.arange(1, 7, dtype=np.float32) * 0.1 + 0.01 * t + ep
            state[6:8] = 0.02 + 0.005 * ep
            state[8:11] = [1.5, -2.5, 0.4]
            state[11:15] = [0.0, 0.0, 0.0, 1.0]
            action = np.zeros(7, dtype=np.float32)
            action[0:6] = state[0:6] + 0.05
            action[6] = 1.0 if t < 2 else -1.0
            episode_index.append(ep)
            frame_index.append(t)
            timestamps.append(t / fps)
            states.append(state.tolist())
            actions.append(action.tolist())
    table = pa.table(
        {
            "episode_index": pa.array(episode_index, type=pa.int64()),
            "frame_index": pa.array(frame_index, type=pa.int64()),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "observation.state": pa.array(states, type=pa.list_(pa.float32())),
            "action": pa.array(actions, type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(table, data_dir / "file-000.parquet")
    return root


def test_split_rule_is_deterministic_and_disjoint_over_build(tmp_path):
    hdf5 = _write_hdf5(tmp_path / "scripted.hdf5", n_demos=12)
    out = tmp_path / "bank"
    manifest = builder.build_bank({"scripted_pick_place": hdf5}, out)
    ids = [rec["id"] for rec in manifest["trajectories"]]
    train = manifest["split"]["train"]
    val = manifest["split"]["validation"]
    assert sorted(train + val) == sorted(ids)
    assert set(train).isdisjoint(val)
    assert len(train) + len(val) == 12
    for rec in manifest["trajectories"]:
        assert rec["split"] == bank.trajectory_split(rec["id"])
        assert rec["split"] in bank.SPLITS
    # Pure hash rule: same id always maps to the same split.
    for tid in ids:
        assert bank.trajectory_split(tid) == bank.trajectory_split(tid)


def test_build_is_idempotent_and_hash_matches(tmp_path):
    hdf5 = _write_hdf5(tmp_path / "scripted.hdf5", n_demos=4)
    out1, out2 = tmp_path / "b1", tmp_path / "b2"
    m1 = builder.build_bank({"scripted_pick_place": hdf5}, out1)
    m2 = builder.build_bank({"scripted_pick_place": hdf5}, out2)
    assert m1["content_hash"] == m2["content_hash"]
    assert (out1 / bank.BANK_FILE).read_bytes() == (out2 / bank.BANK_FILE).read_bytes()
    assert (out1 / bank.MANIFEST_FILE).read_bytes() == (out2 / bank.MANIFEST_FILE).read_bytes()


def test_loader_round_trip_format_and_speed_stats(tmp_path):
    hdf5 = _write_hdf5(tmp_path / "scripted.hdf5", n_demos=3, include_phases=True)
    out = tmp_path / "bank"
    manifest = builder.build_bank({"scripted_pick_place": hdf5}, out)
    assert manifest["format_version"] == bank.FORMAT_VERSION
    assert manifest["joint_names"] == list(bank.JOINT_NAMES)
    loaded = list(pkg.load_bank(out, split="all"))
    assert len(loaded) == 3
    for traj in loaded:
        assert traj.joint_names == bank.JOINT_NAMES
        assert traj.source == "scripted_pick_place"
        assert traj.interface == "velocity"
        assert traj.target_kind == "joint_velocity"
        assert traj.dt == pytest.approx(0.05)
        assert traj.states.shape == (5, 6)
        assert traj.targets.shape == (5, 6)
        assert traj.gripper_state.shape == (5, 2)
        assert np.all(np.isfinite(traj.states))
        assert np.all(np.isfinite(traj.targets))
        assert np.all(np.isfinite(traj.gripper_state))
        assert traj.ee_pos is not None and traj.ee_pos.shape == (5, 3)
        assert traj.ee_quat is not None and traj.ee_quat.shape == (5, 4)
        # eef at [1.6,-2.6,0.5] with base [1.5,-2.6,0.335] -> [0.1,0,0.165] in base frame.
        assert traj.ee_pos[0] == pytest.approx([0.1, 0.0, 0.165], abs=1e-5)
        assert traj.phases is not None
        assert list(traj.phases) == ["pick", "lift", "move", "place", "hold"]
        assert traj.speed_stats["median"][0] == pytest.approx(2.0)
    # Filtering by split yields exactly the manifest lists.
    train_ids = [t.id for t in pkg.load_bank(out, split="train")]
    val_ids = [t.id for t in pkg.load_bank(out, split="validation")]
    assert train_ids == manifest["split"]["train"]
    assert val_ids == manifest["split"]["validation"]
    with pytest.raises(bank.BankError):
        list(pkg.load_bank(out, split="test"))


def test_speed_stats_values_per_joint():
    states = np.zeros((5, 6), dtype=np.float32)
    states[:, 0] = [0.0, 0.01, 0.03, 0.06, 0.10]
    stats = bank.speed_stats(states, dt=0.05)
    assert stats["median"][0] == pytest.approx(0.5)
    assert stats["p95"][0] == pytest.approx(np.percentile([0.2, 0.4, 0.6, 0.8], 95))
    assert stats["max"][0] == pytest.approx(0.8)
    assert stats["max"][1:] == [0.0] * 5


def test_name_order_handling_with_permuted_runtime_order(tmp_path):
    hdf5 = _write_hdf5(tmp_path / "perm.hdf5", n_demos=1, permuted_order=True)
    out = tmp_path / "bank"
    manifest = builder.build_bank({"scripted_pick_place": hdf5}, out)
    traj = next(pkg.load_bank(out, split="all"))
    assert traj.joint_names == bank.JOINT_NAMES
    # joint k = 0.1*k + 0.1*k*t (demo 0), independent of where it sat in runtime order.
    t = np.arange(5, dtype=np.float32)
    for k in range(1, 7):
        expected = 0.1 * k + 0.1 * k * t
        assert traj.states[:, k - 1] == pytest.approx(expected, abs=1e-5)
        assert traj.targets[:, k - 1] == pytest.approx(0.5 * k, abs=1e-5)
    assert manifest["trajectories"][0]["length"] == 5


def test_missing_ee_pose_is_omitted_without_nan(tmp_path):
    hdf5 = _write_hdf5(tmp_path / "no_ee.hdf5", n_demos=1, include_eef=False, include_joint_vel=False)
    out = tmp_path / "bank"
    manifest = builder.build_bank({"scripted_pick_place": hdf5}, out)
    rec = manifest["trajectories"][0]
    assert rec["ee_pose_available"] is False
    traj = next(pkg.load_bank(out, split="all"))
    assert traj.ee_pos is None and traj.ee_quat is None
    assert np.all(np.isfinite(traj.targets))  # finite-difference fallback, no NaN
    data = np.load(out / bank.BANK_FILE, allow_pickle=False)
    for key in data.files:
        if data[key].dtype.kind in "fiu":
            assert np.all(np.isfinite(data[key]))


def test_lerobot_parquet_drawer_source(tmp_path):
    pytest.importorskip("pyarrow")
    root = _write_lerobot(tmp_path / "lerobot_s19", fps=20, n_episodes=2, length=4)
    out = tmp_path / "bank"
    manifest = builder.build_bank({"drawer_s19": root}, out)
    assert manifest["sources"]["drawer_s19"]["kind"] == "lerobot_parquet"
    assert manifest["sources"]["drawer_s19"]["count"] == 2
    loaded = list(pkg.load_bank(out, split="all"))
    assert [t.id for t in loaded] == ["drawer_s19:ep_000000", "drawer_s19:ep_000001"]
    traj = loaded[0]
    assert traj.interface == "joint_target"
    assert traj.target_kind == "joint_position"
    assert traj.dt == pytest.approx(0.05)
    assert traj.states.shape == (4, 6)
    assert traj.targets[0, 0] == pytest.approx(0.15)  # state 0.1 + action offset 0.05
    assert traj.gripper_state[0] == pytest.approx([0.02, 0.02])
    assert traj.ee_pos is not None
    assert traj.ee_pos[0] == pytest.approx([0.0, 0.1, 0.065], abs=1e-5)
    assert traj.phases is None


def test_raw_hdf5_drawer_fallback(tmp_path):
    hdf5 = _write_hdf5(tmp_path / "drawer.hdf5", n_demos=2, drawer=True, include_phases=True)
    out = tmp_path / "bank"
    manifest = builder.build_bank({"drawer_it300": hdf5}, out)
    assert manifest["sources"]["drawer_it300"]["kind"] == "hdf5"
    trajs = list(pkg.load_bank(out, split="all"))
    assert len(trajs) == 2
    assert all(t.interface == "joint_target" for t in trajs)
    assert all(t.source == "drawer_it300" for t in trajs)
    assert trajs[0].phases is not None


def test_cli_builds_bank_and_rejects_missing_input(tmp_path):
    hdf5 = _write_hdf5(tmp_path / "scripted.hdf5", n_demos=2)
    out = tmp_path / "cli_bank"
    rc = builder.main(["--scripted-hdf5", str(hdf5), "--out-dir", str(out)])
    assert rc == 0
    assert (out / bank.BANK_FILE).is_file()
    assert (out / bank.MANIFEST_FILE).is_file()
    assert len(list(pkg.load_bank(out, split="all"))) == 2
    rc_missing = builder.main(
        ["--dart-hdf5", str(tmp_path / "absent.hdf5"), "--out-dir", str(tmp_path / "x")]
    )
    assert rc_missing == 1
    with pytest.raises(bank.BankError):
        builder.build_bank({"scripted_pick_place": tmp_path / "absent.hdf5"}, tmp_path / "y")


def test_hash_split_rate_is_80_20_on_large_id_set():
    splits = [bank.trajectory_split(f"scripted_pick_place:demo_{i}") for i in range(1000)]
    val = splits.count("validation")
    assert 150 <= val <= 250
