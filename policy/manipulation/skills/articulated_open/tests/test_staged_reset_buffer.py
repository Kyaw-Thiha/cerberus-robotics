from pathlib import Path

import numpy as np
import pytest
import yaml

from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
    DEFAULT_TEACHER_CONFIG,
    StagedResetBuffer,
    capacity_from_config,
    load_teacher_config,
)

TEACHER = Path(__file__).resolve().parents[1] / "teacher.yaml"


def _snap(i: int) -> dict:
    return {"tag": i, "joint_states": {"joint1": float(i)}, "root_pose": [float(i), 0.0, 0.0]}


def test_capacity_comes_from_teacher_yaml():
    assert TEACHER == DEFAULT_TEACHER_CONFIG
    cfg = load_teacher_config()
    assert capacity_from_config(cfg) == cfg["staged_reset_buffer"]["capacity_per_stage"]
    buf = StagedResetBuffer.from_teacher_yaml()
    assert buf.capacity_per_stage == capacity_from_config(cfg)


def test_capacity_override_in_tmp_teacher_yaml(tmp_path):
    p = tmp_path / "teacher.yaml"
    p.write_text(yaml.safe_dump({"staged_reset_buffer": {"capacity_per_stage": 3}}))
    buf = StagedResetBuffer.from_teacher_yaml(p)
    assert buf.capacity_per_stage == 3
    for i in range(5):
        buf.add("approach", _snap(i))
    assert buf.count("approach") == 3
    assert [s["tag"] for s in buf.snapshots("approach")] == [2, 3, 4]


def test_fifo_eviction_order():
    buf = StagedResetBuffer(3)
    for i in range(5):
        buf.add("approach", _snap(i))
    assert [s["tag"] for s in buf.snapshots("approach")] == [2, 3, 4]

    buf2 = StagedResetBuffer(2, stages=["a", "b"])
    buf2.add("a", _snap(1))
    buf2.add("a", _snap(2))
    buf2.add("a", _snap(3))
    buf2.add("b", _snap(9))
    assert [s["tag"] for s in buf2.snapshots("a")] == [2, 3]
    assert [s["tag"] for s in buf2.snapshots("b")] == [9]
    assert buf2.stage_counts() == {"a": 2, "b": 1}


def test_sampling_is_deterministic_with_seed():
    buf = StagedResetBuffer(10)
    for i in range(10):
        buf.add("pull", _snap(i))
    rng1 = np.random.default_rng(1234)
    rng2 = np.random.default_rng(1234)
    seq1 = [buf.sample("pull", rng1)["tag"] for _ in range(25)]
    seq2 = [buf.sample("pull", rng2)["tag"] for _ in range(25)]
    assert seq1 == seq2
    assert set(seq1) <= set(range(10))
    assert len(set(seq1)) > 1


def test_empty_stage_falls_back_to_default_reset_without_consuming_rng():
    default = {"use_default_reset": True, "q": [0.0] * 6}
    buf = StagedResetBuffer(4, default_reset=default)
    rng = np.random.default_rng(7)
    state_before = rng.bit_generator.state
    assert buf.sample("grasp", rng) is default
    assert rng.bit_generator.state == state_before
    assert buf.count("grasp") == 0

    buf.add("grasp", _snap(1))
    assert buf.sample("grasp", rng)["tag"] == 1


def test_unknown_stage_and_bad_snapshot_rejected():
    buf = StagedResetBuffer(2, stages=["approach", "grasp"])
    with pytest.raises(ValueError, match="unknown stage"):
        buf.add("other", _snap(0))
    with pytest.raises(ValueError, match="unknown stage"):
        buf.sample("other", np.random.default_rng(0))
    with pytest.raises(TypeError, match="snapshot"):
        buf.add("approach", ["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive integer"):
        StagedResetBuffer(0)
    with pytest.raises(ValueError, match="capacity_per_stage"):
        capacity_from_config({"staged_reset_buffer": {}})


def test_reset_distribution_normalizes_and_validates():
    buf = StagedResetBuffer(2, stages=["approach", "grasp", "pull"])
    norm = buf.reset_distribution({"approach": 1.0, "grasp": 3.0, "pull": 0.0})
    assert norm == pytest.approx({"approach": 0.25, "grasp": 0.75, "pull": 0.0})
    assert buf.stage_probs == pytest.approx(norm)
    rng = np.random.default_rng(3)
    assert buf.sample_stage(rng) in {"approach", "grasp"}
    with pytest.raises(ValueError, match="unknown stage"):
        buf.reset_distribution({"bogus": 1.0})
    with pytest.raises(ValueError, match="positive sum"):
        buf.reset_distribution({"approach": 0.0, "grasp": 0.0})
    with pytest.raises(ValueError, match="finite"):
        buf.reset_distribution({"approach": float("nan")})
    assert buf.reset_distribution({}) == {}
