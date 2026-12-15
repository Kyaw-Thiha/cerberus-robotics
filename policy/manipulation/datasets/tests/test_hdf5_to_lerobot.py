"""Tests for the thin Arena converter wrapper and its command construction (pure python)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from policy.manipulation.datasets import hdf5_to_lerobot as h2l

ROOT = Path(__file__).resolve().parents[4]


def test_build_converter_config_defaults():
    cfg = h2l.build_converter_config("/tmp/data/demos.hdf5", "pick the cube")
    assert cfg["data_root"] == "/tmp/data"
    assert cfg["hdf5_name"] == "demos.hdf5"
    assert cfg["language_instruction"] == "pick the cube"
    assert cfg["state_name_sim"] == "joint_pos"
    assert cfg["action_name_sim"] == "actions"
    assert cfg["pov_cam_name_sim"] == "wrist_cam_rgb"
    assert cfg["fps"] == 20


def test_build_converter_config_overrides():
    cfg = h2l.build_converter_config(
        "a/b.hdf5", "task", overrides={"fps": 30, "state_name_sim": "robot_joint_pos"}
    )
    assert cfg["fps"] == 30 and cfg["state_name_sim"] == "robot_joint_pos"


@pytest.mark.parametrize("bad", ["", "   ", 3])
def test_build_converter_config_rejects_bad_language_instruction(bad):
    with pytest.raises(ValueError, match="language_instruction"):
        h2l.build_converter_config("x.hdf5", bad)


def test_build_converter_config_rejects_non_hdf5():
    with pytest.raises(ValueError, match="\\.hdf5"):
        h2l.build_converter_config("x.npz", "task")


def test_validate_converter_config_rejects_missing_fields():
    cfg = h2l.build_converter_config("x.hdf5", "task")
    for field in ("data_root", "hdf5_name", "state_name_sim", "fps"):
        broken = dict(cfg)
        del broken[field]
        with pytest.raises(ValueError, match="missing required field"):
            h2l.validate_converter_config(broken)


def test_write_converter_config_and_build_arena_command(tmp_path):
    cfg = h2l.build_converter_config(tmp_path / "demos.hdf5", "pick the cube")
    yaml_path = h2l.write_converter_config(tmp_path / "conv.yaml", cfg)
    assert yaml_path.is_file()

    fake_converter = tmp_path / "convert_hdf5_to_lerobot.py"
    cmd1 = h2l.build_arena_command(yaml_path, converter_path=fake_converter, python="/usr/bin/python3")
    cmd2 = h2l.build_arena_command(yaml_path, converter_path=fake_converter, python="/usr/bin/python3")
    assert cmd1 == cmd2
    assert cmd1 == ["/usr/bin/python3", str(fake_converter), "--yaml_file", str(yaml_path)]


def test_resolve_converter_path_uses_arena_root(tmp_path):
    arena = tmp_path / "IsaacLab-Arena"
    conv = arena / "isaaclab_arena_gr00t" / "lerobot" / "convert_hdf5_to_lerobot.py"
    conv.parent.mkdir(parents=True)
    conv.write_text("# stub\n")
    python, resolved = h2l.resolve_converter_path(arena_root=arena, shell_python="py")
    assert (python, resolved) == ("py", conv)


def test_resolve_converter_path_refuses_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ISAACLAB_ARENA_ROOT", raising=False)
    with pytest.raises(FileNotFoundError, match="not found"):
        h2l.resolve_converter_path()


def test_v21_to_v30_fallback_requires_script_path():
    with pytest.raises(FileNotFoundError, match="lerobot not installed"):
        h2l.build_v21_to_v30_command("/tmp/lerobot")


def test_v21_to_v30_fallback_command():
    cmd = h2l.build_v21_to_v30_command("/tmp/lerobot", script_path="/opt/lerobot/scripts/convert.py", python="py")
    assert cmd == ["py", "/opt/lerobot/scripts/convert.py", "--dataset_dir", "/tmp/lerobot"]


def test_run_conversion_uses_injected_runner():
    calls = []

    def fake_run(argv, check):
        calls.append((argv, check))
        return subprocess.CompletedProcess(argv, 0)

    result = h2l.run_conversion(["python", "x.py"], run=fake_run)
    assert result.returncode == 0
    assert calls == [(["python", "x.py"], True)]


def test_import_is_heavy_free():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import policy.manipulation.datasets.hdf5_to_lerobot\n"
        "import policy.manipulation.datasets.loader\n"
        "import policy.manipulation.datasets.schema\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('torch', 'h5py', 'lerobot', 'huggingface_hub', 'isaaclab', 'isaacsim')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
