"""CPU checks for the wave 2/3 runbook commands (flags/schema/paths) fixed in the Lab 3.0 sweep."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _doc(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_articulation_audit_runbook_repeats_audits_flag_and_defines_py():
    text = _doc("docs/articulation_audit_runbook.md")
    assert "--audits <audit1.json> --audits <audit2.json>" in text
    assert "--audits <audit1.json> <audit2.json>" not in text
    box = text[text.index("## 2. Box A GPU stage") :]
    assert "PY=${PY:-python3}" in box
    assert "$PY -m common.cerberus_worlds.compiler.articulation_audit.cli" in box


def test_teacher_runbook_uses_isaaclab_path_and_real_smoke_artifact_path():
    text = _doc("docs/articulated_open_teacher_runbook.md")
    assert "$ISAACLAB/isaaclab.sh" not in text
    assert "$ISAACLAB -p" not in text
    assert "ISAACLAB_PATH=/workspace/isaaclab" in text
    assert '$ISAACLAB_PATH/isaaclab.sh -p "$TRAIN"' in text
    assert "logs/rsl_rl/s18_articulated_open_teacher_smoke/<timestamp>_smoke/" in text
    # F.0 must define PY for a fresh container shell before using it.
    f0 = text[text.index("### F.0") : text.index("### F.1")]
    assert "PY=${PY:-/isaac-sim/python.sh}" in f0
    assert "train_rsl_rl.py:107" in text and "train_rsl_rl.py:198" not in text
    assert "export HEADLESS=1" in text
    assert "--num_envs 64 --max_iterations 3 --seed 42 --headless" not in text
    assert "--num_envs 4096 --max_iterations 3000 --seed 42 --headless" not in text


def test_box_c_runbook_writes_spec_file_and_expands_data():
    text = _doc("docs/place_box_c_runbook.md")
    assert 'cat > "$DATA/place_c_yaw0/spec.json" <<EOF' in text
    assert '"camera_proof_dir": "$DATA/place_c_yaw0/proof"' in text
    assert '--spec-json "$(cat "$DATA/place_c_yaw0/spec.json")"' in text
    assert "--spec-json '{" not in text
    assert '--camera-proof-dir "$DATA/place_c_yaw0/proof"' in text


def test_box_d_runbook_portable_converter_and_real_report_gate():
    text = _doc("docs/pick_place_il_runbook.md")
    assert '--clone ""' in text
    assert "/home/kevin/" not in text.split("## 8.")[0]
    assert "--score-shard" in text
    assert ".progress.attempts" in text
    assert "LeRobot 0.7.1" in text
