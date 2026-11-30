"""Dash and forbidden-phrase checks, including the cases that must fail."""
from pathlib import Path

from showcase.engine.qa.dashes import scan_copy, scan_dashes, scan_forbidden


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "copy.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_clean_copy_passes(tmp_path):
    assert scan_copy(write(tmp_path, 'title: "Cerberus"\nsubtitle: "Go2 + ARX5, zero-shot fine-tuning"\n')) == []


def test_em_dash_fails(tmp_path):
    problems = scan_dashes(write(tmp_path, 'subtitle: "zero\u2014shot"\n'))
    assert problems and "DASH" not in problems[0]


def test_en_dash_fails(tmp_path):
    assert scan_dashes(write(tmp_path, 'subtitle: "0.5\u20132.0 rad/s"\n'))


def test_forbidden_phrase_fails(tmp_path):
    assert scan_forbidden(write(tmp_path, 'text: "Off in this run."\n'))


def test_shipped_copy_is_clean():
    root = Path(__file__).resolve().parents[1]
    assert scan_copy(root / "cerberus" / "film_copy.yaml") == []
