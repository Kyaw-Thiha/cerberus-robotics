"""Regression (review H1, 2026-12-14): the recorder built `_close_extra` twice per step; the second `= {}` threw away
the pad/cube geometry and contact force matrix. Textual guard: exactly one initialisation."""
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "scripts" / "arena_mimic_go2_arx5.py"


def test_close_extra_initialised_once():
    assert SRC.read_text(encoding="utf-8").count("_close_extra: dict = {}") == 1
