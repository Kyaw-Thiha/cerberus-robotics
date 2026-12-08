"""D3: the offset read-back must accept float32 rounding (0.0099999998 for 0.01)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

Q3 = Path(__file__).resolve().parents[2] / "q3"
sys.path.insert(0, str(Q3))

import q3_readback as R

FLOAT32_001 = 0.009999999776482582


def observed(value: float) -> dict:
    return {"pads": {link: {"colliders": [{"contact_offset": value, "rest_offset": value}]}
                     for link in ("link7", "link8")}}


def test_float32_rounding_of_the_offset_passes():
    assert R.verify({"contact_offset": 0.01}, observed(FLOAT32_001))["ok"] is True
    assert R.verify({"rest_offset": 0.01}, observed(FLOAT32_001))["ok"] is True


def test_a_real_offset_change_is_still_rejected():
    with pytest.raises(R.ReadbackError):
        R.verify({"contact_offset": 0.02}, observed(FLOAT32_001))
