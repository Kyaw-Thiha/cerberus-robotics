"""E-series spec plumbing on CPU: the exact knobs each variant sends, and the cube-resize arithmetic."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q3_arena_driver as D
from q3_arena_run import _scaled


def test_e4_is_the_plain_control():
    assert D.runtime_spec(D.E_VARIANTS["E4"]) == {"drive_stiffness": 1000.0, "drive_damping": 100.0,
                                                  "drive_effort": 50.0}


def test_no_cube_variants_request_the_mode_and_the_pad_box_gate():
    assert D.runtime_spec(D.E_VARIANTS["E0"])["cube_mode"] == "none"
    assert D.runtime_spec(D.E_VARIANTS["E1"])["pad_box"] is True
    assert D.runtime_spec(D.E_VARIANTS["E1"])["cube_mode"] == "none"


def test_e5_resize_and_e3_arm_scale():
    e5 = D.runtime_spec(D.E_VARIANTS["E5"])
    assert e5["cube_edge_m"] == 0.04
    e3 = D.runtime_spec(D.E_VARIANTS["E3"])
    assert e3["arm_drive_scale"] == 3.0
    assert e3["drive_stiffness"] == 1000.0


def test_asset_files_are_the_audited_ones():
    assert D.asset_path_for({"asset": "patched"}, "a").endswith("go2_arx5_patched.usd")
    assert D.asset_path_for({"asset": "padboxes"}, "a").endswith("go2_arx5_padboxes.usd")
    assert D.asset_path_for({}, "a").endswith("go2_arx5_patched.usd")


def test_cube_resize_scale_from_the_measured_edge():
    # Arena's dex_cube UsdFileCfg carries scale=(0.8, 0.8, 0.8); the built stage measured a 0.048 m z extent on box
    # 1204088 (E4/E5 read-back), so 0.040 m needs 0.040/0.048 of the current scale, not 0.040/0.052.
    new = _scaled((0.8, 0.8, 0.8), 0.040 / 0.048)
    assert new[0] == new[1] == new[2]
    assert abs(new[0] * 0.048 / 0.8 - 0.040) < 1e-12
    assert abs(_scaled(0.8, 0.040 / 0.048) - 0.6666666) < 1e-6


def test_relocated_no_cube_variant_keeps_the_same_arm_plan():
    # E0/E1 differ from E4 only by cube_mode: same asset family (patched vs padboxes) and no other override.
    assert set(D.runtime_spec(D.E_VARIANTS["E0"])) == {"cube_mode", "drive_stiffness", "drive_damping",
                                                       "drive_effort"}
    assert D.E_VARIANTS["E4"].get("grasp_z_offset", 0.0) == 0.0
