"""Q4 named variants: the spec table, the fragment unions and the read-back contract (CONTRACT 3.1)."""

from __future__ import annotations

import sys
from pathlib import Path

Q4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q4))
sys.path.insert(0, str(Q4.parent / "q3"))

import q4_specs as S
import verdicts as V


def control_dt(spec: dict) -> float:
    return float(spec["dt"]) * float(spec["decimation"])


def test_fixed_names_from_the_plan_exist():
    assert S.RUNGS["1"] == ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]
    assert S.RUNGS["2"] == ["K0", "K0z", "K1", "K2", "K3", "K3z"]
    assert S.RUNGS["3"] == ["R3_off0", "R3_off-0.012", "R3_off-0.019", "R3_timing", "R3_mount0.0",
                            "R3_mount0.07"]
    assert S.RUNGS["4"] == ["ACCEPT10"]
    assert S.RUNGS["R"] == ["REF_LAB"]
    assert S.RUNG1_LOO_NAMES == [f"G8-G{i}" for i in range(1, 8)]


def test_rung1_base_is_rigid_and_at_the_pad_midpoint():
    spec = S.get("G0")
    assert spec["procedure"] == "rung1_rigid"
    assert spec["rigid_gain_scale"] == 10.0
    assert spec["cube_start"] == "pad_midpoint"
    assert (spec["drive_stiffness"], spec["drive_damping"], spec["drive_effort"]) == (1000.0, 100.0, 50.0)
    assert set(spec) == set(S.RUNG1_BASE)


def test_each_single_variant_is_the_base_plus_exactly_its_fragment():
    for name in list(S.FRAGMENTS):
        spec = S.get(name)
        expected = {**S.RUNG1_BASE, **S._fragment(name)}
        assert spec == expected, name


def test_g8_is_the_union_of_every_fragment():
    g8 = S.get("G8")
    for name in list(S.FRAGMENTS):
        for key, value in S._fragment(name).items():
            assert g8[key] == value, (name, key, value, g8.get(key))


def test_leave_one_out_drops_its_fragment_and_keeps_the_rest():
    spec = S.get("G8-G3")
    assert "pad_friction" not in spec and "cube_friction" not in spec
    for key, value in S._fragment("G2").items():
        assert spec[key] == value
    assert spec["drive_stiffness"] == 3000.0          # G4 still present
    assert spec["procedure"] == "rung1_rigid"


def test_g8_min_removes_a_list_and_keeps_the_base():
    spec = S.g8_min(["G1", "G7"])
    assert "close_ramp_s" not in spec and "ccd" not in spec
    assert spec["pad_friction"] == 2.0 and spec["solver"] is True
    assert spec["drive_stiffness"] == 3000.0  # G4 is kept and overrides the base drive


def test_g4_scales_stiffness_and_effort_but_not_damping():
    spec = S.get("G4")
    assert spec["drive_stiffness"] == 3000.0 and spec["drive_effort"] == 150.0
    assert spec["drive_damping"] == 100.0


def test_pad_box_thickness_variants():
    assert S.get("G2")["pad_box_thickness_mm"] == 5.0
    assert S.get("G2_10mm")["pad_box_thickness_mm"] == 10.0
    assert S.get("G2_10mm")["asset"] == "padboxes"


def test_g7_keeps_the_control_step_and_uses_the_physics_module_when_present():
    frag, source = S.g7_fragment()
    assert source in ("q4_physics.g7_spec_fragment", "fallback")
    assert set(frag) == {"dt", "decimation"}
    spec = S.get("G7")
    assert spec["ccd"] is False and "CCD NOT APPLIED" in S.CCD_NOTE
    assert abs(control_dt(spec) - 0.05) < 1e-9, (spec, source)
    if source == "fallback":  # the E4 built env measured dt 0.01 x decimation 5 (physics_dump.json)
        assert frag == {"dt": S.G7_BASE_DT_S / 2.0, "decimation": S.G7_BASE_DECIMATION * 2}
        assert S.G7_BASE_DT_S * S.G7_BASE_DECIMATION == 0.05


def test_rung1_extras_from_the_branch_table():
    assert S.get("G2G3")["pad_friction"] == 2.0 and S.get("G2G3")["asset"] == "padboxes"
    x10 = S.get("G34x10")
    assert (x10["pad_friction"], x10["cube_friction"], x10["combine"]) == (10.0, 10.0, "max")
    assert (x10["drive_stiffness"], x10["drive_effort"]) == (10000.0, 500.0)
    assert S.get("G34x10_half")["lift_speed_scale"] == 0.5


def test_rung2_hold_values_and_arm_scale():
    # Coordinator update 2026-12-07: K0 is the as_run control; K0z/K3z are the plan's literal zero hold.
    assert S.get("K0")["hold"] == "as_run" and "arm_drive_scale" not in S.get("K0")
    assert S.get("K0z")["hold"] == "zero_delta"
    assert S.get("K1")["hold"] == "closed_loop"
    k2 = S.get("K2")
    assert k2["hold"] == "closed_loop" and k2["arm_drive_scale"] == 3.0
    k3 = S.get("K3")
    assert k3["hold"] == "as_run" and k3["arm_drive_scale"] == 3.0
    k3z = S.get("K3z")
    assert k3z["hold"] == "zero_delta" and k3z["arm_drive_scale"] == 3.0
    assert all(S.get(n)["procedure"] == "pick_pipeline" for n in S.RUNGS["2"])


def test_rung2_carries_the_selected_physics():
    physics = S.physics_fragments("G3")
    spec = S.rung2_spec("K1", physics)
    assert spec["pad_friction"] == 2.0 and spec["cube_friction"] == 2.0
    assert "procedure" not in physics and "rigid_gain_scale" not in physics
    assert spec["procedure"] == "pick_pipeline"
    assert S.get("K1", physics=physics)["combine"] == "max"


def test_rung3_variants_are_offsets_timing_and_mount_on_the_rung2_base():
    base = S.rung2_spec("K1")
    variants = S.rung3_variants(base)
    assert variants["R3_off0"]["pick_center_dz"] == 0.0
    assert variants["R3_off-0.019"]["pick_center_dz"] == -0.019
    assert variants["R3_timing"]["settle_delay_s"] == 0.3
    assert variants["R3_timing"]["lift_speed_scale"] == 0.5
    assert variants["R3_mount0.07"]["mount_z_m"] == 0.07
    for spec in variants.values():
        assert spec["hold"] == "closed_loop" and spec["procedure"] == "pick_pipeline"


def test_rung4_and_rung_r_specs():
    acc = S.get("ACCEPT10", committed={"procedure": "pick_pipeline", "hold": "closed_loop"})
    assert acc["trials"] == 10 and acc["procedure"] == "pick_pipeline"
    ref = S.get("REF_LAB")
    assert ref["trials"] == 10 and ref["procedure"] == "lab_reference"
    assert S.lab_reference()["available"] is False
    assert S.lab_reference()["reason"]


def test_runtime_spec_strips_only_driver_keys():
    spec = S.get("ACCEPT10")
    wire = S.runtime_spec(spec)
    assert "trials" not in wire
    assert wire["procedure"] == "pick_pipeline" and wire["hold"] == "closed_loop"
    assert S.runtime_spec({"trials": 3, "kind": "x", "label": "y", "attempts": 1, "ccd": True}) == {"ccd": True}


def test_unknown_names_raise():
    for bad in ("Q0", "G9", "K9"):
        try:
            S.get(bad)
        except KeyError:
            pass
        else:
            raise AssertionError(f"{bad} should not resolve")


def test_held_constants_match_the_plan_definition():
    # PLAN.md section 0: rises 8 cm or more, stays within 1 cm of the pad midpoint for 1 s.
    assert (V.HELD_RISE_M, V.HELD_RADIUS_M, V.HELD_STABLE_S) == (0.08, 0.01, 1.0)


def test_rigid_only_keys_are_stripped_from_rung2_physics():
    # C3: close_ramp_s (and any rigid-only key) cannot be expressed in pick_pipeline and is dropped.
    assert "close_ramp_s" in S.RIGID_ONLY_KEYS and "lift_height_m" in S.RIGID_ONLY_KEYS
    g1 = S.physics_fragments("G1")
    assert "close_ramp_s" not in g1 and "rigid_gain_scale" not in g1 and "cube_start" not in g1
    k1 = S.rung2_spec("K1", g1)
    assert "close_ramp_s" not in k1
    assert S.physics_fragments("G1") == S.physics_fragments("G0")  # only the dropped ramp differentiates G1


def test_mount_variants_are_not_supported_or_duplicates():
    for name in S.RUNG3_MOUNT_Z:
        supported, reason = S.MOUNT_Z_STATUS[name]
        assert supported is False and reason
    assert "NOT SUPPORTED" in S.MOUNT_Z_STATUS["R3_mount0.0"][1]
    assert "DUPLICATE" in S.MOUNT_Z_STATUS["R3_mount0.07"][1]
