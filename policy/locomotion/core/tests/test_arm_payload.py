"""The arm-as-payload model: mass-weighted CoM shift, event ranges, and the wiring's shape.

Loaded by file path because importing `policy.locomotion` runs its `__init__.py`, which needs
`isaaclab_tasks` (pod-only). The math and the param builders here are dependency-free; only
`add_arm_payload` imports Isaac, and it imports it lazily.
"""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "arm_payload.py"
_spec = importlib.util.spec_from_file_location("_arm_payload_under_test", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

com_shift_m = _mod.com_shift_m
payload_com_range = _mod.payload_com_range
mass_event_params = _mod.mass_event_params
ARM_PAYLOAD_NOMINAL_KG = _mod.ARM_PAYLOAD_NOMINAL_KG
ARM_PAYLOAD_TRAIN_RANGE_KG = _mod.ARM_PAYLOAD_TRAIN_RANGE_KG
GO2_BASE_MASS_KG = _mod.GO2_BASE_MASS_KG
MOUNT = (0.0, 0.0, 0.07)


def test_nominal_arm_shift_is_a_few_millimetres():
    """1.624 kg on a 6.921 kg trunk at 0.07 m up: the combined CoM moves ~13 mm, not the full 70 mm."""
    shift = com_shift_m(ARM_PAYLOAD_NOMINAL_KG, GO2_BASE_MASS_KG, MOUNT)
    assert shift[0] == pytest.approx(0.0)
    assert shift[1] == pytest.approx(0.0)
    assert shift[2] == pytest.approx(0.07 * 1.624 / (6.921 + 1.624), abs=1e-12)
    assert 0.012 < shift[2] < 0.014


def test_zero_payload_is_no_shift():
    assert com_shift_m(0.0, GO2_BASE_MASS_KG, MOUNT) == (0.0, 0.0, 0.0)


def test_shift_grows_monotonically_with_payload():
    shifts = [com_shift_m(m, GO2_BASE_MASS_KG, MOUNT)[2] for m in (0.5, 1.2, 2.2, 5.0)]
    assert shifts == sorted(shifts)


def test_forward_mount_shows_up_in_x():
    shift = com_shift_m(2.0, 7.0, (0.2, 0.0, 0.05))
    assert shift[0] == pytest.approx(0.2 * 2.0 / 9.0)
    assert shift[2] == pytest.approx(0.05 * 2.0 / 9.0)


def test_negative_payload_refused():
    with pytest.raises(ValueError):
        com_shift_m(-0.1, GO2_BASE_MASS_KG, MOUNT)


def test_com_range_covers_both_ends_plus_jitter():
    range_kg = ARM_PAYLOAD_TRAIN_RANGE_KG
    jitter = 0.03
    com_range = payload_com_range(range_kg, jitter_m=jitter)
    low = com_shift_m(range_kg[0])[2]
    high = com_shift_m(range_kg[1])[2]
    assert com_range["z"][0] == pytest.approx(low - jitter)
    assert com_range["z"][1] == pytest.approx(high + jitter)
    # x and y are pure jitter around the identity mount's zero lateral/forward offset.
    assert com_range["x"] == pytest.approx((-jitter, jitter))
    assert com_range["y"] == pytest.approx((-jitter, jitter))


def test_com_range_is_raised_from_the_recorded_mount_not_replaced_by_it():
    """Minus its jitter, the range tops out near 17 mm, not at the raw 70 mm mount: mass-weighted."""
    top = payload_com_range(ARM_PAYLOAD_TRAIN_RANGE_KG)["z"][1] - 0.03
    assert top < 0.02
    assert top < 0.07 / 2


def test_mass_event_params_are_an_add_with_inertia_recompute():
    params = mass_event_params((1.2, 2.2))
    assert params["body_name"] == "base"
    assert params["mass_distribution_params"] == (1.2, 2.2)
    assert params["operation"] == "add"
    assert params["recompute_inertia"] is True


def test_inverted_or_negative_ranges_refused():
    with pytest.raises(ValueError):
        mass_event_params((2.0, 1.0))
    with pytest.raises(ValueError):
        mass_event_params((-1.0, 1.0))
    with pytest.raises(ValueError):
        payload_com_range((3.0, 1.0))
