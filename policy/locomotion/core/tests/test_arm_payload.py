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


# --- the authors' JEPLO env variant -------------------------------------------------------------


class _Event:
    def __init__(self, params):
        self.params = dict(params)


class _Events:
    def __init__(self):
        self.randomize_rigid_body_mass_base = _Event(
            {"mass_distribution_params": (-2.0, 5.0), "operation": "add"}
        )
        self.randomize_com_positions = _Event({"com_range": {"x": (-0.03, 0.03)}})


class _Cfg:
    def __init__(self):
        self.events = _Events()


def test_fixed_payload_replaces_the_authors_mass_range_with_a_deterministic_add():
    cfg = _Cfg()
    report = _mod.apply_jeplo_payload_events(cfg, payload_kg=1.624)
    assert cfg.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] == (1.624, 1.624)
    assert cfg.events.randomize_rigid_body_mass_base.params["operation"] == "add"
    assert report["mass_distribution_params_before"] == [-2.0, 5.0]
    assert report["mass_distribution_params_after"] == [1.624, 1.624]


def test_zero_payload_is_the_control_arm_mass_test():
    cfg = _Cfg()
    _mod.apply_jeplo_payload_events(cfg, payload_kg=0.0)
    assert cfg.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] == (0.0, 0.0)


def test_com_range_is_written_mass_weighted_for_the_payload():
    cfg = _Cfg()
    _mod.apply_jeplo_payload_events(cfg, payload_kg=1.624)
    z_low, z_high = cfg.events.randomize_com_positions.params["com_range"]["z"]
    expected = 0.07 * 1.624 / (6.921 + 1.624)
    assert z_low == pytest.approx(expected - 0.03)
    assert z_high == pytest.approx(expected + 0.03)


def test_extend_keeps_the_authors_hardware_range_and_widens_the_com():
    cfg = _Cfg()
    report = _mod.apply_jeplo_payload_events(cfg, mass_range_kg=(1.0, 2.5), extend_authors_range=True)
    assert cfg.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] == (-1.0, 7.5)
    com = cfg.events.randomize_com_positions.params["com_range"]
    assert com["x"] == pytest.approx((-0.06, 0.06))
    assert report["com_jitter_m"] == pytest.approx(0.06)


def test_range_without_extend_replaces_the_authors_range():
    cfg = _Cfg()
    _mod.apply_jeplo_payload_events(cfg, mass_range_kg=(1.0, 2.5))
    assert cfg.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] == (1.0, 2.5)


def test_exactly_one_mass_spec_is_required():
    with pytest.raises(ValueError):
        _mod.apply_jeplo_payload_events(_Cfg())
    with pytest.raises(ValueError):
        _mod.apply_jeplo_payload_events(_Cfg(), payload_kg=1.0, mass_range_kg=(1.0, 2.0))


def test_missing_event_terms_are_named_in_the_error():
    cfg = _Cfg()
    cfg.events.randomize_com_positions = None
    with pytest.raises(ValueError, match="randomize_com_positions"):
        _mod.apply_jeplo_payload_events(cfg, payload_kg=1.0)
