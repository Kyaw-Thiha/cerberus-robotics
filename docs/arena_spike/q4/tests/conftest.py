"""Skip the q4 tests that need box-only assets (the go2_arx5 URDF / patched USDs live on cloud boxes, not the laptop).

The tests are not changed: on a box where the assets exist they run as before. Each skip states which file is missing.
"""
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[4]
_ASSETS = _REPO / "data" / "assets" / "go2_arx5"
_URDF = _ASSETS / "go2_arx5.urdf"
_PATCHED = _ASSETS / "go2_arx5_patched.usd"
_PADBOXES = _ASSETS / "go2_arx5_padboxes.usd"

# test function name (without parametrisation) -> assets it needs
_NEEDS = {
    "test_fk_at_zero_matches_the_measured_stow_pose": (_URDF,),
    "test_fk_matches_an_independent_computation_at_random_poses": (_URDF,),
    "test_mount_z_equal_to_the_baked_value_is_accepted": (_PATCHED,),
    "test_missing_urdf_is_exit_3_not_run": (_PATCHED,),
    "test_full_spec_applies_every_layer": (_PATCHED, _PADBOXES),
    "test_asset_is_set_from_the_cfg_even_without_the_env_var": (_PATCHED, _PADBOXES),
    "test_apply_then_verify_round_trips_on_a_synthetic_perfect_build": (_PATCHED, _PADBOXES),
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        needs = _NEEDS.get(item.originalname or item.name)
        if not needs:
            continue
        missing = [p.name for p in needs if not p.exists()]
        if missing:
            item.add_marker(pytest.mark.skip(
                reason=f"box-only asset(s) not on this machine: {', '.join(missing)} (data/assets/go2_arx5)"))
