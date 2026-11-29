"""Capability config validation, registry, door detection."""

import dataclasses

import pytest
import yaml

from planning.interfaces.capabilities import (
    CAPABILITY_DIR,
    Capabilities,
    CapabilityError,
    load_capabilities,
)
from planning.interfaces.doors import GridGapDoorProvider, YamlDoorProvider
from planning.interfaces.registry import GLOBAL_PLANNERS, Registry
from planning.tests.harness.maps import corridor_house, get_map, two_rooms


@pytest.mark.parametrize("name", ["jeplo", "jeplo_adapted", "jeplo_slow", "ppo"])
def test_capability_configs_load_and_label_sources(name):
    caps = load_capabilities(name)
    assert caps.response.source in ("measured", "assumed")
    assert caps.straight_speed_range[0] >= caps.min_nonzero_speed


def test_jeplo_envelope():
    c = load_capabilities("jeplo")
    assert c.min_nonzero_speed == 0.5 and c.yaw_rate_drive_max == 1.0 and c.yaw_rate_inplace_max == 2.0
    assert c.backward_range == (-1.0, -0.5)


@pytest.mark.parametrize("patch", [
    {"straight_speed_range": [0.3, 0.9]},          # below min_nonzero_speed
    {"tight_speed": 0.2},
    {"backward_range": [-0.4, -0.3]},
    {"response": {"lag_s": 0.1, "gain_vx": 1, "gain_wz": 1, "source": "guessed", "turn_drift_rad_per_rad": 0, "turn_drift_source": "assumed"}},
    {"yaw_rate_inplace_max": 9.0},
])
def test_invalid_capabilities_rejected(patch):
    d = yaml.safe_load((CAPABILITY_DIR / "jeplo.yaml").read_text())
    d.update(patch)
    with pytest.raises(CapabilityError):
        Capabilities.from_dict(d)


def test_missing_field_rejected():
    d = yaml.safe_load((CAPABILITY_DIR / "jeplo.yaml").read_text())
    del d["tight_speed"]
    with pytest.raises(CapabilityError):
        Capabilities.from_dict(d)


def test_registry_lazy_and_errors():
    assert "lattice_hull" in GLOBAL_PLANNERS.available()
    with pytest.raises(KeyError):
        GLOBAL_PLANNERS.get("nope")
    r = Registry("x", {})
    r.register("a", "planning.interfaces.types:Pose2D")
    with pytest.raises(ValueError):
        r.register("a", "planning.interfaces.types:Pose2D")
    assert r.get("a").__name__ == "Pose2D"


def test_grid_gap_detector_finds_synthetic_doors():
    grid, truth = two_rooms(0.8)
    found = GridGapDoorProvider().doors(grid)
    assert len(found) == 1 and abs(found[0].width_m - 0.8) < 0.1
    assert abs(found[0].center[0] - 4.0) < 0.2 and abs(found[0].center[1] - 2.5) < 0.2
    grid, truth = corridor_house()
    found = GridGapDoorProvider().doors(grid)
    # recall is the contract; the fallback also reports short narrow corridor stubs (documented limitation)
    assert len(truth) <= len(found) <= len(truth) + 2
    for t in truth:
        assert any(abs(f.center[0] - t.center[0]) < 0.25 and abs(f.center[1] - t.center[1]) < 0.25 for f in found)


def test_grid_gap_respects_width_band():
    grid, _ = two_rooms(1.6)
    assert GridGapDoorProvider().doors(grid) == []
    grid, _ = two_rooms(0.3)
    assert GridGapDoorProvider().doors(grid) == []


def test_house_grids_yield_doors():
    for name in ("house", "house_b"):
        grid, _ = get_map(name)
        assert grid.label == "ground_truth"
        doors = GridGapDoorProvider().doors(grid)
        assert doors and all(0.45 <= d.width_m <= 1.2 for d in doors)


def test_yaml_provider(tmp_path):
    p = tmp_path / "doors.yaml"
    p.write_text(yaml.safe_dump({"doors": [{"id": "a", "center": [1, 2], "normal": [0, 2], "width": 0.9}]}))
    grid, _ = two_rooms()
    (d,) = YamlDoorProvider(p).doors(grid)
    assert d.normal == (0.0, 1.0) and dataclasses.is_dataclass(d)
