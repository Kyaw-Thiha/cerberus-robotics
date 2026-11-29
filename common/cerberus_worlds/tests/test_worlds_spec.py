import math

import pytest
import yaml

from common.cerberus_worlds import worlds
from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid


def _write(config_dir, name, data):
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _spec(**over):
    data = {
        "name": "commercial_shop",
        "kind": "commercial",
        "scene_id": "grscenes:ABC_usd",
        "spawn": {"xy": [1.0, 2.0], "yaw": 0.5, "floor_z": 0.0},
        "assets": {"doors": "doors.yaml", "rooms": "rooms.yaml", "occupancy": "occupancy.npz"},
        "routes": {"a": [[0.0, 0.0], [3.0, 4.0]]},
        "camera": {"preset": "overview"},
        "notes": ["n"],
    }
    data.update(over)
    return data


def test_load_world_reads_every_field(tmp_path):
    _write(tmp_path, "commercial_shop", _spec())
    spec = worlds.load_world("commercial_shop", tmp_path)
    assert spec.kind == "commercial"
    assert spec.spawn_xy == (1.0, 2.0)
    assert spec.spawn_yaw == 0.5
    assert spec.doors == "doors.yaml"
    assert spec.routes["a"][1] == (3.0, 4.0)
    assert spec.camera == {"preset": "overview"}


def test_route_length_is_euclidean_along_the_waypoints(tmp_path):
    _write(tmp_path, "w", _spec(routes={"r": [[0.0, 0.0], [3.0, 4.0], [3.0, 10.0]]}))
    spec = worlds.load_world("w", tmp_path)
    assert spec.route_length_m("r") == pytest.approx(5.0 + 6.0)


def test_unknown_kind_is_rejected(tmp_path):
    _write(tmp_path, "w", _spec(kind="warehouse"))
    with pytest.raises(ValueError, match="kind must be one of"):
        worlds.load_world("w", tmp_path)


def test_prefixed_name_is_rejected(tmp_path):
    _write(tmp_path, "w", _spec(name="cerberus_shop"))
    with pytest.raises(ValueError, match="project/session prefixes"):
        worlds.load_world("w", tmp_path)


def test_route_needs_two_waypoints(tmp_path):
    _write(tmp_path, "w", _spec(routes={"r": [[0.0, 0.0]]}))
    with pytest.raises(ValueError, match="at least 2 waypoints"):
        worlds.load_world("w", tmp_path)


def test_missing_world_lists_what_exists(tmp_path):
    _write(tmp_path, "a", _spec(name="a"))
    with pytest.raises(FileNotFoundError, match="have \\['a'\\]"):
        worlds.load_world("missing", tmp_path)


def test_assets_resolve_relative_to_the_scene_folder(tmp_path):
    _write(tmp_path, "w", _spec(assets={"doors": "doors.yaml", "rooms": "/abs/rooms.yaml"}))
    spec = worlds.load_world("w", tmp_path)
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "doors.yaml").write_text("x: 1\n")
    resolved = worlds.resolve_assets(spec, scene)
    assert resolved["doors"] == scene / "doors.yaml"
    assert resolved["rooms"] == __import__("pathlib").Path("/abs/rooms.yaml")
    assert worlds.missing_assets(spec, scene) == ["rooms: /abs/rooms.yaml"]


def _grid(arr, res=0.1, origin=(0.0, 0.0)):
    return OccupancyGrid(grid=arr.astype("int8"), origin_xy=origin, resolution_m=res, floor_z=0.0,
                         config=OccupancyConfig())


def test_route_clearance_flags_a_blocked_waypoint():
    a = [[FREE] * 20 for _ in range(20)]
    a = __import__("numpy").array(a)
    a[10, 10] = BLOCKED
    issues = worlds.route_clearance_issues([(0.5, 0.5), (1.05, 1.05)], _grid(a))
    assert any("waypoint 1" in i for i in issues)


def test_route_clearance_flags_a_segment_through_a_wall():
    import numpy as np

    a = np.full((20, 20), FREE)
    a[:, 10] = BLOCKED          # a wall down the middle
    issues = worlds.route_clearance_issues([(0.5, 0.5), (1.5, 0.5)], _grid(a))
    assert any("crosses blocked space" in i for i in issues)


def test_route_clearance_accepts_a_clear_route():
    import numpy as np

    a = np.full((20, 20), FREE)
    assert worlds.route_clearance_issues([(0.2, 0.2), (1.2, 0.2), (1.2, 1.2)], _grid(a)) == []


def test_route_clearance_honours_the_inflation_radius():
    import numpy as np

    a = np.full((40, 40), FREE)
    a[:, 20] = BLOCKED
    points = [(1.0, 1.0)]  # far from the wall: fine without a radius
    assert worlds.route_clearance_issues(points, _grid(a)) == []
    a[10, 18] = BLOCKED
    assert worlds.route_clearance_issues([(1.9, 1.05)], _grid(a), radius_m=0.3) != []


def test_world_names_are_listed_sorted(tmp_path):
    _write(tmp_path, "b", _spec(name="b"))
    _write(tmp_path, "a", _spec(name="a"))
    assert worlds.list_worlds(tmp_path) == ["a", "b"]


def test_floor_z_defaults_to_zero_and_xy_must_have_two_numbers(tmp_path):
    spec = _spec()
    del spec["spawn"]["floor_z"]
    _write(tmp_path, "w", spec)
    assert worlds.load_world("w", tmp_path).floor_z == 0.0
    bad = _spec(spawn={"xy": [1.0]})
    _write(tmp_path, "bad", bad)
    with pytest.raises(ValueError):
        worlds.load_world("bad", tmp_path)


def test_math_is_finite_for_default_spawn(tmp_path):
    _write(tmp_path, "w", {"name": "w", "kind": "house", "scene_id": "grscenes:X_usd"})
    spec = worlds.load_world("w", tmp_path)
    assert spec.spawn_xy == (0.0, 0.0)
    assert math.isfinite(spec.spawn_yaw)
