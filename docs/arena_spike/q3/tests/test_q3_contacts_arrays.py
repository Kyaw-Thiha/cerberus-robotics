"""Warp-array conversion and real contact-sensor reads in q3_contacts (CPU fakes, no pxr/warp)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _WarpLike:
    """Mimics a wp.array: item indexing raises, but numpy() conversion works."""

    def __init__(self, data):
        self._data = data

    def __getitem__(self, item):
        raise RuntimeError("Item indexing is not supported on wp.array objects")

    def numpy(self):
        import numpy as np

        return np.asarray(self._data)


class _FakeSensorData:
    def __init__(self, net_forces_w):
        self.net_forces_w = net_forces_w
        self.force_matrix_w = None


class _FakeSensor:
    def __init__(self, key, net_forces_w):
        self.key = key
        self.data = _FakeSensorData(net_forces_w)


class _FakeScene:
    def __init__(self, entities):
        self._entities = entities

    def keys(self):
        return self._entities.keys()

    def __getitem__(self, key):
        return self._entities[key]


class _FakeEnv:
    def __init__(self, entities):
        self.scene = _FakeScene(entities)


def test_to_list_converts_warp_like_array_without_indexing():
    from q3_contacts import _to_list

    arr = _WarpLike([[1, 2], [3, 4]])
    assert _to_list(arr) == [[1, 2], [3, 4]]


def test_pad_cube_sample_converts_all_wp_arrays_before_indexing():
    import q3_contacts

    class View:
        def get_contact_data(self, dt):
            return (
                _WarpLike([[5.0, 0.0, 0.0], [0.0, 0.0, 4.0]]),  # forces
                _WarpLike([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),  # points
                _WarpLike([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),  # normals
                _WarpLike([0.0, 0.0]),  # separations
                _WarpLike([[1, 1]]),  # counts
                _WarpLike([[0, 1]]),  # starts
            )

    probe = object.__new__(q3_contacts.PadCubeContacts)
    probe.ok = True
    probe.error = None
    probe.dt = 0.01
    probe.pad_names = ["link7", "link8"]
    probe._labels = ["link7", "link8"]
    probe.view = View()
    out = probe.sample()
    assert out["available"] is True, out
    assert out["total"] == 2
    assert out["pairs"][0]["pad"] == "link7" and out["pairs"][0]["normal_force_sum_n"] == 5.0
    assert out["pairs"][1]["pad"] == "link8" and out["pairs"][1]["normal_force_sum_n"] == 4.0
    assert out["normal_force_n"] == [5.0, 4.0]
    assert out["normal_force_total_n"] == 9.0


def test_cube_net_force_reads_the_real_contact_sensor():
    from q3_contacts import cube_net_force, find_contact_sensor_key

    assert find_contact_sensor_key(["robot", "dex_cube", "contact_sensor_dex_cube"], "dex_cube") == (
        "contact_sensor_dex_cube")
    assert find_contact_sensor_key(["robot", "dex_cube"], "dex_cube") is None
    sensor = _FakeSensor("contact_sensor_dex_cube", _WarpLike([[[1.0, 2.0, -3.0]]]))
    env = _FakeEnv({"dex_cube": object(), "contact_sensor_dex_cube": sensor})
    out = cube_net_force(env, "dex_cube")
    assert out["available"] is True
    assert out["sensor"] == "contact_sensor_dex_cube"
    assert out["attr"] == "net_forces_w"
    assert out["force_w"] == [1.0, 2.0, -3.0]


def test_cube_net_force_reports_missing_sensor():
    from q3_contacts import cube_net_force

    env = _FakeEnv({"dex_cube": object()})
    out = cube_net_force(env, "dex_cube")
    assert out["available"] is False and "contact_sensor_" in out["error"]
