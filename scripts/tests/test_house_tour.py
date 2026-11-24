"""house_tour helpers: route parsing and the measured (not configured) stream rates."""

from __future__ import annotations

import json

import house_tour


def test_measured_rate_uses_the_recorded_timestamps():
    assert house_tour.StreamRecorder._measured_hz([0.0, 0.02, 0.04, 0.06]) == 50.0
    assert house_tour.StreamRecorder._measured_hz([0.0]) is None
    assert house_tour.StreamRecorder._measured_hz([]) is None
    assert house_tour.StreamRecorder._measured_hz([1.0, 1.0]) is None


def test_route_file_supplies_ordered_stops_and_names(tmp_path):
    path = tmp_path / "rooms.json"
    path.write_text(json.dumps([
        {"name": "West room", "stop_xy": [-7.95, 1.73], "face_xy": [-7.9, 2.6]},
        {"name": "East room", "stop_xy": [4.45, -2.12], "face_xy": [4.5, -2.8]},
    ]))
    goals, rooms = house_tour.load_route(str(path), None, (0.0, 0.0), 5, 0)
    assert goals == [(-7.95, 1.73), (4.45, -2.12)]
    assert [room["name"] for room in rooms] == ["West room", "East room"]
