"""Robot-mask helpers: label parsing, packing round trip, and the centroid rule the gate relies on."""

from __future__ import annotations

import numpy as np

from common.cerberus_eval import robot_mask as rm


def test_instance_labels_find_the_robot_and_ignore_the_scene():
    ids = np.array([[0, 3, 3], [0, 7, 0]], dtype=np.int64)
    labels = {
        "0": {"class": "BACKGROUND"},
        "3": {"class": "/World/envs/env_0/Robot/base/visuals"},
        "7": {"class": "/World/RootNode/living_room/sofa"},
    }
    mask = rm.robot_mask_from_labels(ids, labels)
    assert mask.dtype == bool
    assert mask.sum() == 2
    assert mask[0, 1] and mask[0, 2]
    assert not mask[1, 1]


def test_label_parsing_accepts_plain_strings_and_camel_case_info():
    data = {"data": np.array([[1, 2]], dtype=np.int64),
            "info": {"idToLabels": {"1": "/World/envs/env_0/Robot/base", "2": "wall"}}}
    ids, labels = rm.instance_ids_and_labels(data)
    assert ids.shape == (1, 2)
    assert rm.robot_mask_from_labels(ids, labels).tolist() == [[True, False]]


def test_no_matching_label_gives_an_empty_mask_not_an_error():
    ids = np.ones((4, 4), dtype=np.int64)
    assert not rm.robot_mask_from_labels(ids, {"1": "wall"}).any()


def test_pack_round_trip_preserves_centroid_and_video_size(tmp_path):
    width, height, stride = 32, 24, 4
    masks = []
    for i in range(5):
        mask = np.zeros((height, width), dtype=bool)
        mask[4:8, 4 * i:4 * i + 4] = True  # a 4x4 blob walking right, aligned to the stride
        masks.append(mask)
    masks.append(None)
    path = rm.save_masks(tmp_path / "m.npz", masks, (width, height), stride=stride)
    out, meta = rm.load_masks(path)
    assert out.shape == (6, height // stride, width // stride)
    assert meta["video_width"] == width and meta["video_height"] == height
    assert meta["found"][:5].all() and not meta["found"][5]
    for i in range(5):
        centroid = rm.mask_centroid(out[i])
        assert centroid is not None
        assert abs(centroid[0] - i) <= 0.75


def test_centroid_of_an_empty_mask_is_none():
    assert rm.mask_centroid(np.zeros((4, 4), dtype=bool)) is None
