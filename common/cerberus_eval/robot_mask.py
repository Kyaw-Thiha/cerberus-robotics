"""Robot masks from Replicator instance segmentation, and their compact on-disk form.

The Gate v3 "robot in world" check needs to know WHERE the robot appears in a rendered frame, not just that the
replay wrote a root pose. The replay therefore asks the renderer for an instance-segmentation mask of the robot on
the same render product as the RGB frame, downsamples it, and stores it beside the clip. ``clip_qa`` compares the
mask centroid with the projection of the LOGGED base pose.

Everything in this module is pure numpy (no omni/pxr import), so the mask decode, the packing and the centroid rule
are unit-tested off the GPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Instance-segmentation labels are prim paths. A label belongs to the robot when it contains one of these.
ROBOT_LABEL_MARKERS = ("/Robot/", "/Robot", "Robot/base", "robot")
MASK_STRIDE = 4  # store masks at 1/4 resolution: 1080p -> 270p, centroid error ~4 px, hundreds of frames fit


def _label_text(value: object) -> str:
    """A label from any Replicator version: a string, or a dict carrying ``class``/``semanticLabel``/``label``."""
    if isinstance(value, dict):
        for key in ("class", "semanticLabel", "label", "name"):
            if key in value:
                return _label_text(value[key])
        return " ".join(_label_text(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_label_text(v) for v in value)
    return str(value)


def instance_ids_and_labels(data: object) -> tuple[np.ndarray, dict]:
    """Split what an instance/semantic-segmentation annotator returns into (H, W) ids and the id->label map."""
    info: dict = {}
    if isinstance(data, dict):
        arr = data.get("data")
        info = data.get("info") or {}
        if not info and "idToLabels" in data:
            info = data
    else:  # older versions wrap the array in an object with `.data` / `.info`
        arr = getattr(data, "data", data)
        info = getattr(data, "info", {}) or {}
    arr = np.asarray(arr)
    if arr.ndim >= 3:  # (H, W, C) -- the first channel is the id for instance segmentation
        ids = arr[..., 0]
    else:
        ids = arr
    labels = info.get("idToLabels") or info.get("id_to_labels") or {}
    if not isinstance(labels, dict):
        labels = {}
    return ids.astype(np.int64, copy=False), labels


def robot_mask_from_labels(ids: np.ndarray, id_to_labels: dict,
                           markers: tuple[str, ...] = ROBOT_LABEL_MARKERS) -> np.ndarray:
    """Boolean mask of every pixel whose instance label names the robot. Empty mask when no id matches."""
    wanted: list[int] = []
    for key, value in id_to_labels.items():
        label = _label_text(value)
        if any(marker in label for marker in markers):
            try:
                wanted.append(int(key))
            except (TypeError, ValueError):
                continue
    if not wanted:
        return np.zeros(ids.shape, dtype=bool)
    return np.isin(ids, np.asarray(wanted, dtype=np.int64))


def mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    """(x, y) centroid of the True pixels, or None for an empty mask."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def downsample(mask: np.ndarray, stride: int = MASK_STRIDE) -> np.ndarray:
    """Keep every ``stride``-th pixel (nearest): enough for a centroid, small enough to store for every frame."""
    stride = max(1, int(stride))
    return np.asarray(mask, dtype=bool)[::stride, ::stride]


def pack_masks(masks: list[np.ndarray | None], video_size: tuple[int, int], *,
               stride: int = MASK_STRIDE) -> dict[str, np.ndarray]:
    """Pack per-frame masks (full resolution, or None for a frame with no mask) into npz arrays.

    Masks are downsampled here by ``stride``. ``video_size`` is (width, height) of the rendered clip, so the consumer
    can scale centroids back exactly.
    """
    width, height = int(video_size[0]), int(video_size[1])
    mw = (width + stride - 1) // stride
    mh = (height + stride - 1) // stride
    rows = []
    found = []
    for mask in masks:
        if mask is None:
            rows.append(np.zeros((mh, mw), dtype=bool))
            found.append(False)
            continue
        full = np.asarray(mask, dtype=bool)
        small = full[::max(1, stride), ::max(1, stride)]
        padded = np.zeros((mh, mw), dtype=bool)
        padded[: min(small.shape[0], mh), : min(small.shape[1], mw)] = small[:mh, :mw]
        rows.append(padded)
        found.append(bool(full.any()))
    stack = np.stack(rows) if rows else np.zeros((0, mh, mw), dtype=bool)
    packed = np.packbits(stack.reshape(len(rows), -1), axis=1) if rows else np.zeros((0, (mh * mw + 7) // 8),
                                                                                    dtype=np.uint8)
    return {
        "masks": packed,
        "frame_count": np.array(len(rows), dtype=np.int64),
        "mask_width": np.array(mw, dtype=np.int64),
        "mask_height": np.array(mh, dtype=np.int64),
        "video_width": np.array(width, dtype=np.int64),
        "video_height": np.array(height, dtype=np.int64),
        "stride": np.array(int(stride), dtype=np.int64),
        "found": np.asarray(found, dtype=bool),
    }


def save_masks(path: str | Path, masks: list[np.ndarray | None], video_size: tuple[int, int],
               *, stride: int = MASK_STRIDE) -> Path:
    path = Path(path)
    np.savez_compressed(path, **pack_masks(masks, video_size, stride=stride))
    return path


def load_masks(path: str | Path) -> tuple[np.ndarray, dict]:
    """(frame_count, mask_h, mask_w) bool masks plus the metadata needed to scale centroids to video pixels."""
    with np.load(path) as data:
        count = int(np.asarray(data["frame_count"]).reshape(-1)[0])
        mw = int(np.asarray(data["mask_width"]).reshape(-1)[0])
        mh = int(np.asarray(data["mask_height"]).reshape(-1)[0])
        packed = np.asarray(data["masks"])
        meta = {
            "video_width": int(np.asarray(data["video_width"]).reshape(-1)[0]) if "video_width" in data else mw,
            "video_height": int(np.asarray(data["video_height"]).reshape(-1)[0]) if "video_height" in data else mh,
            "found": np.asarray(data["found"], dtype=bool) if "found" in data else None,
        }
    if count == 0:
        return np.zeros((0, mh, mw), dtype=bool), meta
    unpacked = np.unpackbits(packed, axis=1)[:, : mw * mh]
    masks = unpacked.reshape(count, mh, mw).astype(bool)
    return masks, meta
