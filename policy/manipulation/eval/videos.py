"""Wrist-camera mp4 capture for the first N eval successes and failures (policy input is wrist only)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from policy.manipulation.datasets.vision_dataset import FfmpegVideoWriter

CAMERA_KEYS = {"wrist": "wrist_cam_rgb"}


def select_video_episodes(
    records: Sequence[Mapping[str, Any]],
    *,
    max_successes: int = 3,
    max_failures: int = 5,
) -> list[dict[str, Any]]:
    """First ``max_successes`` successes and first ``max_failures`` failures in record order."""
    selected: list[dict[str, Any]] = []
    s = f = 0
    for rec in records:
        if rec.get("success"):
            if s < max_successes:
                selected.append({"seed": rec["seed"], "success": True, "failure_tag": "success"})
                s += 1
        elif f < max_failures:
            selected.append({"seed": rec["seed"], "success": False, "failure_tag": rec.get("failure_tag", "other")})
            f += 1
        if s >= max_successes and f >= max_failures:
            break
    return selected


class VideoCollector:
    """Buffer per-slot RGB frames and write mp4 for the first successes/failures as episodes finish."""

    def __init__(
        self,
        out_dir: str | Path,
        cell_id: str,
        fps: int = 20,
        *,
        max_successes: int = 3,
        max_failures: int = 5,
        codec: str = "libx264",
        order: Sequence[str] = ("wrist",),
    ) -> None:
        self.out_dir = Path(out_dir) / "videos"
        self.cell_id = cell_id
        self.fps = int(fps)
        self.max_successes = int(max_successes)
        self.max_failures = int(max_failures)
        self.codec = codec
        if not order or set(order) - set(CAMERA_KEYS):
            raise ValueError(f"video order must use wrist only, got {list(order)!r}")
        self.order = tuple(order)
        self.frames: dict[int, dict[str, list[np.ndarray]]] = {}
        self.successes_written = 0
        self.failures_written = 0
        self.written: list[str] = []
        self.skipped: list[dict[str, Any]] = []

    def on_reset(self, slots: Sequence[int]) -> None:
        for slot in slots:
            self.frames.pop(int(slot), None)

    def on_step(self, slot: int, step: int, raw_obs: Mapping[str, Any]) -> None:
        images = raw_obs.get("images")
        if not isinstance(images, Mapping):
            return
        buf = self.frames.setdefault(int(slot), {cam: [] for cam in self.order})
        for cam, key in CAMERA_KEYS.items():
            frame = images.get(key)
            if frame is None:
                continue
            arr = np.asarray(frame)
            if arr.ndim == 4:
                arr = arr[0 if arr.shape[0] == 1 else int(slot)]
            elif arr.ndim == 5:
                arr = arr[0 if arr.shape[0] == 1 else int(slot), 0]
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            buf[cam].append(np.array(arr, copy=True))

    def on_episode_end(self, slot: int, record: Mapping[str, Any]) -> None:
        slot = int(slot)
        buf = self.frames.pop(slot, None)
        success = bool(record.get("success"))
        if success and self.successes_written >= self.max_successes:
            return
        if not success and self.failures_written >= self.max_failures:
            return
        if not buf or any(not buf.get(cam) for cam in self.order):
            self.skipped.append({"seed": record.get("seed"), "reason": "no camera frames"})
            return
        n = min(len(buf[cam]) for cam in self.order)
        if n == 0:
            return
        gh, gw = buf["wrist"][0].shape[:2]
        if any(buf[cam][0].shape[:2] != (gh, gw) for cam in self.order):
            self.skipped.append({"seed": record.get("seed"), "reason": "camera shapes differ"})
            return
        ww = gw
        tag = "success" if success else str(record.get("failure_tag", "failure"))
        name = f"{self.cell_id}__{tag}__seed{record.get('seed')}.mp4"
        path = self.out_dir / name
        writer = FfmpegVideoWriter(
            path, gw * len(self.order), gh, self.fps, codec=self.codec, crf=23, gop=2
        )
        try:
            for i in range(n):
                side = buf[self.order[0]][i] if len(self.order) == 1 else np.concatenate(
                    [buf[cam][i] for cam in self.order], axis=1
                )
                writer.write(side)
        finally:
            writer.close()
        self.written.append(str(path))
        if success:
            self.successes_written += 1
        else:
            self.failures_written += 1
