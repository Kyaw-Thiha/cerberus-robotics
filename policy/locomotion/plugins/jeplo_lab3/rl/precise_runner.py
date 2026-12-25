"""WholeBodyRunner hooks for the precise controller: wall-clock saves, SIGTERM stop, GPU cap."""

from __future__ import annotations

import signal
import time

import torch

from .whole_body_runner import WholeBodyRunner

SAVE_EVERY_S = 240.0  # checkpoint at least every 5 minutes even between update-interval saves


class PreciseRunner(WholeBodyRunner):
    """Adds a wall-clock save timer, clean SIGTERM stop and a GPU memory cap via the learn hooks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        run_cfg = self.cfg.get("run", {})
        self.time_save_s = float(run_cfg.get("time_save_interval_s", SAVE_EVERY_S))
        self.max_gpu_memory_gb = float(run_cfg.get("max_gpu_memory_gb", 15.0))
        self._stop_requested = False
        self.stopped_by_signal = False
        self.stopped_by_memory = False
        self._last_save_wall = time.monotonic()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, self._on_stop_signal)
            except (ValueError, OSError):
                pass

    def _on_stop_signal(self, signum, _frame):
        self._stop_requested = True
        print(f"[wb stop] signal {signum} received; stopping at the end of this update", flush=True)

    def peak_gpu_gb(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        return float(torch.cuda.max_memory_allocated(self.device)) / 1e9

    def _save_checkpoint(self, *args, **kwargs):
        path = super()._save_checkpoint(*args, **kwargs)
        self._last_save_wall = time.monotonic()
        return path

    def _should_stop(self) -> bool:
        if self._stop_requested:
            self.stopped_by_signal = True
            return True
        return False

    def _after_update(self) -> bool:
        if self._stop_requested:
            self.stopped_by_signal = True
            return True
        peak = self.peak_gpu_gb()
        if peak > self.max_gpu_memory_gb:
            print(
                f"[wb stop] peak GPU memory {peak:.2f} GB exceeds cap "
                f"{self.max_gpu_memory_gb:.2f} GB; saving and stopping",
                flush=True,
            )
            self.stopped_by_memory = True
            return True
        if time.monotonic() - self._last_save_wall >= self.time_save_s:
            self._save_checkpoint(f"model_{self.current_learning_iteration}.pt", export_onnx=False)
            print(
                f"[wb save] time save at update {self.current_learning_iteration} "
                f"({self.time_save_s:.0f}s since last save)",
                flush=True,
            )
        return False


__all__ = ["PreciseRunner"]
