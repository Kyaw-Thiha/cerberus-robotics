"""Lazy eval-policy callable shared by adapters: imports heavy libs only when called."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


class LazyEvalPolicy:
    """Callable wrapper that imports/loads the policy on first call (never at construction)."""

    def __init__(self, checkpoint: str | Path, loader: Callable[[str], Callable[[Any], Any]]) -> None:
        self.checkpoint = str(checkpoint)
        self._loader = loader
        self._loaded: Callable[[Any], Any] | None = None

    def __call__(self, observation: Any) -> Any:
        if self._loaded is None:
            self._loaded = self._loader(self.checkpoint)
        return self._loaded(observation)

    def reset(self) -> None:
        loaded = self._loaded
        if loaded is not None and hasattr(loaded, "reset"):
            loaded.reset()
