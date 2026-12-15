"""Minimal in-memory fake of the h5py subset used by the demo-collection writers (h5py absent)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import numpy as np


class FakeDataset:
    def __init__(self, data: Any) -> None:
        self.data = np.asarray(data)
        self.shape = self.data.shape
        self.dtype = self.data.dtype


class FakeGroup:
    def __init__(self) -> None:
        self._children: dict[str, Any] = {}
        self.attrs: dict[str, Any] = {}

    def __contains__(self, key: str) -> bool:
        return key in self._children

    def __getitem__(self, key: str) -> Any:
        return self._children[key]

    def __delitem__(self, key: str) -> None:
        del self._children[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._children[key] = value

    def keys(self):
        return self._children.keys()

    def __iter__(self):
        return iter(self._children)

    def __len__(self) -> int:
        return len(self._children)

    def create_group(self, name: str) -> FakeGroup:
        group = FakeGroup()
        self._children[name] = group
        return group

    def create_dataset(self, name: str, data: Any) -> FakeDataset:
        dataset = FakeDataset(data)
        self._children[name] = dataset
        return dataset


class FakeH5File(FakeGroup):
    def __init__(self, path: str | Path, mode: str = "a") -> None:
        super().__init__()
        self.path = Path(path)
        self.mode = mode

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def make_open_h5(store: dict[str, FakeH5File] | None = None):
    """Return an ``open_h5(path, mode)`` callable backed by an in-memory ``store``."""
    store = {} if store is None else store

    def open_h5(path: str | Path, mode: str) -> FakeH5File:
        key = str(path)
        if key not in store:
            store[key] = FakeH5File(key, mode)
        return store[key]

    open_h5.store = store  # type: ignore[attr-defined]
    return open_h5
