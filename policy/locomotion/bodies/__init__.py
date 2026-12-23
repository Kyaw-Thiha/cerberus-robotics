"""Body backends and their cards.

``register_bodies()`` registers every card's ``backend`` (lazy ``module:Class``) in the
``common.cerberus_policies.registry`` ``body`` slot; it is idempotent. The registry stays
untouched, so policy -> common is the only dependency direction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CARDS_DIR = Path(__file__).resolve().parent / "cards"
BODY_NAMES: tuple[str, ...] = ("go2_arx5_joint_body_v1", "go2_arx5_joint_body_debug", "go2_arx5_locomotion_v2_1")


def card_backends(cards_dir: str | Path | None = None) -> dict[str, str]:
    """``name -> lazy module:Class`` for every card yaml in ``cards_dir``."""
    directory = Path(cards_dir) if cards_dir is not None else CARDS_DIR
    out: dict[str, str] = {}
    for path in sorted(directory.glob("*.yaml")):
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        name = (data or {}).get("name")
        backend = (data or {}).get("backend")
        if not isinstance(name, str) or not name or not isinstance(backend, str) or ":" not in backend:
            raise ValueError(f"{path}: card needs a name and a lazy module:Class backend")
        out[name] = backend
    return out


def register_bodies(cards_dir: str | Path | None = None) -> list[str]:
    """Register each card's backend in the ``body`` slot once (returns the registered names)."""
    from common.cerberus_policies import registry

    registered = []
    existing = set(registry.available_backends("body"))
    for name, backend in card_backends(cards_dir).items():
        if name not in existing:
            registry.register_backend("body", name, backend)
        registered.append(name)
    return registered


def body_config(name: str, cards_dir: str | Path | None = None) -> dict[str, Any]:
    """Card kwargs for ``registry.get_backend('body', name, config=...)``."""
    backends = card_backends(cards_dir)
    if name not in backends:
        raise KeyError(f"unknown body {name!r}; cards: {sorted(backends)}")
    return {"card_path": str(Path(cards_dir or CARDS_DIR) / f"{name}.yaml")}


__all__ = ["BODY_NAMES", "CARDS_DIR", "body_config", "card_backends", "register_bodies"]
