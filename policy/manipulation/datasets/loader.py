"""Public LeRobot dataset SMOKE loader with a hard size guard (heavy imports are lazy).

This module exists for ONE small public LeRobot dataset used as a SMOKE test of the LeRobot install/pipeline.
It is NEVER used for training and NEVER runs in pytest: tests inject fake estimator/loader callables and
assert the refusal paths.  ``huggingface_hub`` and ``lerobot`` are imported only inside the default
callables, so importing this module is torch-free.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

_CONFIG_PATH = Path(__file__).with_name("config.yaml")
_MB = 1024 * 1024


class DownloadTooLargeError(RuntimeError):
    """Raised when the estimated dataset size exceeds the configured limit."""


class DownloadNotAllowedError(PermissionError):
    """Raised when the loader is invoked without the explicit ``allow_download=True`` opt-in."""


def _load_config() -> dict[str, Any]:
    with _CONFIG_PATH.open() as f:
        return yaml.safe_load(f) or {}


def default_size_limit_bytes() -> int:
    """Hard size limit in bytes, read from ``datasets/config.yaml`` (200 MiB by default)."""
    cfg = _load_config()
    limit_mb = cfg.get("smoke_size_limit_mb")
    if not isinstance(limit_mb, (int, float)) or limit_mb <= 0:
        raise RuntimeError(f"invalid smoke_size_limit_mb in {_CONFIG_PATH}: {limit_mb!r}")
    return int(limit_mb * _MB)


def check_size_guard(estimated_bytes: int, limit_bytes: int) -> None:
    """Pure guard: raise ``DownloadTooLargeError`` when ``estimated_bytes > limit_bytes``."""
    if estimated_bytes < 0 or limit_bytes <= 0:
        raise ValueError(f"invalid size guard inputs: estimated={estimated_bytes}, limit={limit_bytes}")
    if estimated_bytes > limit_bytes:
        raise DownloadTooLargeError(
            f"estimated download size {estimated_bytes} B exceeds limit {limit_bytes} B; refusing"
        )


def estimate_repo_size_bytes(repo_id: str, api: Any = None) -> int:
    """Estimate a HuggingFace dataset repo size from file metadata (lazy ``huggingface_hub`` import).

    If any sibling file has no reported size the estimate is refused (``RuntimeError``) rather than
    risking an unbounded download.
    """
    if api is None:
        from huggingface_hub import HfApi  # lazy heavy/network dependency

        api = HfApi()
    info = api.repo_info(repo_id=repo_id, repo_type="dataset", files_metadata=True)
    siblings = getattr(info, "siblings", None) or []
    total = 0
    for sibling in siblings:
        size = getattr(sibling, "size", None)
        if size is None:
            raise RuntimeError(
                f"cannot estimate size of dataset {repo_id!r}: file {getattr(sibling, 'rfilename', '?')!r} "
                "has no size metadata"
            )
        total += int(size)
    return total


def _default_dataset_loader(repo_id: str) -> Any:
    """Lazy LeRobot loader. SMOKE only."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:  # older layout
        from lerobot.datasets import LeRobotDataset
    return LeRobotDataset(repo_id=repo_id)


def load_public_lerobot_smoke(
    repo_id: str,
    *,
    allow_download: bool = False,
    max_size_mb: float | None = None,
    estimator: Callable[[str], int] | None = None,
    dataset_loader: Callable[[str], Any] | None = None,
    api: Any = None,
) -> Any:
    """Load ONE small public LeRobot dataset as a SMOKE test (labelled SMOKE, never for training).

    Refusals:
    - ``allow_download`` must be explicitly ``True`` (else ``DownloadNotAllowedError``).
    - The estimated size must be ``<= max_size_mb`` (default from ``datasets/config.yaml``, 200 MB);
      otherwise ``DownloadTooLargeError``.
    Heavy dependencies (huggingface_hub, lerobot) are imported only inside the default callables.
    """
    if not allow_download:
        raise DownloadNotAllowedError(
            "load_public_lerobot_smoke is a SMOKE-only download; pass allow_download=True explicitly"
        )
    limit_bytes = int(max_size_mb * _MB) if max_size_mb is not None else default_size_limit_bytes()
    if limit_bytes <= 0:
        raise ValueError(f"max_size_mb must be positive, got {max_size_mb!r}")
    estimate = estimator or (lambda rid: estimate_repo_size_bytes(rid, api=api))
    estimated = int(estimate(repo_id))
    check_size_guard(estimated, limit_bytes)
    loader = dataset_loader or _default_dataset_loader
    return loader(repo_id)
