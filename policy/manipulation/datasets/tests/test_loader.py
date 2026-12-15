"""Tests for the public LeRobot SMOKE loader guards (never downloads in tests)."""

from __future__ import annotations

import pytest

from policy.manipulation.datasets import loader


def test_default_limit_is_200_mib_from_config():
    assert loader.default_size_limit_bytes() == 200 * 1024 * 1024


def test_refuses_without_allow_download_before_estimating():
    called = []
    with pytest.raises(loader.DownloadNotAllowedError, match="allow_download=True"):
        loader.load_public_lerobot_smoke(
            "any/repo",
            estimator=lambda rid: called.append(rid) or 1,
        )
    assert called == []


def test_refuses_when_over_size_limit_before_loading():
    loaded = []
    with pytest.raises(loader.DownloadTooLargeError, match="exceeds limit"):
        loader.load_public_lerobot_smoke(
            "any/repo",
            allow_download=True,
            max_size_mb=1,
            estimator=lambda rid: 2 * 1024 * 1024,
            dataset_loader=lambda rid: loaded.append(rid),
        )
    assert loaded == []


def test_refuses_over_default_limit():
    with pytest.raises(loader.DownloadTooLargeError):
        loader.load_public_lerobot_smoke(
            "any/repo",
            allow_download=True,
            estimator=lambda rid: 200 * 1024 * 1024 + 1,
            dataset_loader=lambda rid: None,
        )


def test_allows_small_dataset_and_labels_loader_call():
    sentinel = object()
    seen = []

    def fake_loader(repo_id):
        seen.append(repo_id)
        return sentinel

    result = loader.load_public_lerobot_smoke(
        "tiny/repo",
        allow_download=True,
        max_size_mb=1,
        estimator=lambda rid: 1024,
        dataset_loader=fake_loader,
    )
    assert result is sentinel
    assert seen == ["tiny/repo"]


def test_check_size_guard_exact_limit_passes_and_invalid_inputs_raise():
    loader.check_size_guard(100, 100)
    with pytest.raises(ValueError):
        loader.check_size_guard(-1, 100)
    with pytest.raises(ValueError):
        loader.check_size_guard(10, 0)


def test_negative_max_size_mb_rejected():
    with pytest.raises(ValueError):
        loader.load_public_lerobot_smoke(
            "any/repo", allow_download=True, max_size_mb=-1, estimator=lambda rid: 0
        )
