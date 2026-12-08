#!/usr/bin/env python3
"""Reset-safe external environment factory for Lab Mimic's ``generate_dataset.py`` (PLAN Rung 4).

The blocker (MEASURED, 2026-12-07):

* Lab v3.0.0 ``scripts/imitation_learning/isaaclab_mimic/generate_dataset.py:162`` calls bare ``env.reset()``.
* A bare reset reaches the reset events with ``env_ids=slice(None)``
  (``isaaclab/envs/manager_based_env.py:463-493`` and ``624-636``), and Arena's ``ResetBackgroundPhysics``
  does ``torch.as_tensor(env_ids, ...)`` on it: ``isaaclab_arena/terms/events.py:191`` in the local Arena checkout
  (``311d0f0``); ``docs/arena_integration_log.md:1199`` records the same failure on the 0.4.0 GA pin. It raises
  ``TypeError: 'slice' object cannot be interpreted as an integer`` on any background with nested physics (the
  Lightwheel kitchens).
* ``common/cerberus_compat/reset.py::reset_all`` already fixes it by passing an explicit id tensor. The recorder and
  the Q3/Q4 drivers use it; Lab's own script cannot, because it does not import our code.

This module is the smallest fix that does not patch Lab or Arena: an Arena *external environment factory* subclass
whose ``get_env`` swaps the embodiment's Mimic env class for one subclass that overrides ``reset()`` to go through
``reset_all``. It is selected with Lab/Arena's own flag, no shared file edited:

    --external_environment_class_path docs.arena_spike.q4.post.q4_reset_env:PostResetSafeEnvironment

The class is built lazily (module ``__getattr__``) because importing the real factory pulls in Isaac; the laptop can
import this module and exercise ``make_factory`` with fakes (``Q4/tests/test_post_reset_env.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

CACHE: dict[str, type] = {}


def _default_reset_all(env: Any, **kwargs: Any):
    """``common.cerberus_compat.reset.reset_all`` -- imported late so this module imports without torch."""
    from common.cerberus_compat.reset import reset_all

    return reset_all(env, **kwargs)


def make_reset_safe_class(base_cls: type, reset_all_fn: Callable[..., Any] | None = None) -> type:
    """Subclass ``base_cls`` so a bare ``reset()`` passes explicit env ids (fixes the slice bug)."""
    fn = reset_all_fn or _default_reset_all

    class Q4ResetSafeEnv(base_cls):
        """``reset()`` with no ids -> ``reset_all``; any explicit ids are forwarded untouched."""

        q4_reset_safe = True

        def reset(self, *args, **kwargs):
            if args or kwargs.get("env_ids") is not None:
                return super().reset(*args, **kwargs)
            return fn(self, **kwargs)

    Q4ResetSafeEnv.__name__ = f"{base_cls.__name__}Q4ResetSafe"
    Q4ResetSafeEnv.__qualname__ = Q4ResetSafeEnv.__name__
    return Q4ResetSafeEnv


def make_factory(base_factory: type, reset_all_fn: Callable[..., Any] | None = None) -> type:
    """Subclass an Arena environment factory so the env it returns resets through ``reset_all``."""

    class PostResetSafeEnvironment(base_factory):
        """Same kitchen environment; only the Mimic env class's ``reset`` differs."""

        def get_env(self, args_cli):
            arena_env = super().get_env(args_cli)
            embodiment = getattr(arena_env, "embodiment", None)
            mimic_env = getattr(embodiment, "mimic_env", None) if embodiment is not None else None
            if isinstance(mimic_env, type) and not getattr(mimic_env, "q4_reset_safe", False):
                embodiment.mimic_env = make_reset_safe_class(mimic_env, reset_all_fn)
            return arena_env

    PostResetSafeEnvironment.__name__ = "PostResetSafeEnvironment"
    PostResetSafeEnvironment.__qualname__ = PostResetSafeEnvironment.__name__
    return PostResetSafeEnvironment


def factory(reset_all_fn: Callable[..., Any] | None = None) -> type:
    """The real ``PostResetSafeEnvironment`` (built once), for in-process use and for Arena's import path."""
    if "PostResetSafeEnvironment" not in CACHE:
        from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb

        base = emb.get_arena_classes()[emb.ENV_FACTORY_CLASS]
        CACHE["PostResetSafeEnvironment"] = make_factory(base, reset_all_fn)
    return CACHE["PostResetSafeEnvironment"]


def __getattr__(name: str):
    """Arena resolves ``module:Class`` with ``getattr``; build the class only when it is actually requested."""
    if name == "PostResetSafeEnvironment":
        return factory()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
