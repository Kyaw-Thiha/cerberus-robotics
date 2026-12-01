"""One flat policy observation from whatever shape the observation API returns.

Isaac Lab's ``observation_manager.compute()`` returns what the configured groups produce, and the shape has changed
across releases: a single tensor, a ``{"policy": tensor}`` group dict, or a ``{"policy": {term: tensor}}`` term dict.
Two sessions and three jobs were lost to code that assumed the first while the stack returned the second or third —
``AttributeError: 'dict' object has no attribute 'clone'`` on the dump's first observation, swallowed by
``SimulationApp.close()`` exiting 0 (see ``NOTES.md``, session 17 D).

The rule for this repo: **never touch the observation object directly**. Call :func:`flatten_observation`, which
returns one ``(num_envs, dim)`` tensor built in the policy group's *declared term order* (by name, never by position),
which is the order the policy was trained in.

Kept free of Isaac imports so pytest can exercise it: tensors are duck-typed and numpy is handled too.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


def _to_rows(value: Any, num_envs: int):
    """``(num_envs, -1)`` list of rows for one term, for tensors, numpy arrays and ``(num_envs, ...)`` containers."""
    if hasattr(value, "detach"):  # torch tensor
        t = value.detach()
        if t.dim() == 0:
            t = t.reshape(1, 1)
        elif t.dim() == 1:
            t = t.reshape(1, -1) if num_envs == 1 else t.reshape(t.shape[0], -1)
        else:
            t = t.reshape(t.shape[0], -1)
        return t
    if hasattr(value, "shape") and not isinstance(value, (list, tuple)):
        import numpy as np

        a = np.asarray(value)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a.reshape(1, -1) if num_envs == 1 else a.reshape(a.shape[0], -1)
        else:
            a = a.reshape(a.shape[0], -1)
        return a
    if isinstance(value, (list, tuple)):
        import numpy as np

        return np.asarray(value, dtype=float).reshape(num_envs, -1)
    raise TypeError(f"cannot flatten observation term of type {type(value)!r}")


def _concat(parts: Iterable, num_envs: int):
    """Concatenate along the last axis; torch when every part is a tensor, numpy otherwise (so pytest needs no torch)."""
    parts = list(parts)
    if not parts:
        raise TypeError("observation has no terms to concatenate")
    if all(hasattr(p, "detach") for p in parts):
        import torch

        return torch.cat([p if p.dim() > 1 else p.reshape(1, -1) for p in parts], dim=-1)
    import numpy as np

    arrays = [np.asarray(p.reshape(p.shape[0], -1) if hasattr(p, "shape") else p) for p in parts]
    return np.concatenate(arrays, axis=-1)


def flatten_observation(obs: Any, group: str = "policy", terms: Sequence[str] | None = None,
                        num_envs: int = 1):
    """One ``(num_envs, dim)`` tensor for the ``group`` observation, in declared term order.

    ``terms`` is the group's term names in declaration order; when it is not passed the manager's own order is used
    (``group_obs_term_names``) and, failing that, the dict's insertion order. Names are matched by name, never by index.
    """
    if not isinstance(obs, dict):
        rows = _to_rows(obs, num_envs)
        return rows

    block = obs.get(group, obs)
    if not isinstance(block, dict):
        return _to_rows(block, num_envs)

    names = list(terms) if terms else None
    if names is None:
        for attr in ("group_obs_term_names",):
            table = getattr(block, attr, None) or getattr(obs, attr, None)
            if isinstance(table, dict) and isinstance(table.get(group), (list, tuple)):
                names = list(table[group])
                break
    if names is None:
        names = list(block.keys())
    ordered = [_to_rows(block[n], num_envs) for n in names if n in block]
    return _concat(ordered, num_envs)


def policy_terms(env: Any, group: str = "policy") -> list[str] | None:
    """The group's declared term names from a live env, or None when this Isaac Lab build does not expose them."""
    manager = getattr(getattr(env, "unwrapped", env), "observation_manager", None)
    table = getattr(manager, "group_obs_term_names", None)
    if isinstance(table, dict) and isinstance(table.get(group), (list, tuple)):
        return list(table[group])
    return None


def fresh_policy_observation(env: Any, group: str = "policy"):
    """Recompute the observation after a command write and return it flat. The only sanctioned way to read it."""
    raw = getattr(env, "unwrapped", env)
    obs = raw.observation_manager.compute()
    num_envs = int(getattr(raw, "num_envs", 1))
    return flatten_observation(obs, group=group, terms=policy_terms(env, group), num_envs=num_envs)
