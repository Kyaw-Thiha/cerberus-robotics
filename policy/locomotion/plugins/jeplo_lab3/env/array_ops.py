# Copyright (c) 2026 Cerberus (glue only; see JEPLO GPL-3.0 notice in plugin README).
"""Tiny numpy/torch dispatch helpers shared by the ported JEPLO env math modules.

The JEPLO reward and command-curriculum formulas were written against torch tensors in the original
code.  This plugin keeps ONE implementation of each formula and selects the array namespace from the
input arrays: torch tensors get torch ops (GPU, no host sync), numpy arrays get numpy ops so the same
formulas are CPU-testable on the laptop (no torch installed).
"""

from __future__ import annotations

import numpy as np


class _NumpyOps:
    name = "numpy"

    @staticmethod
    def exp(x):
        return np.exp(x)

    @staticmethod
    def square(x):
        return np.square(x)

    @staticmethod
    def sum(x, dim):
        return x.sum(axis=dim)

    @staticmethod
    def sum_bool(x, dim):
        return x.sum(axis=dim).astype(float)

    @staticmethod
    def where(cond, a, b):
        return np.where(cond, a, b)

    @staticmethod
    def norm(x, dim, ord=None):
        if ord is None:
            return np.linalg.norm(x, axis=dim)
        return np.linalg.norm(x, axis=dim, ord=ord)

    @staticmethod
    def abs(x):
        return np.abs(x)

    @staticmethod
    def clamp(x, min=None, max=None):
        return np.clip(x, min, max)

    @staticmethod
    def mean(x, dim):
        return x.mean(axis=dim)

    @staticmethod
    def maximum(a, b):
        return np.maximum(a, b)

    @staticmethod
    def minimum(a, b):
        return np.minimum(a, b)

    @staticmethod
    def any(x, dim):
        return np.any(x, axis=dim)

    @staticmethod
    def all(x, dim):
        return np.all(x, axis=dim)

    @staticmethod
    def isnan(x):
        return np.isnan(x)

    @staticmethod
    def isinf(x):
        return np.isinf(x)

    @staticmethod
    def max(x, dim):
        return np.max(x, axis=dim)

    @staticmethod
    def min(x, dim):
        return np.min(x, axis=dim)

    @staticmethod
    def unsqueeze(x, dim):
        return np.expand_dims(x, axis=dim)

    @staticmethod
    def reshape(x, shape):
        return np.reshape(x, shape)

    @staticmethod
    def nan_to_num(x, nan=0.0, posinf=None, neginf=None):
        return np.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)

    @staticmethod
    def clip(x, min=None, max=None):
        return np.clip(x, min, max)

    @staticmethod
    def zeros_like(x):
        return np.zeros_like(x)

    @staticmethod
    def full_like(x, value):
        return np.full_like(x, value)

    @staticmethod
    def as_tensor(values, like):
        return np.asarray(values, dtype=getattr(like, "dtype", float))

    @staticmethod
    def pow(x, p):
        return np.power(x, p)

    @staticmethod
    def pow_base(expr, p):
        # numpy expression already matches torch; kept for symmetry with torch ops
        return expr**p


class _TorchOps:
    name = "torch"

    @staticmethod
    def _torch():
        import torch

        return torch

    @classmethod
    def exp(cls, x):
        return cls._torch().exp(x)

    @classmethod
    def square(cls, x):
        return cls._torch().square(x)

    @classmethod
    def sum(cls, x, dim):
        return cls._torch().sum(x, dim=dim)

    @classmethod
    def sum_bool(cls, x, dim):
        return cls._torch().sum(x, dim=dim).float()

    @classmethod
    def where(cls, cond, a, b):
        return cls._torch().where(cond, a, b)

    @classmethod
    def norm(cls, x, dim, ord=None):
        if ord is None:
            return cls._torch().linalg.norm(x, dim=dim)
        return cls._torch().linalg.norm(x, dim=dim, ord=ord)

    @classmethod
    def abs(cls, x):
        return cls._torch().abs(x)

    @classmethod
    def clamp(cls, x, min=None, max=None):
        return cls._torch().clamp(x, min=min, max=max)

    @classmethod
    def mean(cls, x, dim):
        return cls._torch().mean(x, dim=dim)

    @classmethod
    def maximum(cls, a, b):
        return cls._torch().maximum(a, b)

    @classmethod
    def minimum(cls, a, b):
        return cls._torch().minimum(a, b)

    @classmethod
    def any(cls, x, dim):
        return cls._torch().any(x, dim=dim)

    @classmethod
    def all(cls, x, dim):
        return cls._torch().all(x, dim=dim)

    @classmethod
    def isnan(cls, x):
        return cls._torch().isnan(x)

    @classmethod
    def isinf(cls, x):
        return cls._torch().isinf(x)

    @classmethod
    def max(cls, x, dim):
        return cls._torch().max(x, dim=dim).values

    @classmethod
    def min(cls, x, dim):
        return cls._torch().min(x, dim=dim).values

    @classmethod
    def unsqueeze(cls, x, dim):
        return x.unsqueeze(dim)

    @classmethod
    def reshape(cls, x, shape):
        return x.reshape(shape)

    @classmethod
    def nan_to_num(cls, x, nan=0.0, posinf=None, neginf=None):
        return cls._torch().nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)

    @classmethod
    def clip(cls, x, min=None, max=None):
        return cls._torch().clamp(x, min=min, max=max)

    @classmethod
    def zeros_like(cls, x):
        return cls._torch().zeros_like(x)

    @classmethod
    def full_like(cls, x, value):
        return cls._torch().full_like(x, value)

    @classmethod
    def as_tensor(cls, values, like):
        torch = cls._torch()
        return torch.as_tensor(values, dtype=like.dtype, device=like.device)

    @classmethod
    def pow(cls, x, p):
        return cls._torch().pow(x, p)

    @classmethod
    def pow_base(cls, expr, p):
        return expr**p


NUMPY_OPS = _NumpyOps()
TORCH_OPS = _TorchOps()


def ops_for(*arrays):
    """Return torch ops if any input is a torch tensor, else numpy ops."""
    for value in arrays:
        if isinstance(value, (tuple, list)):
            for item in value:
                if type(item).__module__.split(".")[0] == "torch":
                    return TORCH_OPS
            continue
        if type(value).__module__.split(".")[0] == "torch":
            return TORCH_OPS
    return NUMPY_OPS


__all__ = ["NUMPY_OPS", "TORCH_OPS", "ops_for"]
