#!/usr/bin/env python3
"""An ONNX actor as a ``policy(obs) -> actions`` callable, for the tour's PPO path.

``house_tour.py`` only knew the rsl_rl ``.pt`` runner, but the session-12 PPO candidate is deployed as ONNX (with its
weights in a sibling ``.onnx.data``). This adapter feeds the environment's own policy observation group, unchanged:
the observation layout is the training env's (term order, scales and the 187-cell height scan), so reshaping or
reordering it here would silently change what the policy sees.

Pure numpy/onnxruntime; torch is imported only when the action tensor is built, so unit tests need neither Isaac nor a
GPU.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_PROVIDERS = ("CPUExecutionProvider",)


class OnnxVecPolicy:
    """Fixed-batch (1, obs_dim) ONNX actor -> ``(1, action_dim)`` tensor on the env's device."""

    def __init__(self, path: str, obs_group: str = "policy", providers: Any = None, session: Any = None,
                 device: str | None = None) -> None:
        self.obs_group = obs_group
        self.device = device
        if session is None:
            import onnxruntime as ort  # lazy

            session = ort.InferenceSession(str(path), providers=list(providers or DEFAULT_PROVIDERS))
        self._session = session
        inputs = self._session.get_inputs()
        if not inputs:
            raise ValueError(f"{path}: ONNX graph has no inputs")
        self.input_name = inputs[0].name
        shape = tuple(inputs[0].shape)
        # rsl_rl exports a fixed batch of 1; the observation width is the last dimension
        self.input_dim = int(shape[-1]) if shape and isinstance(shape[-1], int) else None

    def vector(self, obs: Any) -> Any:
        """The policy-group observation as a float32 row; refuses a silent layout change."""
        import numpy as np  # lazy

        block = obs[self.obs_group] if isinstance(obs, Mapping) else obs
        if hasattr(block, "detach"):
            block = block.detach().cpu().numpy()
        vector = np.asarray(block, dtype=np.float32).reshape(-1)
        if self.input_dim is not None and vector.size != self.input_dim:
            raise ValueError(f"policy observation has {vector.size} values, the ONNX graph expects {self.input_dim}")
        return vector

    def run(self, obs: Any) -> Any:
        """One control step as a numpy ``(1, action_dim)`` row (torch-free, so the adapter is testable anywhere)."""
        import numpy as np  # lazy

        vector = self.vector(obs)
        raw = self._session.run(None, {self.input_name: vector.reshape(1, -1)})[0]
        return np.asarray(raw, dtype=np.float32).reshape(1, -1)

    def __call__(self, obs: Any) -> Any:
        import torch  # lazy: the tour already runs under Isaac's torch

        actions = self.run(obs)
        device = self.device
        if device is None:
            block = obs[self.obs_group] if isinstance(obs, Mapping) else obs
            device = getattr(block, "device", None)
        return torch.as_tensor(actions, dtype=torch.float32, device=device)
