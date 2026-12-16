# Copyright (c) 2026 Cerberus (glue; plugin GPL-3.0, see README.md).
"""JEPLO height-scan observation post-processing (same formula, numpy/torch dispatch).

JEPLO go2_loco_env.py observation path: relative ray height ``ray_hits_z - root_z`` with NaN/Inf
invalid rays mapped to +2.0 / -2.0 (as in JEPLO's ``nan_to_num(...)+clip(-2, 2)*0.5``).  Pure
array ops; no isaaclab/torch import at module level (``array_ops`` imports lazily).  UNTESTED IN
SIMULATOR; numpy + CPU-torch tested.
"""

from __future__ import annotations

from ..array_ops import ops_for


def height_scan_features(ray_hits_w, root_pos_w):
    """Return normalised height features shape ``(N, num_rays)`` from world ray hits."""
    ops = ops_for(ray_hits_w, root_pos_w)
    data = ray_hits_w[..., 2] - root_pos_w[:, 2:3]
    data = ops.nan_to_num(data, nan=2.0, posinf=2.0, neginf=-2.0)
    return ops.clip(data, min=-2.0, max=2.0) * 0.5


__all__ = ["height_scan_features"]
