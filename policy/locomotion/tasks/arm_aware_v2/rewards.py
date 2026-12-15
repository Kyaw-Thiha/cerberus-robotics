"""Arm-aware reward terms for the v2 leg policy (pure numpy).

HIT graded relative manipulability penalty
------------------------------------------
FORM INFERRED, values HIT-published; confirm against the paper (arXiv 2612.16279) before training.

COMMON.md gives only the parameter names/values from HIT: ``rho_critical = 0.10``, ``rho_soft = 0.20``,
``kappa = 0.3``, ``lambda = 0.15``.  The exact published functional form is not in the repo, so this module
implements the simplest monotone graded form consistent with those values and the task statement:

* ``rho = manipulability / reference_manipulability``
* ``rho >= rho_soft``  -> penalty ``0``
* ``rho_critical <= rho < rho_soft`` -> smooth monotone ramp rising to ``kappa * lambda`` at ``rho_critical``
  (the "grows smoothly" region; ``u = (rho_soft - rho)/(rho_soft - rho_critical)``, penalty
  ``kappa * lambda * 3u^2 - 2u^3``, a cubic smoothstep with zero slope at both ends)
* ``rho < rho_critical`` -> maximal penalty ``kappa * lambda``

All constants live in ``policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml``; none are hardcoded here.
Callers pass them explicitly (or use :func:`manipulability_penalty` with keyword args from the config loader).

``base_tilt_tolerance`` is a reward/penalty slot, **disabled by default** (``enabled: false`` in the config); it is
enabled only if tilt instability appears in the GPU run.  Its form is our own simple hinge on body roll/pitch
beyond a tolerance, also controlled entirely by the config.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def graded_manipulability_penalty(
    rho: np.ndarray | float,
    *,
    rho_critical: float,
    rho_soft: float,
    kappa: float,
    lam: float,
) -> np.ndarray | float:
    """Monotone graded relative-manipulability penalty (see module docstring; FORM INFERRED).

    Args:
        rho: relative manipulability ``m/m_ref`` (scalar or array, any shape), non-negative.
        rho_critical: below this, the penalty is maximal.
        rho_soft: at/above this, the penalty is zero.
        kappa, lam: HIT-published constants; maximal penalty is ``kappa * lam``.

    Returns:
        Penalty values (non-negative, ≤ ``kappa*lam``), same shape as ``rho`` (float for scalar).
    """
    if rho_soft <= rho_critical:
        raise ValueError(f"rho_soft ({rho_soft}) must be > rho_critical ({rho_critical})")
    if kappa < 0.0 or lam < 0.0:
        raise ValueError("kappa and lam must be >= 0")
    arr = np.asarray(rho, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("rho must be finite")
    r = np.maximum(arr, 0.0)
    max_pen = float(kappa) * float(lam)
    span = float(rho_soft) - float(rho_critical)
    u = np.clip((float(rho_soft) - r) / span, 0.0, 1.0)
    smooth = 3.0 * u * u - 2.0 * u * u * u
    pen = max_pen * smooth
    # Explicitly enforce the exact plateaus for clarity/numerical safety (smoothstep already
    # gives 0 for u=0 and 1 for u=1).
    pen = np.where(r >= float(rho_soft), 0.0, pen)
    pen = np.where(r <= float(rho_critical), max_pen, pen)
    if arr.ndim == 0:
        return float(pen)
    return pen


def manipulability_penalty(
    manipulability: np.ndarray | float,
    reference_manipulability: float,
    *,
    rho_critical: float,
    rho_soft: float,
    kappa: float,
    lam: float,
) -> np.ndarray | float:
    """Penalty from absolute manipulability and a reference value (``rho = manip / reference``)."""
    ref = float(reference_manipulability)
    if ref <= 0.0:
        raise ValueError(f"reference_manipulability must be > 0, got {ref}")
    rho = np.asarray(manipulability, dtype=float) / ref
    return graded_manipulability_penalty(rho, rho_critical=rho_critical, rho_soft=rho_soft, kappa=kappa, lam=lam)


def base_tilt_penalty(
    roll: np.ndarray | float,
    pitch: np.ndarray | float,
    *,
    tolerance_rad: float,
    weight: float,
    enabled: bool = False,
) -> np.ndarray | float:
    """Optional ``base_tilt_tolerance`` slot (disabled by default; enable only if tilt instability appears).

    Hinge penalty ``weight * (max(|roll|, |pitch|) - tolerance_rad)_+`` — ours, simple and monotone; returns 0 when
    disabled (default) or within tolerance.  All values come from the config YAML.
    """
    arr_roll = np.asarray(roll, dtype=float)
    arr_pitch = np.asarray(pitch, dtype=float)
    if not (np.isfinite(arr_roll).all() and np.isfinite(arr_pitch).all()):
        raise ValueError("roll/pitch must be finite")
    tilt = np.maximum(np.abs(arr_roll), np.abs(arr_pitch))
    if not enabled:
        out = np.zeros_like(tilt, dtype=float)
    else:
        if tolerance_rad < 0.0 or weight < 0.0:
            raise ValueError("tolerance_rad and weight must be >= 0")
        out = float(weight) * np.maximum(tilt - float(tolerance_rad), 0.0)
    if out.ndim == 0:
        return float(out)
    return out


def total_arm_aware_penalty(
    manipulability: np.ndarray | float,
    *,
    config: Mapping[str, Any],
    roll: np.ndarray | float = 0.0,
    pitch: np.ndarray | float = 0.0,
) -> np.ndarray | float:
    """Convenience composition driven by the ``arm_aware_v2.yaml`` mapping.

    ``config`` is the loaded YAML dict; this function reads the HIT manipulability block and the optional
    ``base_tilt_tolerance`` block.  Returns a non-negative penalty (subtract it in the reward).
    """
    hit = config["hit"]
    manip = manipulability_penalty(
        manipulability,
        config["reference_manipulability"],
        rho_critical=hit["rho_critical"],
        rho_soft=hit["rho_soft"],
        kappa=hit["kappa"],
        lam=hit["lambda"],
    )
    tilt_cfg = config.get("base_tilt_tolerance", {})
    tilt = base_tilt_penalty(
        roll,
        pitch,
        tolerance_rad=float(tilt_cfg.get("tolerance_rad", 0.0)),
        weight=float(tilt_cfg.get("weight", 0.0)),
        enabled=bool(tilt_cfg.get("enabled", False)),
    )
    out = np.asarray(manip, dtype=float) + np.asarray(tilt, dtype=float)
    if out.ndim == 0:
        return float(out)
    return out


__all__ = [
    "base_tilt_penalty",
    "graded_manipulability_penalty",
    "manipulability_penalty",
    "total_arm_aware_penalty",
]
