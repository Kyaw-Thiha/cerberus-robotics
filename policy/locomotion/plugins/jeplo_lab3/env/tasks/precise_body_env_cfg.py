# This file is part of the JEPLO port glue (GPL-3.0 plugin; see plugin README.md).
"""Env config for the precise controller task: WholeBodyEnv plus reference-dataset replay."""

from __future__ import annotations

from isaaclab.utils import configclass

from .whole_body_env_cfg import WholeBodyEnvCfg


@configclass
class PreciseBodyEnvCfg(WholeBodyEnvCfg):
    """Whole-body env whose arm/body references come from recorded joint-body rollouts."""

    config_name: str = "precise_body_v1"
    reference_shards: tuple[str, ...] = ()
    reference_config: str = "dataset_v1"
    reference_window_steps: int = 1240   # 24.8 s at 50 Hz; a recorded 25 s episode holds 1249 steps
    reference_ramp_s: float = 0.5        # body command ramps neutral -> reference over this time


@configclass
class PreciseBodyEnvCfg_PLAY(PreciseBodyEnvCfg):
    """Play/test variant for body_test: deterministic flat env, no reference dataset required."""

    play: bool = True


__all__ = ["PreciseBodyEnvCfg", "PreciseBodyEnvCfg_PLAY"]
