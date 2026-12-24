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
    reference_window_steps: int = 250   # PROPOSED 5 s at 50 Hz


__all__ = ["PreciseBodyEnvCfg"]
