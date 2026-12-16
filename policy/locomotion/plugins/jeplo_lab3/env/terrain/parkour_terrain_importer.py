# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Parkour terrain importer (Lab 3.0 port of JEPLO parkour_terrain_importer.py).

UNTESTED IN SIMULATOR.  Changes vs JEPLO (breakage_env.md rows 12, 30):
- ``TerrainImporterCfg.class_type`` may be a ``"{DIR}..."`` string in 3.0; this class is selected by
  assigning it (or its module path) to ``TerrainImporterCfg.class_type`` in the scene cfg.
- ``cfg.validate()`` still exists on configclass, but 3.0 canonical validation is the free
  ``isaaclab.utils.validate(cfg)``; both run the same hook.
- 3.0 ``TerrainImporter`` imports the terrain generator via ``instantiate``; the port keeps direct
  construction of ``ParkourTerrainGenerator`` (same behaviour) while exposing
  ``terrain_generator_class`` to the env.
- Drops the unused ``omni.log`` import.
"""

from __future__ import annotations

import numpy as np
import torch
from isaaclab.terrains.terrain_importer import TerrainImporter
from isaaclab.terrains.terrain_importer_cfg import TerrainImporterCfg

from .parkour_terrain_generator import ParkourTerrainGenerator


class ParkourTerrainImporter(TerrainImporter):
    terrain_prim_paths: list[str]
    terrain_origins: torch.Tensor | None
    env_origins: torch.Tensor

    def __init__(self, cfg: TerrainImporterCfg):
        cfg.validate()
        self.cfg = cfg
        from isaaclab import sim as sim_utils

        self.device = sim_utils.SimulationContext.instance().device  # type: ignore
        self.terrain_prim_paths = []
        self.terrain_origins = None
        self.env_origins = None
        self._terrain_flat_patches = {}

        if self.cfg.terrain_type == "generator":
            if self.cfg.terrain_generator is None:
                raise ValueError("Input terrain type is 'generator' but no value provided for 'terrain_generator'.")
            self._terrain_generator_class = ParkourTerrainGenerator(
                cfg=self.cfg.terrain_generator,
                device=self.device,
            )
            self.import_mesh("terrain", self._terrain_generator_class.terrain_mesh)
            self.configure_env_origins(self._terrain_generator_class.terrain_origins)
            self._terrain_flat_patches = self._terrain_generator_class.flat_patches
        else:
            raise TypeError(f"Parkour Terrain type only support generator, not {self.cfg.terrain_type}")
        self.set_debug_vis(self.cfg.debug_vis)

    @property
    def terrain_generator_class(self):
        return self._terrain_generator_class

    def _compute_env_origins_grid(self, num_envs: int, env_spacing: float) -> torch.Tensor:
        env_origins = torch.zeros(num_envs, 3, device=self.device)
        num_rows = np.ceil(num_envs / int(np.sqrt(num_envs)))
        num_cols = np.ceil(num_envs / num_rows)
        ii, jj = torch.meshgrid(
            torch.arange(num_rows, device=self.device), torch.arange(num_cols, device=self.device), indexing="ij"
        )
        env_origins[:, 0] = -(ii.flatten()[:num_envs] - (num_rows - 1) / 2) * env_spacing
        env_origins[:, 1] = (jj.flatten()[:num_envs] - (num_cols - 1) / 2) * env_spacing
        env_origins[:, 2] = 0.0
        return env_origins


__all__ = ["ParkourTerrainImporter"]
