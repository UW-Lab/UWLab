# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg as _TerrainGeneratorCfg
from isaaclab.utils import configclass


@configclass
class TerrainGeneratorCfg(_TerrainGeneratorCfg):
    """Terrain generator whose flat patches are sampled by :class:`~uwlab.terrains.utils.PatchSamplingCfg` configs."""

    class_type: type | str = "{DIR}.terrain_generator:TerrainGenerator"
