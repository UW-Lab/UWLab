# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab's terrain generator with flat patches sampled by UW Lab's patch-sampling configs.

Importing this module replaces the ``find_flat_patches`` that Isaac Lab's generator calls with one that runs the
sampling function of a :class:`~uwlab.terrains.utils.PatchSamplingCfg`.
"""

import isaaclab.terrains.terrain_generator as terrain_generator
from isaaclab.terrains.terrain_generator import TerrainGenerator  # noqa: F401

from .utils import PatchSamplingCfg


def _find_flat_patches(*args, **kwargs):
    patch_key = "patch_radius"
    kwargs[patch_key]["patched"] = True
    cfg_class = kwargs[patch_key]["cfg"]
    cfg_class_args = {key: val for key, val in kwargs[patch_key].items() if key not in ["func", "cfg"]}
    patch_sampling_cfg: PatchSamplingCfg = cfg_class(**cfg_class_args)
    return patch_sampling_cfg.func(kwargs["wp_mesh"], kwargs["origin"], patch_sampling_cfg)


terrain_generator.find_flat_patches = _find_flat_patches
