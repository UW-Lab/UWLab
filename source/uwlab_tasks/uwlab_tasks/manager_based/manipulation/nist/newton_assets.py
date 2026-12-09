# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD spawning with Newton SDF cooking on existing collision meshes."""

from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from pxr import Usd


def spawn_nist_usd(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> "Usd.Prim":
    from isaaclab.sim.utils import find_matching_prim_paths, get_current_stage
    from pxr import Usd, UsdGeom, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    if not cfg.mesh_collision_props:
        return prim
    stage = get_current_stage()
    for path in find_matching_prim_paths(prim_path) or [str(prim.GetPath())]:
        root = stage.GetPrimAtPath(path)
        # Author overrides on mesh prims, including originally instanced geometry.
        for child in Usd.PrimRange(root):
            if child.IsInstance():
                child.SetInstanceable(False)
        for child in Usd.PrimRange(root):
            if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI):
                sim_utils.apply_mesh_collision_properties(str(child.GetPath()), cfg.mesh_collision_props, stage=stage)
    return prim


@configclass
class NISTUsdFileCfg(sim_utils.UsdFileCfg):
    """USD spawner with explicit mesh-cooking overrides."""

    func = spawn_nist_usd
    mesh_collision_props: list = []
