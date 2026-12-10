# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD file spawners."""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils

if TYPE_CHECKING:
    from pxr import Usd


def spawn_from_usd_with_collision_approximation(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a USD file, then set ``physics:approximation`` on every collision mesh beneath it.

    Instanced collision meshes are de-instanced so the override can be authored.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for root in sim_utils.find_matching_prims(prim_path) or [prim]:
        stage = root.GetStage()
        paths = [
            p.GetPath()
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.MeshCollisionAPI)
        ]
        for path in paths:
            while stage.GetPrimAtPath(path).IsInstanceProxy():
                ancestor = stage.GetPrimAtPath(path).GetParent()
                while ancestor.IsInstanceProxy():
                    ancestor = ancestor.GetParent()
                ancestor.SetInstanceable(False)
            mesh_prim = stage.GetPrimAtPath(path)
            # The asset applies Newton SDF, which overrides the USD approximation token unless removed.
            for schema in mesh_prim.GetAppliedSchemas():
                if schema == "NewtonSDFCollisionAPI":
                    mesh_prim.RemoveAPI(schema)
            for attr in mesh_prim.GetAttributes():
                if "sdf" in attr.GetName().lower() or "hydroelastic" in attr.GetName().lower():
                    attr.Block()
            # Keep all source vertices: the default hull vertex limit shrinks the round rod.
            mesh_prim.AddAppliedSchema("NewtonMeshCollisionAPI")
            count = len(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get())
            mesh_prim.CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int).Set(max(64, count))
            UsdPhysics.MeshCollisionAPI(mesh_prim).CreateApproximationAttr().Set(cfg.collision_approximation)
    return prim


def spawn_robot_with_mesh_collisions(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Move Xform collision APIs onto their meshes for Newton import."""
    from pxr import Usd, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for root in sim_utils.find_matching_prims(prim_path) or [prim]:
        # De-instance first so inherited mesh properties can be authored locally.
        for item in Usd.PrimRange(root):
            if item.IsInstance():
                item.SetInstanceable(False)
        for item in Usd.PrimRange(root):
            if item.GetTypeName() != "Xform" or not item.HasAPI(UsdPhysics.CollisionAPI):
                continue
            meshes = [child for child in Usd.PrimRange(item) if child.GetTypeName() == "Mesh"]
            if not meshes:
                continue
            enabled = UsdPhysics.CollisionAPI(item).GetCollisionEnabledAttr().Get()
            approximation = (
                UsdPhysics.MeshCollisionAPI(item).GetApproximationAttr().Get()
                if item.HasAPI(UsdPhysics.MeshCollisionAPI)
                else "convexHull"
            )
            for mesh in meshes:
                UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr().Set(
                    True if enabled is None else enabled
                )
                UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr().Set(approximation or "convexHull")
            item.RemoveAPI(UsdPhysics.CollisionAPI)
            item.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    return prim
