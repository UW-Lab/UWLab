# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton simulation-speed settings shared by the NIST and OmniReset assembly tasks.

Each setting is opt-in through ``physics_*`` fields on the environment configuration and is
applied by :class:`~uwlab_tasks.manager_based.manipulation.newton_env.AssemblyNewtonEnv`.

* ``physics_static_pair_filter``: skip broadphase pairs between two shapes that can never move
  relative to each other (static or kinematic bodies), e.g. table against fixture.
* ``physics_table_plane_z``: replace the table slab's box collider by one Newton plane per world at
  this height [m] in the world frame, with the slab's (randomized) friction copied onto the plane.
* ``physics_convex_hull_shapes``: collide Newton mesh shapes whose label matches this regular
  expression as their convex hull (e.g. the NIST board bolts, which only need an outer surface).
* ``physics_sat_edge_axes``: required setting of the optional SAT culling patch
  (``scripts_v2/tools/patch_newton_sat.py``); see :func:`check_sat_edge_axes`.

The contact gap is set directly on the configuration with :func:`set_contact_gap`. Simplified
OmniReset collision geometry is authored in the task USDs (``*_collision.usd``), not applied here.
"""

from __future__ import annotations

import contextlib
import numpy as np
import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.sim import UsdFileCfg
    from isaaclab_newton.physics import NewtonManager
    from newton import Model


def set_contact_gap(cfg: ManagerBasedRLEnvCfg, gap: float) -> None:
    """Set the Newton contact gap [m] on the default shape config and on every asset collision fragment."""
    cfg.sim.physics.default_shape_cfg.gap = gap
    for name in list(vars(cfg.scene)):
        spawn = getattr(getattr(cfg.scene, name, None), "spawn", None)
        props = getattr(spawn, "collision_props", None)
        for fragment in props if isinstance(props, (list, tuple)) else [props] if props is not None else []:
            if hasattr(fragment, "contact_gap"):
                fragment.contact_gap = gap


def check_sat_edge_axes(required: bool | None) -> None:
    """Fail if Newton carries the SAT culling patch with a different edge-axis setting than the task needs.

    The setting is fixed when Newton is imported (``NEWTON_SAT_EDGE_AXES``), so it cannot be changed here.
    Unpatched Newton is accepted: the patch only removes work and never changes contacts.
    """
    if required is None:
        return
    from newton._src.geometry import contact_reduction_global as reduction

    actual = getattr(reduction, "SAT_EDGE_AXES", None)
    if actual is not None and getattr(reduction, "ENABLE_SAT_COMPACT", False) and bool(actual) != required:
        raise RuntimeError(
            f"This task requires NEWTON_SAT_EDGE_AXES={int(required)} for the SAT culling patch; "
            f"Newton was imported with {int(bool(actual))}. Set it before launching."
        )


def wrap_table_spawn(spawn_cfg: UsdFileCfg) -> None:
    """Disable the table slab collider; the per-world plane from :func:`table_plane_hook` replaces it."""
    original = spawn_cfg.func

    def spawn(prim_path, cfg, *args, **kwargs):
        prim = original(prim_path, cfg, *args, **kwargs)
        from isaaclab.sim.utils import find_matching_prim_paths, get_current_stage
        from pxr import Usd, UsdPhysics

        stage = get_current_stage()
        disabled = 0
        for root in find_matching_prim_paths(prim_path) or [str(prim.GetPath())]:
            for item in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if item.IsInstance():
                    item.SetInstanceable(False)
            for item in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if item.GetName() == "mesh_0" and item.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(item).CreateCollisionEnabledAttr().Set(False)
                    disabled += 1
        if not disabled:
            raise RuntimeError(f"Table slab collider mesh_0 not found under {prim_path}")
        return prim

    spawn_cfg.func = spawn


def table_plane_hook(table_top_z: float) -> Callable[..., None]:
    """Newton per-world builder hook that adds a static plane at ``world_z + table_top_z``."""

    def hook(builder, world, pos, quat):
        z0 = float(pos[2]) + table_top_z
        # Collision only: viewers would otherwise draw an endless floor at table height.
        shape_cfg = builder.default_shape_cfg.copy()
        shape_cfg.is_visible = False
        builder.add_shape_plane(
            plane=(0.0, 0.0, 1.0, -z0), width=0.0, length=0.0, body=-1, cfg=shape_cfg, label="TablePlane"
        )

    return hook


def sync_table_plane_friction(model: Model, manager: NewtonManager) -> int:
    """Copy each world's table-slab material onto that world's plane. Returns the number of planes."""
    labels = list(getattr(model, "shape_label", None) or getattr(model, "shape_key", None) or [])
    worlds = model.shape_world.numpy()
    slab = {int(worlds[i]): i for i, label in enumerate(labels) if label and label.endswith("/Table/collisions/mesh_0")}
    planes = {int(worlds[i]): i for i, label in enumerate(labels) if label and "TablePlane" in label}
    if not planes:
        raise RuntimeError("No TablePlane shapes in the Newton model")
    for attr in (
        "shape_material_mu",
        "shape_material_mu_torsional",
        "shape_material_mu_rolling",
        "shape_material_restitution",
    ):
        values = getattr(model, attr, None)
        if values is None:
            continue
        v = values.numpy()
        for world, plane in planes.items():
            if world in slab:
                v[plane] = v[slab[world]]
        values.assign(v)
    import newton

    manager.add_model_change(newton.ModelFlags.SHAPE_PROPERTIES)
    return len(planes)


def _hull_mesh(source):
    from scipy.spatial import ConvexHull

    import newton

    v = np.asarray(source.vertices, dtype=np.float64)
    hull = ConvexHull(v)
    keep = np.unique(hull.simplices)
    remap = {int(o): j for j, o in enumerate(keep)}
    faces = np.array([[remap[int(x)] for x in s] for s in hull.simplices], dtype=np.int32)
    points = v[keep]
    centroid = points.mean(0)
    for f in faces:  # orient outward
        p = points[f]
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), p[0] - centroid) < 0:
            f[[1, 2]] = f[[2, 1]]
    return newton.Mesh(points.astype(np.float32), faces.flatten())


@contextlib.contextmanager
def convex_hull_shapes(pattern: str | None) -> Iterator[None]:
    """While active, ``ModelBuilder.finalize`` replaces mesh shapes whose label matches ``pattern`` by their hull."""
    if not pattern:
        yield
        return
    import newton

    original = newton.ModelBuilder.finalize
    regex = re.compile(pattern)

    def finalize(self, *args, **kwargs):
        labels = getattr(self, "shape_label", None) or getattr(self, "shape_key", None) or []
        cache = {}
        for i, label in enumerate(labels):
            source = self.shape_source[i] if i < len(self.shape_source) else None
            if source is None or not hasattr(source, "indices") or not regex.search(str(label)):
                continue
            if id(source) not in cache:
                cache[id(source)] = _hull_mesh(source)
            self.shape_source[i] = cache[id(source)]
        return original(self, *args, **kwargs)

    newton.ModelBuilder.finalize = finalize
    try:
        yield
    finally:
        newton.ModelBuilder.finalize = original
