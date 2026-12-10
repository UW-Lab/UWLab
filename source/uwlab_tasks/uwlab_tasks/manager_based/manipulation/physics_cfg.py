# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared assembly physics defaults."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.physics.newton_collision_cfg import NewtonCollisionPipelineCfg
from isaaclab_newton.physics.newton_manager_cfg import NewtonShapeCfg


def assembly_physics_cfg() -> NewtonCfg:
    """Create an independent Newton/MJWarp configuration."""
    return NewtonCfg(
        num_substeps=8,
        collision_decimation=2,
        solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast",
            iterations=100,
            ls_iterations=50,
            use_mujoco_contacts=False,
            update_data_interval=2,
            impratio=1.0,
            cone="pyramidal",
            njmax=2304,
            nconmax=512,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(broad_phase="sap"),
        default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.005, ke=1.6e5, kd=800.0, mu=0.5),
    )
