# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils import configclass

from . import osc_action


@configclass
class RelCartesianOSCActionCfg(ActionTermCfg):
    """Relative Cartesian PD configuration using the calibrated analytical Jacobian."""

    class_type: type[ActionTerm] = osc_action.RelCartesianOSCAction

    @configclass
    class OffsetCfg:
        """Offset configuration for body or frame offsets."""

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation offset."""
        rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        """Rotation offset as quaternion (w, x, y, z)."""

    joint_names: list[str] = MISSING
    """Joint names for the arm (regex supported)."""

    body_name: str = MISSING
    """End-effector body name (e.g., 'wrist_3_link')."""

    scale_xyz_axisangle: tuple[float, float, float, float, float, float] = MISSING
    """Per-DOF scaling for [x, y, z, rx, ry, rz] action deltas."""

    input_clip: tuple[float, float] | None = None
    """Optional symmetric clip range for scaled actions."""

    motion_stiffness: tuple[float, float, float, float, float, float] = (200.0, 200.0, 200.0, 3.0, 3.0, 3.0)
    """Task-space stiffness Kp for [x, y, z, rx, ry, rz]."""

    motion_damping_ratio: tuple[float, float, float, float, float, float] = (3.0, 3.0, 3.0, 1.0, 1.0, 1.0)
    """Task-space damping ratio. Kd = 2 * sqrt(Kp) * damping_ratio."""

    torque_limit: tuple[float, float, float, float, float, float] = (150.0, 150.0, 150.0, 28.0, 28.0, 28.0)
    """Per-joint torque limits (clamped after J^T multiplication)."""
