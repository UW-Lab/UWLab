# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from dataclasses import MISSING

from isaaclab.utils import configclass


@configclass
class ScriptedResetCfg:
    """Grasp and withdrawal proposals for one insertive object."""

    grasp_point: tuple[float, float, float] = MISSING
    """Fingertip target in the object frame [m]."""

    grasp_pose_range: dict[str, tuple[float, float]] = {"pitch": (math.pi / 2, math.pi / 2)}
    """Fingertip pose sampled about the grasp point, in the object frame [m, rad]."""

    gripper_angle: float = MISSING
    """Finger joint angle at which the pads touch the object [rad]."""

    assembled_pose: tuple[float, float, float, float, float, float, float] = MISSING
    """Assembled object pose in the receptive object's frame: position [m] and xyzw quaternion."""

    withdrawal: tuple[float, float, float] = MISSING
    """Translation from assembled to fully withdrawn, in the receptive object's frame [m]."""

    thread_lead: float | None = None
    """Travel per revolution of a threaded object [m]."""

    push_pose_range: dict[str, tuple[float, float]] | None = None
    """Open-gripper fingertip pose about the grasp point in world axes, for objects that are pushed in [m, rad]."""
