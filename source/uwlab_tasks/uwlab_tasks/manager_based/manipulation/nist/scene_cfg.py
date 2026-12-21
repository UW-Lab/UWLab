# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene for nist: UR7e + mount + table + NIST board + held part."""

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import factory_assets_cfg as assets


@configclass
class NISTOSCSceneCfg(InteractiveSceneCfg):
    """RL training scene: OSC robot (arm gains 0) + a *dynamic* rod."""

    ground = assets.GROUND_CFG
    dome_light = assets.DOMELIGHT_CFG
    robot = assets.UR7E_OSC_ROBOT_CFG
    ur5_metal_support = assets.UR7E_METAL_SUPPORT_CFG
    table = assets.TABLE_CFG
    nistboard = assets.NISTBOARD_CFG
    rod = assets.ROD_16MM_DYNAMIC_CFG


@configclass
class NISTSim2RealSceneCfg(NISTOSCSceneCfg):
    """Sim2real training scene with implicit actuators and no motor delay."""

    robot = assets.UR7E_OSC_ROBOT_CFG
