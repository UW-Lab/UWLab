# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST medium-gear meshing with seated small and large neighbors."""

from isaaclab.utils import configclass

from . import factory_assets_cfg as assets
from .assembly_keypoints import GEAR_MEDIUM, GEAR_MEDIUM_BOARD, GEAR_MEDIUM_BOARD_SHAFT_TIP
from .factory_profiles import GEAR_MEDIUM_PROFILE
from .rel_osc_env_cfg import Sim2RealEventsRealisticDRCfg, TerminationsCfg
from .task_board_env_cfg import (
    NISTTaskBoard,
    NISTTaskBoardRelOSCSim2RealEnvCfg,
    make_task_board_mass_randomization,
    make_task_board_progress_context,
    make_task_board_reset_positioning,
)


@configclass
class NISTGearMeshMediumSceneCfg(NISTTaskBoard):
    """Gear-only board scene with a dynamic medium gear."""

    nistboard = assets.NISTBOARD_TASK_CFGS["gear_medium"]
    rod = assets.GEAR_MEDIUM_DYNAMIC_CFG


@configclass
class GearMeshMediumEventsCfg(Sim2RealEventsRealisticDRCfg):
    """NIST reset and domain-randomization events for medium-gear meshing."""

    reset_positioning = make_task_board_reset_positioning(
        assembly_profile=GEAR_MEDIUM_PROFILE,
        assembly_fraction_range=(0.1, 1.0),
        held_geom=GEAR_MEDIUM,
        hover_anchor_offset=GEAR_MEDIUM_BOARD_SHAFT_TIP,
    )
    rand_mass_rod = make_task_board_mass_randomization(0.012)


@configclass
class GearMeshMediumTerminationsCfg(TerminationsCfg):
    """Success gates measured against the composite board's medium shaft."""

    progress_context = make_task_board_progress_context(
        held_geom=GEAR_MEDIUM,
        fixed_geom=GEAR_MEDIUM_BOARD,
    )


@configclass
class NISTGearMeshMediumRelOSCSim2RealEnvCfg(NISTTaskBoardRelOSCSim2RealEnvCfg):
    """NIST production recipe for medium-gear meshing."""

    scene: NISTGearMeshMediumSceneCfg = NISTGearMeshMediumSceneCfg(num_envs=128, env_spacing=2.0)
    events: GearMeshMediumEventsCfg = GearMeshMediumEventsCfg()
    terminations: GearMeshMediumTerminationsCfg = GearMeshMediumTerminationsCfg()
