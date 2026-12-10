# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST 16 mm rectangular-peg insertion through the native board cutout."""

from isaaclab.utils import configclass

from . import factory_assets_cfg as assets
from .assembly_keypoints import RECTANGULAR_PEG_16MM, RECTANGULAR_PEG_16MM_BOARD
from .factory_profiles import RECTANGULAR_PEG_16MM_PROFILE
from .rel_osc_env_cfg import Sim2RealEventsRealisticDRCfg, TerminationsCfg
from .task_board_env_cfg import (
    NISTTaskBoard,
    NISTTaskBoardRelOSCSim2RealEnvCfg,
    make_task_board_mass_randomization,
    make_task_board_progress_context,
    make_task_board_reset_positioning,
)


@configclass
class NISTRectangularPeg16SceneCfg(NISTTaskBoard):
    """Task-specific board scene with the dynamic 16 mm rectangular peg."""

    nistboard = assets.NISTBOARD_TASK_CFGS["rectangular_peg"]
    rod = assets.RECTANGULAR_PEG_16MM_DYNAMIC_CFG


@configclass
class RectangularPeg16EventsCfg(Sim2RealEventsRealisticDRCfg):
    """NIST reset and domain-randomization events for rectangular insertion."""

    reset_positioning = make_task_board_reset_positioning(
        assembly_profile=RECTANGULAR_PEG_16MM_PROFILE,
        assembly_fraction_range=(0.0, 1.5),
        held_geom=RECTANGULAR_PEG_16MM,
        hover_anchor_offset=RECTANGULAR_PEG_16MM_BOARD.assembled_offset,
    )
    rand_mass_rod = make_task_board_mass_randomization(0.019)


@configclass
class RectangularPeg16TerminationsCfg(TerminationsCfg):
    """Success gates measured against the board's native rectangular opening."""

    progress_context = make_task_board_progress_context(
        held_geom=RECTANGULAR_PEG_16MM,
        fixed_geom=RECTANGULAR_PEG_16MM_BOARD,
    )


@configclass
class NISTRectangularPeg16RelOSCSim2RealEnvCfg(NISTTaskBoardRelOSCSim2RealEnvCfg):
    """NIST production recipe for 16 mm rectangular-peg insertion."""

    scene: NISTRectangularPeg16SceneCfg = NISTRectangularPeg16SceneCfg(num_envs=128, env_spacing=2.0)
    events: RectangularPeg16EventsCfg = RectangularPeg16EventsCfg()
    terminations: RectangularPeg16TerminationsCfg = RectangularPeg16TerminationsCfg()
