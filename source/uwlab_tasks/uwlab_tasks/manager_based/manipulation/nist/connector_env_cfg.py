# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST connector-insertion tasks on the populated NIST board."""

from isaaclab.utils import configclass

from . import factory_assets_cfg as assets
from .assembly_keypoints import (
    CONNECTOR_BNC_BOARD,
    CONNECTOR_BNC_BOARD_ENTRY,
    CONNECTOR_BNC_PLUG,
    CONNECTOR_WATERPROOF_BOARD,
    CONNECTOR_WATERPROOF_BOARD_ENTRY,
    CONNECTOR_WATERPROOF_PLUG,
    ObjectGeometryCfg,
    Offset,
)
from .factory_profiles import CONNECTOR_BNC_PROFILE, CONNECTOR_WATERPROOF_PROFILE
from .rel_osc_env_cfg import Sim2RealEventsRealisticDRCfg, TerminationsCfg
from .task_board_env_cfg import (
    NISTTaskBoard,
    NISTTaskBoardRelOSCSim2RealEnvCfg,
    make_task_board_mass_randomization,
    make_task_board_progress_context,
    make_task_board_reset_positioning,
)
from .utils import AssemblyProfileCfg


def _connector_events(
    profile: AssemblyProfileCfg,
    held_geom: ObjectGeometryCfg,
    hover_anchor: Offset,
    mass: float,
) -> Sim2RealEventsRealisticDRCfg:
    events = Sim2RealEventsRealisticDRCfg()
    events.reset_positioning = make_task_board_reset_positioning(
        assembly_profile=profile,
        assembly_fraction_range=(0.0, 1.0),
        held_geom=held_geom,
        hover_anchor_offset=hover_anchor,
    )
    events.rand_mass_rod = make_task_board_mass_randomization(mass)
    return events


def _connector_terminations(
    held_geom: ObjectGeometryCfg,
    fixed_geom: ObjectGeometryCfg,
) -> TerminationsCfg:
    terminations = TerminationsCfg()
    terminations.progress_context = make_task_board_progress_context(held_geom, fixed_geom)
    return terminations


@configclass
class NISTConnectorWaterproofSceneCfg(NISTTaskBoard):
    """Task-specific board scene with a dynamic waterproof plug."""

    nistboard = assets.NISTBOARD_TASK_CFGS["waterproof"]
    rod = assets.CONNECTOR_WATERPROOF_PLUG_DYNAMIC_CFG


@configclass
class NISTConnectorBNCSceneCfg(NISTTaskBoard):
    """Task-specific board scene with a dynamic BNC plug."""

    nistboard = assets.NISTBOARD_TASK_CFGS["bnc"]
    rod = assets.CONNECTOR_BNC_PLUG_DYNAMIC_CFG


@configclass
class NISTConnectorWaterproofRelOSCSim2RealEnvCfg(NISTTaskBoardRelOSCSim2RealEnvCfg):
    """NIST waterproof connector insertion recipe."""

    scene: NISTConnectorWaterproofSceneCfg = NISTConnectorWaterproofSceneCfg(num_envs=128, env_spacing=2.0)
    events: Sim2RealEventsRealisticDRCfg = _connector_events(
        CONNECTOR_WATERPROOF_PROFILE,
        CONNECTOR_WATERPROOF_PLUG,
        CONNECTOR_WATERPROOF_BOARD_ENTRY,
        0.05,
    )
    terminations: TerminationsCfg = _connector_terminations(
        CONNECTOR_WATERPROOF_PLUG,
        CONNECTOR_WATERPROOF_BOARD,
    )


@configclass
class NISTConnectorBNCRelOSCSim2RealEnvCfg(NISTTaskBoardRelOSCSim2RealEnvCfg):
    """NIST BNC bayonet connector insertion recipe."""

    scene: NISTConnectorBNCSceneCfg = NISTConnectorBNCSceneCfg(num_envs=128, env_spacing=2.0)
    events: Sim2RealEventsRealisticDRCfg = _connector_events(
        CONNECTOR_BNC_PROFILE,
        CONNECTOR_BNC_PLUG,
        CONNECTOR_BNC_BOARD_ENTRY,
        0.05,
    )
    terminations: TerminationsCfg = _connector_terminations(
        CONNECTOR_BNC_PLUG,
        CONNECTOR_BNC_BOARD,
    )
    # The BNC plug/socket meshes overflow the default 8,192 triangle pairs per environment (millions of
    # contact candidates dropped, losing plug contacts).
    physics_max_triangle_pairs_per_env: int | None = 16384
