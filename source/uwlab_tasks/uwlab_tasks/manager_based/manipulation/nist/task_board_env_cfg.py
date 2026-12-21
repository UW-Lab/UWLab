# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared configuration helpers for the populated NIST task board."""

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import factory_assets_cfg as assets
from . import mdp as v2_mdp
from .assembly_keypoints import ObjectGeometryCfg, Offset
from .env_cfg import GRASP_POSE_RANGE, GRASPED_HOVER_POSE_RANGE, GRIPPER_GRASP_OFFSET, ROD_AIR_RANGE
from .rel_osc_env_cfg import NISTRelOSCSim2RealRealisticDREnvCfg, _reset_positioning_term
from .scene_cfg import NISTSim2RealSceneCfg
from .utils import AssemblyProfileCfg


@configclass
class NISTTaskBoard(NISTSim2RealSceneCfg):
    """NIST scene using the dedicated populated composite board."""

    nistboard = assets.NISTBOARD_TASK_SUITE_CFG


@configclass
class NISTTaskBoardRelOSCSim2RealEnvCfg(NISTRelOSCSim2RealRealisticDREnvCfg):
    """NIST recipe with a 2.5 mm contact offset on the held part."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.rod.spawn.collision_props.contact_offset = 0.0025


def make_task_board_reset_positioning(
    assembly_profile: AssemblyProfileCfg,
    assembly_fraction_range: tuple[float, float],
    held_geom: ObjectGeometryCfg,
    hover_anchor_offset: Offset,
) -> EventTerm:
    """Create the standard three-family reset accumulator for one task.

    Args:
        assembly_profile: Board-frame path from assembled to disassembled.
        assembly_fraction_range: Profile fraction range sampled at reset.
        held_geom: Held-object assembly and grasp geometry.
        hover_anchor_offset: Board-frame anchor for start-grasped resets.

    Returns:
        Collision-checked, balanced reset accumulator event.
    """
    term = _reset_positioning_term(
        chooser_kwargs={
            "assembly_profile": assembly_profile,
            "assembly_fraction_range": assembly_fraction_range,
            "held_grasp_anchor_offset": held_geom.grasp_offset,
            "held_align_offset": held_geom.assembled_offset,
            "held_graspable_offset": held_geom.grasp_offset,
            "hover_anchor_offset": hover_anchor_offset,
            "gripper_grasp_offset": GRIPPER_GRASP_OFFSET,
            "held_symmetry_id": held_geom.symmetry_id,
            "grasped_theta_range": held_geom.grasped_theta_range() if held_geom.grasp_start_at_touch else None,
            "rod_air_range": ROD_AIR_RANGE,
            "grasp_pose_range": GRASP_POSE_RANGE,
            "grasped_hover_pose_range": GRASPED_HOVER_POSE_RANGE,
            "fixed_asset_cfg": SceneEntityCfg("nistboard"),
        },
        fixed_asset_name="nistboard",
        reset_assets=("robot", "rod", "nistboard"),
    )
    object_gate = term.params["acceptance_conditions"]["object_collision_free"]
    object_gate.num_points = 2048
    object_gate.min_dist = -0.00005
    return term


def make_task_board_mass_randomization(mass: float) -> EventTerm:
    """Create absolute ±30 percent held-object mass randomization.

    Args:
        mass: Nominal held-object mass [kg].

    Returns:
        Startup mass-randomization event.
    """
    return EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("rod"),
            "mass_distribution_params": (0.7 * mass, 1.3 * mass),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )


def make_task_board_progress_context(
    held_geom: ObjectGeometryCfg,
    fixed_geom: ObjectGeometryCfg,
) -> DoneTerm:
    """Create the mating-keypoint success gate."""
    return DoneTerm(
        func=v2_mdp.progress_context,
        params={
            "orient_thresh": 0.025,
            "xy_thresh": 0.0025,
            "z_thresh": 0.001,
            "z_min": -0.001,
            "held_geom": held_geom,
            "fixed_geom": fixed_geom,
            "fixed_key": "nistboard",
        },
    )
