# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2027, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared NIST reset ranges and the three-family reset-strategy builder."""

import math
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

from . import mdp as v2_mdp
from .assembly_keypoints import NIST_BOARD, ROD_16MM, Offset
from .factory_profiles import ROD_INSERT_PROFILE

if TYPE_CHECKING:
    from .utils import AssemblyProfileCfg

NIST_BOARD_ANYWHERE_RANGE = {
    "x": (0.3, 0.55),
    "y": (-0.1, 0.3),
    "z": (0.0, 0.0),
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (-math.pi, math.pi),
}

NIST_BOARD_SIM2REAL_RANGE = {
    **NIST_BOARD_ANYWHERE_RANGE,
    "yaw": (math.pi - math.pi / 12, math.pi + math.pi / 12),
}

# UR7e arm joints + the calibrated TCP body used as the IK target.
_UR7E_ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
_UR7E_EE_BODY = "robotiq_fingertip_centered"

ROD_ASSEMBLY_FRACTION_RANGE = (0.0, 1.1)

# Covers most of where the board can be, within reach of the arm. Parts dropped from higher can sink in and get kicked.
ROD_AIR_RANGE = {
    "x": (0.0, 0.75),
    "y": (-0.5, 0.5),
    "z": (0.028, 0.08),
    "roll": (-0.5, 0.5),
    "pitch": (-0.5, 0.5),
    "yaw": (-math.pi, math.pi),
}

GRASP_POSE_RANGE = {
    "x": (-0.005, 0.005),
    "y": (-0.005, 0.005),
    "z": (-0.005, 0.005),
    "roll": (0.0, 0.0),
    "pitch": (math.pi / 2 - 0.3, math.pi / 2 + 0.3),
    "yaw": (-math.pi, math.pi),
}

UR7E_GRIPPER_COUPLING = {
    "finger_joint": 1.0,
    "right_outer_knuckle_joint": 1.0,
    "left_inner_knuckle_joint": 1.0,
    "right_inner_knuckle_joint": -1.0,
    "right_inner_finger_knuckle_joint": 1.0,
    "left_inner_finger_knuckle_joint": 1.0,
}

GRIPPER_GRASP_OFFSET = Offset(quat=(0.0, -0.7071068, 0.0, 0.7071068))

GRASPED_HOVER_POSE_RANGE = {
    "x": (-0.005, 0.005),
    "y": (-0.005, 0.005),
    "z": (0.07, 0.08),
    "roll": (0.0, 0.0),
    "pitch": (math.pi / 2 - 0.3, math.pi / 2 + 0.3),
    "yaw": (-math.pi, math.pi),
}

# In-hand jitter when teleporting the held asset into the gripper ({} = perfectly centered).
HELD_ASSET_INHAND_RANGE: dict = {}


def make_reset_positioning(
    rod_air_range: dict | None = None,
    grasp_pose_range: dict | None = None,
    grasp_air_pose_range: dict | None = None,
    grasp_assembled_pose_range: dict | None = None,
    grasped_hover_pose_range: dict | None = None,
    held_asset_inhand_range: dict | None = None,
    assembly_profile: "AssemblyProfileCfg | None" = None,
    assembly_fraction_range: tuple[float, float] | None = None,
    held_grasp_anchor_offset: Offset | None = None,
    held_align_offset: Offset | None = None,
    held_graspable_offset: Offset | None = None,
    hover_anchor_offset: Offset | None = None,
    gripper_grasp_offset: Offset | None = None,
    held_symmetry_id: str = "nist_rod",
    fixed_asset_cfg: SceneEntityCfg | None = None,
    grasped_theta_range: tuple[float, float] | None = None,
) -> EventTerm:
    """Mix in-air, assembled and grasped reset strategies with equal probability.

    Return a fresh event config to avoid shared mutable state. Each strategy closes
    the gripper before collision checks. Geometry and pose overrides support each
    task's grasp frames, approach cones and assembly profile.
    """
    rod_air_range = rod_air_range if rod_air_range is not None else ROD_AIR_RANGE
    grasp_pose_range = grasp_pose_range if grasp_pose_range is not None else GRASP_POSE_RANGE
    grasp_air_pose_range = grasp_air_pose_range if grasp_air_pose_range is not None else grasp_pose_range
    grasp_assembled_pose_range = (
        grasp_assembled_pose_range if grasp_assembled_pose_range is not None else grasp_pose_range
    )
    grasped_hover_pose_range = (
        grasped_hover_pose_range if grasped_hover_pose_range is not None else GRASPED_HOVER_POSE_RANGE
    )
    held_asset_inhand_range = (
        held_asset_inhand_range if held_asset_inhand_range is not None else HELD_ASSET_INHAND_RANGE
    )
    assembly_profile = assembly_profile if assembly_profile is not None else ROD_INSERT_PROFILE
    assembly_fraction_range = (
        assembly_fraction_range if assembly_fraction_range is not None else ROD_ASSEMBLY_FRACTION_RANGE
    )
    held_grasp_anchor_offset = (
        held_grasp_anchor_offset if held_grasp_anchor_offset is not None else ROD_16MM.grasp_offset
    )
    held_align_offset = held_align_offset if held_align_offset is not None else ROD_16MM.assembled_offset
    held_graspable_offset = held_graspable_offset if held_graspable_offset is not None else ROD_16MM.grasp_offset
    hover_anchor_offset = hover_anchor_offset if hover_anchor_offset is not None else NIST_BOARD.assembled_offset
    gripper_grasp_offset = gripper_grasp_offset if gripper_grasp_offset is not None else GRIPPER_GRASP_OFFSET
    fixed_asset_cfg = fixed_asset_cfg if fixed_asset_cfg is not None else SceneEntityCfg("nistboard")
    arm_ik = SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS, body_names=_UR7E_EE_BODY)
    grasp_close = EventTerm(
        func=v2_mdp.grasp_held_asset,
        mode="reset",
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "gripper_coupling": UR7E_GRIPPER_COUPLING,
        },
    )
    # start_grasped may close from the calibrated touch aperture instead (ObjectGeometryCfg.grasp_start_at_touch).
    grasp_close_grasped = grasp_close
    if grasped_theta_range is not None:
        grasp_close_grasped = EventTerm(
            func=v2_mdp.grasp_held_asset,
            mode="reset",
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "gripper_coupling": UR7E_GRIPPER_COUPLING,
                "theta_range": tuple(grasped_theta_range),
            },
        )
    return EventTerm(
        func=v2_mdp.reset_strategy_chooser,
        mode="reset",
        params={
            "strategies": {
                "grasp_asset_in_air": [
                    EventTerm(
                        func=v2_mdp.reset_object_pose_uniform,
                        mode="reset",
                        params={
                            "asset_cfg": SceneEntityCfg("rod"),
                            "support_cfg": SceneEntityCfg("ur5_metal_support"),
                            "pose_range": rod_air_range,
                            "bottom_offset": (0.0, 0.0, 0.0),
                            "symmetry_id": held_symmetry_id,
                        },
                    ),
                    EventTerm(
                        func=v2_mdp.reset_ee_pose_uniform,
                        mode="reset",
                        params={
                            "robot_ik_cfg": arm_ik,
                            "pose_range": grasp_air_pose_range,
                            "anchor_cfg": SceneEntityCfg("rod"),
                            "anchor_offset": held_grasp_anchor_offset,
                            "ik_iterations": 15,
                        },
                    ),
                    grasp_close,
                ],
                # held asset placed along the assembly profile, then IK the gripper onto it
                "start_assembled": [
                    EventTerm(
                        func=v2_mdp.reset_held_asset_on_fixed_asset,
                        mode="reset",
                        params={
                            "assembly_profile": assembly_profile,
                            "held_asset_align_offset": held_align_offset,
                            "assembly_fraction_range": assembly_fraction_range,
                            "fixed_asset_cfg": fixed_asset_cfg,
                            "held_asset_cfg": SceneEntityCfg("rod"),
                            "symmetry_id": held_symmetry_id,
                        },
                    ),
                    EventTerm(
                        func=v2_mdp.reset_ee_pose_uniform,
                        mode="reset",
                        params={
                            "robot_ik_cfg": arm_ik,
                            "pose_range": grasp_assembled_pose_range,
                            "anchor_cfg": SceneEntityCfg("rod"),
                            "anchor_offset": held_grasp_anchor_offset,
                            "ik_iterations": 25,
                        },
                    ),
                    grasp_close,
                ],
                # IK the gripper to hover above the mate point, then teleport the held asset into it
                "start_grasped": [
                    EventTerm(
                        func=v2_mdp.reset_ee_pose_uniform,
                        mode="reset",
                        params={
                            "robot_ik_cfg": arm_ik,
                            "pose_range": grasped_hover_pose_range,
                            "anchor_cfg": fixed_asset_cfg,
                            "anchor_offset": hover_anchor_offset,
                            "ik_iterations": 10,
                        },
                    ),
                    EventTerm(
                        func=v2_mdp.reset_held_asset_in_gripper,
                        mode="reset",
                        params={
                            "holding_body_cfg": SceneEntityCfg("robot", body_names=_UR7E_EE_BODY),
                            "held_asset_cfg": SceneEntityCfg("rod"),
                            "held_asset_graspable_offset": held_graspable_offset,
                            "gripper_grasp_offset": gripper_grasp_offset,
                            "held_asset_inhand_range": held_asset_inhand_range,
                            "symmetry_id": held_symmetry_id,
                        },
                    ),
                    grasp_close_grasped,
                ],
            },
        },
    )
