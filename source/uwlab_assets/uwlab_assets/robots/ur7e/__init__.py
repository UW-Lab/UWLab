# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Calibrated UR7e and its OSC controller."""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg, NewtonArticulationCfg

from uwlab_assets import UWLAB_SGS_ASSETS_DIR
from uwlab_assets.robots.ur7e_robotiq_gripper.ur7e_robotiq_2f85_gripper import (
    ROBOTIQ_2F85_DEFAULT_JOINT_POS,
    UR7E_EFFORT_LIMITS,
)

UR7E_ROBOTIQ_2F85_USD = (
    f"{UWLAB_SGS_ASSETS_DIR}/Robots/UniversalRobots/"
    "Ur7eRobotiq2f85Calibrated/ur7e_robotiq_gripper_d415_mount_safety_calibrated.usd"
)
"""Pinned calibrated UR7e asset with Robotiq gripper and camera mount."""

ROBOTIQ_INNER_LINKAGE_JOINT_NAMES = (
    "left_inner_knuckle_joint",
    "right_inner_knuckle_joint",
    "right_inner_finger_knuckle_joint",
    "left_inner_finger_knuckle_joint",
)


UR7E_DEFAULT_JOINT_POS = {
    "shoulder_pan_joint": 0.0,
    "shoulder_lift_joint": -math.pi / 2.0,
    "elbow_joint": math.pi / 2.0,
    "wrist_1_joint": -math.pi / 2.0,
    "wrist_2_joint": -math.pi / 2.0,
    "wrist_3_joint": -math.pi / 2.0,
    **ROBOTIQ_2F85_DEFAULT_JOINT_POS,
}
"""Default joint positions for the UR7e arm and Robotiq 2F-85 gripper [rad]."""

UR7E_VELOCITY_LIMITS = {
    "shoulder_pan_joint": math.pi / 2.0,
    "shoulder_lift_joint": math.pi / 2.0,
    "elbow_joint": math.pi / 2.0,
    "wrist_1_joint": math.pi,
    "wrist_2_joint": math.pi,
    "wrist_3_joint": math.pi,
}
"""Per-joint velocity limits for the UR7e arm [rad/s]."""

UR7E_ROBOTIQ_2F85_BASE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=UR7E_ROBOTIQ_2F85_USD,
        activate_contact_sensors=True,
        rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(), MujocoRigidBodyCfg(gravcomp=1.0)],
        articulation_props=NewtonArticulationCfg(self_collision_enabled=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 1.0, 0.0),
        joint_pos=UR7E_DEFAULT_JOINT_POS,
    ),
    soft_joint_pos_limit_factor=1.0,
)
"""Base UR7e+Robotiq 2F-85 articulation cfg (USD spawn + init state)."""

UR7E_ROBOTIQ_2F85_CFG = UR7E_ROBOTIQ_2F85_BASE_CFG.copy()
"""UR7e+Robotiq 2F-85 with implicit actuators on the arm (default for RL training)."""
UR7E_ROBOTIQ_2F85_CFG.actuators = {
    "arm": ImplicitActuatorCfg(
        joint_names_expr=["shoulder.*", "elbow.*", "wrist.*"],
        stiffness=0.0,
        damping=0.0,
        joint_effort_limit=UR7E_EFFORT_LIMITS,
        joint_velocity_limit=UR7E_VELOCITY_LIMITS,
    ),
    "gripper": ImplicitActuatorCfg(
        joint_names_expr=["finger_joint"],
        stiffness=17.0,
        damping=5.0,
        joint_effort_limit=60.0,
        armature=0.01,
    ),
}

from .osc_action import RelCartesianOSCAction as RelCartesianOSCAction
from .osc_action_cfg import RelCartesianOSCActionCfg as RelCartesianOSCActionCfg
