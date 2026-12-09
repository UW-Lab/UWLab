# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset-state collection: scripted proposals for each reset type, accepted after settling in the training scene."""

from __future__ import annotations

import math
from dataclasses import MISSING

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from uwlab_tasks.manager_based.manipulation.newton_safety import solver_blowup
from uwlab_tasks.manager_based.manipulation.nist.env_cfg import UR7E_GRIPPER_COUPLING
from uwlab_tasks.manager_based.manipulation.nist.utils.self_collision import RobotSelfCollisionCfg

from ... import mdp as task_mdp
from .rl_state_cfg import NewtonRobotEventsCfg, Ur7eRobotiq2f85RelCartesianOSCTrainCfg, variants

_PUSH_ORIENTATION = {"pitch": (math.pi / 6, 5 * math.pi / 6), "yaw": (-0.2, 0.2)}

SCRIPTED_RESETS = {
    "omni_peg": task_mdp.ScriptedResetCfg(
        grasp_point=(0.0, 0.0, 0.016),
        gripper_angle=0.51,
        assembled_pose=(0.0, 0.0, 0.014837, 0.0, 0.0, 0.0, 1.0),
        withdrawal=(0.0, 0.0, 0.035),
    ),
    "omni_leg": task_mdp.ScriptedResetCfg(
        grasp_point=(0.0, 0.0, 0.008),
        grasp_pose_range={"pitch": (math.pi / 6, 5 * math.pi / 6), "yaw": (-0.15, 0.15)},
        gripper_angle=0.509,
        assembled_pose=(0.05625, 0.05625, 0.047723, 0.0, 0.0, 0.7071068, 0.7071068),
        withdrawal=(0.0, 0.0, 0.018),
        thread_lead=0.009375,
    ),
    "omni_drawer": task_mdp.ScriptedResetCfg(
        grasp_point=(0.0, 0.0457, 0.012),
        gripper_angle=0.583,
        assembled_pose=(0.0, 0.017437, -0.037283, 0.0, 0.0, 0.0, 1.0),
        withdrawal=(0.0, 0.09, 0.0),
        push_pose_range={"x": (-0.015, 0.015), "y": (-0.015, 0.065), "z": (-0.01, 0.01), **_PUSH_ORIENTATION},
    ),
    "omni_cube": task_mdp.ScriptedResetCfg(
        grasp_point=(0.0, 0.0, 0.01),
        gripper_angle=0.421,
        assembled_pose=(0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 1.0),
        withdrawal=(0.0, 0.0, 0.035),
    ),
    "omni_cupcake": task_mdp.ScriptedResetCfg(
        grasp_point=(0.036418, 0.005237, 0.028517),
        grasp_pose_range={"roll": (-3.066151, -3.066151), "pitch": (1.089548, 1.089548), "yaw": (-2.909518, -2.909518)},
        gripper_angle=0.242789,
        assembled_pose=(0.0, 0.0, 0.006, 0.0, 0.0, 0.0, 1.0),
        withdrawal=(0.0, 0.0, 0.04),
    ),
    "omni_rectangle": task_mdp.ScriptedResetCfg(
        grasp_point=(0.0, 0.0, 0.025),
        gripper_angle=0.599,
        assembled_pose=(0.0, -0.015, -0.06, 0.0, 0.0, 0.0, 1.0),
        withdrawal=(0.0, -0.025, 0.0),
        push_pose_range={"x": (-0.015, 0.015), "y": (-0.065, 0.015), "z": (-0.01, 0.01), **_PUSH_ORIENTATION},
    ),
}
"""Grasp and withdrawal proposals, keyed like the assembly symmetries."""

_ARM_IK = {"joint_names": ["shoulder.*", "elbow.*", "wrist.*"]}


def _object_pose_event(pose_range: dict[str, tuple[float, float]]) -> EventTerm:
    return EventTerm(
        func=task_mdp.reset_root_states_uniform,
        mode="reset",
        params={
            "pose_range": pose_range,
            "velocity_range": {},
            "asset_cfgs": {"insertive_object": SceneEntityCfg("insertive_object")},
            "offset_asset_cfg": SceneEntityCfg("ur5_metal_support"),
            "use_bottom_offset": True,
        },
    )


def _grasp_event(push: bool = False) -> EventTerm:
    return EventTerm(
        func=task_mdp.reset_end_effector_to_grasp_point,
        mode="reset",
        params={
            "object_cfg": SceneEntityCfg("insertive_object"),
            "robot_ik_cfg": SceneEntityCfg("robot", body_names="robotiq_fingertip_centered", **_ARM_IK),
            "gripper_coupling": UR7E_GRIPPER_COUPLING,
            "scripted_resets": SCRIPTED_RESETS,
            "push": push,
        },
    )


_ANYWHERE = {"roll": (-math.pi, math.pi), "pitch": (-math.pi, math.pi), "yaw": (-math.pi, math.pi)}


def _low_friction_event(asset_name: str) -> EventTerm:
    return EventTerm(
        func=task_mdp.randomize_rigid_body_material,  # type: ignore
        mode="startup",
        params={
            "static_friction_range": (0.3, 0.3),
            "dynamic_friction_range": (0.2, 0.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
            "asset_cfg": SceneEntityCfg(asset_name),
            "make_consistent": True,
        },
    )


@configclass
class ResetStatesMaterialEventCfg:
    """Low friction, so that recorded grasps also hold at the low end of the training range."""

    robot_material = _low_friction_event("robot")

    insertive_object_material = _low_friction_event("insertive_object")

    receptive_object_material = _low_friction_event("receptive_object")


@configclass
class ResetStatesBaseEventCfg(NewtonRobotEventsCfg, ResetStatesMaterialEventCfg):
    """Robot and receptive object poses shared by every reset type."""

    reset_everything = EventTerm(func=task_mdp.reset_scene_to_default, mode="reset", params={})

    reset_robot_pose = EventTerm(
        func=task_mdp.reset_root_states_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.01, 0.01), "y": (-0.059, -0.019), "z": (-0.01, 0.01)},
            "velocity_range": {},
            "asset_cfgs": {"robot": SceneEntityCfg("robot"), "ur5_metal_support": SceneEntityCfg("ur5_metal_support")},
        },
    )

    reset_receptive_object_pose = EventTerm(
        func=task_mdp.reset_root_states_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.3, 0.55), "y": (-0.1, 0.3), "yaw": (-math.pi / 12, math.pi / 12)},
            "velocity_range": {},
            "asset_cfgs": {"receptive_object": SceneEntityCfg("receptive_object")},
            "offset_asset_cfg": SceneEntityCfg("ur5_metal_support"),
            "use_bottom_offset": True,
        },
    )


@configclass
class ObjectAnywhereEEAnywhereEventCfg(ResetStatesBaseEventCfg):
    reset_insertive_object_pose = _object_pose_event({"x": (0.3, 0.55), "y": (-0.1, 0.5), "z": (0.0, 0.3), **_ANYWHERE})

    reset_end_effector_pose = EventTerm(
        func=task_mdp.reset_end_effector_round_fixed_asset,
        mode="reset",
        params={
            "fixed_asset_cfg": SceneEntityCfg("robot"),
            "fixed_asset_offset": None,
            "pose_range_b": {
                "x": (0.3, 0.7),
                "y": (-0.4, 0.4),
                "z": (0.0, 0.5),
                "pitch": (math.pi / 4, 3 * math.pi / 4),
                "yaw": (math.pi / 2, 3 * math.pi / 2),
            },
            "robot_ik_cfg": SceneEntityCfg("robot", body_names="robotiq_base_link", **_ARM_IK),
        },
    )


@configclass
class ObjectRestingEEGraspedEventCfg(ResetStatesBaseEventCfg):
    reset_insertive_object_pose = _object_pose_event({"x": (0.3, 0.55), "y": (-0.1, 0.3), "yaw": (-math.pi, math.pi)})

    reset_end_effector_pose = _grasp_event()


@configclass
class ObjectAnywhereEEGraspedEventCfg(ResetStatesBaseEventCfg):
    reset_insertive_object_pose = _object_pose_event({"x": (0.3, 0.55), "y": (-0.1, 0.3), "z": (0.0, 0.3), **_ANYWHERE})

    reset_end_effector_pose = _grasp_event()


@configclass
class ObjectPartiallyAssembledEEGraspedEventCfg(ResetStatesBaseEventCfg):
    reset_insertive_object_pose = EventTerm(
        func=task_mdp.reset_insertive_object_partially_assembled,
        mode="reset",
        params={
            "insertive_object_cfg": SceneEntityCfg("insertive_object"),
            "receptive_object_cfg": SceneEntityCfg("receptive_object"),
            "scripted_resets": SCRIPTED_RESETS,
        },
    )

    reset_end_effector_pose = _grasp_event(push=True)


@configclass
class ResetStatesTerminationCfg:
    """A reset proposal is recorded when it is still valid at the end of its episode."""

    time_out = DoneTerm(func=task_mdp.time_out, time_out=True)

    abnormal_robot = DoneTerm(func=task_mdp.abnormal_robot_state)

    solver_blowup = DoneTerm(func=solver_blowup)

    success = DoneTerm(
        func=task_mdp.check_reset_state_success,
        params={
            "object_cfgs": [SceneEntityCfg("insertive_object"), SceneEntityCfg("receptive_object")],
            "robot_cfg": SceneEntityCfg("robot"),
            "ee_body_name": "robotiq_base_link",
            "collision_analyzer_cfgs": [
                RobotSelfCollisionCfg(),
                task_mdp.CollisionAnalyzerCfg(
                    num_points=1024,
                    max_dist=0.5,
                    # Closed pads settle up to 2 mm into box-shaped objects.
                    min_dist=-0.003,
                    asset_cfg=SceneEntityCfg("robot"),
                    obstacle_cfgs=[SceneEntityCfg("insertive_object")],
                ),
                task_mdp.CollisionAnalyzerCfg(
                    num_points=1024,
                    max_dist=0.5,
                    min_dist=0.0,
                    asset_cfg=SceneEntityCfg("robot"),
                    obstacle_cfgs=[SceneEntityCfg("receptive_object")],
                ),
                task_mdp.CollisionAnalyzerCfg(
                    num_points=1024,
                    max_dist=0.5,
                    min_dist=-0.001,
                    asset_cfg=SceneEntityCfg("insertive_object"),
                    obstacle_cfgs=[SceneEntityCfg("receptive_object")],
                ),
            ],
            "max_robot_pos_deviation": 0.1,
            "max_object_pos_deviation": MISSING,
            "pos_z_threshold": -0.02,
            "consecutive_stability_steps": 5,
        },
        time_out=True,
    )


@configclass
class ResetStatesObservationsCfg:
    pass


@configclass
class ResetStatesRewardsCfg:
    pass


@configclass
class UR7eRobotiq2f85ResetStatesCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    """The training scene and physics with reset proposals in place of the task."""

    events: ResetStatesBaseEventCfg = MISSING
    terminations: ResetStatesTerminationCfg = ResetStatesTerminationCfg()
    observations: ResetStatesObservationsCfg = ResetStatesObservationsCfg()
    rewards: ResetStatesRewardsCfg = ResetStatesRewardsCfg()
    variants = variants
    # Contact capacity of the largest object pair.
    physics_rigid_contact_max_per_env: int = 384
    physics_njmax: int = 1024
    physics_nconmax: int = 384

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 2.0
        self.scene.replicate_physics = True


@configclass
class ObjectAnywhereEEAnywhereResetStatesCfg(UR7eRobotiq2f85ResetStatesCfg):
    events: ObjectAnywhereEEAnywhereEventCfg = ObjectAnywhereEEAnywhereEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.success.params["max_object_pos_deviation"] = math.inf


@configclass
class ObjectRestingEEGraspedResetStatesCfg(UR7eRobotiq2f85ResetStatesCfg):
    events: ObjectRestingEEGraspedEventCfg = ObjectRestingEEGraspedEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.success.params["max_object_pos_deviation"] = 0.01


@configclass
class ObjectAnywhereEEGraspedResetStatesCfg(UR7eRobotiq2f85ResetStatesCfg):
    events: ObjectAnywhereEEGraspedEventCfg = ObjectAnywhereEEGraspedEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.success.params["max_object_pos_deviation"] = 0.05


@configclass
class ObjectPartiallyAssembledEEGraspedResetStatesCfg(UR7eRobotiq2f85ResetStatesCfg):
    events: ObjectPartiallyAssembledEEGraspedEventCfg = ObjectPartiallyAssembledEEGraspedEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.terminations.success.params["max_object_pos_deviation"] = 0.025
        # Half of the recorded states are assembled, half are not.
        self.terminations.success.params["insertive_asset_cfg"] = SceneEntityCfg("insertive_object")
        self.terminations.success.params["receptive_asset_cfg"] = SceneEntityCfg("receptive_object")
        self.terminations.success.params["assembly_success_prob"] = 0.5
        self.terminations.success.params["assembly_threshold_scale"] = 1.5
