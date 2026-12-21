# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.envs.mdp import is_terminated_term, randomize_rigid_body_material
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_newton.sim.schemas import NewtonSDFCollisionCfg

from uwlab_assets import UWLAB_CLOUD_ASSETS_DIR, UWLAB_SGS_ASSETS_DIR
from uwlab_assets.robots.ur7e import UR7E_ROBOTIQ_2F85_CFG
from uwlab_assets.robots.ur7e.osc_action import RelCartesianOSCAction
from uwlab_assets.robots.ur7e_robotiq_gripper import IMPLICIT_UR7E_ROBOTIQ_2F85
from uwlab_assets.robots.ur7e_robotiq_gripper.kinematics import ARM_JOINT_NAMES

from uwlab_tasks.manager_based.manipulation.newton_safety import equality, solver_blowup
from uwlab_tasks.manager_based.manipulation.nist.mdp.events import (
    randomize_arm_from_sysid,
    randomize_rel_cartesian_osc_gains,
)
from uwlab_tasks.manager_based.manipulation.nist.newton_assets import spawn_nist_usd
from uwlab_tasks.manager_based.manipulation.nist.rel_osc_env_cfg import Sim2RealObservationsCfg
from uwlab_tasks.manager_based.manipulation.nist.utils.rod_spawner import spawn_robot_with_mesh_collisions
from uwlab_tasks.manager_based.manipulation.omnireset.config.ur7e_robotiq_2f85.actions import (
    UR7E_ROBOTIQ_2F85_RELATIVE_OSC,
    Ur7eRobotiq2f85RelativeOSCAction,
)
from uwlab_tasks.manager_based.manipulation.physics_cfg import assembly_physics_cfg

from ... import mdp as task_mdp


@configclass
class RlStateSceneCfg(InteractiveSceneCfg):
    """Scene configuration for RL state environment."""

    robot = IMPLICIT_UR7E_ROBOTIQ_2F85.replace(prim_path="{ENV_REGEX_NS}/Robot")

    insertive_object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/InsertiveObject",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Custom/Peg/peg.usd",
            scale=(1, 1, 1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                disable_gravity=False,
                kinematic_enabled=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
    )

    receptive_object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ReceptiveObject",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Custom/PegHole/peg_hole.usd",
            scale=(1, 1, 1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                disable_gravity=False,
                kinematic_enabled=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
    )

    # Environment
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.4, 0.0, -0.881), rot=(0.0, 0.0, -0.707, 0.707)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Mounts/UWPatVention/pat_vention.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
    )

    ur5_metal_support = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/UR5MetalSupport",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0, -0.013), rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Mounts/UWPatVention2/Ur5MetalSupport/ur5plate.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.868)),
        spawn=sim_utils.GroundPlaneCfg(),
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1000.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class BaseEventCfg:
    """Shared material/mass randomization, gripper gains and reset events."""

    robot_wrist_armature = None

    # mode: startup (randomize dynamics)
    robot_material = EventTerm(
        func=task_mdp.randomize_rigid_body_material,  # type: ignore
        mode="startup",
        params={
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.2, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "asset_cfg": SceneEntityCfg("robot"),
            "make_consistent": True,
        },
    )

    insertive_object_material = EventTerm(
        func=task_mdp.randomize_rigid_body_material,  # type: ignore
        mode="startup",
        params={
            "static_friction_range": (1.0, 2.0),
            "dynamic_friction_range": (0.9, 1.9),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "asset_cfg": SceneEntityCfg("insertive_object"),
            "make_consistent": True,
        },
    )

    receptive_object_material = EventTerm(
        func=task_mdp.randomize_rigid_body_material,  # type: ignore
        mode="startup",
        params={
            "static_friction_range": (0.2, 0.6),
            "dynamic_friction_range": (0.15, 0.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "asset_cfg": SceneEntityCfg("receptive_object"),
            "make_consistent": True,
        },
    )

    table_material = EventTerm(
        func=task_mdp.randomize_rigid_body_material,  # type: ignore
        mode="startup",
        params={
            "static_friction_range": (0.3, 0.6),
            "dynamic_friction_range": (0.2, 0.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "asset_cfg": SceneEntityCfg("table"),
            "make_consistent": True,
        },
    )

    randomize_robot_mass = EventTerm(
        func=task_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mass_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    randomize_insertive_object_mass = EventTerm(
        func=task_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("insertive_object"),
            # we assume insertive object is somewhere between 20g and 200g
            "mass_distribution_params": (0.02, 0.2),
            "operation": "abs",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    randomize_receptive_object_mass = EventTerm(
        func=task_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("receptive_object"),
            "mass_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    randomize_table_mass = EventTerm(
        func=task_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("table"),
            "mass_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    randomize_gripper_actuator_parameters = EventTerm(
        func=task_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["finger_joint"]),
            "stiffness_distribution_params": (0.5, 2.0),
            "damping_distribution_params": (0.5, 2.0),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )

    # mode: reset
    reset_everything = EventTerm(func=task_mdp.reset_scene_to_default, mode="reset", params={})


@configclass
class TrainEventCfg(BaseEventCfg):
    """Training events: material/mass randomization + 4-path resets. No sysid or OSC gain randomization."""

    reset_from_reset_states = EventTerm(
        func=task_mdp.MultiResetManager,
        mode="reset",
        params={
            "dataset_dir": f"{UWLAB_SGS_ASSETS_DIR}/Datasets/OmniReset",
            "reset_types": [
                "ObjectAnywhereEEAnywhere",
                "ObjectRestingEEGrasped",
                "ObjectAnywhereEEGrasped",
                "ObjectPartiallyAssembledEEGrasped",
            ],
            "probs": [0.25, 0.25, 0.25, 0.25],
            "success": "env.reward_manager.get_term_cfg('progress_context').func.success",
        },
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    task_command = task_mdp.TaskCommandCfg(
        asset_cfg=SceneEntityCfg("robot", body_names="body"),
        resampling_time_range=(1e6, 1e6),
        insertive_asset_cfg=SceneEntityCfg("insertive_object"),
        receptive_asset_cfg=SceneEntityCfg("receptive_object"),
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        prev_actions = ObsTerm(func=task_mdp.last_action)

        joint_pos = ObsTerm(func=task_mdp.joint_pos)

        end_effector_pose = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "root_asset_cfg": SceneEntityCfg("robot"),
                "rotation_repr": "axis_angle",
            },
        )

        insertive_asset_pose = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("insertive_object"),
                "root_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "rotation_repr": "axis_angle",
            },
        )

        receptive_asset_pose = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("receptive_object"),
                "root_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "rotation_repr": "axis_angle",
            },
        )

        insertive_asset_in_receptive_asset_frame: ObsTerm = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("insertive_object"),
                "root_asset_cfg": SceneEntityCfg("receptive_object"),
                "rotation_repr": "axis_angle",
            },
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class CriticCfg(ObsGroup):
        """Critic observations for policy group."""

        prev_actions = ObsTerm(func=task_mdp.last_action)

        joint_pos = ObsTerm(func=task_mdp.joint_pos)

        end_effector_pose = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "root_asset_cfg": SceneEntityCfg("robot"),
                "rotation_repr": "axis_angle",
            },
        )

        insertive_asset_pose = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("insertive_object"),
                "root_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "rotation_repr": "axis_angle",
            },
        )

        receptive_asset_pose = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("receptive_object"),
                "root_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "rotation_repr": "axis_angle",
            },
        )

        insertive_asset_in_receptive_asset_frame: ObsTerm = ObsTerm(
            func=task_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("insertive_object"),
                "root_asset_cfg": SceneEntityCfg("receptive_object"),
                "rotation_repr": "axis_angle",
            },
        )

        # privileged observations
        time_left = ObsTerm(func=task_mdp.time_left)

        joint_vel = ObsTerm(func=task_mdp.joint_vel)

        end_effector_vel_lin_ang_b = ObsTerm(
            func=task_mdp.asset_link_velocity_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "root_asset_cfg": SceneEntityCfg("robot"),
            },
        )

        robot_material_properties = ObsTerm(
            func=task_mdp.get_material_properties, params={"asset_cfg": SceneEntityCfg("robot")}
        )

        insertive_object_material_properties = ObsTerm(
            func=task_mdp.get_material_properties, params={"asset_cfg": SceneEntityCfg("insertive_object")}
        )

        receptive_object_material_properties = ObsTerm(
            func=task_mdp.get_material_properties, params={"asset_cfg": SceneEntityCfg("receptive_object")}
        )

        table_material_properties = ObsTerm(
            func=task_mdp.get_material_properties, params={"asset_cfg": SceneEntityCfg("table")}
        )

        robot_mass = ObsTerm(func=task_mdp.get_mass, params={"asset_cfg": SceneEntityCfg("robot")})

        insertive_object_mass = ObsTerm(
            func=task_mdp.get_mass, params={"asset_cfg": SceneEntityCfg("insertive_object")}
        )

        receptive_object_mass = ObsTerm(
            func=task_mdp.get_mass, params={"asset_cfg": SceneEntityCfg("receptive_object")}
        )

        table_mass = ObsTerm(func=task_mdp.get_mass, params={"asset_cfg": SceneEntityCfg("table")})

        robot_joint_friction = ObsTerm(func=task_mdp.get_joint_friction, params={"asset_cfg": SceneEntityCfg("robot")})

        robot_joint_armature = ObsTerm(func=task_mdp.get_joint_armature, params={"asset_cfg": SceneEntityCfg("robot")})

        robot_joint_stiffness = ObsTerm(
            func=task_mdp.get_joint_stiffness, params={"asset_cfg": SceneEntityCfg("robot")}
        )

        robot_joint_damping = ObsTerm(func=task_mdp.get_joint_damping, params={"asset_cfg": SceneEntityCfg("robot")})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg | None = None


@configclass
class RewardsCfg:

    # safety rewards

    action_magnitude = RewTerm(func=task_mdp.action_l2_clamped, weight=-1e-4)

    action_rate = RewTerm(func=task_mdp.action_rate_l2_clamped, weight=-1e-3)

    joint_vel = RewTerm(
        func=task_mdp.joint_vel_l2_clamped,
        weight=-1e-2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES)},
    )

    abnormal_robot = RewTerm(func=task_mdp.abnormal_robot_state, weight=-100.0)

    # task rewards

    progress_context = RewTerm(
        func=task_mdp.ProgressContext,  # type: ignore
        weight=0.1,
        params={
            "insertive_asset_cfg": SceneEntityCfg("insertive_object"),
            "receptive_asset_cfg": SceneEntityCfg("receptive_object"),
        },
    )

    ee_asset_distance = RewTerm(
        func=task_mdp.ee_asset_distance_tanh,
        weight=0.1,
        params={
            "root_asset_cfg": SceneEntityCfg("robot", body_names="robotiq_base_link"),
            "target_asset_cfg": SceneEntityCfg("insertive_object"),
            "root_asset_offset_metadata_key": "gripper_offset",
            "std": 1.0,
        },
    )

    dense_success_reward = RewTerm(func=task_mdp.dense_success_reward, weight=0.1, params={"std": 1.0})

    success_reward = RewTerm(func=task_mdp.success_reward, weight=1.0)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=task_mdp.time_out, time_out=True)

    abnormal_robot = DoneTerm(func=task_mdp.abnormal_robot_state)


def make_insertive_object(usd_path: str):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/InsertiveObject",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            scale=(1, 1, 1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                disable_gravity=False,
                kinematic_enabled=False,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.001),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
    )


def make_receptive_object(usd_path: str):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/ReceptiveObject",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            scale=(1, 1, 1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                disable_gravity=False,
                kinematic_enabled=True,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
    )


def make_newton_insertive_object(usd_path: str, sdf: bool = True) -> RigidObjectCfg:
    """Newton training object with the default insertive-object mass.

    With ``sdf`` every collision mesh collides as a Newton SDF; otherwise the USD's authored
    approximation is kept (convex hulls for the box-shaped cube, rectangle and wall).
    """
    cfg = make_insertive_object(usd_path)
    cfg.spawn.func = spawn_nist_usd
    cfg.spawn.mesh_collision_props = [NewtonSDFCollisionCfg(sdf_max_resolution=256)] if sdf else []
    return cfg


def make_newton_receptive_object(usd_path: str, sdf: bool = True) -> RigidObjectCfg:
    cfg = make_receptive_object(usd_path)
    cfg.spawn.func = spawn_nist_usd
    cfg.spawn.mesh_collision_props = [NewtonSDFCollisionCfg(sdf_max_resolution=256)] if sdf else []
    return cfg


# The reset banks store joint arrays without names: keep the robot's joint order.
OMNIRESET_TRAIN_ROBOT = UR7E_ROBOTIQ_2F85_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=IMPLICIT_UR7E_ROBOTIQ_2F85.init_state.copy(),
    joint_ordering=[
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
        "finger_joint",
        "right_outer_knuckle_joint",
        "right_inner_knuckle_joint",
        "left_inner_knuckle_joint",
        "right_inner_finger_knuckle_joint",
        "left_inner_finger_knuckle_joint",
    ],
)
OMNIRESET_TRAIN_ROBOT.spawn.func = spawn_robot_with_mesh_collisions


@configclass
class AssemblyTrainSceneCfg(RlStateSceneCfg):
    robot = OMNIRESET_TRAIN_ROBOT
    insertive_object = make_newton_insertive_object(f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Custom/Peg/peg.usd")
    # Decimated collision mesh; the bore is kept exact.
    receptive_object = make_newton_receptive_object(
        f"{UWLAB_SGS_ASSETS_DIR}/Props/Custom/PegHole/peg_hole_collision.usd"
    )


@configclass
class LegTrainSceneCfg(AssemblyTrainSceneCfg):
    # Decimated threaded collision meshes; the reset banks were collected with them.
    insertive_object = make_newton_insertive_object(
        f"{UWLAB_SGS_ASSETS_DIR}/Props/FurnitureBench/SquareLeg/square_leg_collision.usd"
    )
    receptive_object = make_newton_receptive_object(
        f"{UWLAB_SGS_ASSETS_DIR}/Props/FurnitureBench/SquareTableTop/square_table_top_collision.usd"
    )


@configclass
class DrawerTrainSceneCfg(AssemblyTrainSceneCfg):
    # Decimated collision meshes; the slot clearance is preserved.
    insertive_object = make_newton_insertive_object(
        f"{UWLAB_SGS_ASSETS_DIR}/Props/FurnitureBench/DrawerBottom/drawer_bottom_collision.usd"
    )
    receptive_object = make_newton_receptive_object(
        f"{UWLAB_SGS_ASSETS_DIR}/Props/FurnitureBench/DrawerBox/drawer_box_collision.usd"
    )


@configclass
class CubeTrainSceneCfg(AssemblyTrainSceneCfg):
    # Box colliders keep their authored convex-hull approximation instead of an SDF.
    insertive_object = make_newton_insertive_object(
        f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Custom/InsertiveCube/insertive_cube.usd", sdf=False
    )
    receptive_object = make_newton_receptive_object(
        f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Custom/ReceptiveCube/receptive_cube.usd", sdf=False
    )


@configclass
class CupcakeTrainSceneCfg(AssemblyTrainSceneCfg):
    insertive_object = make_newton_insertive_object(f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Custom/CupCake/cupcake.usd")
    receptive_object = make_newton_receptive_object(f"{UWLAB_CLOUD_ASSETS_DIR}/Props/Custom/Plate/plate.usd")


@configclass
class RectangleTrainSceneCfg(AssemblyTrainSceneCfg):
    # Box colliders authored as convex hulls instead of SDFs.
    insertive_object = make_newton_insertive_object(
        f"{UWLAB_SGS_ASSETS_DIR}/Props/Custom/Rectangle/rectangle_collision.usd", sdf=False
    )
    receptive_object = make_newton_receptive_object(
        f"{UWLAB_SGS_ASSETS_DIR}/Props/Custom/Wall/wall_collision.usd", sdf=False
    )


# Object pairs of the reset-collection tasks: env.scene.insertive_object=<name> env.scene.receptive_object=<name>.
OBJECT_PAIR_SCENES = {
    ("peg", "peghole"): AssemblyTrainSceneCfg,
    ("fbleg", "fbtabletop"): LegTrainSceneCfg,
    ("fbdrawerbottom", "fbdrawerbox"): DrawerTrainSceneCfg,
    ("cube", "cube"): CubeTrainSceneCfg,
    ("cupcake", "plate"): CupcakeTrainSceneCfg,
    ("rectangle", "wall"): RectangleTrainSceneCfg,
}
variants = {
    "scene.insertive_object": {
        insertive: scene(num_envs=1, env_spacing=1.5).insertive_object
        for (insertive, _), scene in OBJECT_PAIR_SCENES.items()
    },
    "scene.receptive_object": {
        receptive: scene(num_envs=1, env_spacing=1.5).receptive_object
        for (_, receptive), scene in OBJECT_PAIR_SCENES.items()
    },
}


@configclass
class AssemblyTrainActionsCfg(Ur7eRobotiq2f85RelativeOSCAction):
    arm = UR7E_ROBOTIQ_2F85_RELATIVE_OSC.replace(class_type=RelCartesianOSCAction)


@configclass
class NewtonRobotEventsCfg:
    """Gripper linkage constraints, calibrated arm joint dynamics and pad friction."""

    newton_equalities = EventTerm(func=equality, mode="startup")
    randomize_arm_sysid = EventTerm(
        func=randomize_arm_from_sysid,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "joint_names": ARM_JOINT_NAMES,
            "actuator_name": "arm",
            "scale_range": (0.8, 1.2),
        },
    )
    omni_nominal_pad_friction = EventTerm(
        func=randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_inner_finger", "right_inner_finger"]),
            "static_friction_range": (2.0, 2.0),
            "dynamic_friction_range": (2.0, 2.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )


@configclass
class AssemblyTrainEventsCfg(NewtonRobotEventsCfg, TrainEventCfg):
    randomize_osc_gains = EventTerm(
        func=randomize_rel_cartesian_osc_gains,
        mode="reset",
        params={"action_name": "arm", "scale_range": (0.8, 1.2)},
    )


@configclass
class AssemblyTrainRewardsCfg(RewardsCfg):
    solver_blowup = RewTerm(func=is_terminated_term, weight=-100.0, params={"term_keys": ["solver_blowup"]})


@configclass
class AssemblyTrainTerminationsCfg(TerminationsCfg):
    solver_blowup = DoneTerm(func=solver_blowup)


@configclass
class AssemblyTrainObservationsCfg(Sim2RealObservationsCfg):
    """NIST point-cloud actor contract: 25 proprio values and 384 gripper-frame scene points (1152)."""

    def __post_init__(self) -> None:
        self.proprio.joint_pos.clip = (-6.3, 6.3)
        self.proprio.end_effector_pose.clip = (-4.0, 4.0)
        self.pointcloud.scene_pc.params["rod_cfg"] = SceneEntityCfg("insertive_object")
        self.pointcloud.scene_pc.params["board_cfg"] = SceneEntityCfg("receptive_object")
        self.pointcloud.scene_pc.clip = (-4.0, 4.0)


@configclass
class Ur7eRobotiq2f85RlStateCfg(ManagerBasedRLEnvCfg):
    scene: RlStateSceneCfg = RlStateSceneCfg(num_envs=32, env_spacing=1.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: Ur7eRobotiq2f85RelativeOSCAction = Ur7eRobotiq2f85RelativeOSCAction()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: BaseEventCfg = MISSING
    commands: CommandsCfg = CommandsCfg()
    viewer: ViewerCfg = ViewerCfg(eye=(2.0, 0.0, 0.75), origin_type="world", env_index=0, asset_name="robot")
    variants = variants

    def __post_init__(self):
        self.decimation = 10
        self.episode_length_s = 16.0
        # simulation settings
        self.sim.dt = 1 / 100.0
        self.sim.render_interval = self.decimation

        self.sim.physics = assembly_physics_cfg()

        self.sim.use_newton_actuators = False

        # Render settings
        task_mdp.configure_isaac_rtx(
            self,
            enable_dlssg=True,
            enable_ambient_occlusion=True,
            enable_reflections=True,
            enable_dl_denoiser=True,
        )


# Point-cloud policy training configuration (no curriculum, implicit actuator).
@configclass
class Ur7eRobotiq2f85RelCartesianOSCTrainCfg(Ur7eRobotiq2f85RlStateCfg):
    """OmniReset training on Newton/MJWarp with the simulation-speed settings (see ``newton_speed``).

    100 Hz control with two solver substeps and one collision refresh per tick.
    """

    scene: AssemblyTrainSceneCfg = AssemblyTrainSceneCfg(num_envs=32, env_spacing=1.5)
    observations: AssemblyTrainObservationsCfg = AssemblyTrainObservationsCfg()
    actions: AssemblyTrainActionsCfg = AssemblyTrainActionsCfg()
    rewards: AssemblyTrainRewardsCfg = AssemblyTrainRewardsCfg()
    terminations: AssemblyTrainTerminationsCfg = AssemblyTrainTerminationsCfg()
    events: AssemblyTrainEventsCfg = AssemblyTrainEventsCfg()
    variants = {}
    physics_evidence_dir: str | None = None
    physics_collision_asset_names: tuple[str, ...] = ("robot", "insertive_object", "receptive_object", "table")
    physics_failure_reward_rate: float = -100.0
    physics_rigid_contact_max_per_env: int = 128
    physics_max_triangle_pairs_per_env: int = 16384
    physics_njmax: int = 512
    physics_nconmax: int = 128
    physics_static_pair_filter: bool = True
    physics_table_plane_z: float | None = -0.013
    # Float32 matmuls, like the NIST tasks: TF32 shifts positions by tenths of a millimetre and changes which points
    # the point-cloud observation samples. AssemblyNewtonEnv applies this process-wide.
    physics_allow_tf32: bool | None = False

    def __post_init__(self):
        super().__post_init__()
        physics = self.sim.physics
        physics.num_substeps = 2
        physics.solver_cfg.impratio = 10.0
        physics.solver_cfg.njmax = self.physics_njmax
        physics.solver_cfg.nconmax = self.physics_nconmax
        physics.default_shape_cfg.gap = 0.002
        self.events.render_settings = None


@configclass
class OmniResetPegTrainCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    pass


@configclass
class OmniResetLegTrainCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    scene: LegTrainSceneCfg = LegTrainSceneCfg(num_envs=32, env_spacing=1.5)
    physics_rigid_contact_max_per_env: int = 384
    physics_njmax: int = 1024
    physics_nconmax: int = 384


@configclass
class OmniResetDrawerTrainCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    scene: DrawerTrainSceneCfg = DrawerTrainSceneCfg(num_envs=32, env_spacing=1.5)
    physics_rigid_contact_max_per_env: int = 256
    physics_njmax: int = 768
    physics_nconmax: int = 256


@configclass
class OmniResetCubeTrainCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    scene: CubeTrainSceneCfg = CubeTrainSceneCfg(num_envs=32, env_spacing=1.5)


@configclass
class OmniResetCupcakeTrainCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    scene: CupcakeTrainSceneCfg = CupcakeTrainSceneCfg(num_envs=32, env_spacing=1.5)


@configclass
class OmniResetRectangleTrainCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
    scene: RectangleTrainSceneCfg = RectangleTrainSceneCfg(num_envs=32, env_spacing=1.5)
