# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST assembly environments with relative Cartesian OSC."""

import isaaclab.envs.mdp as base_mdp
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.envs.mdp.actions import BinaryJointPositionActionCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from uwlab_assets.robots.ur7e import RelCartesianOSCActionCfg

from uwlab_tasks.manager_based.manipulation.newton_safety import equality, solver_blowup
from uwlab_tasks.manager_based.manipulation.physics_cfg import assembly_physics_cfg

from . import mdp as v2_mdp
from .assembly_keypoints import NIST_BOARD
from .env_cfg import _UR7E_ARM_JOINTS, NIST_BOARD_ANYWHERE_RANGE, NIST_BOARD_SIM2REAL_RANGE, make_reset_positioning
from .scene_cfg import NISTOSCSceneCfg, NISTSim2RealSceneCfg
from .utils.collision_analyzer_cfg import CollisionAnalyzerCfg
from .utils.self_collision import RobotSelfCollisionCfg


@configclass
class ActionsCfg:
    """Relative Cartesian OSC and binary gripper actions."""

    arm = RelCartesianOSCActionCfg(
        asset_name="robot",
        joint_names=_UR7E_ARM_JOINTS,
        body_name="wrist_3_link",
        scale_xyz_axisangle=(0.02, 0.02, 0.02, 0.02, 0.02, 0.2),
        motion_stiffness=(200.0, 200.0, 200.0, 3.0, 3.0, 3.0),
        motion_damping_ratio=(3.0, 3.0, 3.0, 1.0, 1.0, 1.0),
        torque_limit=(150.0, 150.0, 150.0, 28.0, 28.0, 28.0),
    )
    gripper = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": 0.785398},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Frame-relative poses use axis-angle rotations.
        prev_actions = ObsTerm(func=base_mdp.last_action)
        joint_pos = ObsTerm(func=base_mdp.joint_pos)
        end_effector_pose = ObsTerm(
            func=v2_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "root_asset_cfg": SceneEntityCfg("robot"),
                "rotation_repr": "axis_angle",
            },
        )
        rod_pose = ObsTerm(
            func=v2_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("rod"),
                "root_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "rotation_repr": "axis_angle",
            },
        )
        board_pose = ObsTerm(
            func=v2_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("nistboard"),
                "root_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "rotation_repr": "axis_angle",
            },
        )
        rod_in_board = ObsTerm(
            func=v2_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("rod"),
                "root_asset_cfg": SceneEntityCfg("nistboard"),
                "rotation_repr": "axis_angle",
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        time_left = ObsTerm(func=v2_mdp.time_left)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    action_magnitude = RewTerm(func=v2_mdp.action_l2_clamped, weight=-1e-5)
    action_rate = RewTerm(func=v2_mdp.action_rate_l2_clamped, weight=-1e-4)
    joint_vel = RewTerm(
        func=v2_mdp.joint_vel_l2_clamped,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=_UR7E_ARM_JOINTS)},
    )
    success_reward = RewTerm(func=v2_mdp.success_reward, weight=100.0)
    fail = RewTerm(
        func=v2_mdp.is_terminated_term,
        weight=-1.0,
        params={"term_keys": ["abnormal", "rod_oob", "solver_blowup"]},
    )


@configclass
class TerminationsCfg:
    solver_blowup = DoneTerm(func=solver_blowup)
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    progress_context = DoneTerm(
        func=v2_mdp.progress_context,
        params={"orient_thresh": 0.025, "xy_thresh": 0.0025, "z_thresh": 0.001},
    )
    success = DoneTerm(func=v2_mdp.assembled_success)
    rod_oob = DoneTerm(
        func=v2_mdp.rod_out_of_bound,
        params={"bounds": {"x": (0.0, 1.0), "y": (-0.675, 0.675), "z": (-0.1, 1.0)}},
    )
    abnormal = DoneTerm(func=v2_mdp.abnormal_robot, params={"vel_limit_scale": 2.0})


def _reset_positioning_term(
    chooser_kwargs: dict | None = None,
    fixed_asset_name: str = "nistboard",
    extra_obstacle_names: tuple[str, ...] = (),
    reset_assets: tuple[str, ...] = ("robot", "rod", "nistboard"),
    readback_asset_pair: tuple[str, str] | None = None,
    readback_min_separation: float = 0.0,
) -> EventTerm:
    """Build a collision-checked reset bank from three grasp strategies."""
    range_kwargs: dict = dict(chooser_kwargs or {})
    fixed_obstacles = [
        SceneEntityCfg(fixed_asset_name),
        *(SceneEntityCfg(name) for name in extra_obstacle_names),
        SceneEntityCfg("table"),
    ]
    return EventTerm(
        func=v2_mdp.reset_accumulator,
        mode="reset",
        params={
            "reset_term": make_reset_positioning(**range_kwargs),
            "reset_assets": list(reset_assets),
            "acceptance_conditions": {
                "robot_self_collision_free": RobotSelfCollisionCfg(),
                "object_collision_free": CollisionAnalyzerCfg(
                    num_points=256,
                    max_dist=0.5,
                    min_dist=-0.0005,
                    asset_cfg=SceneEntityCfg("rod"),
                    obstacle_cfgs=[SceneEntityCfg("robot"), *fixed_obstacles],
                ),
                "robot_collision_free": CollisionAnalyzerCfg(
                    num_points=1024,
                    max_dist=0.5,
                    min_dist=-0.0005,
                    asset_cfg=SceneEntityCfg("robot"),
                    obstacle_cfgs=[SceneEntityCfg("rod"), *fixed_obstacles],
                ),
            },
            "buffer_size": 32768,
            "balanced": True,
            "sgs": True,
            "sgs_eps": 1e-4,
            "precollect_load_path": "",
            "precollect_save_path": "",
            "readback_asset_pair": readback_asset_pair,
            "readback_min_separation": readback_min_separation,
        },
    )


@configclass
class EventsCfg:
    gripper_equalities = EventTerm(func=equality, mode="startup")
    reset_arm_home = EventTerm(
        func=base_mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    reset_board = EventTerm(
        func=v2_mdp.reset_object_pose_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("nistboard"),
            "support_cfg": SceneEntityCfg("ur5_metal_support"),
            "pose_range": NIST_BOARD_ANYWHERE_RANGE,
            "bottom_offset": NIST_BOARD.bottom_offset.pos,
        },
    )
    reset_positioning = _reset_positioning_term()
    # Gravity applied at reset; the curriculum updates this param 0 -> -9.81.
    variable_gravity = EventTerm(
        func=base_mdp.randomize_physics_scene_gravity,
        mode="reset",
        params={"gravity_distribution_params": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), "operation": "abs"},
    )


@configclass
class CurriculumCfg:
    gravity = CurrTerm(
        func=v2_mdp.GravityCurriculum,
        params={
            "max_difficulty": 10,
            "full_gravity": -9.81,
            "gravity_event": "variable_gravity",
            "success_rate_callback": "env.event_manager.get_term_cfg('reset_positioning').func.success_rate.mean()",
            "success_rate_threshold": 0.8,
            "init_difficulty": 0,
        },
    )


@configclass
class NISTRelOSCEnvCfg(ManagerBasedRLEnvCfg):
    scene: NISTOSCSceneCfg = NISTOSCSceneCfg(num_envs=128, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    viewer: ViewerCfg = ViewerCfg(eye=(2.0, 0.0, 0.75), origin_type="world", env_index=0, asset_name="robot")
    # Float32 matmuls: under TF32 the environment's torch math loses the sub-millimetre precision insertion needs.
    # AssemblyNewtonEnv applies this process-wide.
    physics_allow_tf32: bool | None = False

    def __post_init__(self) -> None:
        # Import one source scene and replicate physics; never author per-env USD copies.
        self.scene.replicate_physics = True
        # 10 Hz policy / 100 Hz outer physics with eight solver substeps.
        self.decimation = 10
        self.episode_length_s = 16.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physics = assembly_physics_cfg()
        self.sim.physics_material.static_friction = 0.5
        self.sim.physics_material.dynamic_friction = 0.5


@configclass
class Sim2RealObservationsCfg:
    """Shared proprioception and gripper-frame point clouds for actor and critic."""

    @configclass
    class ProprioCfg(ObsGroup):
        prev_actions = ObsTerm(func=base_mdp.last_action)
        joint_pos = ObsTerm(func=base_mdp.joint_pos)
        end_effector_pose = ObsTerm(
            func=v2_mdp.target_asset_pose_in_root_asset_frame,
            params={
                "target_asset_cfg": SceneEntityCfg("robot", body_names="wrist_3_link"),
                "root_asset_cfg": SceneEntityCfg("robot"),
                "rotation_repr": "axis_angle",
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PointcloudCfg(ObsGroup):
        scene_pc = ObsTerm(
            func=v2_mdp.ScenePointCloud,
            params={
                "robot_cfg": SceneEntityCfg("robot", body_names="robotiq.*|.*finger.*|.*knuckle.*"),
                "rod_cfg": SceneEntityCfg("rod"),
                "board_cfg": SceneEntityCfg("nistboard"),
                # Balanced 1/3 across gripper / rod / board.
                "budget": (128, 128, 128),
                # Use a string sentinel for Hydra frame overrides.
                "frame_body": "robotiq_fingertip_centered",
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    proprio: ProprioCfg = ProprioCfg()
    pointcloud: PointcloudCfg = PointcloudCfg()


@configclass
class Sim2RealActionsCfg(ActionsCfg):
    """OSC with randomized gains and fixed action scales."""

    arm = RelCartesianOSCActionCfg(
        asset_name="robot",
        joint_names=_UR7E_ARM_JOINTS,
        body_name="wrist_3_link",
        scale_xyz_axisangle=(0.02, 0.02, 0.02, 0.02, 0.02, 0.2),
        motion_stiffness=(1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0),
        motion_damping_ratio=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        torque_limit=(150.0, 150.0, 150.0, 28.0, 28.0, 28.0),
    )


@configclass
class Sim2RealEventsCfg(EventsCfg):
    """Reset events with SysID and OSC-gain randomization and narrowed board yaw."""

    reset_board = EventTerm(
        func=v2_mdp.reset_object_pose_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("nistboard"),
            "support_cfg": SceneEntityCfg("ur5_metal_support"),
            "pose_range": NIST_BOARD_SIM2REAL_RANGE,
            "bottom_offset": NIST_BOARD.bottom_offset.pos,
        },
    )

    randomize_arm_sysid = EventTerm(
        func=v2_mdp.randomize_arm_from_sysid,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "joint_names": _UR7E_ARM_JOINTS,
            "actuator_name": "arm",
            "scale_range": (0.8, 1.2),
        },
    )
    randomize_osc_gains = EventTerm(
        func=v2_mdp.randomize_rel_cartesian_osc_gains,
        mode="reset",
        params={"action_name": "arm", "scale_range": (0.8, 1.2)},
    )

    rand_material_robot = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.2, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    rand_material_rod = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("rod"),
            "static_friction_range": (1.0, 2.0),
            "dynamic_friction_range": (0.9, 1.9),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    rand_material_board = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("nistboard"),
            "static_friction_range": (0.2, 0.6),
            "dynamic_friction_range": (0.15, 0.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    rand_material_table = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("table"),
            "static_friction_range": (0.3, 0.6),
            "dynamic_friction_range": (0.2, 0.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    rand_mass_robot = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    rand_mass_rod = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("rod"),
            "mass_distribution_params": (0.7 * 0.0788, 1.3 * 0.0788),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )
    rand_mass_board = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("nistboard"),
            "mass_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    rand_gripper_gains = EventTerm(
        func=base_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["finger_joint"]),
            "stiffness_distribution_params": (0.5, 2.0),
            "damping_distribution_params": (0.5, 2.0),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )


@configclass
class Sim2RealEventsRealisticDRCfg(Sim2RealEventsCfg):
    """Randomized object materials with gripper-pad friction fixed at 2.0."""

    rand_material_robot = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_inner_finger", "right_inner_finger"]),
            "static_friction_range": (2.0, 2.0),
            "dynamic_friction_range": (2.0, 2.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )

    rand_material_rod = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("rod"),
            "static_friction_range": (0.10, 1.00),
            "dynamic_friction_range": (0.08, 0.85),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    rand_material_board = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("nistboard"),
            "static_friction_range": (0.10, 1.00),
            "dynamic_friction_range": (0.08, 0.85),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )
    rand_material_table = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("table"),
            "static_friction_range": (0.20, 1.00),
            "dynamic_friction_range": (0.15, 0.85),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 256,
            "make_consistent": True,
        },
    )


@configclass
class NISTRelOSCSim2RealEnvCfg(NISTRelOSCEnvCfg):
    scene: NISTSim2RealSceneCfg = NISTSim2RealSceneCfg(num_envs=128, env_spacing=2.0)
    observations: Sim2RealObservationsCfg = Sim2RealObservationsCfg()
    actions: Sim2RealActionsCfg = Sim2RealActionsCfg()
    events: Sim2RealEventsCfg = Sim2RealEventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()


@configclass
class NISTRelOSCSim2RealRealisticDREnvCfg(NISTRelOSCSim2RealEnvCfg):
    """Symmetric Gaussian point-cloud PPO with material randomization and gravity annealing."""

    events: Sim2RealEventsRealisticDRCfg = Sim2RealEventsRealisticDRCfg()
    physics_evidence_dir: str | None = None
    physics_collision_asset_names: tuple[str, ...] = ("robot", "rod", "nistboard", "bolt")
    physics_failure_reward_rate: float = -1.0
    # MuJoCo contact solref (time constant [s], damping ratio) on the collision assets above: 5 ms contacts
    # (the MuJoCo default of 20 ms lets grasped parts slip).
    physics_contact_solref: tuple[float, float] | None = (0.005, 1.0)
    # Clamp joint velocities in MuJoCo-Warp's own qvel every substep (not only Newton's joint_qd copy,
    # which is synced every update_data_interval substeps).
    physics_internal_velocity_clamp: bool = True
    # Simulation-speed settings (see newton_speed): 2 mm contact gap on every shape, broadphase
    # static-pair filter, and the board bolts collide as convex hulls (only their outside is reachable).
    physics_asset_contact_gap: float | None = 0.002
    physics_static_pair_filter: bool = True
    physics_convex_hull_shapes: str | None = r"NistBoard/collisions/bolt_m(4|8|12|16)$"

    def __post_init__(self) -> None:
        super().__post_init__()
        # 100 Hz physics ticks with eight solver substeps and two collision refreshes; 10 Hz control.
        self.sim.dt = 0.01
        self.decimation = 10
        self.sim.render_interval = 10
        self.sim.physics.collision_decimation = 4

        self.sim.physics.solver_cfg.impratio = 10.0
        self.observations.proprio.joint_pos.clip = (-6.3, 6.3)
        self.observations.proprio.end_effector_pose.clip = (-4.0, 4.0)
        self.observations.pointcloud.scene_pc.clip = (-4.0, 4.0)
        from .utils.rod_spawner import spawn_robot_with_mesh_collisions

        self.scene.robot.spawn.func = spawn_robot_with_mesh_collisions
        # Only the round rod is convexified; preserve native peg/gear/thread geometry.
        from .factory_assets_cfg import ROD_16MM_USD

        if self.scene.rod.spawn.usd_path == ROD_16MM_USD:
            from .utils.rod_spawner import spawn_from_usd_with_collision_approximation

            self.scene.rod.spawn.func = spawn_from_usd_with_collision_approximation
            self.scene.rod.spawn.collision_approximation = "convexHull"
