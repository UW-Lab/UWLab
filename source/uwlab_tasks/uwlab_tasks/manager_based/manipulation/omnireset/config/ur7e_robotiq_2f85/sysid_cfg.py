# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scene and manager-based env config for UR7e system identification (CMA-ES).

Uses the training robot, controller and Newton physics, so the identified
parameters describe the model the policies train on.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from uwlab_assets.robots.ur7e.osc_action import RelCartesianOSCAction

from uwlab_tasks.manager_based.manipulation.newton_safety import equality
from uwlab_tasks.manager_based.manipulation.physics_cfg import assembly_physics_cfg

from ... import mdp as task_mdp
from .actions import UR7E_ROBOTIQ_2F85_RELATIVE_OSC_UNSCALED, Ur7eRobotiq2f85SysidOSCAction
from .rl_state_cfg import OMNIRESET_TRAIN_ROBOT

# Default simulation timestep for sysid (500 Hz, matches real robot control rate)
SYSID_SIM_DT = 1.0 / 500.0


@configclass
class SysidSceneCfg(InteractiveSceneCfg):
    """Scene for system identification: robot + ground + light, no objects."""

    # The robot the policies are trained and deployed with.
    robot = OMNIRESET_TRAIN_ROBOT

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.868)),
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )


# Minimal MDP for sysid env (same action as RL; obs/rew/term minimal so env runs)
@configclass
class SysidObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=task_mdp.joint_pos)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class SysidActionsCfg(Ur7eRobotiq2f85SysidOSCAction):
    arm = UR7E_ROBOTIQ_2F85_RELATIVE_OSC_UNSCALED.replace(class_type=RelCartesianOSCAction)


@configclass
class SysidEventsCfg:
    newton_equalities = EventTerm(func=equality, mode="startup")
    """Gripper linkage stiffness, as in training. The sysid scripts set the joint dynamics."""


@configclass
class SysidRewardsCfg:
    pass


@configclass
class SysidTerminationsCfg:
    time_out = DoneTerm(func=task_mdp.time_out, time_out=True)


@configclass
class SysidEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based env for sysid: training robot + RelCartesianOSC on Newton, decimation=1."""

    scene: SysidSceneCfg = SysidSceneCfg(num_envs=512, env_spacing=2.0)
    actions: SysidActionsCfg = SysidActionsCfg()
    events: SysidEventsCfg = SysidEventsCfg()
    observations: SysidObservationsCfg = SysidObservationsCfg()
    rewards: SysidRewardsCfg = SysidRewardsCfg()
    terminations: SysidTerminationsCfg = SysidTerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 1
        self.episode_length_s = 99999.0
        self.sim.dt = SYSID_SIM_DT
        self.sim.use_newton_actuators = False
        self.sim.physics = assembly_physics_cfg()
