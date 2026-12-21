# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST RGB DAgger: the teacher is the NIST point-cloud PPO actor."""

from isaaclab.utils import configclass

from uwlab_tasks.manager_based.manipulation.rgb_dagger_agent_cfg import TwoCameraRGBDAggerRunnerCfg

from .rsl_rl_ppo_cfg import NISTSim2RealPPORunnerCfg


@configclass
class NISTRGBDAggerRunnerCfg(TwoCameraRGBDAggerRunnerCfg):
    teacher = NISTSim2RealPPORunnerCfg().actor.copy()


@configclass
class NISTRodRGBDAggerRunnerCfg(NISTRGBDAggerRunnerCfg):
    experiment_name: str = "nist_rod_rgb_dagger"


@configclass
class NISTGearRGBDAggerRunnerCfg(NISTRGBDAggerRunnerCfg):
    experiment_name: str = "nist_gear_rgb_dagger"


@configclass
class NISTNutRGBDAggerRunnerCfg(NISTRGBDAggerRunnerCfg):
    experiment_name: str = "nist_nut_rgb_dagger"
