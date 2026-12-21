# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OmniReset RGB DAgger: the teacher is the OmniReset point-cloud PPO actor."""

from isaaclab.utils import configclass

from uwlab_tasks.manager_based.manipulation.rgb_dagger_agent_cfg import TwoCameraRGBDAggerRunnerCfg

from .rsl_rl_cfg import OmniResetPointCloudPPORunnerCfg


@configclass
class OmniResetRGBDAggerRunnerCfg(TwoCameraRGBDAggerRunnerCfg):
    teacher = OmniResetPointCloudPPORunnerCfg().actor.copy()


@configclass
class OmniResetPegRGBDAggerRunnerCfg(OmniResetRGBDAggerRunnerCfg):
    experiment_name: str = "omnireset_peg_rgb_dagger"


@configclass
class OmniResetLegRGBDAggerRunnerCfg(OmniResetRGBDAggerRunnerCfg):
    experiment_name: str = "omnireset_leg_rgb_dagger"


@configclass
class OmniResetDrawerRGBDAggerRunnerCfg(OmniResetRGBDAggerRunnerCfg):
    experiment_name: str = "omnireset_drawer_rgb_dagger"
