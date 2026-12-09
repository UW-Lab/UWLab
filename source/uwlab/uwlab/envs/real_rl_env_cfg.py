# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass

from uwlab.scene import SceneContextCfg


@configclass
class RealRLEnvCfg(ManagerBasedRLEnvCfg):
    class_type: type | str = "uwlab.envs.real_rl_env:RealRLEnv"

    device = "cpu"

    scene: SceneContextCfg = MISSING
