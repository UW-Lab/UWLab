# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OmniReset training, RGB DAgger, and calibration task registrations."""

import gymnasium as gym

from . import agents

# Reset-state collection, one task per reset type
for _reset_type in (
    "ObjectAnywhereEEAnywhere",
    "ObjectRestingEEGrasped",
    "ObjectAnywhereEEGrasped",
    "ObjectPartiallyAssembledEEGrasped",
):
    gym.register(
        id=f"UW-UR7e-{_reset_type}-v0",
        entry_point="uwlab_tasks.manager_based.manipulation.newton_safety:AssemblyNewtonEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.reset_states_cfg:{_reset_type}ResetStatesCfg"},
    )

# Register SysID env
gym.register(
    id="UW-UR7e-Sysid-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.sysid_cfg:SysidEnvCfg"},
)

# Register Camera Alignment env
gym.register(
    id="UW-UR7e-CameraAlign-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.camera_align_cfg:CameraAlignEnvCfg"},
)


# Six object-pair selections of the shared point-cloud training configuration.
for _assembly in ("Peg", "Leg", "Drawer", "Cube", "Cupcake", "Rectangle"):
    gym.register(
        id=f"UW-OmniReset-{_assembly}-Ur7e-v0",
        entry_point="uwlab_tasks.manager_based.manipulation.newton_safety:AssemblyNewtonEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rl_state_cfg:OmniReset{_assembly}TrainCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_cfg:OmniResetPointCloudPPORunnerCfg",
        },
    )

for _assembly in ("Peg", "Leg", "Drawer"):
    gym.register(
        id=f"UW-OmniReset-{_assembly}-Ur7e-RGBDAgger-v0",
        entry_point="uwlab_tasks.manager_based.manipulation.newton_safety:AssemblyNewtonEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rgb_dagger_cfg:OmniReset{_assembly}RGBDAggerCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rgb_dagger_cfg:OmniReset{_assembly}RGBDAggerRunnerCfg",
        },
    )
