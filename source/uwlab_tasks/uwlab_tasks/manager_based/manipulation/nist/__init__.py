# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The six SGS NIST assembly tasks with symmetric point-cloud PPO."""

import gymnasium as gym

TASK_CONFIGS = {
    "Rod-Insert": ("rel_osc_env_cfg", "NISTRelOSCSim2RealRealisticDREnvCfg"),
    "Rectangular-Peg-Insert": ("rectangular_peg_env_cfg", "NISTRectangularPeg16RelOSCSim2RealEnvCfg"),
    "Waterproof-Insert": ("connector_env_cfg", "NISTConnectorWaterproofRelOSCSim2RealEnvCfg"),
    "BNC-Insert": ("connector_env_cfg", "NISTConnectorBNCRelOSCSim2RealEnvCfg"),
    "Gear-Mesh": ("gear_mesh_env_cfg", "NISTGearMeshMediumRelOSCSim2RealEnvCfg"),
    "Nut-Thread": ("nut_thread_env_cfg", "NISTNutThreadRelOSCSim2RealRealisticDREnvCfg"),
}

for name, (module, config) in TASK_CONFIGS.items():
    gym.register(
        id=f"UW-{name}-Ur7e-v0",
        entry_point="uwlab_tasks.manager_based.manipulation.newton_safety:AssemblyNewtonEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{module}:{config}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:NISTSim2RealPPORunnerCfg",
        },
    )

for _task in ("Rod", "Gear", "Nut"):
    gym.register(
        id=f"UW-NIST-{_task}-Ur7e-RGBDAgger-v0",
        entry_point="uwlab_tasks.manager_based.manipulation.newton_safety:AssemblyNewtonEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.rgb_dagger_cfg:NIST{_task}RGBDAggerCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rgb_dagger_cfg:NIST{_task}RGBDAggerRunnerCfg",
        },
    )
