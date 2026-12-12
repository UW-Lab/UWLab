# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to visualize saved reset states from a dataset directory."""

from __future__ import annotations

import argparse
import time
import torch
from typing import TYPE_CHECKING, cast

from isaaclab.app import add_launcher_args, launch_simulation

# add argparse arguments
parser = argparse.ArgumentParser(description="Visualize saved reset states from a dataset directory.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--dataset_dir",
    type=str,
    default=None,
    help="Base dataset directory (contains Resets/<Pair>/ subdirectories). Defaults to the task's reset states.",
)
parser.add_argument(
    "--reset_type",
    type=str,
    default=None,
    help="Single reset type to visualize (e.g. ObjectAnywhereEEAnywhere). If omitted, all four types are loaded.",
)
parser.add_argument("--reset_interval", type=float, default=0.1, help="Time interval between resets in seconds.")

add_launcher_args(parser)
args_cli, remaining_args = parser.parse_known_args()

import contextlib
import gymnasium as gym

from uwlab_tasks.utils.hydra import hydra_task_compose

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_compose(args_cli.task, "env_cfg_entry_point", hydra_args=remaining_args)
def main(env_cfg, agent_cfg) -> None:
    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # make sure environment is non-deterministic for diverse pose discovery
    env_cfg.seed = None

    # Override existing MultiResetManager params to use the CLI-specified dataset/types
    ALL_RESET_TYPES = [
        "ObjectAnywhereEEAnywhere",
        "ObjectRestingEEGrasped",
        "ObjectAnywhereEEGrasped",
        "ObjectPartiallyAssembledEEGrasped",
    ]
    reset_types = [args_cli.reset_type] if args_cli.reset_type else ALL_RESET_TYPES
    if args_cli.dataset_dir is not None:
        env_cfg.events.reset_from_reset_states.params["dataset_dir"] = args_cli.dataset_dir
    env_cfg.events.reset_from_reset_states.params["reset_types"] = reset_types
    env_cfg.events.reset_from_reset_states.params["probs"] = [1.0] * len(reset_types)

    with launch_simulation(env_cfg, args_cli):
        # create environment
        env = cast("ManagerBasedRLEnv", gym.make(args_cli.task, cfg=env_cfg)).unwrapped

        env.reset()

        # Initialize variables
        dataset_dir = env_cfg.events.reset_from_reset_states.params["dataset_dir"]
        print(f"Starting visualization of saved states from {dataset_dir}")
        print("Press Ctrl+C to stop")

        with contextlib.suppress(KeyboardInterrupt):
            while True:
                asset = env.unwrapped.scene["robot"]
                # specific for robotiq
                gripper_joint_positions = asset.data.joint_pos.torch[:, asset.find_joints(["finger_joint"])[0][0]]
                gripper_closed_fraction = (
                    torch.abs(gripper_joint_positions) / env_cfg.actions.gripper.close_command_expr["finger_joint"]
                )
                gripper_mask = gripper_closed_fraction > 0.1
                # Step the simulation
                for _ in range(5):
                    action = torch.zeros(env.action_space.shape, device=env.device, dtype=torch.float32)
                    action[gripper_mask, -1] = -1.0
                    action[~gripper_mask, -1] = 1.0
                    env.step(action)
                for _ in range(5):
                    env.unwrapped.sim.step()
                success = env.unwrapped.reward_manager.get_term_cfg("progress_context").func.success
                print("Success: ", success)

                # Wait for the specified interval
                time.sleep(args_cli.reset_interval)

                # Reset the environment to load a new state
                env.reset()

        env.close()


if __name__ == "__main__":
    main()
