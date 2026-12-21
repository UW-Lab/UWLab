# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Step the RGB DAgger tasks without Kit: their OVRTX renderer cannot load in a process that has launched it."""

import gymnasium as gym
import torch

import pytest
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import uwlab_tasks  # noqa: F401

TASKS = sorted(task for task in gym.registry if task.endswith("-RGBDAgger-v0"))


def _tensors(observations) -> list[torch.Tensor]:
    if isinstance(observations, dict):
        return [tensor for value in observations.values() for tensor in _tensors(value)]
    return [observations]


@pytest.mark.parametrize("task_name", TASKS)
def test_rgb_dagger_environment(task_name):
    env_cfg = parse_env_cfg(task_name, device="cuda", num_envs=2)
    reset_positioning = getattr(env_cfg.events, "reset_positioning", None)
    if reset_positioning is not None:  # NIST: a small bank of reset states starts quickly
        reset_positioning.params["buffer_size"] = 64
    with launch_simulation(env_cfg, {}):
        env = gym.make(task_name, cfg=env_cfg)
        try:
            observations, _ = env.reset()
            for _ in range(10):
                actions = 2 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1
                observations, rewards = env.step(actions)[:2]
            tensors = _tensors(observations)
            images = [tensor.float() for tensor in tensors if tensor.ndim == 4]
            assert torch.isfinite(rewards).all() and all(torch.isfinite(tensor.float()).all() for tensor in tensors)
            # two cameras, neither black nor washed out
            assert len(images) == 2
            for image in images:
                span = image.max() - image.min()
                assert span > 0.2 * image.max().clamp(min=1e-6), "camera image is nearly uniform"
        finally:
            env.close()
