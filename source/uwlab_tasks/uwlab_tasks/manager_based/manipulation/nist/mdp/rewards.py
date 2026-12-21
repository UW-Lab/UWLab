# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sparse assembly success rewards, failure penalties and action/velocity regularizers."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def success_reward(env: ManagerBasedRLEnv, context: str = "progress_context") -> torch.Tensor:
    """Sparse +1 on success; reads the cached ``is_success`` from ``progress_context``."""
    return env.termination_manager.get_term_cfg(context).func.is_success.float()


def is_terminated_term(env: ManagerBasedRLEnv, term_keys: list[str]) -> torch.Tensor:
    """1.0 for envs where any of the named termination terms fired this step."""
    result = torch.zeros(env.num_envs, device=env.device)
    for key in term_keys:
        result = torch.max(result, env.termination_manager.get_term(key).float())
    return result


def action_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the action magnitude with a clamped L2-squared kernel."""
    return torch.clamp(torch.sum(torch.square(env.action_manager.action), dim=1), 0, 1e4)


def action_rate_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the action rate of change with a clamped L2-squared kernel."""
    return torch.clamp(
        torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1), 0, 1e4
    )


def joint_vel_l2_clamped(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint velocities (``asset_cfg.joint_ids`` only) with a clamped L2-squared kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = wp.to_torch(asset.data.joint_vel)[:, asset_cfg.joint_ids]
    return torch.clamp(torch.sum(torch.square(joint_vel), dim=1), 0, 1e4)
