# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared task metrics for nist RL (held-part-in-fixture assembly error)."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp

from ..assembly_keypoints import NIST_BOARD, ROD_16MM, ObjectGeometryCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def assembled_metrics(
    env: ManagerBasedRLEnv,
    held_geom: ObjectGeometryCfg = ROD_16MM,
    fixed_geom: ObjectGeometryCfg = NIST_BOARD,
    held_key: str = "rod",
    fixed_key: str = "nistboard",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return symmetry-aware orientation [rad], lateral distance [m] and signed depth [m].

    Positive depth is above the seat.
    """
    held = env.scene[held_key]
    fixed = env.scene[fixed_key]
    held_pos = wp.to_torch(held.data.root_pos_w)
    held_quat = wp.to_torch(held.data.root_quat_w)
    fixed_pos = wp.to_torch(fixed.data.root_pos_w)
    fixed_quat = wp.to_torch(fixed.data.root_quat_w)
    return _assembled_metrics_from_root_poses(held_pos, held_quat, fixed_pos, fixed_quat, held_geom, fixed_geom)


def _assembled_metrics_from_root_poses(
    held_pos: torch.Tensor,
    held_quat: torch.Tensor,
    fixed_pos: torch.Tensor,
    fixed_quat: torch.Tensor,
    held_geom: ObjectGeometryCfg,
    fixed_geom: ObjectGeometryCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute assembly metrics from explicit root poses under the held part's symmetry group."""
    if held_geom.symmetry_id is None:
        raise ValueError("assembly metrics require a held-asset symmetry_id")
    from ...assembly_symmetry import pose_error

    seat_pos, seat_quat = fixed_geom.assembled_offset.combine(fixed_pos, fixed_quat)
    target_pos, target_quat = held_geom.assembled_offset.subtract(seat_pos, seat_quat)
    angle, delta = pose_error(held_pos, held_quat, target_pos, target_quat, held_geom.symmetry_id)
    return angle, torch.linalg.vector_norm(delta[:, :2], dim=1), delta[:, 2]
