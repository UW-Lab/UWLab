# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Torchrun layout and collision-buffer sizing for NIST training."""

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg


def rank_layout(output: Path, seed: int, num_envs: int) -> dict:
    """Keep environment counts per rank and separate rank-owned artifacts."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 1 or not 0 <= rank < world_size or num_envs < 1:
        raise ValueError("Invalid torchrun rank/environment layout")
    return {
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "seed": seed + rank,
        "num_envs_per_rank": num_envs,
        "global_num_envs": num_envs * world_size,
        "rank_output": output / f"rank_{rank}",
    }


def size_collision_buffers(cfg: "ManagerBasedRLEnvCfg") -> None:
    """Size Newton contact buffers for the local environment batch."""
    collision = cfg.sim.physics.collision_cfg
    collision.max_triangle_pairs = max(collision.max_triangle_pairs or 0, 8192 * cfg.scene.num_envs)
    solver = cfg.sim.physics.solver_cfg
    solver.nconmax = max(solver.nconmax or 0, 512)
    solver.njmax = max(solver.njmax, 4 * solver.nconmax + 256)
    return collision.max_triangle_pairs
