# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom terminations for nist RL."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.managers import ManagerTermBase

from . import task

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg

    from ..assembly_keypoints import ObjectGeometryCfg


def signed_distance_in_band(
    distance: torch.Tensor,
    upper: float,
    lower: float | None = None,
) -> torch.Tensor:
    """Return whether a signed distance lies below ``upper`` and, optionally, above ``lower``."""
    if lower is not None and lower >= upper:
        raise ValueError(f"lower must be smaller than upper, got lower={lower} and upper={upper}.")
    reached = distance < upper
    if lower is not None:
        reached &= distance > lower
    return reached


class progress_context(ManagerTermBase):
    """Cache assembly metrics for success termination and reward; never terminate directly."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.orientation_aligned = torch.zeros(n, dtype=torch.bool, device=dev)
        self.position_centered = torch.zeros(n, dtype=torch.bool, device=dev)
        self.z_distance_reached = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.orient_err = torch.zeros(n, device=dev)
        self.xy_distance = torch.zeros(n, device=dev)
        self.z_distance = torch.zeros(n, device=dev)
        self._never = torch.zeros(n, dtype=torch.bool, device=dev)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        orient_thresh: float = 0.025,
        xy_thresh: float = 0.0025,
        z_thresh: float = 0.001,
        z_min: float | None = None,
        held_geom: ObjectGeometryCfg | None = None,
        fixed_geom: ObjectGeometryCfg | None = None,
        held_key: str = "rod",
        fixed_key: str = "nistboard",
    ) -> torch.Tensor:
        geom_kwargs = {"held_key": held_key, "fixed_key": fixed_key}
        if held_geom is not None:
            geom_kwargs["held_geom"] = held_geom
        if fixed_geom is not None:
            geom_kwargs["fixed_geom"] = fixed_geom
        orient_err, xy_distance, z_distance = task.assembled_metrics(env, **geom_kwargs)
        self.orient_err[:] = orient_err
        self.xy_distance[:] = xy_distance
        self.z_distance[:] = z_distance
        self.orientation_aligned[:] = orient_err < orient_thresh
        self.position_centered[:] = xy_distance < xy_thresh
        self.z_distance_reached[:] = signed_distance_in_band(z_distance, upper=z_thresh, lower=z_min)
        self.is_success[:] = self.orientation_aligned & self.position_centered & self.z_distance_reached
        return self._never


def assembled_success(env: ManagerBasedRLEnv, context: str = "progress_context") -> torch.Tensor:
    """Terminate on success; reads the cached ``is_success`` from :class:`progress_context`."""
    return env.termination_manager.get_term_cfg(context).func.is_success


def rod_out_of_bound(env: ManagerBasedRLEnv, bounds: dict[str, tuple[float, float]]) -> torch.Tensor:
    """Check whether the rod root leaves the environment-local workspace."""
    p = wp.to_torch(env.scene["rod"].data.root_pos_w) - env.scene.env_origins
    out = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    for i, key in enumerate(("x", "y", "z")):
        lo, hi = bounds.get(key, (-1e9, 1e9))
        out |= (p[:, i] < lo) | (p[:, i] > hi)
    return out


def abnormal_robot(env: ManagerBasedRLEnv, vel_limit_scale: float = 2.0) -> torch.Tensor:
    """Check joint velocities against vel_limit_scale times their configured limits."""
    robot = env.scene["robot"]
    v = wp.to_torch(robot.data.joint_vel)
    vel_limits = wp.to_torch(robot.data.joint_vel_limits)
    return (v.abs() > vel_limits * vel_limit_scale).any(dim=-1)
