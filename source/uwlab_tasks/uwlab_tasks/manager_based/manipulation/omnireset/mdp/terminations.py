# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms for OmniReset policy training and RGB evaluation."""


from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import BaseArticulation, BaseRigidObject, BaseRigidObjectCollection
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import math as math_utils

from ...nist.utils.collision_analyzer_cfg import CollisionAnalyzerCfg
from ..assembly_keypoints import Offset
from . import utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


class check_reset_state_success(ManagerTermBase):
    """Accept a reset proposal that stays put, stable and collision free until the episode times out."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        self._env = env

        self.object_cfgs = cfg.params.get("object_cfgs")
        self.robot_cfg = cfg.params.get("robot_cfg")
        self.ee_body_name = cfg.params.get("ee_body_name")
        self.collision_analyzer_cfgs = cfg.params.get("collision_analyzer_cfgs")
        self.collision_analyzers = [
            collision_analyzer_cfg.class_type(collision_analyzer_cfg, self._env)
            for collision_analyzer_cfg in self.collision_analyzer_cfgs
        ]
        self.max_robot_pos_deviation = cfg.params.get("max_robot_pos_deviation")
        self.max_object_pos_deviation = cfg.params.get("max_object_pos_deviation")
        self.pos_z_threshold = cfg.params.get("pos_z_threshold")
        self.consecutive_stability_steps = cfg.params.get("consecutive_stability_steps", 5)

        # Load gripper_approach_direction from metadata
        robot_asset = env.scene[self.robot_cfg.name]
        usd_path = robot_asset.cfg.spawn.usd_path
        metadata = utils.read_metadata_from_usd_directory(usd_path)
        self.gripper_approach_direction = tuple(metadata.get("gripper_approach_direction"))

        # Initialize stability counter for consecutive stability checking
        self.stability_counter = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)

        self.object_assets = [env.scene[cfg.name] for cfg in self.object_cfgs]
        self.robot_asset = env.scene[self.robot_cfg.name]
        self.assets_to_check = self.object_assets + [self.robot_asset]
        self.ee_body_idx = self.robot_asset.data.body_names.index(self.ee_body_name)

        # Optional assembly alignment filter
        self.assembly_success_prob = cfg.params.get("assembly_success_prob")
        if self.assembly_success_prob is not None:
            insertive_asset_cfg = cfg.params.get("insertive_asset_cfg")
            receptive_asset_cfg = cfg.params.get("receptive_asset_cfg")
            self.insertive_asset = env.scene[insertive_asset_cfg.name]
            self.receptive_asset = env.scene[receptive_asset_cfg.name]

            insertive_meta = utils.read_metadata_from_usd_directory(self.insertive_asset.cfg.spawn.usd_path)
            receptive_meta = utils.read_metadata_from_usd_directory(self.receptive_asset.cfg.spawn.usd_path)
            self.insertive_asset_offset = Offset(
                pos=tuple(insertive_meta.get("assembled_offset").get("pos")),
                quat=tuple(insertive_meta.get("assembled_offset").get("quat")),
            )
            self.receptive_asset_offset = Offset(
                pos=tuple(receptive_meta.get("assembled_offset").get("pos")),
                quat=tuple(receptive_meta.get("assembled_offset").get("quat")),
            )
            assembly_threshold_scale = cfg.params.get("assembly_threshold_scale", 1.0)
            self.assembly_pos_threshold: float = (
                receptive_meta.get("success_thresholds").get("position") * assembly_threshold_scale
            )
            self.assembly_ori_threshold: float = (
                receptive_meta.get("success_thresholds").get("orientation") * assembly_threshold_scale
            )
            self.require_assembly_success = torch.rand(env.num_envs, device=env.device) < self.assembly_success_prob
            self._pending_reflip = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        super().reset(env_ids)

        for asset in self.assets_to_check:
            if asset is self.robot_asset:
                asset_pos = asset.data.body_link_pos_w.torch[:, self.ee_body_idx].clone()
            else:
                asset_pos = asset.data.root_pos_w.torch.clone()
            if not hasattr(asset, "initial_pos") or env_ids is None:
                asset.initial_pos = asset_pos
            else:
                asset.initial_pos[env_ids] = asset_pos[env_ids].clone()

        if env_ids is None:
            self.stability_counter.zero_()
        else:
            self.stability_counter[env_ids] = 0

        if self.assembly_success_prob is not None:
            if env_ids is None:
                self.require_assembly_success = (
                    torch.rand(self._env.num_envs, device=self._env.device) < self.assembly_success_prob
                )
                self._pending_reflip.zero_()
            else:
                reflip_mask = self._pending_reflip[env_ids]
                if reflip_mask.any():
                    reflip_ids = env_ids[reflip_mask]
                    self.require_assembly_success[reflip_ids] = (
                        torch.rand(reflip_ids.shape[0], device=self._env.device) < self.assembly_success_prob
                    )
                self._pending_reflip[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedEnv,
        object_cfgs: list[SceneEntityCfg],
        robot_cfg: SceneEntityCfg,
        ee_body_name: str,
        collision_analyzer_cfgs: list[CollisionAnalyzerCfg],
        max_robot_pos_deviation: float = 0.1,
        max_object_pos_deviation: float = 0.1,
        pos_z_threshold: float = -0.01,
        consecutive_stability_steps: int = 5,
        insertive_asset_cfg: SceneEntityCfg | None = None,
        receptive_asset_cfg: SceneEntityCfg | None = None,
        assembly_success_prob: float | None = None,
        assembly_threshold_scale: float = 1.0,
    ) -> torch.Tensor:

        # Check time out
        time_out = env.episode_length_buf >= env.max_episode_length

        # Check for abnormal gripper state (excessive joint velocities)
        abnormal_gripper_state = (
            self.robot_asset.data.joint_vel.torch.abs() > (self.robot_asset.data.joint_vel_limits.torch * 2)
        ).any(dim=1)

        # Check if gripper orientation is pointing downward within 60 degrees of vertical
        ee_quat = self.robot_asset.data.body_link_quat_w.torch[:, self.ee_body_idx]
        gripper_approach_local = torch.tensor(
            self.gripper_approach_direction, device=env.device, dtype=torch.float32
        ).expand(env.num_envs, -1)
        gripper_approach_world = math_utils.quat_apply(ee_quat, gripper_approach_local)
        gripper_orientation_within_range = (
            gripper_approach_world[:, 2] < -0.5
        )  # cos(60°) = 0.5, so z < -0.5 for 60° cone

        # Check if asset velocities are small
        current_step_stable = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        for asset in self.assets_to_check:
            if isinstance(asset, BaseArticulation):
                current_step_stable &= asset.data.joint_vel.torch.abs().sum(dim=1) < 5.0
            elif isinstance(asset, BaseRigidObject):
                current_step_stable &= asset.data.body_lin_vel_w.torch.abs().sum(dim=2).sum(dim=1) < 0.1
                current_step_stable &= asset.data.body_ang_vel_w.torch.abs().sum(dim=2).sum(dim=1) < 1.0
            elif isinstance(asset, BaseRigidObjectCollection):
                current_step_stable &= asset.data.object_lin_vel_w.torch.abs().sum(dim=2).sum(dim=1) < 0.1
                current_step_stable &= asset.data.object_ang_vel_w.torch.abs().sum(dim=2).sum(dim=1) < 1.0

        self.stability_counter = torch.where(
            current_step_stable,
            self.stability_counter + 1,  # Increment counter if stable
            torch.zeros_like(self.stability_counter),  # Reset counter if not stable
        )

        stability_reached = self.stability_counter >= self.consecutive_stability_steps

        # Reset initial positions on first check or after env reset
        excessive_pose_deviation = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        pos_below_threshold = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        for asset in self.assets_to_check:
            if asset is self.robot_asset:
                asset_pos = asset.data.body_link_pos_w.torch[:, self.ee_body_idx].clone()
            else:
                asset_pos = asset.data.root_pos_w.torch.clone()

            # Skip if position or quaternion is NaN
            pos_is_nan = torch.isnan(asset.data.root_pos_w.torch).any(dim=1)
            quat_is_nan = torch.isnan(asset.data.root_quat_w.torch).any(dim=1)
            skip_check = pos_is_nan | quat_is_nan

            # Asset has excessive pose deviation if position exceeds thresholds
            pos_deviation = (asset_pos - asset.initial_pos).norm(dim=1)
            valid_pos_deviation = torch.where(~skip_check, pos_deviation, torch.zeros_like(pos_deviation))
            if asset is self.robot_asset:
                excessive_pose_deviation |= valid_pos_deviation > self.max_robot_pos_deviation
            else:
                excessive_pose_deviation |= valid_pos_deviation > self.max_object_pos_deviation

            # Asset is above ground if position is greater than z threshold
            pos_below_threshold |= asset_pos[:, 2] < self.pos_z_threshold

        # Check for collisions between gripper and object
        all_env_ids = torch.arange(env.num_envs, device=env.device)
        collision_free = torch.all(
            torch.stack([collision_analyzer(env, all_env_ids) for collision_analyzer in self.collision_analyzers]),
            dim=0,
        )

        reset_success = (
            (~abnormal_gripper_state)
            & gripper_orientation_within_range
            & stability_reached
            & (~excessive_pose_deviation)
            & (~pos_below_threshold)
            & collision_free
            & time_out
        )

        if self.assembly_success_prob is not None:
            ins_pos_w, ins_quat_w = self.insertive_asset_offset.apply(self.insertive_asset)
            rec_pos_w, rec_quat_w = self.receptive_asset_offset.apply(self.receptive_asset)
            rel_pos, rel_quat = math_utils.subtract_frame_transforms(rec_pos_w, rec_quat_w, ins_pos_w, ins_quat_w)
            e_x, e_y, _ = math_utils.euler_xyz_from_quat(rel_quat)
            euler_xy_dist = math_utils.wrap_to_pi(e_x).abs() + math_utils.wrap_to_pi(e_y).abs()
            xyz_dist = torch.norm(rel_pos, dim=1)
            assembly_success = (xyz_dist < self.assembly_pos_threshold) & (euler_xy_dist < self.assembly_ori_threshold)
            assembly_match = torch.where(self.require_assembly_success, assembly_success, ~assembly_success)
            reset_success = reset_success & assembly_match
            self._pending_reflip |= reset_success

        return reset_success


def consecutive_success_state(env: ManagerBasedRLEnv, num_consecutive_successes: int = 10) -> torch.Tensor:
    # Get the progress context to access assets and offsets
    context_term = env.reward_manager.get_term_cfg("progress_context").func  # type: ignore
    continuous_success_counter = getattr(context_term, "continuous_success_counter")

    return continuous_success_counter >= num_consecutive_successes


def consecutive_success_state_with_min_length(
    env: ManagerBasedRLEnv, num_consecutive_successes: int = 10, min_episode_length: int = 0
) -> torch.Tensor:
    """Like consecutive_success_state but rejects episodes shorter than min_episode_length.

    Episodes that start already assembled will reach num_consecutive_successes quickly,
    but won't be marked as success until min_episode_length steps have passed.
    Combined with a separate early termination, these episodes get terminated as failures.
    """
    context_term = env.reward_manager.get_term_cfg("progress_context").func  # type: ignore
    continuous_success_counter = getattr(context_term, "continuous_success_counter")
    success = continuous_success_counter >= num_consecutive_successes
    if min_episode_length > 0:
        success = success & (env.episode_length_buf >= min_episode_length)
    return success
