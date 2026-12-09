# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event functions for manipulation tasks."""

from __future__ import annotations

import math
import os
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from uwlab_assets.robots.ur7e_robotiq_gripper.kinematics import ARM_JOINT_NAMES

from uwlab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

from uwlab_tasks.manager_based.manipulation.omnireset.mdp import utils
from uwlab_tasks.manager_based.manipulation.render_settings import (  # noqa: F401
    apply_isaac_rtx_settings,
    configure_isaac_rtx,
)

from ...assembly_symmetry import omni_id, sample_pose
from ..assembly_keypoints import Offset
from .scripted_reset_cfg import ScriptedResetCfg
from .success_monitor_cfg import SuccessMonitorCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction


def _resolve_env_ids(env: ManagerBasedEnv, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
    return env_ids


class reset_root_states_uniform(ManagerTermBase):
    """Reset multiple assets' root states to random positions and velocities uniformly within given ranges.

    This function randomizes the root position and velocity of multiple assets using the same random offsets.
    This keeps the relative positioning between assets intact while randomizing their global position.

    * It samples the root position from the given ranges and adds them to each asset's default root position
    * It samples the root orientation from the given ranges and sets them into the physics simulation
    * It samples the root velocity from the given ranges and sets them into the physics simulation

    The function takes a dictionary of pose and velocity ranges for each axis and rotation. The keys of the
    dictionary are ``x``, ``y``, ``z``, ``roll``, ``pitch``, and ``yaw``. The values are tuples of the form
    ``(min, max)``. If the dictionary does not contain a key, the position or velocity is set to zero for that axis.

    Args:
        env: The environment instance
        env_ids: The environment IDs to reset
        pose_range: Dictionary of position and orientation ranges
        velocity_range: Dictionary of linear and angular velocity ranges
        asset_cfgs: List of asset configurations to reset (all receive same random offset)
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        pose_range_dict = cfg.params.get("pose_range")
        velocity_range_dict = cfg.params.get("velocity_range")

        self.pose_range = torch.tensor(
            [pose_range_dict.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]], device=env.device
        )
        self.velocity_range = torch.tensor(
            [velocity_range_dict.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]],
            device=env.device,
        )
        self.asset_cfgs = list(cfg.params.get("asset_cfgs", dict()).values())
        self.offset_asset_cfg = cfg.params.get("offset_asset_cfg")
        self.use_bottom_offset = cfg.params.get("use_bottom_offset", False)

        if self.use_bottom_offset:
            self.bottom_offset_positions = dict()
            for asset_cfg in self.asset_cfgs:
                asset: RigidObject | Articulation = env.scene[asset_cfg.name]
                usd_path = asset.cfg.spawn.usd_path
                metadata = utils.read_metadata_from_usd_directory(usd_path)
                bottom_offset = metadata.get("bottom_offset")
                self.bottom_offset_positions[asset_cfg.name] = (
                    torch.tensor(bottom_offset.get("pos"), device=env.device).unsqueeze(0).repeat(env.num_envs, 1)
                )
                assert tuple(bottom_offset.get("quat")) == (
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ), "Bottom offset rotation must be identity"

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        pose_range: dict[str, tuple[float, float]],
        velocity_range: dict[str, tuple[float, float]],
        asset_cfgs: dict[str, SceneEntityCfg] = dict(),
        offset_asset_cfg: SceneEntityCfg = None,
        use_bottom_offset: bool = False,
    ) -> None:
        env_ids = _resolve_env_ids(env, env_ids)
        # poses
        rand_pose_samples = math_utils.sample_uniform(
            self.pose_range[:, 0], self.pose_range[:, 1], (len(env_ids), 6), device=env.device
        )

        # Create orientation delta quaternion from the random Euler angles
        orientations_delta = math_utils.quat_from_euler_xyz(
            rand_pose_samples[:, 3], rand_pose_samples[:, 4], rand_pose_samples[:, 5]
        )

        # velocities
        rand_vel_samples = math_utils.sample_uniform(
            self.velocity_range[:, 0], self.velocity_range[:, 1], (len(env_ids), 6), device=env.device
        )

        # Apply the same random offsets to each asset
        for asset_cfg in self.asset_cfgs:
            asset: RigidObject | Articulation = env.scene[asset_cfg.name]

            # Get default root state for this asset
            root_states = asset.data.default_root_state.torch[env_ids].clone()

            # Apply position offset
            positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + rand_pose_samples[:, 0:3]

            if self.offset_asset_cfg:
                offset_asset: RigidObject | Articulation = env.scene[self.offset_asset_cfg.name]
                offset_positions = offset_asset.data.default_root_state.torch[env_ids].clone()
                positions += offset_positions[:, 0:3]

            if self.use_bottom_offset:
                bottom_offset_position = self.bottom_offset_positions[asset_cfg.name]
                positions -= bottom_offset_position[env_ids, 0:3]

            # Apply orientation offset
            orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)

            # Apply velocity offset
            velocities = root_states[:, 7:13] + rand_vel_samples

            # Set the new pose and velocity into the physics simulation
            asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
            asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


def reset_insertive_object_partially_assembled(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    insertive_object_cfg: SceneEntityCfg,
    receptive_object_cfg: SceneEntityCfg,
    scripted_resets: dict[str, ScriptedResetCfg],
) -> None:
    """Withdraw the insertive object a uniformly sampled fraction of the way out of its assembled pose."""
    env_ids = _resolve_env_ids(env, env_ids)
    insertive_object: RigidObject = env.scene[insertive_object_cfg.name]
    receptive_object: RigidObject = env.scene[receptive_object_cfg.name]
    key = omni_id(insertive_object.cfg.spawn.usd_path)
    cfg = scripted_resets[key]

    assembled_pose = torch.tensor(cfg.assembled_pose, device=env.device).repeat(len(env_ids), 1)
    pos, quat = sample_pose(assembled_pose[:, :3], assembled_pose[:, 3:], key)
    withdrawal = torch.tensor(cfg.withdrawal, device=env.device)
    fraction = torch.rand(len(env_ids), device=env.device)
    pos = pos + fraction.unsqueeze(1) * withdrawal
    if cfg.thread_lead is not None:
        yaw = fraction * withdrawal.norm() * (2.0 * math.pi / cfg.thread_lead)
        zeros = torch.zeros_like(yaw)
        quat = math_utils.quat_mul(quat, math_utils.quat_from_euler_xyz(zeros, zeros, yaw))

    pos_w, quat_w = math_utils.combine_frame_transforms(
        receptive_object.data.root_pos_w.torch[env_ids], receptive_object.data.root_quat_w.torch[env_ids], pos, quat
    )
    insertive_object.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=-1), env_ids=env_ids)
    insertive_object.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


class reset_end_effector_to_grasp_point(ManagerTermBase):
    """Solve IK to the insertive object's grasp point and set the gripper to its contact angle.

    With ``push``, objects that define a push pose range are approached with an open gripper instead.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        robot_ik_cfg: SceneEntityCfg = cfg.params["robot_ik_cfg"]
        self.robot: Articulation = env.scene[robot_ik_cfg.name]
        self.object: RigidObject = env.scene[cfg.params["object_cfg"].name]
        scripted: ScriptedResetCfg = cfg.params["scripted_resets"][omni_id(self.object.cfg.spawn.usd_path)]
        self.push = cfg.params.get("push", False) and scripted.push_pose_range is not None
        pose_range = scripted.push_pose_range if self.push else scripted.grasp_pose_range
        range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        self.ranges = torch.tensor(range_list, device=env.device)
        self.grasp_point = Offset(pos=scripted.grasp_point)

        self.joint_ids: list[int] | slice = robot_ik_cfg.joint_ids
        robot_ik_solver_cfg = DifferentialInverseKinematicsActionCfg(
            asset_name=robot_ik_cfg.name,
            joint_names=robot_ik_cfg.joint_names,  # type: ignore
            body_name=robot_ik_cfg.body_names,  # type: ignore
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            scale=1.0,
        )
        self.solver: DifferentialInverseKinematicsAction = robot_ik_solver_cfg.class_type(robot_ik_solver_cfg, env)  # type: ignore

        gripper_coupling: dict[str, float] = cfg.params["gripper_coupling"]
        self.gripper_joint_ids = [self.robot.joint_names.index(name) for name in gripper_coupling]
        gripper_angle = 0.0 if self.push else scripted.gripper_angle
        self.gripper_joint_pos = gripper_angle * torch.tensor(list(gripper_coupling.values()), device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        object_cfg: SceneEntityCfg,
        robot_ik_cfg: SceneEntityCfg,
        gripper_coupling: dict[str, float],
        scripted_resets: dict[str, ScriptedResetCfg],
        push: bool = False,
        ik_iterations: int = 25,
    ) -> None:
        env_ids = _resolve_env_ids(env, env_ids)
        point_pos_w, object_quat_w = self.grasp_point.apply(self.object)
        samples = math_utils.sample_uniform(self.ranges[:, 0], self.ranges[:, 1], (len(env_ids), 6), device=env.device)
        quat = math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
        if self.push:
            pos_w, quat_w = point_pos_w[env_ids] + samples[:, 0:3], quat
        else:
            pos_w, quat_w = math_utils.combine_frame_transforms(
                point_pos_w[env_ids], object_quat_w[env_ids], samples[:, 0:3], quat
            )

        pos_b, quat_b = self.solver._compute_frame_pose()
        pos_b[env_ids], quat_b[env_ids] = math_utils.subtract_frame_transforms(
            self.robot.data.root_link_pos_w.torch[env_ids],
            self.robot.data.root_link_quat_w.torch[env_ids],
            pos_w,
            quat_w,
        )
        self.solver.process_actions(torch.cat([pos_b, quat_b], dim=1))
        for _ in range(ik_iterations):
            self.solver.apply_actions()
            joint_pos = self.robot.data.joint_pos.torch[env_ids]
            delta_joint_pos = 0.25 * (self.robot.data.joint_pos_target.torch[env_ids] - joint_pos)
            self.robot.write_joint_state_to_sim(
                position=(delta_joint_pos + joint_pos)[:, self.joint_ids],
                velocity=torch.zeros_like(joint_pos[:, self.joint_ids]),
                joint_ids=self.joint_ids,
                env_ids=env_ids,  # type: ignore
            )

        gripper_joint_pos = self.gripper_joint_pos.repeat(len(env_ids), 1)
        self.robot.write_joint_state_to_sim(
            position=gripper_joint_pos,
            velocity=torch.zeros_like(gripper_joint_pos),
            joint_ids=self.gripper_joint_ids,
            env_ids=env_ids,
        )


class reset_end_effector_round_fixed_asset(ManagerTermBase):
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        fixed_asset_cfg: SceneEntityCfg = cfg.params.get("fixed_asset_cfg")  # type: ignore
        fixed_asset_offset: Offset = cfg.params.get("fixed_asset_offset")  # type: ignore
        pose_range_b: dict[str, tuple[float, float]] = cfg.params.get("pose_range_b")  # type: ignore
        robot_ik_cfg: SceneEntityCfg = cfg.params.get("robot_ik_cfg", SceneEntityCfg("robot"))

        range_list = [pose_range_b.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        self.ranges = torch.tensor(range_list, device=env.device)
        self.fixed_asset: Articulation | RigidObject = env.scene[fixed_asset_cfg.name]
        self.fixed_asset_offset: Offset = fixed_asset_offset
        self.robot: Articulation = env.scene[robot_ik_cfg.name]
        self.joint_ids: list[int] | slice = robot_ik_cfg.joint_ids
        self.n_joints: int = self.robot.num_joints if isinstance(self.joint_ids, slice) else len(self.joint_ids)
        robot_ik_solver_cfg = DifferentialInverseKinematicsActionCfg(
            asset_name=robot_ik_cfg.name,
            joint_names=robot_ik_cfg.joint_names,  # type: ignore
            body_name=robot_ik_cfg.body_names,  # type: ignore
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            scale=1.0,
        )
        self.solver: DifferentialInverseKinematicsAction = robot_ik_solver_cfg.class_type(robot_ik_solver_cfg, env)  # type: ignore
        self.reset_velocity = torch.zeros((env.num_envs, self.robot.data.joint_vel.torch.shape[1]), device=env.device)
        self.reset_position = torch.zeros((env.num_envs, self.robot.data.joint_pos.torch.shape[1]), device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        fixed_asset_cfg: SceneEntityCfg,
        fixed_asset_offset: Offset,
        pose_range_b: dict[str, tuple[float, float]],
        robot_ik_cfg: SceneEntityCfg,
    ) -> None:
        env_ids = _resolve_env_ids(env, env_ids)
        if fixed_asset_offset is None:
            fixed_tip_pos_w, fixed_tip_quat_w = (
                env.scene[fixed_asset_cfg.name].data.root_pos_w.torch,
                env.scene[fixed_asset_cfg.name].data.root_quat_w.torch,
            )
        else:
            fixed_tip_pos_w, fixed_tip_quat_w = self.fixed_asset_offset.apply(self.fixed_asset)

        samples = math_utils.sample_uniform(self.ranges[:, 0], self.ranges[:, 1], (env.num_envs, 6), device=env.device)
        pos_b, quat_b = self.solver._compute_frame_pose()
        # for those non_reset_id, we will let ik solve for its current position
        pos_w = fixed_tip_pos_w + samples[:, 0:3]
        quat_w = math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
        pos_b, quat_b = math_utils.subtract_frame_transforms(
            self.robot.data.root_link_pos_w.torch, self.robot.data.root_link_quat_w.torch, pos_w, quat_w
        )
        self.solver.process_actions(torch.cat([pos_b, quat_b], dim=1))

        # Error Rate 75% ^ 10 = 0.05 (final error)
        for i in range(10):
            self.solver.apply_actions()
            delta_joint_pos = 0.25 * (
                self.robot.data.joint_pos_target.torch[env_ids] - self.robot.data.joint_pos.torch[env_ids]
            )
            self.robot.write_joint_state_to_sim(
                position=(delta_joint_pos + self.robot.data.joint_pos.torch[env_ids])[:, self.joint_ids],
                velocity=torch.zeros((len(env_ids), self.n_joints), device=env.device),
                joint_ids=self.joint_ids,
                env_ids=env_ids,  # type: ignore
            )


def _require_isaaclab3_dataset(data: dict, dataset_file: str) -> None:
    """Refuse datasets that are not stamped with the ``(x, y, z, w)`` quaternion convention.

    Loading ``(w, x, y, z)`` quaternions would silently rotate every reset pose by 180 degrees about X.
    """
    convention = data.pop("quat_convention", None)
    if convention != "xyzw":
        raise ValueError(
            f"{dataset_file} is not an Isaac Lab 3.0 dataset (quat_convention={convention!r}, expected 'xyzw');"
            " use the reset banks in Datasets/OmniReset under UWLAB_SGS_ASSETS_DIR"
        )


class MultiResetManager(ManagerTermBase):
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        dataset_dir: str = cfg.params.get("dataset_dir", "")
        reset_types: list[str] = cfg.params.get("reset_types", [])
        probabilities: list[float] = cfg.params.get("probs", [])

        if not reset_types:
            raise ValueError("No reset_types provided")
        if len(reset_types) != len(probabilities):
            raise ValueError("Number of reset_types must match number of probabilities")

        # Derive pair directory from scene objects
        insertive_usd_path = env.scene["insertive_object"].cfg.spawn.usd_path
        receptive_usd_path = env.scene["receptive_object"].cfg.spawn.usd_path
        pair = utils.compute_pair_dir(insertive_usd_path, receptive_usd_path)

        # Generate dataset paths from pair directory and reset types
        dataset_files = []
        for rt in reset_types:
            dataset_files.append(f"{dataset_dir}/Resets/{pair}/resets_{rt}.pt")

        # Load all datasets
        self.datasets = []
        num_states = []
        for dataset_file in dataset_files:
            local_file_path = utils.safe_retrieve_file_path(dataset_file)

            # Check if local file exists (after potential download)
            if not os.path.exists(local_file_path):
                raise FileNotFoundError(f"Dataset file {dataset_file} could not be accessed or downloaded.")

            dataset = torch.load(local_file_path)
            _require_isaaclab3_dataset(dataset, dataset_file)
            num_states.append(len(dataset["initial_state"]["articulation"]["robot"]["joint_position"]))
            init_indices = torch.arange(num_states[-1], device=env.device)
            self.datasets.append(sample_state_data_set(dataset, init_indices, env.device))

        # Normalize probabilities and store dataset lengths
        self.probs = torch.tensor(probabilities, device=env.device) / sum(probabilities)
        self.num_states = torch.tensor(num_states, device=env.device)
        self.num_tasks = len(self.datasets)

        # Initialize success monitor
        if cfg.params.get("success") is not None:
            success_monitor_cfg = SuccessMonitorCfg(
                monitored_history_len=100, num_monitored_data=self.num_tasks, device=env.device
            )
            self.success_monitor = success_monitor_cfg.class_type(success_monitor_cfg)
            # Outcome of each environment's last finished episode (read by the RGB DAgger runner).
            self.last_ended_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.last_ended_task_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.task_id = torch.randint(0, self.num_tasks, (self.num_envs,), device=self.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        dataset_dir: str,
        reset_types: list[str],
        probs: list[float],
        success: str | None = None,
    ) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            all_ids = torch.arange(env.num_envs, device=env.device)
            env_ids = all_ids if env_ids is None else all_ids[env_ids]

        # Log current data
        if success is not None:
            success_mask = torch.where(eval(success)[env_ids], 1.0, 0.0)
            self.success_monitor.success_update(self.task_id[env_ids], success_mask)
            self.last_ended_success[env_ids] = success_mask.bool()
            self.last_ended_task_id[env_ids] = self.task_id[env_ids]

            # Log metrics for each task
            success_rates = self.success_monitor.get_success_rate()
            if "log" not in self._env.extras:
                self._env.extras["log"] = {}
            for task_idx in range(self.num_tasks):
                self._env.extras["log"].update({
                    f"Metrics/task_{task_idx}_success_rate": success_rates[task_idx].item(),
                    f"Metrics/task_{task_idx}_prob": self.probs[task_idx].item(),
                    f"Metrics/task_{task_idx}_normalized_prob": self.probs[task_idx].item(),
                })

            # Log episode length at reset
            ep_lengths = self._env.episode_length_buf[env_ids].float()
            self._env.extras["log"]["Metrics/mean_episode_length"] = ep_lengths.mean().item()

        # Sample which dataset to use for each environment
        dataset_indices = torch.multinomial(self.probs, len(env_ids), replacement=True)
        self.task_id[env_ids] = dataset_indices

        # Process each dataset's environments
        for dataset_idx in range(self.num_tasks):
            mask = dataset_indices == dataset_idx
            if not mask.any():
                continue

            current_env_ids = env_ids[mask]
            state_indices = torch.randint(
                0, self.num_states[dataset_idx], (len(current_env_ids),), device=self._env.device
            )
            states_to_reset_from = sample_from_nested_dict(self.datasets[dataset_idx], state_indices)
            self._reset_to(states_to_reset_from["initial_state"], env_ids=current_env_ids, is_relative=True)

        # Reset velocities
        robot: Articulation = self._env.scene["robot"]
        robot.set_joint_velocity_target(torch.zeros_like(robot.data.joint_vel[env_ids]), env_ids=env_ids)

    def _reset_to(
        self,
        state: dict[str, dict[str, dict[str, torch.Tensor]]],
        env_ids: Sequence[int] | None = None,
        is_relative: bool = False,
    ):
        """Resets the entities in the scene to the provided state.

        Args:
            state: The state to reset the scene entities to. Please refer to :meth:`get_state` for the format.
            env_ids: The indices of the environments to reset. Defaults to None, in which case
                all environment instances are reset.
            is_relative: If set to True, the state is considered relative to the environment origins.
                Defaults to False.
        """
        # resolve env_ids
        if env_ids is None:
            env_ids = self._env.scene._ALL_INDICES
        # articulations
        for asset_name, articulation in self._env.scene._articulations.items():
            if asset_name not in state["articulation"]:
                continue
            asset_state = state["articulation"][asset_name]
            # root state
            root_pose = asset_state["root_pose"].clone()
            if is_relative:
                root_pose[:, :3] += self._env.scene.env_origins[env_ids]
            root_velocity = asset_state["root_velocity"].clone()
            articulation.write_root_pose_to_sim(root_pose, env_ids=env_ids)
            articulation.write_root_velocity_to_sim(root_velocity, env_ids=env_ids)
            # joint state
            joint_position = asset_state["joint_position"].clone()
            joint_velocity = asset_state["joint_velocity"].clone()
            articulation.write_joint_state_to_sim(joint_position, joint_velocity, env_ids=env_ids)
            # FIXME: This is not generic as it assumes PD control over the joints.
            #   This assumption does not hold for effort controlled joints.
            articulation.set_joint_position_target(joint_position, env_ids=env_ids)
            articulation.set_joint_velocity_target(joint_velocity, env_ids=env_ids)
        # deformable objects
        for asset_name, deformable_object in self._env.scene._deformable_objects.items():
            if asset_name not in state["deformable_object"]:
                continue
            asset_state = state["deformable_object"][asset_name]
            nodal_position = asset_state["nodal_position"].clone()
            if is_relative:
                nodal_position[:, :3] += self._env.scene.env_origins[env_ids]
            nodal_velocity = asset_state["nodal_velocity"].clone()
            deformable_object.write_nodal_pos_to_sim(nodal_position, env_ids=env_ids)
            deformable_object.write_nodal_velocity_to_sim(nodal_velocity, env_ids=env_ids)
        # rigid objects
        for asset_name, rigid_object in self._env.scene._rigid_objects.items():
            if asset_name not in state["rigid_object"]:
                continue
            asset_state = state["rigid_object"][asset_name]
            root_pose = asset_state["root_pose"].clone()
            if is_relative:
                root_pose[:, :3] += self._env.scene.env_origins[env_ids]
            root_velocity = asset_state["root_velocity"].clone()
            rigid_object.write_root_pose_to_sim(root_pose, env_ids=env_ids)
            rigid_object.write_root_velocity_to_sim(root_velocity, env_ids=env_ids)
        # surface grippers
        for asset_name, surface_gripper in self._env.scene._surface_grippers.items():
            asset_state = state["gripper"][asset_name]
            surface_gripper.set_grippers_command(asset_state)

        # write data to simulation to make sure initial state is set
        # this propagates the joint targets to the simulation
        self._env.scene.write_data_to_sim()


def sample_state_data_set(episode_data: dict, idx: torch.Tensor, device: torch.device) -> dict:
    """Sample state from episode data and move tensors to device in one pass."""
    result = {}
    for key, value in episode_data.items():
        if isinstance(value, dict):
            result[key] = sample_state_data_set(value, idx, device)
        elif isinstance(value, list):
            result[key] = torch.stack([value[i] for i in idx.tolist()], dim=0).to(device)
        elif isinstance(value, torch.Tensor):
            result[key] = value.index_select(0, idx.to(device=value.device, dtype=torch.long)).to(device)
        else:
            raise TypeError(f"Unsupported type in episode data: {type(value)}")
    return result


def sample_from_nested_dict(nested_dict: dict, idx: torch.Tensor) -> dict:
    """Extract elements from a nested dictionary using given indices."""
    sampled_dict = {}
    for key, value in nested_dict.items():
        if isinstance(value, dict):
            sampled_dict[key] = sample_from_nested_dict(value, idx)
        elif isinstance(value, torch.Tensor):
            sampled_dict[key] = value[idx].clone()
        else:
            raise TypeError(f"Unsupported type in nested dictionary: {type(value)}")
    return sampled_dict


def set_armature_from_sysid(env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg) -> None:
    """Set selected UR7e motor armatures [kg*m^2] from the robot's metadata.

    Args:
        env: Environment containing the robot.
        env_ids: Environments to update, or all environments when None.
        asset_cfg: Robot and joint-name selection for the calibrated motor inertia.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    metadata = utils.read_metadata_from_usd_directory(robot.cfg.spawn.usd_path)
    nominal = metadata["sysid"]["armature"]
    if len(nominal) != len(ARM_JOINT_NAMES):
        raise ValueError("Expected one calibrated armature for each UR7e arm joint.")
    joint_ids, joint_names = robot.find_joints(asset_cfg.joint_names)
    values = torch.tensor(
        [nominal[ARM_JOINT_NAMES.index(name)] for name in joint_names], device=robot.device, dtype=torch.float32
    )
    count = env.num_envs if env_ids is None else len(env_ids)
    robot.write_joint_armature_to_sim_index(armature=values.repeat(count, 1), joint_ids=joint_ids, env_ids=env_ids)
