# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2027, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset events for nist."""

from __future__ import annotations

import functools
import json
import math
import os
import torch
import yaml
from pathlib import Path
from tqdm import tqdm
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import warp as wp
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.assets import retrieve_file_path

from ...assembly_symmetry import apply, sample_pose
from ..utils.state_buffer import StateBuffer
from ..utils.state_ops import get_reset_state, reset_state_dim, set_reset_state
from ..utils.success_monitor import SuccessMonitor

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    from ..assembly_keypoints import Offset
    from ..utils import AssemblyProfileCfg

_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def invalid_asset_pair_root_pose_mask(
    first_root_pos: torch.Tensor,
    second_root_pos: torch.Tensor,
    min_separation: float,
) -> torch.Tensor:
    """Flag non-finite or implausibly co-located asset-root positions."""
    if first_root_pos.shape != second_root_pos.shape or first_root_pos.ndim != 2 or first_root_pos.shape[-1] != 3:
        raise ValueError(
            "asset root positions must both have shape [num_envs, 3], got "
            f"{tuple(first_root_pos.shape)} and {tuple(second_root_pos.shape)}."
        )
    if min_separation <= 0.0:
        raise ValueError(f"min_separation must be positive, got {min_separation}.")
    finite = torch.isfinite(first_root_pos).all(dim=-1) & torch.isfinite(second_root_pos).all(dim=-1)
    separation = torch.linalg.vector_norm(first_root_pos - second_root_pos, dim=-1)
    return ~finite | (separation < min_separation)


def validate_asset_pair_reset_readback(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_pair: tuple[str, str],
    min_separation: float,
) -> None:
    """Fail fast when a reset reads back non-finite or co-located asset roots."""
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    first_name, second_name = asset_pair
    first_pos = wp.to_torch(env.scene[first_name].data.root_pos_w)[env_ids]
    second_pos = wp.to_torch(env.scene[second_name].data.root_pos_w)[env_ids]
    invalid = invalid_asset_pair_root_pose_mask(first_pos, second_pos, min_separation)
    if not invalid.any():
        return

    invalid_ids = env_ids[invalid]
    separation = torch.linalg.vector_norm(first_pos - second_pos, dim=-1)
    sample_ids = invalid_ids[:8].detach().cpu().tolist()
    sample_separation = separation[invalid][:8].detach().cpu().tolist()
    raise RuntimeError(
        "reset readback validation failed for asset pair "
        f"{asset_pair}: {invalid_ids.numel()}/{env_ids.numel()} environments have non-finite roots or root "
        f"separation < {min_separation} m; sample env_ids={sample_ids}, separations={sample_separation}."
    )


def reset_object_pose_uniform(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    support_cfg: SceneEntityCfg,
    pose_range: dict[str, tuple[float, float]],
    bottom_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    symmetry_id: str | None = None,
) -> None:
    """Sample a world-axis pose relative to the support position.

    Subtract bottom_offset to place the object flush on the support; use xyzw quaternions.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    asset = env.scene[asset_cfg.name]
    support = env.scene[support_cfg.name]

    ranges = torch.tensor([pose_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device)
    samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=env.device)

    support_pos = wp.to_torch(support.data.root_pos_w)[env_ids]
    bottom = torch.tensor(bottom_offset, device=env.device)
    positions = support_pos + samples[:, 0:3] - bottom
    orientations = math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])
    if symmetry_id is not None:
        positions, orientations = sample_pose(positions, orientations, symmetry_id)

    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


_PROFILE_CACHE: dict[int, object] = {}


def reset_held_asset_on_fixed_asset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    assembly_profile: AssemblyProfileCfg,
    held_asset_align_offset: Offset,
    assembly_fraction_range: tuple[float, float],
    fixed_asset_cfg: SceneEntityCfg,
    held_asset_cfg: SceneEntityCfg,
    symmetry_id: str | None = None,
) -> None:
    """Place the held object along its assembly profile after resetting the fixed asset.

    Fractions sample uniformly from assembly_fraction_range; zero is fully assembled.
    Compose the sampled mating pose onto the fixed root, then subtract the held
    alignment offset. Sample an equivalent pose under the held asset's symmetry group.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    profile = _PROFILE_CACHE.get(id(assembly_profile))
    if profile is None:
        profile = assembly_profile.class_type(assembly_profile)
        _PROFILE_CACHE[id(assembly_profile)] = profile

    fixed_asset = env.scene[fixed_asset_cfg.name]
    held_asset = env.scene[held_asset_cfg.name]

    pos_offset, quat_offset = profile.sample(assembly_fraction_range, len(env_ids), env.device)
    fixed_pos = wp.to_torch(fixed_asset.data.root_pos_w)[env_ids]
    fixed_quat = wp.to_torch(fixed_asset.data.root_quat_w)[env_ids]
    pos, quat = math_utils.combine_frame_transforms(fixed_pos, fixed_quat, pos_offset, quat_offset)
    pose = torch.cat(held_asset_align_offset.subtract(pos, quat), dim=1)

    if symmetry_id is not None:
        pos, quat = sample_pose(pose[:, :3], pose[:, 3:7], symmetry_id)
        pose = torch.cat((pos, quat), dim=-1)

    held_asset.write_root_pose_to_sim(pose, env_ids=env_ids)
    held_asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


class reset_ee_pose_uniform(ManagerTermBase):
    """Use damped-least-squares IK to reach a sampled end-effector pose.

    Position is a world-axis offset from the robot base or optional anchor frame.
    Orientation is world-frame roll/pitch/yaw; robot_ik_cfg selects joints and body.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        robot_ik_cfg: SceneEntityCfg = cfg.params["robot_ik_cfg"]
        pose_range: dict[str, tuple[float, float]] = cfg.params["pose_range"]
        anchor_cfg: SceneEntityCfg | None = cfg.params.get("anchor_cfg")

        self.ranges = torch.tensor([pose_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device)
        self.robot: Articulation = env.scene[robot_ik_cfg.name]
        self.joint_ids = robot_ik_cfg.joint_ids
        # Anchor for the target position (None -> robot base).
        self.anchor_asset = env.scene[anchor_cfg.name] if anchor_cfg is not None else None
        self.anchor_offset: Offset | None = cfg.params.get("anchor_offset")

        self._solver_cfg = DifferentialInverseKinematicsActionCfg(
            asset_name=robot_ik_cfg.name,
            joint_names=robot_ik_cfg.joint_names,  # type: ignore
            body_name=robot_ik_cfg.body_names,  # type: ignore
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            scale=1.0,
        )
        self.solver: DifferentialInverseKinematicsAction | None = None

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        robot_ik_cfg: SceneEntityCfg,
        pose_range: dict[str, tuple[float, float]],
        anchor_cfg: SceneEntityCfg | None = None,
        anchor_offset: Offset | None = None,
        ik_iterations: int = 10,
    ) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if self.solver is None:
            self.solver = self._solver_cfg.class_type(self._solver_cfg, env)

        # Seed every candidate independently; collection retries must not inherit the previous IK solution.
        nominal = wp.to_torch(self.robot.data.default_joint_pos)[env_ids][:, self.joint_ids]
        self.robot.write_joint_position_to_sim(position=nominal, joint_ids=self.joint_ids, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(
            velocity=torch.zeros_like(nominal), joint_ids=self.joint_ids, env_ids=env_ids
        )

        samples = math_utils.sample_uniform(self.ranges[:, 0], self.ranges[:, 1], (len(env_ids), 6), device=env.device)
        # Robot base frame -- used to convert the world target into base frame for IK.
        root_pos = wp.to_torch(self.robot.data.root_link_pos_w)[env_ids]
        root_quat = wp.to_torch(self.robot.data.root_link_quat_w)[env_ids]
        # Position anchor: robot base, or another asset's offset (e.g. rod grasp point).
        if self.anchor_asset is None:
            anchor_pos = root_pos
        elif self.anchor_offset is not None:
            anchor_pos = self.anchor_offset.apply(self.anchor_asset)[0][env_ids]
        else:
            anchor_pos = wp.to_torch(self.anchor_asset.data.root_pos_w)[env_ids]
        pos_w = anchor_pos + samples[:, 0:3]
        quat_w = math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5])

        pos_b, quat_b = self.solver._compute_frame_pose()
        pos_b[env_ids], quat_b[env_ids] = math_utils.subtract_frame_transforms(root_pos, root_quat, pos_w, quat_w)
        self.solver.process_actions(torch.cat([pos_b, quat_b], dim=1))

        limits = wp.to_torch(self.robot.data.joint_pos_limits)[env_ids][:, self.joint_ids]
        for _ in range(ik_iterations):
            self.solver.apply_actions()
            joint_pos = wp.to_torch(self.robot.data.joint_pos)[env_ids]
            joint_pos_target = wp.to_torch(self.robot.data.joint_pos_target)[env_ids]
            delta_joint_pos = 0.25 * (joint_pos_target - joint_pos)
            self.robot.write_joint_position_to_sim(
                position=torch.clamp((delta_joint_pos + joint_pos)[:, self.joint_ids], limits[..., 0], limits[..., 1]),
                joint_ids=self.joint_ids,
                env_ids=env_ids,  # type: ignore
            )
        # Refresh the jacobian view for the next solve.
        self.solver._compute_frame_jacobian()


def grasp_held_asset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    robot_cfg: SceneEntityCfg,
    gripper_coupling: dict[str, float],
    theta_range: tuple[float, float] | None = None,
) -> None:
    """Set all coupled gripper joints together to preserve the closed-loop linkage.

    Sample the driver aperture uniformly within the driver limits.
    Optional theta_range narrows initialization to the object-specific contact aperture,
    intersected with driver limits. All coupled joints retain their native signs.
    """
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    robot: Articulation = env.scene[robot_cfg.name]
    names = list(gripper_coupling.keys())
    joint_ids = [robot.joint_names.index(n) for n in names]
    signs = torch.tensor([gripper_coupling[n] for n in names], device=env.device)

    driver_limits = wp.to_torch(robot.data.joint_pos_limits)[0, joint_ids[0]]
    lo, hi = driver_limits[0].item(), driver_limits[1].item()
    if theta_range is not None:
        if len(theta_range) != 2 or not all(math.isfinite(float(v)) for v in theta_range):
            raise ValueError("theta_range must contain two finite angles")
        lo, hi = max(lo, float(theta_range[0])), min(hi, float(theta_range[1]))
        if hi < lo:
            raise ValueError(f"theta_range {theta_range} is reversed or outside driver limits")

    theta = torch.rand(len(env_ids), device=env.device) * (hi - lo) + lo

    targets = theta.unsqueeze(1) * signs.unsqueeze(0)
    robot.write_joint_position_to_sim(position=targets, joint_ids=joint_ids, env_ids=env_ids)  # type: ignore


def reset_held_asset_in_gripper(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    holding_body_cfg: SceneEntityCfg,
    held_asset_cfg: SceneEntityCfg,
    held_asset_graspable_offset: Offset,
    gripper_grasp_offset: Offset,
    held_asset_inhand_range: dict[str, tuple[float, float]] | None = None,
    symmetry_id: str | None = None,
) -> None:
    """Place the held grasp frame at the TCP with optional in-hand pose jitter."""
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    robot = env.scene[holding_body_cfg.name]
    held = env.scene[held_asset_cfg.name]
    n = len(env_ids)

    ee_pos = wp.to_torch(robot.data.body_link_pos_w)[env_ids, holding_body_cfg.body_ids].view(-1, 3)
    ee_quat = wp.to_torch(robot.data.body_link_quat_w)[env_ids, holding_body_cfg.body_ids].view(-1, 4)
    grasp_quat = gripper_grasp_offset.quat_t(env.device).expand(n, -1)
    # rod root such that its grasp point sits at the TCP with the aligned orientation.
    pos, quat = held_asset_graspable_offset.subtract(ee_pos, math_utils.quat_mul(ee_quat, grasp_quat))

    rng = held_asset_inhand_range or {}
    ranges = torch.tensor([rng.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=env.device)
    samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (n, 6), device=env.device)
    pos = pos + samples[:, 0:3]
    quat = math_utils.quat_mul(quat, math_utils.quat_from_euler_xyz(samples[:, 3], samples[:, 4], samples[:, 5]))
    if symmetry_id is not None:
        grasp_offset = held_asset_graspable_offset.pos_t(env.device).expand(n, -1)
        grasp_pos = pos + apply(quat, grasp_offset)
        _, quat = sample_pose(pos, quat, symmetry_id)
        pos = grasp_pos - apply(quat, grasp_offset)

    held.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    held.write_root_velocity_to_sim(torch.zeros((n, 6), device=env.device), env_ids=env_ids)


def beta_sampling_probs(
    success_rates: torch.Tensor,
    target: float = 0.5,
    kappa: float = 1.0,
    temperature: float = 2.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Weight success rates near target using a Beta kernel.

    kappa controls concentration, temperature controls softmax sharpness, and eps
    regularizes endpoint powers and logarithms.
    """
    t = max(0.0, min(1.0, target))
    k = max(0.0, kappa)
    a = 1.0 + k * t
    b = 1.0 + k * (1.0 - t)
    w = ((success_rates + eps).pow(a - 1.0) * (1.0 - success_rates + eps).pow(b - 1.0)).clamp_min(eps)
    return torch.softmax(torch.log(w + eps) / max(1.0, temperature), dim=0)


class reset_strategy_chooser(ManagerTermBase):
    """Sample one reset strategy uniformly per environment and execute its event chain."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.strategies: dict[str, list] = cfg.params["strategies"]
        self.names = list(self.strategies.keys())
        probs = torch.full((len(self.names),), 1.0 / len(self.names), device=env.device, dtype=torch.float32)
        self.probs = probs / probs.sum()
        self.term_samples = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor, strategies: dict) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        n = len(env_ids)
        if n == 0:
            return

        choice = torch.multinomial(self.probs, n, replacement=True)
        self.term_samples[env_ids] = choice
        for i, name in enumerate(self.names):
            sub_ids = env_ids[choice == i]
            if sub_ids.numel() == 0:
                continue
            for term in self.strategies[name]:
                term.func(env, sub_ids, **term.params)


class reset_accumulator(ManagerTermBase):
    """Collect collision-free grasped states, then sample them on subsequent resets.

    Store states relative to environment origins, tagged by reset strategy. SGS
    weights individual states by success; disabling SGS samples uniformly.
    Per-state success averages also drive the gravity curriculum.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Instantiate each acceptance condition (CollisionAnalyzerCfg -> analyzer).
        self.acceptance_conditions = dict(cfg.params.get("acceptance_conditions", {}))
        for key, val in self.acceptance_conditions.items():
            if hasattr(val, "class_type"):
                self.acceptance_conditions[key] = val.class_type(val, env)

        self.reset_assets: list[str] = cfg.params.get("reset_assets", [])
        self.readback_asset_pair: tuple[str, str] | None = cfg.params.get("readback_asset_pair")
        self.readback_min_separation: float = float(cfg.params.get("readback_min_separation", 0.0))
        if self.readback_asset_pair is not None:
            if len(self.readback_asset_pair) != 2:
                raise ValueError(
                    f"readback_asset_pair must contain exactly two asset names, got {self.readback_asset_pair}."
                )
            if self.readback_min_separation <= 0.0:
                raise ValueError(
                    "readback_min_separation must be positive when readback_asset_pair is configured, got "
                    f"{self.readback_min_separation}."
                )
        # The solver does not exist yet when event terms are built, so simulation state cannot be read here.
        state_dim = reset_state_dim(env, self.reset_assets)
        buffer_size: int = cfg.params.get("buffer_size", 4096)
        self.buffer = StateBuffer(buffer_size, state_dim, env.device)
        self.buffer_size = buffer_size
        self.precollecting_phase = True
        self.precollect_load_path: str = cfg.params.get("precollect_load_path", "") or ""
        self.precollect_save_path: str = cfg.params.get("precollect_save_path", "") or ""
        self.precollect_max_stalled_batches = int(cfg.params.get("precollect_max_stalled_batches", 1000))
        if self.precollect_max_stalled_batches <= 0:
            raise ValueError("precollect_max_stalled_batches must be positive")
        self.balanced: bool = bool(cfg.params.get("balanced", False))

        # SGS state.
        self.sgs: bool = bool(cfg.params.get("sgs", True))
        self.sgs_target: float = cfg.params.get("sgs_target", 0.5)
        self.sgs_eps: float = float(cfg.params.get("sgs_eps", 1e-4))
        self.monitor_history_len: int = int(cfg.params.get("monitor_history_len", 100))

        chooser = cfg.params["reset_term"].func
        self.names: list[str] = list(chooser.names)
        num_tags = len(self.names)

        self.success_rate = torch.full((buffer_size,), float(self.sgs_target), device=env.device)
        self.success_monitor = SuccessMonitor(
            num_slots=buffer_size,
            history_len=self.monitor_history_len,
            device=env.device,
            success_rate=self.success_rate,
        )
        self.sampled_slots = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        # Reset family of each environment's current episode (read by DAgger's per-family metrics).
        self.sampled_tags = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.last_sampling_probs = torch.ones(buffer_size, device=env.device) / buffer_size
        # (slots, strategies) membership of the filled bank, built on the first reset after collection.
        self._tag_membership: torch.Tensor | None = None

        # Per-tag quotas for balanced precollection (even split, remainder to first tags).
        base = buffer_size // num_tags
        self._tag_quotas = torch.full((num_tags,), base, dtype=torch.long, device=env.device)
        self._tag_quotas[: buffer_size - base * num_tags] += 1

    def _precollect(self, env: ManagerBasedRLEnv, reset_term: EventTermCfg) -> None:
        """Fill the buffer with validated, tagged candidate states over all envs."""
        all_ids = torch.arange(env.num_envs, device=env.device)
        self.buffer.set_tag_names(reset_term.func.names)
        pbar = tqdm(total=self.buffer.max_size, desc="reset_accumulator")
        stalled_batches = 0
        rejected = {
            name: torch.zeros(len(reset_term.func.names), dtype=torch.long, device=env.device)
            for name in self.acceptance_conditions
        }
        while not self.buffer.is_full:
            prev = len(self.buffer)
            # Generate fresh candidates (chooser -> strategy chains incl. gripper close).
            reset_term.func(env, all_ids, **reset_term.params)
            if self.readback_asset_pair is not None:
                validate_asset_pair_reset_readback(env, all_ids, self.readback_asset_pair, self.readback_min_separation)
            # AND together every acceptance condition's bool mask.
            valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            candidate_tags = reset_term.func.term_samples[all_ids]
            for name, analyzer in self.acceptance_conditions.items():
                accepted = analyzer(env, all_ids)
                rejected[name] += torch.bincount(candidate_tags[~accepted], minlength=len(reset_term.func.names))
                valid &= accepted
            valid_ids = all_ids[valid]
            if valid_ids.numel() > 0:
                tags = reset_term.func.term_samples[all_ids][valid]
                states = get_reset_state(env, valid_ids, self.reset_assets, is_relative=True)
                # Balanced: keep only up to each tag's remaining quota.
                if self.balanced:
                    counts = torch.bincount(
                        self.buffer.tags[: len(self.buffer)].clamp_min(0), minlength=len(self.names)
                    )
                    remaining = (self._tag_quotas - counts).clamp_min(0)
                    keep = torch.zeros(tags.numel(), dtype=torch.bool, device=env.device)
                    for t in range(len(self.names)):
                        pos = (tags == t).nonzero(as_tuple=True)[0]
                        n_keep = min(int(remaining[t].item()), pos.numel())
                        if n_keep > 0:
                            keep[pos[:n_keep]] = True
                    states, tags = states[keep], tags[keep]
                start, n = self.buffer.add(states)
                if n > 0:
                    slot_idx = torch.arange(start, start + n, device=env.device)
                    self.buffer.set_tags(slot_idx, tags[:n])
            pbar.update(len(self.buffer) - prev)
            stalled_batches = stalled_batches + 1 if len(self.buffer) == prev else 0
            if stalled_batches >= self.precollect_max_stalled_batches:
                counts = torch.bincount(self.buffer.tags[: len(self.buffer)], minlength=len(reset_term.func.names))
                report = {
                    "accepted_per_family": dict(zip(reset_term.func.names, counts.tolist())),
                    "rejections_by_condition": {
                        name: dict(zip(reset_term.func.names, values.tolist())) for name, values in rejected.items()
                    },
                    "consecutive_stalled_batches": stalled_batches,
                    "incomplete": True,
                }
                if self.precollect_save_path:
                    partial = Path(self.precollect_save_path + ".partial.pt")
                    self.buffer.save(str(partial))
                    partial.with_suffix(partial.suffix + ".json").write_text(json.dumps(report, indent=2))
                pbar.close()
                raise RuntimeError(f"Reset precollection stalled; no acceptance criteria relaxed: {report}")
        pbar.close()
        self.precollecting_phase = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        reset_term: EventTermCfg,
        reset_assets: list[str] = [],
        acceptance_conditions: dict | None = None,
        buffer_size: int = 4096,
        balanced: bool = False,
        sgs: bool = True,
        sgs_target: float = 0.5,
        sgs_kappa: float = 1.0,
        sgs_temperature: float = 2.0,
        sgs_eps: float = 1e-4,
        monitor_history_len: int = 100,
        success_term: str = "success",
        precollect_load_path: str = "",
        precollect_save_path: str = "",
        precollect_max_stalled_batches: int = 1000,
        readback_asset_pair: tuple[str, str] | None = None,
        readback_min_separation: float = 0.0,
    ) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if self.precollecting_phase:
            if self.precollect_load_path and os.path.exists(self.precollect_load_path):
                self.buffer.load(self.precollect_load_path)
                self.buffer.set_tag_names(reset_term.func.names)
                self.precollecting_phase = False
                print(
                    f"[reset_accumulator] loaded {len(self.buffer)} states from "
                    f"{self.precollect_load_path} (skipped runtime precollect)"
                )
            else:
                self._precollect(env, reset_term)
                if self.precollect_save_path:
                    self.buffer.save(self.precollect_save_path)
                    print(f"[reset_accumulator] saved {len(self.buffer)} states to {self.precollect_save_path}")

        if env_ids.numel() == 0:
            return

        try:
            succ = env.termination_manager.get_term(success_term)[env_ids].float()
        except Exception:
            succ = None

        if succ is not None:
            prev_slots = self.sampled_slots[env_ids]
            valid = prev_slots >= 0  # skip envs that haven't sampled yet
            if valid.any():
                self.success_monitor.success_update(prev_slots[valid], succ[valid])

        if self.sgs:
            probs = beta_sampling_probs(self.success_rate, sgs_target, sgs_kappa, sgs_temperature, self.sgs_eps)
        else:
            probs = torch.ones(self.buffer_size, device=env.device) / self.buffer_size
        self.last_sampling_probs = probs

        # Log per-strategy aggregates.
        log = env.extras.setdefault("log", {}) if hasattr(env, "extras") else None
        if log is not None:
            if self._tag_membership is None:
                tags = self.buffer.tags
                membership = torch.nn.functional.one_hot(tags.clamp_min(0), len(self.names)) * (tags >= 0).unsqueeze(1)
                self._tag_membership = membership.to(probs.dtype)
                self._logged_tags = [(i, name) for i, name in enumerate(self.names) if membership[:, i].any()]
            counts = self._tag_membership.sum(dim=0).clamp_min(1.0)
            success_rate = (self.success_rate @ self._tag_membership) / counts
            prob = probs @ self._tag_membership
            for i, name in self._logged_tags:
                log[f"SGS/success_rate/{name}"] = success_rate[i]
                log[f"SGS/prob/{name}"] = prob[i]

        slot_idx = torch.multinomial(probs, len(env_ids), replacement=True)
        self.sampled_slots[env_ids] = slot_idx
        self.sampled_tags[env_ids] = self.buffer.tags[slot_idx]
        states = self.buffer.sample(slot_idx)
        set_reset_state(env, states, env_ids, reset_assets, is_relative=True)

        if self.readback_asset_pair is not None:
            validate_asset_pair_reset_readback(env, env_ids, self.readback_asset_pair, self.readback_min_separation)


@functools.lru_cache(maxsize=4)
def _read_sysid(usd_path: str) -> dict:
    """Load the per-joint ``sysid`` block from ``metadata.yaml`` next to the USD."""
    meta_path = os.path.join(os.path.dirname(usd_path), "metadata.yaml")
    with open(retrieve_file_path(meta_path)) as f:
        return yaml.safe_load(f)["sysid"]


class randomize_arm_from_sysid(ManagerTermBase):
    """Randomize arm joint dynamics around the sysid nominals.

    Reads per-joint ``armature`` / ``static_friction`` / ``dynamic_ratio`` /
    ``viscous_friction`` from the robot USD's ``metadata.yaml`` and writes
    ``nominal * U(scale_range)`` per env per joint each reset. Newton uses the
    randomized sliding torque (static times dynamic ratio) as its single Coulomb
    loss; the separate static breakaway threshold is not reproduced. Viscous
    damping and armature retain their calibrated values.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self.joint_ids = self.robot.find_joints(cfg.params["joint_names"])[0]
        self.actuator_name: str = cfg.params["actuator_name"]
        sysid = _read_sysid(self.robot.cfg.spawn.usd_path)
        dev = self.robot.device
        self._armature = torch.tensor(sysid["armature"], device=dev, dtype=torch.float32)
        self._static_friction = torch.tensor(sysid["static_friction"], device=dev, dtype=torch.float32)
        self._dynamic_ratio = torch.tensor(sysid["dynamic_ratio"], device=dev, dtype=torch.float32)
        self._viscous_friction = torch.tensor(sysid["viscous_friction"], device=dev, dtype=torch.float32)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg,
        joint_names: list[str],
        actuator_name: str,
        scale_range: tuple[float, float] = (0.8, 1.2),
    ):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        dev = self.robot.device
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=dev)
        n, nj = len(env_ids), len(self.joint_ids)
        lo, hi = scale_range

        def _s(nominal: torch.Tensor) -> torch.Tensor:
            return nominal * (lo + torch.rand(n, nj, device=dev) * (hi - lo))

        sfric = _s(self._static_friction)
        self.robot.write_joint_armature_to_sim(_s(self._armature), joint_ids=self.joint_ids, env_ids=env_ids)
        self.robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=torch.minimum(_s(self._dynamic_ratio) * sfric, sfric),
            joint_viscous_friction_coeff=_s(self._viscous_friction),
            joint_ids=self.joint_ids,
            env_ids=env_ids,
        )


def match_friction(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg, source_cfg: SceneEntityCfg
) -> None:
    """Give an asset the friction drawn for another one, since a MuJoCo contact uses the higher of its two values."""
    from newton import ModelFlags

    manager = env.sim.backend_manager
    mu, source = (
        wp.to_torch(env.scene[cfg.name].root_view.get_attribute("shape_material_mu", manager.backend.model)[:, 0])
        for cfg in (asset_cfg, source_cfg)
    )
    source[:] = source[:, :1].clone()
    mu[:] = source[:, :1]
    manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


class randomize_rel_cartesian_osc_gains(ManagerTermBase):
    """Randomize the RelCartesianOSC action's Kp/Kd around its defaults.

    Scales the action's default Kp and damping ratio by ``U(scale_range)`` (XYZ and
    RPY independently) each reset; ``Kd = 2*sqrt(Kp)*damping_ratio``.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._action_name: str = cfg.params["action_name"]

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        action_name: str,
        scale_range: tuple[float, float] = (0.8, 1.2),
    ):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        term = env.action_manager._terms.get(action_name)
        dev = env.device
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=dev)
        n = len(env_ids)
        lo, hi = scale_range

        def _u():
            return lo + torch.rand(n, 1, device=dev) * (hi - lo)

        kp = term._kp_default.unsqueeze(0).repeat(n, 1)
        kp[:, :3] *= _u()
        kp[:, 3:] *= _u()
        dr = term._damping_ratio_default.unsqueeze(0).repeat(n, 1)
        dr[:, :3] *= _u()
        dr[:, 3:] *= _u()
        term._kp[env_ids] = kp
        term._kd[env_ids] = 2.0 * torch.sqrt(kp) * dr
