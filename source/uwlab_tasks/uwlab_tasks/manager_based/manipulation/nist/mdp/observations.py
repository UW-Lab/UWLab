# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Frame-relative poses and point-cloud observations."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import warp as wp
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from ..utils import mesh_ops as _mesh_ops

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg


def time_left(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Episode fraction remaining in [0, 1], shaped [num_envs, 1]."""
    return (1.0 - env.episode_length_buf / env.max_episode_length).view(env.num_envs, -1)


def target_asset_pose_in_root_asset_frame(
    env: ManagerBasedEnv,
    target_asset_cfg: SceneEntityCfg,
    root_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    rotation_repr: str = "quat",
) -> torch.Tensor:
    """Pose of ``target_asset`` expressed in ``root_asset``'s body frame.

    Args:
        target_asset_cfg: Scene entity whose pose is observed.
        root_asset_cfg: Scene entity providing the reference frame.
        rotation_repr: ``"quat"`` (xyzw) or ``"axis_angle"``.
    """
    target_asset: RigidObject | Articulation = env.scene[target_asset_cfg.name]
    root_asset: RigidObject | Articulation = env.scene[root_asset_cfg.name]

    target_body_idx = 0 if isinstance(target_asset_cfg.body_ids, slice) else target_asset_cfg.body_ids
    root_body_idx = 0 if isinstance(root_asset_cfg.body_ids, slice) else root_asset_cfg.body_ids

    # ``body_link_*`` are warp arrays in this backend; convert before fancy indexing.
    target_pos = wp.to_torch(target_asset.data.body_link_pos_w)[:, target_body_idx].view(-1, 3)
    target_quat = wp.to_torch(target_asset.data.body_link_quat_w)[:, target_body_idx].view(-1, 4)
    root_pos = wp.to_torch(root_asset.data.body_link_pos_w)[:, root_body_idx].view(-1, 3)
    root_quat = wp.to_torch(root_asset.data.body_link_quat_w)[:, root_body_idx].view(-1, 4)

    target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(root_pos, root_quat, target_pos, target_quat)

    if rotation_repr == "axis_angle":
        return torch.cat([target_pos_b, math_utils.axis_angle_from_quat(target_quat_b)], dim=1)
    if rotation_repr == "quat":
        return torch.cat([target_pos_b, target_quat_b], dim=1)
    raise ValueError(f"Invalid rotation_repr: {rotation_repr}. Must be one of: 'quat', 'axis_angle'")


class ScenePointCloud(ManagerTermBase):
    """Sample collision geometry once and transform points using current body poses.

    Return flattened [num_envs, sum(budget) * 3] points. The budget covers robot,
    held object and board. frame_body selects a robot link; otherwise use the base.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from isaaclab.sim.utils import get_first_matching_child_prim
        from pxr import UsdPhysics

        p = cfg.params
        device = env.device
        robot_cfg = p.get("robot_cfg", SceneEntityCfg("robot"))
        self.robot: Articulation = env.scene[robot_cfg.name]
        self.rod: RigidObject = env.scene[p.get("rod_cfg", SceneEntityCfg("rod")).name]
        self.board: RigidObject = env.scene[p.get("board_cfg", SceneEntityCfg("nistboard")).name]
        n_robot, n_rod, n_board = p.get("budget", (128, 64, 320))
        seed = p.get("seed", 42)
        frame_body = p.get("frame_body") or None  # "" (cfg sentinel) -> None -> robot base frame
        self._frame_body_idx: int | None = None if frame_body is None else self.robot.body_names.index(frame_body)

        body_names = (
            self.robot.body_names
            if robot_cfg.body_names is None
            else [self.robot.body_names[i] for i in robot_cfg.body_ids]
        )
        per_body = max(2, 2 * (-(-n_robot // max(1, len(body_names)))))  # 2x ceil (oversample)
        chunks: list[torch.Tensor] = []  # one (per_body, 3) per body that has geometry
        chunk_body_ids: list[int] = []
        for bn in body_names:
            prim = get_first_matching_child_prim(
                self.robot.cfg.prim_path.replace("env_[^/]+", "env_0", 1).replace(".*", "0", 1),
                predicate=lambda pr, _bn=bn: pr.GetName() == _bn and pr.HasAPI(UsdPhysics.RigidBodyAPI),
            )
            if prim is None:
                continue
            lp = _mesh_ops.sample_object_point_cloud(
                num_envs=env.num_envs,
                num_points=per_body,
                prim_path_pattern=str(prim.GetPath()).replace("env_0", "env_.*", 1),
                device=str(device),
                seed=seed,
            )
            if lp is None:
                continue
            chunks.append(lp[0])  # (per_body, 3) — env-replicated canonical
            chunk_body_ids.append(self.robot.body_names.index(bn))
        # balanced allocation: ~n_robot / K points per body (remainder to first bodies)
        k = max(1, len(chunks))
        base, rem = n_robot // k, n_robot % k
        sel_local: list[torch.Tensor] = []
        sel_ids: list[int] = []
        for j, (chunk, bid) in enumerate(zip(chunks, chunk_body_ids)):
            take = min(chunk.shape[0], base + (1 if j < rem else 0))
            sel_local.append(chunk[:take])
            sel_ids += [bid] * take
        self._robot_local = torch.cat(sel_local, dim=0).to(device)  # (R, 3), R ≈ n_robot
        self._robot_body_ids = torch.tensor(sel_ids, dtype=torch.long, device=device)

        self._rod_local = _mesh_ops.sample_object_point_cloud(
            env.num_envs, n_rod, self.rod.cfg.prim_path, device=str(device), seed=seed
        )[0].to(
            device
        )  # (n_rod, 3)
        self._board_local = _mesh_ops.sample_object_point_cloud(
            env.num_envs, n_board, self.board.cfg.prim_path, device=str(device), seed=seed
        )[0].to(
            device
        )  # (n_board, 3)

        # actual point count (robot count may be < n_robot); obs dim is fixed to this.
        self.num_points = self._robot_local.shape[0] + self._rod_local.shape[0] + self._board_local.shape[0]

    def __call__(
        self,
        env: ManagerBasedEnv,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        rod_cfg: SceneEntityCfg = SceneEntityCfg("rod"),
        board_cfg: SceneEntityCfg = SceneEntityCfg("nistboard"),
        budget: tuple[int, int, int] = (128, 64, 320),
        seed: int = 42,
        frame_body: str | None = "",
    ) -> torch.Tensor:
        n = env.num_envs

        def _to_world_root(local: torch.Tensor, asset: RigidObject) -> torch.Tensor:
            # local: (P, 3) in asset root frame -> world: (n, P, 3)
            pos = wp.to_torch(asset.data.root_pos_w).view(n, 1, 3)
            quat = wp.to_torch(asset.data.root_quat_w).view(n, 1, 4).expand(-1, local.shape[0], -1)
            return math_utils.quat_apply(quat, local.unsqueeze(0).expand(n, -1, -1)) + pos

        # robot points: per-point body pose (gather over bodies)
        body_pos = wp.to_torch(self.robot.data.body_link_pos_w)  # (n, B, 3)
        body_quat = wp.to_torch(self.robot.data.body_link_quat_w)  # (n, B, 4)
        idx = self._robot_body_ids
        pos_pt = body_pos[:, idx]  # (n, n_robot, 3)
        quat_pt = body_quat[:, idx]  # (n, n_robot, 4)
        robot_w = math_utils.quat_apply(quat_pt, self._robot_local.unsqueeze(0).expand(n, -1, -1)) + pos_pt

        pts_w = torch.cat(
            [robot_w, _to_world_root(self._rod_local, self.rod), _to_world_root(self._board_local, self.board)], dim=1
        )

        if self._frame_body_idx is None:
            base_pos = wp.to_torch(self.robot.data.root_pos_w).view(n, 1, 3)
            base_quat_inv = math_utils.quat_inv(wp.to_torch(self.robot.data.root_quat_w))
        else:
            base_pos = body_pos[:, self._frame_body_idx].view(n, 1, 3)
            base_quat_inv = math_utils.quat_inv(body_quat[:, self._frame_body_idx])
        base_quat_inv = base_quat_inv.view(n, 1, 4).expand(-1, self.num_points, -1)
        pts_b = math_utils.quat_apply(base_quat_inv, pts_w - base_pos)
        return pts_b.reshape(n, -1)
