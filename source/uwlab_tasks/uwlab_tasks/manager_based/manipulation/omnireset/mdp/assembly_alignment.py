# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from ...assembly_symmetry import assembly_errors
from ..assembly_keypoints import Offset
from . import utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject


def read_success_thresholds(usd_path: str) -> tuple[float, float, float | None]:
    """Position [m], tilt [rad] and yaw [rad] limits of a receptive asset; a yaw of None is not checked."""
    thresholds = utils.read_metadata_from_usd_directory(usd_path).get("success_thresholds") or {}
    missing = {"position", "orientation", "yaw"} - thresholds.keys()
    if missing:
        raise ValueError(
            f"success_thresholds next to {usd_path} is missing {sorted(missing)}; set yaw to a limit in radians, or to"
            " 'free' if every yaw is a correct assembly"
        )
    yaw = thresholds["yaw"]
    return float(thresholds["position"]), float(thresholds["orientation"]), None if yaw == "free" else float(yaw)


class AssemblyAlignment:
    """Alignment of an insertive asset with its assembled pose, shared by rewards, metrics and reset filters."""

    def __init__(
        self,
        insertive_asset: Articulation | RigidObject,
        receptive_asset: Articulation | RigidObject,
        threshold_scale: float = 1.0,
    ):
        self.insertive_asset = insertive_asset
        self.receptive_asset = receptive_asset
        self.insertive_usd_path: str = insertive_asset.cfg.spawn.usd_path
        receptive_usd_path: str = receptive_asset.cfg.spawn.usd_path
        self.insertive_asset_offset = self._assembled_offset(self.insertive_usd_path)
        self.receptive_asset_offset = self._assembled_offset(receptive_usd_path)
        position, orientation, yaw = read_success_thresholds(receptive_usd_path)
        self.position_threshold = position * threshold_scale
        self.orientation_threshold = orientation * threshold_scale
        self.yaw_threshold = None if yaw is None else yaw * threshold_scale

    @staticmethod
    def _assembled_offset(usd_path: str) -> Offset:
        offset = utils.read_metadata_from_usd_directory(usd_path)["assembled_offset"]
        return Offset(pos=tuple(offset["pos"]), quat=tuple(offset["quat"]))

    def compute(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return position error [m], rotation error [rad], position aligned and rotation aligned."""
        target_pos, target_quat = self.receptive_asset_offset.apply(self.receptive_asset)
        pos = self.insertive_asset.data.root_pos_w.torch
        quat = self.insertive_asset.data.root_quat_w.torch
        distance, tilt, yaw = assembly_errors(
            pos,
            quat,
            pos.new_tensor(self.insertive_asset_offset.pos).expand_as(pos),
            quat.new_tensor(self.insertive_asset_offset.quat).expand_as(quat),
            target_pos,
            target_quat,
            self.insertive_usd_path,
        )
        rotation, rotation_aligned = tilt, tilt < self.orientation_threshold
        if self.yaw_threshold is not None:
            rotation, rotation_aligned = tilt + yaw, rotation_aligned & (yaw < self.yaw_threshold)
        return distance, rotation, distance < self.position_threshold, rotation_aligned
