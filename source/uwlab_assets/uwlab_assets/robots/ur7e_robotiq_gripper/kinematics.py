# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Calibrated kinematics for UR7e.

Contains the analytical FK and Jacobian (batched PyTorch). Calibrated joint parameters are
loaded lazily from the ``metadata.yaml`` next to a robot USD (via :func:`_load_calibration`);
by default the OmniReset UR7e asset, or the calibrated asset passed as ``usd_path``.

All functions operate on the 6 arm joints only and output in the REP-103
base_link frame (180 deg Z rotation from base_link_inertia).
"""

import functools
import os
import tempfile
import torch
import yaml

from isaaclab.utils.assets import retrieve_file_path

# ============================================================================
# Constants
# ============================================================================

ARM_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
EE_BODY_NAME = "wrist_3_link"
NUM_ARM_JOINTS = 6

# 180 deg rotation around Z-axis (base_link_inertia -> base_link conversion)
R_180Z = torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=torch.float32)


# ============================================================================
# Lazy-loaded calibration data (from metadata.yaml next to the robot USD)
# ============================================================================


@functools.cache
def _load_calibration(usd_path: str | None = None) -> dict[str, torch.Tensor]:
    """Download (once per asset) and parse calibrated kinematics from the robot metadata.

    Args:
        usd_path: Robot USD whose directory holds ``metadata.yaml``. Defaults to the OmniReset UR7e asset.
    """
    if usd_path is None:
        from .ur7e_robotiq_2f85_gripper import UR7E_ARTICULATION

        usd_path = UR7E_ARTICULATION.spawn.usd_path
    usd_dir = os.path.dirname(usd_path)
    meta_path = os.path.join(usd_dir, "metadata.yaml")
    local = retrieve_file_path(meta_path, download_dir=tempfile.gettempdir())
    with open(local) as f:
        metadata = yaml.safe_load(f)
    if metadata is None:
        raise RuntimeError(f"metadata.yaml is empty or failed to load: {local} (source: {meta_path})")
    joints = metadata["calibrated_joints"]
    return {
        "joints_xyz": torch.tensor(joints["xyz"], dtype=torch.float32),
        "joints_rpy": torch.tensor(joints["rpy"], dtype=torch.float32),
    }


# ============================================================================
# Kinematics helpers
# ============================================================================


def rpy_to_matrix_torch(rpy: torch.Tensor) -> torch.Tensor:
    """Convert roll-pitch-yaw to rotation matrix (single or batched)."""
    if rpy.dim() == 1:
        roll, pitch, yaw = rpy[0], rpy[1], rpy[2]
        cr, sr = torch.cos(roll), torch.sin(roll)
        cp, sp = torch.cos(pitch), torch.sin(pitch)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        R = torch.stack([
            torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr]),
            torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr]),
            torch.stack([-sp, cp * sr, cp * cr]),
        ])
        return R
    else:
        roll, pitch, yaw = rpy[:, 0], rpy[:, 1], rpy[:, 2]
        cr, sr = torch.cos(roll), torch.sin(roll)
        cp, sp = torch.cos(pitch), torch.sin(pitch)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        R = torch.zeros(rpy.shape[0], 3, 3, device=rpy.device, dtype=rpy.dtype)
        R[:, 0, 0] = cy * cp
        R[:, 0, 1] = cy * sp * sr - sy * cr
        R[:, 0, 2] = cy * sp * cr + sy * sr
        R[:, 1, 0] = sy * cp
        R[:, 1, 1] = sy * sp * sr + cy * cr
        R[:, 1, 2] = sy * sp * cr - cy * sr
        R[:, 2, 0] = -sp
        R[:, 2, 1] = cp * sr
        R[:, 2, 2] = cp * cr
        return R


# ============================================================================
# Analytical Jacobian
# ============================================================================


def compute_jacobian_analytical(
    joint_angles: torch.Tensor, device: str = "cuda", usd_path: str | None = None
) -> torch.Tensor:
    """Compute geometric Jacobian using calibrated kinematics (batched).

    Computes to wrist_3_link frame origin (NOT COM), matching real robot code.

    Args:
        joint_angles: (N, 6) joint angles in radians.
        device: Device for the computation.
        usd_path: Calibrated robot USD (see :func:`_load_calibration`). Defaults to the OmniReset UR7e asset.
    Returns:
        J: (N, 6, 6) Jacobian [linear; angular].
    """
    N = joint_angles.shape[0]
    cal = _load_calibration(usd_path)
    xyz_all = cal["joints_xyz"].to(device)
    rpy_all = cal["joints_rpy"].to(device)
    R_180Z_dev = R_180Z.to(device)

    # FK to get EE position
    T = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
    for i in range(6):
        R_fixed = rpy_to_matrix_torch(rpy_all[i])
        T_fixed = torch.eye(4, device=device, dtype=torch.float32)
        T_fixed[:3, :3] = R_fixed
        T_fixed[:3, 3] = xyz_all[i]
        T_fixed = T_fixed.unsqueeze(0).repeat(N, 1, 1)
        theta = joint_angles[:, i]
        ct, st = torch.cos(theta), torch.sin(theta)
        T_joint = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
        T_joint[:, 0, 0] = ct
        T_joint[:, 0, 1] = -st
        T_joint[:, 1, 0] = st
        T_joint[:, 1, 1] = ct
        T = torch.bmm(torch.bmm(T, T_fixed), T_joint)
    p_ee = T[:, :3, 3]

    # Jacobian columns
    J = torch.zeros(N, 6, 6, device=device, dtype=torch.float32)
    T = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
    for i in range(6):
        R_fixed = rpy_to_matrix_torch(rpy_all[i])
        T_fixed = torch.eye(4, device=device, dtype=torch.float32)
        T_fixed[:3, :3] = R_fixed
        T_fixed[:3, 3] = xyz_all[i]
        T_fixed = T_fixed.unsqueeze(0).repeat(N, 1, 1)
        T_joint_frame = torch.bmm(T, T_fixed)
        z_i = T_joint_frame[:, :3, 2]
        p_i = T_joint_frame[:, :3, 3]
        J[:, :3, i] = torch.cross(z_i, p_ee - p_i, dim=1)
        J[:, 3:, i] = z_i
        theta = joint_angles[:, i]
        ct, st = torch.cos(theta), torch.sin(theta)
        T_joint_rot = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(N, 1, 1)
        T_joint_rot[:, 0, 0] = ct
        T_joint_rot[:, 0, 1] = -st
        T_joint_rot[:, 1, 0] = st
        T_joint_rot[:, 1, 1] = ct
        T = torch.bmm(T_joint_frame, T_joint_rot)

    # Rotate from base_link_inertia to base_link (REP-103)
    R_180Z_batch = R_180Z_dev.unsqueeze(0).repeat(N, 1, 1)
    J[:, :3, :] = torch.bmm(R_180Z_batch, J[:, :3, :])
    J[:, 3:, :] = torch.bmm(R_180Z_batch, J[:, 3:, :])
    return J
