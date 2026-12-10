# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-kernel calibrated UR7e Jacobian.

Computes the same base_link-frame geometric Jacobian as
:func:`uwlab_assets.robots.ur7e_robotiq_gripper.kinematics.compute_jacobian_analytical` in one Warp launch.
"""

from __future__ import annotations

import numpy as np
import torch

import warp as wp


@wp.func
def _rz(theta: float) -> wp.mat33:
    c = wp.cos(theta)
    s = wp.sin(theta)
    return wp.mat33(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)


@wp.func
def _identity() -> wp.mat33:
    return wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@wp.kernel
def _jacobian_kernel(
    angles: wp.array(dtype=float, ndim=2),
    fixed_xyz: wp.array(dtype=wp.vec3),
    fixed_rotation: wp.array(dtype=wp.mat33),
    out: wp.array(dtype=float, ndim=2),
):
    env = wp.tid()
    rotation = _identity()
    position = wp.vec3(0.0)
    for joint in range(6):
        position = position + rotation * fixed_xyz[joint]
        rotation = rotation * fixed_rotation[joint] * _rz(angles[env, joint])
    ee_position = position

    rotation = _identity()
    position = wp.vec3(0.0)
    for joint in range(6):
        frame_position = position + rotation * fixed_xyz[joint]
        frame_rotation = rotation * fixed_rotation[joint]
        axis = frame_rotation * wp.vec3(0.0, 0.0, 1.0)
        linear = wp.cross(axis, ee_position - frame_position)
        # REP-103 base_link is a half-turn about Z from base_link_inertia.
        out[env, joint] = -linear[0]
        out[env, 6 + joint] = -linear[1]
        out[env, 12 + joint] = linear[2]
        out[env, 18 + joint] = -axis[0]
        out[env, 24 + joint] = -axis[1]
        out[env, 30 + joint] = axis[2]
        position = frame_position
        rotation = frame_rotation * _rz(angles[env, joint])


class FusedUr7eJacobian:
    """Preload the calibrated fixed joint transforms and dispatch one kernel per call."""

    def __init__(self, xyz: np.ndarray, rotations: np.ndarray, device: str):
        if xyz.shape != (6, 3) or rotations.shape != (6, 3, 3):
            raise ValueError("Expected six calibrated joint transforms")
        self.device = device
        self.xyz = wp.array(np.asarray(xyz, dtype=np.float32), dtype=wp.vec3, device=device)
        self.rotations = wp.array(np.asarray(rotations, dtype=np.float32), dtype=wp.mat33, device=device)
        self._out: dict[int, torch.Tensor] = {}

    def __call__(self, angles: torch.Tensor) -> torch.Tensor:
        angles = angles.contiguous().float()
        n = angles.shape[0]
        out = self._out.get(n)
        if out is None:
            out = self._out[n] = torch.empty((n, 36), device=angles.device, dtype=torch.float32)
        wp.launch(
            _jacobian_kernel,
            dim=n,
            inputs=[wp.from_torch(angles), self.xyz, self.rotations],
            outputs=[wp.from_torch(out)],
            device=self.device,
        )
        return out.view(n, 6, 6)


_FUSED: dict[str, FusedUr7eJacobian] = {}


def compute_jacobian_fused(joint_angles: torch.Tensor) -> torch.Tensor:
    """(N, 6) CUDA joint angles -> (N, 6, 6) Jacobian [linear; angular], one Warp launch.

    The returned tensor is a reused buffer: it is overwritten by the next call with the same N.
    The first call per device checks the kernel against the PyTorch reference (max error 1e-4).
    """
    from uwlab_assets.robots.ur7e_robotiq_gripper.kinematics import (
        _load_calibration,
        compute_jacobian_analytical,
        rpy_to_matrix_torch,
    )

    from . import UR7E_ROBOTIQ_2F85_USD

    device = str(joint_angles.device)
    fused = _FUSED.get(device)
    if fused is None:
        cal = _load_calibration(UR7E_ROBOTIQ_2F85_USD)
        xyz = cal["joints_xyz"].float().cpu().contiguous()
        rot = torch.stack([rpy_to_matrix_torch(r) for r in cal["joints_rpy"].float().cpu()]).contiguous()
        fused = FusedUr7eJacobian(xyz.numpy(), rot.numpy(), device=device)
        probe = (torch.rand((256, 6), device=joint_angles.device) * 2 - 1) * 3.14
        err = float(
            (compute_jacobian_analytical(probe, device=device, usd_path=UR7E_ROBOTIQ_2F85_USD) - fused(probe))
            .abs()
            .max()
        )
        if err > 1e-4:
            raise RuntimeError(f"Fused UR7e Jacobian disagrees with the reference by {err:.2e}")
        _FUSED[device] = fused
    return fused(joint_angles)
