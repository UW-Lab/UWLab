# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assembly equivalences shared by reset proposals and success metrics.

Quaternions are xyzw. Rotations act about object geometry centers, not mating
markers. Nut flip is a fitted thread equivalence for the SGS nut asset;
it preserves physical target depth, with yaw compensating the reversed thread
phase. Collision rejection remains mandatory for reset proposals.
"""

import itertools
import math
import torch
from pathlib import PurePosixPath

from uwlab_tasks.manager_based.manipulation.assembly_symmetry_cfg import ASSEMBLY_SYMMETRIES, OMNIRESET_ASSET_SYMMETRY


def mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of xyzw quaternions."""
    v = a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3] + torch.linalg.cross(a[..., :3], b[..., :3])
    w = a[..., 3:] * b[..., 3:] - (a[..., :3] * b[..., :3]).sum(-1, keepdim=True)
    return torch.cat((v, w), -1)


def inv(q: torch.Tensor) -> torch.Tensor:
    """Inverse of unit xyzw quaternions."""
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors ``v`` by xyzw quaternions ``q``."""
    t = 2 * torch.linalg.cross(q[..., :3], v)
    return v + q[..., 3:] * t + torch.linalg.cross(q[..., :3], t)


def _axis(axis, angle):
    q = torch.zeros(4, dtype=torch.float64)
    q[axis], q[3] = math.sin(angle / 2), math.cos(angle / 2)
    return q


_I = _axis(2, 0)
_Y = _axis(1, math.pi)


def _yaw(n):
    return [_axis(2, 2 * math.pi * i / n) for i in range(n)]


def _cube():
    out = []
    for x, y, z in itertools.product(range(4), repeat=3):
        q = mul(mul(_axis(2, z * math.pi / 2), _axis(1, y * math.pi / 2)), _axis(0, x * math.pi / 2))
        if not any(abs(float(q @ p)) > 1 - 1e-10 for p in out):
            out.append(q)
    return out


def _rotations(cfg):
    if cfg.cube:
        return _cube()
    if not cfg.flip:
        return _yaw(cfg.yaw_order)
    flip = mul(_axis(2, math.radians(cfg.flip_yaw_degrees)), _Y) if cfg.flip_yaw_degrees else _Y
    if cfg.yaw_order == 1:
        return [_I, flip]
    return [mul(z, f) for z in _yaw(cfg.yaw_order) for f in [_I, flip]]


# (finite rotations, center in asset root coordinates, continuous local Z yaw)
SPECS = {key: (_rotations(cfg), cfg.center, cfg.continuous_yaw) for key, cfg in ASSEMBLY_SYMMETRIES.items()}


def omni_id(usd_path: str) -> str:
    """Fail closed for unregistered assets, including packaged local USD paths."""
    stem = PurePosixPath(str(usd_path)).stem
    stem = stem.removesuffix("_collision")  # Newton tasks spawn e.g. square_leg_collision.usd
    return OMNIRESET_ASSET_SYMMETRY[stem]


def sample_pose(pos: torch.Tensor, quat: torch.Tensor, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace each pose by a randomly chosen equivalent under the symmetry group ``key``."""
    rotations, center, free = SPECS[key]
    bank = torch.stack(rotations).to(quat)
    q = bank[torch.randint(len(bank), pos.shape[:-1], device=pos.device)]
    if free:
        a = torch.rand(pos.shape[:-1], device=pos.device, dtype=pos.dtype) * (2 * math.pi)
        z = torch.zeros_like(q)
        z[..., 2], z[..., 3] = torch.sin(a / 2), torch.cos(a / 2)
        q = mul(z, q)
    c = torch.tensor(center, device=pos.device, dtype=pos.dtype).expand_as(pos)
    return pos + apply(quat, c - apply(q, c)), mul(quat, q)


def pose_error(
    pos: torch.Tensor, quat: torch.Tensor, target_pos: torch.Tensor, target_quat: torch.Tensor, key: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Geodesic orientation error and signed position error in canonical frame.

    Compare center positions so all equivalent orientations retain the same
    physical target. Finite groups use quaternion distance; axial tasks compare
    their Z axes (with sign equivalence for the rod).
    """
    rotations, center, free = SPECS[key]
    c = torch.tensor(center, device=pos.device, dtype=pos.dtype).expand_as(pos)
    delta = apply(inv(target_quat), pos + apply(quat, c) - target_pos - apply(target_quat, c))
    rel = mul(inv(target_quat), quat)
    if free:
        z = torch.zeros_like(pos)
        z[..., 2] = 1
        axis = apply(rel, z)
        dot = axis[..., 2]
        if len(rotations) == 2:
            dot = dot.abs()
        angle = torch.atan2(torch.linalg.vector_norm(axis[..., :2], dim=-1), dot)
    else:
        bank = torch.stack(rotations).to(quat)
        # Batch over each rank's environments and group elements (at most 40).
        q = rel.unsqueeze(-2).expand(*rel.shape[:-1], len(bank), 4)
        refs = bank.expand_as(q)
        err = mul(inv(refs), q)
        angles = 2 * torch.atan2(torch.linalg.vector_norm(err[..., :3], dim=-1), err[..., 3].abs())
        angle = angles.amin(-1)
    return angle, delta


_GROUP_CACHE: dict = {}


def omni_canonical_quat(quat: torch.Tensor, ref_quat: torch.Tensor, usd_path: str) -> torch.Tensor:
    """Return the equivalent of ``quat`` (xyzw) under the insertive asset's symmetry group closest to ``ref_quat``.

    The peg is a featureless 30x30x60 mm box: its 8 proper symmetries (4 yaws x end flip) look and assemble the
    same, so rewards, success and teacher observations must not depend on which representative the simulator
    reports. Assets whose group is the identity (leg, drawer) are returned unchanged. Rotations act about the asset
    root, so only groups centered at the root are supported.
    """
    key = omni_id(usd_path)
    rotations, center, _ = SPECS[key]
    if len(rotations) == 1:
        return quat
    if any(abs(c) > 1e-9 for c in center):
        raise ValueError(f"{key}: symmetry center {center} is not the asset root")
    cache_key = (key, quat.device, quat.dtype)
    if cache_key not in _GROUP_CACHE:
        _GROUP_CACHE[cache_key] = torch.stack(rotations).to(device=quat.device, dtype=quat.dtype)
    group = _GROUP_CACHE[cache_key]
    cand = mul(
        quat.unsqueeze(-2).expand(*quat.shape[:-1], len(group), 4), group.expand(*quat.shape[:-1], len(group), 4)
    )
    rel = mul(inv(ref_quat).unsqueeze(-2).expand_as(cand), cand)
    angle = 2 * torch.atan2(torch.linalg.vector_norm(rel[..., :3], dim=-1), rel[..., 3].abs())
    idx = angle.argmin(-1, keepdim=True).unsqueeze(-1).expand(*quat.shape[:-1], 1, 4)
    return cand.gather(-2, idx).squeeze(-2)


def assembly_errors(
    pos: torch.Tensor,
    quat: torch.Tensor,
    offset_pos: torch.Tensor,
    offset_quat: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    usd_path: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Position [m], tilt (roll + pitch) [rad] and yaw [rad] errors of an OmniReset insertive asset.

    The asset is first replaced by its equivalent pose closest to the target, so the three errors ignore exactly the
    rotations in its symmetry group. ``offset_*`` is the asset's mating frame, which meets the target when assembled.
    """
    quat = omni_canonical_quat(quat, mul(target_quat, inv(offset_quat)), usd_path)
    x, y, z, w = mul(inv(target_quat), mul(quat, offset_quat)).unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    distance = torch.linalg.vector_norm(pos + apply(quat, offset_pos) - target_pos, dim=-1)
    return distance, roll.abs() + pitch.abs(), yaw.abs()
