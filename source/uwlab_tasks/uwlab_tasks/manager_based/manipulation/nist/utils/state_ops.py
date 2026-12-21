# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import random
import torch
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import warp as wp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@wp.struct
class ColliderTransform:
    """Per-collider static transform (relative to obstacle root).

    Packed contiguously: pos (3) + mat (9) + mat_inv (9) = 21 floats per collider.
    """

    pos: wp.vec3
    mat: wp.mat33
    mat_inv: wp.mat33


@wp.kernel
def pack_collider_transforms(
    pos: wp.array(dtype=wp.vec3),
    mat: wp.array(dtype=wp.mat33),
    mat_inv: wp.array(dtype=wp.mat33),
    out: wp.array(dtype=ColliderTransform),
):
    """Pack three flat arrays into a contiguous ColliderTransform struct array.

    Launched once at init to avoid Python-side per-element struct construction.
    """
    i = wp.tid()
    ct = ColliderTransform()
    ct.pos = pos[i]
    ct.mat = mat[i]
    ct.mat_inv = mat_inv[i]
    out[i] = ct


@wp.func
def scale_mat33_columns(m: wp.mat33, s: wp.vec3) -> wp.mat33:
    """Column-scale a 3x3 matrix: result = M @ diag(s)."""
    return wp.mat33(
        m[0, 0] * s[0],
        m[0, 1] * s[1],
        m[0, 2] * s[2],
        m[1, 0] * s[0],
        m[1, 1] * s[1],
        m[1, 2] * s[2],
        m[2, 0] * s[0],
        m[2, 1] * s[1],
        m[2, 2] * s[2],
    )


@wp.func
def compute_world_point(body_pos: wp.vec3, body_quat: wp.quat, local_pt: wp.vec3) -> wp.vec3:
    """Transform a local surface point to world space using body pose."""
    return wp.quat_rotate(body_quat, local_pt) + body_pos


@wp.func
def compose_root_mat(root_quat: wp.quat, root_scale: wp.vec3) -> wp.mat33:
    """Build root_mat = R(quat) @ diag(scale) from runtime pose + static scale."""
    rot = wp.quat_to_matrix(root_quat)
    return scale_mat33_columns(rot, root_scale)


@wp.func
def query_collider_sdf(
    query_world: wp.vec3,
    root_pos: wp.vec3,
    root_mat: wp.mat33,
    root_mat_inv: wp.mat33,
    coll: ColliderTransform,
    mesh_id: wp.uint64,
    max_dist: float,
    check_dist: bool,
) -> float:
    """Query SDF for one collider. Returns world-space signed distance."""
    to_world = root_mat * coll.mat
    to_local = coll.mat_inv * root_mat_inv
    world_pos = root_pos + root_mat * coll.pos

    q_local = to_local * (query_world - world_pos)
    mp = wp.mesh_query_point(mesh_id, q_local, max_dist)
    if mp.result:
        if check_dist:
            closest = wp.mesh_eval_position(mesh_id, mp.face, mp.u, mp.v)
            dist_world = to_world * (q_local - closest)
            signed_dist = wp.length(dist_world) * mp.sign
        else:
            signed_dist = mp.sign
        return signed_dist
    return max_dist


@wp.kernel
def get_signed_distance_mega(
    body_pos_w: wp.array(dtype=wp.vec3, ndim=2),
    body_quat_w: wp.array(dtype=wp.quat, ndim=2),
    body_ids: wp.array(dtype=wp.int32),
    local_pts: wp.array(dtype=wp.vec3, ndim=3),
    env_ids: wp.array(dtype=wp.int32),
    obs_root_pos: wp.array(dtype=wp.vec3, ndim=2),
    obs_root_quat: wp.array(dtype=wp.quat, ndim=2),
    obs_root_scale: wp.array(dtype=wp.vec3, ndim=2),
    colliders: wp.array(dtype=ColliderTransform),
    mesh_handles: wp.array(dtype=wp.uint64),
    prim_counts: wp.array(dtype=wp.int32),
    max_dist: float,
    check_dist: bool,
    num_envs_subset: int,
    num_bodies: int,
    num_points: int,
    num_obstacles: int,
    max_prims: int,
    signs: wp.array(dtype=float),
):
    """SDF kernel with inline cloud construction and transform composition.

    Each thread handles one (env, body, point) tuple. Iterates over all
    obstacles x colliders to find the minimum world-space signed distance.

    Reads body poses and obstacle root poses directly from sim buffers.
    Returns world-space signed distances (positive = outside, negative = inside).
    """
    tid = wp.tid()
    env_local = tid // (num_bodies * num_points)
    rem = tid - env_local * num_bodies * num_points
    body_local = rem // num_points
    point_local = rem - body_local * num_points

    env_id = env_ids[env_local]
    body_id = body_ids[body_local]

    query = compute_world_point(
        body_pos_w[env_id, body_id],
        body_quat_w[env_id, body_id],
        local_pts[env_id, body_local, point_local],
    )

    best = max_dist
    for obs_idx in range(num_obstacles):
        root_mat = compose_root_mat(
            obs_root_quat[obs_idx, env_id],
            obs_root_scale[obs_idx, env_id],
        )
        root_mat_inv = wp.inverse(root_mat)
        root_pos = obs_root_pos[obs_idx, env_id]

        prim_base = obs_idx * num_envs_subset * max_prims + env_local * max_prims
        prim_count_id = obs_idx * num_envs_subset + env_local

        for p in range(prim_counts[prim_count_id]):
            index = prim_base + p
            mid = mesh_handles[index]
            if mid != wp.uint64(0):
                sd = query_collider_sdf(
                    query,
                    root_pos,
                    root_mat,
                    root_mat_inv,
                    colliders[index],
                    mid,
                    max_dist,
                    check_dist,
                )
                if sd < best:
                    best = sd

    signs[tid] = best


@wp.kernel
def update_root_poses(
    dst_pos: wp.array(dtype=wp.vec3, ndim=2),
    dst_quat: wp.array(dtype=wp.quat, ndim=2),
    src_pos: wp.array(dtype=wp.vec3),
    src_quat: wp.array(dtype=wp.quat),
    obs_idx: int,
):
    """Copy one obstacle's root pos/quat into the stacked buffer at row obs_idx."""
    eid = wp.tid()
    dst_pos[obs_idx, eid] = src_pos[eid]
    dst_quat[obs_idx, eid] = src_quat[eid]


def set_reset_state(
    env: ManagerBasedEnv, states: torch.Tensor, env_ids: torch.Tensor, keys: list[str], is_relative: bool = False
) -> None:
    idx = 0
    for name, articulation in env.scene._articulations.items():
        if name in keys:
            root_state = states[:, idx : idx + 13].clone()
            if is_relative:
                root_state[:, :3] += env.scene.env_origins[env_ids]
            articulation.write_root_state_to_sim(root_state, env_ids=env_ids)
            n_j = articulation.num_joints
            joint_position = states[:, idx + 13 : idx + 13 + n_j].clone()
            joint_position = torch.remainder(joint_position + torch.pi, 2 * torch.pi) - torch.pi
            joint_velocity = states[:, idx + 13 + n_j : idx + 13 + 2 * n_j].clone()
            articulation.write_joint_state_to_sim(joint_position, joint_velocity, env_ids=env_ids)
            idx += 13 + 2 * n_j
    for name, rigid_object in env.scene._rigid_objects.items():
        if name in keys:
            root_state = states[:, idx : idx + 13].clone()
            if is_relative:
                root_state[:, :3] += env.scene.env_origins[env_ids]
            rigid_object.write_root_state_to_sim(root_state, env_ids)
            idx += 13


def reset_state_dim(env: ManagerBasedEnv, keys: list[str]) -> int:
    """Width of :func:`get_reset_state`, computed without reading simulation state."""
    articulations = [a for name, a in env.scene._articulations.items() if name in keys]
    rigid_objects = [name for name in env.scene._rigid_objects if name in keys]
    return sum(13 + 2 * a.num_joints for a in articulations) + 13 * len(rigid_objects)


def get_reset_state(
    env: ManagerBasedEnv, env_id: torch.Tensor, keys: list[str], is_relative: bool = False
) -> torch.Tensor:
    states = []
    for name, articulation in env.scene._articulations.items():
        if name in keys:
            state = wp.to_torch(articulation.data.root_state_w)[env_id].clone()
            if is_relative:
                state[:, :3] -= env.scene.env_origins[env_id]
            states.append(state)
            joint_pos = wp.to_torch(articulation.data.joint_pos)[env_id].clone()
            joint_pos = torch.remainder(joint_pos + torch.pi, 2 * torch.pi) - torch.pi
            states.append(joint_pos)
            states.append(wp.to_torch(articulation.data.joint_vel)[env_id].clone())
    for name, rigid_object in env.scene._rigid_objects.items():
        if name in keys:
            state = wp.to_torch(rigid_object.data.root_state_w)[env_id].clone()
            if is_relative:
                state[:, :3] -= env.scene.env_origins[env_id]
            states.append(state)
    return torch.cat(states, dim=-1)


@contextmanager
def temporary_seed(seed: int, restore_numpy: bool = True, restore_python: bool = True) -> Iterator[None]:
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    np_state = np.random.get_state() if restore_numpy else None
    py_state = random.getstate() if restore_python else None

    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        if np_state is not None:
            np.random.set_state(np_state)
        if py_state is not None:
            random.setstate(py_state)


@wp.kernel
def update_articulated_collider_transforms(
    body_pos_w: wp.array(dtype=wp.vec3, ndim=2),
    body_quat_w: wp.array(dtype=wp.quat, ndim=2),
    coll_env_ids: wp.array(dtype=wp.int32),
    coll_body_ids: wp.array(dtype=wp.int32),
    coll_slots: wp.array(dtype=wp.int32),
    rel_pos: wp.array(dtype=wp.vec3),
    rel_mat: wp.array(dtype=wp.mat33),
    out: wp.array(dtype=ColliderTransform),
):
    """Update obstacle colliders from their owning links’ current poses."""
    i = wp.tid()
    e = coll_env_ids[i]
    b = coll_body_ids[i]
    rot = wp.quat_to_matrix(body_quat_w[e, b])
    ct = out[coll_slots[i]]
    ct.mat = rot * rel_mat[i]
    ct.mat_inv = wp.inverse(ct.mat)
    ct.pos = body_pos_w[e, b] + rot * rel_pos[i]
    out[coll_slots[i]] = ct
