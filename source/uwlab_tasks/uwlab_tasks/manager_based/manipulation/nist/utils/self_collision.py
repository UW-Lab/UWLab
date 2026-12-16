# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reject reset candidates with penetrating robot self-contacts."""

import numpy as np
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.utils import configclass

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv


@wp.kernel
def reject_contacts(
    count: wp.array(dtype=int),
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    shape_body: wp.array(dtype=int),
    body_world: wp.array(dtype=int),
    robot_body: wp.array(dtype=int),
    weld_group: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    margin0: wp.array(dtype=float),
    margin1: wp.array(dtype=float),
    shape_margin: wp.array(dtype=float),
    tolerance: float,
    valid: wp.array(dtype=int),
):
    i = wp.tid()
    if i >= count[0]:
        return
    s0, s1 = shape0[i], shape1[i]
    b0, b1 = shape_body[s0], shape_body[s1]
    if b0 < 0 or b1 < 0:
        return
    if robot_body[b0] == 0 or robot_body[b1] == 0 or body_world[b0] != body_world[b1]:
        return
    if weld_group[b0] == weld_group[b1]:
        return
    p0 = wp.transform_point(body_q[b0], point0[i])
    p1 = wp.transform_point(body_q[b1], point1[i])
    distance = wp.dot(normal[i], p1 - p0) - (margin0[i] - shape_margin[s0]) - (margin1[i] - shape_margin[s1])
    if distance < -tolerance:
        wp.atomic_min(valid, body_world[b0], 0)


class RobotSelfCollision:
    def __init__(self, cfg: "RobotSelfCollisionCfg", env: "ManagerBasedRLEnv"):
        self.cfg = cfg
        self.robot_body = None
        self.calls = 0
        self.rejected = 0

    def __call__(self, env: "ManagerBasedRLEnv", env_ids: "torch.Tensor") -> "torch.Tensor":
        manager = env.sim.backend_manager
        manager.forward()
        backend = manager.backend
        model, state, contacts = backend.model, backend.state_0, backend.contacts
        if self.robot_body is None:
            labels = [int("/Robot/" in str(label)) for label in model.body_label]
            assert sum(labels) >= 6 * env.num_envs, "Robot body mapping incomplete"
            self.robot_body = wp.array(labels, dtype=int, device=env.device)
            solver = backend.solver
            mapping = solver.mjc_body_to_newton.numpy()
            weld = np.full(model.body_count, -1, dtype=np.int32)
            groups = np.broadcast_to(solver.mj_model.body_weldid, mapping.shape)
            present = mapping >= 0
            weld[mapping[present]] = groups[present]
            assert np.all(weld[np.asarray(labels, dtype=bool)] >= 0)
            self.weld_group = wp.array(weld, dtype=int, device=env.device)
            self.valid = wp.ones(env.num_envs, dtype=int, device=env.device)
        self.valid.fill_(1)
        backend.collision_pipeline.collide(state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        capacity = len(contacts.rigid_contact_shape0)
        if count > capacity:
            raise RuntimeError(f"Reset self-contact buffer overflow: {count} > {capacity}")
        if count:
            wp.launch(
                reject_contacts,
                dim=count,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    model.shape_body,
                    model.body_world,
                    self.robot_body,
                    self.weld_group,
                    state.body_q,
                    contacts.rigid_contact_point0,
                    contacts.rigid_contact_point1,
                    contacts.rigid_contact_normal,
                    contacts.rigid_contact_margin0,
                    contacts.rigid_contact_margin1,
                    model.shape_margin,
                    self.cfg.tolerance,
                    self.valid,
                ],
                device=env.device,
            )
        result = wp.to_torch(self.valid)[env_ids].bool()
        self.calls += 1
        self.rejected += int((~result).sum())
        if self.calls == 1 or self.calls % 100 == 0:
            print(
                "RESET_SELF_COLLISION"
                f" calls={self.calls} rejected={self.rejected} current={int((~result).sum())}/{len(env_ids)}",
                flush=True,
            )
        return result


@configclass
class RobotSelfCollisionCfg:
    class_type: type = RobotSelfCollision
    tolerance: float = 0.0005
