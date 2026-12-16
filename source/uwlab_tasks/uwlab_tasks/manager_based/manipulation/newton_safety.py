# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared assembly Newton safeguards; preserve evidence before recovering invalid worlds.

Clamping is an explicit velocity overwrite, not a torque limit. Numerical recovery
allows training to continue but does not establish physical validity. Float32 clamp
counts eventually saturate; use integer environment counts and snapshots for failures.
"""

import torch
from typing import TYPE_CHECKING

import warp as wp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from newton import Model
    from newton.solvers import SolverMuJoCo


@wp.kernel
def clamp_velocity(
    qd: wp.array(dtype=wp.float32),
    limits: wp.array(dtype=wp.float32),
    stats: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    v = qd[i]
    lim = limits[i]
    if wp.isfinite(v) and lim > 0.0:
        wp.atomic_max(stats, 0, wp.abs(v) / lim)
        if wp.abs(v) > lim:
            wp.atomic_add(stats, 2, 1.0)
        qd[i] = wp.clamp(v, -lim, lim)
        wp.atomic_max(stats, 1, wp.abs(qd[i]) / lim)
    else:
        if not wp.isfinite(v):
            wp.atomic_add(stats, 3, 1.0)


@wp.kernel(enable_backward=False)
def clamp_mujoco_velocity(
    qvel: wp.array2d(dtype=wp.float32),
    rows: wp.array2d(dtype=wp.int32),
    limits: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    w = rows[i, 0]
    d = rows[i, 1]
    v = qvel[w, d]
    if wp.isfinite(v):
        qvel[w, d] = wp.clamp(v, -limits[i], limits[i])


def mujoco_velocity_clamp_rows(solver: "SolverMuJoCo", model: "Model") -> tuple[wp.array, wp.array]:
    """(world, MuJoCo dof) rows and limits for every finite-limited prismatic/revolute joint.

    With ``update_data_interval > 1`` MuJoCo-Warp integrates from its own ``qvel`` between Newton state
    syncs, so clamping only Newton's ``joint_qd`` does not bound the velocities the solver steps with.
    """
    import numpy as np

    mapping = solver.mjc_dof_to_newton_dof.numpy()  # (worlds, nv) -> Newton dof or -1
    starts = model.joint_qd_start.numpy()
    types = model.joint_type.numpy()
    limits = model.joint_velocity_limit.numpy()
    scalar = np.zeros(len(limits), dtype=bool)
    for j in range(len(types)):
        if int(starts[j + 1] - starts[j]) == 1 and int(types[j]) in (0, 1):  # prismatic, revolute
            scalar[int(starts[j])] = True
    rows, bounds = [], []
    for w, d in zip(*np.nonzero(mapping >= 0)):
        n = int(mapping[w, d])
        if scalar[n] and np.isfinite(limits[n]) and limits[n] > 0.0:
            rows.append((int(w), int(d)))
            bounds.append(float(limits[n]))
    if not rows:
        raise RuntimeError("No finite-limited scalar joints map to MuJoCo velocities")
    device = model.device
    return (
        wp.array(np.asarray(rows, np.int32), dtype=wp.int32, device=device),
        wp.array(np.asarray(bounds, np.float32), dtype=wp.float32, device=device),
    )


def float_arrays(data: object, nworld: int, depth: int = 0) -> list[torch.Tensor]:
    out = []
    for v in vars(data).values():
        if isinstance(v, wp.array):
            scalar = getattr(v.dtype, "_wp_scalar_type_", v.dtype)
            if v.ndim >= 1 and v.shape[0] == nworld and scalar in (wp.float32, wp.float64):
                out.append(wp.to_torch(v))
        elif depth < 1 and hasattr(v, "__dict__") and "mujoco_warp" in type(v).__module__:
            out.extend(float_arrays(v, nworld, depth + 1))
    return out


def clear_solver(env: "ManagerBasedRLEnv", bad: torch.Tensor) -> None:
    data = env.sim.backend_manager.backend.solver.mjw_data
    for t in float_arrays(data, data.nworld):
        t.masked_fill_(bad[: data.nworld].view(-1, *([1] * (t.ndim - 1))) & ~torch.isfinite(t), 0.0)


def equality(env: "ManagerBasedRLEnv", env_ids: torch.Tensor | None) -> None:
    backend = env.sim.backend_manager.backend
    for a in (
        backend.solver.mjw_model.eq_solref,
        getattr(getattr(backend.model, "mujoco", None), "eq_solref", None),
    ):
        if a is not None:
            t = wp.to_torch(a)
            t[..., 0] = 0.005
            t[..., 1] = 1.0


def solver_blowup(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Terminate nonfinite robot/rigid-object states and preserve rank-local evidence."""
    robot = env.scene["robot"]
    q = wp.to_torch(robot.data.joint_pos)
    v = wp.to_torch(robot.data.joint_vel)
    bad = (
        ~torch.isfinite(wp.to_torch(robot.data.body_state_w)).flatten(1).all(1)
        | ~torch.isfinite(q).all(1)
        | ~torch.isfinite(v).all(1)
        | (q.abs() > 100).any(1)
    )
    objects = {name: wp.to_torch(asset.data.root_state_w) for name, asset in env.scene.rigid_objects.items()}
    for state in objects.values():
        bad |= ~torch.isfinite(state).flatten(1).all(1)
    if bad.any():
        env.physics_counts["blowup_envs"] += int(bad.sum())
        ids = bad.nonzero().flatten()
        out = env.physics_evidence_dir
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "ids": ids.cpu(),
                "joint_pos": q[ids].cpu(),
                "joint_vel": v[ids].cpu(),
                "objects": {name: state[ids].cpu() for name, state in objects.items()},
            },
            out / f"blowup-{env.physics_counts['blowup_envs']}.pt",
        )
        clear_solver(env, bad)
    return bad
