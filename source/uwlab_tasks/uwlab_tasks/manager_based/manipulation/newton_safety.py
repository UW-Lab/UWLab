# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared assembly Newton safeguards; preserve evidence before recovering invalid worlds.

Clamping is an explicit velocity overwrite, not a torque limit. Numerical recovery
allows training to continue but does not establish physical validity. Float32 clamp
counts eventually saturate; use integer environment counts and snapshots for failures.
"""

import contextlib
import json
import torch
from pathlib import Path
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.envs import ManagerBasedRLEnv

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.envs.common import VecEnvStepReturn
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


def clear_solver(env: ManagerBasedRLEnv, bad: torch.Tensor) -> None:
    data = env.sim.backend_manager._solver.mjw_data
    for t in float_arrays(data, data.nworld):
        t.masked_fill_(bad[: data.nworld].view(-1, *([1] * (t.ndim - 1))) & ~torch.isfinite(t), 0.0)


def equality(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    manager = env.sim.backend_manager
    for a in (
        manager._solver.mjw_model.eq_solref,
        getattr(getattr(manager.get_model(), "mujoco", None), "eq_solref", None),
    ):
        if a is not None:
            t = wp.to_torch(a)
            t[..., 0] = 0.005
            t[..., 1] = 1.0


def solver_blowup(env: ManagerBasedRLEnv) -> torch.Tensor:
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


class AssemblyNewtonEnv(ManagerBasedRLEnv):
    """Scope the substep clamp and observation recovery to this environment instance."""

    def __init__(self, cfg: "ManagerBasedRLEnvCfg", **kwargs):
        import os
        import uuid

        # A task may pin the TF32 matmul mode its policies were trained under (None: keep the process setting).
        allow_tf32 = getattr(cfg, "physics_allow_tf32", None)
        if allow_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
        collision_cfg = cfg.sim.physics.collision_cfg
        for setting, per_env in (
            ("rigid_contact_max", getattr(cfg, "physics_rigid_contact_max_per_env", None)),
            ("max_triangle_pairs", getattr(cfg, "physics_max_triangle_pairs_per_env", None)),
        ):
            if per_env is not None:
                setattr(collision_cfg, setting, per_env * cfg.scene.num_envs)
        self.physics_counts = {"blowup_envs": 0, "sanitized_envs": 0}
        self.collision_asset_names = cfg.physics_collision_asset_names
        self.failure_reward_rate = cfg.physics_failure_reward_rate
        evidence = getattr(cfg, "physics_evidence_dir", None)
        self.physics_evidence_dir = (
            Path(evidence)
            if evidence
            else Path("logs/nist_physics") / uuid.uuid4().hex / f"rank_{os.environ.get('RANK', '0')}"
        )
        from isaaclab_newton.sim.schemas import MujocoCollisionCfg

        solref = getattr(cfg, "physics_contact_solref", None)
        for name in self.collision_asset_names:
            asset = getattr(cfg.scene, name, None)
            if asset is None:
                continue
            props = asset.spawn.collision_props
            asset.spawn.collision_props = (
                list(props) if isinstance(props, (list, tuple)) else [props] if props is not None else []
            ) + [MujocoCollisionCfg(solimp=(0.99, 0.99, 0.001, 0.5, 2.0), solref=solref)]
        from . import newton_speed

        newton_speed.check_sat_edge_axes(getattr(cfg, "physics_sat_edge_axes", None))
        if getattr(cfg, "physics_asset_contact_gap", None) is not None:
            newton_speed.set_contact_gap(cfg, cfg.physics_asset_contact_gap)
        table_z = getattr(cfg, "physics_table_plane_z", None)
        with contextlib.ExitStack() as stack:
            if table_z is not None:
                from isaaclab_newton.cloner.replicate import newton_builder_world_hook

                newton_speed.wrap_table_spawn(cfg.scene.table.spawn)
                stack.enter_context(newton_builder_world_hook(newton_speed.table_plane_hook(table_z)))
            stack.enter_context(newton_speed.convex_hull_shapes(getattr(cfg, "physics_convex_hull_shapes", None)))
            super().__init__(cfg, **kwargs)
        manager = self.sim.backend_manager
        model = manager.get_model()
        if table_z is not None:
            newton_speed.sync_table_plane_friction(model, manager._solver)
        if getattr(cfg, "physics_static_pair_filter", False):
            pipeline = manager._collision_pipeline
            if pipeline is None:
                raise RuntimeError("physics_static_pair_filter needs Newton's collision pipeline")
            pipeline.include_static_kinematic_pairs = False
        if os.environ.get("RANK", "0") == "0":
            from newton._src.geometry import contact_reduction_global as reduction

            print(
                "ASSEMBLY_SPEED "
                + json.dumps({
                    "substeps": cfg.sim.physics.num_substeps,
                    "collision_decimation": cfg.sim.physics.collision_decimation,
                    "default_gap": cfg.sim.physics.default_shape_cfg.gap,
                    "contact_solref": solref,
                    "njmax": cfg.sim.physics.solver_cfg.njmax,
                    "nconmax": cfg.sim.physics.solver_cfg.nconmax,
                    "rigid_contact_max": cfg.sim.physics.collision_cfg.rigid_contact_max,
                    "static_pair_filter": (
                        getattr(manager._collision_pipeline, "include_static_kinematic_pairs", None) is False
                    ),
                    "table_plane_z": table_z,
                    "convex_hull_shapes": getattr(cfg, "physics_convex_hull_shapes", None),
                    "object_usds": [
                        getattr(getattr(cfg.scene, name, None), "spawn", None)
                        and getattr(cfg.scene, name).spawn.usd_path
                        for name in ("insertive_object", "receptive_object", "rod", "nistboard")
                        if getattr(cfg.scene, name, None) is not None
                    ],
                    "sat_patch": getattr(reduction, "ENABLE_SAT_COMPACT", None),
                    "sat_edge_axes": getattr(reduction, "SAT_EDGE_AXES", None),
                }),
                flush=True,
            )
        self.velocity_stats = wp.zeros(4, dtype=wp.float32, device=model.device)
        original = manager._step_solver
        solver = manager._solver
        mj_clamp = (
            mujoco_velocity_clamp_rows(solver, model)
            if getattr(cfg, "physics_internal_velocity_clamp", False)
            else None
        )

        def clamped_step(state_0, state_1, control, contacts, substep_dt):
            original(state_0, state_1, control, contacts, substep_dt)
            if mj_clamp is not None:
                wp.launch(
                    clamp_mujoco_velocity,
                    dim=mj_clamp[0].shape[0],
                    inputs=[solver.mjw_data.qvel, mj_clamp[0], mj_clamp[1]],
                    device=model.device,
                )
            wp.launch(
                clamp_velocity,
                dim=model.joint_dof_count,
                inputs=[
                    state_1.joint_qd,
                    model.joint_velocity_limit,
                    self.velocity_stats,
                ],
                device=model.device,
            )

        manager._step_solver = clamped_step

    def step(self, actions: torch.Tensor) -> "VecEnvStepReturn":
        obs, reward, terminated, truncated, extras = super().step(actions)
        bad = ~torch.isfinite(reward)
        for value in obs.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                bad |= ~torch.isfinite(value).flatten(1).all(1)
        if bad.any():
            self.physics_counts["sanitized_envs"] += int(bad.sum())
            # Preserve the invalid transition before sanitizing policy inputs.
            self.physics_evidence_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "ids": bad.nonzero().flatten().cpu(),
                    "reward": reward[bad].cpu(),
                    "observations": {k: v[bad].cpu() for k, v in obs.items() if isinstance(v, torch.Tensor)},
                },
                self.physics_evidence_dir / f"sanitized-{self.physics_counts['sanitized_envs']}.pt",
            )
            extra_reset = bad & ~(terminated | truncated)
            if extra_reset.any():
                clear_solver(self, extra_reset)
                self._reset_idx(extra_reset.nonzero().flatten())
                obs = self.observation_manager.compute()
            obs = {
                k: (
                    torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                    if isinstance(v, torch.Tensor) and v.is_floating_point()
                    else v
                )
                for k, v in obs.items()
            }
            # Match the environment's failure rate integrated over a policy step.
            reward = torch.where(bad, torch.full_like(reward, self.failure_reward_rate * self.step_dt), reward)
            terminated = terminated | bad
        if self.common_step_counter % 100 == 0:
            print(
                "FIXED_PHYSICS_HEALTH "
                + json.dumps({
                    "policy_step": self.common_step_counter,
                    **self.physics_counts,
                    "substep_velocity_stats": self.velocity_stats.numpy().tolist(),
                    "stats_order": [
                        "max_pre_clamp_ratio",
                        "max_post_clamp_ratio",
                        "clamped_dof_substeps",
                        "nonfinite_dof_substeps",
                    ],
                }),
                flush=True,
            )
        return obs, reward, terminated, truncated, extras
