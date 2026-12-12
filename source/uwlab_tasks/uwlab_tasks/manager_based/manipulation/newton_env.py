# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment class of the Newton assembly tasks.

Kept apart from :mod:`newton_safety`, which the task configurations import: this module loads the
environment base class and with it USD, which must wait until the simulation has been launched.
"""

import contextlib
import json
import torch
from pathlib import Path
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.envs import ManagerBasedRLEnv

from .newton_safety import clamp_mujoco_velocity, clamp_velocity, clear_solver, mujoco_velocity_clamp_rows

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.envs.common import VecEnvStepReturn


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
