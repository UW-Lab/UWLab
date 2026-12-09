# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Success-driven gravity curriculum."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg

_DEFAULT_SUCCESS_RATE_CALLBACK = "env.event_manager.get_term_cfg('reset_positioning').func.success_rate.mean()"


class GravityCurriculum(ManagerTermBase):
    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.max_difficulty: int = cfg.params.get("max_difficulty", 10)
        self.full_gravity: float = cfg.params.get("full_gravity", -9.81)
        self.gravity_event: str = cfg.params.get("gravity_event", "variable_gravity")
        self.success_rate_callback: str = cfg.params.get("success_rate_callback", _DEFAULT_SUCCESS_RATE_CALLBACK)
        self.success_rate_threshold: float = cfg.params.get("success_rate_threshold", 0.8)
        init_difficulty = cfg.params.get("init_difficulty", 0)
        # Per-env difficulty levels (all step together; mean -> gravity fraction).
        self.current_adr_difficulties = torch.ones(env.num_envs, device=env.device) * init_difficulty
        self.difficulty_frac = min(1.0, max(0.0, init_difficulty / max(self.max_difficulty, 1)))
        self._publish_progress(env)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        max_difficulty: int = 10,
        full_gravity: float = -9.81,
        gravity_event: str = "variable_gravity",
        success_rate_callback: str = _DEFAULT_SUCCESS_RATE_CALLBACK,
        success_rate_threshold: float = 0.8,
        init_difficulty: int = 0,
    ) -> float:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if env_ids is not None and len(env_ids) > 0:
            # Single aggregate success rate from the reset term's tracked rate (no EMA here).
            success_rate = eval(self.success_rate_callback)  # noqa: S307
            move_up = success_rate > self.success_rate_threshold
            self.current_adr_difficulties[env_ids] = torch.where(
                move_up, self.current_adr_difficulties[env_ids] + 1, self.current_adr_difficulties[env_ids] - 1
            ).clamp(min=0, max=self.max_difficulty)

        self.difficulty_frac = float((self.current_adr_difficulties.mean() / max(self.max_difficulty, 1)).item())
        self._publish_progress(env)
        return self.difficulty_frac

    def _publish_progress(self, env: ManagerBasedRLEnv) -> None:
        """Apply the gravity difficulty at reset."""
        g = self.full_gravity * self.difficulty_frac
        env.event_manager.get_term_cfg(self.gravity_event).params["gravity_distribution_params"] = (
            (0.0, 0.0, g),
            (0.0, 0.0, g),
        )
