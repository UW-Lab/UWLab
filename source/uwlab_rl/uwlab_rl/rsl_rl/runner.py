# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL on-policy runner with atomic checkpoints and environment curriculum state.

Usable with any manager-based task: the curriculum part only acts on the terms it finds
(a ``gravity`` curriculum term and a ``reset_positioning`` event term with ``success_rate``,
as in the NIST assembly tasks) and is skipped otherwise.
"""

import os
import torch
from pathlib import Path

from rsl_rl.runners import OnPolicyRunner


def _curriculum_state(env) -> dict:
    """Gravity-curriculum progress and SGS reset-family success estimates held by the environment."""
    state = {}
    try:
        gravity = env.curriculum_manager.cfg.gravity.func
        state["gravity_difficulties"] = gravity.current_adr_difficulties.detach().cpu().clone()
        state["gravity_frac"] = float(gravity.difficulty_frac)
    except (AttributeError, ValueError, KeyError):
        pass
    try:
        reset = env.event_manager.get_term_cfg("reset_positioning").func
        state["sgs_success_rate"] = reset.success_rate.detach().cpu().clone()
        state["sgs_success_history"] = reset.success_monitor.state_dict()
    except (AttributeError, ValueError, KeyError):
        pass
    return state


def _restore_curriculum_state(env, state: dict) -> None:
    # the gravity term is None when playing with the curriculum disabled (env.curriculum.gravity=null)
    if "gravity_frac" in state and getattr(env.curriculum_manager.cfg, "gravity", None) is not None:
        gravity = env.curriculum_manager.cfg.gravity.func
        saved = state["gravity_difficulties"].to(gravity.current_adr_difficulties)
        if saved.shape == gravity.current_adr_difficulties.shape:
            gravity.current_adr_difficulties.copy_(saved)
        else:  # different environments per rank: keep the mean difficulty
            gravity.current_adr_difficulties.fill_(float(saved.mean()))
        gravity.difficulty_frac = float(state["gravity_frac"])
        gravity._publish_progress(env)
    if "sgs_success_rate" in state:
        reset = env.event_manager.get_term_cfg("reset_positioning").func
        saved = state["sgs_success_rate"].to(reset.success_rate)
        if saved.shape == reset.success_rate.shape:
            reset.success_rate.copy_(saved)
            # Without the windows, each slot's first new episode would replace its saved rate.
            history = state.get("sgs_success_history")
            if history is not None and history["buf"].shape == reset.success_monitor.success_buf.shape:
                reset.success_monitor.load_state_dict(history)


class AtomicOnPolicyRunner(OnPolicyRunner):
    """Publish only complete checkpoints to background uploaders.

    Checkpoints also carry the environment's gravity curriculum and SGS success estimates
    (``infos["env_curriculum"]``), which RSL-RL does not save, so a resumed run continues at the
    same gravity instead of restarting the curriculum at zero.
    """

    def save(self, path: str, infos: dict | None = None) -> None:
        state = self.alg.save()
        state["iter"] = self.current_learning_iteration
        infos = dict(infos or {})
        env = getattr(self, "env", None)
        curriculum = _curriculum_state(env.unwrapped) if env is not None else {}
        if curriculum:
            infos["env_curriculum"] = curriculum
        state["infos"] = infos
        temporary = Path(path).with_suffix(".pt.tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)
        self.logger.save_model(path, self.current_learning_iteration)

    def load(self, path: str, *args, **kwargs) -> dict:
        infos = super().load(path, *args, **kwargs)  # RSL-RL returns the checkpoint's ``infos``
        if infos and infos.get("env_curriculum"):
            _restore_curriculum_state(self.env.unwrapped, infos["env_curriculum"])
        return infos
