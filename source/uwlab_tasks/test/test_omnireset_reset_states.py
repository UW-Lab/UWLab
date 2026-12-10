# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

import pytest
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import uwlab_tasks  # noqa: F401
from uwlab_tasks.manager_based.manipulation.assembly_symmetry import omni_id
from uwlab_tasks.manager_based.manipulation.omnireset.config.ur7e_robotiq_2f85.reset_states_cfg import (
    SCRIPTED_RESETS,
    variants,
)

RESET_TYPES = (
    "ObjectAnywhereEEAnywhere",
    "ObjectRestingEEGrasped",
    "ObjectAnywhereEEGrasped",
    "ObjectPartiallyAssembledEEGrasped",
)


def test_every_insertive_object_has_scripted_resets():
    keys = {omni_id(cfg.spawn.usd_path) for cfg in variants["scene.insertive_object"].values()}
    assert keys == set(SCRIPTED_RESETS)
    assert len(variants["scene.receptive_object"]) == len(keys)


@pytest.mark.parametrize("reset_type", RESET_TYPES)
def test_reset_states_task_uses_the_training_scene(reset_type):
    assert f"UW-UR7e-{reset_type}-v0" in gym.registry
    cfg = load_cfg_from_registry(f"UW-UR7e-{reset_type}-v0", "env_cfg_entry_point")
    train_cfg = load_cfg_from_registry("UW-OmniReset-Peg-Ur7e-v0", "env_cfg_entry_point")
    assert cfg.scene.robot.to_dict() == train_cfg.scene.robot.to_dict()
    assert (cfg.sim.dt, cfg.decimation) == (train_cfg.sim.dt, train_cfg.decimation)
    physics, train_physics = cfg.sim.physics.to_dict(), train_cfg.sim.physics.to_dict()
    for capacity in ("njmax", "nconmax"):
        assert physics["solver_cfg"].pop(capacity) >= train_physics["solver_cfg"].pop(capacity)
    assert physics == train_physics
    assert cfg.actions.to_dict() == train_cfg.actions.to_dict()
    assert cfg.terminations.success.params["max_object_pos_deviation"] > 0.0
