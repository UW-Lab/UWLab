# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import torch
from types import SimpleNamespace

from uwlab_tasks.manager_based.manipulation.kitless_visual_dr import (
    _generator,
    deactivate_asset_lights,
    randomize_usd_appearance,
)


class _Renderer:
    def __init__(self):
        self.writes = {}

    def write_attribute(self, paths, attribute, value):
        self.writes[(paths[0].rsplit("/", 1)[-1], attribute)] = (paths, value)


def _looks(seed: int) -> dict:
    env = SimpleNamespace(cfg=SimpleNamespace(seed=seed), device="cpu", num_envs=4)
    term = object.__new__(randomize_usd_appearance)
    term.rng = _generator(env, "appearance")
    term.natives, term.pending, term.failed = [_Renderer()], False, set()
    term.relative = [("/Object/Look/Texture", "/Object/Look/Surface", "/Object/Look/Transform")]
    term.texture_prob = 0.5
    term.tint, term.colors = ((0.5, 0.5, 0.5), (1.0, 1.0, 1.0)), ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    term.scale, term.roughness, term.metallic = (0.5, 2.0), (0.2, 0.9), (0.0, 0.3)
    term.per_env(env, torch.tensor([1, 3]))
    return term.natives[0].writes


def test_per_environment_looks_are_batched_and_seeded():
    looks = _looks(seed=7)
    paths, scale = looks[("Texture", "inputs:scale")]
    assert paths == ["/World/envs/env_1/Object/Look/Texture", "/World/envs/env_3/Object/Look/Texture"]
    assert scale.shape == (2, 4) and scale.dtype == np.float32
    assert looks[("Transform", "inputs:scale")][1].shape == (2, 2)
    roughness = looks[("Surface", "inputs:roughness")][1]
    assert roughness.shape == (2,) and ((0.2 <= roughness) & (roughness <= 0.9)).all()
    # Textured looks tint the texture; solid looks zero the texture and carry the color in the bias.
    bias = looks[("Texture", "inputs:bias")][1]
    textured = scale[:, :3].any(axis=1)
    assert (bias[textured] == 0).all() and (scale[~textured, :3] == 0).all()

    again, other = _looks(seed=7), _looks(seed=8)
    for key, (_, value) in looks.items():
        np.testing.assert_array_equal(value, again[key][1])
    assert any(not np.array_equal(value, other[key][1]) for key, (_, value) in looks.items())


def test_lights_inside_an_asset_are_switched_off(monkeypatch):
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateInMemory()
    robot = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot").GetPrim()
    UsdLux.DomeLight.Define(stage, "/World/envs/env_0/Robot/DomeLight")
    UsdLux.DomeLight.Define(stage, "/World/skyLight")
    monkeypatch.setattr(sim_utils, "find_matching_prims", lambda path: [robot])
    asset = SimpleNamespace(cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot"))
    scene = SimpleNamespace(articulations={"robot": asset}, rigid_objects={})

    deactivate_asset_lights(SimpleNamespace(scene=scene), None)

    assert not stage.GetPrimAtPath("/World/envs/env_0/Robot/DomeLight").IsActive()
    assert robot.IsActive() and stage.GetPrimAtPath("/World/skyLight").IsActive()
