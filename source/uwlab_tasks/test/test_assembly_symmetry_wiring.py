# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise production reset callbacks on CPU without starting a simulator.

Only simulator storage/frame primitives are replaced. Callback bodies and Offset
methods are compiled directly from source, so this checks their integration with
the shared geometry rather than a second implementation of reset behavior.
"""

import ast
import dataclasses
import importlib.util
import sys
import torch
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1] / "uwlab_tasks/manager_based/manipulation"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load("uwlab_tasks.manager_based.manipulation.assembly_symmetry_cfg", "assembly_symmetry_cfg.py")
s = _load("symmetry", "assembly_symmetry.py")


def combine(p, q, dp, dq):
    return p + s.apply(q, dp.to(p)), s.mul(q, dq.to(q))


MATH = NS(combine_frame_transforms=combine, quat_apply=s.apply, quat_inv=s.inv)


def source_definition(path, name, method=None):
    node = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name
    )
    if method:
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method)

    class SharedImport(ast.NodeTransformer):
        def visit_ImportFrom(self, item):
            return ast.copy_location(ast.Pass(), item) if item.module == "assembly_symmetry" else item

    node = SharedImport().visit(node)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
        type_ignores=[],
    )
    env = dict(
        torch=torch,
        math_utils=MATH,
        configclass=dataclasses.dataclass,
        omni_id=s.omni_id,
        sample_pose=s.sample_pose,
        wp=NS(to_torch=lambda x: x.torch),
        _PROFILE_CACHE={},
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env[method or name]


Offset = source_definition(ROOT / "omnireset/assembly_keypoints.py", "Offset")
nist_spawn = source_definition(ROOT / "nist/mdp/events.py", "reset_held_asset_on_fixed_asset")


class Asset:
    def __init__(self, stem, p, q):
        self.cfg = NS(spawn=NS(usd_path=f"/frozen/{stem}.usd"))
        self.data = NS(root_pos_w=NS(torch=p.clone()), root_quat_w=NS(torch=q.clone()))
        self.written_ids = None

    def write_root_pose_to_sim(self, pose, env_ids):
        self.data.root_pos_w.torch[env_ids] = pose[:, :3]
        self.data.root_quat_w.torch[env_ids] = pose[:, 3:]

    def write_root_velocity_to_sim(self, velocity, env_ids):
        assert torch.count_nonzero(velocity) == 0

    def write_root_state_to_sim(self, root_state, env_ids):
        self.data.root_pos_w.torch[env_ids] = root_state[:, :3]
        self.data.root_quat_w.torch[env_ids] = root_state[:, 3:7]
        self.written_ids = env_ids
        assert torch.count_nonzero(root_state[:, 7:]) == 0


class WiringTests(unittest.TestCase):
    def test_actual_nist_profile_callback_preserves_all_task_equivalences(self):
        torch.manual_seed(44)
        n = 256
        p = torch.tensor([0.3, -0.2, 0.8]).repeat(n, 1)
        q = s.mul(s._axis(0, 0.4), s._axis(2, 0.7)).float().repeat(n, 1)
        mp = torch.tensor([[0.02, 0.03, 0.04]]).repeat(n, 1)
        mq = s._axis(2, 0.8).float().repeat(n, 1)
        profile = NS(class_type=lambda cfg: NS(sample=lambda interval, count, device: (mp[:count], mq[:count])))
        offset = Offset(pos=(0.01, -0.02, 0.003), quat=tuple(s._axis(0, 0.3).tolist()))
        for key in [k for k in s.SPECS if k.startswith("nist_")]:
            held, fixture = Asset(key, p, q), Asset("fixture", p, q)
            env = NS(device="cpu", num_envs=n, scene={"held": held, "fixed": fixture})
            ids = torch.arange(n)
            nist_spawn(env, ids, profile, offset, (0.0, 0.0), NS(name="fixed"), NS(name="held"), symmetry_id=key)
            target_p, target_q = offset.subtract(*combine(p, q, mp, mq))
            angle, delta = s.pose_error(
                held.data.root_pos_w.torch, held.data.root_quat_w.torch, target_p, target_q, key
            )
            self.assertLess(float(angle.max()), 2e-6, key)
            self.assertLess(float(delta.abs().max()), 2e-6, key)
            if len(s.SPECS[key][0]) > 1 or s.SPECS[key][2]:
                self.assertGreater(torch.unique(held.data.root_quat_w.torch, dim=0).shape[0], 1, key)


if __name__ == "__main__":
    unittest.main()
