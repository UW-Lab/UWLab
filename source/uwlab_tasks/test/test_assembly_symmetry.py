# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU geometry regressions; deliberately independent of simulator startup."""

import importlib.util
import math
import sys
import torch
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "uwlab_tasks/manager_based/manipulation"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load("uwlab_tasks.manager_based.manipulation.assembly_symmetry_cfg", "assembly_symmetry_cfg.py")
s = _load("symmetry", "assembly_symmetry.py")


class SymmetryTests(unittest.TestCase):
    def test_group_counts(self):
        counts = [2, 4, 40, 2, 1, 2, 2, 8, 1, 1, 24, 4, 1]
        self.assertEqual([len(v[0]) for v in s.SPECS.values()], counts)
        for qs, _, _ in s.SPECS.values():
            for i, q in enumerate(qs):
                for r in qs[:i]:
                    self.assertLess(abs(float(q @ r)), 1 - 1e-8)

    def test_every_equivalent_pose_in_arbitrary_world_frame(self):
        for key, (qs, center, _) in s.SPECS.items():
            n = len(qs)
            target_q = s.mul(s._axis(0, 0.7), s._axis(2, 1.1)).repeat(n, 1)
            target_p = torch.tensor([0.3, -0.2, 0.8], dtype=torch.float64).repeat(n, 1)
            q = torch.stack(qs)
            c = torch.tensor(center, dtype=torch.float64).repeat(n, 1)
            pos = target_p + s.apply(target_q, c - s.apply(q, c))
            quat = s.mul(target_q, q)
            a, d = s.pose_error(pos, quat, target_p, target_q, key)
            self.assertLess(float(a.max()), 1e-7, key)
            self.assertLess(float(d.abs().max()), 1e-7, key)
            a2, d2 = s.pose_error(pos, -quat, target_p, -target_q, key)
            torch.testing.assert_close(a, a2)
            torch.testing.assert_close(d, d2)

    def test_reset_success_agreement(self):
        torch.manual_seed(42)
        for key in s.SPECS:
            p = torch.zeros(256, 3, dtype=torch.float64)
            q = s._axis(0, 0.23).repeat(256, 1)
            rp, rq = s.sample_pose(p, q, key)
            a, d = s.pose_error(rp, rq, p, q, key)
            self.assertLess(float(a.max()), 1e-7, key)
            self.assertLess(float(d.abs().max()), 1e-7, key)

    def test_wrong_angles_rejected(self):
        p = torch.zeros(1, 3, dtype=torch.float64)
        q = s._I[None]
        for key, axis, angle in [
            ("nist_bnc", 2, math.pi / 2),
            ("nist_waterproof", 2, math.pi),
            ("nist_gear", 2, math.pi / 40),
            ("omni_rectangle", 2, math.pi / 2),
            ("nist_nut", 1, math.pi),
        ]:
            a, _ = s.pose_error(p, s._axis(axis, angle)[None], p, q, key)
            self.assertGreater(float(a), 0.025, key)

    def test_seated_nut_counts_at_any_yaw(self):
        p = torch.zeros(1, 3, dtype=torch.float64)
        yaw = s._axis(2, 1.234)[None]
        any_yaw, _ = s.pose_error(p, yaw, p, s._I[None], "nist_nut_any_yaw")
        one_yaw, _ = s.pose_error(p, yaw, p, s._I[None], "nist_nut")
        self.assertLess(float(any_yaw), 1e-8)
        self.assertGreater(float(one_yaw), 1.0)
        tilt, _ = s.pose_error(p, s._axis(0, 0.1)[None], p, s._I[None], "nist_nut_any_yaw")
        self.assertAlmostEqual(float(tilt), 0.1, 6)

    def test_assembly_errors_ignore_only_equivalent_rotations(self):
        half_turn, quarter_turn = math.pi, math.pi / 2
        # asset, mating point in the asset frame, rotation axis, angle, expected yaw error
        for stem, offset, axis, angle, yaw_error in [
            ("drawer_bottom", (0.0, 0.0, 0.0), 2, 0.0, 0.0),
            ("drawer_bottom", (0.0, 0.0, 0.0), 2, -quarter_turn, quarter_turn),
            ("drawer_bottom", (0.0, 0.0, 0.0), 2, half_turn, half_turn),
            ("insertive_cube", (0.0, 0.0, -0.02), 2, quarter_turn, 0.0),
            ("insertive_cube", (0.0, 0.0, -0.02), 2, quarter_turn + 0.3, 0.3),
            ("insertive_cube", (0.0, 0.0, -0.02), 0, quarter_turn, 0.0),
            ("rectangle", (0.0, 0.015, 0.06), 2, half_turn, 0.0),
            ("peg", (0.0, 0.0, 0.0), 2, quarter_turn - 0.1, 0.1),
        ]:
            target_p = torch.tensor([[0.3, -0.2, 0.8]], dtype=torch.float64)
            target_q = s.mul(s._axis(0, 0.7), s._axis(2, 1.1))[None]
            offset_p = torch.tensor([offset], dtype=torch.float64)
            root_p = target_p - s.apply(target_q, offset_p)
            root_q = s.mul(target_q, s._axis(axis, angle)[None])
            distance, tilt, yaw = s.assembly_errors(
                root_p, root_q, offset_p, s._I[None], target_p, target_q, f"/any/{stem}_collision.usd"
            )
            self.assertAlmostEqual(float(tilt), 0.0, 6, stem)
            self.assertAlmostEqual(float(yaw), yaw_error, 6, stem)
            if yaw_error == 0.0:
                self.assertAlmostEqual(float(distance), 0.0, 6, stem)

    def test_flips_do_not_teleport_off_center_objects(self):
        for key in ["nist_rect", "nist_nut"]:
            qs, c, _ = s.SPECS[key]
            q = qs[-1][None]
            p = torch.zeros(1, 3, dtype=torch.float64)
            a, d = s.pose_error(p, q, p, s._I[None], key)
            self.assertGreater(float(d.norm()), 0.03, key)
        c = s.SPECS["nist_nut"][1][2]
        self.assertAlmostEqual(2 * c, 0.038311902433633804)

    def test_position_error_and_axial_convention(self):
        p = torch.zeros(1, 3, dtype=torch.float64)
        q = s._I[None]
        for key in s.SPECS:
            a, d = s.pose_error(p + torch.tensor([0.001, 0.002, -0.003]), q, p, q, key)
            torch.testing.assert_close(
                d, torch.tensor([[0.001, 0.002, -0.003]], dtype=torch.float64), atol=1e-8, rtol=0
            )
        for key in ["nist_rod", "omni_cupcake"]:
            a, _ = s.pose_error(p, s._axis(2, 1.234)[None], p, q, key)
            self.assertLess(float(a), 1e-8)
        a, _ = s.pose_error(p, s._Y[None], p, q, "omni_cupcake")
        self.assertGreater(float(a), 3.0)


if __name__ == "__main__":
    unittest.main()
