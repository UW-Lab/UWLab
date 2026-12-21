# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU regressions for NIST grasp initialization and keyed connector goals."""

import ast
import math
import torch
import unittest
from types import SimpleNamespace as NS

from test_assembly_symmetry_wiring import ROOT, Offset, s, source_definition

NIST = ROOT / "nist"
grasp = source_definition(NIST / "mdp/events.py", "grasp_held_asset")
grasp.__globals__["math"] = math
metrics = source_definition(NIST / "mdp/task.py", "_assembled_metrics_from_root_poses")
metrics.__globals__["pose_error"] = s.pose_error
touch_range = source_definition(NIST / "assembly_keypoints.py", "ObjectGeometryCfg", "grasped_theta_range")
touch_range.__globals__["math"] = math


def geometries():
    env = dict(Offset=Offset, ObjectGeometryCfg=lambda **kw: NS(**kw), math=math)
    wanted = {
        "RECTANGULAR_PEG_16MM",
        "CONNECTOR_WATERPROOF_PLUG",
        "CONNECTOR_BNC_PLUG",
        "GEAR_MEDIUM",
        "ROD_16MM",
        "NUT_M16",
    }
    for n in ast.parse((NIST / "assembly_keypoints.py").read_text()).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in wanted:
            exec(compile(ast.Module(body=[n], type_ignores=[]), "geometry", "exec"), env)
    return {key: env[key] for key in wanted}


class GraspTests(unittest.TestCase):
    def test_factory_grasp_frames_and_touch_angles(self):
        geoms = geometries()
        rect = geoms["RECTANGULAR_PEG_16MM"]
        self.assertEqual(rect.grasp_offset.pos, (0.0, 0.0, 0.0425))
        self.assertEqual(rect.grasp_offset.quat, (0.0, 0.0, 1.0, 0.0))
        for name, value in [
            ("RECTANGULAR_PEG_16MM", 0.699132),
            ("CONNECTOR_WATERPROOF_PLUG", 0.496661),
            ("CONNECTOR_BNC_PLUG", 0.662384),
            ("GEAR_MEDIUM", 0.428600),
            ("ROD_16MM", 0.642390),
            ("NUT_M16", 0.571250),
        ]:
            self.assertEqual(touch_range(geoms[name]), (value, value))
        self.assertIsNone(touch_range(NS(grasp_touch_theta_newton=None)))

    def test_touch_angle_respects_native_joint_coupling_and_limits(self):
        coupling = {"finger": 1.0, "right": 1.0, "left": -1.0}
        writes = []
        robot = NS(
            joint_names=list(coupling),
            data=NS(joint_pos_limits=NS(torch=torch.tensor([[[0.0, 0.785]] * 3]))),
            write_joint_position_to_sim=lambda **kw: writes.append(kw),
        )
        env = NS(device="cpu", num_envs=64, scene={"robot": robot})
        for theta in [0.702, 0.5, 0.666, 0.43]:
            grasp(env, torch.arange(64), NS(name="robot"), coupling, theta_range=(theta, theta))
            torch.testing.assert_close(writes[-1]["position"], torch.tensor([theta, theta, -theta]).repeat(64, 1))
        grasp(env, torch.arange(64), NS(name="robot"), coupling, theta_range=(-0.1, 0.1))
        self.assertGreaterEqual(float(writes[-1]["position"][:, 0].min()), 0)
        self.assertLessEqual(float(writes[-1]["position"][:, 0].max()), 0.1)
        for interval in [(1.0, 2.0), (0.7, 0.6), (float("nan"), 0.2)]:
            with self.assertRaises(ValueError):
                grasp(env, torch.arange(64), NS(name="robot"), coupling, theta_range=interval)

    def test_all_three_families_randomize_the_gripper(self):
        make = source_definition(NIST / "env_cfg.py", "make_reset_positioning")
        g = make.__globals__
        g.update(EventTerm=lambda **kw: NS(**kw), SceneEntityCfg=lambda name, **kw: NS(name=name, **kw))
        funcs = [
            "grasp_held_asset",
            "reset_strategy_chooser",
            "reset_object_pose_uniform",
            "reset_ee_pose_uniform",
            "reset_held_asset_on_fixed_asset",
            "reset_held_asset_in_gripper",
        ]
        g["v2_mdp"] = NS(**{name: name for name in funcs})
        for name in ["ROD_AIR_RANGE", "GRASP_POSE_RANGE", "GRASPED_HOVER_POSE_RANGE", "HELD_ASSET_INHAND_RANGE"]:
            g[name] = {}
        g.update(
            ROD_INSERT_PROFILE=NS(),
            ROD_ASSEMBLY_FRACTION_RANGE=(0.0, 1.0),
            ROD_16MM=NS(grasp_offset=Offset(), assembled_offset=Offset()),
            NIST_BOARD=NS(assembled_offset=Offset()),
            GRIPPER_GRASP_OFFSET=Offset(),
            _UR7E_ARM_JOINTS=["arm"],
            _UR7E_EE_BODY=["tcp"],
            UR7E_GRIPPER_COUPLING={"finger": 1.0},
        )
        strategies = make().params["strategies"]
        for family in ["grasp_asset_in_air", "start_assembled", "start_grasped"]:
            close = strategies[family][-1]
            self.assertEqual(close.func, "grasp_held_asset")
            self.assertNotIn("theta_range", close.params)

    def test_actual_connector_success_metric_checks_yaw(self):
        geoms = geometries()
        p = torch.zeros(1, 3)
        q = s._I.float()[None]
        fixture = NS(assembled_offset=Offset())
        for name, valid in [
            ("CONNECTOR_WATERPROOF_PLUG", [0.0, 2 * math.pi]),
            ("CONNECTOR_BNC_PLUG", [0.0, math.pi, 2 * math.pi]),
        ]:
            held = geoms[name]
            target_p, target_q = held.assembled_offset.subtract(p, q)
            for angle in valid + [math.pi / 2]:
                actual_q = s.mul(target_q, s._axis(2, angle).float()[None])
                error, lateral, depth = metrics(target_p, actual_q, p, q, held, fixture)
                self.assertLess(float(lateral), 1e-6)
                self.assertLess(abs(float(depth)), 1e-6)
                if angle in valid:
                    self.assertLess(float(error), 1e-5)
                else:
                    self.assertGreater(float(error), 1.0)
            if name == "CONNECTOR_WATERPROOF_PLUG":
                error, _, _ = metrics(target_p, s._axis(2, math.pi).float()[None], p, q, held, fixture)
                self.assertGreater(float(error), 3.0)


class CollectionRegressionTests(unittest.TestCase):
    def test_collector_reports_missing_family_without_publishing_complete_bank(self):
        import importlib.util
        import json
        import tempfile
        from pathlib import Path

        spec = importlib.util.spec_from_file_location("state_buffer", NIST / "utils/state_buffer.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        collect = source_definition(NIST / "mdp/events.py", "reset_accumulator", "_precollect")

        class Progress:
            def __init__(self, **kw):
                pass

            def update(self, n):
                pass

            def close(self):
                pass

        collect.__globals__.update(
            tqdm=Progress,
            json=json,
            Path=Path,
            get_reset_state=lambda env, ids, assets, is_relative: torch.zeros(len(ids), 3),
        )

        class Chooser:
            names = ["air", "grasped"]
            term_samples = torch.tensor([0, 1])

            def __call__(self, env, ids, **kw):
                pass

        term = NS(func=Chooser(), params={})
        env = NS(num_envs=2, device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            for reject in [False, True]:
                path = str(Path(tmp) / ("fail.pt" if reject else "success.pt"))
                obj = NS(
                    buffer=module.StateBuffer(4, 3, "cpu"),
                    readback_asset_pair=None,
                    reset_assets=[],
                    balanced=True,
                    names=Chooser.names,
                    _tag_quotas=torch.tensor([2, 2]),
                    acceptance_conditions={"object_collision_free": lambda env, ids: torch.tensor([True, not reject])},
                    precollect_max_stalled_batches=2,
                    precollect_save_path=path,
                    precollecting_phase=True,
                )
                if reject:
                    with self.assertRaisesRegex(RuntimeError, "grasped.*0"):
                        collect(obj, env, term)
                    self.assertFalse(Path(path).exists())
                    report = json.loads(Path(path + ".partial.pt.json").read_text())
                    self.assertEqual(report["accepted_per_family"], {"air": 2, "grasped": 0})
                    self.assertGreater(report["rejections_by_condition"]["object_collision_free"]["grasped"], 0)
                    self.assertTrue(obj.precollecting_phase)
                else:
                    collect(obj, env, term)
                    self.assertTrue(obj.buffer.is_full)
                    self.assertFalse(obj.precollecting_phase)


if __name__ == "__main__":
    unittest.main()
