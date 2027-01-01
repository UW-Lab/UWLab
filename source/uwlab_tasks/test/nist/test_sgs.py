# Copyright (c) 2024-2027, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU regressions for the SGS sampling and symmetric point-cloud policy contract."""

import gymnasium as gym
import importlib
import torch
from tensordict import TensorDict

import pytest
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution
from rsl_rl.utils import resolve_callable

from uwlab_tasks.manager_based.manipulation.nist import TASK_CONFIGS
from uwlab_tasks.manager_based.manipulation.nist.agents.rsl_rl_ppo_cfg import NISTSim2RealPPORunnerCfg
from uwlab_tasks.manager_based.manipulation.nist.mdp.events import beta_sampling_probs, match_friction
from uwlab_tasks.manager_based.manipulation.nist.utils.state_buffer import StateBuffer


def test_symmetric_policy_forward_backward():
    cfg = NISTSim2RealPPORunnerCfg()
    assert cfg.obs_groups["actor"] == cfg.obs_groups["critic"]
    observations = TensorDict({"proprio": torch.randn(8, 25), "pointcloud": torch.randn(8, 1152)}, batch_size=[8])
    for role, outputs in [("actor", 7), ("critic", 1)]:
        kwargs = getattr(cfg, role).to_dict()
        model = resolve_callable(kwargs.pop("class_name"))(observations, cfg.obs_groups, role, outputs, **kwargs)
        result = model(observations)
        assert result.shape == (8, outputs)
        assert torch.isfinite(result).all()
        result.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if role == "actor":
            assert type(model.distribution) is HeteroscedasticGaussianDistribution
            raw = torch.zeros(8, 2, 7)
            raw[:, 0, :] = 2.0
            torch.testing.assert_close(model.distribution.deterministic_output(raw), raw[:, 0, :])
            torch.testing.assert_close(model.distribution.as_deterministic_output_module()(raw), raw[:, 0, :])
            model(observations, stochastic_output=True)
            assert torch.isfinite(model.distribution.log_prob(result)).all()
            assert torch.isfinite(model.distribution.entropy).all()


@pytest.mark.parametrize("task", TASK_CONFIGS)
def test_six_task_observation_and_pad_contract(task):
    spec = gym.spec(f"UW-{task}-Ur7e-v0")
    assert spec.kwargs["rsl_rl_cfg_entry_point"].endswith(":NISTSim2RealPPORunnerCfg")
    module, name = TASK_CONFIGS[task]
    cfg = getattr(importlib.import_module(f"uwlab_tasks.manager_based.manipulation.nist.{module}"), name)()
    from isaaclab_newton.physics import NewtonCfg

    assert isinstance(cfg.sim.physics, NewtonCfg)
    from isaaclab.envs.mdp.actions import BinaryJointPositionActionCfg

    assert type(cfg.actions.gripper) is BinaryJointPositionActionCfg
    assert spec.entry_point.endswith(":AssemblyNewtonEnv")
    assert cfg.physics_collision_asset_names == ("robot", "rod", "nistboard", "bolt")
    assert cfg.physics_failure_reward_rate == -1.0
    assert cfg.sim.physics.solver_cfg.impratio == 10
    assert cfg.sim.physics.solver_cfg.cone == "elliptic"
    assert cfg.sim.physics.collision_decimation == 4  # two collision refreshes per 100 Hz tick
    assert cfg.physics_asset_contact_gap == 0.002 and cfg.physics_static_pair_filter
    assert cfg.physics_contact_solref == (0.005, 1.0)  # 5 ms contacts
    assert cfg.observations.proprio.joint_pos.clip == (-6.3, 6.3)
    assert cfg.observations.pointcloud.scene_pc.clip == (-4.0, 4.0)
    assert cfg.actions.arm.scale_xyz_axisangle == (0.02, 0.02, 0.02, 0.02, 0.02, 0.2)
    assert cfg.scene.replicate_physics is True
    assert cfg.sim.dt == 0.01
    assert cfg.sim.physics.num_substeps == 8
    assert cfg.observations.pointcloud.enable_corruption is False
    assert cfg.events.reset_positioning.params["sgs"] is True
    assert "sysid_event" not in cfg.curriculum.gravity.params
    assert "dynamics_progress" not in cfg.events.randomize_arm_sysid.params
    assert cfg.scene.robot.actuators["gripper"].armature == 0.01
    material = cfg.events.rand_material_robot.params
    assert material["static_friction_range"] == (2.0, 2.0)
    assert material["dynamic_friction_range"] == (2.0, 2.0)
    # the held part draws one friction, and the part it goes into copies it
    material = cfg.events.rand_material_rod.params
    assert material["static_friction_range"] == ((0.1, 0.4) if task == "Nut-Thread" else (0.1, 0.6))
    events = vars(cfg.events)
    for name in ["rand_material_board"] + ["rand_material_bolt"] * (task == "Nut-Thread"):
        assert events[name].func is match_friction and events[name].params["source_cfg"].name == "rod"
        assert list(events).index("rand_material_rod") < list(events).index(name)


def test_loose_parts_start_over_the_table():
    from uwlab_tasks.manager_based.manipulation.nist.env_cfg import ROD_AIR_RANGE
    from uwlab_tasks.manager_based.manipulation.nist.nut_thread_env_cfg import NUT_AIR_RANGE

    assert {k: v for k, v in NUT_AIR_RANGE.items() if k != "z"} == {k: v for k, v in ROD_AIR_RANGE.items() if k != "z"}
    assert NUT_AIR_RANGE["z"][1] < ROD_AIR_RANGE["z"][1]
    # The table spans x -0.143 to 0.943 and y -0.682 to 0.682.
    assert -0.1 < ROD_AIR_RANGE["x"][0] and ROD_AIR_RANGE["x"][1] < 0.9 and max(map(abs, ROD_AIR_RANGE["y"])) < 0.65


def test_match_friction_copies_one_value_to_every_shape():
    from types import SimpleNamespace as NS

    import warp as wp

    mu = {"rod": torch.tensor([[[0.2, 0.9]], [[0.4, 0.7]]]), "bolt": torch.ones(2, 1, 3)}
    changes = []
    scene = {k: NS(root_view=NS(get_attribute=lambda name, model, v=v: wp.from_torch(v))) for k, v in mu.items()}
    env = NS(sim=NS(backend_manager=NS(backend=NS(model=None), add_model_change=changes.append)), scene=scene)
    match_friction(env, None, NS(name="bolt"), NS(name="rod"))
    torch.testing.assert_close(mu["bolt"], torch.tensor([[[0.2] * 3], [[0.4] * 3]]))
    torch.testing.assert_close(mu["rod"], torch.tensor([[[0.2] * 2], [[0.4] * 2]]))
    assert len(changes) == 1


def test_state_bank_round_trip(tmp_path):
    buffer = StateBuffer(6, 5, torch.device("cpu"))
    states = torch.randn(6, 5)
    buffer.add(states)
    tags = torch.tensor([0, 1, 2, 0, 1, 2])
    buffer.set_tags(torch.arange(6), tags)
    buffer.set_tag_names(["air", "assembled", "grasped"])
    path = str(tmp_path / "bank.pt")
    buffer.save(path)
    loaded = StateBuffer(6, 5, torch.device("cpu"))
    loaded.load(path)
    torch.testing.assert_close(loaded.data, states)
    torch.testing.assert_close(loaded.tags, tags)
    assert loaded.tag_names == buffer.tag_names
    assert loaded.is_full


@pytest.mark.parametrize("rates", [[0.0] * 6, [1.0] * 6, [0.0, 0.5, 1.0]])
def test_sgs_saturated_success_rates_remain_sampleable(rates):
    probabilities = beta_sampling_probs(torch.tensor(rates), eps=1e-4)
    assert torch.isfinite(probabilities).all()
    assert (probabilities > 0).all()
    torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
    if len(rates) == 3:
        assert probabilities[1] > probabilities[0]
        assert probabilities[1] > probabilities[2]


def test_geometry_hashing_uses_only_source_and_scopes_cache(monkeypatch):
    import isaaclab.sim as sim
    import isaaclab.sim.utils as utils
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from uwlab_tasks.manager_based.manipulation.nist.utils.rigid_object_hasher import RigidObjectHasher

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/envs/env_0/Object")
    root.AddTranslateOp().Set(Gf.Vec3d(10, 20, 30))
    cube = UsdGeom.Cube.Define(stage, str(root.GetPath()) + "/collision")
    cube.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    monkeypatch.setattr(utils, "get_current_stage", lambda: stage)
    traversals = []
    real_query = sim.get_all_matching_child_prims

    def query(path, **kwargs):
        traversals.append(path)
        return real_query(path, stage=stage, **kwargs)

    monkeypatch.setattr(sim, "get_all_matching_child_prims", query)
    pattern = "/World/envs/env_[^/]+/Object"
    hasher = RigidObjectHasher(64, pattern)
    assert traversals == ["/World/envs/env_0/Object"]
    assert hasher.num_root == 64
    torch.testing.assert_close(hasher.collider_rel_pos, torch.tensor([[1.0, 2.0, 3.0]]).repeat(64, 1))
    assert hasher.collider_prim_env_ids.tolist() == list(range(64))
    assert all(p == cube.GetPrim() for p in hasher.collider_prims)
    RigidObjectHasher(64, pattern)
    assert len(traversals) == 1
    assert RigidObjectHasher(4, pattern).num_root == 4  # no stale 64-env cache
    # Heterogeneous scenes cannot silently substitute the source geometry.
    with pytest.raises(ValueError, match="not valid"):
        RigidObjectHasher(2, pattern, replicate_physics=False)


def test_newton_sysid_maps_sliding_friction_and_partial_envs():
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp.events import randomize_arm_from_sysid

    calls = {}

    class Robot:
        device = "cpu"
        actuators = {"arm": object()}

        def write_joint_armature_to_sim(self, values, **kwargs):
            calls["armature"] = values

        def write_joint_friction_coefficient_to_sim_index(self, **kwargs):
            calls["friction"] = kwargs

    term = object.__new__(randomize_arm_from_sysid)
    term.robot = Robot()
    term.joint_ids = [0, 1]
    term.actuator_name = "arm"
    term._armature = torch.tensor([1.0, 2.0])
    term._static_friction = torch.tensor([10.0, 20.0])
    term._dynamic_ratio = torch.tensor([0.5, 0.8])
    term._viscous_friction = torch.tensor([3.0, 4.0])
    term(SimpleNamespace(), torch.tensor([1, 3]), None, None, "arm", scale_range=(1.0, 1.0))
    target_armature = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    torch.testing.assert_close(calls["armature"], target_armature)
    friction = calls["friction"]
    torch.testing.assert_close(friction["joint_friction_coeff"], torch.tensor([[5.0, 16.0], [5.0, 16.0]]))
    torch.testing.assert_close(friction["joint_viscous_friction_coeff"], torch.tensor([[3.0, 4.0], [3.0, 4.0]]))
    assert friction["env_ids"].tolist() == [1, 3]
    assert "joint_dynamic_friction_coeff" not in friction


def test_four_gpu_layout_and_atomic_checkpoint(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner

    from uwlab_tasks.manager_based.manipulation.nist.utils.training import rank_layout

    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")
    layout = rank_layout(tmp_path, 42, 16384)
    assert layout["global_num_envs"] == 65536
    assert layout["seed"] == 44
    assert layout["rank_output"] == tmp_path / "rank_2"
    published = []
    runner = object.__new__(AtomicOnPolicyRunner)
    runner.current_learning_iteration = 100
    runner.alg = SimpleNamespace(save=lambda: {"actor": {"weight": torch.ones(1)}, "optimizer": {"step": 1}})
    runner.logger = SimpleNamespace(save_model=lambda path, iteration: published.append((path, iteration)))
    path = tmp_path / "model_100.pt"
    runner.save(str(path))
    saved = torch.load(path, weights_only=False)
    assert saved["iter"] == 100
    assert saved["optimizer"]["step"] == 1
    assert not path.with_suffix(".pt.tmp").exists()
    assert published == [(str(path), 100)]


def test_checkpoint_restores_gravity_curriculum_and_sgs(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner

    def env(difficulties, frac, success):
        gravity = SimpleNamespace(current_adr_difficulties=difficulties, difficulty_frac=frac, published=0)
        gravity._publish_progress = lambda _env: setattr(gravity, "published", gravity.published + 1)
        reset = SimpleNamespace(success_rate=success)
        # The curriculum manager has no term lookup; its processed configuration holds the term.
        unwrapped = SimpleNamespace(
            curriculum_manager=SimpleNamespace(cfg=SimpleNamespace(gravity=SimpleNamespace(func=gravity))),
            event_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=reset)),
        )
        return SimpleNamespace(unwrapped=unwrapped), gravity, reset

    def runner(environment):
        r = object.__new__(AtomicOnPolicyRunner)
        r.env, r.current_learning_iteration = environment, 7
        r.alg = SimpleNamespace(save=lambda: {}, load=lambda *a, **k: None)
        r.logger = SimpleNamespace(save_model=lambda *a: None)
        return r

    trained, _, _ = env(torch.full((4,), 6.0), 0.6, torch.tensor([0.2, 0.7, 0.9]))
    path = tmp_path / "model_7.pt"
    runner(trained).save(str(path))

    fresh, gravity, reset = env(torch.zeros(4), 0.0, torch.full((3,), 0.5))
    # Only the environment-state restore is under test; skip RSL-RL's model/optimizer load, which returns the infos.
    from rsl_rl.runners import OnPolicyRunner

    monkeypatch.setattr(
        OnPolicyRunner, "load", lambda self, path, *args, **kwargs: torch.load(path, weights_only=False)["infos"]
    )
    runner(fresh).load(str(path))
    torch.testing.assert_close(gravity.current_adr_difficulties, torch.full((4,), 6.0))
    assert gravity.difficulty_frac == 0.6 and gravity.published == 1
    torch.testing.assert_close(reset.success_rate, torch.tensor([0.2, 0.7, 0.9]))

    # Played with env.curriculum.gravity=null: the saved gravity is skipped and the SGS rates still load.
    fixed, _, reset = env(torch.zeros(4), 0.0, torch.full((3,), 0.5))
    fixed.unwrapped.curriculum_manager.cfg.gravity = None
    runner(fixed).load(str(path))
    torch.testing.assert_close(reset.success_rate, torch.tensor([0.2, 0.7, 0.9]))


def test_checkpoint_keeps_sgs_success_windows(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from rsl_rl.runners import OnPolicyRunner

    from uwlab_rl.rsl_rl.runner import AtomicOnPolicyRunner

    from uwlab_tasks.manager_based.manipulation.nist.utils.success_monitor import SuccessMonitor

    def env():
        rate = torch.full((3,), 0.5)
        reset = SimpleNamespace(success_rate=rate, success_monitor=SuccessMonitor(3, 4, "cpu", rate))
        get = lambda name: SimpleNamespace(func=reset)  # noqa: E731
        return SimpleNamespace(unwrapped=SimpleNamespace(event_manager=SimpleNamespace(get_term_cfg=get))), reset

    def runner(environment):
        r = object.__new__(AtomicOnPolicyRunner)
        r.env, r.current_learning_iteration = environment, 7
        r.alg = SimpleNamespace(save=lambda: {}, load=lambda *a, **k: None)
        r.logger = SimpleNamespace(save_model=lambda *a: None)
        return r

    trained, reset = env()
    reset.success_monitor.success_update(torch.tensor([1, 1, 1]), torch.tensor([1.0, 1.0, 1.0]))
    path = tmp_path / "model_7.pt"
    runner(trained).save(str(path))

    fresh, reset = env()
    monkeypatch.setattr(
        OnPolicyRunner, "load", lambda self, path, *args, **kwargs: torch.load(path, weights_only=False)["infos"]
    )
    runner(fresh).load(str(path))
    # One failure after three recorded successes: the saved window continues instead of restarting at zero.
    reset.success_monitor.success_update(torch.tensor([1]), torch.tensor([0.0]))
    torch.testing.assert_close(reset.success_rate, torch.tensor([0.5, 0.75, 0.5]))


def test_collision_capacity_scales_with_rank_batch_and_preserves_overrides():
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.utils.training import size_collision_buffers

    collision = SimpleNamespace(max_triangle_pairs=1_000_000)
    cfg = SimpleNamespace(
        sim=SimpleNamespace(
            physics=SimpleNamespace(collision_cfg=collision, solver_cfg=SimpleNamespace(njmax=512, nconmax=128))
        ),
        scene=SimpleNamespace(num_envs=128),
    )
    assert size_collision_buffers(cfg) == 1_048_576
    assert cfg.sim.physics.solver_cfg.nconmax == 512
    assert cfg.sim.physics.solver_cfg.njmax == 2304
    cfg.scene.num_envs = 16384
    assert size_collision_buffers(cfg) == 134_217_728
    collision.max_triangle_pairs = 200_000_000
    assert size_collision_buffers(cfg) == 200_000_000
    cfg.sim.physics.solver_cfg.nconmax = 1024
    cfg.sim.physics.solver_cfg.njmax = 8192
    size_collision_buffers(cfg)
    assert cfg.sim.physics.solver_cfg.nconmax == 1024
    assert cfg.sim.physics.solver_cfg.njmax == 8192


def test_gravity_leaves_sysid_unchanged_on_initialization_promotion_and_demotion():
    from types import SimpleNamespace

    from isaaclab.managers import CurriculumTermCfg

    from uwlab_tasks.manager_based.manipulation.nist.mdp.curriculum import GravityCurriculum

    terms = {
        "variable_gravity": SimpleNamespace(params={}),
        "randomize_arm_sysid": SimpleNamespace(params={}),
    }
    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        success=torch.tensor(1.0),
        event_manager=SimpleNamespace(get_term_cfg=terms.__getitem__),
    )
    cfg = CurriculumTermCfg(
        func=GravityCurriculum,
        params={
            "init_difficulty": 5,
            "success_rate_callback": "env.success",
        },
    )
    term = GravityCurriculum(cfg, env)

    def check(expected):
        assert term.difficulty_frac == pytest.approx(expected)
        assert terms["randomize_arm_sysid"].params == {}
        gravity = terms["variable_gravity"].params["gravity_distribution_params"]
        assert gravity[0][2] == pytest.approx(-9.81 * expected)
        assert gravity[0] == gravity[1]

    check(0.5)  # Nonzero resume difficulty is published before the first reset.
    term(env, torch.arange(4))
    check(0.6)
    env.success = torch.tensor(0.0)
    term(env, torch.arange(4))
    check(0.5)


def test_pinned_robot_asset_authors_mass_topology_and_gear_settings():
    from isaaclab.utils.assets import retrieve_file_path
    from pxr import Usd, UsdPhysics

    from uwlab_assets.robots.ur7e import UR7E_ROBOTIQ_2F85_USD

    stage = Usd.Stage.Open(retrieve_file_path(UR7E_ROBOTIQ_2F85_USD))
    root = str(stage.GetDefaultPrim().GetPath())
    for body, mass in {
        "robotiq_base_link/collisions/d415_and_cable": 1e-6,
        "robotiq_base_link/collisions/D415_to_Robotiq_Mount": 0.03,
        "left_outer_knuckle": 0.00853,
        "right_outer_knuckle": 0.00853,
    }.items():
        assert UsdPhysics.MassAPI(stage.GetPrimAtPath(f"{root}/{body}")).GetMassAttr().Get() == pytest.approx(mass)
    for side in ("left", "right"):
        joint = UsdPhysics.RevoluteJoint.Get(stage, f"{root}/{side}_inner_finger_knuckle_joint")
        assert joint.GetBody0Rel().GetTargets()[0].name == f"{side}_inner_knuckle"
        assert joint.GetBody1Rel().GetTargets()[0].name == f"{side}_inner_finger"
        loop = UsdPhysics.RevoluteJoint.Get(stage, f"{root}/{side}_inner_finger_joint")
        assert loop.GetExcludeFromArticulationAttr().Get()
        for suffix in ("inner_knuckle_joint", "inner_finger_knuckle_joint"):
            prim = stage.GetPrimAtPath(f"{root}/{side}_{suffix}")
            assert not any("Mimic" in schema for schema in prim.GetMetadata("apiSchemas").GetAppliedItems())
        inertia = UsdPhysics.MassAPI(stage.GetPrimAtPath(f"{root}/{side}_outer_knuckle")).GetDiagonalInertiaAttr().Get()
        assert tuple(inertia) == pytest.approx((2.89e-6, 1.87e-6, 1.22e-6))
    gear = stage.GetPrimAtPath(f"{root}/right_outer_knuckle_joint")
    assert "MjcEqualityJointAPI" in gear.GetMetadata("apiSchemas").GetAppliedItems()
    assert gear.GetRelationship("newton:mimicJoint").GetTargets()[0].name == "finger_joint"
    assert gear.GetAttribute("newton:mimicCoef1").Get() == 1.0
    assert list(gear.GetAttribute("mjc:solref").Get()) == pytest.approx([0.0025, 1.0])
    assert list(gear.GetAttribute("mjc:solimp").Get()) == pytest.approx([0.9999, 0.9999, 0.001, 0.5, 2.0])


@pytest.mark.parametrize("sgs", [True, False])
def test_reset_sampling_preserves_sgs_and_partial_resets(monkeypatch, sgs):
    from types import SimpleNamespace

    from uwlab_tasks.manager_based.manipulation.nist.mdp import events

    term = object.__new__(events.reset_accumulator)
    term.precollecting_phase = False
    term.sgs = sgs
    term.sgs_eps = 1e-4
    term.buffer_size = 3
    term.success_rate = torch.tensor([0.0, 0.5, 1.0])
    term.sampled_slots = torch.full((4,), -1, dtype=torch.long)
    term.sampled_tags = torch.full((4,), -1, dtype=torch.long)
    term.names = ["air", "assembled", "grasped"]
    term.readback_asset_pair = None
    term._tag_membership = None
    states = torch.arange(6).reshape(3, 2).float()
    term.buffer = SimpleNamespace(tags=torch.arange(3), sample=lambda ids: states[ids])
    writes = []
    monkeypatch.setattr(events, "set_reset_state", lambda env, data, ids, *a, **kw: writes.append((data, ids)))
    env = SimpleNamespace(device="cpu", num_envs=4, extras={})
    ids = torch.tensor([1, 3])
    term(env, ids, None)
    expected = events.beta_sampling_probs(term.success_rate, 0.5, 1.0, 2.0, 1e-4) if sgs else torch.full((3,), 1 / 3)
    torch.testing.assert_close(term.last_sampling_probs, expected)
    log = env.extras["log"]
    torch.testing.assert_close(torch.stack([log[f"SGS/prob/{name}"] for name in term.names]), expected)
    torch.testing.assert_close(torch.stack([log[f"SGS/success_rate/{name}"] for name in term.names]), term.success_rate)
    if sgs:
        assert expected[1] > expected[0] and expected[1] > expected[2]
    assert term.sampled_slots[[0, 2]].tolist() == [-1, -1]
    assert term.sampled_tags[[0, 2]].tolist() == [-1, -1]
    torch.testing.assert_close(term.sampled_tags[ids], term.buffer.tags[term.sampled_slots[ids]])
    torch.testing.assert_close(writes[0][0], states[term.sampled_slots[ids]])
    torch.testing.assert_close(writes[0][1], ids)


def test_velocity_clamp_preserves_nonfinite_evidence_and_unlimited_dofs():
    import warp as wp

    from uwlab_tasks.manager_based.manipulation.newton_safety import clamp_velocity

    wp.init()
    qd = wp.array([4.0, -6.0, 0.5, float("nan"), 7.0], dtype=wp.float32, device="cpu")
    limits = wp.array([2.0, 3.0, 1.0, 1.0, 0.0], dtype=wp.float32, device="cpu")
    stats = wp.zeros(4, dtype=wp.float32, device="cpu")
    wp.launch(clamp_velocity, dim=5, inputs=[qd, limits, stats], device="cpu")
    values = wp.to_torch(qd)
    torch.testing.assert_close(values[[0, 1, 2, 4]], torch.tensor([2.0, -3.0, 0.5, 7.0]))
    assert torch.isnan(values[3])  # termination must still see the original failure
    torch.testing.assert_close(wp.to_torch(stats), torch.tensor([2.0, 1.0, 2.0, 1.0]))


def test_solver_cleanup_only_touches_invalid_values_in_failed_worlds():
    from types import SimpleNamespace

    import warp as wp

    from uwlab_tasks.manager_based.manipulation.newton_safety import clear_solver

    data = SimpleNamespace(
        nworld=2, state=wp.array([[float("nan"), 2.0], [float("nan"), 3.0]], dtype=wp.float32, device="cpu")
    )
    env = SimpleNamespace(
        sim=SimpleNamespace(
            backend_manager=SimpleNamespace(backend=SimpleNamespace(solver=SimpleNamespace(mjw_data=data)))
        )
    )
    clear_solver(env, torch.tensor([True, False]))
    actual = wp.to_torch(data.state)
    torch.testing.assert_close(actual[0], torch.tensor([0.0, 2.0]))
    assert torch.isnan(actual[1, 0])
    assert actual[1, 1] == 3.0
