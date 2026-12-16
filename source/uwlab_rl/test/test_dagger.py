# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU test of the RGB DAgger stack (uwlab_rl.rsl_rl.dagger) on a mock environment.

Set ``DAGGER_TEACHER_CKPT`` (and ``DAGGER_TEACHER_STD_MAX``) to also load a real PPO checkpoint.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import torch
import types
from pathlib import Path
from tensordict import TensorDict

_PKG = Path(__file__).resolve().parents[1] / "uwlab_rl" / "rsl_rl"
if "uwlab_rl.rsl_rl" not in sys.modules:  # import the RSL-RL helpers without Isaac Lab
    sys.modules.setdefault("uwlab_rl", types.ModuleType("uwlab_rl"))
    sub = types.ModuleType("uwlab_rl.rsl_rl")
    sub.__path__ = [str(_PKG)]
    sys.modules["uwlab_rl.rsl_rl"] = sub
dagger = importlib.import_module("uwlab_rl.rsl_rl.dagger")

from rsl_rl.env import VecEnv  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

N, A, HW = 40, 7, 64
TAGS = ["grasp_asset_in_air", "start_grasped", "start_assembled"]


class _Terms:
    def __init__(self, env):
        self.env = env
        self.active_terms = ["success", "time_out"]

    def get_term(self, name):
        return self.env.success if name == "success" else torch.zeros(N, dtype=torch.bool)


class _Reset:
    names = TAGS

    def __init__(self):
        self.sampled_tags = torch.zeros(N, dtype=torch.long)


class _Events:
    def __init__(self, func):
        self.active_terms = {"reset": ["reset_positioning"]}
        self.func = func

    def get_term_cfg(self, name):
        if name != "reset_positioning":
            raise ValueError(name)
        return types.SimpleNamespace(func=self.func, params={})


class MockEnv(VecEnv):
    def __init__(self, images: bool = True):
        self.num_envs, self.num_actions, self.device, self.max_episode_length = N, A, "cpu", 4
        self.episode_length_buf = torch.zeros(N, dtype=torch.long)
        self.cfg, self.images = {}, images
        self.success = torch.zeros(N, dtype=torch.bool)
        self.reset_term = _Reset()
        self.termination_manager = _Terms(self)
        self.event_manager = _Events(self.reset_term)
        self.g = torch.Generator().manual_seed(0)

    @property
    def unwrapped(self):
        return self

    def get_observations(self):
        r = lambda *s: torch.randn(N, *s, generator=self.g)  # noqa: E731
        obs = {"proprio": r(25), "pointcloud": r(1152), "student_proprio": r(19), "aux_target": r(18)}
        if self.images:
            obs |= {
                "side_rgb": torch.rand(N, 3, HW, HW, generator=self.g),
                "wrist_rgb": torch.rand(N, 3, HW, HW, generator=self.g),
            }
        return TensorDict(obs, batch_size=[N])

    def step(self, actions):
        assert actions.shape == (N, A) and torch.isfinite(actions).all()
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self.max_episode_length
        self.success = done & (torch.arange(N) % 2 == 0)
        self.episode_length_buf[done] = 0
        self.reset_term.sampled_tags[done] = torch.randint(0, 3, (int(done.sum()),), generator=self.g)
        return self.get_observations(), torch.zeros(N), done.long(), {"time_outs": done.clone(), "log": {}}


ACTOR = {
    "class_name": "uwlab_rl.rsl_rl.encoder_model:MLPEncoderModel",
    "hidden_dims": [512, 256, 128, 64],
    "activation": "elu",
    "obs_normalization": True,
    "distribution_cfg": {
        "class_name": "HeteroscedasticGaussianDistribution",
        "init_std": 1.0,
        "std_type": "log",
        "std_range": (1e-3, float(os.environ.get("DAGGER_TEACHER_STD_MAX", 1e6))),
    },
    "encoder_cfg": {"pointcloud": {"hidden_dims": [256, 128], "output_dim": 16}},
}


def _ppo_cfg():
    return {
        "class_name": "OnPolicyRunner",
        "seed": 1,
        "device": "cpu",
        "num_steps_per_env": 4,
        "save_interval": 10,
        "experiment_name": "t",
        "run_name": "",
        "logger": "tensorboard",
        "clip_actions": None,
        "obs_groups": {"actor": ["proprio", "pointcloud"], "critic": ["proprio", "pointcloud"]},
        "actor": dict(ACTOR),
        "critic": {**ACTOR, "distribution_cfg": None},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "learning_rate": 1e-4,
            "schedule": "fixed",
            "gamma": 0.99,
            "lam": 0.95,
            "entropy_coef": 0.0,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
        },
    }


def _dagger_cfg():
    return {
        "class_name": "uwlab_rl.rsl_rl.dagger:DAggerSplitRunner",
        "seed": 1,
        "device": "cpu",
        "num_steps_per_env": 3,
        "save_interval": 2,
        "experiment_name": "d",
        "run_name": "",
        "logger": "tensorboard",
        "clip_actions": None,
        "student_fraction": 0.5,
        "eval_fraction": 0.25,
        "obs_groups": {"student": ["student_proprio", "side_rgb", "wrist_rgb"], "teacher": ["proprio", "pointcloud"]},
        "student": {
            "class_name": "uwlab_rl.rsl_rl.dagger:ResNetCNNModel",
            "hidden_dims": [64, 64],
            "activation": "elu",
            "obs_normalization": True,
            "embed_dim": 32,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.1, "learn_std": False},
            "std_head_init": 0.1,
            "aux_obs_group": "aux_target",
            "aux_keys": ["insertive_in_wrist", "receptive_in_wrist", "insertive_in_receptive"],
            "aux_hidden_dims": [32, 16],
        },
        "teacher": dict(ACTOR),
        "algorithm": {
            "class_name": "uwlab_rl.rsl_rl.dagger:DAggerSplit",
            "num_learning_epochs": 1,
            "num_mini_batches": 3,
            "aux_coeff": 1.0,
            "learning_rate": 1e-3,
            "gradient_length": 1,
            "max_grad_norm": 1.0,
            "loss_type": "mse",
        },
    }


def test_rgb_dagger_split():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        teacher_ckpt = os.environ.get("DAGGER_TEACHER_CKPT")
        ppo = OnPolicyRunner(MockEnv(images=False), _ppo_cfg(), log_dir=None, device="cpu")
        if teacher_ckpt:
            ppo.load(teacher_ckpt, map_location="cpu")
        else:
            teacher_ckpt = str(d / "ppo.pt")
            ppo.save(teacher_ckpt)

        env = MockEnv()
        runner = dagger.DAggerSplitRunner(env, _dagger_cfg(), log_dir=str(d / "run"), device="cpu")
        assert not runner.alg.teacher_loaded
        runner.load(teacher_ckpt, map_location="cpu")
        assert runner.alg.teacher_loaded and runner.current_learning_iteration is None
        # Teacher = the PPO actor's deterministic output, bit for bit.
        obs = env.get_observations()
        policy = ppo.get_inference_policy("cpu")
        with torch.inference_mode():
            torch.testing.assert_close(runner.alg.teacher(obs), policy(obs), rtol=0, atol=0)

        # Pools: 10 eval, 15 student-train, 15 teacher-train.
        assert int(runner.alg.eval_mask.sum()) == 10 and int(runner.alg.student_mask.sum()) == 25
        # Evaluation pool samples the student by default; eval_stochastic=False acts with the student mean.
        assert runner.alg.eval_stochastic
        rows = runner.alg.eval_mask.view(-1)
        with torch.inference_mode():
            torch.manual_seed(1)
            a_sto = runner.alg.act(obs)[rows]
            runner.alg.eval_stochastic = False
            a_mean = runner.alg.act(obs)[rows]
            runner.alg.eval_stochastic = True
        torch.testing.assert_close(a_mean, runner.alg.student.output_mean[rows], rtol=0, atol=0)
        assert not torch.equal(a_sto, a_mean)
        # Weighted loss = sqrt(sum (mu_s - mu_t)^2 / sigma_t^2) + ||sigma_s - sigma_t|| + sum_k mse(pose_k).
        student = runner.alg.student
        student.eval()  # no image augmentation, so repeated forward passes agree
        with torch.no_grad():
            mu_t = runner.alg.teacher(obs)
            runner.alg.teacher(obs, stochastic_output=True)
            sig_t = runner.alg.teacher.output_std
            mu_s, sig_s, aux = student.forward_heads(obs)
            losses = runner.alg._losses(obs, mu_t)
            torch.testing.assert_close(mu_s, student(obs))  # the heads share the acting forward pass
            torch.testing.assert_close(sig_s, torch.full_like(sig_s, 0.1))  # std head starts at std_head_init
            mu_ref = torch.sqrt(((mu_s - mu_t) ** 2 / sig_t**2).sum(-1)).mean()
            sig_ref = torch.norm(sig_s - sig_t, dim=-1).mean()
            aux_ref = sum(
                torch.nn.functional.mse_loss(aux[k], obs["aux_target"][:, 6 * i : 6 * i + 6])
                for i, k in enumerate(student.aux_keys)
            )
        torch.testing.assert_close(losses["behavior"], mu_ref + sig_ref)
        torch.testing.assert_close(losses["aux"], aux_ref)
        student.train()
        student_before = {k: v.clone() for k, v in runner.alg.student.state_dict().items()}
        runner.learn(4)
        assert any(not torch.equal(student_before[k], v) for k, v in runner.alg.student.state_dict().items())

        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        tags = set()
        for e in (d / "run").rglob("events.out.tfevents.*"):
            ea = EventAccumulator(str(e))
            ea.Reload()
            tags |= set(ea.Tags()["scalars"])
        need = {
            "Metrics/success_student_eval",
            "Metrics/success_student_train",
            "Metrics/success_teacher_train",
            "Loss/behavior",
            "Loss/behavior_eval",
            "Loss/behavior_mu",
            "Loss/behavior_sigma",
            "Loss/aux",
            "Loss/aux_eval",
            "Loss/aux_insertive_in_receptive_eval",
        } | {f"Metrics/success_student_eval/{t}" for t in TAGS}
        assert need <= tags, need - tags

        # Checkpoint round trip (student, teacher, optimizer, iteration) and deterministic export.
        ckpt = sorted((d / "run").glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-1]
        r2 = dagger.DAggerSplitRunner(MockEnv(), _dagger_cfg(), log_dir=None, device="cpu")
        r2.load(str(ckpt))
        assert r2.current_learning_iteration == int(ckpt.stem.split("_")[1])
        runner.load(str(ckpt))
        p1, p2 = runner.get_inference_policy("cpu"), r2.get_inference_policy("cpu")
        with torch.inference_mode():
            torch.testing.assert_close(p1(obs), p2(obs), rtol=0, atol=0)
        runner.export_policy_to_jit(str(d / "export"))
        assert (d / "export" / "policy.pt").is_file()


if __name__ == "__main__":
    test_rgb_dagger_split()
    print("RGB_DAGGER_TEST_OK")
