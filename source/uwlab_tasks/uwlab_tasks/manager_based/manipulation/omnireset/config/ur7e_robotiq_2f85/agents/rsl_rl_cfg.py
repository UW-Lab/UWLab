# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Base_PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 40000
    save_interval = 100
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    resume = False
    experiment_name = "ur7e_robotiq_2f85_omnireset_agent"
    # Explicit `actor`/`critic` model cfgs preserve the distribution constructor options,
    # including the action-std bounds not exposed by the legacy `policy` conversion.
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
        obs_normalization=True,
        # Bound normalized action std rather than feature-space noise weights.
        # Predict state-dependent log std alongside the action mean while keeping
        # the initial exploration scale identical to the previous recipe.
        distribution_cfg={
            "class_name": "HeteroscedasticGaussianDistribution",
            "init_std": 1.0,
            "std_type": "log",
            "std_range": [0.001, 2.0],
        },
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=None,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        normalize_advantage_per_mini_batch=False,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        # Exploration is handled by the actor's distribution configuration.
        # Gaussian noise is drawn independently for each action sample.
        # There is no latent noise matrix to resample on environment steps.
        # Leave the optimizer and rollout settings unchanged.
    )


@configclass
class OmniResetPointCloudPPORunnerCfg(Base_PPORunnerCfg):
    """NIST point-cloud actor/critic (25 proprio + 1152 point-cloud inputs, seven actions) with OmniReset PPO."""

    from uwlab_tasks.manager_based.manipulation.nist.agents.rsl_rl_ppo_cfg import (
        NISTSim2RealPPORunnerCfg as _nist_runner,
    )

    obs_groups = {"actor": ["proprio", "pointcloud"], "critic": ["proprio", "pointcloud"]}
    actor = _nist_runner().actor.copy()
    critic = _nist_runner().critic.copy()
    actor.distribution_cfg = Base_PPORunnerCfg().actor.distribution_cfg.copy()
    del _nist_runner
