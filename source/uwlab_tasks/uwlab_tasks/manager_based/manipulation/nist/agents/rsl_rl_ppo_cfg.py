# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO config for nist (heteroscedastic Gaussian, plain PPO)."""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlMLPEncoderModelCfg(RslRlMLPModelCfg):
    """MLP model with per-observation-group encoders implemented in UWLab.

    ``encoder_cfg`` maps an obs-group name to that group's encoder MLP kwargs
    (``hidden_dims`` + ``output_dim``); listed groups are encoded then concatenated
    with the remaining (raw) groups before the main head.
    """

    class_name: str = "uwlab_rl.rsl_rl.encoder_model:MLPEncoderModel"
    encoder_cfg: dict = MISSING


@configclass
class NISTSim2RealPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Gaussian PPO with point-cloud and proprioceptive inputs."""

    num_steps_per_env = 32
    max_iterations = 15000
    save_interval = 200
    experiment_name = "nist_sim2real"
    logger = "wandb"
    wandb_project = "nist_sim2real"
    obs_groups = {
        "actor": ["proprio", "pointcloud"],
        "critic": ["proprio", "pointcloud"],
    }
    # Heteroscedastic Gaussian policy (state-dependent log-std MLP head).
    actor = RslRlMLPEncoderModelCfg(
        distribution_cfg=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
            init_std=1.0, std_type="log", std_range=(1e-3, 1e6)
        ),
        obs_normalization=True,
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
        encoder_cfg={"pointcloud": {"hidden_dims": [256, 128], "output_dim": 16}},
    )
    critic = RslRlMLPEncoderModelCfg(
        obs_normalization=True,
        hidden_dims=[512, 256, 128, 64],
        activation="elu",
        encoder_cfg={"pointcloud": {"hidden_dims": [256, 128], "output_dim": 16}},
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=6e-3,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
