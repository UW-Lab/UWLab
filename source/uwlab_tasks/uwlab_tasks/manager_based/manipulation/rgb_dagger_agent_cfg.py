# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared RGB DAgger runner configuration: student, algorithm and runner.

The teacher is the PPO point-cloud actor itself (same model configuration as its PPO run); pass the PPO
checkpoint with ``--teacher_path``. The student sees arm proprio and side/wrist RGB through ImageNet
ResNet18 encoders. See :mod:`uwlab_rl.rsl_rl.dagger`.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg


@configclass
class FixedGaussianDistributionCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    learn_std: bool = False
    """Keep the student's acting noise fixed; the separate std head is what learns the teacher's std."""


@configclass
class ResNetStudentCfg(RslRlMLPModelCfg):
    class_name: str = "uwlab_rl.rsl_rl.dagger:ResNetCNNModel"
    hidden_dims: list[int] = [512, 512, 512, 512]
    activation: str = "elu"
    obs_normalization: bool = True
    distribution_cfg: FixedGaussianDistributionCfg = FixedGaussianDistributionCfg(init_std=0.1)
    embed_dim: int = 128
    encoder_pretrained_path: str = ""
    """ImageNet ResNet18 weights (torchvision ``state_dict``). Empty trains the encoders from scratch."""
    std_head_init: float = 0.1
    """Initial std of the std head, which is supervised with the teacher's std (loss only; acting keeps the fixed
    std above). Training minibatches get one photometric augmentation draw (color jitter, blur, grayscale, noise)."""
    aux_obs_group: str = "aux_target"
    aux_keys: list[str] = ["insertive_in_wrist", "receptive_in_wrist", "insertive_in_receptive"]
    """Object poses (position + axis-angle) regressed from the image features; slices of ``aux_obs_group``."""
    aux_hidden_dims: list[int] = [256, 128]


@configclass
class DAggerSplitAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = "uwlab_rl.rsl_rl.dagger:DAggerSplit"
    num_mini_batches: int = 7
    """Gradient steps per epoch, each on a shuffled chunk of the training rows."""
    aux_coeff: float = 1.0
    """Weight of the auxiliary pose loss."""


@configclass
class TwoCameraRGBDAggerRunnerCfg(RslRlDistillationRunnerCfg):
    """Teacher-labelled DAgger with student-train, teacher-train and student-eval environment pools."""

    class_name: str = "uwlab_rl.rsl_rl.dagger:DAggerSplitRunner"
    experiment_name: str = "assembly_rgb_dagger"
    logger: str = "tensorboard"
    num_steps_per_env: int = 1
    max_iterations: int = 50000
    save_interval: int = 1000
    student_fraction: float = 0.5
    """Share of the training environments driven by the student (the rest replay the teacher)."""
    eval_fraction: float = 0.0667
    """Share of all environments driven by the student and excluded from the loss."""
    eval_stochastic: bool = True
    """Evaluation pool samples the student's actions (as the student-train pool does) instead of using its mean."""
    obs_groups: dict = {
        "student": ["student_proprio", "side_rgb", "wrist_rgb"],
        "teacher": ["proprio", "pointcloud"],
    }
    student: ResNetStudentCfg = ResNetStudentCfg()
    algorithm: DAggerSplitAlgorithmCfg = DAggerSplitAlgorithmCfg(
        num_learning_epochs=1,
        learning_rate=1e-4,
        gradient_length=1,
        max_grad_norm=1.0,
        loss_type="mse",
    )
