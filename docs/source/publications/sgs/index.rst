Success-Guided Sampling (SGS)
=============================

| **Paper:** `A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control (CoRL 2026) <https://arxiv.org/abs/2610.12465>`_
| **Project website:** `sgs-rl.github.io <https://sgs-rl.github.io/>`_

----

Overview
--------

Success-Guided Sampling (SGS) uses recent success rates to focus training on
reset configurations of intermediate difficulty. For NIST assembly, it combines
OmniReset's diverse initial states with adaptive sampling. This guide covers
using SGS to solve six UR7e NIST assembly tasks.

Quick Start
-----------

.. important::

   Make sure you have completed the :doc:`installation </source/setup/installation/index>` before running these commands.

Run ``play.py`` for a task with its published checkpoint. ``--viz newton`` opens the Newton viewer, and
``buffer_size=64`` keeps the bank of reset states small so that a single environment starts within a minute.

.. tab-set::

   .. tab-item:: Rod Insertion

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://sgs-rl.github.io/media/library/clips/ur5e-sim-rod-1.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-Rod-Insert-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/rod/model.pt \
             env.curriculum.gravity=null \
             "env.events.variable_gravity.params.gravity_distribution_params=[[0.0,0.0,-9.81],[0.0,0.0,-9.81]]" \
             env.events.reset_positioning.params.buffer_size=64


   .. tab-item:: Gear Mesh

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://sgs-rl.github.io/media/library/clips/ur5e-sim-gear-mesh-3.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-Gear-Mesh-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/gear/model.pt \
             env.curriculum.gravity=null \
             "env.events.variable_gravity.params.gravity_distribution_params=[[0.0,0.0,-9.81],[0.0,0.0,-9.81]]" \
             env.events.reset_positioning.params.buffer_size=64


   .. tab-item:: Nut Threading

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://sgs-rl.github.io/media/library/clips/franka-sim-nut-2.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-Nut-Thread-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/nut/model.pt \
             env.curriculum.gravity=null \
             "env.events.variable_gravity.params.gravity_distribution_params=[[0.0,0.0,-9.81],[0.0,0.0,-9.81]]" \
             env.events.reset_positioning.params.buffer_size=64


   .. tab-item:: Rectangular Peg Insertion

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://sgs-rl.github.io/media/library/clips/standin-ur5e-sim-rectangular-peg.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-Rectangular-Peg-Insert-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/rectangular_peg/model.pt \
             env.curriculum.gravity=null \
             "env.events.variable_gravity.params.gravity_distribution_params=[[0.0,0.0,-9.81],[0.0,0.0,-9.81]]" \
             env.events.reset_positioning.params.buffer_size=64


   .. tab-item:: Waterproof Insertion

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://sgs-rl.github.io/media/library/clips/standin-ur5e-sim-waterproof.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-Waterproof-Insert-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/waterproof/model.pt \
             env.curriculum.gravity=null \
             "env.events.variable_gravity.params.gravity_distribution_params=[[0.0,0.0,-9.81],[0.0,0.0,-9.81]]" \
             env.events.reset_positioning.params.buffer_size=64


   .. tab-item:: BNC Insertion

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://sgs-rl.github.io/media/library/clips/ur5e-sim-bnc-5.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-BNC-Insert-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/bnc/model.pt \
             env.curriculum.gravity=null \
             "env.events.variable_gravity.params.gravity_distribution_params=[[0.0,0.0,-9.81],[0.0,0.0,-9.81]]" \
             env.events.reset_positioning.params.buffer_size=64

Compute & Hardware Requirements
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Activity
     - Requirements
   * - Policy evaluation
     - 1 GPU.
   * - RL training
     - 4 GPUs, 48 GB VRAM each (e.g. L40S). See :ref:`Train RL Policy <sgs-training>`.
   * - Vision policy training
     - 2 GPUs, 48 GB VRAM each (e.g. L40S). See :ref:`Train the Vision Policy <sgs-distillation>`.
   * - Real-robot deploy
     - UR7e, Robotiq 2F-85, D415 wrist camera, and D435 side camera.

.. _sgs-training:

Train RL Policy
---------------

.. important::

   Run this once before training, and again whenever Newton is reinstalled:

   .. code:: bash

      python scripts_v2/tools/patch_newton_contacts.py

   It edits the installed Newton physics package to fix contacts that Newton drops between the gripper and
   mesh parts. Without it, the rectangular peg does not learn to grasp. Playing the published checkpoints does
   not need it. This patch is temporary until we update the Newton version.

.. tab-set::

   .. tab-item:: Rod Insertion

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts_v2/nist/train.py \
             --task UW-Rod-Insert-Ur7e-v0 \
             --num_envs 16384 \
             --distributed

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/rod_training_success.png
         :width: 100%
         :alt: Rod Insertion training success over PPO updates and over training time on four GPUs


   .. tab-item:: Gear Mesh

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts_v2/nist/train.py \
             --task UW-Gear-Mesh-Ur7e-v0 \
             --num_envs 16384 \
             --distributed

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/gear_training_success.png
         :width: 100%
         :alt: Gear Mesh training success over PPO updates and over training time on four GPUs


   .. tab-item:: Nut Threading

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts_v2/nist/train.py \
             --task UW-Nut-Thread-Ur7e-v0 \
             --num_envs 16384 \
             --distributed

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/nut_training_success.png
         :width: 100%
         :alt: Nut Threading training success over PPO updates and over training time on four GPUs


   .. tab-item:: Rectangular Peg Insertion

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts_v2/nist/train.py \
             --task UW-Rectangular-Peg-Insert-Ur7e-v0 \
             --num_envs 16384 \
             --distributed

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/rectangular_peg_training_success.png
         :width: 100%
         :alt: Rectangular Peg Insertion training success over PPO updates and over training time on four GPUs


   .. tab-item:: Waterproof Insertion

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts_v2/nist/train.py \
             --task UW-Waterproof-Insert-Ur7e-v0 \
             --num_envs 16384 \
             --distributed

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/waterproof_training_success.png
         :width: 100%
         :alt: Waterproof Insertion training success over PPO updates and over training time on four GPUs


   .. tab-item:: BNC Insertion

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts_v2/nist/train.py \
             --task UW-BNC-Insert-Ur7e-v0 \
             --num_envs 16384 \
             --distributed

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/bnc_training_success.png
         :width: 100%
         :alt: BNC Insertion training success over PPO updates and over training time on four GPUs

.. _sgs-distillation:

Train the Vision Policy
-----------------------

``--teacher_path`` is the state expert to distill: the published one below, or your own.

.. tab-set::

   .. tab-item:: Rod Insertion

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 2 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-NIST-Rod-Ur7e-RGBDAgger-v0 \
             --num_envs 512 \
             --enable_cameras \
             --distributed \
             --teacher_path https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/rod/model.pt \
             agent.student.encoder_pretrained_path=https://download.pytorch.org/models/resnet18-f37072fd.pth

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/rod_student_success.png
         :width: 100%
         :alt: Rod Insertion student held-out success over DAgger updates and over training time on two GPUs

      **Play the trained student**

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-NIST-Rod-Ur7e-RGBDAgger-v0 \
             --num_envs 1 \
             --viz newton \
             --enable_cameras \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/rgb_dagger_students/rod/model.pt \
             env.events.reset_positioning.params.buffer_size=64


   .. tab-item:: Gear Mesh

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 2 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-NIST-Gear-Ur7e-RGBDAgger-v0 \
             --num_envs 512 \
             --enable_cameras \
             --distributed \
             --teacher_path https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/gear/model.pt \
             agent.student.encoder_pretrained_path=https://download.pytorch.org/models/resnet18-f37072fd.pth

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/gear_student_success.png
         :width: 100%
         :alt: Gear Mesh student held-out success over DAgger updates and over training time on two GPUs

      **Play the trained student**

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-NIST-Gear-Ur7e-RGBDAgger-v0 \
             --num_envs 1 \
             --viz newton \
             --enable_cameras \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/rgb_dagger_students/gear/model.pt \
             env.events.reset_positioning.params.buffer_size=64


   .. tab-item:: Nut Threading

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 2 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-NIST-Nut-Ur7e-RGBDAgger-v0 \
             --num_envs 512 \
             --enable_cameras \
             --distributed \
             --teacher_path https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/state_based_experts/nut/model.pt \
             agent.student.encoder_pretrained_path=https://download.pytorch.org/models/resnet18-f37072fd.pth

      **Training Curves**

      .. figure:: ../../_static/publications/sgs/nut_student_success.png
         :width: 100%
         :alt: Nut Threading student held-out success over DAgger updates and over training time on two GPUs

      **Play the trained student**

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-NIST-Nut-Ur7e-RGBDAgger-v0 \
             --num_envs 1 \
             --viz newton \
             --enable_cameras \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/f0de53c0c56cdb8abd95668e541095a1ca90455c/Policies/NIST/rgb_dagger_students/nut/model.pt \
             env.events.reset_positioning.params.buffer_size=64

Sim2Real and Deployment
-----------------------

Follow the OmniReset guides: :doc:`../omnireset/sim2real` for calibration, system identification and camera
alignment, and :doc:`../omnireset/distillation` for deployment.

----

BibTeX
------

.. code:: bibtex

   @inproceedings{zhang2026balanced,
      title={A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control},
      author={Zhang, Octi and Guaman Castro, Mateo and Yin, Patrick and Dagnino, Ignacio and Gupta, Abhishek and Scalise, Rosario and Boots, Byron},
      booktitle={Conference on Robot Learning (CoRL)},
      year={2026},
      url={https://arxiv.org/abs/2610.12465}
   }
