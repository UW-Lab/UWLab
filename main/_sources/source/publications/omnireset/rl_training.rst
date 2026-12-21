.. _reproduce-training:

Train RL Policy
===============

.. tip::

   **Want to try it quickly?** Start with **Cube Stacking** or **Rectangle on Wall**. Both train within
   4 hours on 4× L40S.

.. tab-set::

   .. tab-item:: Leg Twisting

      .. note::

         **Skip directly to Step 2** if you want to train an RL policy with our pre-generated reset state datasets. Only run Step 1 if you want to generate your own.

      **Step 1: Generate Reset State Datasets**

      .. tab-set::

         .. tab-item:: Reaching

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEAnywhere-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbleg env.scene.receptive_object=fbtabletop

         .. tab-item:: Near Object

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectRestingEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbleg env.scene.receptive_object=fbtabletop

         .. tab-item:: Grasped

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbleg env.scene.receptive_object=fbtabletop

         .. tab-item:: Near Goal

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectPartiallyAssembledEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbleg env.scene.receptive_object=fbtabletop

      **Step 1.5: Visualize Reset States (Optional)**

      .. code:: bash

         python scripts_v2/tools/visualize_reset_states.py \
             --task UW-OmniReset-Leg-Ur7e-v0 \
             --num_envs 4 --viz newton \
             --dataset_dir ./Datasets/OmniReset

      **Step 2: Train RL Policy**

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Leg-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed

      Or, train with your locally generated datasets from Step 1:

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Leg-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed \
             env.events.reset_from_reset_states.params.dataset_dir=./Datasets/OmniReset

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/leg_training_success.png
         :width: 100%
         :alt: Leg twisting training success over PPO updates and over training time on four GPUs


   .. tab-item:: Drawer Assembly

      .. note::

         **Skip directly to Step 2** if you want to train an RL policy with our pre-generated reset state datasets. Only run Step 1 if you want to generate your own.

      **Step 1: Generate Reset State Datasets**

      .. tab-set::

         .. tab-item:: Reaching

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEAnywhere-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbdrawerbottom env.scene.receptive_object=fbdrawerbox

         .. tab-item:: Near Object

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectRestingEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbdrawerbottom env.scene.receptive_object=fbdrawerbox

         .. tab-item:: Grasped

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbdrawerbottom env.scene.receptive_object=fbdrawerbox

         .. tab-item:: Near Goal

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectPartiallyAssembledEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=fbdrawerbottom env.scene.receptive_object=fbdrawerbox

      **Step 1.5: Visualize Reset States (Optional)**

      .. code:: bash

         python scripts_v2/tools/visualize_reset_states.py \
             --task UW-OmniReset-Drawer-Ur7e-v0 \
             --num_envs 4 --viz newton \
             --dataset_dir ./Datasets/OmniReset

      **Step 2: Train RL Policy**

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Drawer-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed

      Or, train with your locally generated datasets from Step 1:

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Drawer-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed \
             env.events.reset_from_reset_states.params.dataset_dir=./Datasets/OmniReset

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/drawer_training_success.png
         :width: 100%
         :alt: Drawer assembly training success over PPO updates and over training time on four GPUs


   .. tab-item:: Peg Insertion

      .. note::

         **Skip directly to Step 2** if you want to train an RL policy with our pre-generated reset state datasets. Only run Step 1 if you want to generate your own.

      **Step 1: Generate Reset State Datasets**

      .. tab-set::

         .. tab-item:: Reaching

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEAnywhere-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=peg env.scene.receptive_object=peghole

         .. tab-item:: Near Object

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectRestingEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=peg env.scene.receptive_object=peghole

         .. tab-item:: Grasped

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=peg env.scene.receptive_object=peghole

         .. tab-item:: Near Goal

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectPartiallyAssembledEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=peg env.scene.receptive_object=peghole

      **Step 1.5: Visualize Reset States (Optional)**

      .. code:: bash

         python scripts_v2/tools/visualize_reset_states.py \
             --task UW-OmniReset-Peg-Ur7e-v0 \
             --num_envs 4 --viz newton \
             --dataset_dir ./Datasets/OmniReset

      **Step 2: Train RL Policy**

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Peg-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed

      Or, train with your locally generated datasets from Step 1:

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Peg-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed \
             env.events.reset_from_reset_states.params.dataset_dir=./Datasets/OmniReset

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/peg_training_success.png
         :width: 100%
         :alt: Peg insertion training success over PPO updates and over training time on four GPUs


   .. tab-item:: Rectangle on Wall

      .. note::

         **Skip directly to Step 2** if you want to train an RL policy with our pre-generated reset state datasets. Only run Step 1 if you want to generate your own.

      **Step 1: Generate Reset State Datasets**

      .. tab-set::

         .. tab-item:: Reaching

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEAnywhere-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=rectangle env.scene.receptive_object=wall

         .. tab-item:: Near Object

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectRestingEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=rectangle env.scene.receptive_object=wall

         .. tab-item:: Grasped

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=rectangle env.scene.receptive_object=wall

         .. tab-item:: Near Goal

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectPartiallyAssembledEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=rectangle env.scene.receptive_object=wall

      **Step 1.5: Visualize Reset States (Optional)**

      .. code:: bash

         python scripts_v2/tools/visualize_reset_states.py \
             --task UW-OmniReset-Rectangle-Ur7e-v0 \
             --num_envs 4 --viz newton \
             --dataset_dir ./Datasets/OmniReset

      **Step 2: Train RL Policy**

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Rectangle-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed

      Or, train with your locally generated datasets from Step 1:

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Rectangle-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed \
             env.events.reset_from_reset_states.params.dataset_dir=./Datasets/OmniReset

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/rectangle_training_success.png
         :width: 100%
         :alt: Rectangle on wall training success over PPO updates and over training time on four GPUs


   .. tab-item:: Cube Stacking

      .. note::

         **Skip directly to Step 2** if you want to train an RL policy with our pre-generated reset state datasets. Only run Step 1 if you want to generate your own.

      **Step 1: Generate Reset State Datasets**

      .. tab-set::

         .. tab-item:: Reaching

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEAnywhere-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cube env.scene.receptive_object=cube

         .. tab-item:: Near Object

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectRestingEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cube env.scene.receptive_object=cube

         .. tab-item:: Grasped

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cube env.scene.receptive_object=cube

         .. tab-item:: Near Goal

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectPartiallyAssembledEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cube env.scene.receptive_object=cube

      **Step 1.5: Visualize Reset States (Optional)**

      .. code:: bash

         python scripts_v2/tools/visualize_reset_states.py \
             --task UW-OmniReset-Cube-Ur7e-v0 \
             --num_envs 4 --viz newton \
             --dataset_dir ./Datasets/OmniReset

      **Step 2: Train RL Policy**

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Cube-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed

      Or, train with your locally generated datasets from Step 1:

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Cube-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed \
             env.events.reset_from_reset_states.params.dataset_dir=./Datasets/OmniReset

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/cube_training_success.png
         :width: 100%
         :alt: Cube stacking training success over PPO updates and over training time on four GPUs


   .. tab-item:: Cupcake on Plate

      .. note::

         **Skip directly to Step 2** if you want to train an RL policy with our pre-generated reset state datasets. Only run Step 1 if you want to generate your own.

      **Step 1: Generate Reset State Datasets**

      .. tab-set::

         .. tab-item:: Reaching

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEAnywhere-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cupcake env.scene.receptive_object=plate

         .. tab-item:: Near Object

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectRestingEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cupcake env.scene.receptive_object=plate

         .. tab-item:: Grasped

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectAnywhereEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cupcake env.scene.receptive_object=plate

         .. tab-item:: Near Goal

            .. code:: bash

               python scripts_v2/tools/record_reset_states.py \
                   --task UW-UR7e-ObjectPartiallyAssembledEEGrasped-v0 \
                   --num_envs 4096 --num_reset_states 10000 \
                   --dataset_dir ./Datasets/OmniReset \
                   env.scene.insertive_object=cupcake env.scene.receptive_object=plate

      **Step 1.5: Visualize Reset States (Optional)**

      .. code:: bash

         python scripts_v2/tools/visualize_reset_states.py \
             --task UW-OmniReset-Cupcake-Ur7e-v0 \
             --num_envs 4 --viz newton \
             --dataset_dir ./Datasets/OmniReset

      **Step 2: Train RL Policy**

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Cupcake-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed

      Or, train with your locally generated datasets from Step 1:

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 4 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Cupcake-Ur7e-v0 \
             --num_envs 16384 \
             --logger wandb \
             --distributed \
             env.events.reset_from_reset_states.params.dataset_dir=./Datasets/OmniReset

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/cupcake_training_success.png
         :width: 100%
         :alt: Cupcake on plate training success over PPO updates and over training time on four GPUs

Modifying RSL-RL
----------------

To modify the RSL-RL algorithm, such as its loss functions, network
architectures, or training loop, install a local editable copy. Clone it as a
sibling of UWLab::

   parent_dir/
   ├── UWLab/
   └── rsl_rl/

.. code:: bash

   git clone https://github.com/UW-Lab/rsl_rl.git
   cd rsl_rl
   pip uninstall rsl-rl-lib
   pip install -e .

Changes to the cloned ``rsl_rl/`` directory take effect without reinstalling.
