RGB DAgger and Deployment
=========================

This guide covers distilling a state-based RL expert into a vision-based policy, evaluating it in
simulation, and deploying on a real robot.

Train the Vision Policy
-----------------------

``--teacher_path`` is the state expert to distill: the published one below, or your own from
:doc:`rl_training`.

.. tab-set::

   .. tab-item:: Leg Twisting

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 2 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Leg-Ur7e-RGBDAgger-v0 \
             --num_envs 512 \
             --enable_cameras \
             --distributed \
             --teacher_path https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/leg/model.pt \
             agent.student.encoder_pretrained_path=https://download.pytorch.org/models/resnet18-f37072fd.pth

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/leg_student_success.png
         :width: 100%
         :alt: Leg twisting student held-out success over DAgger updates and over training time on two GPUs

      **Play the trained student**

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Leg-Ur7e-RGBDAgger-v0 \
             --num_envs 1 \
             --viz newton \
             --enable_cameras \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/rgb_dagger_students/leg/model.pt


   .. tab-item:: Drawer Assembly

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 2 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Drawer-Ur7e-RGBDAgger-v0 \
             --num_envs 512 \
             --enable_cameras \
             --distributed \
             --teacher_path https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/drawer/model.pt \
             agent.student.encoder_pretrained_path=https://download.pytorch.org/models/resnet18-f37072fd.pth

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/drawer_student_success.png
         :width: 100%
         :alt: Drawer assembly student held-out success over DAgger updates and over training time on two GPUs

      **Play the trained student**

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Drawer-Ur7e-RGBDAgger-v0 \
             --num_envs 1 \
             --viz newton \
             --enable_cameras \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/rgb_dagger_students/drawer/model.pt


   .. tab-item:: Peg Insertion

      .. code:: bash

         python -m torch.distributed.run \
             --nnodes 1 \
             --nproc_per_node 2 \
             scripts/reinforcement_learning/rsl_rl/train.py \
             --task UW-OmniReset-Peg-Ur7e-RGBDAgger-v0 \
             --num_envs 512 \
             --enable_cameras \
             --distributed \
             --teacher_path https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/peg/model.pt \
             agent.student.encoder_pretrained_path=https://download.pytorch.org/models/resnet18-f37072fd.pth

      **Training Curves**

      .. figure:: ../../_static/publications/omnireset/peg_student_success.png
         :width: 100%
         :alt: Peg insertion student held-out success over DAgger updates and over training time on two GPUs

      **Play the trained student**

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Peg-Ur7e-RGBDAgger-v0 \
             --num_envs 1 \
             --viz newton \
             --enable_cameras \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/rgb_dagger_students/peg/model.pt


.. _deploy-on-real-robot:

Deploy on Real Robot
--------------------

After training a vision policy (or using a published checkpoint above):

1. Ensure your cameras are physically mounted to match the calibrated poses (see :ref:`camera-calibration-section` in the Sim2Real guide).
2. Run the play command above. It exports the policy to ``exported/policy.pt`` next to the checkpoint (``play.py`` prints the checkpoint's path). Copy that file to the real-robot machine.
3. Run the evaluation script from the `diffusion_policy <https://github.com/UW-Lab/diffusion_policy/tree/2f0bea3fb40bb9b60b38a3193be75835de3868b3>`_ repo, in its ``robodiff_real`` environment (see :ref:`Installing Diffusion Policy <installing-diffusion-policy>`):

.. code:: bash

   conda activate robodiff_real
   cd diffusion_policy
   python eval_real_robot.py \
       --input <path_to>/exported/policy.pt \
       --output ./demo \
       --robot_ip 192.168.1.10 \
       -j
