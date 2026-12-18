OmniReset
=========

| **Paper:** `Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning (ICLR 2026) <https://arxiv.org/abs/2603.15789>`_
| **Project website:** `omnireset.github.io <https://omnireset.github.io/>`_

----

.. _quick-start:

Quick Start (Try in 2 Minutes)
------------------------------

.. important::

   Make sure you have completed the :doc:`installation </source/setup/installation/index>` before running these commands.

Run ``play.py`` for a task with its published checkpoint. ``--checkpoint`` takes a URL or a local path; a URL is
downloaded once and cached in the system temporary directory. ``--viz newton`` opens the Newton viewer.

.. tab-set::

   .. tab-item:: Leg Twisting

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/leg.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Leg-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/leg/model.pt


   .. tab-item:: Drawer Assembly

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/drawer.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Drawer-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/drawer/model.pt


   .. tab-item:: Peg Insertion

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/peg.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Peg-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/peg/model.pt


   .. tab-item:: Rectangle on Wall

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/rectangle.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Rectangle-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/rectangle/model.pt


   .. tab-item:: Cube Stacking

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/cube.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Cube-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/cube/model.pt


   .. tab-item:: Cupcake on Plate

      .. raw:: html

         <div style="text-align: center; margin-bottom: 20px;">
           <video width="400" height="300" controls>
             <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/cupcake.mp4" type="video/mp4">
             Your browser does not support the video tag.
           </video>
         </div>

      .. code:: bash

         python scripts/reinforcement_learning/rsl_rl/play.py \
             --task UW-OmniReset-Cupcake-Ur7e-v0 \
             --num_envs 1 \
             --viz newton \
             --checkpoint https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Policies/OmniReset/state_based_experts/cupcake/model.pt


----

.. _full-pipeline:

Full Pipeline
-------------

The full OmniReset pipeline from custom task creation to real-robot deployment:

.. raw:: html

   <div style="display: flex; align-items: center; justify-content: center; gap: 6px; margin: 24px 0; flex-wrap: nowrap; font-size: 0.85em;">
     <div style="background: #e3f2fd; border: 2px solid #1976d2; border-radius: 8px; padding: 8px 12px; text-align: center; white-space: nowrap;">
       <strong>1. Create New Task</strong><br><span style="font-size: 0.85em; color: #555;">assets &amp; variants</span>
     </div>
     <div style="font-size: 1.3em; color: #888;">&rarr;</div>
     <div style="background: #e8f5e9; border: 3px solid #2e7d32; border-radius: 8px; padding: 8px 12px; text-align: center; white-space: nowrap; box-shadow: 0 0 8px rgba(46,125,50,0.3);">
       <strong style="font-size: 1.1em;">2. Train RL Policy</strong><br><span style="font-size: 0.85em; color: #555;">resets &amp; training</span><br><span style="font-size: 0.75em; color: #2e7d32;">&#9733; most users start here</span>
     </div>
     <div style="font-size: 1.3em; color: #888;">&rarr;</div>
     <div style="background: #fff3e0; border: 2px solid #f57c00; border-radius: 8px; padding: 8px 12px; text-align: center; white-space: nowrap;">
       <strong>3. Sys-ID &amp; Calibrate</strong><br><span style="font-size: 0.85em; color: #555;">sim2real alignment</span>
     </div>
     <div style="font-size: 1.3em; color: #888;">&rarr;</div>
     <div style="background: #f3e5f5; border: 2px solid #7b1fa2; border-radius: 8px; padding: 8px 12px; text-align: center; white-space: nowrap;">
       <strong>4. Distill &amp; Deploy</strong><br><span style="font-size: 0.85em; color: #555;">vision policy &amp; real robot</span>
     </div>
   </div>

.. tip::

   **Most users only need step 2.** If you're training on one of our 6 existing tasks, jump straight to :doc:`rl_training`.

- :doc:`new_task` -- Prepare USD assets, register object variants, verify in sim.
- :doc:`rl_training` -- Train an RL policy from validated reset banks. **Start here for most use cases.**
- :doc:`sim2real` -- Robot calibration & USD, system identification, and camera calibration.
- :doc:`distillation` -- Train an RGB student with DAgger and prepare deployment.

.. toctree::
   :maxdepth: 1
   :caption: Pipeline

   new_task
   rl_training
   sim2real
   distillation

----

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
     - 4 GPUs, 48 GB VRAM each (e.g. L40S). See :doc:`rl_training`.
   * - Vision policy training
     - 2 GPUs, 48 GB VRAM each (e.g. L40S). See :doc:`distillation`.
   * - Real-robot deploy
     - UR7e, Robotiq 2F-85, D415 wrist camera, and D435 side camera.

----

BibTeX
------
.. code:: bibtex

   @inproceedings{
      yin2026omnireset,
      title={Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning},
      author={Patrick Yin and Tyler Westenbroek and Zhengyu Zhang and Joshua Tran and Ignacio Dagnino and Eeshani Shilamkar and Numfor Mbiziwo-Tiapo and Simran Bagaria and Xinlei Liu and Galen Mullins and Andrey Kolobov and Abhishek Gupta},
      booktitle={The Fourteenth International Conference on Learning Representations},
      year={2026},
      url={https://arxiv.org/abs/2603.15789}
   }
