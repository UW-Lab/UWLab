Sim2Real: System Identification
===============================

This guide covers robot calibration, system identification, and camera alignment for sim-to-real transfer. Train the state policy first, then train the RGB student with DAgger.

Our system identification follows the `PACE <https://arxiv.org/abs/2509.06342>`_ framework by Bjelonic et al.

.. important::

   **Prerequisite:** A trained RL policy from :doc:`rl_training`.

Pipeline overview
-----------------

1. **Robot setup**: UR7e hardware config, robot calibration & USD, FK verification, metadata. Install the diffusion_policy repo for real-robot control and sysid data collection.

2. **System identification**: Collect chirp on real robot, run CMA-ES in UWLab, verify fit, write sysid params to metadata, teleop to verify.

3. **Camera & hardware setup**: Mount the D415 wrist and D435 side cameras, print task objects, and calibrate camera extrinsics.

4. **Next**: :doc:`distillation` for vision policy training and real-robot deployment.

----

Robot Setup
-----------

.. _installing-diffusion-policy:

Installing Diffusion Policy
----------------------------

The real UR7e is controlled from the `diffusion_policy <https://github.com/UW-Lab/diffusion_policy/tree/2f0bea3fb40bb9b60b38a3193be75835de3868b3>`_ repo (commit ``2f0bea3``), which has its own conda environment (``robodiff_real``). It is independent of UWLab, so clone it anywhere on the robot machine. On Ubuntu, install the RealSense SDK dependencies first if you will use cameras; see the `Diffusion Policy README <https://github.com/UW-Lab/diffusion_policy/tree/2f0bea3fb40bb9b60b38a3193be75835de3868b3>`_.

.. code:: bash

   git clone https://github.com/UW-Lab/diffusion_policy.git
   cd diffusion_policy
   git checkout 2f0bea3fb40bb9b60b38a3193be75835de3868b3
   mamba env create -f conda_environment_real.yaml   # or: conda env create -f conda_environment_real.yaml
   conda activate robodiff_real
   python -m pip install -e .

UR7e Setup
----------------------------

The real UR7e must be configured for external control (network, security, External Control URCap, Robotiq 2F-85 URCap). Check the robot controller's external-control and safety settings before running the real-robot scripts.

Robot Calibration & URDF
----------------------------

Every UR7e differs from the nominal model in link lengths, joint angles, and zero offsets, which compounds to significant end-effector error. To fix this, generate a calibrated URDF from your robot's factory calibration and update the robot USD.

**1. Extract calibration and generate calibrated URDF**

Install ROS 2 and set up the UR robot driver following the `NVIDIA Isaac ROS Universal Robots setup guide <https://nvidia-isaac-ros.github.io/robots/universal_robots/index.html>`_. Run their calibration script to extract your robot's joint offsets into ``ur7e_calibration.yaml``, then generate a calibrated URDF:

.. code:: bash

   source /opt/ros/rolling/setup.bash

   ros2 run xacro xacro \
     /opt/ros/rolling/share/ur_description/urdf/ur.urdf.xacro \
     ur_type:=ur5e \
     name:=ur7e \
     kinematics_params:=$HOME/ur7e_calibration.yaml \
     > /path/to/ur7e_calibrated.urdf

   sed 's|package://ur_description|/opt/ros/rolling/share/ur_description|g' \
     /path/to/ur7e_calibrated.urdf \
     > /path/to/ur7e_calibrated_absolute.urdf

**2. Update the robot USD**

Download the existing calibrated robot USD from
`here <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Robots/UniversalRobots/Ur7eRobotiq2f85Calibrated/ur7e_robotiq_gripper_d415_mount_safety_calibrated.usd>`__
and open it in Isaac Sim. Replace the UR7e arm in the USD with the URDF of your newly calibrated UR7e. After replacing the arm, relink the joint that attaches the gripper to the arm. This joint connection must be re-established in Isaac Sim for the gripper to remain properly attached.

**3. Verify alignment**

Collect (joint_pos, ee_pose) pairs from the simulator using IK-based workspace sampling, then verify that the analytical FK in the real-world codebase reproduces those poses (< 0.01 mm error per dimension):

.. code:: bash

   # In UWLab (env_uwlab)
   conda activate env_uwlab
   cd UWLab
   python scripts_v2/tools/sim2real/collect_fk_pairs.py \
       --num_samples 4 --output /tmp/fk_pairs.npz --visualizer none

.. code:: bash

   # In diffusion_policy (robodiff_real)
   conda activate robodiff_real
   cd diffusion_policy
   python scripts/sim2real/test_fk_comparison.py --pairs /tmp/fk_pairs.npz

This verifies that the real-world analytical FK (``ur5e_kinematics.py``) matches the physics engine's body transforms from the calibrated USD. A mismatch indicates a stale USD, wrong calibration constants, or a frame-convention bug.

**4. Set up robot asset folder**

Place the calibrated USD and a ``metadata.yaml`` side by side:

.. code::

   your_robot/
     ur7e_robotiq_gripper_d415_mount_safety_calibrated.usd
     metadata.yaml

Copy the base ``metadata.yaml`` from `here <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Robots/UniversalRobots/Ur7eRobotiq2f85Calibrated/metadata.yaml>`__ and update the ``calibrated_joints`` (xyz/rpy) and ``link_inertials`` (masses/coms/inertias) sections with the values from your calibrated URDF. The ``sysid`` block will be filled in after :ref:`system identification <sysid-section>` below.

Point ``UR7E_ROBOTIQ_2F85_USD`` in ``source/uwlab_assets/uwlab_assets/robots/ur7e/__init__.py`` at your USD. Training, system identification, FK collection and camera alignment all load the robot from there.

**5. Retrain for changed geometry**

With the new USD, retrain the state policy from :doc:`rl_training`. Saved reset banks are geometry-dependent and must match the calibrated USD.

.. tip::

   **Gripper sanity check.** Run a few open/close cycles on both the real and simulated gripper and compare the trajectories. If the real gripper is noticeably faster or slower than sim, tune the force and speed parameters in your real-world gripper config until the profiles roughly match.

----

.. _sysid-section:

Controller System Identification
---------------------------------

System identification calibrates simulation parameters (armature, friction, motor delay) to match your physical robot's dynamics.

**1. Collect real-world data**

Run a chirp (frequency-sweep) trajectory on the real UR7e under the calibrated OSC controller and record joint positions and target poses at 500 Hz:

.. code:: bash

   conda activate robodiff_real
   cd diffusion_policy
   python scripts/sim2real/collect_sysid_data.py \
       --robot_ip 192.168.1.10 \
       --output /tmp/sysid_data_real.pt \
       --duration 8 --f0 0.1 --f1 3.0

**2. Run system identification**

Use CMA-ES to optimize simulator dynamics parameters (armature, friction, motor delay) so the simulated trajectory matches the real one:

.. code:: bash

   conda activate env_uwlab
   cd UWLab
   python scripts_v2/tools/sim2real/sysid_ur7e_osc.py --visualizer none \
       --num_envs 512 \
       --real_data /tmp/sysid_data_real.pt \
       --max_iter 200

**3. Verify the fit**

Plot simulated vs. real joint trajectories using the best checkpoint:

.. code:: bash

   python scripts_v2/tools/sim2real/plot_sysid_fit.py --visualizer none \
       --checkpoint logs/sysid/<timestamp>/checkpoint_0200.pt \
       --real_data /tmp/sysid_data_real.pt

Inspect the overlay plots. A good fit should show close tracking across all joints (less than 2° RMSE per joint):

.. image:: ../../_static/publications/omnireset/sysid_fit.jpg
   :width: 100%
   :alt: Sysid fit: sim vs real joint trajectories after CMA-ES optimization

**4. Save parameters**

Replace the ``sysid`` block in ``metadata.yaml`` (next to your robot USD) with the identified values for ``armature``, ``static_friction``, ``dynamic_ratio``, and ``viscous_friction``. These parameters are used by the calibrated simulation setup. Newton has a single Coulomb friction term, so only the product of ``static_friction`` and ``dynamic_ratio`` is identified. See the current calibrated robot's `metadata.yaml <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/202aff03bdd671ffa3bb0e67a35bbe33c8522242/Robots/UniversalRobots/Ur7eRobotiq2f85Calibrated/metadata.yaml>`_ for reference.

**5. Verify motion**

Use the robot teach pendant to move through the calibrated workspace and
confirm the arm tracks without stalling or sluggish motion. Check the system
identification fit again if it does not.

----

.. _camera-hardware-setup:

Camera & Hardware Setup
-----------------------

The current DAgger student uses **two Intel RealSense cameras**:

* **Wrist camera**: D415 mounted on the Robotiq 2F-85 gripper via a 3D-printed bracket.
* **Side camera**: D435 mounted off the robot, viewing the workspace.

Match the camera poses and intrinsics to the training configuration before deployment.

.. figure:: ../../../source/_static/publications/omnireset/camera_setup.jpg
   :width: 80%
   :alt: Example UR7e camera setup with RealSense cameras

   Example camera setup; the DAgger student uses the wrist and side views.

**3D-printed assets**

Download the STL files below and print them on any 3D printer. Higher infill (e.g. 80 %) helps the parts last longer under repeated contact; lower infill works but you may need to reprint more often.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Part
     - Download
   * - D415 wrist-camera mount (Robotiq 2F-85)
     - `2f85_d415_mount.stl <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Props/STL/OmniReset/2f85_d415_mount.stl>`__
   * - Peg insertion task
     - `peg.stl <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Props/STL/OmniReset/peg.stl>`__, `peghole.stl <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Props/STL/OmniReset/peghole.stl>`__
   * - Leg twisting task (based on `FurnitureBench <https://arxiv.org/abs/2305.12821>`__)
     - `fbleg.stl <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Props/STL/OmniReset/fbleg.stl>`__, `fbtabletop.stl <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Props/STL/OmniReset/fbtabletop.stl>`__
   * - Drawer assembly task (based on `FurnitureBench <https://arxiv.org/abs/2305.12821>`__)
     - `drawer_bottom.stl <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Props/STL/OmniReset/drawer_bottom.stl>`__, `drawer_box.stl <https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Props/STL/OmniReset/drawer_box.stl>`__

----

.. _camera-calibration-section:

Calibrate Cameras
-----------------

Virtual cameras in simulation must match your real camera poses and intrinsics so the distilled policy transfers to real RGB observations.

**Prerequisites**

1. The calibration workflow switches between two environments: ``robodiff_real`` for real-robot scripts (Step 1) and ``env_uwlab`` for UWLab simulation scripts (Step 2). Set up ``robodiff_real`` in :ref:`Installing Diffusion Policy <installing-diffusion-policy>` above.

2. Print an ArUco marker: the calibration scripts use dictionary **6x6_50**, marker **ID 12**, printed at **150 mm**. Download the printable PDF: :download:`marker_6x6_150mm_id12.pdf <../../_static/publications/omnireset/marker_6x6_150mm_id12.pdf>`.

3. Place the printed marker flat on the table near the robot base (see the :ref:`camera setup photo <camera-hardware-setup>` above for an example placement). Measure the offset (in meters) from the marker center to the robot base-frame origin and update ``aruco_offset`` in ``0_camera_calibrate.py``. If you place the marker in the same position as our setup photo, the default ``[0.24, 0.0, 0.0]`` should work.

4. Record the robot's joint angles (in degrees) at the pose used for the reference image. You can read them from the UR teach pendant or from ``1_camera_get_rgb.py`` output. Pass them to ``align_cameras.py`` via ``--joint_angles`` so the simulated robot matches the real pose.

.. tip::

   **Wrist camera calibration:** Put the UR7e into zero-gravity (freedrive) mode and manually position the arm so the wrist camera has a clear view of the ArUco marker.

**Calibration workflow**

Calibrate the side and wrist cameras one at a time. For each camera: (a) run ArUco calibration and capture a reference RGB on the real robot, (b) convert extrinsics, (c) interactively align the sim camera to the real image, then (d) paste the result into the config. **Unplug the other camera** while calibrating one.

Real-world scripts live in the `diffusion_policy <https://github.com/UW-Lab/diffusion_policy/tree/2f0bea3fb40bb9b60b38a3193be75835de3868b3>`_ repo (commit ``2f0bea3``) under ``scripts/sim2real/``. The interactive alignment tool lives in UWLab.

.. tab-set::

   .. tab-item:: Side Camera

      **Step 1: Calibrate & capture (diffusion_policy, robodiff_real)**

      .. code:: bash

         conda activate robodiff_real
         cd diffusion_policy
         python scripts/sim2real/0_camera_calibrate.py
         python scripts/sim2real/1_camera_get_rgb.py
         python scripts/sim2real/2_get_isaacsim_extrinsics.py

      Copy the ``pos``, ``rot``, and ``focal_length`` printed by ``2_get_isaacsim_extrinsics.py`` into the corresponding ``side_camera`` entry in ``camera_align_cfg.py`` as the initial guess for interactive alignment.

      **Step 2: Interactive alignment (UWLab, env_uwlab)**

      .. code:: bash

         conda activate env_uwlab
         cd UWLab
         python scripts_v2/tools/sim2real/align_cameras.py \
             --visualizer none \
             --camera side_camera \
             --real_image /path/to/real_side.png \
             --joint_angles <j1> <j2> <j3> <j4> <j5> <j6>

      Replace ``<j1>`` … ``<j6>`` with the real robot's joint angles in degrees.

      Press ``p`` to print the calibrated ``pos``, ``rot``, and ``focal_length``.

      .. figure:: ../../_static/publications/omnireset/example_blend_side_camera.png
         :width: 80%
         :align: center
         :alt: Example blend after aligning the side camera

         Sample aligned sim-to-real blend (50% opacity).

   .. tab-item:: Wrist Camera

      **Step 1: Calibrate & capture (diffusion_policy, robodiff_real)**

      .. code:: bash

         conda activate robodiff_real
         cd diffusion_policy
         python scripts/sim2real/0_camera_calibrate.py
         python scripts/sim2real/1_camera_get_rgb.py
         python scripts/sim2real/2_get_isaacsim_extrinsics.py

      Copy the ``pos``, ``rot``, and ``focal_length`` printed by ``2_get_isaacsim_extrinsics.py`` into the corresponding ``wrist_camera`` entry in ``camera_align_cfg.py`` as the initial guess for interactive alignment.

      **Step 2: Interactive alignment (UWLab, env_uwlab)**

      .. code:: bash

         conda activate env_uwlab
         cd UWLab
         python scripts_v2/tools/sim2real/align_cameras.py \
             --visualizer none \
             --camera wrist_camera \
             --real_image /path/to/real_wrist.png \
             --joint_angles <j1> <j2> <j3> <j4> <j5> <j6>

      Replace ``<j1>`` … ``<j6>`` with the real robot's joint angles in degrees.

      Press ``p`` to print the calibrated ``pos``, ``rot``, and ``focal_length``.

      .. figure:: ../../_static/publications/omnireset/example_blend_wrist_camera.png
         :width: 80%
         :align: center
         :alt: Example blend after aligning the wrist camera

         Sample aligned sim-to-real blend (50% opacity).

**Update config**

After aligning each camera, paste the resulting ``pos``, ``rot``, and ``focal_length`` into the side and wrist camera mounts in ``rgb_scene_cfg.py``, from which the DAgger scene copies them:

.. code:: text

   source/uwlab_tasks/.../omnireset/config/ur7e_robotiq_2f85/rgb_scene_cfg.py

Update the side and wrist camera definitions with the calibrated values; the camera pose randomization is centered on them.

.. caution::

   Every ``rot`` in these configs is a quaternion in
   ``(x, y, z, w)`` order. ``align_cameras.py`` prints its ``rot`` in that order. ``2_get_isaacsim_extrinsics.py``
   in the diffusion_policy repo prints ``(w, x, y, z)`` order, so move the first element to the end
   before pasting its output (or convert with
   ``isaaclab.utils.math.convert_quat(q, to="xyzw")``). A quaternion pasted in the old order is a
   different camera pose, not an error.

With calibrated cameras, proceed to :doc:`distillation` to train the DAgger student.

----

Citations
---------

If you use the system identification pipeline, please cite PACE. The leg-twisting and drawer-assembly tasks are based on FurnitureBench. For real-robot deployment and the diffusion_policy codebase, cite Diffusion Policy:

.. code:: bibtex

   @misc{chi2024diffusionpolicyvisuomotorpolicy,
     title={Diffusion Policy: Visuomotor Policy Learning via Action Diffusion},
     author={Cheng Chi and Zhenjia Xu and Siyuan Feng and Eric Cousineau and Yilun Du and Benjamin Burchfiel and Russ Tedrake and Shuran Song},
     year={2024},
     eprint={2303.04137},
     archivePrefix={arXiv},
     primaryClass={cs.RO},
     url={https://arxiv.org/abs/2303.04137},
   }

   @article{bjelonic2025towards,
     title         = {Towards Bridging the Gap: Systematic Sim-to-Real Transfer for Diverse Legged Robots},
     author        = {Bjelonic, Filip and Tischhauser, Fabian and Hutter, Marco},
     journal       = {arXiv preprint arXiv:2509.06342},
     year          = {2025},
     eprint        = {2509.06342},
     archivePrefix = {arXiv},
     primaryClass  = {cs.RO},
   }

   @misc{heo2023furniturebenchreproduciblerealworldbenchmark,
     title={FurnitureBench: Reproducible Real-World Benchmark for Long-Horizon Complex Manipulation},
     author={Minho Heo and Youngwoon Lee and Doohyun Lee and Joseph J. Lim},
     year={2023},
     eprint={2305.12821},
     archivePrefix={arXiv},
     primaryClass={cs.RO},
     url={https://arxiv.org/abs/2305.12821},
   }
