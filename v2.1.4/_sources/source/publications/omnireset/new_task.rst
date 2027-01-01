Create a New Task
=================

This guide walks through adding a custom object pair (insertive + receptive) so you can train OmniReset policies on your own tasks.

----

Step 1: Prepare Meshes in Blender
----------------------------------

All mesh-level properties must be set in Blender before export. Isaac Sim does not modify mesh geometry on import, so scale and orientation must be baked into the vertices here.

In a single Blender session:

1. Rescale objects to real-world dimensions (meters). ``Ctrl+A`` > Rotation & Scale to bake transforms.
2. Reorient so Z-axis points up when the object is resting on a table: ``Tab`` > Edit Mode, ``A`` to select all, rotate as needed (e.g. ``R X 90``).
3. Set origin: right-click > Set Origin > Origin to Center of Mass (Volume).
4. Place both objects in assembled pose, record the relative transform for ``assembled_pose`` to be used in Step 4.
   Write its rotation as a quaternion in ``(x, y, z, w)`` order.
5. Export each object as ``.usdz``.

.. raw:: html

   <div style="text-align: center; margin: 20px 0;">
     <video width="640" controls>
       <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/omnireset-new-task-blender-tutorial.mp4" type="video/mp4">
       Your browser does not support the video tag.
     </video>
   </div>

----

Step 2: Set Up USD in Isaac Sim
--------------------------------

Import the exported mesh into Isaac Sim and restructure it into the standard asset format:

1. Import the ``.usdz`` into a new USD stage.
2. Separate the mesh into a visual mesh (with materials) and a collision mesh (invisible, with SDF physics collider).
3. Save as ``.usd``.

.. tip::

   If objects appear in the wrong place in Step 6, try adding the Rigid Body component to the root prim, setting the SDF collider only on the collision mesh, and removing physics from the visual mesh.

.. raw:: html

   <div style="text-align: center; margin: 20px 0;">
     <video width="640" controls>
       <source src="https://huggingface.co/datasets/UW-Lab/uwlab-assets/resolve/main/Media/OmniReset/omnireset-new-task-isaacsim-tutorial.mp4" type="video/mp4">
       Your browser does not support the video tag.
     </video>
   </div>

----

Step 3: Compute Bottom Offset
-------------------------------

The bottom offset is the distance from the object's origin to its lowest point, used for spawning objects flush on the table. Run on each ``.usd`` from Step 2:

.. code:: bash

   python scripts_v2/tools/compute_bottom_offset.py /path/to/object.usd

Example output::

   bottom_offset: 0.056658

Record these values for Step 4.

----

Step 4: Create Metadata
-------------------------

Create a ``metadata.yaml`` file **in the same folder** as each ``.usd``:

.. code:: text

   My_Insertive_Object/
     my_insertive_object.usd
     metadata.yaml

   My_Receptive_Object/
     my_receptive_object.usd
     metadata.yaml

The metadata has the following fields:

- ``assembled_offset``: Transform from the insertive object to this object in the assembled pose. Always identity for the insertive object; for the receptive object, use the relative transform recorded in Step 1.
- ``bottom_offset``: Transform from origin to the bottom of the object. The Z value is the **negative** of the script output from Step 3.
- ``quat_convention``: Must be ``xyzw`` (identity is ``[0.0, 0.0, 0.0, 1.0]``); metadata without this key is
  rejected.
- ``success_thresholds`` (receptive only): How tightly the policy must align parts. Use ``position: 0.0025, orientation: 0.025`` for tight-fit tasks (e.g. screw insertion). For looser tasks (e.g. cube stacking), try ``position: 0.005, orientation: 0.05``. May need to tune depending on the task.

  - ``position``: Distance [m] to the assembled pose.
  - ``orientation``: Tilt [rad], roll plus pitch.
  - ``yaw``: Yaw [rad] about the assembled pose, or ``free`` if every yaw is a correct assembly (round parts, or threads that already tie yaw to depth). Required, start with ``0.05``.

  All three are measured to the closest equivalent pose in the insertive object's symmetry group (Step 5).

**Insertive object** example:

.. code:: yaml

   assembled_offset:
     pos: [0.0, 0.0, 0.0]
     quat: [0.0, 0.0, 0.0, 1.0]
   bottom_offset:
     pos: [0.0, 0.0, -0.056658]
     quat: [0.0, 0.0, 0.0, 1.0]
   quat_convention: xyzw

**Receptive object** example:

.. code:: yaml

   assembled_offset:
     pos: [0.012, 0.0, 0.035]
     quat: [0.0, 0.0, 0.0, 1.0]
   bottom_offset:
     pos: [0.0, 0.0, -0.010169]
     quat: [0.0, 0.0, 0.0, 1.0]
   success_thresholds:
     position: 0.0025
     orientation: 0.025
     yaw: 0.05
   quat_convention: xyzw

----

Step 5: Register the Object Pair
----------------------------------

The task files live under:

.. code:: text

   source/uwlab_tasks/.../omnireset/config/ur7e_robotiq_2f85/

**Scene and task** (``rl_state_cfg.py``):

.. code:: python

   @configclass
   class MyTrainSceneCfg(AssemblyTrainSceneCfg):
       insertive_object = make_newton_insertive_object("/absolute/path/to/my_insertive_object.usd")
       receptive_object = make_newton_receptive_object("/absolute/path/to/my_receptive_object.usd")


   @configclass
   class OmniResetMyTrainCfg(Ur7eRobotiq2f85RelCartesianOSCTrainCfg):
       scene: MyTrainSceneCfg = MyTrainSceneCfg(num_envs=32, env_spacing=1.5)

Add ``("my_insertive_object", "my_receptive_object"): MyTrainSceneCfg`` to ``OBJECT_PAIR_SCENES`` in the same
file, and ``"My"`` to the training task loop in ``__init__.py``, which registers ``UW-OmniReset-My-Ur7e-v0``.

**Symmetry** (``manipulation/assembly_symmetry_cfg.py``): name the rotations of the insertive object that
leave the assembly unchanged, and map its USD file stem to that entry.

.. code:: python

   ASSEMBLY_SYMMETRIES["omni_my"] = AssemblySymmetryCfg()  # no symmetry
   OMNIRESET_ASSET_SYMMETRY["my_insertive_object"] = "omni_my"

**Reset proposals** (``SCRIPTED_RESETS`` in ``reset_states_cfg.py``): where the gripper grasps the object and
how the object leaves its assembled pose.

.. code:: python

   "omni_my": task_mdp.ScriptedResetCfg(
       # Fingertip target in the object frame [m].
       grasp_point=(0.0, 0.0, 0.016),
       # Finger joint angle at which the pads touch the object: about 0.78 - 8.9 * grasp width [m].
       gripper_angle=0.51,
       # Receptive object's assembled_offset from Step 4.
       assembled_pose=(0.012, 0.0, 0.035, 0.0, 0.0, 0.0, 1.0),
       # Translation from assembled to fully withdrawn, in the receptive object's frame [m].
       withdrawal=(0.0, 0.0, 0.035),
   ),

.. tip::

   Use local absolute paths during development. Switch to ``UWLAB_CLOUD_ASSETS_DIR`` when sharing.
   Publish Isaac Lab 3.1 / Isaac Sim 6.3 assets on the ``isaaclab3`` branch of the asset repository
   (the ``v1.3.1`` tag holds the Isaac Lab 2.x files), then pin ``uwlab_assets.UWLAB_CLOUD_ASSETS_REVISION``
   to a commit that contains them.

----

Step 6: Collect Reset States and Train
----------------------------------------

Collect the four reset types, check them in the viewer, and train from them:

.. code:: bash

   for reset_type in ObjectAnywhereEEAnywhere ObjectRestingEEGrasped ObjectAnywhereEEGrasped ObjectPartiallyAssembledEEGrasped; do
       python scripts_v2/tools/record_reset_states.py \
           --task UW-UR7e-${reset_type}-v0 \
           --num_envs 4096 --num_reset_states 10000 \
           --dataset_dir ./Datasets/OmniReset \
           env.scene.insertive_object=my_insertive_object env.scene.receptive_object=my_receptive_object
   done

   python scripts_v2/tools/visualize_reset_states.py \
       --task UW-OmniReset-My-Ur7e-v0 \
       --num_envs 4 --viz newton \
       --dataset_dir ./Datasets/OmniReset

   python scripts/reinforcement_learning/rsl_rl/train.py \
       --task UW-OmniReset-My-Ur7e-v0 \
       --num_envs 16384 \
       env.events.reset_from_reset_states.params.dataset_dir=./Datasets/OmniReset

If few proposals are accepted, adjust the grasp point or gripper angle. See :doc:`rl_training` for the
multi-GPU training command.
