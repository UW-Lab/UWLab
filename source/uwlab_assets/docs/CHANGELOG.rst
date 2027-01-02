Changelog
---------

0.6.7 (2027-01-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the thread radius of the M16 nut and bolt, which was about 0.008 mm too small on both, and fine-tuned the nut
  expert on the fixed parts.

0.6.6 (2027-01-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the M16 nut and bolt to threads within the ISO 965 6H/6g tolerances, with 0.22 mm of clearance instead of
  0.89 mm, and fine-tuned the nut expert and RGB student on them.

0.6.5 (2026-12-31)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated all 12 state-based experts and six RGB students for the shared part friction and wider NIST start positions in
  ``uwlab_tasks`` 0.15.0. The M16 nut expert and student are trained from scratch on the corrected nut target.

0.6.4 (2026-12-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``yaw`` limits to the ``success_thresholds`` of the six OmniReset receptive objects.

Changed
^^^^^^^

* Updated the drawer and cube state-based experts and the drawer RGB student to checkpoints trained from scratch with
  the yaw check. The previous drawer policies insert the drawer sideways.

0.6.3 (2026-12-27)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the M16 nut mesh, which was squeezed about 2.6% along Y. The hex and the threaded hole are round again and the
  mesh is watertight.

Changed
^^^^^^^

* Updated the nut threading state-based expert and RGB student to checkpoints trained on the round nut. The expert's
  point cloud is sampled from the mesh, so the previous expert does not work with the round nut.

0.6.2 (2026-12-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Robotiq 2F-85 fingertip collision shape of the calibrated UR7e. It was the convex hull of the fingertip
  and stuck out up to 7 mm past the drawn mesh on the back. It is now three convex pieces that follow the fingertip.

Changed
^^^^^^^

* Updated the state-based experts and the drawer and nut RGB students to checkpoints fine-tuned on the fixed shape.

0.6.1 (2026-12-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the SGS and NIST assets.

Changed
^^^^^^^

* Updated to Isaac Lab 3.1.0.

Removed
^^^^^^^

* Removed the LEAP Hand and xArm + LEAP Hand robot configurations.

0.6.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated assets to Isaac Lab 3.0 Early Access / Isaac Sim 6.1 with scalar-last
  ``(x, y, z, w)`` quaternions and compatible OmniReset datasets and checkpoints.
* Pinned cloud assets to the canonical ``isaaclab3`` Hugging Face branch's verified
  snapshot. Publish new assets on ``isaaclab3`` and update the commit pin deliberately;
  ``main`` remains the legacy Isaac Lab 2.x asset line.
* Aligned the USD Python provider using ``usd-exchange``. Use a fresh environment when
  upgrading to avoid overlapping ``pxr`` files from ``usd-core``.


0.5.2 (2025-03-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* ur5 driver added to ur5 robot


0.5.1 (2024-10-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* add teleoperation config to leap xarm


0.5.0 (2024-10-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* added custom franka setup at :mod:`uwlab_asset.franka`

0.4.1 (2024-09-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Fixed the reversed y axis in Tycho Teleop Cfg at :data:`uwlab_asset.tycho.action.TELEOP_CFG`

0.4.0 (2024-09-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Introduced Teleop Cfg in robot tycho and franka

0.3.3 (2024-08-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* fixed the device inconsistency in :func:`uwlab_asset.tycho.mdp.termination:terminate_extremely_bad_posture`
  where the device is hardcoded as "cuda" instead of "env.device"

0.3.2 (2024-08-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* renamed HEBI_ORIBIT_ARTICULATION, and HEBI_CUSTOM_ARTICULATION to HEBI_ARTICULATION
  at :file:`uwlab_asset.tycho.tycho.py` since they are all same.


0.3.1 (2024-08-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* fixed problem where the order of tycho gripper joint action idex and body joint pos are reversed
  :class:`uwlab_asset.tycho.actions.IkdeltaAction` and :class:`uwlab_asset.tycho.actions.IkabsoluteAction`

0.3.0 (2024-07-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* updated dependency and meta information to isaac sim 4.1.0


0.2.0 (2024-07-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^^^

* Created new folder storing :class:`uwlab_asset.unitree` extensions



0.1.3 (2024-07-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bug fix at :data:`uwlab_assets.robots.leap.actions.LEAP_JOINT_POSITION`
  and :data:`uwlab_assets.robots.leap.actions.LEAP_JOINT_EFFORT` because
  previous version did not include all joint name. it used to be
  ``joint_names=["j.*"]`` now becomes ``joint_names=["w.*", "j.*"]``




0.1.2 (2024-07-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created new folder storing ``uwlab_asset.anymal``
* Created new folder storing ``uwlab_asset.leap``


0.1.1 (2024-07-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created new folder storing ``uwlab_asset.tycho``


0.1.0 (2024-07-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created new folder storing ``uwlab_asset``
