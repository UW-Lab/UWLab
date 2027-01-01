.. _environments:
.. _uw_environments:

Environments
============

Build a command and browse the tasks registered by UW Lab. Click a card to load it into the command
builder, or search and filter by category.

.. raw:: html

   <div class="uw-env-browser" data-uw-environment-browser>
     <noscript>
       The environment browser needs JavaScript. List the registered tasks with
       <code>./uwlab.sh -p scripts/environments/list_envs.py</code>.
     </noscript>
   </div>

The browser lists every training task that UW Lab registers, and a few of Isaac Lab's classic tasks,
which run through the same scripts. Play-only variants (``*-Play-v0``), the RGB DAgger student tasks
(``*-RGBDAgger-v0``), the UR7e calibration tools (``UW-UR7e-Sysid-v0``, ``UW-UR7e-CameraAlign-v0``) and the
reset-collection tasks (``UW-UR7e-Object*-v0``) are registered too but left out.

List the tasks in your installation
-----------------------------------

.. code-block:: bash

   ./uwlab.sh -p scripts/environments/list_envs.py

Isaac Lab tasks
---------------

UW Lab installs Isaac Lab, so its ``Isaac-*`` tasks are available as well. Browse them in the
`Isaac Lab environment browser <https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/environments.html>`_.
