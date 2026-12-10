.. _container-deployment:
.. _deployment-docker:

Docker Containers
=================

``docker/container.py`` builds and runs UW Lab in a container. It wraps ``docker compose``, so that you
name a profile and the script picks the matching Dockerfile, environment files and volume mounts. The
image it builds is also what :doc:`cluster` converts to an Apptainer image.

Clone UW Lab before running the commands below:

.. code-block:: bash

   git clone https://github.com/uw-lab/UWLab.git
   cd UWLab

.. caution::

   The image is built on the Isaac Sim Docker image. By running the container you agree to the
   `NVIDIA Software License Agreement`_. If you do not agree to the EULA, do not run it.

Prerequisites
-------------

Install `Docker Engine`_, `Docker Compose`_ and the `NVIDIA Container Toolkit`_, and follow Docker's
`post-installation steps`_ so that it runs without ``sudo``. Use Docker Engine 26.0.0 and Docker Compose
2.25.0 or newer. The Isaac Sim documentation on `container installation`_ covers the same prerequisites
in more detail.

.. note::

   Due to limitations with `snap <https://snapcraft.io/docs/home-outside-home>`_, keep the UW Lab
   directory under the ``/home`` directory tree when using Docker.

Container profiles
------------------

A profile is a Docker Compose profile. Naming one selects a matched set: one service, one Dockerfile, one
set of environment files and one image name.

.. list-table::
   :header-rows: 1
   :widths: 12 18 22 24 24

   * - Profile
     - Compose service
     - Dockerfile
     - Environment files
     - Built on top of
   * - ``base``
     - ``uw-lab-base``
     - ``Dockerfile.base``
     - ``.env.base``
     - the Isaac Sim 6.2 image
   * - ``ros2``
     - ``uw-lab-ros2``
     - ``Dockerfile.ros2``
     - ``.env.base``, ``.env.ros2``
     - ``uw-lab-base``, plus ROS 2 Jazzy

Every command below takes the profile as its first positional argument and defaults to ``base``. The
image and the container are both named ``uw-lab-<profile>``. Pass ``--suffix`` to append a name suffix
(``uw-lab-base-custom``) when you want several variants of one profile side by side; do not use it with
cluster deployments.

The ``ros2`` profile installs the apt package named by ``ROS2_APT_PACKAGE`` in ``docker/.env.ros2``
(``ros-base`` by default) with both FastRTPS and CycloneDDS; ``RMW_IMPLEMENTATION`` selects the middleware,
and their XML profiles are in ``docker/.ros``.

Start, run and retrieve results
-------------------------------

From the repository root on the host, build and start the ``base`` container, then open a shell in it.
Append a profile to target a different image:

.. code-block:: bash

   ./docker/container.py start
   ./docker/container.py enter

Inside the container, ``uwlab`` is an alias for ``/workspace/uwlab/uwlab.sh``. Train the ant for two updates:

.. code-block:: bash

   uwlab -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Ant --max_iterations 2

The run writes its checkpoints and TensorBoard events under ``/workspace/uwlab/logs``. Type ``exit`` to
return to the host shell, and copy the results out **before** stopping the container:

.. code-block:: bash

   ./docker/container.py copy
   ./docker/container.py stop

The logs are now in ``docker/artifacts/logs`` on the host. ``stop`` removes the container together with
its named volumes (caches, logs and data), so anything you have not copied is gone. The image remains; to
remove it as well, run ``docker image rm uw-lab-base``, and the next ``start`` rebuilds it.

.. note::

   The image copies the repository to ``/workspace/uwlab`` at build time. To keep the development loop
   fast, the compose file bind-mounts ``source``, ``scripts``, ``docs`` and ``tools`` from the host, so
   changes to those directories appear inside the container immediately. Everything else requires a
   rebuild: run ``./docker/container.py start`` again.

container.py command reference
------------------------------

Run ``./docker/container.py --help`` to list the commands and ``./docker/container.py <command> --help``
for a command's arguments.

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Command
     - Description
   * - ``start``
     - Build the image and start the container in the background.
   * - ``enter``
     - Open a Bash shell in the running container.
   * - ``config``
     - Print the merged Compose configuration. Use ``--output-yaml <path>`` to write it to a file instead.
   * - ``copy``
     - Copy logs, data and built documentation to ``docker/artifacts`` on the host.
   * - ``stop``
     - Stop and remove the container and its named volumes.

Every command accepts the following arguments:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Argument
     - Description
   * - ``profile``
     - Optional profile name; defaults to ``base``. The other profile is ``ros2``.
   * - ``--files [FILE ...]``
     - Merge additional Compose YAML files after ``docker-compose.yaml``, in the supplied order.
   * - ``--env-files [FILE ...]``
     - Merge additional environment files after the profile defaults, in the supplied order.
   * - ``--suffix [SUFFIX]``
     - Append ``-SUFFIX`` to the image and container names.

Volumes
-------

The compose file declares named volumes for Isaac Sim's caches, logs and your own data. They live as long
as the container: ``container.py stop`` deletes them. ``container.py copy`` extracts the three you are
most likely to want on the host (``logs``, ``data_storage`` and ``docs/_build``) into
``docker/artifacts``. For anything else, use ``docker cp``, for example
``docker cp uw-lab-base:/workspace/uwlab/logs .``.

.. dropdown:: All named volumes and their container paths

   .. list-table::
      :header-rows: 1
      :widths: 25 40 35

      * - Volume
        - Stores
        - Container path
      * - ``isaac-cache-kit``
        - Cached Kit resources
        - ``/isaac-sim/kit/cache``
      * - ``isaac-cache-ov``
        - Cached OV resources
        - ``/root/.cache/ov``
      * - ``isaac-cache-pip``
        - Cached pip resources
        - ``/root/.cache/pip``
      * - ``isaac-cache-gl``
        - Cached GLCache resources
        - ``/root/.cache/nvidia/GLCache``
      * - ``isaac-cache-compute``
        - Cached compute resources
        - ``/root/.nv/ComputeCache``
      * - ``isaac-logs``
        - Logs generated by Omniverse
        - ``/root/.nvidia-omniverse/logs``
      * - ``isaac-carb-logs``
        - Logs generated by carb
        - ``/isaac-sim/kit/logs/Kit/Isaac-Sim``
      * - ``isaac-data``
        - Data generated by Omniverse
        - ``/root/.local/share/ov/data``
      * - ``isaac-docs``
        - Documents generated by Omniverse
        - ``/root/Documents``
      * - ``uw-lab-docs``
        - UW Lab documentation built inside the container
        - ``/workspace/uwlab/docs/_build``
      * - ``uw-lab-logs``
        - Logs of UW Lab workflows run inside the container
        - ``/workspace/uwlab/logs``
      * - ``uw-lab-data``
        - Data you want to keep while the container exists
        - ``/workspace/uwlab/data_storage``

   Run ``docker volume ls`` on the host to find the actual names, which include the Compose project
   prefix, then ``docker volume inspect <volume-name>``.

Display forwarding with X11
---------------------------

X11 forwarding lets GUI applications started inside the container display on the host. The first
``start`` asks whether to enable it and records the answer in ``docker/.container.cfg``. To change it
later, set ``X11_FORWARDING_ENABLED`` to ``0`` or ``1`` in that file and run ``start`` again; the rebuild
is what applies the change.

Python interpreter
------------------

The container uses Isaac Sim's Python, ``/isaac-sim/python.sh``. Interactive shells alias ``python``,
``python3``, ``pip``, ``pip3`` and ``tensorboard`` to it; in scripts, call ``/workspace/uwlab/uwlab.sh -p``.

.. toctree::
   :maxdepth: 1
   :hidden:

   cluster

.. _`NVIDIA Software License Agreement`: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement
.. _`container installation`: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_container.html
.. _`Docker Engine`: https://docs.docker.com/engine/install/
.. _`Docker Compose`: https://docs.docker.com/compose/install/linux/#install-using-the-repository
.. _`post-installation steps`: https://docs.docker.com/engine/install/linux-postinstall/
.. _`NVIDIA Container Toolkit`: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
