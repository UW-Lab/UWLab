.. _uwlab-installation-root:
.. _uwlab-pip-installation:

Installation
============

.. image:: https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg
   :target: https://developer.nvidia.com/isaac-sim
   :alt: Isaac Sim 6.2.0

.. image:: https://img.shields.io/badge/IsaacLab-3.0.0-silver.svg
   :target: https://github.com/isaac-sim/IsaacLab
   :alt: Isaac Lab 3.0.0

.. image:: https://img.shields.io/badge/python-3.12-blue.svg
   :target: https://www.python.org/downloads/release/python-3120/
   :alt: Python 3.12

.. image:: https://img.shields.io/badge/platform-linux--64-orange.svg
   :target: https://releases.ubuntu.com/24.04/
   :alt: Linux x86_64

**One command installs everything.** ``./uwlab.sh -i`` installs the pinned Isaac Lab 3.0, Isaac Sim 6.2,
Newton, PyTorch and every UW Lab package into your Python environment. Start with the recommended setup,
or choose another installation method below.

Choose an installation path
---------------------------

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: **Python environment + uwlab.sh**
      :link: installation-method-recommended
      :link-type: ref

      Create a Python 3.12 environment, clone UW Lab and run ``./uwlab.sh -i``.
      **Recommended for most users.**

   .. grid-item-card:: **Isaac Sim binaries or source build**
      :link: uwlab-binaries-installation
      :link-type: ref

      Use an Isaac Sim 6.2 download or your own build instead of the pip packages.

   .. grid-item-card:: **Docker containers**
      :link: installation-method-container
      :link-type: ref

      Build a container image with Isaac Sim, Isaac Lab and UW Lab.

.. _installation-system-requirements:

System requirements
-------------------

UW Lab has the same requirements as Isaac Lab: see Isaac Lab's
`system requirements <https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html#system-requirements>`_.
``uwlab.sh`` is a Linux shell script, so Windows is not supported.

.. _installation-method-recommended:

Python environment + uwlab.sh (recommended)
-------------------------------------------

1. Create and activate a Python 3.12 environment:

   .. tab-set::

      .. tab-item:: uv

         .. code-block:: bash

            # install uv: https://docs.astral.sh/uv/getting-started/installation/
            uv venv --python 3.12 env_uwlab
            source env_uwlab/bin/activate

      .. tab-item:: conda

         .. code-block:: bash

            conda create -n env_uwlab python=3.12
            conda activate env_uwlab

      .. tab-item:: venv

         .. code-block:: bash

            python3.12 -m venv env_uwlab
            source env_uwlab/bin/activate
            pip install --upgrade pip

2. Clone UW Lab:

   .. code-block:: bash

      git clone https://github.com/uw-lab/UWLab.git
      cd UWLab

3. Install. ``uwlab.sh`` installs ``cmake`` and ``build-essential`` with ``apt`` if ``cmake`` is missing:

   .. code-block:: bash

      ./uwlab.sh --install   # or ./uwlab.sh -i

   .. dropdown:: Other learning frameworks

      Pass an Isaac Lab framework extra to add it, for example ``./uwlab.sh -i skrl``. Valid names are
      Isaac Lab's extras such as ``rl_games``, ``sb3`` and ``skrl``; ``all`` (the default), ``rsl_rl``
      and ``none`` add nothing beyond RSL-RL.

4. Verify the installation:

   .. code-block:: bash

      ./uwlab.sh -p scripts/environments/list_envs.py

   The first Isaac Sim launch asks you to accept the NVIDIA Omniverse license; answer ``Yes``, or set
   ``OMNI_KIT_ACCEPT_EULA=YES`` for non-interactive use. To open a viewport and see an empty scene:

   .. code-block:: bash

      ./uwlab.sh -p scripts/tutorials/00_sim/create_empty.py --viz kit

5. Train a robot. Runs are headless by default; add ``--viz kit`` to watch in the Isaac Sim viewport:

   .. code-block:: bash

      ./uwlab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Ant

   Browse UW Lab's own tasks and build train or play commands in the :doc:`/source/overview/environments`.

Once the environment is active, ``python`` works in place of ``./uwlab.sh -p``.

.. _uwlab-binaries-installation:
.. _uwlab-source-installation:

Isaac Sim binaries or source build
----------------------------------

To use an Isaac Sim 6.2 `download <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html>`__
or your own `source build <https://github.com/isaac-sim/IsaacSim>`__ instead of the pip packages, link it
into the UW Lab checkout as ``_isaac_sim`` before installing:

.. code-block:: bash

   ln -s ~/isaacsim _isaac_sim   # for a source build: <IsaacSim>/_build/linux-x86_64/release
   ./uwlab.sh -i

With no Python environment active, ``uwlab.sh`` installs into and runs with Isaac Sim's bundled Python
(``_isaac_sim/python.sh``).

.. _installation-method-container:

Docker containers
-----------------

UW Lab's container image layers Isaac Lab and UW Lab on the Isaac Sim 6.2 image. See
:doc:`/source/deployment/index` to build and run it, and :doc:`/source/deployment/cluster` for clusters.

Assets
------

UW Lab's assets are hosted on Hugging Face
(`UW-Lab/uwlab-assets <https://huggingface.co/datasets/UW-Lab/uwlab-assets>`_) and download on first
use, so the first run of a task can take a few minutes. Datasets, reset banks and meshes are cached in
``~/.cache/uwlab/assets/<revision>/``; delete that directory to free space or force a fresh download.

For Isaac Sim's own assets, see Isaac Lab's
`Manage Asset Downloads <https://isaac-sim.github.io/IsaacLab/main/source/how-to/manage_asset_downloads.html>`_.

Troubleshooting
---------------

See Isaac Lab's `troubleshooting guide <https://isaac-sim.github.io/IsaacLab/main/source/refs/troubleshooting.html>`_.
