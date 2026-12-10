Welcome to UW Lab!
==================

.. figure:: source/_static/uwlab.jpg
   :width: 100%
   :alt: UW LAB Robots

**UW Lab** extends `Isaac Lab <https://github.com/isaac-sim/IsaacLab>`_ with the robots, assets, learning
code and benchmark tasks behind the University of Washington's robot-learning research. It installs on
top of Isaac Lab 3.0 and follows its principles of modularity, agility, openness and a
batteries-included design.

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: :octicon:`download` Install
      :link: source/setup/installation/index
      :link-type: doc

      Install Isaac Sim 6.2, then Isaac Lab 3.0 and UW Lab with ``./uwlab.sh -i``.

   .. grid-item-card:: :octicon:`apps` Environments
      :link: source/overview/environments
      :link-type: doc

      Browse every UW Lab task and build a command.

   .. grid-item-card:: :octicon:`book` Publications
      :link: source/publications/omnireset/index
      :link-type: doc

      OmniReset, Success-Guided Sampling and Parental Guidance.

.. note::

   This documentation builds upon the NVIDIA Isaac Lab documentation with namespace updates. For
   Isaac Lab itself, see the `Isaac Lab documentation <https://isaac-sim.github.io/IsaacLab/main/index.html>`_.


License
=======

The UW Lab framework is open-sourced under the BSD-3-Clause license.
Please refer to :ref:`license` for more details.


Acknowledgement
===============

UW Lab development initiated from the `Orbit <https://isaac-orbit.github.io/>`_ framework.
We would appreciate if you would cite it in academic publications as well:

.. code:: bibtex

   @article{mittal2023orbit,
      author={Mittal, Mayank and Yu, Calvin and Yu, Qinxi and Liu, Jingzhou and Rudin, Nikita and Hoeller, David and Yuan, Jia Lin and Singh, Ritvik and Guo, Yunrong and Mazhar, Hammad and Mandlekar, Ajay and Babich, Buck and State, Gavriel and Hutter, Marco and Garg, Animesh},
      journal={IEEE Robotics and Automation Letters},
      title={Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments},
      year={2023},
      volume={8},
      number={6},
      pages={3740-3747},
      doi={10.1109/LRA.2023.3270034}
   }


Table of Contents
=================

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   :titlesonly:

   source/setup/installation/index
   source/overview/environments

.. toctree::
   :maxdepth: 1
   :caption: Publications
   :titlesonly:

   source/publications/omnireset/index
   source/publications/sgs/index
   source/publications/pg1

.. toctree::
   :maxdepth: 2
   :caption: Deployment
   :titlesonly:

   source/deployment/index

.. toctree::
   :maxdepth: 2
   :caption: Developer Tools
   :titlesonly:

   source/overview/developer-guide/index

.. toctree::
   :maxdepth: 1
   :caption: References

   source/refs/license

.. toctree::
    :hidden:
    :caption: Project Links

    UW Lab <https://github.com/UW-Lab/UWLab>
    Isaac Lab <https://github.com/isaac-sim/IsaacLab>
    Isaac Lab Documentation <https://isaac-sim.github.io/IsaacLab/main/index.html>
    NVIDIA Isaac Sim <https://docs.isaacsim.omniverse.nvidia.com/latest/index.html>
    Newton <https://github.com/newton-physics/newton>

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
