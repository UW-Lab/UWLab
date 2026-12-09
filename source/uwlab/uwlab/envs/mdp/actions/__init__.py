# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Various action terms that can be used in the environment."""

import importlib

from .actions_cfg import *

# Loaded on first use: the action terms import simulation classes, which task configurations must not.
_LAZY = {
    "DefaultJointPositionStaticAction": ".default_joint_static_action",
    "MultiConstraintDifferentialInverseKinematicsAction": ".task_space_actions",
    "VisualizableJointTargetPosition": ".visualizable_joint_target_position",
}


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
