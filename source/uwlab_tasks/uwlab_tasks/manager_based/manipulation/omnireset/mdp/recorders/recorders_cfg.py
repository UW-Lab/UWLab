# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass

from . import recorders


@configclass
class StableStateRecorderCfg(RecorderTermCfg):
    """Configuration for the stable state recorder term."""

    class_type: type[RecorderTerm] = recorders.StableStateRecorder


@configclass
class StableStateRecorderManagerCfg(RecorderManagerBaseCfg):
    """Records the scene state of every successful reset proposal."""

    record_pre_reset_states = StableStateRecorderCfg()
