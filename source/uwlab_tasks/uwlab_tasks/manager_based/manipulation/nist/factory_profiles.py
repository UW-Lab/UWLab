# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assembly profiles for NIST tasks."""

import math

from .assembly_keypoints import (
    BOLT_M16,
    CONNECTOR_BNC_BOARD,
    CONNECTOR_BNC_BOARD_ENTRY,
    CONNECTOR_BNC_BOARD_INSERT_START,
    CONNECTOR_WATERPROOF_BOARD,
    CONNECTOR_WATERPROOF_BOARD_ENTRY,
    GEAR_MEDIUM_BOARD,
    GEAR_MEDIUM_BOARD_SHAFT_TIP,
    NIST_BOARD,
    NUT_M16_SCREW_PITCH,
    RECTANGULAR_PEG_16MM_BOARD,
    RECTANGULAR_PEG_16MM_BOARD_ABOVE_TOP,
    RECTANGULAR_PEG_16MM_BOARD_ONE_MM_ABOVE_TOP,
)
from .utils import (
    AssemblyProfileCfg,
    DiscreteYawCfg,
    EndPointsSegmentCfg,
    IncrementalSegmentCfg,
    UniformPoseNoiseCfg,
    UniformYawCfg,
)

ROD_INSERT_PROFILE = AssemblyProfileCfg(
    segments=[
        IncrementalSegmentCfg(
            start_pose=NIST_BOARD.assembled_offset,
            distance=(0.0, 0.0, 0.024),
            ratio=(0.0, 0.0, 0.0),
            start_sampler=UniformYawCfg(),
        )
    ]
)

RECTANGULAR_PEG_16MM_PROFILE = AssemblyProfileCfg(
    segments=[
        IncrementalSegmentCfg(
            fraction=(0.0, 0.7),
            start_sampler=DiscreteYawCfg(yaws=[0.0, math.pi]),
            start_pose=RECTANGULAR_PEG_16MM_BOARD.assembled_offset,
            distance=(0.0, 0.0, 0.024),
        ),
        IncrementalSegmentCfg(
            fraction=(0.7, 1.5),
            start_sampler=UniformPoseNoiseCfg(
                x=(-0.01, 0.01),
                y=(-0.01, 0.01),
                roll=(-0.3, 0.3),
                pitch=(-0.3, 0.3),
                yaw=(-math.pi, math.pi),
            ),
            start_pose=RECTANGULAR_PEG_16MM_BOARD_ONE_MM_ABOVE_TOP,
            distance=(
                0.0,
                0.0,
                RECTANGULAR_PEG_16MM_BOARD_ABOVE_TOP.pos[2] - RECTANGULAR_PEG_16MM_BOARD_ONE_MM_ABOVE_TOP.pos[2],
            ),
        ),
    ]
)


CONNECTOR_WATERPROOF_PROFILE = AssemblyProfileCfg(
    segments=[
        IncrementalSegmentCfg(
            start_pose=CONNECTOR_WATERPROOF_BOARD.assembled_offset,
            distance=(
                0.0,
                0.0,
                CONNECTOR_WATERPROOF_BOARD_ENTRY.pos[2] - CONNECTOR_WATERPROOF_BOARD.assembled_offset.pos[2],
            ),
        )
    ]
)


CONNECTOR_BNC_PROFILE = AssemblyProfileCfg(
    segments=[
        EndPointsSegmentCfg(
            fraction=(0.0, 0.4),
            start_pose=CONNECTOR_BNC_BOARD.assembled_offset,
            end_pose=CONNECTOR_BNC_BOARD_INSERT_START,
        ),
        EndPointsSegmentCfg(
            fraction=(0.4, 1.0),
            start_pose=CONNECTOR_BNC_BOARD_INSERT_START,
            end_pose=CONNECTOR_BNC_BOARD_ENTRY,
        ),
    ]
)

GEAR_MEDIUM_PROFILE = AssemblyProfileCfg(
    segments=[
        IncrementalSegmentCfg(
            fraction=(0.1, 1.0),
            start_sampler=DiscreteYawCfg(yaws=[2 * math.pi * i / 40 for i in range(40)]),
            start_pose=GEAR_MEDIUM_BOARD.assembled_offset,
            distance=(
                0.0,
                0.0,
                GEAR_MEDIUM_BOARD_SHAFT_TIP.pos[2] - GEAR_MEDIUM_BOARD.assembled_offset.pos[2],
            ),
        )
    ]
)

NUT_THREAD_M16_PROFILE = AssemblyProfileCfg(
    segments=[
        IncrementalSegmentCfg(
            start_pose=BOLT_M16.assembled_offset,
            distance=(0.0, 0.0, 6.5 * NUT_M16_SCREW_PITCH),
            ratio=(0.0, 0.0, NUT_M16_SCREW_PITCH / (2 * math.pi)),
        )
    ]
)
