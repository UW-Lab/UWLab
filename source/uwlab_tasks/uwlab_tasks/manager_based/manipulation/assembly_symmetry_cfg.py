# Copyright (c) 2024-2027, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry groups of the assembly assets."""

from typing import NamedTuple


class AssemblySymmetryCfg(NamedTuple):
    """Rotations of a held asset that leave its assembly unchanged."""

    yaw_order: int = 1
    """Number of equivalent yaws about the asset's local Z axis."""
    flip: bool = False
    """Whether the half-turn about the local Y axis is also an equivalence."""
    flip_yaw_degrees: float = 0.0
    """Yaw [deg] that goes with the flip (the thread phase of a nut)."""
    cube: bool = False
    """Whether the group is the 24 rotations of a cube."""
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Point the rotations act about [m], in asset root coordinates."""
    continuous_yaw: bool = False
    """Whether every yaw about the local Z axis is an equivalence."""


ASSEMBLY_SYMMETRIES = {
    "nist_rod": AssemblySymmetryCfg(flip=True, continuous_yaw=True),
    "nist_rect": AssemblySymmetryCfg(yaw_order=2, flip=True, center=(0.0, 0.0, 0.024998552165925503)),
    "nist_gear": AssemblySymmetryCfg(yaw_order=40, center=(0.02025, 0.0, 0.0)),
    "nist_bnc": AssemblySymmetryCfg(yaw_order=2),
    "nist_waterproof": AssemblySymmetryCfg(),
    "nist_nut": AssemblySymmetryCfg(
        flip=True, flip_yaw_degrees=241.4635507296404, center=(0.0, 0.0, 0.019155951216816902)
    ),
    "nist_nut_any_yaw": AssemblySymmetryCfg(flip=True, continuous_yaw=True, center=(0.0, 0.0, 0.019155951216816902)),
    "omni_peg": AssemblySymmetryCfg(yaw_order=4, flip=True),
    "omni_leg": AssemblySymmetryCfg(),
    "omni_drawer": AssemblySymmetryCfg(),
    "omni_cube": AssemblySymmetryCfg(cube=True),
    "omni_rectangle": AssemblySymmetryCfg(yaw_order=2, flip=True),
    "omni_cupcake": AssemblySymmetryCfg(continuous_yaw=True),
}

OMNIRESET_ASSET_SYMMETRY = {
    "peg": "omni_peg",
    "square_leg": "omni_leg",
    "drawer_bottom": "omni_drawer",
    "insertive_cube": "omni_cube",
    "rectangle": "omni_rectangle",
    "cupcake": "omni_cupcake",
}
"""Symmetry of each OmniReset insertive asset, by USD file stem."""
