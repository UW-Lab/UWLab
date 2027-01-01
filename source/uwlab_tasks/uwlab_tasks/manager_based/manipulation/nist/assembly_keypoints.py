# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2024-2027, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Assembly and grasp geometry in meters, with xyzw quaternions.

Offsets map asset roots to support faces, mating points and grasp frames.
"""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import warp as wp
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject


@configclass
class Offset:
    """A position + quaternion offset relative to an asset's root frame.

    Args:
        pos: Translation offset [m].
        quat: Orientation offset in (x, y, z, w).
    """

    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # xyzw, identity

    @property
    def pose(self) -> tuple[float, float, float, float, float, float, float]:
        return self.pos + self.quat

    def __post_init__(self):
        self._pos_t: torch.Tensor | None = None
        self._quat_t: torch.Tensor | None = None
        self._inv_pos_t: torch.Tensor | None = None
        self._inv_quat_t: torch.Tensor | None = None

    def _ensure_tensors(self, device: str | torch.device):
        """Materialize and cache forward + inverse tensors on first use."""
        if self._pos_t is None:
            self._pos_t = torch.tensor([self.pos], device=device)
            self._quat_t = torch.tensor([self.quat], device=device)
            self._inv_quat_t = math_utils.quat_inv(self._quat_t)
            self._inv_pos_t = -math_utils.quat_apply(self._inv_quat_t, self._pos_t)

    def pos_t(self, device: str | torch.device) -> torch.Tensor:
        self._ensure_tensors(device)
        assert self._pos_t is not None
        return self._pos_t

    def quat_t(self, device: str | torch.device) -> torch.Tensor:
        self._ensure_tensors(device)
        assert self._quat_t is not None
        return self._quat_t

    def apply(self, root: RigidObject | Articulation) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform this offset into world frame using the asset's live root pose."""
        root_pos = wp.to_torch(root.data.root_pos_w)
        root_quat = wp.to_torch(root.data.root_quat_w)
        self._ensure_tensors(root_pos.device)
        return math_utils.combine_frame_transforms(
            root_pos, root_quat, self._pos_t.expand(root_pos.shape[0], -1), self._quat_t.expand(root_pos.shape[0], -1)
        )

    def combine(self, pos: torch.Tensor, quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose this offset on top of an arbitrary parent frame (given as tensors)."""
        self._ensure_tensors(pos.device)
        return math_utils.combine_frame_transforms(
            pos, quat, self._pos_t.expand(pos.shape[0], -1), self._quat_t.expand(pos.shape[0], -1)
        )

    def subtract(self, pos: torch.Tensor, quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve for root frame A such that ``A.combine(self) == (pos, quat)`` (= T_target * T_self^-1)."""
        self._ensure_tensors(pos.device)
        return math_utils.combine_frame_transforms(
            pos, quat, self._inv_pos_t.expand(pos.shape[0], -1), self._inv_quat_t.expand(pos.shape[0], -1)
        )


@configclass
class ObjectGeometryCfg:
    """Offsets that describe an object for reset / assembly / grasping."""

    symmetry_id: str | None = None
    """Key of the object's full-pose equivalence group in ``assembly_symmetry`` (including center and thread phase)."""

    bottom_offset: Offset = Offset()
    assembled_offset: Offset = Offset()
    grasp_offset: Offset = Offset()  # root -> grasp point (where the gripper grips)
    grasp_touch_theta_newton: float | None = None
    """Robotiq driver angle [rad] near contact for the configured grasp frame on the calibrated UR7e USD under Newton.

    Static mesh calibration: minimum pad clearance 5 micrometers under a 50-micrometer penetration gate. This is
    initialization clearance, not a guarantee of force closure.
    """

    grasp_start_at_touch: bool = False
    """Open the start_grasped gripper only to the calibrated touch angle (:meth:`grasped_theta_range`) before closing.

    Off by default (the randomized start_grasped aperture). BNC needs it: from a randomized aperture the plug is not
    held at the start of start_grasped episodes, so that reset family never succeeds.
    """

    def grasped_theta_range(self) -> tuple[float, float] | None:
        """Return the calibrated touch aperture as a degenerate range, or None if uncalibrated."""
        theta = self.grasp_touch_theta_newton
        if theta is None:
            return None
        return (theta, theta)


NIST_BOARD = ObjectGeometryCfg(
    bottom_offset=Offset(pos=(0.0, 0.0, 0.0)),
    assembled_offset=Offset(pos=(-0.0745, -0.0699, 0.003)),
)

ROD_16MM = ObjectGeometryCfg(
    symmetry_id="nist_rod",
    grasp_touch_theta_newton=0.642390,
    bottom_offset=Offset(pos=(0.0, 0.0, -0.025)),
    assembled_offset=Offset(pos=(0.0, 0.0, -0.025)),
    grasp_offset=Offset(pos=(0.0, 0.0, 0.010)),  # 10 mm above center
)

RECTANGULAR_PEG_16MM = ObjectGeometryCfg(
    symmetry_id="nist_rect",
    bottom_offset=Offset(pos=(0.0, 0.0, 0.0)),
    assembled_offset=Offset(pos=(0.0, 0.0, 0.0)),
    # Wide-face grasp: 42.5 mm above tip, local yaw pi.
    grasp_offset=Offset(pos=(0.0, 0.0, 0.0425), quat=(0.0, 0.0, 1.0, 0.0)),
    grasp_touch_theta_newton=0.699132,
)

RECTANGULAR_PEG_16MM_BOARD = ObjectGeometryCfg(
    bottom_offset=Offset(pos=(0.0, 0.0, 0.0)),
    assembled_offset=Offset(
        pos=(0.15037026, 0.15495965, 0.003),
    ),
)
RECTANGULAR_PEG_16MM_BOARD_ONE_MM_ABOVE_TOP = Offset(
    pos=(0.15037026, 0.15495965, 0.028),
)
RECTANGULAR_PEG_16MM_BOARD_ABOVE_TOP = Offset(
    pos=(0.15037026, 0.15495965, 0.033),
)


CONNECTOR_WATERPROOF_PLUG = ObjectGeometryCfg(
    symmetry_id="nist_waterproof",
    assembled_offset=Offset(pos=(0.0, 0.0, 0.021)),
    grasp_offset=Offset(pos=(0.0, 0.0, 0.044)),
    grasp_touch_theta_newton=0.496661,
)
CONNECTOR_WATERPROOF_BOARD = ObjectGeometryCfg(
    assembled_offset=Offset(
        pos=(0.0754, 0.0061, 0.0482),
        quat=(0.0, 0.0, -0.7071068, 0.7071068),
    )
)
CONNECTOR_WATERPROOF_BOARD_ENTRY = Offset(
    pos=(0.0754, 0.0061, 0.0612),
    quat=(0.0, 0.0, -0.7071068, 0.7071068),
)

CONNECTOR_BNC_PLUG = ObjectGeometryCfg(
    symmetry_id="nist_bnc",
    assembled_offset=Offset(pos=(0.0, 0.0, 0.0107)),
    grasp_offset=Offset(pos=(0.0, 0.0, 0.0197)),
    grasp_touch_theta_newton=0.662384,
    grasp_start_at_touch=True,
)
CONNECTOR_BNC_BOARD = ObjectGeometryCfg(assembled_offset=Offset(pos=(0.0005, 0.0877, 0.0377)))
CONNECTOR_BNC_BOARD_INSERT_START = Offset(
    pos=(0.0005, 0.0877, 0.03935),
    quat=(0.0, 0.0, 0.7071068, 0.7071068),
)
CONNECTOR_BNC_BOARD_ENTRY = Offset(
    pos=(0.0005, 0.0877, 0.0482),
    quat=(0.0, 0.0, 0.7071068, 0.7071068),
)


GEAR_MEDIUM = ObjectGeometryCfg(
    symmetry_id="nist_gear",
    bottom_offset=Offset(pos=(0.02025, 0.0, 0.005)),
    assembled_offset=Offset(pos=(0.02025, 0.0, 0.005)),
    grasp_offset=Offset(pos=(0.02025, 0.0, 0.022)),
    grasp_touch_theta_newton=0.428600,
)
GEAR_TOOTH_COUNT = 40
GEAR_CANONICAL_YAW = math.pi + math.pi / GEAR_TOOTH_COUNT

GEAR_MEDIUM_BOARD = ObjectGeometryCfg(
    assembled_offset=Offset(
        pos=(0.00045, -0.1446, 0.0322),
        quat=(0.0, 0.0, math.sin(GEAR_CANONICAL_YAW / 2), math.cos(GEAR_CANONICAL_YAW / 2)),
    )
)
GEAR_MEDIUM_BOARD_SHAFT_TIP = Offset(
    pos=(0.00045, -0.1446, 0.0522),
    quat=(0.0, 0.0, math.sin(GEAR_CANONICAL_YAW / 2), math.cos(GEAR_CANONICAL_YAW / 2)),
)

BOLT_M16 = ObjectGeometryCfg(
    bottom_offset=Offset(pos=(0.0, 0.0, 0.0)),
    # Nut flat on the board, with the yaw that keeps the threads in phase at this height.
    assembled_offset=Offset(pos=(0.0, 0.0, 0.01886), quat=(0.0, 0.0, 0.9759168, 0.2181432)),
)
BOLT_M16_TIP = Offset(pos=(0.0, 0.0, 0.035))  # thread tip: start_grasped hover anchor

BOLT_M16_ON_NIST_BOARD = Offset(pos=(-0.1496, -0.14509754, 0.005492))

NUT_M16 = ObjectGeometryCfg(
    symmetry_id="nist_nut",
    grasp_touch_theta_newton=0.571250,
    bottom_offset=Offset(pos=(0.0, 0.0, 0.010)),
    assembled_offset=Offset(pos=(0.0, 0.0, 0.010)),
    # Across the flats, 90 deg about z for the side approach.
    grasp_offset=Offset(pos=(0.0, 0.0, 0.010), quat=(0.0, 0.0, -0.7071068, 0.7071068)),
)
NUT_M16_GRASP_MIDDLE = Offset(pos=(0.0, 0.0, 0.0165))  # EE IK anchor at the nut's axial middle
NUT_M16_SCREW_PITCH = 0.002  # [m/rev] M16x2.0
