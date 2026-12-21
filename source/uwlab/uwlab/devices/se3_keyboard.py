# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import torch
import weakref
from collections.abc import Callable
from scipy.spatial.transform import Rotation
from typing import TYPE_CHECKING

from isaaclab.devices import DeviceBase
from isaaclab.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from uwlab.devices import KeyboardCfg


class Se3Keyboard(DeviceBase):
    """A keyboard controller for sending SE(3) commands as absolute poses and binary command (open/close).

    This class is designed to provide a keyboard controller for a robotic arm with a gripper.
    It uses the Omniverse keyboard interface to listen to keyboard events and map them to robot's
    task-space commands. Different from Isaac Lab Se3Keyboard that adds delta command to current robot pose,
    this implementation controls a target pose which robot actively tracks. this error corrective property is
    advantageous to use when robot is prone to drift or under actuated

    The command comprises of two parts:

    * absolute pose: a 6D vector of (x, y, z, roll, pitch, yaw) in meters and radians.
    * gripper: a binary command to open or close the gripper.

    Key bindings:
        ============================== ================= =================
        Description                    Key (+ve axis)    Key (-ve axis)
        ============================== ================= =================
        Toggle gripper (open/close)    K
        Move along x-axis              W                 S
        Move along y-axis              A                 D
        Move along z-axis              Q                 E
        Rotate along x-axis            Z                 X
        Rotate along y-axis            T                 G
        Rotate along z-axis            C                 V
        ============================== ================= =================

    .. seealso::

        The official documentation for the keyboard interface: `Carb Keyboard Interface <https://docs.omniverse.nvidia.com/dev-guide/latest/programmer_ref/input-devices/keyboard.html>`__.

    """

    def __init__(self, cfg: KeyboardCfg, device="cuda:0"):
        """Initialize the keyboard layer; needs the Kit application window.

        Args:
            cfg: Sensitivities and whether a gripper command is returned.
            device: Device of the returned tensors.
        """
        import carb
        import omni.appwindow

        self.device = device
        self.enable_gripper_command = cfg.enable_gripper_command
        self.init_pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], device=self.device)
        self.abs_pose = torch.zeros((1, 6), device=self.device)
        # key -> (start of its slot in the 6D velocity, axis, signed step)
        pos, rot = cfg.pos_sensitivity, cfg.rot_sensitivity
        self._key_step = {
            "W": (0, 0, pos), "S": (0, 0, -pos), "A": (0, 1, pos), "D": (0, 1, -pos), "Q": (0, 2, pos), "E": (0, 2, -pos),
            "Z": (3, 0, rot), "X": (3, 0, -rot), "T": (3, 1, rot), "G": (3, 1, -rot), "C": (3, 2, rot), "V": (3, 2, -rot),
        }  # fmt: skip
        self._velocity = np.zeros(6)  # position [m] and roll, pitch, yaw [rad] added per advance()
        self._close_gripper = False
        self._additional_callbacks = {}
        self._key_press = carb.input.KeyboardEventType.KEY_PRESS
        self._key_release = carb.input.KeyboardEventType.KEY_RELEASE
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        # weak reference: the subscription must not keep this object alive
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard, lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args)
        )

    def __del__(self):
        """Release the keyboard interface."""
        self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)
        self._keyboard_sub = None

    """
    Operations
    """

    def reset(self):
        self._velocity[:] = 0.0
        self._close_gripper = False
        self.abs_pose = self.init_pose.clone()

    def add_callback(self, key: str, func: Callable):
        """Call ``func`` (no arguments) when ``key`` is pressed."""
        self._additional_callbacks[key] = func

    def advance(self):
        """Provides the result from internal target command modified by keyboard event.

        Returns:
            A tuple containing the absolute pose command and gripper commands.
        """
        delta = np.concatenate([self._velocity[:3], Rotation.from_euler("XYZ", self._velocity[3:]).as_rotvec()])
        self.abs_pose += torch.tensor(delta, dtype=torch.float32, device=self.device).view(1, -1)

        if self.enable_gripper_command:
            gripper_command = torch.tensor([[1.0 if self._close_gripper else -1.0]], device=self.device)
            return self.abs_pose.clone(), gripper_command
        else:
            return self.abs_pose.clone()

    def _on_keyboard_event(self, event, *args, **kwargs):
        """Kit keyboard callback: held keys move the target, K toggles the gripper, L resets."""
        key = event.input.name
        if event.type == self._key_press:
            if key == "L":
                self.reset()
            elif key == "K":
                self._close_gripper = not self._close_gripper
            elif key in self._key_step:
                start, axis, step = self._key_step[key]
                self._velocity[start + axis] += step
            if key in self._additional_callbacks:
                self._additional_callbacks[key]()
        elif event.type == self._key_release and key in self._key_step:
            start, axis, step = self._key_step[key]
            self._velocity[start + axis] -= step
        return True


def apply_local_translation(current_position, local_translation, orientation_quaternion):
    # Assuming matrix_from_quat correctly handles batch inputs and outputs a batch of rotation matrices
    rotation_matrix = matrix_from_quat(orientation_quaternion)  # Expected shape (n, 3, 3)

    # Ensure local_translation is correctly shaped for batch matrix multiplication
    local_translation = local_translation.unsqueeze(-1)  # Shape becomes (n, 3, 1) for matmul

    local_translation[:, [1, 2]] = -local_translation[:, [2, 1]]
    # Rotate the local translation vector to align with the global frame
    global_translation = torch.matmul(rotation_matrix, local_translation).squeeze(-1)  # Back to shape (n, 3)

    # Apply the translated vector to the object's current position
    new_position = current_position + global_translation

    return new_position
