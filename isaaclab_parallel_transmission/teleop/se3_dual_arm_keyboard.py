# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keyboard controller for dual-arm SE(3) control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import carb

from isaaclab.devices.keyboard.se3_keyboard import Se3Keyboard, Se3KeyboardCfg


class Se3DualArmKeyboard(Se3Keyboard):
    """A keyboard controller that routes SE(3) deltas to one arm at a time.

    The emitted command is ordered as left arm delta pose, left gripper, right arm delta pose,
    right gripper by default. The active arm receives the keyboard pose delta; the inactive arm
    receives a zero pose delta while keeping its last gripper open/close command.
    Switching or resetting clears motion; keys already held must be released before
    they can command the newly selected side.
    """

    def __init__(self, cfg: Se3DualArmKeyboardCfg):
        self.switch_arm_key = cfg.switch_arm_key.upper()
        self.left_arm_first = cfg.left_arm_first
        self.reset_key = cfg.reset_key.upper()
        self._active_arm = "left"
        self._pressed_keys: set[str] = set()
        self._motion_keys: set[str] = set()
        super().__init__(cfg)
        self._close_gripper = {"left": False, "right": False}

    def __str__(self) -> str:
        msg = f"Keyboard Controller for Dual-Arm SE(3): {self.__class__.__name__}\n"
        msg += f"\tKeyboard name: {self._input.get_keyboard_name(self._keyboard)}\n"
        msg += "\t----------------------------------------------\n"
        msg += f"\tSwitch active arm: {self.switch_arm_key}\n"
        msg += f"\tActive control side: {self._active_arm}\n"
        msg += f"\tReset command: {self.reset_key}\n"
        if self.gripper_term:
            msg += "\tToggle active gripper (open/close): K\n"
        msg += "\tMove active arm along x-axis: W/S\n"
        msg += "\tMove active arm along y-axis: A/D\n"
        msg += "\tMove active arm along z-axis: Q/E\n"
        msg += "\tRotate active arm along x-axis: Z/X\n"
        msg += "\tRotate active arm along y-axis: T/G\n"
        msg += "\tRotate active arm along z-axis: C/V"
        return msg

    def reset(self):
        self._active_arm = "left"
        self._close_gripper = {"left": False, "right": False}
        self._clear_motion()
        print(f"Active control side: {self._active_arm}")

    def advance(self) -> torch.Tensor:
        rot_vec = Rotation.from_euler("XYZ", self._delta_rot).as_rotvec()
        active_command = np.concatenate([self._delta_pos, rot_vec])
        zero_command = np.zeros(6)

        left_command = active_command if self._active_arm == "left" else zero_command
        right_command = active_command if self._active_arm == "right" else zero_command

        if self.gripper_term:
            left_command = np.append(left_command, self._gripper_value("left"))
            right_command = np.append(right_command, self._gripper_value("right"))

        if self.left_arm_first:
            command = np.concatenate([left_command, right_command])
        else:
            command = np.concatenate([right_command, left_command])

        return torch.tensor(command, dtype=torch.float32, device=self._sim_device)

    def _on_keyboard_event(self, event, *args, **kwargs):
        key = event.input.name
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            # Do not accumulate key-repeat events or reactivate keys held across a switch/reset.
            if key in self._pressed_keys:
                return True
            self._pressed_keys.add(key)
            if key == self.reset_key:
                self.reset()
            elif key == self.switch_arm_key:
                self._active_arm = "right" if self._active_arm == "left" else "left"
                self._clear_motion()
                print(f"Active control side: {self._active_arm}")
            elif key == "K" and self.gripper_term:
                self._close_gripper[self._active_arm] = not self._close_gripper[self._active_arm]
            elif key in ["W", "S", "A", "D", "Q", "E"]:
                self._motion_keys.add(key)
                self._delta_pos += self._INPUT_KEY_MAPPING[key]
            elif key in ["Z", "X", "T", "G", "C", "V"]:
                self._motion_keys.add(key)
                self._delta_rot += self._INPUT_KEY_MAPPING[key]

        if event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self._pressed_keys.discard(key)
            # Cleared keys no longer contribute to the command: their release must not subtract from zero.
            if key in self._motion_keys:
                self._motion_keys.remove(key)
                if key in ["W", "S", "A", "D", "Q", "E"]:
                    self._delta_pos -= self._INPUT_KEY_MAPPING[key]
                elif key in ["Z", "X", "T", "G", "C", "V"]:
                    self._delta_rot -= self._INPUT_KEY_MAPPING[key]
                if not self._motion_keys:
                    self._clear_motion()

        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if key in self._additional_callbacks:
                self._additional_callbacks[key]()

        return True

    def _clear_motion(self):
        self._motion_keys.clear()
        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)

    def _gripper_value(self, arm: str) -> float:
        return -1.0 if self._close_gripper[arm] else 1.0


@dataclass
class Se3DualArmKeyboardCfg(Se3KeyboardCfg):
    """Configuration for dual-arm SE(3) keyboard devices."""

    switch_arm_key: str = "B"
    left_arm_first: bool = True
    reset_key: str = "L"
    """Clear keyboard state on this key, then invoke its registered callback (if any)."""

    class_type: type[Se3Keyboard] = Se3DualArmKeyboard
