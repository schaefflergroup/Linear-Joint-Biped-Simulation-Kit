# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Switching regressions without a physical keyboard or an external USD."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import carb

from isaaclab.devices.keyboard import Se3Keyboard
from isaaclab.devices.teleop_device_factory import create_teleop_device

from isaaclab_parallel_transmission.teleop import (
    Se3DualArmKeyboard,
    Se3DualArmKeyboardCfg,
)


@pytest.fixture
def make_keyboard(monkeypatch):
    def init_keyboard(self, cfg):
        self.pos_sensitivity = cfg.pos_sensitivity
        self.rot_sensitivity = cfg.rot_sensitivity
        self.gripper_term = cfg.gripper_term
        self._sim_device = cfg.sim_device
        self._input = MagicMock()
        self._keyboard = object()
        self._keyboard_sub = object()
        self._additional_callbacks = {}
        self._delta_pos = np.zeros(3)
        self._delta_rot = np.zeros(3)
        self._create_key_bindings()

    monkeypatch.setattr(Se3Keyboard, "__init__", init_keyboard)

    def create(callbacks=None, **kwargs):
        cfg = Se3DualArmKeyboardCfg(sim_device="cpu", pos_sensitivity=0.05, rot_sensitivity=0.02, **kwargs)
        return create_teleop_device("keyboard", {"keyboard": cfg}, callbacks)

    return create


def _event(keyboard, key, press=True):
    event_type = carb.input.KeyboardEventType.KEY_PRESS if press else carb.input.KeyboardEventType.KEY_RELEASE
    keyboard._on_keyboard_event(SimpleNamespace(type=event_type, input=SimpleNamespace(name=key)))


def test_config_selects_dual_arm_keyboard(make_keyboard):
    assert Se3DualArmKeyboardCfg().class_type is Se3DualArmKeyboard
    assert isinstance(make_keyboard(gripper_term=False), Se3DualArmKeyboard)


@pytest.mark.parametrize("key", ["W", "A", "Q", "Z", "T", "C"])
def test_switch_then_release_does_not_leave_reverse_motion(make_keyboard, key):
    keyboard = make_keyboard(gripper_term=False)
    _event(keyboard, key)
    assert keyboard.advance()[:6].abs().sum() > 0
    _event(keyboard, "B")
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))
    _event(keyboard, key, press=False)
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))


def test_reset_then_release_does_not_leave_reverse_motion(make_keyboard):
    keyboard = make_keyboard(gripper_term=False)
    _event(keyboard, "W")
    keyboard.reset()
    _event(keyboard, "W", press=False)
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))


def test_held_keys_require_release_before_repress_and_switch_is_edge_triggered(make_keyboard, capsys):
    keyboard = make_keyboard(gripper_term=False, left_arm_first=False)
    _event(keyboard, "W")
    _event(keyboard, "B")
    _event(keyboard, "B")  # Repeated press must not switch back.
    _event(keyboard, "W")  # An old held key must not start motion on the new side.
    assert keyboard._active_arm == "right"
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))
    _event(keyboard, "W", press=False)
    _event(keyboard, "W")
    expected = torch.zeros(12)
    expected[0] = 0.05
    torch.testing.assert_close(keyboard.advance(), expected)
    _event(keyboard, "B", press=False)
    _event(keyboard, "B")
    assert keyboard._active_arm == "left"
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))
    assert "Active control side: right" in capsys.readouterr().out


@pytest.mark.parametrize("gripper", [False, True])
@pytest.mark.parametrize("left_first", [False, True])
def test_packet_layout_and_inactive_side_are_preserved(make_keyboard, gripper, left_first):
    keyboard = make_keyboard(gripper_term=gripper, left_arm_first=left_first)
    width = 7 if gripper else 6
    left_start, right_start = (0, width) if left_first else (width, 0)
    expected = torch.zeros(2 * width)
    if gripper:
        expected[[left_start + 6, right_start + 6]] = 1.0
    _event(keyboard, "W")
    expected[left_start] = 0.05
    torch.testing.assert_close(keyboard.advance(), expected)
    _event(keyboard, "W", press=False)
    expected[left_start] = 0.0
    _event(keyboard, "K")
    if gripper:
        expected[left_start + 6] = -1.0
    _event(keyboard, "B")
    _event(keyboard, "T")
    expected[right_start + 4] = 0.02
    torch.testing.assert_close(keyboard.advance(), expected)


@pytest.mark.parametrize(
    "key, channel, value",
    [("S", 0, -0.05), ("D", 1, -0.05), ("E", 2, -0.05), ("X", 3, -0.02), ("G", 4, -0.02), ("V", 5, -0.02)],
)
def test_repeated_press_and_unmatched_release_do_not_accumulate(make_keyboard, key, channel, value):
    keyboard = make_keyboard(gripper_term=False)
    _event(keyboard, key, press=False)
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))
    _event(keyboard, key)
    _event(keyboard, key)
    expected = torch.zeros(12)
    expected[channel] = value
    torch.testing.assert_close(keyboard.advance(), expected)
    _event(keyboard, key, press=False)
    _event(keyboard, key, press=False)
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))


def test_reset_key_clears_motion_before_environment_callback(make_keyboard):
    commands_at_reset = []
    keyboard = make_keyboard(
        callbacks={"R": lambda: commands_at_reset.append(keyboard.advance().clone())},
        reset_key="R",
        gripper_term=False,
        left_arm_first=False,
    )
    _event(keyboard, "B")
    _event(keyboard, "W")
    _event(keyboard, "R")
    _event(keyboard, "R")
    assert keyboard._active_arm == "left"
    assert len(commands_at_reset) == 1
    torch.testing.assert_close(commands_at_reset[0], torch.zeros(12))
    _event(keyboard, "W")
    torch.testing.assert_close(keyboard.advance(), torch.zeros(12))
    _event(keyboard, "W", press=False)
    _event(keyboard, "W")
    assert keyboard.advance()[6] == pytest.approx(0.05)
