# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared task/algorithm feature conventions."""

from pathlib import Path

DEFAULT_MOTION_FILE = str(Path(__file__).resolve().parent / "data/schaeffler_bipedal_leg_run.json")

AMP_HISTORY_LENGTH = 10
AMP_JOINT_POSITION_SCALE = 9.0
AMP_JOINT_VELOCITY_SCALE = 0.05
AMP_BASE_LINEAR_VELOCITY_SCALE = 7.0
AMP_BASE_ANGULAR_VELOCITY_SCALE = 1.0
POLICY_HISTORY_LENGTH = 15

TRANSMISSION_NAMES = tuple(
    f"{side}_{mechanism}" for side in ("right", "left") for mechanism in ("hip_pitch", "knee_pitch", "ankle")
)
FOOT_BODY_NAMES = ["right_ankle_3_link", "left_ankle_3_link"]
