# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Agib X1 wrist config for the pitch/roll parallel-transmission showcase."""

from __future__ import annotations

from isaaclab.utils import configclass

import isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.mdp as mdp
from isaaclab_parallel_transmission.robots import (
    AGIB_X1_WRIST_CFG,
    AGIB_X1_WRIST_LINEAR_LENGTH_LIMITS,
    AGIB_X1_WRIST_OUTPUT_JOINT_NAMES,
)

from ...parallel_transmission_env_cfg import ParallelTransmissionShowcaseEnvCfg


@configclass
class ParallelTransmissionAgibX1WristShowcaseEnvCfg(ParallelTransmissionShowcaseEnvCfg):
    """Agib X1 wrist specialization of the dual-linear parallel-transmission showcase."""

    actuator_type: str = "linear"

    def __post_init__(self) -> None:
        self.output_joint_names = AGIB_X1_WRIST_OUTPUT_JOINT_NAMES
        super().__post_init__()

        self.scene.robot = AGIB_X1_WRIST_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = (0.0, 0.2, 0.0)
        # self.scene.robot.init_state.rot = (0, 0, 0, 1)
        self.actions.arm_action = None
        self.actions.actuator_position = mdp.ParallelTransmissionActuatorPositionActionCfg(
            asset_name="robot",
            actuator_name="parallel_transmission",
            scale=[0.005, 0.005],
            offset=None,
            command_clip=AGIB_X1_WRIST_LINEAR_LENGTH_LIMITS,
            manual_control=True,
        )
        self.actions.gripper_action = None


@configclass
class ParallelTransmissionAgibX1WristShowcaseEnvCfg_PLAY(ParallelTransmissionAgibX1WristShowcaseEnvCfg):
    """Small-scene Agib X1 wrist showcase for interactive use."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 1.0
        self.scene.clone_in_fabric = False
