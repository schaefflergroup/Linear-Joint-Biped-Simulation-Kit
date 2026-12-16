# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SE(3) keyboard output-joint position config for the Agib X1 wrist."""

from __future__ import annotations

from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.utils import configclass

import isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.mdp as mdp
from isaaclab_parallel_transmission.robots import (
    AGIB_X1_WRIST_OUTPUT_JOINT_POSITION_CFG,
    AGIB_X1_WRIST_OUTPUT_JOINT_POSITION_LIMITS,
)

from . import joint_pos_env_cfg


@configclass
class ParallelTransmissionAgibX1WristOutJointPosEnvCfg(joint_pos_env_cfg.ParallelTransmissionAgibX1WristShowcaseEnvCfg):
    """Agib X1 wrist showcase controlled by keyboard pitch/roll output joint targets."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.robot = AGIB_X1_WRIST_OUTPUT_JOINT_POSITION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = (0.0, 0.2, 0.0)
        # self.scene.robot.init_state.rot = (0, 0, 0, 1)
        self.actions.arm_action = mdp.ParallelTransmissionSe3WristOutputJointPositionActionCfg(
            asset_name="robot",
            actuator_name="parallel_transmission",
            scale=[1.0, 1.0],
            command_clip=AGIB_X1_WRIST_OUTPUT_JOINT_POSITION_LIMITS,
            input_action_dim=6,
            input_action_indices=(4, 3),
        )
        self.actions.actuator_position = None
        self.actions.gripper_action = None

        self.teleop_devices = DevicesCfg(
            devices={
                "keyboard": Se3KeyboardCfg(
                    gripper_term=False,
                    pos_sensitivity=0.05,
                    rot_sensitivity=0.02,
                    sim_device=self.sim.device,
                ),
            }
        )


@configclass
class ParallelTransmissionAgibX1WristOutJointPosEnvCfg_PLAY(ParallelTransmissionAgibX1WristOutJointPosEnvCfg):
    """Small-scene Agib X1 wrist output-joint position showcase for interactive use."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 1.0
        self.scene.clone_in_fabric = False
