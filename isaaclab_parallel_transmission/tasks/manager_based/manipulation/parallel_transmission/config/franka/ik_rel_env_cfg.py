# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Relative IK Franka configs for the pitch/roll parallel-transmission manipulator showcase."""

from __future__ import annotations

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.openxr.openxr_device import OpenXRDevice, OpenXRDeviceCfg
from isaaclab.devices.openxr.retargeters.manipulator.gripper_retargeter import GripperRetargeterCfg
from isaaclab.devices.openxr.retargeters.manipulator.se3_rel_retargeter import Se3RelRetargeterCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

from ...parallel_transmission_env_cfg import ActionsCfg
from . import joint_pos_env_cfg


@configclass
class ParallelTransmissionFrankaShowcaseEnvCfg(joint_pos_env_cfg.ParallelTransmissionFrankaShowcaseEnvCfg):
    """Franka showcase using relative SE(3) IK commands.

    The IK action produces joint-position targets for the whole arm. The custom parallel-transmission
    actuator receives the two output joint targets in ``joint_position`` mode, converts them to linear
    lengths or virtual motor angles, applies actuator-space PD, and maps the effort back to output joints.
    """

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.robot = joint_pos_env_cfg._make_parallel_transmission_franka_cfg(
            self.actuator_type,
            base_robot_cfg=FRANKA_PANDA_HIGH_PD_CFG,
            command_mode="joint_position",
        )
        gripper_action = self.actions.gripper_action
        self.actions = ActionsCfg()
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
            scale=0.5,
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
        )
        self.actions.gripper_action = gripper_action

        self.teleop_devices = DevicesCfg(
            devices={
                "handtracking": OpenXRDeviceCfg(
                    retargeters=[
                        Se3RelRetargeterCfg(
                            bound_hand=OpenXRDevice.TrackingTarget.HAND_RIGHT,
                            zero_out_xy_rotation=True,
                            use_wrist_rotation=False,
                            use_wrist_position=True,
                            delta_pos_scale_factor=10.0,
                            delta_rot_scale_factor=10.0,
                            sim_device=self.sim.device,
                        ),
                        GripperRetargeterCfg(
                            bound_hand=OpenXRDevice.TrackingTarget.HAND_RIGHT,
                            sim_device=self.sim.device,
                        ),
                    ],
                    sim_device=self.sim.device,
                    xr_cfg=self.xr,
                ),
                "keyboard": Se3KeyboardCfg(
                    pos_sensitivity=0.05,
                    rot_sensitivity=0.05,
                    sim_device=self.sim.device,
                ),
            }
        )


@configclass
class ParallelTransmissionLinearShowcaseEnvCfg(ParallelTransmissionFrankaShowcaseEnvCfg):
    """Linear-actuator Franka showcase using relative SE(3) IK control."""

    actuator_type: str = "linear"


@configclass
class ParallelTransmissionLinearShowcaseEnvCfg_PLAY(ParallelTransmissionLinearShowcaseEnvCfg):
    """Small-scene linear Franka showcase using relative SE(3) IK control."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.clone_in_fabric = False


@configclass
class ParallelTransmissionRotaryShowcaseEnvCfg(ParallelTransmissionFrankaShowcaseEnvCfg):
    """Rotary-crank Franka showcase using relative SE(3) IK control."""

    actuator_type: str = "rotary"


@configclass
class ParallelTransmissionRotaryShowcaseEnvCfg_PLAY(ParallelTransmissionRotaryShowcaseEnvCfg):
    """Small-scene rotary Franka showcase using relative SE(3) IK control."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.clone_in_fabric = False
