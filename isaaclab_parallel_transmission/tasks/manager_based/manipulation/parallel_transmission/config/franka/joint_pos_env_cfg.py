# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka configs for the pitch/roll parallel-transmission manipulator showcase."""

from __future__ import annotations

import math
from dataclasses import fields

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.stack.mdp import franka_stack_events

from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

import isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.mdp as mdp
from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuatorCfg,
)
from isaaclab_parallel_transmission.articulations import ParallelTransmissionArticulationCfg

from ...parallel_transmission_env_cfg import EventCfg as ParallelTransmissionEventCfg
from ...parallel_transmission_env_cfg import ParallelTransmissionShowcaseEnvCfg

REGULAR_JOINT_NAMES = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint7"]
# Panda articulation order for the transmission chain is joint5 -> joint6, i.e. roll -> pitch.
OUTPUT_JOINT_NAMES = ["panda_joint5", "panda_joint6"]
# The actuator model stores output coordinates as [pitch, roll].
MODEL_OUTPUT_JOINT_NAMES = ["panda_joint6", "panda_joint5"]
KINEMATIC_JOINT_ORDER = ["roll", "pitch"]
FRANKA_STACK_DEFAULT_POSE = [0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952, 0.0400, 0.0400]
FRANKA_STACK_DEFAULT_JOINT_POS = {
    "panda_joint1": FRANKA_STACK_DEFAULT_POSE[0],
    "panda_joint2": FRANKA_STACK_DEFAULT_POSE[1],
    "panda_joint3": FRANKA_STACK_DEFAULT_POSE[2],
    "panda_joint4": FRANKA_STACK_DEFAULT_POSE[3],
    "panda_joint5": FRANKA_STACK_DEFAULT_POSE[4],
    "panda_joint6": FRANKA_STACK_DEFAULT_POSE[5],
    "panda_joint7": FRANKA_STACK_DEFAULT_POSE[6],
    "panda_finger_joint.*": FRANKA_STACK_DEFAULT_POSE[7],
}
FRANKA_PARALLEL_PITCH_LIMIT = (-3.0175, 3.7525)
FRANKA_PARALLEL_ROLL_LIMIT = (-2.8973, 2.8973)
JOINT_AXES = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
JOINT_POSITIONS = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.06]]
FOOT_FRAME_POSITION = [0.0, 0.0, 0.08]
BASE_ANCHORS = [[-0.035, 0.045, 0.0], [-0.035, -0.045, 0.0]]
FOOT_ANCHORS = [[0.035, 0.045, 0.0], [0.035, -0.045, 0.0]]
FRANKA_LINEAR_COMMAND_LIMITS = [[0.02, 0.18], [0.02, 0.18]]
FRANKA_ROTARY_COMMAND_LIMITS = [[-math.pi, math.pi], [-math.pi, math.pi]]


def _default_command_mode(actuator_type: str) -> str:
    if actuator_type == "linear":
        return "linear_position"
    if actuator_type == "rotary":
        return "motor_position"
    raise ValueError(f"Unsupported actuator_type '{actuator_type}'. Expected 'linear' or 'rotary'.")


def _make_parallel_transmission_franka_cfg(
    actuator_type: str,
    *,
    base_robot_cfg: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG,
    command_mode: str | None = None,
) -> ArticulationCfg:
    """Create a Franka config whose wrist pitch/roll group uses a parallel-transmission actuator."""

    robot = ParallelTransmissionArticulationCfg(
        **{
            field.name: getattr(base_robot_cfg, field.name)
            for field in fields(base_robot_cfg)
            if field.name not in ("prim_path", "class_type")
        },
        prim_path="{ENV_REGEX_NS}/Robot",
    )
    robot.init_state.joint_pos = dict(robot.init_state.joint_pos)
    robot.init_state.joint_pos.update(FRANKA_STACK_DEFAULT_JOINT_POS)
    command_mode = command_mode if command_mode is not None else _default_command_mode(actuator_type)
    forearm_actuator = robot.actuators["panda_forearm"]

    if actuator_type == "linear":
        parallel_actuator = DualLinearPitchRollActuatorCfg(
            joint_names_expr=OUTPUT_JOINT_NAMES,
            effort_limit_sim=12.0,
            velocity_limit_sim=2.5,
            transmission_root_link="panda_link4",
            foot_link_name="panda_link6",
            output_joint_names=MODEL_OUTPUT_JOINT_NAMES,
            kinematic_joint_order=KINEMATIC_JOINT_ORDER,
            joint_axes=JOINT_AXES,
            joint_positions=JOINT_POSITIONS,
            foot_frame_position=FOOT_FRAME_POSITION,
            pitch_limit=FRANKA_PARALLEL_PITCH_LIMIT,
            roll_limit=FRANKA_PARALLEL_ROLL_LIMIT,
            jacobian_det_min=1.0e-5,
            jacobian_cond_max=1.0e4,
            command_mode=command_mode,
            base_anchors=BASE_ANCHORS,
            foot_anchors=FOOT_ANCHORS,
            length_limit=FRANKA_LINEAR_COMMAND_LIMITS,
            linear_velocity_limit=[0.5, 0.5],
            force_limit=[600.0, 600.0],
            linear_stiffness=[800.0, 800.0],
            linear_damping=[30.0, 30.0],
            output_torque_limit=[12.0, 12.0],
        )
    elif actuator_type == "rotary":
        parallel_actuator = DualRotaryCrankPitchRollActuatorCfg(
            joint_names_expr=OUTPUT_JOINT_NAMES,
            effort_limit_sim=12.0,
            velocity_limit_sim=2.5,
            transmission_root_link="panda_link4",
            foot_link_name="panda_link6",
            output_joint_names=MODEL_OUTPUT_JOINT_NAMES,
            kinematic_joint_order=KINEMATIC_JOINT_ORDER,
            joint_axes=JOINT_AXES,
            joint_positions=JOINT_POSITIONS,
            foot_frame_position=FOOT_FRAME_POSITION,
            pitch_limit=FRANKA_PARALLEL_PITCH_LIMIT,
            roll_limit=FRANKA_PARALLEL_ROLL_LIMIT,
            jacobian_det_min=1.0e-5,
            jacobian_cond_max=1.0e4,
            command_mode=command_mode,
            virtual_motor_names=["motor_5", "motor_6"],
            foot_anchors=FOOT_ANCHORS,
            motor_centers=BASE_ANCHORS,
            crank_y_axes=[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            crank_z_axes=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
            crank_radius=[0.03, 0.03],
            rod_length=[0.10, 0.10],
            motor_position_limit=FRANKA_ROTARY_COMMAND_LIMITS,
            motor_velocity_limit=[4.0, 4.0],
            motor_torque_limit=[25.0, 25.0],
            motor_stiffness=[45.0, 45.0],
            motor_damping=[2.0, 2.0],
            output_torque_limit=[12.0, 12.0],
            constraint_phi_min=1.0e-4,
        )
    else:
        raise ValueError(f"Unsupported actuator_type '{actuator_type}'. Expected 'linear' or 'rotary'.")

    robot.actuators = {
        "panda_shoulder": robot.actuators["panda_shoulder"],
        "parallel_transmission": parallel_actuator,
        "panda_wrist": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint7"],
            effort_limit_sim=12.0,
            stiffness=forearm_actuator.stiffness,
            damping=forearm_actuator.damping,
        ),
        "panda_hand": robot.actuators["panda_hand"],
    }
    return robot


def _make_actuator_position_action_cfg(actuator_type: str) -> mdp.ParallelTransmissionActuatorPositionActionCfg:
    """Create the two-DOF actuator-space command term for the showcase joints."""

    if actuator_type == "linear":
        return mdp.ParallelTransmissionActuatorPositionActionCfg(
            asset_name="robot",
            actuator_name="parallel_transmission",
            scale=[0.03, 0.03],
            offset=None,
            command_clip=FRANKA_LINEAR_COMMAND_LIMITS,
            manual_control=True,
        )
    if actuator_type == "rotary":
        return mdp.ParallelTransmissionActuatorPositionActionCfg(
            asset_name="robot",
            actuator_name="parallel_transmission",
            scale=[0.25, 0.25],
            offset=None,
            command_clip=FRANKA_ROTARY_COMMAND_LIMITS,
            manual_control=True,
        )
    raise ValueError(f"Unsupported actuator_type '{actuator_type}'. Expected 'linear' or 'rotary'.")


@configclass
class FrankaEventCfg(ParallelTransmissionEventCfg):
    """Reset events shared by the Franka parallel-transmission showcase configs."""

    init_franka_arm_pose = EventTerm(
        func=franka_stack_events.set_default_joint_pose,
        mode="reset",
        params={
            "default_pose": FRANKA_STACK_DEFAULT_POSE,
        },
    )

    randomize_franka_joint_state = EventTerm(
        func=franka_stack_events.randomize_joint_by_gaussian_offset,
        mode="reset",
        params={
            "mean": 0.0,
            "std": 0.02,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class ParallelTransmissionFrankaShowcaseEnvCfg(ParallelTransmissionShowcaseEnvCfg):
    """Franka specialization of the parallel-transmission manipulator showcase."""

    def __post_init__(self) -> None:
        self.output_joint_names = OUTPUT_JOINT_NAMES
        self.events = FrankaEventCfg()
        super().__post_init__()

        self.scene.robot = _make_parallel_transmission_franka_cfg(self.actuator_type)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=REGULAR_JOINT_NAMES,
            scale=0.5,
            use_default_offset=True,
            preserve_order=True,
        )
        self.actions.actuator_position = _make_actuator_position_action_cfg(self.actuator_type)
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04},
            close_command_expr={"panda_finger_.*": 0.0},
        )
        self.gripper_joint_names = ["panda_finger_.*"]
        self.gripper_open_val = 0.04
        self.gripper_threshold = 0.005


@configclass
class ParallelTransmissionLinearShowcaseEnvCfg(ParallelTransmissionFrankaShowcaseEnvCfg):
    """Linear-actuator version of the Franka showcase."""

    actuator_type: str = "linear"


@configclass
class ParallelTransmissionLinearShowcaseEnvCfg_PLAY(ParallelTransmissionLinearShowcaseEnvCfg):
    """Small-scene linear Franka showcase for interactive use."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # Keep the interactive variant on the USD clone path for easier scene inspection and debugging.
        self.scene.clone_in_fabric = False


@configclass
class ParallelTransmissionRotaryShowcaseEnvCfg(ParallelTransmissionFrankaShowcaseEnvCfg):
    """Rotary-crank version of the Franka showcase."""

    actuator_type: str = "rotary"


@configclass
class ParallelTransmissionRotaryShowcaseEnvCfg_PLAY(ParallelTransmissionRotaryShowcaseEnvCfg):
    """Small-scene rotary Franka showcase for interactive use."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # Keep the interactive variant on the USD clone path for easier scene inspection and debugging.
        self.scene.clone_in_fabric = False
