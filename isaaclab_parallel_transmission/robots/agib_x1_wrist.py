# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Agib X1 wrist dual-linear parallel-transmission asset."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
)
from isaaclab_parallel_transmission.articulations import ParallelTransmissionArticulationCfg
from isaaclab_parallel_transmission.assets import ROBOT_ASSET_DIR

AGIB_X1_WRIST_OUTPUT_JOINT_NAMES = ["wrist_pitch", "wrist_roll"]
"""Output joint names in model order ``[pitch, roll]``."""

AGIB_X1_WRIST_DISPLAY_JOINT_NAMES = ["len_r", "pitch_r", "roll_r", "len_l", "pitch_l", "roll_l"]
"""Visual-only display joints driven from the parallel-transmission display buffer."""

AGIB_X1_WRIST_LINEAR_LENGTH_LIMITS = [[0.095, 0.145], [0.095, 0.145]]
"""Linear actuator command limits for actuator 5 and actuator 6."""

AGIB_X1_WRIST_NEUTRAL_LINEAR_LENGTHS = [0.11036412249084149, 0.11036359695648497]
"""Linear actuator lengths at the authored zero wrist pose."""

AGIB_X1_WRIST_DISPLAY_PRISMATIC_LIMITS = [[-0.05, 0.01], [-0.05, 0.01]]
"""Collision-free visual prismatic travel for the linear display joints."""

AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_SCALES = [-1.0, -1.0]
"""Signs mapping absolute actuator length into visual prismatic joint coordinates."""

AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_OFFSETS = [
    AGIB_X1_WRIST_NEUTRAL_LINEAR_LENGTHS[0],
    AGIB_X1_WRIST_NEUTRAL_LINEAR_LENGTHS[1],
]
"""Offsets mapping absolute actuator length into visual prismatic joint coordinates."""

AGIB_X1_WRIST_DISPLAY_PITCH_LIMIT = (math.radians(-10.0), math.radians(10.0))
"""Authored pitch display-joint limit."""

AGIB_X1_WRIST_DISPLAY_ROLL_LIMIT = (math.radians(-25.0), math.radians(25.0))
"""Authored roll display-joint limit."""

AGIB_X1_WRIST_DISPLAY_REVOLUTE_PAIR_LIMITS = [
    list(AGIB_X1_WRIST_DISPLAY_PITCH_LIMIT),
    list(AGIB_X1_WRIST_DISPLAY_ROLL_LIMIT),
]
"""Display-joint limits in each 2R target's ``[pitch, roll]`` order."""

AGIB_X1_WRIST_NEUTRAL_DISPLAY_LENGTHS = [
    AGIB_X1_WRIST_NEUTRAL_LINEAR_LENGTHS[0] * AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_SCALES[0]
    + AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_OFFSETS[0],
    AGIB_X1_WRIST_NEUTRAL_LINEAR_LENGTHS[1] * AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_SCALES[1]
    + AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_OFFSETS[1],
]
"""Visual prismatic joint coordinates at the authored zero wrist pose."""

AGIB_X1_WRIST_PITCH_LIMIT = (math.radians(-90.0), math.radians(60.0))
"""Pitch output joint limits for the Agib X1 wrist."""

AGIB_X1_WRIST_ROLL_LIMIT = (math.radians(-80.0), math.radians(80.0))
"""Roll output joint limits for the Agib X1 wrist."""

AGIB_X1_WRIST_OUTPUT_JOINT_POSITION_LIMITS = [
    list(AGIB_X1_WRIST_PITCH_LIMIT),
    list(AGIB_X1_WRIST_ROLL_LIMIT),
]
"""Output joint command limits in model order ``[pitch, roll]``."""

AGIB_X1_WRIST_OUTPUT_JOINT_STIFFNESS = [20.0, 20.0]
"""Output joint-space PD stiffness for keyboard/output-joint control."""

AGIB_X1_WRIST_OUTPUT_JOINT_DAMPING = [1.0, 1.0]
"""Output joint-space PD damping for keyboard/output-joint control."""


AGIB_X1_WRIST_CFG = ParallelTransmissionArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ROBOT_ASSET_DIR}/Schaeffler/prismatic_demo/left_arm.usd",
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ParallelTransmissionArticulationCfg.InitialStateCfg(
        joint_pos={
            "wrist_pitch": 0.0,
            "wrist_roll": 0.0,
            "len_r": AGIB_X1_WRIST_NEUTRAL_DISPLAY_LENGTHS[0],
            "len_l": AGIB_X1_WRIST_NEUTRAL_DISPLAY_LENGTHS[1],
            "pitch_r": 0.0,
            "roll_r": 0.0,
            "pitch_l": 0.0,
            "roll_l": 0.0,
        },
    ),
    actuators={
        "parallel_transmission": DualLinearPitchRollActuatorCfg(
            joint_names_expr=AGIB_X1_WRIST_OUTPUT_JOINT_NAMES,
            effort_limit_sim=50.0,
            velocity_limit_sim=10.0,
            transmission_root_link="base",
            foot_link_name="comp_pitch",
            output_joint_names=AGIB_X1_WRIST_OUTPUT_JOINT_NAMES,
            kinematic_joint_order=["roll", "pitch"],
            joint_axes=[
                [-1.1102230626264727e-16, -4.930380657631324e-32, 1.0],
                [-2.9802322979612464e-08, -0.9999999999999991, 2.9802322140287388e-08],
            ],
            joint_positions=[
                [0.11949999630451202, 4.5723518304896515e-09, 1.5207795023286508e-09],
                [0.11949999281140888, -9.999712347050219e-05, 1.5207795578150571e-09],
            ],
            foot_frame_position=[0.11949999999989996, -9.999999999996123e-05, 5.551115123125783e-17],
            foot_frame_orientation=[
                [0.7907964137731519, -0.6120792693463175, 4.440892098500626e-16],
                [-9.622572181721873e-17, -4.87093054089587e-16, -1.0],
                [0.6120792693463176, 0.7907964137731519, -2.2204460492503106e-16],
            ],
            pitch_limit=AGIB_X1_WRIST_PITCH_LIMIT,
            roll_limit=AGIB_X1_WRIST_ROLL_LIMIT,
            jacobian_det_min=1.0e-5,
            jacobian_cond_max=1.0e4,
            command_mode="linear_position",
            base_anchors=[
                [0.0, -0.01971, 0.015],
                [0.0, 0.01971, 0.015],
            ],
            foot_anchors=[
                [0.0, 0.015, 0.02],
                [0.0, 0.015, -0.02],
            ],
            base_anchor_5_xform="/Root/left_arm/Marker/A5",
            base_anchor_6_xform="/Root/left_arm/Marker/A6",
            foot_anchor_5_xform="/Root/left_arm/Marker/B5",
            foot_anchor_6_xform="/Root/left_arm/Marker/B6",
            length_limit=AGIB_X1_WRIST_LINEAR_LENGTH_LIMITS,
            linear_velocity_limit=[0.5, 0.5],
            force_limit=[25.0, 25.0],
            linear_stiffness=[100.0, 100.0],
            linear_damping=[2.0, 2.0],
            output_torque_limit=[2.0, 2.0],
            display_joint_targets=[
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=["len_r"],
                    joint_type="prismatic",
                    source="linear_length",
                    actuator_index=0,
                    position_scale=AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_SCALES[0],
                    position_offset=AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_OFFSETS[0],
                ),
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=["pitch_r", "roll_r"],
                    joint_type="revolute_pair",
                    source="linear_rod_pose",
                    actuator_index=0,
                    joint_axes=[
                        [2.43636137899424e-12, 0.9999999999999998, 2.245225193888552e-08],
                        [-0.9936486804816117, -1.2601862501695265e-16, 0.11252688468606996],
                    ],
                    reference_line_start=[
                        0.0,
                        -0.01971,
                        0.015,
                    ],
                    reference_line_end=[
                        0.11031881095970521,
                        -0.02,
                        0.011861946206597328,
                    ],
                    joint_position_limits=AGIB_X1_WRIST_DISPLAY_REVOLUTE_PAIR_LIMITS,
                ),
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=["len_l"],
                    joint_type="prismatic",
                    source="linear_length",
                    actuator_index=1,
                    position_scale=AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_SCALES[1],
                    position_offset=AGIB_X1_WRIST_DISPLAY_LINEAR_LENGTH_OFFSETS[1],
                ),
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=["pitch_l", "roll_l"],
                    joint_type="revolute_pair",
                    source="linear_rod_pose",
                    actuator_index=1,
                    joint_axes=[
                        [-4.930380657631324e-32, 1.0, 2.220446049250313e-16],
                        [-0.9936486811677262, -3.0000825850298893e-08, -0.11252687862745349],
                    ],
                    reference_line_start=[
                        0.0,
                        0.01971,
                        0.015,
                    ],
                    reference_line_end=[
                        0.1103188109597052,
                        0.02,
                        0.011861946206597338,
                    ],
                    joint_position_limits=AGIB_X1_WRIST_DISPLAY_REVOLUTE_PAIR_LIMITS,
                ),
            ],
        ),
        "display_joints": ImplicitActuatorCfg(
            joint_names_expr=AGIB_X1_WRIST_DISPLAY_JOINT_NAMES,
            effort_limit_sim=20.0,
            velocity_limit_sim=10.0,
            stiffness=500.0,
            damping=20.0,
        ),
    },
)
"""Configuration of the Agib X1 wrist dual-linear parallel-transmission asset."""


def _make_output_joint_position_cfg() -> ParallelTransmissionArticulationCfg:
    """Create an Agib X1 wrist config for output-joint position commands."""

    cfg = AGIB_X1_WRIST_CFG.replace()
    cfg.actuators = dict(cfg.actuators)
    cfg.actuators["parallel_transmission"] = cfg.actuators["parallel_transmission"].replace(
        command_mode="output_joint_position",
        output_joint_stiffness=AGIB_X1_WRIST_OUTPUT_JOINT_STIFFNESS,
        output_joint_damping=AGIB_X1_WRIST_OUTPUT_JOINT_DAMPING,
    )
    return cfg


AGIB_X1_WRIST_OUTPUT_JOINT_POSITION_CFG = _make_output_joint_position_cfg()
"""Agib X1 wrist config whose parallel transmission accepts output joint position targets."""
