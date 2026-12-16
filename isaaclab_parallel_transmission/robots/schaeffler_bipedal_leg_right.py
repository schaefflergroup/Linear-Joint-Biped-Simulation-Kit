# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-base Schaeffler right-leg transmission asset.

The hip and knee Type 1B and ankle Type 2 calibrations are resolved from the
authored USD zero pose. All geometry and display calibration are self-contained.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
)
from isaaclab_parallel_transmission.articulations import ParallelTransmissionArticulationCfg
from isaaclab_parallel_transmission.assets import ROBOT_ASSET_DIR

__all__ = [
    "SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES",
    "SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES",
    "SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG",
]

SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES = [
    "right_hip_pitch_revol_jnt",
    "right_knee_pitch_revol_jnt",
    "right_ankle_pitch_revol_jnt",
    "right_ankle_roll_revol_jnt",
]
"""Physical output order: hip pitch, knee pitch, ankle pitch, ankle roll."""

SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES = [
    "right_hip_pitch_be2_pres_jnt",
    "right_hip_pitch_be1_revol_jnt",
    "right_hip_pitch_rod_cd_revol_jnt",
    "right_hip_pitch_rod_daab_revol_jnt",
    "right_knee_eb2_pres_jnt",
    "right_knee_eb1_revol_jnt",
    "right_knee_ba_revol_jnt",
    "right_knee_cd_revol_jnt",
    "right_ankle_l_pres_jnt",
    "right_ankle_l_revol_jnt_yaw",
    "right_ankle_l_revol_jnt_pitch",
    "right_ankle_l_revol_jnt_roll",
    "right_ankle_r_pres_jnt",
    "right_ankle_r_revol_jnt_yaw",
    "right_ankle_r_revol_jnt_pitch",
    "right_ankle_r_revol_jnt_roll",
]
"""Display DOFs in the supplied USD; none are effective output joints."""

_USD_ROOT = "/schaeffler_bipedal_left"
_HIP_A = [0.01414152979850769, 7.450580596923828e-09, -0.32393579185009]
_HIP_B = [-0.07545864023268223, 0.0, -0.02716676890850067]
_HIP_C = [-0.07901948131620884, 0.0, 0.017090201377868652]
_HIP_P = [0.0, 0.0, 0.0]
_HIP_DISPLAY_LIMITS = [[-1.5699999084709084, 1.5699999084709084]]

# Re-resolved with the helper on 2026-10-22. Relative to the CD root, P is the
# CD-side pivot and C is on the AD output. A is the HIP be1 mount, not knee eb1.
# These numeric values are self-contained: no runtime dependency on tmp/helper.
SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG = LinearFourBarRevoluteActuatorCfg(
    joint_names_expr=[SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES[0]],
    transmission_root_link="right_hip_pitch_rod_cd_link",
    output_link_name="right_hip_pitch_rod_ad_link",
    output_joint_name="right_hip_pitch_revol_jnt",
    output_joint_prim_path=f"{_USD_ROOT}/joints/right_hip_pitch_revol_jnt",
    joint_axis=[0.0, -1.0, 0.0],
    output_pivot=[0.021880529820919037, 0.0, 0.017090201377868652],
    actuator_mount=_HIP_A,
    driven_pin_home=_HIP_B,
    output_pin_home=_HIP_C,
    input_pivot=_HIP_P,
    actuator_mount_xform=f"{_USD_ROOT}/right_hip_pitch_be1_link",
    output_pivot_xform=f"{_USD_ROOT}/closure_001_pitch_frame",
    driven_pin_home_xform=f"{_USD_ROOT}/right_hip_pitch_rod_bc_link",
    output_pin_home_xform=f"{_USD_ROOT}/right_hip_pitch_rod_ab_link",
    input_pivot_xform=f"{_USD_ROOT}/reverse_right_hip_pitch_rod_cd_joint_frame",
    command_mode="output_joint_position",
    joint_sign=1.0,
    joint_position_offset=0.0,
    output_joint_limit=(-1.0, 0.6000000070036828),
    # Gains, effort limits, and numerical thresholds retained from the supplied export.
    output_torque_limit=200.0,
    force_limit=2000.0,
    output_joint_stiffness=200.0,
    output_joint_damping=20.0,
    inverse_damping=0.0001,
    constraint_denominator_min=1.0e-6,
    display_joint_targets=[
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_hip_pitch_be2_pres_jnt"],
            joint_type="prismatic",
            source="linear_length",
            actuator_index=0,
            position_offset=-0.31000007007632074,
            joint_prim_path=f"{_USD_ROOT}/joints/right_hip_pitch_be2_pres_jnt",
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_hip_pitch_be1_revol_jnt"],
            joint_type="revolute",
            source="linear_rod_pose",
            actuator_index=0,
            joint_prim_path=f"{_USD_ROOT}/joints/right_hip_pitch_be1_revol_jnt",
            joint_axes=[[0.0, 1.0, 0.0]],
            reference_line_start=_HIP_A,
            reference_line_end=_HIP_B,
            joint_position_limits=_HIP_DISPLAY_LIMITS,
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_hip_pitch_rod_cd_revol_jnt"],
            joint_type="revolute",
            source="input_rocker_pose",
            actuator_index=0,
            joint_prim_path=f"{_USD_ROOT}/joints/right_hip_pitch_rod_cd_revol_jnt",
            joint_axes=[[0.0, -1.0, 0.0]],
            reference_line_start=_HIP_P,
            reference_line_end=_HIP_B,
            joint_position_limits=_HIP_DISPLAY_LIMITS,
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_hip_pitch_rod_daab_revol_jnt"],
            joint_type="revolute",
            source="coupler_rod_pose",
            actuator_index=0,
            joint_prim_path=f"{_USD_ROOT}/joints/right_hip_pitch_rod_daab_revol_jnt",
            joint_axes=[[0.0, 0.9999999999999989, 5.0065161684373776e-08]],
            reference_line_start=_HIP_C,
            reference_line_end=[-0.07545864023268223, 2.215732373047606e-09, -0.027166768908500623],
            joint_position_limits=_HIP_DISPLAY_LIMITS,
        ),
    ],
)
"""Hip Type 1B model, including prismatic and A/P/C display calibration."""

_KNEE_A = [0.021880529820919037, 0.0, -0.06480978429317474]
_KNEE_B = [0.11491414718329906, 1.4901161193847656e-08, -0.3589349836111069]
_KNEE_C = [0.06688052974641323, 2.0191073417663574e-06, -0.42290978133678436]
_KNEE_P = [0.005853465758264065, 1.4901161193847656e-08, -0.35754601657390594]
_KNEE_DISPLAY_LIMITS = [[-1.5699999084709084, 1.5699999084709084]]

# Re-resolved with the helper on 2026-10-23: the export's P/C markers were swapped.
# P is the BA pivot on the hip CD root; C is the reversed CD pivot on the knee output.
# The output joint connects to closure_003_pitch_frame, fixed to right_knee_cd_link.
SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG = LinearFourBarRevoluteActuatorCfg(
    joint_names_expr=[SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES[1]],
    transmission_root_link="right_hip_pitch_rod_cd_link",
    output_link_name="right_knee_cd_link",
    output_joint_name="right_knee_pitch_revol_jnt",
    output_joint_prim_path=f"{_USD_ROOT}/joints/right_knee_pitch_revol_jnt",
    joint_axis=[0.0, 1.0, 0.0],
    output_pivot=[0.021880529820919037, 1.4901161193847656e-08, -0.42290978133678436],
    actuator_mount=_KNEE_A,
    driven_pin_home=_KNEE_B,
    output_pin_home=_KNEE_C,
    input_pivot=_KNEE_P,
    actuator_mount_xform=f"{_USD_ROOT}/right_knee_eb1_link",
    output_pivot_xform=f"{_USD_ROOT}/closure_003_pitch_frame",
    driven_pin_home_xform=f"{_USD_ROOT}/right_knee_bc_link",
    output_pin_home_xform=f"{_USD_ROOT}/reverse_right_knee_cd_joint_frame",
    input_pivot_xform=f"{_USD_ROOT}/right_knee_ba_link",
    command_mode="output_joint_position",
    joint_sign=1.0,
    joint_position_offset=0.0,
    # Exact authored USD limits; rounding the upper endpoint to 2.45 exceeds the C display limit.
    output_joint_limit=(-0.3490658171093523, 2.4434606864759525),
    # Gains, effort limits, and numerical thresholds retained from the supplied export.
    output_torque_limit=200.0,
    force_limit=2000.0,
    output_joint_stiffness=200.0,
    output_joint_damping=20.0,
    inverse_damping=0.0001,
    constraint_denominator_min=1.0e-6,
    display_joint_targets=[
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_knee_eb2_pres_jnt"],
            joint_type="prismatic",
            source="linear_length",
            actuator_index=0,
            # The USD +Z joint axis points from B toward A: q_display = L_zero - L.
            position_scale=-1.0,
            position_offset=0.30848806594962996,
            joint_prim_path=f"{_USD_ROOT}/joints/right_knee_eb2_pres_jnt",
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_knee_eb1_revol_jnt"],
            joint_type="revolute",
            source="linear_rod_pose",
            actuator_index=0,
            joint_prim_path=f"{_USD_ROOT}/joints/right_knee_eb1_revol_jnt",
            joint_axes=[[0.0, 1.0, 0.0]],
            reference_line_start=_KNEE_A,
            reference_line_end=_KNEE_B,
            joint_position_limits=_KNEE_DISPLAY_LIMITS,
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_knee_ba_revol_jnt"],
            joint_type="revolute",
            source="input_rocker_pose",
            actuator_index=0,
            joint_prim_path=f"{_USD_ROOT}/joints/right_knee_ba_revol_jnt",
            joint_axes=[[0.0, 1.0, 0.0]],
            reference_line_start=_KNEE_P,
            reference_line_end=_KNEE_B,
            joint_position_limits=_KNEE_DISPLAY_LIMITS,
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_knee_cd_revol_jnt"],
            joint_type="revolute",
            source="coupler_rod_pose",
            actuator_index=0,
            joint_prim_path=f"{_USD_ROOT}/joints/right_knee_cd_revol_jnt",
            joint_axes=[[0.0, -1.0, 0.0]],
            reference_line_start=_KNEE_C,
            reference_line_end=_KNEE_B,
            joint_position_limits=_KNEE_DISPLAY_LIMITS,
        ),
    ],
)
"""Knee Type 1B model, including prismatic and A/P/C display calibration."""

_ANKLE_BASE_ANCHORS = [
    [-0.03300070762634277, 0.03249800205230713, -0.08052527904510498],
    [-0.033000703901052475, -0.03250198811292648, -0.08052533864974976],
]
_ANKLE_DISPLAY_LIMITS = [
    [-0.7853981633974483, 0.7853981633974483],
    [-0.7853981633974483, 0.7853981633974483],
]

# Numeric calibration from tmp/ankle_pitchroll_cfg.py (Type 2, not rotary-crank Type 3).
# Keep the source export independent: no runtime import from tmp or the helper.
SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG = DualLinearPitchRollActuatorCfg(
    joint_names_expr=SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES[2:],
    transmission_root_link="right_knee_cd_link",
    foot_link_name="right_ankle_3_link",
    output_joint_names=SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES[2:],
    output_joint_prim_paths=[
        f"{_USD_ROOT}/joints/right_ankle_pitch_revol_jnt",
        f"{_USD_ROOT}/joints/right_ankle_roll_revol_jnt",
    ],
    kinematic_joint_order=["pitch", "roll"],
    joint_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    joint_positions=[
        [-0.045000702142715454, -2.0006100385216996e-06, -0.3869999945163727],
        [-0.0884707011282444, -1.989305019378662e-06, -0.4049999639391899],
    ],
    foot_frame_position=[-0.0884707011282444, -1.989305019378662e-06, -0.4049999713897705],
    foot_frame_orientation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    base_anchors=_ANKLE_BASE_ANCHORS,
    foot_anchors=[
        [-1.2367963790893555e-06, 0.03250294178724289, 0.0296480655670166],
        [-3.725290298461914e-07, -0.03249803185462952, 0.02964794635772705],
    ],
    base_anchor_5_xform=f"{_USD_ROOT}/right_ankle_4_link",
    base_anchor_6_xform=f"{_USD_ROOT}/right_ankle_1_link",
    foot_anchor_5_xform=f"{_USD_ROOT}/right_ankle_5_link",
    foot_anchor_6_xform=f"{_USD_ROOT}/right_ankle_2_link",
    command_mode="output_joint_position",
    joint_sign=[1.0, 1.0],
    joint_position_offset=[0.0, 0.0],
    # Preserve the exact authored USD bounds instead of the export's rounded +/-1.57.
    pitch_limit=(-1.5699999084709084, 1.5699999084709084),
    roll_limit=(-1.5699999084709084, 1.5699999084709084),
    # Initial showcase tuning for the low-inertia ankle; these are not measured hardware ratings.
    output_joint_stiffness=[20.0, 20.0],
    output_joint_damping=[1.0, 1.0],
    output_torque_limit=[200.0, 200.0],
    force_limit=[2000.0, 2000.0],
    # Matrix-Jacobian diagnostic thresholds used by the wrist showcase.
    jacobian_det_min=1.0e-5,
    jacobian_cond_max=1.0e4,
    display_joint_targets=[
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_ankle_l_pres_jnt"],
            joint_type="prismatic",
            source="linear_length",
            actuator_index=0,
            # Positive USD joint motion retracts this branch: q_display = L_zero - L.
            position_scale=-1.0,
            position_offset=0.3,
            joint_prim_path=f"{_USD_ROOT}/joints/right_ankle_l_pres_jnt",
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_ankle_l_revol_jnt_pitch", "right_ankle_l_revol_jnt_roll"],
            joint_type="revolute_pair",
            source="linear_rod_pose",
            actuator_index=0,
            joint_prim_paths=[
                f"{_USD_ROOT}/joints/right_ankle_l_revol_jnt_pitch",
                f"{_USD_ROOT}/joints/right_ankle_l_revol_jnt_roll",
            ],
            joint_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            reference_line_start=_ANKLE_BASE_ANCHORS[0],
            reference_line_end=[-0.08847193792462349, 0.03250095248222351, -0.3753519058227539],
            joint_position_limits=_ANKLE_DISPLAY_LIMITS,
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_ankle_r_pres_jnt"],
            joint_type="prismatic",
            source="linear_length",
            actuator_index=1,
            position_scale=-1.0,
            position_offset=0.3,
            joint_prim_path=f"{_USD_ROOT}/joints/right_ankle_r_pres_jnt",
        ),
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["right_ankle_r_revol_jnt_pitch", "right_ankle_r_revol_jnt_roll"],
            joint_type="revolute_pair",
            source="linear_rod_pose",
            actuator_index=1,
            joint_prim_paths=[
                f"{_USD_ROOT}/joints/right_ankle_r_revol_jnt_pitch",
                f"{_USD_ROOT}/joints/right_ankle_r_revol_jnt_roll",
            ],
            joint_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            reference_line_start=_ANKLE_BASE_ANCHORS[1],
            reference_line_end=[-0.08847107365727425, -0.032500021159648895, -0.37535202503204346],
            joint_position_limits=_ANKLE_DISPLAY_LIMITS,
        ),
    ],
)
"""Ankle Type 2 model with two length and two revolute-pair rod displays."""

SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG = ParallelTransmissionArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ROBOT_ASSET_DIR}/Schaeffler/bipedal/sfl01_closed_chain_model/robot/robot.usd",
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    # Keep the authored world-fixed root joint and joint-zero pose.
    init_state=ParallelTransmissionArticulationCfg.InitialStateCfg(joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
    actuators={
        "hip_pitch": SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG,
        "knee_pitch": SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG,
        "ankle": SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG,
        # Display-only implicit drives; effective output PD remains in the models above.
        # Prismatic gains use N/m and N*s/m; rotary gains use N*m/rad and N*m*s/rad.
        "display_joints": ImplicitActuatorCfg(
            joint_names_expr=SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES,
            effort_limit_sim={".*_pres_jnt": 2000.0, ".*_revol_jnt.*": 200.0},
            velocity_limit_sim=10.0,
            stiffness={".*_pres_jnt": 20000.0, ".*_revol_jnt.*": 5000.0},
            damping={".*_pres_jnt": 200.0, ".*_revol_jnt.*": 50.0},
        ),
    },
)
"""Fixed-base right-leg asset with calibrated hip, knee, and ankle transmissions."""
