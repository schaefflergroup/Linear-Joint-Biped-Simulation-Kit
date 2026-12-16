# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-base Schaeffler biped with two Type 1B and one Type 2 transmission per leg.

Geometry and display calibration were resolved independently for each side from
the repaired whole-body USD zero pose on 2026-10-26. No helper or tmp import is
required at runtime. The single-leg asset is kept separate.

As in the single-leg showcase, the full profile requires display synchronization
for all six transmission groups; the fast profile omits it. The explicit output
PD tuning uses a 1/960 s physics step; neither profile is a floating-base locomotion setup.
"""

from dataclasses import fields

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
)
from isaaclab_parallel_transmission.articulations import ParallelTransmissionArticulationCfg
from isaaclab_parallel_transmission.assets import ROBOT_ASSET_DIR

__all__ = [
    "SCHAEFFLER_BIPEDAL_LEG_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_FAST_CFG",
    "SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES",
    "SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES",
]

_USD_ROOT = "/schaeffler_bipedal_wholebody"
_SIDES = ("right", "left")

SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES = [
    f"{side}_{joint}_revol_jnt"
    for side in _SIDES
    for joint in ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
]
"""Twelve physical outputs, right then left, in the per-leg order given above."""


def _make_four_bar_cfg(
    side: str,
    mechanism: str,
    *,
    geometry: dict[str, list[float]],
    slider_offset: float,
    coupler_axis: list[float],
    coupler_line_end: list[float],
) -> LinearFourBarRevoluteActuatorCfg:
    """Apply the common Type 1B tuning to one side's measured marker geometry."""
    root_link = f"{side}_hip_pitch_rod_cd_link"
    if mechanism == "hip":
        output_joint = f"{side}_hip_pitch_revol_jnt"
        output_link = f"{side}_hip_pitch_rod_ad_link"
        closure = {"right": "001", "left": "008"}[side]
        a, b, c = (
            f"{side}_hip_pitch_be1_link",
            f"{side}_hip_pitch_rod_bc_link",
            f"{side}_hip_pitch_rod_ab_link",
        )
        p = f"reverse_{side}_hip_pitch_rod_cd_joint_frame"
        slider, a_joint, p_joint, c_joint = (
            f"{side}_hip_pitch_be2_pres_jnt",
            f"{side}_hip_pitch_be1_revol_jnt",
            f"{side}_hip_pitch_rod_cd_revol_jnt",
            f"{side}_hip_pitch_rod_daab_revol_jnt",
        )
        axis = [0.0, -1.0, 0.0]
        limits = (-0.9999999450937774, 0.6000000070036828)
    else:
        output_joint = f"{side}_knee_pitch_revol_jnt"
        output_link = f"{side}_knee_cd_link"
        closure = {"right": "003", "left": "010"}[side]
        # The source USD differs here: right "eb", left "be".
        prefix = {"right": "eb", "left": "be"}[side]
        a, b, c = (
            f"{side}_knee_{prefix}1_link",
            f"{side}_knee_bc_link",
            f"reverse_{side}_knee_cd_joint_frame",
        )
        p = f"{side}_knee_ba_link"
        slider, a_joint, p_joint, c_joint = (
            f"{side}_knee_{prefix}2_pres_jnt",
            f"{side}_knee_{prefix}1_revol_jnt",
            f"{side}_knee_ba_revol_jnt",
            f"{side}_knee_cd_revol_jnt",
        )
        axis = [0.0, 1.0, 0.0]
        limits = (-0.3490658171093523, 2.4434606864759525)

    return LinearFourBarRevoluteActuatorCfg(
        joint_names_expr=[output_joint],
        transmission_root_link=root_link,
        output_link_name=output_link,
        output_joint_name=output_joint,
        output_joint_prim_path=f"{_USD_ROOT}/joints/{output_joint}",
        joint_axis=axis,
        **geometry,
        actuator_mount_xform=f"{_USD_ROOT}/{a}",
        # O is the closure marker, NOT the AD body origin.
        output_pivot_xform=f"{_USD_ROOT}/closure_{closure}_pitch_frame",
        driven_pin_home_xform=f"{_USD_ROOT}/{b}",
        output_pin_home_xform=f"{_USD_ROOT}/{c}",
        input_pivot_xform=f"{_USD_ROOT}/{p}",
        command_mode="output_joint_position",
        joint_sign=1.0,
        joint_position_offset=0.0,
        # Preserve the exact authored USD limits, including the knee upper endpoint.
        output_joint_limit=limits,
        output_torque_limit=200.0,
        force_limit=2000.0,
        output_joint_stiffness=200.0,
        output_joint_damping=20.0,
        inverse_damping=0.0001,
        constraint_denominator_min=1.0e-06,
        jacobian_abs_min=0.0,
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=[slider],
                joint_type="prismatic",
                source="linear_length",
                actuator_index=0,
                # Hip extends along +X; knee +Z retracts the rod.
                position_scale=1.0 if mechanism == "hip" else -1.0,
                position_offset=slider_offset,
                joint_prim_path=f"{_USD_ROOT}/joints/{slider}",
            ),
            *[
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=[joint],
                    joint_type="revolute",
                    source=source,
                    actuator_index=0,
                    joint_prim_path=f"{_USD_ROOT}/joints/{joint}",
                    joint_axes=[joint_axis],
                    reference_line_start=start,
                    reference_line_end=end,
                    joint_position_limits=[[-1.5699999084709084, 1.5699999084709084]],
                )
                for joint, source, joint_axis, start, end in (
                    (
                        a_joint,
                        "linear_rod_pose",
                        [0.0, 1.0, 0.0],
                        geometry["actuator_mount"],
                        geometry["driven_pin_home"],
                    ),
                    (
                        p_joint,
                        "input_rocker_pose",
                        axis,
                        geometry["input_pivot"],
                        geometry["driven_pin_home"],
                    ),
                    (
                        c_joint,
                        "coupler_rod_pose",
                        coupler_axis,
                        geometry["output_pin_home"],
                        coupler_line_end,
                    ),
                )
            ],
        ],
    )


def _make_ankle_cfg(
    side: str,
    *,
    geometry: dict[str, list],
    slider_offsets: list[float],
    rod_line_ends: list[list[float]],
) -> DualLinearPitchRollActuatorCfg:
    """Build a Type 2 ankle using its whole-body foot frame and local anchors."""
    output_joints = [f"{side}_ankle_{axis}_revol_jnt" for axis in ("pitch", "roll")]
    targets = []
    for index, branch in enumerate(("l", "r")):
        slider = f"{side}_ankle_{branch}_pres_jnt"
        pair = [f"{side}_ankle_{branch}_revol_jnt_{axis}" for axis in ("pitch", "roll")]
        targets.extend(
            [
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=[slider],
                    joint_type="prismatic",
                    source="linear_length",
                    actuator_index=index,
                    position_scale=-1.0,
                    position_offset=slider_offsets[index],
                    joint_prim_path=f"{_USD_ROOT}/joints/{slider}",
                ),
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=pair,
                    joint_type="revolute_pair",
                    source="linear_rod_pose",
                    actuator_index=index,
                    joint_prim_paths=[f"{_USD_ROOT}/joints/{joint}" for joint in pair],
                    joint_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                    reference_line_start=geometry["base_anchors"][index],
                    reference_line_end=rod_line_ends[index],
                    joint_position_limits=[
                        [-0.7853981633974483, 0.7853981633974483],
                        [-0.7853981633974483, 0.7853981633974483],
                    ],
                ),
            ]
        )
    return DualLinearPitchRollActuatorCfg(
        joint_names_expr=output_joints,
        transmission_root_link=f"{side}_knee_cd_link",
        foot_link_name=f"{side}_ankle_3_link",
        output_joint_names=output_joints,
        output_joint_prim_paths=[f"{_USD_ROOT}/joints/{joint}" for joint in output_joints],
        kinematic_joint_order=["pitch", "roll"],
        joint_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        foot_frame_orientation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        **geometry,
        base_anchor_5_xform=f"{_USD_ROOT}/{side}_ankle_4_link",
        base_anchor_6_xform=f"{_USD_ROOT}/{side}_ankle_1_link",
        foot_anchor_5_xform=f"{_USD_ROOT}/{side}_ankle_5_link",
        foot_anchor_6_xform=f"{_USD_ROOT}/{side}_ankle_2_link",
        command_mode="output_joint_position",
        joint_sign=[1.0, 1.0],
        joint_position_offset=[0.0, 0.0],
        pitch_limit=(-1.5699999084709084, 1.5699999084709084),
        roll_limit=(-1.5699999084709084, 1.5699999084709084),
        # Same initial showcase tuning as the single leg, not measured hardware ratings.
        output_joint_stiffness=[20.0, 20.0],
        output_joint_damping=[1.0, 1.0],
        output_torque_limit=[200.0, 200.0],
        force_limit=[2000.0, 2000.0],
        jacobian_det_min=1.0e-05,
        jacobian_cond_max=1.0e4,
        display_joint_targets=targets,
    )


# Keep side-specific zero-pose coordinates: this is not a string-renamed single leg.
# In particular, the whole-body ankle frame shifted along its roll axis; its frame
# position AND its foot-local anchors must be used together.
_TRANSMISSION_CFGS = {
    "right_hip_pitch": _make_four_bar_cfg(
        "right",
        "hip",
        geometry={
            "actuator_mount": [0.01414152979850769, 7.450580596923828e-09, -0.32393577694892883],
            "driven_pin_home": [-0.07545863837003708, 0, -0.027166783809661865],
            "output_pin_home": [-0.07901947945356369, 0, 0.017090201377868652],
            "input_pivot": [0, 0, 0],
            "output_pivot": [0.021880529820919037, 0, 0.017090201377868652],
        },
        slider_offset=-0.31000004814020526,
        coupler_axis=[0, 0.9999999999999989, 5.0065161684373776e-08],
        coupler_line_end=[-0.07545863837003708, 2.2157331190766505e-09, -0.027166783809661817],
    ),
    "right_knee_pitch": _make_four_bar_cfg(
        "right",
        "knee",
        geometry={
            "actuator_mount": [0.021880529820919037, 0, -0.06480979919433594],
            "driven_pin_home": [0.11491414159536362, 1.4901161193847656e-08, -0.3589349687099457],
            "output_pin_home": [0.06688052788376808, 0.0000020191073417663574, -0.42290976643562317],
            "input_pivot": [0.005853465758264065, 1.4901161193847656e-08, -0.35754600167274475],
            "output_pivot": [0.021880529820919037, 1.4901161193847656e-08, -0.42290976643562317],
        },
        slider_offset=0.30848803584966544,
        coupler_axis=[0, -1, 0],
        coupler_line_end=[0.11491414159536362, 1.4901161193847656e-08, -0.3589349687099457],
    ),
    "right_ankle": _make_ankle_cfg(
        "right",
        geometry={
            "joint_positions": [
                [-0.045000702142715454, -0.0000020006100385216996, -0.3869999945163727],
                [-0.012499991804361343, -0.000001989305019378662, -0.4049999639391899],
            ],
            "foot_frame_position": [-0.012499991804361343, -0.000001989305019378662, -0.4049999713897705],
            "base_anchors": [
                [-0.03300070762634277, 0.03249800205230713, -0.08052527904510498],
                [-0.033000703901052475, -0.03250200301408768, -0.08052533864974976],
            ],
            "foot_anchors": [
                [-0.07597194612026215, 0.03250294178724289, 0.0296480655670166],
                [-0.0759710818529129, -0.03249804675579071, 0.02964794635772705],
            ],
        },
        slider_offsets=[0.29999963280540093, 0.29999962012186265],
        rod_line_ends=[
            [-0.08847193792462349, 0.03250095248222351, -0.3753519058227539],
            [-0.08847107365727425, -0.03250003606081009, -0.37535202503204346],
        ],
    ),
    "left_hip_pitch": _make_four_bar_cfg(
        "left",
        "hip",
        geometry={
            "actuator_mount": [0.01414152979850769, 0, -0.3239358067512512],
            "driven_pin_home": [-0.07545863837003708, 0, -0.027166783809661865],
            "output_pin_home": [-0.0790194720029831, 0, 0.017090201377868652],
            "input_pivot": [0, 0, 0],
            "output_pivot": [0.021880529820919037, 0, 0.017090201377868652],
        },
        slider_offset=-0.3100000695379553,
        coupler_axis=[0, 1, 0],
        coupler_line_end=[-0.07545863837003708, 0, -0.027166783809661865],
    ),
    "left_knee_pitch": _make_four_bar_cfg(
        "left",
        "knee",
        geometry={
            "actuator_mount": [0.021880529820919037, 0, -0.06480979919433594],
            "driven_pin_home": [0.11491415649652481, 0, -0.35893499851226807],
            "output_pin_home": [0.06688053533434868, 0, -0.42290979623794556],
            "input_pivot": [0.005852993112057447, 0, -0.35754603147506714],
            "output_pivot": [0.021880529820919037, 0, -0.42290979623794556],
        },
        slider_offset=0.3084880687583059,
        coupler_axis=[0, -1, 0],
        coupler_line_end=[0.11491415649652481, 0, -0.35893499851226807],
    ),
    "left_ankle": _make_ankle_cfg(
        "left",
        geometry={
            "joint_positions": [
                [-0.045000702142715454, 0, -0.3869999945163727],
                [-0.012500002980232239, 0, -0.4050000235438347],
            ],
            "foot_frame_position": [-0.012500002980232239, 0, -0.4050000309944153],
            "base_anchors": [
                [-0.033000703901052475, 0.0325000062584877, -0.08052533864974976],
                [-0.033000703901052475, -0.032499998807907104, -0.08052533864974976],
            ],
            "foot_anchors": [
                [-0.07597193866968155, 0.03250294178724289, 0.0296480655670166],
                [-0.07597107067704201, -0.032498039305210114, 0.02964794635772705],
            ],
        },
        slider_offsets=[0.2999996341843036, 0.2999996201229612],
        rod_line_ends=[
            [-0.08847194164991379, 0.03250294178724289, -0.3753519654273987],
            [-0.08847107365727425, -0.032498039305210114, -0.37535208463668823],
        ],
    ),
}

SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES = [
    joint for cfg in _TRANSMISSION_CFGS.values() for target in cfg.display_joint_targets for joint in target.joint_names
] + [f"{side}_ankle_{branch}_revol_jnt_yaw" for side in _SIDES for branch in ("l", "r")]
"""Twenty-eight calibrated display DOFs plus four ankle yaw DOFs held at zero."""

SCHAEFFLER_BIPEDAL_LEG_CFG = ParallelTransmissionArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ROBOT_ASSET_DIR}/Schaeffler/bipedal/sfl_wholebody_closed_chain_model/robot/robot.usd",
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    # Preserve the authored world-fixed root and joint-zero pose.
    init_state=ParallelTransmissionArticulationCfg.InitialStateCfg(joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
    actuators={
        "hip_roll_yaw": ImplicitActuatorCfg(
            joint_names_expr=[f"{side}_hip_{axis}_revol_jnt" for side in _SIDES for axis in ("roll", "yaw")],
            # Keep the USD's gains, effort/velocity limits, and physical joint limits.
            stiffness=None,
            damping=None,
        ),
        **_TRANSMISSION_CFGS,
        # Display-only drives, disjoint from all twelve effective output joints.
        # Prismatic gains: N/m and N*s/m; rotary gains: N*m/rad and N*m*s/rad.
        "display_joints": ImplicitActuatorCfg(
            joint_names_expr=SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES,
            effort_limit_sim={".*_pres_jnt": 2000.0, ".*_revol_jnt.*": 200.0},
            velocity_limit_sim=10.0,
            stiffness={".*_pres_jnt": 20000.0, ".*_revol_jnt.*": 5000.0},
            damping={".*_pres_jnt": 200.0, ".*_revol_jnt.*": 50.0},
        ),
    },
)
"""Whole-body fixed-base biped: four direct hip DOFs and eight transmission outputs."""


SCHAEFFLER_BIPEDAL_LEG_FAST_CFG = SCHAEFFLER_BIPEDAL_LEG_CFG.copy()
for _name, _cfg in SCHAEFFLER_BIPEDAL_LEG_FAST_CFG.actuators.items():
    if isinstance(_cfg, LinearFourBarRevoluteActuatorCfg):
        _fast_type = FastLinearFourBarRevoluteActuatorCfg
    elif isinstance(_cfg, DualLinearPitchRollActuatorCfg):
        _fast_type = FastDualLinearPitchRollActuatorCfg
    else:
        continue
    # Both profiles use the same runtime configuration values, including inverse-solve thresholds.
    # Only the implementation class and display/telemetry metadata differ.
    SCHAEFFLER_BIPEDAL_LEG_FAST_CFG.actuators[_name] = _fast_type(
        **{field.name: getattr(_cfg, field.name) for field in fields(_fast_type) if field.name != "class_type"}
    )
"""Same calibrated biped with four fast Type 1B and two fast Type 2 transmission actuators.

The USD and implicit drives are unchanged. A dynamics-only task must omit full-model
display/telemetry callbacks; the existing display DOFs then hold their zero targets.
This profile validates output dynamics, not visual linkage closure.
"""
