# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING
from typing import Literal

from isaaclab.actuators.actuator_base_cfg import ActuatorBaseCfg
from isaaclab.utils import configclass

from . import (
    actuator_linear_linkage,
    actuator_parallel_transmission,
    actuator_parallel_transmission_fast,
)
from .actuator_pd_cfg import TanhFrictionCfg


@configclass
class ParallelTransmissionDisplayJointTargetCfg:
    """Configuration for a visual-only joint driven by a parallel-transmission actuator.

    Display joints live outside the articulation controlled by the actuator.  The actuator only records target
    positions and velocities for these joints; a task or extension is responsible for applying them to the visual
    articulation.
    """

    joint_names: list[str] = MISSING
    """Display joint DOF names in the order they should be written."""

    joint_type: Literal["prismatic", "revolute", "revolute_pair"] = "prismatic"
    """Display joint type.

    Prismatic and revolute targets consume one DOF. Revolute-pair targets consume two DOFs and orient a
    rod/cylinder visual toward the computed actuator line. The rod/cylinder position and length should be
    handled by the visual USD rig. Their position IK is analytical and selects an exact, non-singular
    solution within the joint limits. Author axes and limits to avoid weak directional leverage and singular
    poses. If no valid solution exists, the actuator holds the previous bounded display pose with zero
    velocity, marks ``display_joint_ik_valid`` false, and warns once per display target.
    """

    source: Literal[
        "actuator_position",
        "linear_length",
        "motor_position",
        "linear_rod_pose",
        "rotary_rod_pose",
        "input_rocker_pose",
        "coupler_rod_pose",
    ] = "actuator_position"
    """Actuator quantity used as the display command source.

    Type 1 scalar revolute targets support ``linear_rod_pose`` (A->B, root parent),
    ``input_rocker_pose`` (P->B for four-bar, O->B for bell-crank, root parent), and
    ``coupler_rod_pose`` (C->B, output-link parent). For a bell-crank, C->B is a rigid
    segment of the same lever, so its angle relative to the output link is constant.
    These targets align the reference line to the solved rod, removing the parent's motion
    before applying ``position_scale`` and ``position_offset``. Geometry remains in physical
    coordinates, independently of the actuator's model-coordinate sign and offset.
    """

    actuator_index: int = 0
    """Index of the linear/motor leg to visualize."""

    joint_prim_path: str | None = None
    """Optional USD prim path for the visual-only display joint."""

    joint_prim_paths: list[str] | None = None
    """Optional USD prim paths for multi-DOF display targets such as ``revolute_pair``."""

    joint_axes: list[list[float]] | None = None
    """Physical parent-to-child display axes in the transmission root zero frame.

    Shape is ``(2, 3)`` for ``revolute_pair`` or ``(1, 3)`` for a Type 1 rod-pose target.
    Type 1 axes must be parallel or antiparallel to the physical output-joint axis.
    """

    position_scale: list[float] | float = 1.0
    """Scale applied to the generated display position target."""

    position_offset: list[float] | float = 0.0
    """Offset applied to the generated display position target."""

    reference_line_start: list[float] | None = None
    """Rod start at visual joint zero, in the root zero frame, for rod-pose display targets."""

    reference_line_end: list[float] | None = None
    """Rod end at visual joint zero, in the root zero frame, for rod-pose display targets."""

    joint_position_limits: list[list[float]] | None = None
    """Display-joint limits, with shape ``(2, 2)`` for pairs or ``(1, 2)`` for Type 1 rod poses.

    Limits are expressed in the final display-joint coordinates after ``position_scale`` and
    ``position_offset``. When omitted, each raw IK coordinate is limited to ``[-pi, pi]``. The Isaac Sim
    extension reads authored revolute-joint limits from USD and emits this field automatically.
    Type 1 selects the equivalent angle nearest the previous display pose within these limits,
    including turns outside ``[-pi, pi]`` when explicitly allowed. Invalid closure, degenerate
    directions, or out-of-limit poses hold the last bounded target with zero velocity and set
    ``display_joint_ik_valid`` false.
    """


@configclass
class DriveFeedbackCfg:
    """Opt-in drive-encoder reconstruction on a calibrated assembly branch.

    This is independent of command mode, display calibration, and effort-inverse
    damping. Output home/limits use model coordinates and model joint order.
    """

    initial_joint_position: list[float] = MISSING
    """Known home seed; never taken from the simulator's current joint state."""

    joint_position_limits: list[list[float]] = MISSING
    """Finite branch-local measurement range, not new PhysX limits.

    Include a small guard beyond the intended operating limits to tolerate physical
    stop compliance. The entire range must remain on the calibrated regular branch.
    """

    position_scale: float | list[float] = 1.0
    """Signed encoder conversion: canonical drive position = scale * reading + offset."""

    position_offset: float | list[float] = 0.0
    """Encoder zero correction in metres (Type 1/2) or motor radians (Type 3)."""

    max_iterations: int = 16
    """Fixed upper bound on the scalar/2-D reconstruction iterations."""

    residual_tolerance: float = 1.0e-6
    """Maximum length/rod-closure residual in metres."""

    jacobian_min: float = 1.0e-5
    """Minimum singular value of the closure position Jacobian, in m/rad."""

    joint_step_limit: float = 0.35
    """Maximum per-coordinate Newton step for the two-output solve, in radians."""


@configclass
class LinearLinkageRevoluteActuatorCfg(ActuatorBaseCfg):
    """Common configuration for a prismatic actuator driving one revolute linkage."""

    feedback_mode: Literal["joint_state", "drive_state"] = "joint_state"
    """Controller feedback source. The physical force mapping always uses simulator state."""

    drive_feedback: DriveFeedbackCfg | None = None
    """Encoder/branch configuration, required only for ``feedback_mode='drive_state'``."""

    stiffness: dict[str, float] | float | None = 0.0
    """Compatibility field for inherited joint stiffness; this explicit model forces it to zero."""

    damping: dict[str, float] | float | None = 0.0
    """Compatibility field for inherited joint damping; this explicit model forces it to zero."""

    command_mode: Literal[
        "linear_position", "linear_effort", "joint_position", "output_joint_position", "joint_effort"
    ] = "linear_position"
    """Command and feedback coordinate space used by the actuator model."""

    output_joint_stiffness: dict[str, float] | float | None = None
    """Output-joint position gain used only by ``output_joint_position``."""

    output_joint_damping: dict[str, float] | float | None = None
    """Output-joint velocity gain used only by ``output_joint_position``."""

    transmission_root_link: str | None = None
    """Link whose zero-pose frame contains all configured geometry points."""

    output_link_name: str | None = None
    """Link rotated by the physical output revolute joint."""

    output_joint_name: str | None = None
    """Physical output revolute joint name. The actuator-group joint is used when omitted."""

    output_joint_prim_path: str | None = None
    """Optional USD prim path retained as output-joint provenance."""

    display_joint_targets: list[ParallelTransmissionDisplayJointTargetCfg] | None = None
    """Optional scalar display joints driven from virtual prismatic length or solved rod orientation."""

    display_ik_warning_interval: int = 100
    """State evaluations between batched IK warning reports, after an immediate initial check.

    Invalid-pose detection and bounded-pose fallback still run on every evaluation. Transient failures
    are accumulated on-device until reporting. Set to 1 for immediate diagnostic warnings.
    """

    joint_axis: list[float] = MISSING
    """Physical parent-to-child output-joint axis in the transmission root zero frame."""

    output_pivot: list[float] = MISSING
    """Fixed output-joint pivot in the transmission root zero frame."""

    actuator_mount: list[float] = MISSING
    """Fixed prismatic-actuator mounting point in the transmission root zero frame."""

    driven_pin_home: list[float] = MISSING
    """Prismatic rod's moving attachment point at physical output-joint position zero."""

    output_pin_home: list[float] = MISSING
    """Output-rocker pin at physical output-joint position zero."""

    joint_sign: float = 1.0
    """Sign mapping the physical Isaac joint coordinate into the model coordinate."""

    joint_position_offset: float = 0.0
    """Offset mapping physical position to model position: ``q_model = sign * q + offset``."""

    output_joint_limit: tuple[float, float] | list[float] | None = None
    """Optional model-coordinate output-joint working range.

    Finite endpoints are converted through ``joint_sign`` and ``joint_position_offset`` and applied as PhysX hard
    limits when the articulation initializes.
    """

    output_torque_limit: float | None = None
    """Optional physical output-joint torque limit overriding the actuator effort clip."""

    length_limit: tuple[float, float] | list[float] | None = None
    """Virtual prismatic length limits. The default is ``[0, inf]``."""

    linear_velocity_limit: float | None = None
    """Virtual prismatic speed limit."""

    force_limit: float | None = None
    """Virtual prismatic axial-force limit."""

    linear_stiffness: float | None = None
    """Prismatic length-space position gain."""

    linear_damping: float | None = None
    """Prismatic length-rate gain."""

    inverse_damping: float = 1.0e-4
    """Finite non-negative damping coefficient for the scalar inverse transmission solve."""

    constraint_denominator_min: float = 1.0e-6
    """Finite positive four-bar closure-denominator threshold used to keep toggle calculations finite."""

    jacobian_abs_min: float = 0.0
    """Finite non-negative full-model diagnostic threshold for absolute transmission leverage."""

    actuator_mount_xform: str | None = None
    """Optional USD marker path retained as actuator-mount provenance."""

    output_pivot_xform: str | None = None
    """Optional USD marker path retained as output-pivot provenance."""

    driven_pin_home_xform: str | None = None
    """Optional USD marker path retained as driven-pin provenance."""

    output_pin_home_xform: str | None = None
    """Optional USD marker path retained as output-pin provenance."""


@configclass
class LinearThreeBarRevoluteActuatorCfg(LinearLinkageRevoluteActuatorCfg):
    """Prismatic actuator driving a bell-crank with separate driven and output pins."""

    class_type: type = actuator_linear_linkage.LinearThreeBarRevoluteActuator


@configclass
class LinearFourBarRevoluteActuatorCfg(LinearLinkageRevoluteActuatorCfg):
    """Prismatic actuator driving the input rocker of a closed four-bar linkage."""

    class_type: type = actuator_linear_linkage.LinearFourBarRevoluteActuator

    input_pivot: list[float] = MISSING
    """Fixed input-rocker pivot in the transmission root zero frame."""

    input_pivot_xform: str | None = None
    """Optional USD marker path retained as input-pivot provenance."""


@configclass
class PitchRollTransmissionActuatorCfg(ActuatorBaseCfg):
    """Common configuration for pitch/roll parallel-transmission actuator models."""

    feedback_mode: Literal["joint_state", "drive_state"] = "joint_state"
    """Controller feedback source; physical effort application always uses simulator state."""

    drive_feedback: DriveFeedbackCfg | None = None
    """Encoder calibration and reconstruction branch, required in drive-state mode."""

    stiffness: dict[str, float] | list[float] | float | None = 0.0
    """Compatibility field for inherited joint drive stiffness.

    Parallel-transmission actuators are explicit effort models, so this field is validated but then forced to
    zero. Use actuator-space gains such as :attr:`linear_stiffness` / :attr:`motor_stiffness`, or
    :attr:`output_joint_stiffness` with ``command_mode="output_joint_position"``.
    """

    damping: dict[str, float] | list[float] | float | None = 0.0
    """Compatibility field for inherited joint drive damping.

    Parallel-transmission actuators are explicit effort models, so this field is validated but then forced to
    zero. Use actuator-space gains such as :attr:`linear_damping` / :attr:`motor_damping`, or
    :attr:`output_joint_damping` with ``command_mode="output_joint_position"``.
    """

    output_joint_stiffness: dict[str, float] | list[float] | float | None = None
    """Output joint-space position gains used only by ``command_mode="output_joint_position"``."""

    output_joint_damping: dict[str, float] | list[float] | float | None = None
    """Output joint-space velocity gains used only by ``command_mode="output_joint_position"``."""

    transmission_root_link: str | None = None
    """Name of the upstream link used as the transmission local frame."""

    foot_link_name: str | None = None
    """Name of the downstream foot link."""

    output_joint_names: list[str] | None = None
    """Output joint names in model order ``[pitch, roll]``.

    This semantic order is independent of the actuator-group, USD DOF, and serial kinematic orders. If omitted,
    the actuator group joint order is used as model order.
    """

    output_joint_prim_paths: list[str] | None = None
    """Optional USD joint prim paths retained with the actuator for USD-derived chain metadata."""

    display_joint_names: list[str] | None = None
    """Optional visual-only joint names in actuator-space order ``[5, 6]``.

    These joints are expected to live outside the pitch/roll articulation controlled by this actuator. The
    actuator records their target positions and velocities for an external visual synchronization layer.
    """

    display_joint_prim_paths: list[str] | None = None
    """Optional USD prim paths for the visual-only display joints."""

    display_joint_position_scale: list[float] | float = [1.0, 1.0]
    """Scale applied to actuator-space position before writing display joint targets."""

    display_joint_position_offset: list[float] | float = [0.0, 0.0]
    """Offset applied to actuator-space position before writing display joint targets."""

    display_joint_targets: list[ParallelTransmissionDisplayJointTargetCfg] | None = None
    """Optional explicit display targets driven by actuator telemetry.

    When omitted, the legacy :attr:`display_joint_names` fields define one scalar target per actuator leg.
    Use this field for explicit scalar targets, two-revolute rod/cylinder orientation targets, or mixed visual
    target layouts.
    """

    display_ik_warning_interval: int = 100
    """State evaluations between batched IK warning reports, after an immediate initial check.

    Invalid-pose detection and bounded-pose fallback still run on every evaluation. Transient failures
    are accumulated on-device until reporting. Set to 1 for immediate diagnostic warnings.
    """

    joint_sign: list[float] | float = [1.0, 1.0]
    """Signs mapping Isaac joint coordinates into model coordinates."""

    joint_position_offset: list[float] | float = [0.0, 0.0]
    """Offsets mapping Isaac joint positions into model coordinates."""

    output_torque_limit: list[float] | float | None = None
    """Optional pitch/roll torque limits used to override the explicit actuator effort clip."""

    kinematic_joint_order: list[str] = ["pitch", "roll"]
    """Serial kinematic order from ``transmission_root_link`` to ``foot_link_name``."""

    joint_axes: list[list[float]] = MISSING
    """Physical parent-to-child joint axes in serial order, expressed in the root frame at Isaac joint zero."""

    joint_positions: list[list[float]] = MISSING
    """Joint origins in serial order, expressed in the root frame at physical Isaac joint zero."""

    foot_frame_position: list[float] = [0.0, 0.0, 0.0]
    """Foot frame origin relative to the root at physical Isaac joint zero, before model sign/offset mapping."""

    foot_frame_orientation: list[list[float]] | None = None
    """Foot orientation relative to the root at physical Isaac joint zero, as a 3x3 rotation matrix."""

    pitch_limit: tuple[float, float] | None = None
    """Optional model-coordinate pitch range used for command clamping and the PhysX hard limit."""

    roll_limit: tuple[float, float] | None = None
    """Optional model-coordinate roll range used for command clamping and the PhysX hard limit."""

    jacobian_det_min: float = 0.0
    """Finite non-negative singularity threshold for the transmission Jacobian determinant magnitude."""

    jacobian_cond_max: float = float("inf")
    """Singularity threshold for the transmission Jacobian condition number."""


@configclass
class DualLinearPitchRollActuatorCfg(PitchRollTransmissionActuatorCfg):
    """Configuration for a dual linear-actuator pitch/roll parallel transmission."""

    class_type: type = actuator_parallel_transmission.DualLinearPitchRollActuator

    command_mode: Literal[
        "linear_position", "stretch_diff", "joint_position", "output_joint_position", "joint_effort"
    ] = "linear_position"
    """Command interpretation used by the actuator model."""

    base_anchors: list[list[float]] = MISSING
    """Root-side linear actuator anchor positions in the transmission root frame. Shape is ``(2, 3)``."""

    foot_anchors: list[list[float]] = MISSING
    """Foot-side linear actuator anchor positions in the foot frame. Shape is ``(2, 3)``."""

    base_anchor_5_xform: str | None = None
    """Optional USD marker path for actuator 5 root-side anchor."""

    base_anchor_6_xform: str | None = None
    """Optional USD marker path for actuator 6 root-side anchor."""

    foot_anchor_5_xform: str | None = None
    """Optional USD marker path for actuator 5 foot-side anchor."""

    foot_anchor_6_xform: str | None = None
    """Optional USD marker path for actuator 6 foot-side anchor."""

    length_limit: list[list[float]] | None = None
    """Linear actuator length limits as ``[[l5_min, l5_max], [l6_min, l6_max]]``.

    Finite lower bounds must be non-negative. When unset, actuator lengths are clamped to ``[0.0, inf]``.
    """

    linear_velocity_limit: list[float] | float | None = None
    """Linear actuator speed limits."""

    force_limit: list[float] | float | None = None
    """Linear actuator axial force limits."""

    linear_stiffness: list[list[float]] | list[float] | float | None = None
    """Length-space P gains (N/m) for ``linear_position``, ``stretch_diff``, and ``joint_position``.

    A scalar or length-2 vector specifies independent, non-negative branch gains; ``None`` means zero.
    A 2x2 matrix specifies coupled gains and must be finite, symmetric, and positive semidefinite.
    Rows are force branches and columns are length-error branches, both in actuator 5/6 order.
    Negative off-diagonal entries are allowed. All gain entries must be finite.
    """

    linear_damping: list[list[float]] | list[float] | float | None = None
    """Length-rate D gains (N*s/m), with the same shapes and validation as :attr:`linear_stiffness`.

    The control law is ``F = K @ (length_target - length) + D @ (rate_target - rate) + F_ff``.
    Scalar/vector inputs retain elementwise multiplication. Force limits and friction apply afterwards.
    """


@configclass
class DualRotaryCrankPitchRollActuatorCfg(PitchRollTransmissionActuatorCfg):
    """Configuration for a dual rotary-crank pitch/roll parallel transmission."""

    class_type: type = actuator_parallel_transmission.DualRotaryCrankPitchRollActuator

    command_mode: Literal[
        "motor_position", "joint_position", "output_joint_position", "motor_effort", "joint_effort"
    ] = "motor_position"
    """Command interpretation used by the actuator model."""

    virtual_motor_names: list[str] | None = None
    """Optional names for the two virtual motors."""

    foot_anchors: list[list[float]] = MISSING
    """Rod foot-side anchor positions in the foot frame. Shape is ``(2, 3)``."""

    motor_centers: list[list[float]] = MISSING
    """Motor centers in the transmission root frame. Shape is ``(2, 3)``."""

    crank_y_axes: list[list[float]] = MISSING
    """Crank-plane y axes in the transmission root frame. Shape is ``(2, 3)``."""

    crank_z_axes: list[list[float]] = MISSING
    """Crank-plane z axes in the transmission root frame. Shape is ``(2, 3)``."""

    foot_anchor_5_xform: str | None = None
    """Optional USD marker path for rod 5 foot-side anchor."""

    foot_anchor_6_xform: str | None = None
    """Optional USD marker path for rod 6 foot-side anchor."""

    motor_center_5_xform: str | None = None
    """Optional USD marker path for motor 5 center."""

    motor_center_6_xform: str | None = None
    """Optional USD marker path for motor 6 center."""

    crank_frame_5_xform: str | None = None
    """Optional USD marker path for motor 5 crank frame."""

    crank_frame_6_xform: str | None = None
    """Optional USD marker path for motor 6 crank frame."""

    crank_pin_reference_5_xform: str | None = None
    """Optional USD marker path for motor 5 reference crank-pin point."""

    crank_pin_reference_6_xform: str | None = None
    """Optional USD marker path for motor 6 reference crank-pin point."""

    crank_radius: list[float] | float = MISSING
    """Crank radii."""

    rod_length: list[float] | float = MISSING
    """Connecting-rod lengths."""

    motor_phase_offset: list[float] | float | None = None
    """Motor zero-to-crank phase offsets."""

    branch_sign: list[float] | float | None = None
    """Inverse-kinematics branch signs."""

    motor_sign: list[float] | float | None = None
    """Signs mapping virtual motor coordinates to crank phase."""

    motor_position_limit: list[list[float]] | float | None = None
    """Virtual motor position limits.

    Use a scalar for shared symmetric limits or ``[[m5_min, m5_max], [m6_min, m6_max]]`` for explicit limits.
    """

    motor_velocity_limit: list[float] | float | None = None
    """Virtual motor velocity limits."""

    motor_torque_limit: list[float] | float | None = None
    """Virtual motor torque limits."""

    motor_stiffness: list[list[float]] | list[float] | float | None = None
    """Motor-space P gains (N*m/rad) for ``motor_position`` and ``joint_position``.

    A scalar or length-2 vector specifies independent, non-negative branch gains; ``None`` means zero.
    A 2x2 matrix specifies coupled gains and must be finite, symmetric, and positive semidefinite.
    Rows are motor-torque branches and columns are motor-angle-error branches, both in actuator 5/6 order.
    Negative off-diagonal entries are allowed. All gain entries must be finite.
    """

    motor_damping: list[list[float]] | list[float] | float | None = None
    """Motor-rate D gains (N*m*s/rad), with the same shapes and validation as :attr:`motor_stiffness`.

    The control law is ``tau = K @ (angle_target - angle) + D @ (rate_target - rate) + tau_ff``.
    Scalar/vector inputs retain elementwise multiplication. Motor limits and friction apply afterwards.
    """

    constraint_phi_min: float = 1.0e-5
    """Minimum denominator magnitude used for crank dead-point protection."""


@configclass
class FastLinearLinkageRevoluteActuatorCfg(ActuatorBaseCfg):
    """Runtime-only configuration for a prismatic actuator driving one revolute linkage.

    The fast configuration intentionally excludes display targets, USD marker paths, and retained diagnostics.
    """

    feedback_mode: Literal["joint_state", "drive_state"] = "joint_state"
    """Controller feedback source; disabled reconstruction has no estimator buffers."""

    drive_feedback: DriveFeedbackCfg | None = None
    """Same encoder and reconstruction settings as the full actuator."""

    stiffness: dict[str, float] | float | None = 0.0
    """Compatibility field for inherited joint stiffness; this explicit model forces it to zero."""

    damping: dict[str, float] | float | None = 0.0
    """Compatibility field for inherited joint damping; this explicit model forces it to zero."""

    command_mode: Literal[
        "linear_position", "linear_effort", "joint_position", "output_joint_position", "joint_effort"
    ] = "linear_position"
    """Command and feedback coordinate space used by the actuator model."""

    output_joint_stiffness: dict[str, float] | float | None = None
    """Output-joint position gain used only by ``output_joint_position``."""

    output_joint_damping: dict[str, float] | float | None = None
    """Output-joint velocity gain used only by ``output_joint_position``."""

    joint_axis: list[float] = MISSING
    """Physical parent-to-child output-joint axis in the transmission root zero frame."""

    output_pivot: list[float] = MISSING
    """Fixed output-joint pivot in the transmission root zero frame."""

    actuator_mount: list[float] = MISSING
    """Fixed prismatic-actuator mounting point in the transmission root zero frame."""

    driven_pin_home: list[float] = MISSING
    """Prismatic rod's moving attachment point at physical output-joint position zero."""

    output_pin_home: list[float] = MISSING
    """Output-rocker pin at physical output-joint position zero."""

    joint_sign: float = 1.0
    """Sign mapping physical Isaac coordinates into model coordinates."""

    joint_position_offset: float = 0.0
    """Offset mapping physical position to model position."""

    output_joint_limit: tuple[float, float] | list[float] | None = None
    """Optional model-coordinate output-joint working range.

    Finite endpoints are converted through ``joint_sign`` and ``joint_position_offset`` and applied as PhysX hard
    limits when the articulation initializes.
    """

    output_torque_limit: float | None = None
    """Optional physical output-joint torque limit overriding the actuator effort clip."""

    length_limit: tuple[float, float] | list[float] | None = None
    """Virtual prismatic length limits."""

    linear_velocity_limit: float | None = None
    """Virtual prismatic speed limit."""

    force_limit: float | None = None
    """Virtual prismatic axial-force limit."""

    linear_stiffness: float | None = None
    """Prismatic length-space position gain."""

    linear_damping: float | None = None
    """Prismatic length-rate gain."""

    inverse_damping: float = 1.0e-4
    """Finite non-negative damping coefficient for the scalar inverse transmission solve."""

    constraint_denominator_min: float = 1.0e-6
    """Finite positive four-bar closure-denominator threshold used to keep toggle calculations finite."""


@configclass
class FastLinearThreeBarRevoluteActuatorCfg(FastLinearLinkageRevoluteActuatorCfg):
    """Runtime-only configuration for the bell-crank transmission."""

    class_type: type = actuator_linear_linkage.FastLinearThreeBarRevoluteActuator


@configclass
class FastLinearFourBarRevoluteActuatorCfg(FastLinearLinkageRevoluteActuatorCfg):
    """Runtime-only configuration for the closed four-bar transmission."""

    class_type: type = actuator_linear_linkage.FastLinearFourBarRevoluteActuator

    input_pivot: list[float] = MISSING
    """Fixed input-rocker pivot in the transmission root zero frame."""


@configclass
class FastPitchRollTransmissionActuatorCfg(ActuatorBaseCfg):
    """Runtime-only configuration for high-throughput pitch/roll transmission models.

    This config intentionally excludes display joints, geometry marker paths, and retained diagnostics. Use the
    full transmission actuator configs when those development features are required.
    """

    feedback_mode: Literal["joint_state", "drive_state"] = "joint_state"
    """Controller feedback source; disabled reconstruction has no estimator buffers."""

    drive_feedback: DriveFeedbackCfg | None = None
    """Same encoder and reconstruction settings as the full actuator."""

    stiffness: dict[str, float] | list[float] | float | None = 0.0
    """Compatibility field for inherited joint drive stiffness; the explicit model forces it to zero."""

    damping: dict[str, float] | list[float] | float | None = 0.0
    """Compatibility field for inherited joint drive damping; the explicit model forces it to zero."""

    output_joint_stiffness: dict[str, float] | list[float] | float | None = None
    """Output joint-space position gains used only by ``command_mode="output_joint_position"``."""

    output_joint_damping: dict[str, float] | list[float] | float | None = None
    """Output joint-space velocity gains used only by ``command_mode="output_joint_position"``."""

    output_joint_names: list[str] | None = None
    """Output joint names in model order ``[pitch, roll]``.

    This semantic order is independent of the actuator-group, USD DOF, and serial kinematic orders. Group order
    is used when omitted.
    """

    joint_sign: list[float] | float = [1.0, 1.0]
    """Signs mapping articulation joint coordinates into model coordinates."""

    joint_position_offset: list[float] | float = [0.0, 0.0]
    """Offsets mapping articulation joint positions into model coordinates."""

    output_torque_limit: list[float] | float | None = None
    """Optional pitch/roll torque limits overriding the explicit actuator effort clip."""

    kinematic_joint_order: list[str] = ["pitch", "roll"]
    """Serial kinematic order from the transmission root to the foot frame."""

    joint_axes: list[list[float]] = MISSING
    """Physical parent-to-child joint axes in serial order, expressed in the root frame at Isaac joint zero."""

    joint_positions: list[list[float]] = MISSING
    """Joint origins in serial order, expressed in the root frame at physical Isaac joint zero."""

    foot_frame_position: list[float] = [0.0, 0.0, 0.0]
    """Foot frame origin relative to the root at physical Isaac joint zero, before model sign/offset mapping."""

    foot_frame_orientation: list[list[float]] | None = None
    """Foot orientation relative to the root at physical Isaac joint zero, as a 3x3 rotation matrix."""

    pitch_limit: tuple[float, float] | None = None
    """Optional model-coordinate pitch range used for command clamping and the PhysX hard limit."""

    roll_limit: tuple[float, float] | None = None
    """Optional model-coordinate roll range used for command clamping and the PhysX hard limit."""

    jacobian_det_min: float = 0.0
    """Finite non-negative determinant threshold for the same pseudoinverse fallback as the full model."""

    jacobian_cond_max: float = float("inf")
    """Condition-number threshold for the same pseudoinverse fallback as the full model."""


@configclass
class FastDualLinearPitchRollActuatorCfg(FastPitchRollTransmissionActuatorCfg):
    """Runtime-only configuration for the high-throughput dual-linear transmission model."""

    class_type: type = actuator_parallel_transmission_fast.FastDualLinearPitchRollActuator

    command_mode: Literal[
        "linear_position", "stretch_diff", "joint_position", "output_joint_position", "joint_effort"
    ] = "linear_position"
    """Command interpretation used by the actuator model."""

    base_anchors: list[list[float]] = MISSING
    """Root-side linear actuator anchors in the transmission root frame. Shape is ``(2, 3)``."""

    foot_anchors: list[list[float]] = MISSING
    """Foot-side linear actuator anchors in the foot frame. Shape is ``(2, 3)``."""

    length_limit: list[list[float]] | None = None
    """Linear actuator length limits as ``[[l5_min, l5_max], [l6_min, l6_max]]``."""

    linear_velocity_limit: list[float] | float | None = None
    """Linear actuator speed limits."""

    force_limit: list[float] | float | None = None
    """Linear actuator axial force limits."""

    linear_stiffness: list[list[float]] | list[float] | float | None = None
    """Length-space P gains.

    Supports the same shapes as :attr:`DualLinearPitchRollActuatorCfg.linear_stiffness`.
    """

    linear_damping: list[list[float]] | list[float] | float | None = None
    """Length-rate D gains.

    Supports the same shapes as :attr:`DualLinearPitchRollActuatorCfg.linear_damping`.
    """


@configclass
class FastDualRotaryCrankPitchRollActuatorCfg(FastPitchRollTransmissionActuatorCfg):
    """Runtime-only configuration for the high-throughput dual rotary-crank transmission model."""

    class_type: type = actuator_parallel_transmission_fast.FastDualRotaryCrankPitchRollActuator

    command_mode: Literal[
        "motor_position", "joint_position", "output_joint_position", "motor_effort", "joint_effort"
    ] = "motor_position"
    """Command interpretation used by the actuator model."""

    foot_anchors: list[list[float]] = MISSING
    """Rod foot-side anchors in the foot frame. Shape is ``(2, 3)``."""

    motor_centers: list[list[float]] = MISSING
    """Motor centers in the transmission root frame. Shape is ``(2, 3)``."""

    crank_y_axes: list[list[float]] = MISSING
    """Crank-plane y axes in the transmission root frame. Shape is ``(2, 3)``."""

    crank_z_axes: list[list[float]] = MISSING
    """Crank-plane z axes in the transmission root frame. Shape is ``(2, 3)``."""

    crank_radius: list[float] | float = MISSING
    """Crank radii."""

    rod_length: list[float] | float = MISSING
    """Connecting-rod lengths."""

    motor_phase_offset: list[float] | float | None = None
    """Motor zero-to-crank phase offsets."""

    branch_sign: list[float] | float | None = None
    """Inverse-kinematics branch signs."""

    motor_sign: list[float] | float | None = None
    """Signs mapping virtual motor coordinates to crank phase."""

    motor_position_limit: list[list[float]] | float | None = None
    """Virtual motor position limits, either shared symmetric or explicit per motor."""

    motor_velocity_limit: list[float] | float | None = None
    """Virtual motor velocity limits."""

    motor_torque_limit: list[float] | float | None = None
    """Virtual motor torque limits."""

    motor_stiffness: list[list[float]] | list[float] | float | None = None
    """Motor-space P gains.

    Supports the same shapes as :attr:`DualRotaryCrankPitchRollActuatorCfg.motor_stiffness`.
    """

    motor_damping: list[list[float]] | list[float] | float | None = None
    """Motor-rate D gains.

    Supports the same shapes as :attr:`DualRotaryCrankPitchRollActuatorCfg.motor_damping`.
    """

    constraint_phi_min: float = 1.0e-5
    """Minimum denominator magnitude used for crank dead-point protection."""


@configclass
class _DelayedActuatorCfg:
    min_delay: int = 0
    """Minimum command delay in physics steps, sampled per environment/group at reset."""

    max_delay: int = 0
    """Maximum command delay in physics steps (inclusive). Zero disables buffering."""

    friction_model: TanhFrictionCfg | None = None
    """Optional physical-drive friction, in branch order (not output-joint order).

    Type 1/2 use linear units (N, m/s); Type 3 uses rotary units (N*m, rad/s).
    Loss is subtracted from bounded active effort before the Jacobian maps it to
    output torques. Final output effort limits still apply. Disabled by default.
    """


@configclass
class DelayedLinearThreeBarRevoluteActuatorCfg(LinearThreeBarRevoluteActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed Type 1A transmission."""

    class_type: type = actuator_linear_linkage.DelayedLinearThreeBarRevoluteActuator


@configclass
class DelayedLinearFourBarRevoluteActuatorCfg(LinearFourBarRevoluteActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed Type 1B transmission."""

    class_type: type = actuator_linear_linkage.DelayedLinearFourBarRevoluteActuator


@configclass
class DelayedFastLinearThreeBarRevoluteActuatorCfg(FastLinearThreeBarRevoluteActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed dynamics-only Type 1A transmission."""

    class_type: type = actuator_linear_linkage.DelayedFastLinearThreeBarRevoluteActuator


@configclass
class DelayedFastLinearFourBarRevoluteActuatorCfg(FastLinearFourBarRevoluteActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed dynamics-only Type 1B transmission."""

    class_type: type = actuator_linear_linkage.DelayedFastLinearFourBarRevoluteActuator


@configclass
class DelayedDualLinearPitchRollActuatorCfg(DualLinearPitchRollActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed Type 2 transmission."""

    class_type: type = actuator_parallel_transmission.DelayedDualLinearPitchRollActuator


@configclass
class DelayedDualRotaryCrankPitchRollActuatorCfg(DualRotaryCrankPitchRollActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed Type 3 transmission."""

    class_type: type = actuator_parallel_transmission.DelayedDualRotaryCrankPitchRollActuator


@configclass
class DelayedFastDualLinearPitchRollActuatorCfg(FastDualLinearPitchRollActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed dynamics-only Type 2 transmission."""

    class_type: type = actuator_parallel_transmission_fast.DelayedFastDualLinearPitchRollActuator


@configclass
class DelayedFastDualRotaryCrankPitchRollActuatorCfg(FastDualRotaryCrankPitchRollActuatorCfg, _DelayedActuatorCfg):
    """Configuration for a delayed dynamics-only Type 3 transmission."""

    class_type: type = actuator_parallel_transmission_fast.DelayedFastDualRotaryCrankPitchRollActuator
