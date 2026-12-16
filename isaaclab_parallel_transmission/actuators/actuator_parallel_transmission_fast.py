# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.string as string_utils
from isaaclab.actuators.actuator_base import ActuatorBase
from isaaclab.utils.types import ArticulationActions

from .actuator_parallel_transmission import (
    _apply_pd_gain,
    _DelayedTransmissionActuator,
    _make_matrix,
    _make_pd_gain,
    _matrix_2x2_diagnostics,
    _matrix_2x2_terms,
    _resolve_model_joint_names,
    _solve_2x2_effort,
    _validate_jacobian_thresholds,
    _validate_sign_vector,
    _validate_vector_non_negative,
    _validate_vector_positive,
)
from .transmission_feedback import _DriveFeedbackMixin

if TYPE_CHECKING:
    from .actuator_parallel_transmission_cfg import (
        FastDualLinearPitchRollActuatorCfg,
        FastDualRotaryCrankPitchRollActuatorCfg,
    )


_EPS = 1.0e-8


def _make_vector(
    value,
    *,
    length: int,
    device: str,
    default: float | None = None,
) -> torch.Tensor:
    if value is None:
        if default is None:
            raise ValueError("Expected a value, but received None.")
        return torch.full((length,), float(default), device=device)

    tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
    if tensor.ndim == 0:
        tensor = tensor.repeat(length)
    tensor = tensor.reshape(-1)
    if tensor.numel() != length:
        raise ValueError(f"Expected {length} values, got {tensor.numel()}.")
    return tensor


def _make_pair_limits(
    value,
    *,
    name: str,
    device: str,
    default_min: float,
    default_max: float,
    allow_scalar: bool = False,
) -> torch.Tensor:
    if value is None:
        return torch.tensor(
            [[default_min, default_max], [default_min, default_max]], device=device, dtype=torch.float32
        )

    tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
    if allow_scalar and tensor.ndim == 0:
        limits = torch.stack((-tensor.repeat(2), tensor.repeat(2)), dim=-1)
    elif tensor.shape == (2, 2):
        limits = tensor
    else:
        expected = "a scalar or shape (2, 2)" if allow_scalar else "shape (2, 2)"
        raise ValueError(f"{name} must be {expected}, got {tuple(tensor.shape)}.")
    if torch.any(limits[:, 0] > limits[:, 1]):
        raise ValueError(f"{name} minimum must be less than or equal to limit maximum.")
    return limits


def _make_output_limits(pitch_limit, roll_limit, *, device: str) -> torch.Tensor:
    limits = []
    for name, value in (("pitch_limit", pitch_limit), ("roll_limit", roll_limit)):
        if value is None:
            limits.append(torch.tensor([-torch.inf, torch.inf], device=device))
            continue
        tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
        if tensor.shape != (2,):
            raise ValueError(f"{name} must be shape (2,), got {tuple(tensor.shape)}.")
        if tensor[0] > tensor[1]:
            raise ValueError(f"{name} minimum must be less than or equal to limit maximum.")
        limits.append(tensor)
    return torch.stack(limits)


def _make_named_vector(
    value,
    *,
    name: str,
    joint_names: Sequence[str],
    device: str,
    default: float = 0.0,
) -> torch.Tensor:
    if value is None:
        return torch.full((len(joint_names),), float(default), device=device)
    if isinstance(value, (float, int)):
        return torch.full((len(joint_names),), float(value), device=device)
    if isinstance(value, dict):
        vector = torch.full((len(joint_names),), float(default), device=device)
        indices, _, values = string_utils.resolve_matching_names_values(value, list(joint_names))
        vector[indices] = torch.tensor(values, dtype=torch.float32, device=device)
        return vector
    try:
        return _make_vector(value, length=len(joint_names), device=device, default=default)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be scalar, dict, or length {len(joint_names)}.") from exc


def _normalize(vector: torch.Tensor, *, name: str) -> torch.Tensor:
    norm = torch.sqrt(torch.sum(vector * vector, dim=-1, keepdim=True))
    if torch.any(norm <= _EPS):
        raise ValueError(f"{name} must contain non-zero vectors.")
    return vector / norm


def _validate_rotation_matrix(name: str, matrix: torch.Tensor) -> None:
    identity = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
    if not torch.allclose(matrix.T @ matrix, identity, atol=1.0e-4, rtol=1.0e-4):
        raise ValueError(f"{name} must be an orthonormal rotation matrix.")
    determinant = (
        matrix[0, 0] * (matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1])
        - matrix[0, 1] * (matrix[1, 0] * matrix[2, 2] - matrix[1, 2] * matrix[2, 0])
        + matrix[0, 2] * (matrix[1, 0] * matrix[2, 1] - matrix[1, 1] * matrix[2, 0])
    )
    if not torch.allclose(determinant, torch.ones_like(determinant), atol=1.0e-4, rtol=1.0e-4):
        raise ValueError(f"{name} must be a right-handed rotation matrix.")


def _matvec_2x2(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return torch.bmm(matrix, vector.unsqueeze(-1)).squeeze(-1)


def _transpose_matvec_2x2(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return torch.bmm(matrix.transpose(1, 2), vector.unsqueeze(-1)).squeeze(-1)


class _FastPitchRollKinematics:
    """Allocation-light model-coordinate FK from physical Isaac-zero geometry for two foot points."""

    def __init__(self, cfg, *, device: str):
        order = list(cfg.kinematic_joint_order)
        if sorted(order) != ["pitch", "roll"]:
            raise ValueError("kinematic_joint_order must contain exactly 'pitch' and 'roll'.")
        self._first_model_index = 0 if order[0] == "pitch" else 1
        self._first_is_pitch = self._first_model_index == 0
        self._joint_sign = _make_vector(cfg.joint_sign, length=2, device=device)
        self._joint_position_offset = _make_vector(cfg.joint_position_offset, length=2, device=device)

        axes = _normalize(_make_matrix(cfg.joint_axes, shape=(2, 3), device=device), name="joint_axes")
        origins = _make_matrix(cfg.joint_positions, shape=(2, 3), device=device)
        self._axis_0 = axes[0]
        self._axis_1 = axes[1]
        self._origin_0 = origins[0]
        self._origin_1 = origins[1]

        self._origin_delta = self._origin_1 - self._origin_0
        self._axis_0_cross_origin_delta = torch.cross(self._axis_0, self._origin_delta, dim=-1)
        self._axis_0_dot_origin_delta = torch.sum(self._axis_0 * self._origin_delta)
        self._axis_0_cross_axis_1 = torch.cross(self._axis_0, self._axis_1, dim=-1)
        self._axis_0_dot_axis_1 = torch.sum(self._axis_0 * self._axis_1)

        self._foot_frame_position = torch.as_tensor(
            cfg.foot_frame_position, device=device, dtype=torch.float32
        ).reshape(3)
        if cfg.foot_frame_orientation is None:
            self._foot_frame_orientation = torch.eye(3, device=device)
        else:
            self._foot_frame_orientation = _make_matrix(cfg.foot_frame_orientation, shape=(3, 3), device=device)
            _validate_rotation_matrix("foot_frame_orientation", self._foot_frame_orientation)

        self._point_relative_to_origin_1: torch.Tensor | None = None
        self._axis_1_cross_point_relative: torch.Tensor | None = None
        self._axis_1_dot_point_relative: torch.Tensor | None = None

    def set_local_points(self, local_points: torch.Tensor) -> None:
        points_zero = self._foot_frame_position.unsqueeze(0) + local_points @ self._foot_frame_orientation.T
        point_relative = points_zero - self._origin_1.unsqueeze(0)
        axis_1 = self._axis_1.unsqueeze(0).expand_as(point_relative)
        self._point_relative_to_origin_1 = point_relative
        self._axis_1_cross_point_relative = torch.cross(axis_1, point_relative, dim=-1)
        self._axis_1_dot_point_relative = torch.sum(axis_1 * point_relative, dim=-1, keepdim=True)

    def compute(self, q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._point_relative_to_origin_1 is None:
            raise RuntimeError("Foot points must be configured before computing kinematics.")

        # Preserve the physical USD axes/home pose while accepting model-coordinate inputs.
        q_physical = (q_model - self._joint_position_offset) * self._joint_sign
        q_0 = q_physical[:, self._first_model_index]
        q_1 = q_physical[:, 1 - self._first_model_index]
        sin_0 = torch.sin(q_0).unsqueeze(-1)
        cos_0 = torch.cos(q_0).unsqueeze(-1)
        one_minus_cos_0 = 1.0 - cos_0
        sin_1 = torch.sin(q_1).view(-1, 1, 1)
        cos_1 = torch.cos(q_1).view(-1, 1, 1)

        point_relative = self._point_relative_to_origin_1.unsqueeze(0)
        point_in_first_parent = self._origin_1.view(1, 1, 3) + (
            point_relative * cos_1
            + self._axis_1_cross_point_relative.unsqueeze(0) * sin_1
            + self._axis_1.view(1, 1, 3) * self._axis_1_dot_point_relative.unsqueeze(0) * (1.0 - cos_1)
        )
        point_relative_to_origin_0 = point_in_first_parent - self._origin_0.view(1, 1, 3)
        axis_0 = self._axis_0.view(1, 1, 3).expand_as(point_relative_to_origin_0)
        points = self._origin_0.view(1, 1, 3) + (
            point_relative_to_origin_0 * cos_0.unsqueeze(1)
            + torch.cross(axis_0, point_relative_to_origin_0, dim=-1) * sin_0.unsqueeze(1)
            + axis_0
            * torch.sum(axis_0 * point_relative_to_origin_0, dim=-1, keepdim=True)
            * one_minus_cos_0.unsqueeze(1)
        )

        origin_1_world = self._origin_0.unsqueeze(0) + (
            self._origin_delta.unsqueeze(0) * cos_0
            + self._axis_0_cross_origin_delta.unsqueeze(0) * sin_0
            + self._axis_0.unsqueeze(0) * self._axis_0_dot_origin_delta * one_minus_cos_0
        )
        axis_1_world = (
            self._axis_1.unsqueeze(0) * cos_0
            + self._axis_0_cross_axis_1.unsqueeze(0) * sin_0
            + self._axis_0.unsqueeze(0) * self._axis_0_dot_axis_1 * one_minus_cos_0
        )
        jacobian_0 = torch.cross(
            self._axis_0.view(1, 1, 3).expand_as(points),
            points - self._origin_0.view(1, 1, 3),
            dim=-1,
        )
        jacobian_1 = torch.cross(
            axis_1_world.unsqueeze(1).expand_as(points), points - origin_1_world.unsqueeze(1), dim=-1
        )
        jacobian_0 = jacobian_0 * self._joint_sign[self._first_model_index]
        jacobian_1 = jacobian_1 * self._joint_sign[1 - self._first_model_index]
        if self._first_is_pitch:
            return points, jacobian_0, jacobian_1
        return points, jacobian_1, jacobian_0


class _FastPitchRollTransmissionActuator(_DriveFeedbackMixin, ActuatorBase):
    cfg: FastDualLinearPitchRollActuatorCfg | FastDualRotaryCrankPitchRollActuatorCfg

    def __init__(self, cfg, *args, **kwargs):
        inherited_stiffness_cfg = cfg.stiffness
        inherited_damping_cfg = cfg.damping
        output_torque_limit = cfg.output_torque_limit
        super().__init__(cfg.replace(stiffness=0.0, damping=0.0), *args, **kwargs)

        if self.num_joints != 2:
            raise ValueError(f"{self.__class__.__name__} requires exactly two output joints, got {self.num_joints}.")

        model_joint_names = _resolve_model_joint_names(self.joint_names, cfg.output_joint_names)
        self.model_joint_names = tuple(model_joint_names)
        group_to_model = [self.joint_names.index(name) for name in self.model_joint_names]
        self._swap_joint_order = group_to_model == [1, 0]
        if group_to_model not in ([0, 1], [1, 0]):
            raise ValueError("output_joint_names must define a two-joint permutation.")

        self._joint_sign = _make_vector(cfg.joint_sign, length=2, device=self._device)
        _validate_sign_vector("joint_sign", self._joint_sign)
        self._joint_position_offset = _make_vector(cfg.joint_position_offset, length=2, device=self._device)
        self.output_position_limit = _make_output_limits(cfg.pitch_limit, cfg.roll_limit, device=self._device)
        physical_limit_endpoints = (
            self.output_position_limit - self._joint_position_offset[:, None]
        ) * self._joint_sign[:, None]
        physical_limits_model_order = torch.sort(physical_limit_endpoints, dim=-1).values
        self.joint_position_limit_overrides_sim = (
            physical_limits_model_order.flip(0) if self._swap_joint_order else physical_limits_model_order
        )
        self.joint_position_limit_overrides_sim_by_name = {
            name: physical_limits_model_order[index] for index, name in enumerate(self.model_joint_names)
        }
        self._kinematics = _FastPitchRollKinematics(cfg, device=self._device)

        inherited_stiffness = _make_named_vector(
            inherited_stiffness_cfg,
            name="stiffness",
            joint_names=self.joint_names,
            device=self._device,
        )
        inherited_damping = _make_named_vector(
            inherited_damping_cfg,
            name="damping",
            joint_names=self.joint_names,
            device=self._device,
        )
        _validate_vector_non_negative("stiffness", inherited_stiffness)
        _validate_vector_non_negative("damping", inherited_damping)
        if torch.any(inherited_stiffness > 0.0) or torch.any(inherited_damping > 0.0):
            warnings.warn(
                "Fast parallel-transmission actuator inherited stiffness/damping are ignored; use actuator-space "
                "gains or output_joint_stiffness/output_joint_damping.",
                UserWarning,
                stacklevel=2,
            )
        self.stiffness.zero_()
        self.damping.zero_()

        self.output_joint_stiffness = _make_named_vector(
            cfg.output_joint_stiffness,
            name="output_joint_stiffness",
            joint_names=model_joint_names,
            device=self._device,
        )
        self.output_joint_damping = _make_named_vector(
            cfg.output_joint_damping,
            name="output_joint_damping",
            joint_names=model_joint_names,
            device=self._device,
        )
        _validate_vector_non_negative("output_joint_stiffness", self.output_joint_stiffness)
        _validate_vector_non_negative("output_joint_damping", self.output_joint_damping)

        self.jacobian_det_min = float(cfg.jacobian_det_min)
        self.jacobian_cond_max = float(cfg.jacobian_cond_max)
        _validate_jacobian_thresholds(self.jacobian_det_min, self.jacobian_cond_max)

        if output_torque_limit is not None:
            effort_limit_model = _make_vector(output_torque_limit, length=2, device=self._device)
            _validate_vector_non_negative("output_torque_limit", effort_limit_model)
            effort_limit_group = effort_limit_model.flip(-1) if self._swap_joint_order else effort_limit_model
            self.effort_limit = effort_limit_group.unsqueeze(0).expand(self._num_envs, 2)
        self._negative_effort_limit = -self.effort_limit

    def reset(self, env_ids: Sequence[int]):
        if self._drive_feedback is not None:
            self._drive_feedback.reset(env_ids)

    def _to_model_order(self, value: torch.Tensor) -> torch.Tensor:
        return value.flip(-1) if self._swap_joint_order else value

    def _from_model_order(self, value: torch.Tensor) -> torch.Tensor:
        return value.flip(-1) if self._swap_joint_order else value

    def _to_model_position(self, joint_pos: torch.Tensor) -> torch.Tensor:
        return self._to_model_order(joint_pos) * self._joint_sign + self._joint_position_offset

    def _to_model_velocity(self, joint_vel: torch.Tensor) -> torch.Tensor:
        return self._to_model_order(joint_vel) * self._joint_sign

    def _to_model_effort(self, joint_effort: torch.Tensor) -> torch.Tensor:
        return self._to_model_order(joint_effort) * self._joint_sign

    def _from_model_effort(self, model_effort: torch.Tensor) -> torch.Tensor:
        return self._from_model_order(model_effort * self._joint_sign)

    def _clamp_model_position(self, q_model: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(q_model, self.output_position_limit[:, 1]), self.output_position_limit[:, 0])

    def _joint_position_command_or_current(self, command: torch.Tensor | None, q_model: torch.Tensor) -> torch.Tensor:
        if command is None:
            return q_model
        return self._clamp_model_position(self._to_model_position(command.to(device=self._device, dtype=q_model.dtype)))

    def _joint_velocity_command_or_zero(self, command: torch.Tensor | None, q_model: torch.Tensor) -> torch.Tensor:
        if command is None:
            return torch.zeros_like(q_model)
        return self._to_model_velocity(command.to(device=self._device, dtype=q_model.dtype))

    def _command_or_zeros(self, command: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
        if command is None:
            return torch.zeros_like(like)
        return command.to(device=self._device, dtype=like.dtype)

    def _compute_output_joint_pd_effort(
        self,
        control_action: ArticulationActions,
        q_model: torch.Tensor,
        qd_model: torch.Tensor,
    ) -> torch.Tensor:
        q_command = self._joint_position_command_or_current(control_action.joint_positions, q_model)
        qd_command = self._joint_velocity_command_or_zero(control_action.joint_velocities, q_model)
        if control_action.joint_efforts is None:
            feedforward = torch.zeros_like(q_model)
        else:
            feedforward = self._to_model_effort(
                control_action.joint_efforts.to(device=self._device, dtype=q_model.dtype)
            )
        return (
            self.output_joint_stiffness * (q_command - q_model)
            + self.output_joint_damping * (qd_command - qd_model)
            + feedforward
        )

    def _solve_actuator_effort(self, transmission_jacobian: torch.Tensor, output_effort: torch.Tensor) -> torch.Tensor:
        # Match the full model's per-environment direct solve and Moore-Penrose fallback,
        # without retaining Jacobian diagnostics or an effort-chain telemetry cache.
        matrix = transmission_jacobian.transpose(-1, -2)
        terms = _matrix_2x2_terms(matrix)
        determinant, condition = _matrix_2x2_diagnostics(terms, matrix.dtype)
        singular = (~torch.isfinite(determinant)) | (~torch.isfinite(condition))
        if self.jacobian_det_min > 0.0:
            singular = singular | (determinant.abs() < self.jacobian_det_min)
        if self.jacobian_cond_max < float("inf"):
            singular = singular | (condition > self.jacobian_cond_max)
        return _solve_2x2_effort(matrix, output_effort, singular, terms)

    def _apply_actuator_friction(self, effort: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """Extension point for opt-in drive friction; base models have no software loss."""
        return effort

    def _compute_drive_effort(self, action, q_model, qd_model, position, velocity, jacobian):
        return self._control_function(action, q_model, qd_model, position, velocity, jacobian)

    def _finalize_effort(
        self, control_action: ArticulationActions, transmission_jacobian: torch.Tensor, actuator_effort: torch.Tensor
    ) -> ArticulationActions:
        self.computed_effort.copy_(
            self._from_model_effort(_transpose_matvec_2x2(transmission_jacobian, actuator_effort))
        )
        torch.clamp(
            self.computed_effort,
            min=self._negative_effort_limit,
            max=self.effort_limit,
            out=self.applied_effort,
        )
        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort
        return control_action


class FastDualLinearPitchRollActuator(_FastPitchRollTransmissionActuator):
    """High-throughput dual linear pitch/roll transmission without display or diagnostic state."""

    cfg: FastDualLinearPitchRollActuatorCfg

    def __init__(self, cfg: FastDualLinearPitchRollActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.base_anchors = _make_matrix(cfg.base_anchors, shape=(2, 3), device=self._device)
        self.foot_anchors = _make_matrix(cfg.foot_anchors, shape=(2, 3), device=self._device)
        self._kinematics.set_local_points(self.foot_anchors)
        self.length_limit = _make_pair_limits(
            cfg.length_limit,
            name="length_limit",
            device=self._device,
            default_min=0.0,
            default_max=float("inf"),
        )
        finite_lower = torch.isfinite(self.length_limit[:, 0])
        if torch.any(self.length_limit[finite_lower, 0] < 0.0):
            raise ValueError("length_limit lower bounds must be non-negative.")
        self.linear_velocity_limit = _make_vector(
            cfg.linear_velocity_limit, length=2, device=self._device, default=float("inf")
        )
        self.force_limit = _make_vector(cfg.force_limit, length=2, device=self._device, default=float("inf"))
        self.linear_stiffness = _make_pd_gain(cfg.linear_stiffness, name="linear_stiffness", device=self._device)
        self.linear_damping = _make_pd_gain(cfg.linear_damping, name="linear_damping", device=self._device)
        _validate_vector_non_negative("linear_velocity_limit", self.linear_velocity_limit)
        _validate_vector_non_negative("force_limit", self.force_limit)
        self._negative_force_limit = -self.force_limit

        control_functions = {
            "linear_position": self._linear_position_control,
            "stretch_diff": self._stretch_diff_control,
            "joint_position": self._joint_position_control,
            "output_joint_position": self._output_joint_position_control,
            "joint_effort": self._joint_effort_control,
        }
        try:
            self._control_function = control_functions[cfg.command_mode]
        except KeyError as exc:
            raise ValueError(f"Unsupported linear transmission command mode: {cfg.command_mode}.") from exc
        self._initialize_drive_feedback("linear")

    def _compute_linear_kinematics(self, q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        points, point_jacobian_pitch, point_jacobian_roll = self._kinematics.compute(q_model)
        delta = points - self.base_anchors.unsqueeze(0)
        lengths = torch.sqrt(torch.sum(delta * delta, dim=-1)).clamp_min(_EPS)
        unit = delta / lengths.unsqueeze(-1)
        jacobian_pitch = torch.sum(unit * point_jacobian_pitch, dim=-1)
        jacobian_roll = torch.sum(unit * point_jacobian_roll, dim=-1)
        return lengths, torch.stack((jacobian_pitch, jacobian_roll), dim=-1)

    def compute_control_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return feedback in the coordinate space selected by ``command_mode``.

        Output-joint command modes return the input articulation state directly. Linear
        command modes return physical actuator lengths and optional length rates;
        ``stretch_diff`` does not change the feedback coordinates to ``[stretch, difference]``.
        This method does not retain telemetry or diagnostic state.
        """

        if self.cfg.command_mode in ("joint_position", "output_joint_position", "joint_effort"):
            return joint_pos, joint_vel
        q_model = self._to_model_position(joint_pos)
        position, jacobian = self._compute_linear_kinematics(q_model)
        if joint_vel is None:
            return position, None
        velocity = _matvec_2x2(jacobian, self._to_model_velocity(joint_vel))
        return position, velocity

    def _linear_position_control(self, action, q_model, qd_model, lengths, length_rates, jacobian):
        length_command = (
            lengths
            if action.joint_positions is None
            else action.joint_positions.to(device=self._device, dtype=lengths.dtype)
        )
        velocity_command = self._command_or_zeros(action.joint_velocities, lengths)
        feedforward = self._command_or_zeros(action.joint_efforts, lengths)
        length_command = torch.maximum(torch.minimum(length_command, self.length_limit[:, 1]), self.length_limit[:, 0])
        velocity_command = torch.clamp(
            velocity_command, min=-self.linear_velocity_limit, max=self.linear_velocity_limit
        )
        return (
            _apply_pd_gain(self.linear_stiffness, length_command - lengths)
            + _apply_pd_gain(self.linear_damping, velocity_command - length_rates)
            + feedforward
        )

    def _stretch_diff_control(self, action, q_model, qd_model, lengths, length_rates, jacobian):
        if action.joint_positions is None:
            length_command = lengths
        else:
            command = action.joint_positions.to(device=self._device, dtype=lengths.dtype)
            length_command = torch.stack((command[:, 0] + command[:, 1], command[:, 0] - command[:, 1]), dim=-1)
        if action.joint_velocities is None:
            velocity_command = torch.zeros_like(lengths)
        else:
            command = action.joint_velocities.to(device=self._device, dtype=lengths.dtype)
            velocity_command = torch.stack((command[:, 0] + command[:, 1], command[:, 0] - command[:, 1]), dim=-1)
        feedforward = self._command_or_zeros(action.joint_efforts, lengths)
        length_command = torch.maximum(torch.minimum(length_command, self.length_limit[:, 1]), self.length_limit[:, 0])
        velocity_command = torch.clamp(
            velocity_command, min=-self.linear_velocity_limit, max=self.linear_velocity_limit
        )
        return (
            _apply_pd_gain(self.linear_stiffness, length_command - lengths)
            + _apply_pd_gain(self.linear_damping, velocity_command - length_rates)
            + feedforward
        )

    def _joint_position_control(self, action, q_model, qd_model, lengths, length_rates, jacobian):
        q_command = self._joint_position_command_or_current(action.joint_positions, q_model)
        qd_command = self._joint_velocity_command_or_zero(action.joint_velocities, q_model)
        length_command, command_jacobian = self._compute_linear_kinematics(q_command)
        velocity_command = _matvec_2x2(command_jacobian, qd_command)
        feedforward = self._command_or_zeros(action.joint_efforts, lengths)
        length_command = torch.maximum(torch.minimum(length_command, self.length_limit[:, 1]), self.length_limit[:, 0])
        velocity_command = torch.clamp(
            velocity_command, min=-self.linear_velocity_limit, max=self.linear_velocity_limit
        )
        return (
            _apply_pd_gain(self.linear_stiffness, length_command - lengths)
            + _apply_pd_gain(self.linear_damping, velocity_command - length_rates)
            + feedforward
        )

    def _output_joint_position_control(self, action, q_model, qd_model, lengths, length_rates, jacobian):
        return self._solve_actuator_effort(jacobian, self._compute_output_joint_pd_effort(action, q_model, qd_model))

    def _joint_effort_control(self, action, q_model, qd_model, lengths, length_rates, jacobian):
        if action.joint_efforts is None:
            output_effort = torch.zeros_like(q_model)
        else:
            output_effort = self._to_model_effort(action.joint_efforts.to(device=self._device, dtype=q_model.dtype))
        return self._solve_actuator_effort(jacobian, output_effort)

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        *,
        drive_position: torch.Tensor | None = None,
        drive_velocity: torch.Tensor | None = None,
    ) -> ArticulationActions:
        q_model = self._to_model_position(joint_pos)
        qd_model = self._to_model_velocity(joint_vel)
        lengths, jacobian = self._compute_linear_kinematics(q_model)
        length_rates = _matvec_2x2(jacobian, qd_model)
        force = self._compute_effort_with_feedback(
            control_action,
            q_model,
            qd_model,
            lengths,
            length_rates,
            jacobian,
            drive_position=drive_position,
            drive_velocity=drive_velocity,
        )
        force = torch.clamp(force, min=self._negative_force_limit, max=self.force_limit)
        force = self._apply_actuator_friction(force, length_rates)
        return self._finalize_effort(control_action, jacobian, force)


class FastDualRotaryCrankPitchRollActuator(_FastPitchRollTransmissionActuator):
    """High-throughput dual rotary-crank transmission without display or diagnostic state."""

    cfg: FastDualRotaryCrankPitchRollActuatorCfg

    def __init__(self, cfg: FastDualRotaryCrankPitchRollActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.foot_anchors = _make_matrix(cfg.foot_anchors, shape=(2, 3), device=self._device)
        self._kinematics.set_local_points(self.foot_anchors)
        self.motor_centers = _make_matrix(cfg.motor_centers, shape=(2, 3), device=self._device)
        self.crank_y_axes = _normalize(
            _make_matrix(cfg.crank_y_axes, shape=(2, 3), device=self._device), name="crank_y_axes"
        )
        self.crank_z_axes = _normalize(
            _make_matrix(cfg.crank_z_axes, shape=(2, 3), device=self._device), name="crank_z_axes"
        )
        if torch.any(torch.abs(torch.sum(self.crank_y_axes * self.crank_z_axes, dim=-1)) > 1.0e-4):
            raise ValueError("crank_y_axes and crank_z_axes must be orthogonal for each motor.")

        self.crank_radius = _make_vector(cfg.crank_radius, length=2, device=self._device)
        self.rod_length = _make_vector(cfg.rod_length, length=2, device=self._device)
        self.motor_phase_offset = _make_vector(cfg.motor_phase_offset, length=2, device=self._device, default=0.0)
        self.branch_sign = _make_vector(cfg.branch_sign, length=2, device=self._device, default=1.0)
        self.motor_sign = _make_vector(cfg.motor_sign, length=2, device=self._device, default=1.0)
        _validate_vector_positive("crank_radius", self.crank_radius)
        _validate_vector_positive("rod_length", self.rod_length)
        _validate_sign_vector("branch_sign", self.branch_sign)
        _validate_sign_vector("motor_sign", self.motor_sign)

        self.motor_position_limit = _make_pair_limits(
            cfg.motor_position_limit,
            name="motor_position_limit",
            device=self._device,
            default_min=-float("inf"),
            default_max=float("inf"),
            allow_scalar=True,
        )
        self.motor_velocity_limit = _make_vector(
            cfg.motor_velocity_limit, length=2, device=self._device, default=float("inf")
        )
        self.motor_torque_limit = _make_vector(
            cfg.motor_torque_limit, length=2, device=self._device, default=float("inf")
        )
        self.motor_stiffness = _make_pd_gain(cfg.motor_stiffness, name="motor_stiffness", device=self._device)
        self.motor_damping = _make_pd_gain(cfg.motor_damping, name="motor_damping", device=self._device)
        _validate_vector_non_negative("motor_velocity_limit", self.motor_velocity_limit)
        _validate_vector_non_negative("motor_torque_limit", self.motor_torque_limit)
        self._negative_motor_torque_limit = -self.motor_torque_limit
        self.constraint_phi_min = float(cfg.constraint_phi_min)
        if not 0.0 < self.constraint_phi_min < float("inf"):
            raise ValueError("constraint_phi_min must be finite and positive.")

        control_functions = {
            "motor_position": self._motor_position_control,
            "joint_position": self._joint_position_control,
            "output_joint_position": self._output_joint_position_control,
            "motor_effort": self._motor_effort_control,
            "joint_effort": self._joint_effort_control,
        }
        try:
            self._control_function = control_functions[cfg.command_mode]
        except KeyError as exc:
            raise ValueError(f"Unsupported rotary crank transmission command mode: {cfg.command_mode}.") from exc
        self._initialize_drive_feedback("rotary")

    def _compute_crank_pin(self, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sin_phi = torch.sin(phi).unsqueeze(-1)
        cos_phi = torch.cos(phi).unsqueeze(-1)
        radius = self.crank_radius.view(1, 2, 1)
        crank_pin = self.motor_centers.unsqueeze(0) + radius * (
            -sin_phi * self.crank_y_axes.unsqueeze(0) + cos_phi * self.crank_z_axes.unsqueeze(0)
        )
        derivative = radius * (-cos_phi * self.crank_y_axes.unsqueeze(0) - sin_phi * self.crank_z_axes.unsqueeze(0))
        return crank_pin, derivative

    def _compute_motor_kinematics(self, q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        points, point_jacobian_pitch, point_jacobian_roll = self._kinematics.compute(q_model)
        delta = self.motor_centers.unsqueeze(0) - points
        radius = self.crank_radius.unsqueeze(0)
        a = -2.0 * radius * torch.sum(delta * self.crank_y_axes.unsqueeze(0), dim=-1)
        b = 2.0 * radius * torch.sum(delta * self.crank_z_axes.unsqueeze(0), dim=-1)
        c = self.rod_length.unsqueeze(0) ** 2 - torch.sum(delta * delta, dim=-1) - radius**2
        amplitude = torch.sqrt(a * a + b * b)
        safe_amplitude = amplitude.clamp_min(torch.finfo(q_model.dtype).tiny)
        ratio = torch.clamp(c / safe_amplitude, -1.0, 1.0)
        phi = torch.atan2(a, b) + self.branch_sign.unsqueeze(0) * torch.acos(ratio)
        motor_position = (phi - self.motor_phase_offset.unsqueeze(0)) / self.motor_sign.unsqueeze(0)

        crank_pin, crank_derivative = self._compute_crank_pin(phi)
        rod_vector = crank_pin - points
        numerator_pitch = torch.sum(rod_vector * point_jacobian_pitch, dim=-1)
        numerator_roll = torch.sum(rod_vector * point_jacobian_roll, dim=-1)
        denominator = self.motor_sign.unsqueeze(0) * torch.sum(rod_vector * crank_derivative, dim=-1)
        reachability_margin = amplitude - torch.abs(c)
        delta_squared = torch.sum(delta * delta, dim=-1)
        geometry_scale_squared = torch.maximum(
            delta_squared,
            torch.maximum(self.rod_length.unsqueeze(0) ** 2, radius**2),
        ).clamp_min(torch.finfo(q_model.dtype).tiny)
        reachability_tolerance = 16.0 * torch.finfo(q_model.dtype).eps * geometry_scale_squared
        invalid_geometry = (reachability_margin < -reachability_tolerance) | (
            denominator.abs() < self.constraint_phi_min
        )
        denominator_sign = torch.where(denominator >= 0.0, 1.0, -1.0)
        denominator = denominator_sign * torch.clamp(denominator.abs(), min=self.constraint_phi_min)
        motor_jacobian = torch.stack((numerator_pitch, numerator_roll), dim=-1) / denominator.unsqueeze(-1)
        motor_jacobian = torch.where(invalid_geometry.unsqueeze(-1), torch.zeros_like(motor_jacobian), motor_jacobian)
        return motor_position, motor_jacobian

    def compute_control_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return feedback in the coordinate space selected by ``command_mode``.

        Output-joint command modes return the input articulation state directly. Motor
        command modes return virtual motor angles and optional motor rates. This method
        does not retain telemetry or diagnostic state.
        """

        if self.cfg.command_mode in ("joint_position", "output_joint_position", "joint_effort"):
            return joint_pos, joint_vel
        q_model = self._to_model_position(joint_pos)
        position, jacobian = self._compute_motor_kinematics(q_model)
        if joint_vel is None:
            return position, None
        velocity = _matvec_2x2(jacobian, self._to_model_velocity(joint_vel))
        return position, velocity

    def _motor_position_control(self, action, q_model, qd_model, motor_position, motor_velocity, jacobian):
        position_command = (
            motor_position
            if action.joint_positions is None
            else action.joint_positions.to(device=self._device, dtype=motor_position.dtype)
        )
        velocity_command = self._command_or_zeros(action.joint_velocities, motor_position)
        feedforward = self._command_or_zeros(action.joint_efforts, motor_position)
        position_command = torch.maximum(
            torch.minimum(position_command, self.motor_position_limit[:, 1]), self.motor_position_limit[:, 0]
        )
        velocity_command = torch.clamp(velocity_command, min=-self.motor_velocity_limit, max=self.motor_velocity_limit)
        return (
            _apply_pd_gain(self.motor_stiffness, position_command - motor_position)
            + _apply_pd_gain(self.motor_damping, velocity_command - motor_velocity)
            + feedforward
        )

    def _joint_position_control(self, action, q_model, qd_model, motor_position, motor_velocity, jacobian):
        q_command = self._joint_position_command_or_current(action.joint_positions, q_model)
        qd_command = self._joint_velocity_command_or_zero(action.joint_velocities, q_model)
        position_command, command_jacobian = self._compute_motor_kinematics(q_command)
        velocity_command = _matvec_2x2(command_jacobian, qd_command)
        feedforward = self._command_or_zeros(action.joint_efforts, motor_position)
        position_command = torch.maximum(
            torch.minimum(position_command, self.motor_position_limit[:, 1]), self.motor_position_limit[:, 0]
        )
        velocity_command = torch.clamp(velocity_command, min=-self.motor_velocity_limit, max=self.motor_velocity_limit)
        return (
            _apply_pd_gain(self.motor_stiffness, position_command - motor_position)
            + _apply_pd_gain(self.motor_damping, velocity_command - motor_velocity)
            + feedforward
        )

    def _output_joint_position_control(self, action, q_model, qd_model, motor_position, motor_velocity, jacobian):
        return self._solve_actuator_effort(jacobian, self._compute_output_joint_pd_effort(action, q_model, qd_model))

    def _motor_effort_control(self, action, q_model, qd_model, motor_position, motor_velocity, jacobian):
        return self._command_or_zeros(action.joint_efforts, motor_position)

    def _joint_effort_control(self, action, q_model, qd_model, motor_position, motor_velocity, jacobian):
        if action.joint_efforts is None:
            output_effort = torch.zeros_like(q_model)
        else:
            output_effort = self._to_model_effort(action.joint_efforts.to(device=self._device, dtype=q_model.dtype))
        return self._solve_actuator_effort(jacobian, output_effort)

    def compute(
        self,
        control_action: ArticulationActions,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        *,
        drive_position: torch.Tensor | None = None,
        drive_velocity: torch.Tensor | None = None,
    ) -> ArticulationActions:
        q_model = self._to_model_position(joint_pos)
        qd_model = self._to_model_velocity(joint_vel)
        motor_position, jacobian = self._compute_motor_kinematics(q_model)
        motor_velocity = _matvec_2x2(jacobian, qd_model)
        motor_torque = self._compute_effort_with_feedback(
            control_action,
            q_model,
            qd_model,
            motor_position,
            motor_velocity,
            jacobian,
            drive_position=drive_position,
            drive_velocity=drive_velocity,
        )
        motor_torque = torch.clamp(motor_torque, min=self._negative_motor_torque_limit, max=self.motor_torque_limit)
        motor_torque = self._apply_actuator_friction(motor_torque, motor_velocity)
        return self._finalize_effort(control_action, jacobian, motor_torque)


class DelayedFastDualLinearPitchRollActuator(_DelayedTransmissionActuator, FastDualLinearPitchRollActuator):
    """Dynamics-only Type 2 transmission with delayed commands."""


class DelayedFastDualRotaryCrankPitchRollActuator(_DelayedTransmissionActuator, FastDualRotaryCrankPitchRollActuator):
    """Dynamics-only Type 3 transmission with delayed commands."""
