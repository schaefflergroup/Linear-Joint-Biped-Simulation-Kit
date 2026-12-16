# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.string as string_utils
from isaaclab.actuators.actuator_base import ActuatorBase
from isaaclab.utils import DelayBuffer
from isaaclab.utils.types import ArticulationActions

from .actuator_pd import _ActuatorFrictionMixin
from .transmission_feedback import _DriveFeedbackMixin

if TYPE_CHECKING:
    from .actuator_parallel_transmission_cfg import (
        DualLinearPitchRollActuatorCfg,
        DualRotaryCrankPitchRollActuatorCfg,
        ParallelTransmissionDisplayJointTargetCfg,
    )


_EPS = 1.0e-8
_DISPLAY_IK_OBSERVABILITY_EPS = 1.0e-6
_DISPLAY_IK_POSITION_TOL = 1.0e-6
_DISPLAY_IK_DIRECTION_TOL = 1.0e-5
_DISPLAY_IK_DAMPING_SQUARED = 1.0e-4


class _DisplayJointWarnings:
    """Accumulate transient IK failures on-device and periodically report each target once."""

    def __init__(self, messages: list[str | None], *, num_envs: int, device: str, interval: int):
        if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
            raise ValueError("display_ik_warning_interval must be a positive integer.")
        self._messages = {index: message for index, message in enumerate(messages) if message is not None}
        self._pending = torch.zeros(num_envs, len(messages), dtype=torch.bool, device=device)
        self._interval = interval
        # Report invalid initial geometry immediately, then amortize host reads over the interval.
        self._remaining = 1

    def update(self, valid: torch.Tensor) -> None:
        if not self._messages:
            return
        self._pending.logical_or_(~valid)
        self._remaining -= 1
        if self._remaining > 0:
            return
        invalid = self._pending.any(dim=0).tolist()
        for index in tuple(self._messages):
            if invalid[index]:
                warnings.warn(self._messages.pop(index), UserWarning, stacklevel=3)
        self._pending.zero_()
        self._remaining = self._interval


def _matrix_2x2_terms(matrix: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Scaled 2x2 Gram terms, without a synchronizing CUDA SVD.

    Double precision prevents cancellation in the determinant near rank loss. Scaling avoids
    overflow/underflow while retaining the input dtype's pseudoinverse rank tolerance.
    """
    matrix = matrix.to(dtype=torch.float64)
    scale = matrix.abs().amax(dim=(-2, -1), keepdim=True)
    scale = torch.where(scale > 0.0, scale, 1.0)
    matrix = matrix / scale
    a, b = matrix[..., 0, :].unbind(-1)
    c, d = matrix[..., 1, :].unbind(-1)
    determinant = a * d - b * c
    gram_00 = a.square() + c.square()
    gram_01 = a * b + c * d
    gram_11 = b.square() + d.square()
    largest = 0.5 * (gram_00 + gram_11 + torch.hypot(gram_00 - gram_11, 2.0 * gram_01))
    return matrix, scale, determinant, largest, gram_00, gram_01, gram_11


def _matrix_2x2_diagnostics(terms: tuple[torch.Tensor, ...], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    _, scale, determinant, largest, _, _, _ = terms
    # sigma_min = abs(det) / sigma_max avoids subtracting nearly equal eigenvalues.
    condition = largest / determinant.abs()
    determinant = determinant * scale.squeeze(-1).squeeze(-1).square()
    return determinant.to(dtype=dtype), condition.to(dtype=dtype)


def _solve_2x2_effort(
    matrix: torch.Tensor,
    effort: torch.Tensor,
    singular: torch.Tensor,
    terms: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Direct solve with a fixed-shape Moore-Penrose fallback for only the selected outputs.

    A full-rank 2x2 pseudoinverse is its inverse. For numerical rank one, project A.T b onto
    the dominant eigenspace of A.T A. Rank zero returns zero. The cutoff matches torch.linalg.pinv:
    sigma_min <= 2 * eps(input dtype) * sigma_max. All selection stays on-device.
    """
    result = torch.linalg.solve_ex(matrix, effort.unsqueeze(-1), check_errors=False)
    solution = result.result.squeeze(-1)
    fallback = singular | (result.info != 0) | ~torch.isfinite(solution).all(dim=-1)

    scaled, scale, determinant, largest, gram_00, gram_01, gram_11 = terms
    a, b = scaled[..., 0, :].unbind(-1)
    c, d = scaled[..., 1, :].unbind(-1)
    rhs_0, rhs_1 = effort.to(dtype=scaled.dtype).unbind(-1)
    safe_determinant = torch.where(determinant != 0.0, determinant, 1.0)
    inverse_solution = torch.stack((d * rhs_0 - b * rhs_1, a * rhs_1 - c * rhs_0), dim=-1)
    inverse_solution = inverse_solution / safe_determinant.unsqueeze(-1)

    smallest = determinant.square() / torch.where(largest > 0.0, largest, 1.0)
    denominator = largest * (largest - smallest)
    denominator = torch.where(denominator > 0.0, denominator, 1.0)
    projected_0, projected_1 = a * rhs_0 + c * rhs_1, b * rhs_0 + d * rhs_1
    rank_one_solution = torch.stack(
        (
            (gram_00 - smallest) * projected_0 + gram_01 * projected_1,
            gram_01 * projected_0 + (gram_11 - smallest) * projected_1,
        ),
        dim=-1,
    ) / denominator.unsqueeze(-1)
    full_rank = determinant.abs() > (2.0 * torch.finfo(matrix.dtype).eps) * largest
    pseudoinverse_solution = torch.where(full_rank.unsqueeze(-1), inverse_solution, rank_one_solution)
    pseudoinverse_solution = (pseudoinverse_solution / scale.squeeze(-1)).to(dtype=matrix.dtype)
    return torch.where(fallback.unsqueeze(-1), pseudoinverse_solution, solution)


def _make_vector(
    value,
    *,
    length: int,
    device: str,
    default: float | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if value is None:
        if default is None:
            raise ValueError("Expected a value, but received None.")
        return torch.full((length,), float(default), device=device, dtype=dtype)

    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        tensor = tensor.repeat(length)
    tensor = tensor.reshape(-1)
    if tensor.numel() != length:
        raise ValueError(f"Expected {length} values, got {tensor.numel()}.")
    return tensor


def _make_matrix(value, *, shape: tuple[int, int], device: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {tuple(tensor.shape)}.")
    return tensor


def _make_pd_gain(value, *, name: str, device: str) -> torch.Tensor:
    """Parse independent branch gains or a coupled, symmetric positive-semidefinite gain."""
    gain = torch.as_tensor(0.0 if value is None else value, device=device, dtype=torch.float32)
    if gain.ndim == 0:
        gain = gain.repeat(2)
    if gain.shape not in ((2,), (2, 2)):
        raise ValueError(f"{name} must be a scalar, length-2 vector, or 2x2 matrix, got {tuple(gain.shape)}.")
    if not torch.isfinite(gain).all():
        raise ValueError(f"{name} must contain finite values.")
    if gain.ndim == 1:
        _validate_vector_non_negative(name, gain)
    else:
        if not torch.equal(gain, gain.T):
            raise ValueError(f"{name} matrix must be symmetric.")
        tolerance = 8.0 * torch.finfo(gain.dtype).eps * gain.abs().max()
        if torch.linalg.eigvalsh(gain).min() < -tolerance:
            raise ValueError(f"{name} matrix must be positive semidefinite.")
    return gain


def _apply_pd_gain(gain: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
    """Map batched branch errors to efforts, preserving the independent-gain path."""
    return gain * error if gain.ndim == 1 else error @ gain.to(dtype=error.dtype).T


def _make_pair_limits(
    value,
    *,
    name: str,
    length: int,
    device: str,
    default_min: float,
    default_max: float,
    allow_scalar: bool = False,
    allow_shared_range: bool = False,
) -> torch.Tensor:
    if value is None:
        minimum = torch.full((length,), default_min, device=device)
        maximum = torch.full((length,), default_max, device=device)
        return torch.stack((minimum, maximum), dim=-1)

    tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
    if allow_scalar and tensor.ndim == 0:
        minimum = torch.full((length,), -float(tensor.item()), device=device)
        maximum = torch.full((length,), float(tensor.item()), device=device)
    elif allow_shared_range and tensor.shape == (2,):
        minimum = torch.full((length,), float(tensor[0].item()), device=device)
        maximum = torch.full((length,), float(tensor[1].item()), device=device)
    elif tensor.shape == (length, 2):
        minimum = tensor[:, 0]
        maximum = tensor[:, 1]
    else:
        expected = [f"({length}, 2)"]
        if allow_shared_range:
            expected.insert(0, "(2,)")
        if allow_scalar:
            expected.insert(0, "scalar")
        raise ValueError(f"{name} must be {' or '.join(expected)} limits, got {tuple(tensor.shape)}.")

    if torch.any(minimum > maximum):
        raise ValueError(f"{name} minimum must be less than or equal to limit maximum.")
    return torch.stack((minimum, maximum), dim=-1)


def _normalize(vector: torch.Tensor, *, name: str = "vector") -> torch.Tensor:
    norm = vector.norm(dim=-1, keepdim=True)
    if torch.any(norm <= _EPS):
        raise ValueError(f"{name} must contain non-zero vectors.")
    return vector / norm


def _clamp_by_limits(value: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
    limits = limits.to(device=value.device, dtype=value.dtype)
    return torch.maximum(torch.minimum(value, limits[:, 1]), limits[:, 0])


def _validate_vector_positive(name: str, value: torch.Tensor) -> None:
    if torch.any(value <= 0.0):
        raise ValueError(f"{name} must contain positive values.")


def _validate_vector_non_negative(name: str, value: torch.Tensor) -> None:
    if torch.any(value < 0.0):
        raise ValueError(f"{name} must contain non-negative values.")


def _validate_sign_vector(name: str, value: torch.Tensor) -> None:
    if torch.any((value != 1.0) & (value != -1.0)):
        raise ValueError(f"{name} must contain only +1.0 or -1.0 values.")


def _resolve_model_joint_names(joint_names: Sequence[str], output_joint_names: Sequence[str] | None) -> list[str]:
    names = list(joint_names if output_joint_names is None else output_joint_names)
    if output_joint_names is not None and sorted(names) != sorted(joint_names):
        raise ValueError("output_joint_names must contain the same joints as the actuator group.")
    if len(names) != 2:
        raise ValueError("output_joint_names must contain exactly two joints.")
    return names


def _validate_jacobian_thresholds(det_min: float, cond_max: float) -> None:
    if not 0.0 <= det_min < float("inf"):
        raise ValueError("jacobian_det_min must be finite and non-negative.")
    if not cond_max > 0.0:
        raise ValueError("jacobian_cond_max must be positive.")


def _validate_pair_limits_non_negative(name: str, limits: torch.Tensor) -> None:
    lower = limits[:, 0]
    finite_lower = torch.isfinite(lower)
    if torch.any(lower[finite_lower] < 0.0):
        raise ValueError(f"{name} lower bounds must be non-negative.")


def _validate_pair_limits_input_shape(name: str, value, *, length: int, allow_scalar: bool) -> None:
    if value is None:
        return
    tensor = torch.as_tensor(value)
    if allow_scalar and tensor.ndim == 0:
        return
    if tensor.shape == (length, 2):
        return
    scalar_text = "a scalar or " if allow_scalar else ""
    raise ValueError(f"{name} must be {scalar_text}shape ({length}, 2).")


def _validate_rotation_matrix(name: str, matrix: torch.Tensor) -> None:
    identity = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
    if not torch.allclose(matrix.transpose(-1, -2) @ matrix, identity, atol=1.0e-4, rtol=1.0e-4):
        raise ValueError(f"{name} must be an orthonormal rotation matrix.")
    determinant = torch.linalg.det(matrix)
    if not torch.allclose(determinant, torch.ones((), device=matrix.device, dtype=matrix.dtype), atol=1.0e-4):
        raise ValueError(f"{name} must be a right-handed rotation matrix.")


def _as_column(vector: torch.Tensor, *, num_envs: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return vector.to(device=device, dtype=dtype).view(1, 3, 1).expand(num_envs, 3, 1)


def _axis_angle_to_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    axis = _normalize(axis, name="axis")
    x, y, z = axis
    zero = torch.zeros_like(x)
    skew = torch.stack(
        (
            torch.stack((zero, -z, y)),
            torch.stack((z, zero, -x)),
            torch.stack((-y, x, zero)),
        )
    )
    identity = torch.eye(3, device=angle.device, dtype=angle.dtype).expand(angle.shape[0], 3, 3)
    skew = skew.to(device=angle.device, dtype=angle.dtype).expand(angle.shape[0], 3, 3)
    outer = torch.outer(axis, axis).to(device=angle.device, dtype=angle.dtype).expand(angle.shape[0], 3, 3)
    sin = torch.sin(angle).view(-1, 1, 1)
    cos = torch.cos(angle).view(-1, 1, 1)
    return cos * identity + (1.0 - cos) * outer + sin * skew


def _axis_angle_to_matrix_batch(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    axis = _normalize(axis, name="axis")
    skew = _skew_batch(axis)
    identity = torch.eye(3, device=angle.device, dtype=angle.dtype).expand(*angle.shape, 3, 3)
    outer = axis.unsqueeze(-1) * axis.unsqueeze(-2)
    sin = torch.sin(angle).unsqueeze(-1).unsqueeze(-1)
    cos = torch.cos(angle).unsqueeze(-1).unsqueeze(-1)
    return cos * identity + (1.0 - cos) * outer + sin * skew


def _cfg_value(cfg, name: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _make_display_vector(value, *, width: int, device: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=torch.float32)
    if tensor.ndim == 0:
        tensor = tensor.repeat(width)
    tensor = tensor.reshape(-1)
    if tensor.numel() == width:
        return tensor
    raise ValueError(f"Expected scalar or {width} display target value(s), got {tensor.numel()}.")


def _make_named_vector(
    value,
    *,
    name: str,
    joint_names: Sequence[str],
    device: str,
    default: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if value is None:
        return torch.full((len(joint_names),), float(default), device=device, dtype=dtype)
    if isinstance(value, (float, int)):
        return torch.full((len(joint_names),), float(value), device=device, dtype=dtype)
    if isinstance(value, dict):
        vector = torch.full((len(joint_names),), float(default), device=device, dtype=dtype)
        indices, _, values = string_utils.resolve_matching_names_values(value, list(joint_names))
        vector[indices] = torch.tensor(values, dtype=dtype, device=device)
        return vector
    try:
        return _make_vector(value, length=len(joint_names), device=device, default=default, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be scalar, dict, or length {len(joint_names)}.") from exc


def _skew_batch(vector: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(vector[..., 0])
    row_0 = torch.stack((zero, -vector[..., 2], vector[..., 1]), dim=-1)
    row_1 = torch.stack((vector[..., 2], zero, -vector[..., 0]), dim=-1)
    row_2 = torch.stack((-vector[..., 1], vector[..., 0], zero), dim=-1)
    return torch.stack((row_0, row_1, row_2), dim=-2)


@dataclass(frozen=True)
class _DisplayTarget:
    joint_names: list[str]
    joint_type: str
    source: str
    actuator_index: int
    joint_prim_paths: list[str | None]
    width: int
    position_scale: torch.Tensor
    position_offset: torch.Tensor
    reference_direction: torch.Tensor | None
    joint_axes: torch.Tensor | None
    ik_position_limits: torch.Tensor | None
    ik_coefficients: torch.Tensor | None


@dataclass(frozen=True)
class ParallelTransmissionEffortChain:
    """Latest joint-position command telemetry."""

    command_mode: str
    actuator_kind: str
    command_joint_position: torch.Tensor
    command_joint_position_model: torch.Tensor
    calculated_joint_effort_model: torch.Tensor
    calculated_joint_effort: torch.Tensor
    converted_actuator_effort: torch.Tensor
    actuator_output_effort: torch.Tensor
    out_joint_effort_model: torch.Tensor
    out_joint_effort: torch.Tensor
    applied_joint_effort: torch.Tensor
    command_joint_velocity: torch.Tensor | None = None
    current_joint_velocity: torch.Tensor | None = None
    position_joint_effort: torch.Tensor | None = None
    velocity_joint_effort: torch.Tensor | None = None
    feedforward_joint_effort: torch.Tensor | None = None


class _DelayedTransmissionActuator(_ActuatorFrictionMixin):
    """Delay commands, never feedback. Each group shares one lag across its channels.

    The first command after reset fills its history, avoiding artificial zero-length
    targets. An omitted channel remains ``None`` and clears that channel's history;
    re-enabling it starts a fresh history rather than replaying old commands.
    Optional friction acts on current physical-drive velocity, after active effort
    limiting and before the transmission Jacobian and output-joint effort limit.
    """

    def __init__(self, cfg, *args, **kwargs):
        if any(type(value) is not int for value in (cfg.min_delay, cfg.max_delay)):
            raise ValueError("min_delay and max_delay must be integers in physics steps.")
        if not 0 <= cfg.min_delay <= cfg.max_delay:
            raise ValueError("Command delays must satisfy 0 <= min_delay <= max_delay.")
        super().__init__(cfg, *args, **kwargs)
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, self._device)
        self._command_delay_buffers = (
            self.positions_delay_buffer,
            self.velocities_delay_buffer,
            self.efforts_delay_buffer,
        )
        self._delay_env_indices = torch.arange(self._num_envs, device=self._device)
        self._reset_command_delay(None)

    @property
    def command_delay_steps(self) -> torch.Tensor:
        """Currently sampled delay per environment, in physics steps."""
        return self.positions_delay_buffer.time_lags

    def _reset_command_delay(self, env_ids):
        indices = self._delay_env_indices[slice(None) if env_ids is None else env_ids]
        if indices.numel() == 0:
            return
        if self.cfg.min_delay == self.cfg.max_delay:
            lags = torch.full_like(indices, self.cfg.min_delay, dtype=torch.int)
        else:
            lags = torch.randint(
                self.cfg.min_delay, self.cfg.max_delay + 1, indices.shape, dtype=torch.int, device=self._device
            )
        for buffer in self._command_delay_buffers:
            buffer.set_time_lag(lags, indices)
            buffer.reset(indices)

    def reset(self, env_ids=None):
        super().reset(slice(None) if env_ids is None else env_ids)
        self._reset_command_delay(env_ids)

    def _delay_command(self, action: ArticulationActions) -> ArticulationActions:
        if self.cfg.max_delay == 0:
            return action
        commands = []
        for value, buffer in zip(
            (action.joint_positions, action.joint_velocities, action.joint_efforts),
            self._command_delay_buffers,
        ):
            if value is None:
                buffer.reset()
                commands.append(None)
            else:
                commands.append(buffer.compute(value))
        return ArticulationActions(*commands, joint_indices=action.joint_indices)

    def compute(self, control_action, joint_pos, joint_vel, **kwargs):
        return super().compute(self._delay_command(control_action), joint_pos, joint_vel, **kwargs)

    def compute_from_drive_state(self, control_action, drive_position, drive_velocity):
        return super().compute_from_drive_state(self._delay_command(control_action), drive_position, drive_velocity)


class _PitchRollKinematics:
    """Model-coordinate FK from physical Isaac-zero root-frame screw data."""

    def __init__(self, cfg, *, device: str):
        self.order = list(cfg.kinematic_joint_order)
        if sorted(self.order) != ["pitch", "roll"]:
            raise ValueError("kinematic_joint_order must contain exactly 'pitch' and 'roll'.")

        self.axes = _make_matrix(cfg.joint_axes, shape=(2, 3), device=device)
        self.axes = _normalize(self.axes, name="joint_axes")
        self.origins = _make_matrix(cfg.joint_positions, shape=(2, 3), device=device)
        self.foot_frame_position = torch.as_tensor(cfg.foot_frame_position, device=device, dtype=torch.float32).reshape(
            3
        )
        if cfg.foot_frame_orientation is None:
            self.foot_frame_orientation = torch.eye(3, device=device, dtype=torch.float32)
        else:
            self.foot_frame_orientation = _make_matrix(cfg.foot_frame_orientation, shape=(3, 3), device=device)
            _validate_rotation_matrix("foot_frame_orientation", self.foot_frame_orientation)
        self._motion_to_model = torch.tensor([self.order.index("pitch"), self.order.index("roll")], device=device)
        self._joint_sign = _make_vector(cfg.joint_sign, length=2, device=device)
        self._joint_position_offset = _make_vector(cfg.joint_position_offset, length=2, device=device)

    def _motion_coordinates(self, q_model: torch.Tensor) -> torch.Tensor:
        # The USD axes and home pose use physical coordinates, not model zero.
        sign = self._joint_sign.to(device=q_model.device, dtype=q_model.dtype)
        offset = self._joint_position_offset.to(device=q_model.device, dtype=q_model.dtype)
        q_physical = (q_model - offset) * sign
        return q_physical[:, self._motion_to_model]

    def compute(
        self, q_model: torch.Tensor, local_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_motion = self._motion_coordinates(q_model)
        num_envs = q_model.shape[0]
        num_points = local_points.shape[0]
        point_jacobians_motion = torch.zeros(num_envs, num_points, 2, 3, device=q_model.device, dtype=q_model.dtype)
        joint_axes_world: list[torch.Tensor] = []
        joint_origins_world: list[torch.Tensor] = []

        rotation = torch.eye(3, device=q_model.device, dtype=q_model.dtype).expand(num_envs, 3, 3)
        translation = torch.zeros(num_envs, 3, device=q_model.device, dtype=q_model.dtype)

        for motion_index in range(2):
            origin_parent = self.origins[motion_index].to(device=q_model.device, dtype=q_model.dtype)
            axis_parent = self.axes[motion_index].to(device=q_model.device, dtype=q_model.dtype)
            origin_parent_column = _as_column(
                origin_parent, num_envs=num_envs, dtype=q_model.dtype, device=q_model.device
            )
            axis_parent_column = _as_column(axis_parent, num_envs=num_envs, dtype=q_model.dtype, device=q_model.device)
            origin_world = translation + torch.matmul(rotation, origin_parent_column).squeeze(-1)
            axis_world = torch.matmul(rotation, axis_parent_column).squeeze(-1)
            joint_axes_world.append(axis_world)
            joint_origins_world.append(origin_world)

            joint_rotation = _axis_angle_to_matrix(axis_parent, q_motion[:, motion_index])
            rotation = torch.matmul(rotation, joint_rotation)
            translation = origin_world - torch.matmul(rotation, origin_parent_column).squeeze(-1)

        foot_frame_position = self.foot_frame_position.to(device=q_model.device, dtype=q_model.dtype)
        foot_frame_orientation = self.foot_frame_orientation.to(device=q_model.device, dtype=q_model.dtype)
        local_points = local_points.to(device=q_model.device, dtype=q_model.dtype)
        points_in_foot = foot_frame_position.unsqueeze(0) + torch.matmul(local_points, foot_frame_orientation.T)
        point_positions = translation.unsqueeze(1) + torch.matmul(
            rotation, points_in_foot.expand(num_envs, num_points, 3).transpose(1, 2)
        ).transpose(1, 2)

        for motion_index, (axis_world, origin_world) in enumerate(zip(joint_axes_world, joint_origins_world)):
            point_jacobians_motion[:, :, motion_index, :] = torch.cross(
                axis_world.unsqueeze(1).expand(-1, num_points, -1),
                point_positions - origin_world.unsqueeze(1),
                dim=-1,
            )

        model_to_motion = torch.argsort(self._motion_to_model)
        # dq_physical / dq_model = S, so the returned Jacobian remains model-coordinate.
        sign = self._joint_sign.to(device=q_model.device, dtype=q_model.dtype)
        point_jacobians_model = point_jacobians_motion[:, :, model_to_motion, :] * sign.view(1, 1, 2, 1)
        return point_positions, point_jacobians_model, rotation, translation


class _PitchRollTransmissionActuator(_DriveFeedbackMixin, ActuatorBase):
    cfg: DualLinearPitchRollActuatorCfg | DualRotaryCrankPitchRollActuatorCfg

    _display_scalar_source: str | None = None
    _display_rod_source: str | None = None

    def __init__(
        self,
        cfg: DualLinearPitchRollActuatorCfg | DualRotaryCrankPitchRollActuatorCfg,
        *args,
        **kwargs,
    ):
        inherited_stiffness_cfg = cfg.stiffness
        inherited_damping_cfg = cfg.damping
        output_torque_limit = cfg.output_torque_limit
        base_cfg = cfg.replace(stiffness=0.0, damping=0.0)
        super().__init__(base_cfg, *args, **kwargs)

        if self.num_joints != 2:
            raise ValueError(f"{self.__class__.__name__} requires exactly two output joints, got {self.num_joints}.")

        self.transmission_root_link = cfg.transmission_root_link
        self.foot_link_name = cfg.foot_link_name
        self.output_joint_prim_paths = (
            None if cfg.output_joint_prim_paths is None else list(cfg.output_joint_prim_paths)
        )
        if self.output_joint_prim_paths is not None and len(self.output_joint_prim_paths) != 2:
            raise ValueError("output_joint_prim_paths must contain exactly two USD joint prim paths.")
        self._display_joint_targets = self._make_display_joint_targets(cfg)
        self.display_joint_names = [name for target in self._display_joint_targets for name in target.joint_names]
        display_joint_prim_paths = [
            prim_path
            for target in self._display_joint_targets
            for prim_path in target.joint_prim_paths
            if prim_path is not None
        ]
        self.display_joint_prim_paths = display_joint_prim_paths if display_joint_prim_paths else None
        self._display_joint_width = len(self.display_joint_names)
        self._last_display_joint_position = torch.zeros(self._num_envs, self._display_joint_width, device=self._device)
        self._last_display_joint_velocity = torch.zeros(self._num_envs, self._display_joint_width, device=self._device)
        self._last_display_joint_ik_valid = torch.zeros_like(self._last_display_joint_position, dtype=torch.bool)
        warning_messages = []
        for target in self._display_joint_targets:
            message = None
            if target.width == 2:
                message = (
                    f"Display revolute pair {target.joint_names!r} has no non-singular in-limit IK solution or has "
                    "invalid rod state in one or more environments. Holding the previous bounded display pose "
                    "with zero velocity; inspect display_joint_ik_valid and re-author the USD axes/limits if needed. "
                    "This warning is issued once per display target."
                )
            warning_messages.extend([message] + [None] * (target.width - 1))
        self._display_ik_warnings = _DisplayJointWarnings(
            warning_messages, num_envs=self._num_envs, device=self._device, interval=cfg.display_ik_warning_interval
        )
        self._display_target_position_state = [
            torch.zeros(self._num_envs, target.width, device=self._device) for target in self._display_joint_targets
        ]
        self._display_target_branch_state = [
            torch.full((self._num_envs,), -1, device=self._device, dtype=torch.long)
            for _ in self._display_joint_targets
        ]
        self._last_actuator_position = torch.zeros(self._num_envs, 2, device=self._device)
        self._last_actuator_velocity = torch.zeros(self._num_envs, 2, device=self._device)

        self._pitch_roll_kinematics = _PitchRollKinematics(cfg, device=self._device)
        self._joint_sign = _make_vector(cfg.joint_sign, length=2, device=self._device)
        _validate_sign_vector("joint_sign", self._joint_sign)
        self._joint_position_offset = _make_vector(cfg.joint_position_offset, length=2, device=self._device)
        self.output_position_limit = torch.cat(
            (
                _make_pair_limits(
                    cfg.pitch_limit,
                    name="pitch_limit",
                    length=1,
                    device=self._device,
                    default_min=-float("inf"),
                    default_max=float("inf"),
                    allow_shared_range=True,
                ),
                _make_pair_limits(
                    cfg.roll_limit,
                    name="roll_limit",
                    length=1,
                    device=self._device,
                    default_min=-float("inf"),
                    default_max=float("inf"),
                    allow_shared_range=True,
                ),
            ),
            dim=0,
        )
        self.jacobian_det_min = float(cfg.jacobian_det_min)
        self.jacobian_cond_max = float(cfg.jacobian_cond_max)
        _validate_jacobian_thresholds(self.jacobian_det_min, self.jacobian_cond_max)
        self._last_position_limit_margin = torch.full((self._num_envs, 2), float("inf"), device=self._device)
        self._last_jacobian_det = torch.zeros(self._num_envs, device=self._device)
        self._last_jacobian_cond = torch.zeros(self._num_envs, device=self._device)
        self._last_jacobian_is_singular = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self._last_joint_position_effort_chain: ParallelTransmissionEffortChain | None = None

        model_joint_names = _resolve_model_joint_names(self.joint_names, cfg.output_joint_names)
        self.model_joint_names = tuple(model_joint_names)
        self._group_to_model = torch.tensor(
            [self.joint_names.index(name) for name in self.model_joint_names], device=self._device
        )
        self._model_to_group = torch.argsort(self._group_to_model)
        physical_limit_endpoints = (
            self.output_position_limit - self._joint_position_offset[:, None]
        ) * self._joint_sign[:, None]
        physical_limits_model_order = torch.sort(physical_limit_endpoints, dim=-1).values
        self.joint_position_limit_overrides_sim = physical_limits_model_order[self._model_to_group]
        self.joint_position_limit_overrides_sim_by_name = {
            name: physical_limits_model_order[index] for index, name in enumerate(self.model_joint_names)
        }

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
                "Parallel-transmission actuator inherited stiffness/damping are ignored; use actuator-space gains "
                "or output_joint_stiffness/output_joint_damping.",
                UserWarning,
                stacklevel=2,
            )
        self.stiffness = torch.zeros_like(self.stiffness)
        self.damping = torch.zeros_like(self.damping)

        output_joint_stiffness = _make_named_vector(
            cfg.output_joint_stiffness,
            name="output_joint_stiffness",
            joint_names=model_joint_names,
            device=self._device,
        )
        output_joint_damping = _make_named_vector(
            cfg.output_joint_damping,
            name="output_joint_damping",
            joint_names=model_joint_names,
            device=self._device,
        )
        _validate_vector_non_negative("output_joint_stiffness", output_joint_stiffness)
        _validate_vector_non_negative("output_joint_damping", output_joint_damping)
        self.output_joint_stiffness = output_joint_stiffness.unsqueeze(0).expand(self._num_envs, 2)
        self.output_joint_damping = output_joint_damping.unsqueeze(0).expand(self._num_envs, 2)

        if output_torque_limit is not None:
            effort_limit_model = _make_vector(output_torque_limit, length=2, device=self._device)
            _validate_vector_non_negative("output_torque_limit", effort_limit_model)
            self.effort_limit = effort_limit_model[self._model_to_group].unsqueeze(0).expand(self._num_envs, 2)

    def _make_display_joint_targets(
        self, cfg: DualLinearPitchRollActuatorCfg | DualRotaryCrankPitchRollActuatorCfg
    ) -> list[_DisplayTarget]:
        explicit_targets = _cfg_value(cfg, "display_joint_targets", None)
        if explicit_targets is not None:
            return [self._make_display_joint_target(target_cfg) for target_cfg in explicit_targets]

        display_joint_names = _cfg_value(cfg, "display_joint_names", None)
        display_joint_prim_paths = _cfg_value(cfg, "display_joint_prim_paths", None)
        if display_joint_names is None:
            if display_joint_prim_paths is not None:
                raise ValueError("display_joint_prim_paths require display_joint_names or display_joint_targets.")
            return []
        if len(display_joint_names) != 2:
            raise ValueError("display_joint_names must contain exactly two visual joint names.")
        if display_joint_prim_paths is not None and len(display_joint_prim_paths) != 2:
            raise ValueError("display_joint_prim_paths must contain exactly two USD joint prim paths.")

        scale = _make_vector(cfg.display_joint_position_scale, length=2, device=self._device)
        offset = _make_vector(cfg.display_joint_position_offset, length=2, device=self._device)
        prim_paths = [None, None] if display_joint_prim_paths is None else list(display_joint_prim_paths)
        return [
            _DisplayTarget(
                joint_names=[display_joint_names[index]],
                joint_type="prismatic",
                source="actuator_position",
                actuator_index=index,
                joint_prim_paths=[prim_paths[index]],
                width=1,
                position_scale=scale[index : index + 1],
                position_offset=offset[index : index + 1],
                reference_direction=None,
                joint_axes=None,
                ik_position_limits=None,
                ik_coefficients=None,
            )
            for index in range(2)
        ]

    def _make_display_joint_target(
        self,
        target_cfg: ParallelTransmissionDisplayJointTargetCfg | dict,
    ) -> _DisplayTarget:
        for removed_name in ("first_axis_position_weight", "second_axis_position_weight"):
            if (isinstance(target_cfg, dict) and removed_name in target_cfg) or hasattr(target_cfg, removed_name):
                raise ValueError(
                    f"{removed_name} was removed from analytical display IK; regenerate the display joint cfg."
                )
        joint_names = _cfg_value(target_cfg, "joint_names", None)
        if isinstance(joint_names, str) or joint_names is None:
            raise ValueError("display_joint_targets entries must provide a list of joint_names.")
        joint_names = list(joint_names)

        joint_type = str(_cfg_value(target_cfg, "joint_type", "prismatic"))
        if joint_type not in ("prismatic", "revolute", "revolute_pair"):
            raise ValueError("display_joint target joint_type must be 'prismatic', 'revolute', or 'revolute_pair'.")

        source = str(_cfg_value(target_cfg, "source", "actuator_position"))
        if joint_type == "revolute_pair":
            if source not in ("linear_rod_pose", "rotary_rod_pose"):
                raise ValueError(
                    "revolute_pair display targets must use source 'linear_rod_pose' or 'rotary_rod_pose'."
                )
            if source == "linear_rod_pose" and self._display_rod_source != source:
                raise ValueError("source 'linear_rod_pose' is only valid for DualLinearPitchRollActuator.")
            if source == "rotary_rod_pose" and self._display_rod_source != source:
                raise ValueError("source 'rotary_rod_pose' is only valid for DualRotaryCrankPitchRollActuator.")
        elif source not in ("actuator_position", "linear_length", "motor_position"):
            raise ValueError(
                "Scalar display targets must use source 'actuator_position', 'linear_length', or 'motor_position'."
            )
        elif source == "linear_length" and self._display_scalar_source != source:
            raise ValueError("source 'linear_length' is only valid for DualLinearPitchRollActuator.")
        elif source == "motor_position" and self._display_scalar_source != source:
            raise ValueError("source 'motor_position' is only valid for DualRotaryCrankPitchRollActuator.")

        actuator_index = int(_cfg_value(target_cfg, "actuator_index", 0))
        if actuator_index < 0 or actuator_index >= 2:
            raise ValueError("display_joint target actuator_index must be 0 or 1.")

        if joint_type == "revolute_pair":
            width = 2
            if len(joint_names) != width:
                raise ValueError("revolute_pair display targets require exactly two joint_names.")
            joint_prim_paths_value = _cfg_value(target_cfg, "joint_prim_paths", None)
            if joint_prim_paths_value is None:
                joint_prim_paths = [None, None]
            else:
                joint_prim_paths = list(joint_prim_paths_value)
                if len(joint_prim_paths) != width:
                    raise ValueError("revolute_pair display targets require exactly two joint_prim_paths.")

            joint_axes_value = _cfg_value(target_cfg, "joint_axes", None)
            if joint_axes_value is None:
                raise ValueError("revolute_pair display targets require joint_axes with shape (2, 3).")
            joint_axes = _normalize(
                _make_matrix(joint_axes_value, shape=(2, 3), device=self._device),
                name="display target joint_axes",
            )
            if not torch.all(torch.isfinite(joint_axes)):
                raise ValueError("revolute_pair display target joint_axes must contain finite values.")
            if torch.linalg.norm(torch.cross(joint_axes[0], joint_axes[1], dim=-1)) <= 1.0e-6:
                raise ValueError("revolute_pair display target joint_axes must not be parallel.")

            reference_line_start_value = _cfg_value(target_cfg, "reference_line_start", None)
            reference_line_end_value = _cfg_value(target_cfg, "reference_line_end", None)
            if reference_line_start_value is None or reference_line_end_value is None:
                raise ValueError(
                    "revolute_pair display targets must provide reference_line_start and reference_line_end."
                )
            reference_line_start = _make_vector(reference_line_start_value, length=3, device=self._device)
            reference_line_end = _make_vector(reference_line_end_value, length=3, device=self._device)
            if torch.linalg.norm(reference_line_end - reference_line_start) <= _EPS:
                raise ValueError("revolute_pair display target reference line must have non-zero length.")
            reference_direction = _normalize(reference_line_end - reference_line_start, name="reference_line")
            if not torch.all(torch.isfinite(reference_direction)):
                raise ValueError("revolute_pair reference_line must contain finite values.")
            axis_0, axis_1 = joint_axes.unbind()
            constant = torch.dot(axis_0, axis_1) * torch.dot(axis_1, reference_direction)
            cosine_coefficient = torch.dot(axis_0, reference_direction) - constant
            sine_coefficient = torch.dot(axis_0, torch.cross(axis_1, reference_direction, dim=-1))
            ik_coefficients = torch.stack(
                (
                    cosine_coefficient,
                    sine_coefficient,
                    constant,
                    torch.hypot(cosine_coefficient, sine_coefficient),
                    torch.atan2(sine_coefficient, cosine_coefficient),
                )
            )
        else:
            width = 1
            if len(joint_names) != width:
                raise ValueError(f"display_joint target '{joint_type}' requires {width} joint name(s).")
            joint_prim_paths = [_cfg_value(target_cfg, "joint_prim_path", None)]
            joint_axes = None
            reference_direction = None
            ik_coefficients = None

        position_scale = _make_display_vector(
            _cfg_value(target_cfg, "position_scale", 1.0),
            width=width,
            device=self._device,
        )
        position_offset = _make_display_vector(
            _cfg_value(target_cfg, "position_offset", 0.0),
            width=width,
            device=self._device,
        )
        ik_position_limits = None
        if joint_type == "revolute_pair":
            if not torch.all(torch.isfinite(position_scale)) or torch.any(position_scale.abs() <= _EPS):
                raise ValueError("revolute_pair position_scale must contain finite non-zero values.")
            if not torch.all(torch.isfinite(position_offset)):
                raise ValueError("revolute_pair position_offset must contain finite values.")

            configured_limits = _cfg_value(target_cfg, "joint_position_limits", None)
            if configured_limits is None:
                ik_position_limits = torch.tensor(
                    [[-torch.pi, torch.pi], [-torch.pi, torch.pi]],
                    device=self._device,
                    dtype=torch.float32,
                )
            else:
                display_position_limits = _make_pair_limits(
                    configured_limits,
                    name="revolute_pair joint_position_limits",
                    length=2,
                    device=self._device,
                    default_min=-torch.pi,
                    default_max=torch.pi,
                )
                if not torch.all(torch.isfinite(display_position_limits)):
                    raise ValueError("revolute_pair joint_position_limits must contain finite values.")
                raw_limit_endpoints = (
                    display_position_limits - position_offset.unsqueeze(-1)
                ) / position_scale.unsqueeze(-1)
                raw_position_limits = torch.sort(raw_limit_endpoints, dim=-1).values
                lower = torch.maximum(raw_position_limits[:, 0], torch.full((2,), -torch.pi, device=self._device))
                upper = torch.minimum(raw_position_limits[:, 1], torch.full((2,), torch.pi, device=self._device))
                if torch.any(lower > upper):
                    raise ValueError(
                        "revolute_pair joint_position_limits do not overlap the raw IK geometry range [-pi, pi]."
                    )
                ik_position_limits = torch.stack((lower, upper), dim=-1)

        return _DisplayTarget(
            joint_names=joint_names,
            joint_type=joint_type,
            source=source,
            actuator_index=actuator_index,
            joint_prim_paths=joint_prim_paths,
            width=width,
            position_scale=position_scale,
            position_offset=position_offset,
            reference_direction=reference_direction,
            joint_axes=joint_axes,
            ik_position_limits=ik_position_limits,
            ik_coefficients=ik_coefficients,
        )

    def reset(self, env_ids: Sequence[int]):
        if self._drive_feedback is not None:
            self._drive_feedback.reset(env_ids)
        self._last_display_joint_position[env_ids] = 0.0
        self._last_display_joint_velocity[env_ids] = 0.0
        self._last_display_joint_ik_valid[env_ids] = False
        self._last_actuator_position[env_ids] = 0.0
        self._last_actuator_velocity[env_ids] = 0.0
        for target_position in self._display_target_position_state:
            target_position[env_ids] = 0.0
        for target_branch in self._display_target_branch_state:
            target_branch[env_ids] = -1

    @property
    def display_joint_positions(self) -> torch.Tensor:
        """Latest visual-only display joint position targets in ``display_joint_names`` order."""

        return self._last_display_joint_position

    @property
    def display_joint_velocities(self) -> torch.Tensor:
        """Latest visual-only display joint velocity targets in ``display_joint_names`` order."""

        return self._last_display_joint_velocity

    @property
    def display_joint_ik_valid(self) -> torch.Tensor:
        """Validity of the latest display targets, in ``display_joint_names`` order.

        Both entries of an invalid revolute pair are false while its bounded previous pose is held.
        Scalar targets are true after an update. Reset entries remain false until the next update.
        """

        return self._last_display_joint_ik_valid

    @property
    def actuator_positions(self) -> torch.Tensor:
        """Latest actuator-space positions from the normal actuator compute path."""

        return self._last_actuator_position

    @property
    def actuator_velocities(self) -> torch.Tensor:
        """Latest actuator-space velocities from the normal actuator compute path."""

        return self._last_actuator_velocity

    def get_display_joint_state(self) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """Return display joint names, positions, and velocities for an external visual sync layer."""

        return list(self.display_joint_names), self._last_display_joint_position, self._last_display_joint_velocity

    def get_display_joint_action(
        self, joint_indices: torch.Tensor | Sequence[int] | slice | None = None
    ) -> ArticulationActions:
        """Create an :class:`ArticulationActions` target for a separate visual articulation."""

        return ArticulationActions(
            joint_positions=self._last_display_joint_position,
            joint_velocities=self._last_display_joint_velocity,
            joint_indices=joint_indices,
        )

    @property
    def position_limit_margin(self) -> torch.Tensor:
        """Latest signed distance to pitch/roll output joint limits in model joint order."""

        return self._last_position_limit_margin

    @property
    def jacobian_det(self) -> torch.Tensor:
        """Latest determinant of the actuator-to-output transmission Jacobian."""

        return self._last_jacobian_det

    @property
    def jacobian_cond(self) -> torch.Tensor:
        """Latest condition number of the actuator-to-output transmission Jacobian."""

        return self._last_jacobian_cond

    @property
    def jacobian_is_singular(self) -> torch.Tensor:
        """Latest singularity mask computed from determinant and condition-number thresholds."""

        return self._last_jacobian_is_singular

    @property
    def is_singular(self) -> torch.Tensor:
        """Alias for :attr:`jacobian_is_singular`."""

        return self._last_jacobian_is_singular

    @property
    def joint_position_effort_chain(self) -> ParallelTransmissionEffortChain | None:
        """Latest effort-chain telemetry for joint-position command modes."""

        return self._last_joint_position_effort_chain

    def _to_model_position(self, joint_pos: torch.Tensor) -> torch.Tensor:
        return joint_pos[:, self._group_to_model] * self._joint_sign + self._joint_position_offset

    def _from_model_position(self, model_position: torch.Tensor) -> torch.Tensor:
        group_position_model_order = (model_position - self._joint_position_offset) * self._joint_sign
        return group_position_model_order[:, self._model_to_group]

    def _to_model_velocity(self, joint_vel: torch.Tensor) -> torch.Tensor:
        return joint_vel[:, self._group_to_model] * self._joint_sign

    def _from_model_velocity(self, model_velocity: torch.Tensor) -> torch.Tensor:
        group_velocity_model_order = model_velocity * self._joint_sign
        return group_velocity_model_order[:, self._model_to_group]

    def _to_model_effort(self, joint_effort: torch.Tensor) -> torch.Tensor:
        return joint_effort[:, self._group_to_model] * self._joint_sign

    def _from_model_effort(self, model_effort: torch.Tensor) -> torch.Tensor:
        group_effort_model_order = model_effort * self._joint_sign
        return group_effort_model_order[:, self._model_to_group]

    def _command_or_zeros(self, command: torch.Tensor | None, *, like: torch.Tensor) -> torch.Tensor:
        if command is None:
            return torch.zeros_like(like)
        return command.to(device=self._device, dtype=like.dtype)

    def _output_joint_gains_model(self, *, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        stiffness = self.output_joint_stiffness.to(device=self._device, dtype=dtype)
        damping = self.output_joint_damping.to(device=self._device, dtype=dtype)
        return stiffness, damping

    def _output_joint_effort_command_or_zeros(
        self, command: torch.Tensor | None, *, like: torch.Tensor
    ) -> torch.Tensor:
        if command is None:
            return torch.zeros_like(like)
        return self._to_model_effort(command.to(device=self._device, dtype=like.dtype))

    def _compute_output_joint_pd_effort(
        self,
        position_command: torch.Tensor | None,
        velocity_command: torch.Tensor | None,
        effort_command: torch.Tensor | None,
        q_model: torch.Tensor,
        qd_model: torch.Tensor,
    ) -> torch.Tensor:
        return self._compute_output_joint_pd_terms(
            position_command,
            velocity_command,
            effort_command,
            q_model,
            qd_model,
        )[-1]

    def _compute_output_joint_pd_terms(
        self,
        position_command: torch.Tensor | None,
        velocity_command: torch.Tensor | None,
        effort_command: torch.Tensor | None,
        q_model: torch.Tensor,
        qd_model: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_command_model = self._joint_position_command_or_current(position_command, q_model)
        qd_command_model = self._joint_velocity_command_or_zero(velocity_command, q_model)
        stiffness, damping = self._output_joint_gains_model(dtype=q_model.dtype)
        feedforward_effort = self._output_joint_effort_command_or_zeros(effort_command, like=q_model)
        tau_q_model_command = (
            stiffness * (q_command_model - q_model) + damping * (qd_command_model - qd_model) + feedforward_effort
        )
        return q_command_model, qd_command_model, stiffness, damping, feedforward_effort, tau_q_model_command

    def _record_joint_position_effort_chain(
        self,
        *,
        command_mode: str,
        actuator_kind: str,
        q_command_model: torch.Tensor,
        tau_q_model_command: torch.Tensor,
        actuator_effort_command: torch.Tensor,
        actuator_effort: torch.Tensor,
        tau_q_model: torch.Tensor,
        qd_command_model: torch.Tensor | None = None,
        qd_model: torch.Tensor | None = None,
        position_effort_model: torch.Tensor | None = None,
        velocity_effort_model: torch.Tensor | None = None,
        feedforward_effort_model: torch.Tensor | None = None,
    ) -> None:
        out_joint_effort = self._from_model_effort(tau_q_model)
        self._last_joint_position_effort_chain = ParallelTransmissionEffortChain(
            command_mode=command_mode,
            actuator_kind=actuator_kind,
            command_joint_position=self._from_model_position(q_command_model).detach().clone(),
            command_joint_position_model=q_command_model.detach().clone(),
            calculated_joint_effort_model=tau_q_model_command.detach().clone(),
            calculated_joint_effort=self._from_model_effort(tau_q_model_command).detach().clone(),
            converted_actuator_effort=actuator_effort_command.detach().clone(),
            actuator_output_effort=actuator_effort.detach().clone(),
            out_joint_effort_model=tau_q_model.detach().clone(),
            out_joint_effort=out_joint_effort.detach().clone(),
            applied_joint_effort=self._clip_effort(out_joint_effort).detach().clone(),
            command_joint_velocity=None
            if qd_command_model is None
            else self._from_model_velocity(qd_command_model).detach().clone(),
            current_joint_velocity=None if qd_model is None else self._from_model_velocity(qd_model).detach().clone(),
            position_joint_effort=None
            if position_effort_model is None
            else self._from_model_effort(position_effort_model).detach().clone(),
            velocity_joint_effort=None
            if velocity_effort_model is None
            else self._from_model_effort(velocity_effort_model).detach().clone(),
            feedforward_joint_effort=None
            if feedforward_effort_model is None
            else self._from_model_effort(feedforward_effort_model).detach().clone(),
        )

    def _clear_joint_position_effort_chain(self) -> None:
        self._last_joint_position_effort_chain = None

    def _snapshot_attrs(self, names: Sequence[str]) -> dict[str, object]:
        return {name: getattr(self, name) for name in names if hasattr(self, name)}

    def _restore_attrs(self, snapshot: dict[str, object]) -> None:
        for name, value in snapshot.items():
            setattr(self, name, value)

    def _clamp_model_position(self, q_model: torch.Tensor) -> torch.Tensor:
        return _clamp_by_limits(q_model, self.output_position_limit)

    def _record_position_limit_margin(self, q_model: torch.Tensor):
        limits = self.output_position_limit.to(device=q_model.device, dtype=q_model.dtype)
        lower_margin = q_model - limits[:, 0]
        upper_margin = limits[:, 1] - q_model
        self._last_position_limit_margin = torch.minimum(lower_margin, upper_margin)

    def _record_jacobian_health(self, transmission_jacobian: torch.Tensor) -> torch.Tensor:
        jacobian = transmission_jacobian.to(device=self._device)
        self._last_jacobian_health_source = transmission_jacobian
        self._last_jacobian_solve_terms = _matrix_2x2_terms(jacobian.transpose(-1, -2))
        det, cond = _matrix_2x2_diagnostics(self._last_jacobian_solve_terms, jacobian.dtype)
        singular = (~torch.isfinite(det)) | (~torch.isfinite(cond))
        if self.jacobian_det_min > 0.0:
            singular = singular | (det.abs() < self.jacobian_det_min)
        if self.jacobian_cond_max < float("inf"):
            singular = singular | (cond > self.jacobian_cond_max)
        self._last_jacobian_det = det
        self._last_jacobian_cond = cond
        self._last_jacobian_is_singular = singular
        return singular

    def _solve_actuator_effort_from_output_effort(
        self, transmission_jacobian: torch.Tensor, tau_q_model_command: torch.Tensor, *, reuse_health: bool = False
    ) -> torch.Tensor:
        # Reuse only inside compute(), immediately after the current-pose FK recorded these terms.
        if not reuse_health or getattr(self, "_last_jacobian_health_source", None) is not transmission_jacobian:
            self._record_jacobian_health(transmission_jacobian)
        return _solve_2x2_effort(
            transmission_jacobian.transpose(-1, -2),
            tau_q_model_command,
            self._last_jacobian_is_singular,
            self._last_jacobian_solve_terms,
        )

    def _joint_position_command_or_current(self, command: torch.Tensor | None, q_model: torch.Tensor) -> torch.Tensor:
        if command is None:
            return q_model
        return self._clamp_model_position(self._to_model_position(command.to(device=self._device, dtype=q_model.dtype)))

    def _joint_velocity_command_or_zero(self, command: torch.Tensor | None, q_model: torch.Tensor) -> torch.Tensor:
        if command is None:
            return torch.zeros_like(q_model)
        return self._to_model_velocity(command.to(device=self._device, dtype=q_model.dtype))

    def _revolute_pair_direction_jacobian(
        self, reference_direction: torch.Tensor, joint_axes: torch.Tensor, q_pair: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_envs = q_pair.shape[0]
        axis_0 = joint_axes[0].to(device=q_pair.device, dtype=q_pair.dtype).expand(num_envs, 3)
        axis_1_local = joint_axes[1].to(device=q_pair.device, dtype=q_pair.dtype).expand(num_envs, 3)
        reference_direction = reference_direction.to(device=q_pair.device, dtype=q_pair.dtype).expand(num_envs, 3)

        rotation_0 = _axis_angle_to_matrix_batch(axis_0, q_pair[:, 0])
        rotation_1 = _axis_angle_to_matrix_batch(axis_1_local, q_pair[:, 1])
        direction_after_joint_1 = torch.matmul(rotation_1, reference_direction.unsqueeze(-1)).squeeze(-1)
        direction = torch.matmul(rotation_0, direction_after_joint_1.unsqueeze(-1)).squeeze(-1)
        axis_1_world = torch.matmul(rotation_0, axis_1_local.unsqueeze(-1)).squeeze(-1)
        jacobian = torch.stack(
            (
                torch.cross(axis_0, direction, dim=-1),
                torch.cross(axis_1_world, direction, dim=-1),
            ),
            dim=-1,
        )
        return _normalize(direction, name="display target direction"), jacobian

    def _solve_display_revolute_pair_position(
        self,
        target: _DisplayTarget,
        target_direction: torch.Tensor,
        previous_position: torch.Tensor,
        previous_branch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the exact bounded position, branch, and validity mask; hold the previous pose on failure."""

        if (
            target.reference_direction is None
            or target.joint_axes is None
            or target.ik_position_limits is None
            or target.ik_coefficients is None
        ):
            raise RuntimeError("revolute_pair display target is missing IK geometry.")
        reference_direction = target.reference_direction.to(target_direction)
        axis_0, axis_1 = target.joint_axes.to(target_direction).unbind()
        cosine_coefficient, sine_coefficient, constant, amplitude, phase = target.ik_coefficients.to(
            target_direction
        ).unbind()
        joint_position_lower, joint_position_upper = target.ik_position_limits.to(target_direction).unbind(dim=-1)
        previous_position = previous_position.to(target_direction).clamp(joint_position_lower, joint_position_upper)
        previous_branch = previous_branch.to(device=target_direction.device, dtype=torch.long)
        input_valid = torch.isfinite(target_direction).all(dim=-1) & (
            (target_direction.square().sum(dim=-1) - 1.0).abs() <= _DISPLAY_IK_DIRECTION_TOL
        )
        target_direction = torch.where(input_valid.unsqueeze(-1), target_direction, torch.zeros_like(target_direction))
        target_axis_component = torch.matmul(target_direction, axis_0)
        cosine_argument = (target_axis_component - constant) / amplitude.clamp_min(_EPS)
        alpha = torch.acos(cosine_argument.clamp(-1.0, 1.0))
        q_1_candidates = torch.stack((phase + alpha, phase - alpha), dim=-1)
        sin_1 = torch.sin(q_1_candidates)
        cos_1 = torch.cos(q_1_candidates)
        source_direction = (
            cos_1.unsqueeze(-1) * reference_direction
            + sin_1.unsqueeze(-1) * torch.cross(axis_1, reference_direction, dim=-1)
            + (1.0 - cos_1).unsqueeze(-1) * axis_1 * torch.dot(axis_1, reference_direction)
        )
        source_axis_component = torch.matmul(source_direction, axis_0)
        source_projection = source_direction - axis_0 * source_axis_component.unsqueeze(-1)
        target_projection = target_direction - axis_0 * target_axis_component.unsqueeze(-1)
        q_0_candidates = torch.atan2(
            torch.sum(axis_0 * torch.cross(source_projection, target_projection.unsqueeze(1), dim=-1), dim=-1),
            torch.sum(source_projection * target_projection.unsqueeze(1), dim=-1),
        )
        positions = torch.stack((q_0_candidates, q_1_candidates), dim=-1)
        # Choose equivalent angles inside the bounds, including either representation of +/-pi.
        minimum_turn = torch.ceil((joint_position_lower - positions - _DISPLAY_IK_POSITION_TOL) / (2.0 * torch.pi))
        maximum_turn = torch.floor((joint_position_upper - positions + _DISPLAY_IK_POSITION_TOL) / (2.0 * torch.pi))
        turns = torch.round((previous_position.unsqueeze(1) - positions) / (2.0 * torch.pi)).clamp(
            minimum_turn, maximum_turn
        )
        positions = (positions + 2.0 * torch.pi * turns).clamp(joint_position_lower, joint_position_upper)
        candidate_directions, _ = self._revolute_pair_direction_jacobian(
            reference_direction, target.joint_axes, positions.reshape(-1, 2)
        )
        direction_error = (candidate_directions.reshape(-1, 2, 3) - target_direction.unsqueeze(1)).norm(dim=-1)
        direction_derivative = -cosine_coefficient * sin_1 + sine_coefficient * cos_1
        candidate_valid = (
            input_valid.unsqueeze(-1)
            & (cosine_argument.abs() <= 1.0 + _DISPLAY_IK_POSITION_TOL).unsqueeze(-1)
            & (minimum_turn <= maximum_turn).all(dim=-1)
            & (direction_derivative.abs() > _DISPLAY_IK_OBSERVABILITY_EPS)
            & (source_projection.norm(dim=-1) > _DISPLAY_IK_OBSERVABILITY_EPS)
            & (target_projection.norm(dim=-1) > _DISPLAY_IK_OBSERVABILITY_EPS).unsqueeze(-1)
            & (direction_error <= _DISPLAY_IK_DIRECTION_TOL)
        )
        continuity_error = (positions - previous_position.unsqueeze(1)).square().sum(dim=-1)
        continuity_error = torch.where(
            candidate_valid, continuity_error, torch.full_like(continuity_error, float("inf"))
        )
        nearest_branch = continuity_error.argmin(dim=-1)
        stored_branch = previous_branch.clamp(0, 1)
        retain_stored_branch = (
            (previous_branch >= 0)
            & (previous_branch < 2)
            & candidate_valid.gather(1, stored_branch.unsqueeze(-1)).squeeze(-1)
        )
        branch = torch.where(retain_stored_branch, stored_branch, nearest_branch)
        position = positions[torch.arange(target_direction.shape[0], device=target_direction.device), branch]
        valid = candidate_valid.any(dim=-1)
        return (
            torch.where(valid.unsqueeze(-1), position, previous_position),
            torch.where(valid, branch, previous_branch),
            valid,
        )

    def _display_revolute_pair_state(
        self,
        target: _DisplayTarget,
        previous_position: torch.Tensor,
        previous_branch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not hasattr(self, "_last_display_line_start_position"):
            raise RuntimeError("revolute_pair display target requested before rod line kinematics were recorded.")
        if target.reference_direction is None or target.joint_axes is None or target.ik_position_limits is None:
            raise RuntimeError("revolute_pair display target is missing IK geometry.")

        index = target.actuator_index
        start = self._last_display_line_start_position[:, index, :]
        end = self._last_display_line_end_position[:, index, :]
        start_velocity = self._last_display_line_start_velocity[:, index, :]
        end_velocity = self._last_display_line_end_velocity[:, index, :]
        line = end - start
        line_length = line.norm(dim=-1, keepdim=True).clamp_min(_EPS)
        line_direction = line / line_length
        line_velocity = end_velocity - start_velocity
        line_direction_velocity = (
            line_velocity - line_direction * torch.sum(line_direction * line_velocity, dim=-1, keepdim=True)
        ) / line_length

        line_direction = torch.where(
            torch.isfinite(line_direction_velocity).all(dim=-1, keepdim=True),
            line_direction,
            torch.zeros_like(line_direction),
        )
        reference_direction = target.reference_direction.to(device=start.device, dtype=start.dtype)
        joint_axes = target.joint_axes.to(device=start.device, dtype=start.dtype)
        q_pair, branch, valid = self._solve_display_revolute_pair_position(
            target,
            line_direction,
            previous_position,
            previous_branch,
        )
        _, jacobian = self._revolute_pair_direction_jacobian(reference_direction, joint_axes, q_pair)
        line_direction_velocity = torch.where(
            valid.unsqueeze(-1), line_direction_velocity, torch.zeros_like(line_direction_velocity)
        )
        regularization = _DISPLAY_IK_DAMPING_SQUARED * torch.eye(2, device=q_pair.device, dtype=q_pair.dtype)
        normal = torch.matmul(jacobian.transpose(-1, -2), jacobian) + regularization
        rhs = torch.matmul(jacobian.transpose(-1, -2), line_direction_velocity.unsqueeze(-1)).squeeze(-1)
        q_pair_velocity = torch.linalg.solve(normal, rhs.unsqueeze(-1)).squeeze(-1)
        joint_position_limits = target.ik_position_limits.to(device=q_pair.device, dtype=q_pair.dtype)
        limit_tolerance = _DISPLAY_IK_POSITION_TOL
        moving_below_lower = (q_pair <= joint_position_limits[:, 0] + limit_tolerance) & (q_pair_velocity < 0.0)
        moving_above_upper = (q_pair >= joint_position_limits[:, 1] - limit_tolerance) & (q_pair_velocity > 0.0)
        q_pair_velocity = torch.where(
            moving_below_lower | moving_above_upper,
            torch.zeros_like(q_pair_velocity),
            q_pair_velocity,
        )
        return q_pair, q_pair_velocity, branch, valid

    def _display_target_state(
        self,
        target: _DisplayTarget,
        actuator_position: torch.Tensor,
        actuator_velocity: torch.Tensor,
        previous_position: torch.Tensor,
        previous_branch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if target.width == 1:
            index = target.actuator_index
            return (
                actuator_position[:, index : index + 1],
                actuator_velocity[:, index : index + 1],
                previous_branch,
                torch.ones_like(previous_branch, dtype=torch.bool),
            )
        return self._display_revolute_pair_state(target, previous_position, previous_branch)

    def _record_display_joint_state(self, actuator_position: torch.Tensor, actuator_velocity: torch.Tensor):
        if not self._display_joint_targets:
            return

        position_targets = []
        velocity_targets = []
        validity_targets = []
        for target_index, target in enumerate(self._display_joint_targets):
            target_position, target_velocity, target_branch, target_valid = self._display_target_state(
                target,
                actuator_position,
                actuator_velocity,
                self._display_target_position_state[target_index],
                self._display_target_branch_state[target_index],
            )
            self._display_target_position_state[target_index].copy_(target_position.detach())
            self._display_target_branch_state[target_index].copy_(target_branch.detach())
            scale = target.position_scale.to(device=target_position.device, dtype=target_position.dtype)
            offset = target.position_offset.to(device=target_position.device, dtype=target_position.dtype)
            position_targets.append(target_position * scale + offset)
            velocity_targets.append(target_velocity * scale)
            validity_targets.append(target_valid.unsqueeze(-1).expand(-1, target.width))
        self._last_display_joint_position = torch.cat(position_targets, dim=-1)
        self._last_display_joint_velocity = torch.cat(velocity_targets, dim=-1)
        self._last_display_joint_ik_valid = torch.cat(validity_targets, dim=-1)
        self._display_ik_warnings.update(self._last_display_joint_ik_valid)

    def _record_actuator_state(self, actuator_position: torch.Tensor, actuator_velocity: torch.Tensor) -> None:
        self._last_actuator_position = actuator_position.detach()
        self._last_actuator_velocity = actuator_velocity.detach()

    def _apply_actuator_friction(self, effort: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """Extension point for opt-in drive friction; base models have no software loss."""
        return effort

    def _finalize_effort(self, control_action: ArticulationActions, tau_q_model: torch.Tensor) -> ArticulationActions:
        self.computed_effort = self._from_model_effort(tau_q_model)
        self.applied_effort = self._clip_effort(self.computed_effort)
        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort
        return control_action


class DualLinearPitchRollActuator(_PitchRollTransmissionActuator):
    """Dual linear-actuator parallel transmission for pitch/roll ankle joints."""

    cfg: DualLinearPitchRollActuatorCfg
    _display_scalar_source = "linear_length"
    _display_rod_source = "linear_rod_pose"

    def __init__(self, cfg: DualLinearPitchRollActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # The runtime stores Xform paths as provenance only. The Isaac Sim cfg generator resolves USD into tensors.
        self.geometry_xform_paths = {
            "base_anchor_5": cfg.base_anchor_5_xform,
            "base_anchor_6": cfg.base_anchor_6_xform,
            "foot_anchor_5": cfg.foot_anchor_5_xform,
            "foot_anchor_6": cfg.foot_anchor_6_xform,
        }
        self.base_anchors = _make_matrix(cfg.base_anchors, shape=(2, 3), device=self._device)
        self.foot_anchors = _make_matrix(cfg.foot_anchors, shape=(2, 3), device=self._device)
        _validate_pair_limits_input_shape("length_limit", cfg.length_limit, length=2, allow_scalar=False)
        self.length_limit = _make_pair_limits(
            cfg.length_limit,
            name="length_limit",
            length=2,
            device=self._device,
            default_min=0.0,
            default_max=float("inf"),
        )
        _validate_pair_limits_non_negative("length_limit", self.length_limit)
        self.linear_velocity_limit = _make_vector(
            cfg.linear_velocity_limit, length=2, device=self._device, default=float("inf")
        )
        self.force_limit = _make_vector(cfg.force_limit, length=2, device=self._device, default=float("inf"))
        _validate_vector_non_negative("linear_velocity_limit", self.linear_velocity_limit)
        _validate_vector_non_negative("force_limit", self.force_limit)
        self.linear_stiffness = _make_pd_gain(cfg.linear_stiffness, name="linear_stiffness", device=self._device)
        self.linear_damping = _make_pd_gain(cfg.linear_damping, name="linear_damping", device=self._device)
        self._last_length_jacobian = torch.zeros(self._num_envs, 2, 2, device=self._device)
        self._initialize_drive_feedback("linear")

    def compute_linear_kinematics(self, q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        point_positions, point_jacobians, _, _ = self._pitch_roll_kinematics.compute(q_model, self.foot_anchors)
        self._last_foot_anchor_positions = point_positions
        self._last_foot_anchor_jacobians = point_jacobians
        base_anchors = self.base_anchors.to(device=q_model.device, dtype=q_model.dtype)
        self._last_display_line_start_position = base_anchors.unsqueeze(0).expand(q_model.shape[0], 2, 3)
        self._last_display_line_end_position = point_positions
        delta = point_positions - base_anchors.unsqueeze(0)
        lengths = delta.norm(dim=-1).clamp_min(_EPS)
        unit_vectors = delta / lengths.unsqueeze(-1)
        length_jacobian = torch.einsum("nac,najc->naj", unit_vectors, point_jacobians)
        self._last_length_jacobian = length_jacobian
        self._record_jacobian_health(length_jacobian)
        return lengths, length_jacobian

    def _record_linear_display_lines(self, qd_model: torch.Tensor):
        if not any(target.source == "linear_rod_pose" for target in self._display_joint_targets):
            return
        self._last_display_line_start_velocity = torch.zeros_like(self._last_display_line_start_position)
        self._last_display_line_end_velocity = torch.einsum("najc,nj->nac", self._last_foot_anchor_jacobians, qd_model)

    def compute_actuator_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute linear actuator length, optional length rate, and transmission Jacobian.

        Args:
            joint_pos: Output joint positions in actuator group order.
            joint_vel: Optional output joint velocities in actuator group order.

        Returns:
            A tuple ``(position, velocity, jacobian)`` where position is linear actuator length.
        """

        q_model = self._to_model_position(joint_pos.to(device=self._device))
        self._record_position_limit_margin(q_model)
        position, jacobian = self.compute_linear_kinematics(q_model)
        if joint_vel is None:
            velocity = torch.zeros_like(position)
            qd_model = torch.zeros_like(q_model)
            self._record_linear_display_lines(qd_model)
            self._record_actuator_state(position, velocity)
            self._record_display_joint_state(position, velocity)
            return position, None, jacobian

        qd_model = self._to_model_velocity(joint_vel.to(device=self._device, dtype=position.dtype))
        velocity = torch.einsum("naj,nj->na", jacobian, qd_model)
        self._record_linear_display_lines(qd_model)
        self._record_actuator_state(position, velocity)
        self._record_display_joint_state(position, velocity)
        return position, velocity, jacobian

    def compute_control_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return feedback in the coordinate space selected by ``command_mode``.

        Output-joint command modes return the input articulation state directly. Linear
        command modes return the two physical actuator lengths and, when requested,
        their rates. In particular, ``stretch_diff`` feedback remains physical
        ``[length_0, length_1]`` rather than the command-space ``[stretch, difference]``.

        Args:
            joint_pos: Physical output-joint positions in actuator group order.
            joint_vel: Optional physical output-joint velocities in actuator group order.

        Returns:
            A tuple containing control-space position and optional velocity feedback.
        """

        if self.cfg.command_mode in ("joint_position", "output_joint_position", "joint_effort"):
            return joint_pos, joint_vel
        position, velocity, _ = self.compute_actuator_state(joint_pos, joint_vel)
        return position, velocity

    def _compute_drive_effort(self, control_action, q_model, qd_model, lengths, length_rates, length_jacobian):
        self._clear_joint_position_effort_chain()
        self._joint_position_control_details = None

        command_mode = self.cfg.command_mode
        if command_mode == "linear_position":
            length_command = (
                lengths
                if control_action.joint_positions is None
                else control_action.joint_positions.to(device=self._device, dtype=lengths.dtype)
            )
            length_velocity_command = self._command_or_zeros(control_action.joint_velocities, like=lengths)
            feedforward_force = self._command_or_zeros(control_action.joint_efforts, like=lengths)
            length_command = _clamp_by_limits(length_command, self.length_limit)
            length_velocity_command = torch.clamp(
                length_velocity_command, -self.linear_velocity_limit, self.linear_velocity_limit
            )
            linear_force = (
                _apply_pd_gain(self.linear_stiffness, length_command - lengths)
                + _apply_pd_gain(self.linear_damping, length_velocity_command - length_rates)
                + feedforward_force
            )
        elif command_mode == "stretch_diff":
            if control_action.joint_positions is None:
                length_command = lengths
            else:
                stretch_diff_command = control_action.joint_positions.to(device=self._device, dtype=lengths.dtype)
                length_command = torch.stack(
                    (
                        stretch_diff_command[:, 0] + stretch_diff_command[:, 1],
                        stretch_diff_command[:, 0] - stretch_diff_command[:, 1],
                    ),
                    dim=-1,
                )
            if control_action.joint_velocities is None:
                length_velocity_command = torch.zeros_like(lengths)
            else:
                stretch_diff_velocity_command = control_action.joint_velocities.to(
                    device=self._device, dtype=lengths.dtype
                )
                length_velocity_command = torch.stack(
                    (
                        stretch_diff_velocity_command[:, 0] + stretch_diff_velocity_command[:, 1],
                        stretch_diff_velocity_command[:, 0] - stretch_diff_velocity_command[:, 1],
                    ),
                    dim=-1,
                )
            feedforward_force = self._command_or_zeros(control_action.joint_efforts, like=lengths)
            length_command = _clamp_by_limits(length_command, self.length_limit)
            length_velocity_command = torch.clamp(
                length_velocity_command, -self.linear_velocity_limit, self.linear_velocity_limit
            )
            linear_force = (
                _apply_pd_gain(self.linear_stiffness, length_command - lengths)
                + _apply_pd_gain(self.linear_damping, length_velocity_command - length_rates)
                + feedforward_force
            )
        elif command_mode == "joint_position":
            q_command_model = self._joint_position_command_or_current(control_action.joint_positions, q_model)
            qd_command_model = self._joint_velocity_command_or_zero(control_action.joint_velocities, q_model)
            snapshot = self._snapshot_attrs(
                (
                    "_last_foot_anchor_positions",
                    "_last_foot_anchor_jacobians",
                    "_last_display_line_start_position",
                    "_last_display_line_end_position",
                    "_last_display_line_start_velocity",
                    "_last_display_line_end_velocity",
                    "_last_length_jacobian",
                    "_last_jacobian_det",
                    "_last_jacobian_cond",
                    "_last_jacobian_is_singular",
                    "_last_jacobian_solve_terms",
                    "_last_jacobian_health_source",
                )
            )
            length_command, length_jacobian_command = self.compute_linear_kinematics(q_command_model)
            self._restore_attrs(snapshot)
            length_velocity_command = torch.einsum("naj,nj->na", length_jacobian_command, qd_command_model)
            feedforward_force = self._command_or_zeros(control_action.joint_efforts, like=lengths)
            length_command = _clamp_by_limits(length_command, self.length_limit)
            length_velocity_command = torch.clamp(
                length_velocity_command, -self.linear_velocity_limit, self.linear_velocity_limit
            )
            linear_force_command = (
                _apply_pd_gain(self.linear_stiffness, length_command - lengths)
                + _apply_pd_gain(self.linear_damping, length_velocity_command - length_rates)
                + feedforward_force
            )
            linear_force = linear_force_command
            tau_q_model_command = torch.einsum("naj,na->nj", length_jacobian, linear_force_command)
        elif command_mode == "output_joint_position":
            q_command_model, qd_command_model, stiffness, damping, feedforward_effort, tau_q_model_command = (
                self._compute_output_joint_pd_terms(
                    control_action.joint_positions,
                    control_action.joint_velocities,
                    control_action.joint_efforts,
                    q_model,
                    qd_model,
                )
            )
            position_effort_model = stiffness * (q_command_model - q_model)
            velocity_effort_model = damping * (qd_command_model - qd_model)
            feedforward_effort_model = feedforward_effort
            linear_force_command = self._solve_actuator_effort_from_output_effort(
                length_jacobian, tau_q_model_command, reuse_health=True
            )
            linear_force = linear_force_command
        elif command_mode == "joint_effort":
            effort_command = self._command_or_zeros(control_action.joint_efforts, like=q_model)
            tau_q_model_command = self._to_model_effort(effort_command)
            linear_force = self._solve_actuator_effort_from_output_effort(
                length_jacobian, tau_q_model_command, reuse_health=True
            )
        else:
            raise ValueError(f"Unsupported linear transmission command mode: {command_mode}.")

        if command_mode in ("joint_position", "output_joint_position"):
            self._joint_position_control_details = dict(
                command_mode=command_mode,
                actuator_kind="linear",
                q_command_model=q_command_model,
                tau_q_model_command=tau_q_model_command,
                actuator_effort_command=linear_force_command,
                qd_command_model=qd_command_model if command_mode == "output_joint_position" else None,
                qd_model=qd_model if command_mode == "output_joint_position" else None,
                position_effort_model=position_effort_model if command_mode == "output_joint_position" else None,
                velocity_effort_model=velocity_effort_model if command_mode == "output_joint_position" else None,
                feedforward_effort_model=feedforward_effort_model if command_mode == "output_joint_position" else None,
            )
        return linear_force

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
        self._record_position_limit_margin(q_model)
        lengths, length_jacobian = self.compute_linear_kinematics(q_model)
        length_rates = torch.einsum("naj,nj->na", length_jacobian, qd_model)
        self._record_linear_display_lines(qd_model)
        self._record_actuator_state(lengths, length_rates)
        self._record_display_joint_state(lengths, length_rates)
        linear_force = self._compute_effort_with_feedback(
            control_action,
            q_model,
            qd_model,
            lengths,
            length_rates,
            length_jacobian,
            drive_position=drive_position,
            drive_velocity=drive_velocity,
        )
        # Controller estimates must not replace the physical mapping or display telemetry.
        linear_force = torch.clamp(linear_force, -self.force_limit, self.force_limit)
        linear_force = self._apply_actuator_friction(linear_force, length_rates)
        self._last_length_jacobian = length_jacobian
        if self._drive_feedback is not None:
            self._record_jacobian_health(length_jacobian)
        tau_q_model = torch.einsum("naj,na->nj", length_jacobian, linear_force)
        if self._joint_position_control_details is not None:
            self._record_joint_position_effort_chain(
                **self._joint_position_control_details, actuator_effort=linear_force, tau_q_model=tau_q_model
            )
        return self._finalize_effort(control_action, tau_q_model)


class DualRotaryCrankPitchRollActuator(_PitchRollTransmissionActuator):
    """Dual rotary-crank parallel transmission for pitch/roll ankle joints."""

    cfg: DualRotaryCrankPitchRollActuatorCfg
    _display_scalar_source = "motor_position"
    _display_rod_source = "rotary_rod_pose"

    def __init__(self, cfg: DualRotaryCrankPitchRollActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        if cfg.virtual_motor_names is None:
            self.virtual_motor_names = ["motor_5", "motor_6"]
        elif len(cfg.virtual_motor_names) == 2:
            self.virtual_motor_names = list(cfg.virtual_motor_names)
        else:
            raise ValueError("virtual_motor_names must contain exactly two names.")
        # The runtime stores Xform paths as provenance only. The Isaac Sim cfg generator resolves USD into tensors.
        self.geometry_xform_paths = {
            "foot_anchor_5": cfg.foot_anchor_5_xform,
            "foot_anchor_6": cfg.foot_anchor_6_xform,
            "motor_center_5": cfg.motor_center_5_xform,
            "motor_center_6": cfg.motor_center_6_xform,
            "crank_frame_5": cfg.crank_frame_5_xform,
            "crank_frame_6": cfg.crank_frame_6_xform,
            "crank_pin_reference_5": cfg.crank_pin_reference_5_xform,
            "crank_pin_reference_6": cfg.crank_pin_reference_6_xform,
        }
        self.foot_anchors = _make_matrix(cfg.foot_anchors, shape=(2, 3), device=self._device)
        self.motor_centers = _make_matrix(cfg.motor_centers, shape=(2, 3), device=self._device)
        self.crank_y_axes = _normalize(
            _make_matrix(cfg.crank_y_axes, shape=(2, 3), device=self._device),
            name="crank_y_axes",
        )
        self.crank_z_axes = _normalize(
            _make_matrix(cfg.crank_z_axes, shape=(2, 3), device=self._device),
            name="crank_z_axes",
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
        _validate_pair_limits_input_shape("motor_position_limit", cfg.motor_position_limit, length=2, allow_scalar=True)
        self.motor_position_limit = _make_pair_limits(
            cfg.motor_position_limit,
            name="motor_position_limit",
            length=2,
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
        _validate_vector_non_negative("motor_velocity_limit", self.motor_velocity_limit)
        _validate_vector_non_negative("motor_torque_limit", self.motor_torque_limit)
        self.motor_stiffness = _make_pd_gain(cfg.motor_stiffness, name="motor_stiffness", device=self._device)
        self.motor_damping = _make_pd_gain(cfg.motor_damping, name="motor_damping", device=self._device)
        self.constraint_phi_min = float(cfg.constraint_phi_min)
        if not 0.0 < self.constraint_phi_min < float("inf"):
            raise ValueError("constraint_phi_min must be finite and positive.")
        self._last_motor_jacobian = torch.zeros(self._num_envs, 2, 2, device=self._device)
        self._last_constraint_error = torch.zeros(self._num_envs, 2, device=self._device)
        self._last_reachability_margin = torch.zeros(self._num_envs, 2, device=self._device)
        self._last_constraint_unreachable = torch.zeros(self._num_envs, 2, dtype=torch.bool, device=self._device)
        self._last_dead_point_denominator = torch.zeros(self._num_envs, 2, device=self._device)
        self._last_dead_point_mask = torch.zeros(self._num_envs, 2, dtype=torch.bool, device=self._device)
        self._initialize_drive_feedback("rotary")

    @property
    def constraint_error(self) -> torch.Tensor:
        """Latest squared rotary rod-closure error for each motor."""

        return self._last_constraint_error

    @property
    def reachability_margin(self) -> torch.Tensor:
        """Latest inverse-kinematics reachability margin for each motor."""

        return self._last_reachability_margin

    @property
    def constraint_unreachable(self) -> torch.Tensor:
        """Latest mask of motors whose rotary rod closure is unreachable."""

        return self._last_constraint_unreachable

    @property
    def dead_point_denominator(self) -> torch.Tensor:
        """Latest unclamped rotary constraint derivative for each motor."""

        return self._last_dead_point_denominator

    @property
    def dead_point_is_singular(self) -> torch.Tensor:
        """Latest mask of motors at or near a crank dead point."""

        return self._last_dead_point_mask

    @property
    def is_singular(self) -> torch.Tensor:
        """Latest per-environment Jacobian, reachability, or dead-point singularity mask."""

        geometry_invalid = torch.any(self._last_constraint_unreachable | self._last_dead_point_mask, dim=-1)
        return self._last_jacobian_is_singular | geometry_invalid

    def _compute_crank_pin(self, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sin_phi = torch.sin(phi).unsqueeze(-1)
        cos_phi = torch.cos(phi).unsqueeze(-1)
        centers = self.motor_centers.to(device=phi.device, dtype=phi.dtype).unsqueeze(0)
        radius = self.crank_radius.to(device=phi.device, dtype=phi.dtype).view(1, 2, 1)
        y_axes = self.crank_y_axes.to(device=phi.device, dtype=phi.dtype).unsqueeze(0)
        z_axes = self.crank_z_axes.to(device=phi.device, dtype=phi.dtype).unsqueeze(0)
        crank_pin = centers + radius * (-sin_phi * y_axes + cos_phi * z_axes)
        dcrank_dphi = radius * (-cos_phi * y_axes - sin_phi * z_axes)
        return crank_pin, dcrank_dphi

    def compute_motor_kinematics(self, q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        point_positions, point_jacobians, _, _ = self._pitch_roll_kinematics.compute(q_model, self.foot_anchors)
        self._last_foot_anchor_positions = point_positions
        self._last_foot_anchor_jacobians = point_jacobians
        motor_centers = self.motor_centers.to(device=q_model.device, dtype=q_model.dtype)
        crank_radius = self.crank_radius.to(device=q_model.device, dtype=q_model.dtype)
        crank_y_axes = self.crank_y_axes.to(device=q_model.device, dtype=q_model.dtype)
        crank_z_axes = self.crank_z_axes.to(device=q_model.device, dtype=q_model.dtype)
        rod_length = self.rod_length.to(device=q_model.device, dtype=q_model.dtype)
        motor_sign = self.motor_sign.to(device=q_model.device, dtype=q_model.dtype)
        motor_phase_offset = self.motor_phase_offset.to(device=q_model.device, dtype=q_model.dtype)
        branch_sign = self.branch_sign.to(device=q_model.device, dtype=q_model.dtype)
        delta = motor_centers.unsqueeze(0) - point_positions
        a = -2.0 * crank_radius.view(1, 2) * torch.sum(delta * crank_y_axes.unsqueeze(0), dim=-1)
        b = 2.0 * crank_radius.view(1, 2) * torch.sum(delta * crank_z_axes.unsqueeze(0), dim=-1)
        c = rod_length.view(1, 2) ** 2 - torch.sum(delta * delta, dim=-1) - crank_radius.view(1, 2) ** 2

        amplitude = torch.sqrt(a * a + b * b)
        safe_amplitude = amplitude.clamp_min(torch.finfo(q_model.dtype).tiny)
        ratio = torch.clamp(c / safe_amplitude, -1.0, 1.0)
        gamma = torch.atan2(a, b)
        phi = gamma + branch_sign.view(1, 2) * torch.acos(ratio)
        motor_position = (phi - motor_phase_offset.view(1, 2)) / motor_sign.view(1, 2)

        crank_pin, dcrank_dphi = self._compute_crank_pin(phi)
        rod_vector = crank_pin - point_positions
        numerator = torch.einsum("nac,najc->naj", rod_vector, point_jacobians)
        denominator = motor_sign.view(1, 2) * torch.sum(rod_vector * dcrank_dphi, dim=-1)
        reachability_margin = amplitude - torch.abs(c)
        delta_squared = torch.sum(delta * delta, dim=-1)
        geometry_scale_squared = torch.maximum(
            delta_squared,
            torch.maximum(rod_length.view(1, 2) ** 2, crank_radius.view(1, 2) ** 2),
        ).clamp_min(torch.finfo(q_model.dtype).tiny)
        reachability_tolerance = 16.0 * torch.finfo(q_model.dtype).eps * geometry_scale_squared
        constraint_unreachable = reachability_margin < -reachability_tolerance
        self._last_dead_point_denominator = denominator
        self._last_dead_point_mask = denominator.abs() < self.constraint_phi_min
        invalid_geometry = constraint_unreachable | self._last_dead_point_mask
        denominator_sign = torch.where(denominator >= 0.0, torch.ones_like(denominator), -torch.ones_like(denominator))
        denominator = torch.where(
            self._last_dead_point_mask,
            denominator_sign * self.constraint_phi_min,
            denominator,
        )
        motor_jacobian = numerator / denominator.unsqueeze(-1)
        motor_jacobian = torch.where(invalid_geometry.unsqueeze(-1), torch.zeros_like(motor_jacobian), motor_jacobian)
        phi_jacobian = motor_sign.view(1, 2, 1) * motor_jacobian
        crank_pin_jacobian = torch.einsum("nac,naj->najc", dcrank_dphi, phi_jacobian)
        self._last_crank_pin_positions = crank_pin
        self._last_crank_pin_jacobians = crank_pin_jacobian
        self._last_display_line_start_position = crank_pin
        self._last_display_line_end_position = point_positions

        self._last_motor_jacobian = motor_jacobian
        self._last_constraint_error = torch.sum(rod_vector * rod_vector, dim=-1) - rod_length.view(1, 2) ** 2
        self._last_reachability_margin = reachability_margin
        self._last_constraint_unreachable = constraint_unreachable
        self._record_jacobian_health(motor_jacobian)
        return motor_position, motor_jacobian

    def _record_rotary_display_lines(self, qd_model: torch.Tensor):
        if not any(target.source == "rotary_rod_pose" for target in self._display_joint_targets):
            return
        self._last_display_line_start_velocity = torch.einsum("najc,nj->nac", self._last_crank_pin_jacobians, qd_model)
        self._last_display_line_end_velocity = torch.einsum("najc,nj->nac", self._last_foot_anchor_jacobians, qd_model)

    def compute_actuator_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute motor angle, optional motor velocity, and transmission Jacobian.

        Args:
            joint_pos: Output joint positions in actuator group order.
            joint_vel: Optional output joint velocities in actuator group order.

        Returns:
            A tuple ``(position, velocity, jacobian)`` where position is virtual motor angle.
        """

        q_model = self._to_model_position(joint_pos.to(device=self._device))
        self._record_position_limit_margin(q_model)
        position, jacobian = self.compute_motor_kinematics(q_model)
        if joint_vel is None:
            velocity = torch.zeros_like(position)
            qd_model = torch.zeros_like(q_model)
            self._record_rotary_display_lines(qd_model)
            self._record_actuator_state(position, velocity)
            self._record_display_joint_state(position, velocity)
            return position, None, jacobian

        qd_model = self._to_model_velocity(joint_vel.to(device=self._device, dtype=position.dtype))
        velocity = torch.einsum("naj,nj->na", jacobian, qd_model)
        self._record_rotary_display_lines(qd_model)
        self._record_actuator_state(position, velocity)
        self._record_display_joint_state(position, velocity)
        return position, velocity, jacobian

    def compute_control_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return feedback in the coordinate space selected by ``command_mode``.

        Output-joint command modes return the input articulation state directly. Motor
        command modes return the two virtual motor angles and, when requested, their
        rates.

        Args:
            joint_pos: Physical output-joint positions in actuator group order.
            joint_vel: Optional physical output-joint velocities in actuator group order.

        Returns:
            A tuple containing control-space position and optional velocity feedback.
        """

        if self.cfg.command_mode in ("joint_position", "output_joint_position", "joint_effort"):
            return joint_pos, joint_vel
        position, velocity, _ = self.compute_actuator_state(joint_pos, joint_vel)
        return position, velocity

    def _compute_drive_effort(self, control_action, q_model, qd_model, motor_position, motor_velocity, motor_jacobian):
        self._clear_joint_position_effort_chain()
        self._joint_position_control_details = None

        command_mode = self.cfg.command_mode
        if command_mode == "motor_position":
            motor_position_command = (
                motor_position
                if control_action.joint_positions is None
                else control_action.joint_positions.to(device=self._device, dtype=motor_position.dtype)
            )
            motor_velocity_command = self._command_or_zeros(control_action.joint_velocities, like=motor_position)
            feedforward_torque = self._command_or_zeros(control_action.joint_efforts, like=motor_position)
            motor_position_command = _clamp_by_limits(motor_position_command, self.motor_position_limit)
            motor_velocity_command = torch.clamp(
                motor_velocity_command, -self.motor_velocity_limit, self.motor_velocity_limit
            )
            motor_torque = (
                _apply_pd_gain(self.motor_stiffness, motor_position_command - motor_position)
                + _apply_pd_gain(self.motor_damping, motor_velocity_command - motor_velocity)
                + feedforward_torque
            )
        elif command_mode == "joint_position":
            q_command_model = self._joint_position_command_or_current(control_action.joint_positions, q_model)
            qd_command_model = self._joint_velocity_command_or_zero(control_action.joint_velocities, q_model)
            snapshot = self._snapshot_attrs(
                (
                    "_last_foot_anchor_positions",
                    "_last_foot_anchor_jacobians",
                    "_last_crank_pin_positions",
                    "_last_crank_pin_jacobians",
                    "_last_display_line_start_position",
                    "_last_display_line_end_position",
                    "_last_display_line_start_velocity",
                    "_last_display_line_end_velocity",
                    "_last_motor_jacobian",
                    "_last_constraint_error",
                    "_last_reachability_margin",
                    "_last_constraint_unreachable",
                    "_last_dead_point_denominator",
                    "_last_dead_point_mask",
                    "_last_jacobian_det",
                    "_last_jacobian_cond",
                    "_last_jacobian_is_singular",
                    "_last_jacobian_solve_terms",
                    "_last_jacobian_health_source",
                )
            )
            motor_position_command, motor_jacobian_command = self.compute_motor_kinematics(q_command_model)
            self._restore_attrs(snapshot)
            motor_velocity_command = torch.einsum("naj,nj->na", motor_jacobian_command, qd_command_model)
            feedforward_torque = self._command_or_zeros(control_action.joint_efforts, like=motor_position)
            motor_position_command = _clamp_by_limits(motor_position_command, self.motor_position_limit)
            motor_velocity_command = torch.clamp(
                motor_velocity_command, -self.motor_velocity_limit, self.motor_velocity_limit
            )
            motor_torque_command = (
                _apply_pd_gain(self.motor_stiffness, motor_position_command - motor_position)
                + _apply_pd_gain(self.motor_damping, motor_velocity_command - motor_velocity)
                + feedforward_torque
            )
            motor_torque = motor_torque_command
            tau_q_model_command = torch.einsum("naj,na->nj", motor_jacobian, motor_torque_command)
        elif command_mode == "output_joint_position":
            q_command_model, qd_command_model, stiffness, damping, feedforward_effort, tau_q_model_command = (
                self._compute_output_joint_pd_terms(
                    control_action.joint_positions,
                    control_action.joint_velocities,
                    control_action.joint_efforts,
                    q_model,
                    qd_model,
                )
            )
            position_effort_model = stiffness * (q_command_model - q_model)
            velocity_effort_model = damping * (qd_command_model - qd_model)
            feedforward_effort_model = feedforward_effort
            motor_torque_command = self._solve_actuator_effort_from_output_effort(
                motor_jacobian, tau_q_model_command, reuse_health=True
            )
            motor_torque = motor_torque_command
        elif command_mode == "motor_effort":
            motor_torque = self._command_or_zeros(control_action.joint_efforts, like=motor_position)
        elif command_mode == "joint_effort":
            effort_command = self._command_or_zeros(control_action.joint_efforts, like=q_model)
            tau_q_model_command = self._to_model_effort(effort_command)
            motor_torque = self._solve_actuator_effort_from_output_effort(
                motor_jacobian, tau_q_model_command, reuse_health=True
            )
        else:
            raise ValueError(f"Unsupported rotary crank transmission command mode: {command_mode}.")

        if command_mode in ("joint_position", "output_joint_position"):
            self._joint_position_control_details = dict(
                command_mode=command_mode,
                actuator_kind="rotary",
                q_command_model=q_command_model,
                tau_q_model_command=tau_q_model_command,
                actuator_effort_command=motor_torque_command,
                qd_command_model=qd_command_model if command_mode == "output_joint_position" else None,
                qd_model=qd_model if command_mode == "output_joint_position" else None,
                position_effort_model=position_effort_model if command_mode == "output_joint_position" else None,
                velocity_effort_model=velocity_effort_model if command_mode == "output_joint_position" else None,
                feedforward_effort_model=feedforward_effort_model if command_mode == "output_joint_position" else None,
            )
        return motor_torque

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
        self._record_position_limit_margin(q_model)
        motor_position, motor_jacobian = self.compute_motor_kinematics(q_model)
        motor_velocity = torch.einsum("naj,nj->na", motor_jacobian, qd_model)
        self._record_rotary_display_lines(qd_model)
        self._record_actuator_state(motor_position, motor_velocity)
        self._record_display_joint_state(motor_position, motor_velocity)
        motor_torque = self._compute_effort_with_feedback(
            control_action,
            q_model,
            qd_model,
            motor_position,
            motor_velocity,
            motor_jacobian,
            drive_position=drive_position,
            drive_velocity=drive_velocity,
        )
        motor_torque = torch.clamp(motor_torque, -self.motor_torque_limit, self.motor_torque_limit)
        motor_torque = self._apply_actuator_friction(motor_torque, motor_velocity)
        self._last_motor_jacobian = motor_jacobian
        if self._drive_feedback is not None:
            self._record_jacobian_health(motor_jacobian)
        tau_q_model = torch.einsum("naj,na->nj", motor_jacobian, motor_torque)
        if self._joint_position_control_details is not None:
            self._record_joint_position_effort_chain(
                **self._joint_position_control_details, actuator_effort=motor_torque, tau_q_model=tau_q_model
            )
        return self._finalize_effort(control_action, tau_q_model)


class DelayedDualLinearPitchRollActuator(_DelayedTransmissionActuator, DualLinearPitchRollActuator):
    """Type 2 transmission with delayed commands and current-state display targets."""


class DelayedDualRotaryCrankPitchRollActuator(_DelayedTransmissionActuator, DualRotaryCrankPitchRollActuator):
    """Type 3 transmission with delayed commands and current-state display targets."""
