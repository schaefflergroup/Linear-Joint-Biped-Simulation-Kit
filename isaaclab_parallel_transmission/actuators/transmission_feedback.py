# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Drive-encoder state reconstruction, independent of the simulator.

All output coordinates use model order/sign/offset. Geometry callbacks must be
side-effect free: evaluating an estimate must never replace plant telemetry.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .actuator_parallel_transmission_cfg import DriveFeedbackCfg


@dataclass
class DriveFeedbackState:
    """A reconstructed sample; callers must check ``valid`` before using it.

    Joint coordinates are model coordinates. Drive coordinates are calibrated
    lengths (m) or motor angles (rad), never display-joint coordinates.
    """

    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    drive_position: torch.Tensor
    drive_velocity: torch.Tensor
    jacobian: torch.Tensor
    residual: torch.Tensor
    valid: torch.Tensor

    def require_valid(self) -> None:
        """Surface a reconstruction fault instead of substituting plant state."""
        if not bool(self.valid.all()):
            indices = (~self.valid).nonzero(as_tuple=False).flatten().tolist()
            raise RuntimeError(
                f"Drive feedback reconstruction failed for environments {indices[:16]}. "
                "Check encoder calibration, assembly branch, working range, residual, and singularities."
            )


def _solve_feedback_system(
    matrix: torch.Tensor, rhs: torch.Tensor, minimum: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve a 1x1/2x2 system and test its smallest singular value without an SVD."""
    if matrix.shape[-1] == 1:
        determinant = matrix[:, 0, 0]
        valid = determinant.abs() >= minimum
        solution = rhs / torch.where(valid, determinant, torch.ones_like(determinant)).unsqueeze(-1)
    else:
        a, b = matrix[:, 0, 0], matrix[:, 0, 1]
        c, d = matrix[:, 1, 0], matrix[:, 1, 1]
        determinant = a * d - b * c
        squared_norm = a.square() + b.square() + c.square() + d.square()
        discriminant = (squared_norm.square() - 4.0 * determinant.square()).clamp_min(0.0)
        maximum = torch.sqrt(0.5 * (squared_norm + torch.sqrt(discriminant)))
        smallest = determinant.abs() / maximum.clamp_min(torch.finfo(matrix.dtype).tiny)
        valid = smallest >= minimum
        denominator = torch.where(valid, determinant, torch.ones_like(determinant))
        solution = torch.stack((d * rhs[:, 0] - b * rhs[:, 1], a * rhs[:, 1] - c * rhs[:, 0]), dim=-1)
        solution = solution / denominator.unsqueeze(-1)
    valid = valid & torch.isfinite(matrix).all(dim=(-1, -2)) & torch.isfinite(rhs).all(dim=-1)
    return torch.where(valid.unsqueeze(-1), solution, torch.zeros_like(solution)), valid, torch.sign(determinant)


class DriveStateEstimator:
    """Bounded, branch-local reconstruction from a batch of encoder samples.

    ``forward(q)`` returns canonical drive position and ``da/dq``. ``equations``
    returns closure residual, its output-coordinate Jacobian, and its diagonal
    drive-coordinate derivative. All closure residuals are lengths in metres,
    including the fixed-rod residuals for rotary-crank mechanisms.

    A configured home pose, not simulator state, seeds the first solve. The
    configured working box must identify one assembly branch. Invalid samples
    never update the warm start, and are explicitly marked invalid.
    """

    def __init__(
        self,
        cfg: DriveFeedbackCfg,
        *,
        forward: Callable,
        equations: Callable,
        num_envs: int,
        num_joints: int,
        device: str,
        inverse: Callable | None = None,
    ):
        self.cfg = cfg
        if num_joints not in (1, 2):
            raise ValueError("Drive feedback supports one or two output coordinates.")
        self.forward = forward
        self.equations = equations
        self.inverse = inverse
        self._shape = (num_envs, num_joints)
        self._device = device
        self.initial_position = torch.as_tensor(cfg.initial_joint_position, device=device, dtype=torch.float32)
        self.limits = torch.as_tensor(cfg.joint_position_limits, device=device, dtype=torch.float32)
        if self.initial_position.shape != (num_joints,) or self.limits.shape != (num_joints, 2):
            raise ValueError("Drive feedback home and working limits must match the model-coordinate output count.")
        if (
            not torch.isfinite(self.initial_position).all()
            or not torch.isfinite(self.limits).all()
            or not (self.limits[:, 0] < self.limits[:, 1]).all()
            or not ((self.initial_position >= self.limits[:, 0]) & (self.initial_position <= self.limits[:, 1])).all()
        ):
            raise ValueError("Drive feedback requires finite ordered working limits containing its home pose.")
        if type(cfg.max_iterations) is not int or cfg.max_iterations < 1:
            raise ValueError("Drive feedback max_iterations must be a positive integer.")
        for name in ("residual_tolerance", "jacobian_min", "joint_step_limit"):
            value = float(getattr(cfg, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"Drive feedback {name} must be finite and positive.")
        self.position_scale = torch.as_tensor(cfg.position_scale, device=device, dtype=torch.float32)
        self.position_offset = torch.as_tensor(cfg.position_offset, device=device, dtype=torch.float32)
        for name, value in (("position_scale", self.position_scale), ("position_offset", self.position_offset)):
            if value.shape not in ((), (num_joints,)) or not torch.isfinite(value).all():
                raise ValueError(f"Drive feedback {name} must be finite and scalar or match the drive count.")
        if (self.position_scale == 0.0).any():
            raise ValueError("Drive feedback position_scale must be non-zero.")

        home = self.initial_position.unsqueeze(0)
        drive_home, _ = forward(home)
        home_residual, home_matrix, home_derivative = equations(home, drive_home)
        _, home_valid, self._branch_sign = _solve_feedback_system(home_matrix, torch.zeros_like(home), cfg.jacobian_min)
        if not (
            home_valid
            & (home_residual.abs().amax(dim=-1) <= cfg.residual_tolerance)
            & (home_derivative.abs() > 0.0).all(dim=-1)
        ).all():
            raise ValueError("Drive feedback home pose is singular or on an invalid assembly branch.")
        if num_joints == 1:
            samples = torch.linspace(self.limits[0, 0], self.limits[0, 1], 257, device=device).unsqueeze(-1)
        else:
            axes = [torch.linspace(bounds[0], bounds[1], 17, device=device) for bounds in self.limits]
            samples = torch.cartesian_prod(*axes)
        # A startup grid rejects obvious branch crossings. It is not a proof of
        # global uniqueness; calibrate the working box and retain a known home.
        drive_samples, _ = forward(samples)
        residual, matrix, derivative = equations(samples, drive_samples)
        _, valid, sign = _solve_feedback_system(matrix, torch.zeros_like(samples), cfg.jacobian_min)
        if not (
            valid
            & (sign == self._branch_sign)
            & (residual.abs().amax(dim=-1) <= cfg.residual_tolerance)
            & (derivative.abs() > 0.0).all(dim=-1)
        ).all():
            raise ValueError("Drive feedback working range must remain on one non-singular assembly branch.")
        self._position = self.initial_position.expand(num_envs, num_joints).clone()
        self.state: DriveFeedbackState | None = None
        self.reset_generation = 0

    def reset(self, env_ids=None) -> None:
        indices = slice(None) if env_ids is None else env_ids
        self._position[indices] = self.initial_position
        self.reset_generation += 1
        if self.state is not None:
            # A sample created in inference mode may be reset outside that context.
            self.state.valid = self.state.valid.clone()
            self.state.valid[indices] = False

    def encode(self, position: torch.Tensor, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate raw ideal encoder samples; used only by the simulation adapter."""
        return (position - self.position_offset) / self.position_scale, velocity / self.position_scale

    def update(self, position: torch.Tensor, velocity: torch.Tensor) -> DriveFeedbackState:
        """Reconstruct from raw encoder position/rate without reading simulator state."""
        if position.shape != self._shape or velocity.shape != self._shape:
            raise ValueError(f"Drive feedback tensors must have shape {self._shape}.")
        drive = position.to(device=self._device, dtype=self._position.dtype)
        drive = drive * self.position_scale + self.position_offset
        drive_rate = velocity.to(device=self._device, dtype=self._position.dtype) * self.position_scale
        valid_input = torch.isfinite(drive).all(dim=-1) & torch.isfinite(drive_rate).all(dim=-1)
        q = self._position.clone()
        lower = self.limits[:, 0].expand_as(q).clone()
        upper = self.limits[:, 1].expand_as(q).clone()
        if self.inverse is not None:
            q = self.inverse(drive, q)
        else:
            for _ in range(self.cfg.max_iterations):
                residual, matrix, _ = self.equations(q, drive)
                step, valid, sign = _solve_feedback_system(matrix, -residual, self.cfg.jacobian_min)
                valid = valid & (sign == self._branch_sign)
                if q.shape[-1] == 1:
                    above = residual * self._branch_sign.unsqueeze(-1) > 0.0
                    upper = torch.where(above, q, upper)
                    lower = torch.where(above, lower, q)
                    candidate = q + step
                    inside = (candidate >= lower) & (candidate <= upper) & valid.unsqueeze(-1)
                    candidate = torch.where(inside, candidate, 0.5 * (lower + upper))
                else:
                    step = step.clamp(-self.cfg.joint_step_limit, self.cfg.joint_step_limit)
                    candidate = torch.maximum(torch.minimum(q + step, upper), lower)
                    candidate = torch.where(valid.unsqueeze(-1), candidate, q)
                converged = residual.abs().amax(dim=-1) <= self.cfg.residual_tolerance
                q = torch.where(converged.unsqueeze(-1), q, candidate)

        residual, matrix, drive_derivative = self.equations(q, drive)
        qd, valid, sign = _solve_feedback_system(matrix, -drive_derivative * drive_rate, self.cfg.jacobian_min)
        in_range = ((q >= self.limits[:, 0]) & (q <= self.limits[:, 1])).all(dim=-1)
        residual_norm = residual.abs().amax(dim=-1)
        valid = (
            valid
            & valid_input
            & in_range
            & (sign == self._branch_sign)
            & (residual_norm <= self.cfg.residual_tolerance)
            & torch.isfinite(qd).all(dim=-1)
            & (drive_derivative.abs() > 0.0).all(dim=-1)
        )
        denominator = torch.where(drive_derivative != 0.0, drive_derivative, torch.ones_like(drive_derivative))
        jacobian = -matrix / denominator.unsqueeze(-1)
        valid = valid & torch.isfinite(jacobian).all(dim=(-1, -2))
        self._position.copy_(torch.where(valid.unsqueeze(-1), q, self._position))
        self.state = DriveFeedbackState(q, qd, drive, drive_rate, jacobian, residual_norm, valid)
        return self.state


class _DriveFeedbackMixin:
    """Optional sensor/controller boundary shared by full and fast actuators."""

    def _initialize_drive_feedback(self, kind: str) -> None:
        self._drive_feedback = None
        if self.cfg.feedback_mode not in ("joint_state", "drive_state"):
            raise ValueError(f"Unsupported transmission feedback mode: {self.cfg.feedback_mode}.")
        if self.cfg.feedback_mode == "joint_state":
            return
        if self.cfg.drive_feedback is None:
            raise ValueError("feedback_mode='drive_state' requires drive_feedback calibration and working limits.")
        self._feedback_kind = kind
        self._drive_feedback = DriveStateEstimator(
            self.cfg.drive_feedback,
            forward=self._feedback_forward,
            equations=self._feedback_equations,
            inverse=self._feedback_three_bar_inverse if kind == "three_bar" else None,
            num_envs=self._num_envs,
            num_joints=self.num_joints,
            device=self._device,
        )

    def _feedback_points(self, q_model):
        if hasattr(self, "_kinematics"):
            points, pitch, roll = self._kinematics.compute(q_model)
            return points, torch.stack((pitch, roll), dim=2)
        points, jacobian, _, _ = self._pitch_roll_kinematics.compute(q_model, self.foot_anchors)
        return points, jacobian

    def _feedback_forward(self, q_model):
        """Side-effect-free geometry: never modifies physical/display caches."""
        if self._feedback_kind in ("three_bar", "four_bar"):
            position, jacobian = self._compute_linkage_kinematics(q_model, record=False)
            return position, jacobian.unsqueeze(-1)
        points, point_jacobian = self._feedback_points(q_model)
        if self._feedback_kind == "linear":
            delta = points - self.base_anchors.unsqueeze(0)
            length = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1.0e-8)
            jacobian = torch.einsum("nac,najc->naj", delta / length.unsqueeze(-1), point_jacobian)
            return length, jacobian
        delta = self.motor_centers.unsqueeze(0) - points
        radius = self.crank_radius.unsqueeze(0)
        a = -2.0 * radius * (delta * self.crank_y_axes.unsqueeze(0)).sum(dim=-1)
        b = 2.0 * radius * (delta * self.crank_z_axes.unsqueeze(0)).sum(dim=-1)
        c = self.rod_length.unsqueeze(0).square() - delta.square().sum(dim=-1) - radius.square()
        amplitude = torch.sqrt(a.square() + b.square()).clamp_min(torch.finfo(q_model.dtype).tiny)
        phi = torch.atan2(a, b) + self.branch_sign.unsqueeze(0) * torch.acos((c / amplitude).clamp(-1.0, 1.0))
        motor = (phi - self.motor_phase_offset.unsqueeze(0)) / self.motor_sign.unsqueeze(0)
        _, matrix, derivative = self._feedback_equations(q_model, motor)
        denominator = torch.where(derivative != 0.0, derivative, torch.ones_like(derivative))
        return motor, -matrix / denominator.unsqueeze(-1)

    def _feedback_equations(self, q_model, drive):
        if self._feedback_kind != "rotary":
            position, jacobian = self._feedback_forward(q_model)
            return position - drive, jacobian, -torch.ones_like(position)
        points, point_jacobian = self._feedback_points(q_model)
        phi = drive * self.motor_sign.unsqueeze(0) + self.motor_phase_offset.unsqueeze(0)
        crank, derivative = self._compute_crank_pin(phi)
        rod = crank - points
        length = torch.linalg.vector_norm(rod, dim=-1).clamp_min(1.0e-8)
        direction = rod / length.unsqueeze(-1)
        matrix = -torch.einsum("nac,najc->naj", direction, point_jacobian)
        raw_drive_derivative = (rod * derivative).sum(dim=-1) * self.motor_sign.unsqueeze(0)
        drive_derivative = raw_drive_derivative / length
        # The phase interval identifies the configured, unwrapped crank branch.
        delta = self.motor_centers.unsqueeze(0) - points
        a = -(delta * self.crank_y_axes.unsqueeze(0)).sum(dim=-1)
        b = (delta * self.crank_z_axes.unsqueeze(0)).sum(dim=-1)
        branch_phase = (phi - torch.atan2(a, b)) * self.branch_sign.unsqueeze(0)
        valid = (
            (raw_drive_derivative.abs() >= self.constraint_phi_min) & (branch_phase >= 0.0) & (branch_phase <= math.pi)
        )
        return (
            length - self.rod_length.unsqueeze(0),
            torch.where(valid.unsqueeze(-1), matrix, torch.zeros_like(matrix)),
            torch.where(valid, drive_derivative, torch.zeros_like(drive_derivative)),
        )

    def _feedback_three_bar_inverse(self, drive, previous):
        axis = self._joint_axis
        arm = self._driven_pin_home - self._output_pivot
        delta = self._output_pivot - self._actuator_mount
        axial = torch.dot(arm, axis)
        alpha = torch.dot(delta, arm - axial * axis)
        beta = torch.dot(delta, torch.cross(axis, arm, dim=-1))
        phase = torch.atan2(beta, alpha)
        amplitude = torch.sqrt(alpha.square() + beta.square())
        constant = delta.square().sum() + arm.square().sum() + 2.0 * axial * torch.dot(delta, axis)
        home = (self._drive_feedback.initial_position - self._joint_position_offset) * self._joint_sign
        branch = torch.sign(torch.sin(home - phase))
        angle = phase + branch * torch.acos(((drive.square() - constant) / (2.0 * amplitude)).clamp(-1.0, 1.0))
        previous_angle = (previous - self._joint_position_offset) * self._joint_sign
        angle = angle + 2.0 * math.pi * torch.round((previous_angle - angle) / (2.0 * math.pi))
        return angle * self._joint_sign + self._joint_position_offset

    def estimate_from_drive_state(self, drive_position, drive_velocity) -> DriveFeedbackState:
        """Update controller feedback from raw encoder tensors; no simulator input."""
        if self._drive_feedback is None:
            raise RuntimeError("Drive feedback reconstruction is not enabled for this actuator.")
        state = self._drive_feedback.update(drive_position, drive_velocity)
        state.require_valid()
        return state

    def _prepare_drive_feedback(self, plant_position, plant_velocity, drive_position=None, drive_velocity=None):
        if self._drive_feedback is None:
            raise RuntimeError("Explicit drive samples require feedback_mode='drive_state'.")
        if drive_position is None and drive_velocity is None:
            drive_position, drive_velocity = self._drive_feedback.encode(plant_position, plant_velocity)
        elif drive_position is None or drive_velocity is None:
            raise ValueError("Provide both encoder position and velocity.")
        return self.estimate_from_drive_state(drive_position, drive_velocity)

    def refresh_drive_feedback(self, joint_pos, joint_vel) -> DriveFeedbackState:
        """Simulation sensor adapter, also used for fresh post-step observations."""
        position, jacobian = self._feedback_forward(self._to_model_position(joint_pos))
        velocity = torch.einsum("naj,nj->na", jacobian, self._to_model_velocity(joint_vel))
        return self._prepare_drive_feedback(position, velocity)

    def get_estimated_joint_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the latest valid estimate in physical actuator-group coordinates."""
        if self._drive_feedback is None or self._drive_feedback.state is None:
            raise RuntimeError("No drive feedback sample is available; initialize it before reading observations.")
        state = self._drive_feedback.state
        state.require_valid()
        return (
            self._from_model_effort(state.joint_position - self._joint_position_offset),
            self._from_model_effort(state.joint_velocity),
        )

    def _compute_effort_with_feedback(
        self,
        action,
        q_model,
        qd_model,
        position,
        velocity,
        jacobian,
        *,
        drive_position=None,
        drive_velocity=None,
    ):
        if self._drive_feedback is not None or drive_position is not None or drive_velocity is not None:
            state = self._prepare_drive_feedback(position, velocity, drive_position, drive_velocity)
            q_model, qd_model = state.joint_position, state.joint_velocity
            position, velocity = state.drive_position, state.drive_velocity
            jacobian = state.jacobian.squeeze(-1) if self.num_joints == 1 else state.jacobian
        return self._compute_drive_effort(action, q_model, qd_model, position, velocity, jacobian)

    def compute_from_drive_state(self, control_action, drive_position, drive_velocity) -> torch.Tensor:
        """Return bounded drive effort using only raw encoder feedback.

        This is the controller boundary, not a simulator command. Physical losses
        and the plant Jacobian are deliberately applied separately by ``compute``.
        """
        state = self.estimate_from_drive_state(drive_position, drive_velocity)
        jacobian = state.jacobian.squeeze(-1) if self.num_joints == 1 else state.jacobian
        effort = self._compute_drive_effort(
            control_action,
            state.joint_position,
            state.joint_velocity,
            state.drive_position,
            state.drive_velocity,
            jacobian,
        )
        limit = self.motor_torque_limit if self._feedback_kind == "rotary" else self.force_limit
        return torch.clamp(effort, -limit, limit)
