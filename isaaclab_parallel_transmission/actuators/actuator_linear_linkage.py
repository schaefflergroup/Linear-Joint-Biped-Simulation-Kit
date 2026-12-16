# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from isaaclab.actuators.actuator_base import ActuatorBase
from isaaclab.utils.types import ArticulationActions

from .actuator_parallel_transmission import (
    _EPS,
    _cfg_value,
    _clamp_by_limits,
    _DelayedTransmissionActuator,
    _DisplayJointWarnings,
    _make_matrix,
    _make_named_vector,
    _make_pair_limits,
    _make_vector,
    _normalize,
    _validate_sign_vector,
    _validate_vector_non_negative,
)
from .transmission_feedback import _DriveFeedbackMixin

if TYPE_CHECKING:
    from .actuator_parallel_transmission_cfg import (
        FastLinearFourBarRevoluteActuatorCfg,
        FastLinearThreeBarRevoluteActuatorCfg,
        LinearFourBarRevoluteActuatorCfg,
        LinearLinkageRevoluteActuatorCfg,
        LinearThreeBarRevoluteActuatorCfg,
    )


@dataclass(frozen=True)
class _ScalarDisplayTarget:
    joint_name: str
    joint_prim_path: str | None
    source: str
    position_scale: torch.Tensor
    position_offset: torch.Tensor
    reference_direction: torch.Tensor | None
    joint_axis: torch.Tensor | None
    raw_position_limits: torch.Tensor | None


def _rotate_vector(vector: torch.Tensor, axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate one root-frame vector for every batched angle using Rodrigues' formula."""

    vector = vector.to(device=angle.device, dtype=angle.dtype).view(1, 3)
    axis = axis.to(device=angle.device, dtype=angle.dtype).view(1, 3)
    vector = vector.expand(angle.shape[0], 3)
    axis = axis.expand(angle.shape[0], 3)
    sine = torch.sin(angle).unsqueeze(-1)
    cosine = torch.cos(angle).unsqueeze(-1)
    axial = torch.sum(axis * vector, dim=-1, keepdim=True)
    return cosine * vector + sine * torch.cross(axis, vector, dim=-1) + (1.0 - cosine) * axial * axis


def _validate_planar_vector(name: str, vector: torch.Tensor, axis: torch.Tensor) -> None:
    axial_error = torch.abs(torch.dot(vector, axis))
    tolerance = 1.0e-4 + 1.0e-3 * torch.linalg.vector_norm(vector)
    if axial_error > tolerance:
        raise ValueError(f"{name} must lie in the plane normal to joint_axis.")


class _LinearLinkageRevoluteActuator(_DriveFeedbackMixin, ActuatorBase):
    """Numerical core shared by the full and runtime-only Type 1 actuator models."""

    _retain_telemetry: ClassVar[bool] = False
    _SUPPORTED_COMMAND_MODES: ClassVar[tuple[str, ...]] = (
        "linear_position",
        "linear_effort",
        "joint_position",
        "output_joint_position",
        "joint_effort",
    )

    def __init__(self, cfg, *args, **kwargs):
        inherited_stiffness_cfg = cfg.stiffness
        inherited_damping_cfg = cfg.damping
        output_torque_limit = cfg.output_torque_limit
        super().__init__(cfg.replace(stiffness=0.0, damping=0.0), *args, **kwargs)

        if self.num_joints != 1:
            raise ValueError(f"{self.__class__.__name__} requires exactly one output joint, got {self.num_joints}.")
        if hasattr(cfg, "output_joint_name") and cfg.output_joint_name not in (None, self.joint_names[0]):
            raise ValueError("output_joint_name must match the sole actuator-group joint.")
        if cfg.command_mode not in self._SUPPORTED_COMMAND_MODES:
            raise ValueError(f"Unsupported linear-linkage command mode: {cfg.command_mode}.")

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
                "Linear-linkage actuator inherited stiffness/damping are ignored; use linear-space or "
                "output-joint gains.",
                UserWarning,
                stacklevel=2,
            )
        self.stiffness.zero_()
        self.damping.zero_()

        self._joint_axis = _normalize(_make_vector(cfg.joint_axis, length=3, device=self._device), name="joint_axis")
        self._output_pivot = _make_vector(cfg.output_pivot, length=3, device=self._device)
        self._actuator_mount = _make_vector(cfg.actuator_mount, length=3, device=self._device)
        self._driven_pin_home = _make_vector(cfg.driven_pin_home, length=3, device=self._device)
        self._output_pin_home = _make_vector(cfg.output_pin_home, length=3, device=self._device)
        self._joint_sign = _make_vector(cfg.joint_sign, length=1, device=self._device)
        _validate_sign_vector("joint_sign", self._joint_sign)
        self._joint_position_offset = _make_vector(cfg.joint_position_offset, length=1, device=self._device)

        self.output_position_limit = _make_pair_limits(
            cfg.output_joint_limit,
            name="output_joint_limit",
            length=1,
            device=self._device,
            default_min=-float("inf"),
            default_max=float("inf"),
            allow_shared_range=True,
        )
        physical_limit_endpoints = (
            self.output_position_limit - self._joint_position_offset[:, None]
        ) * self._joint_sign[:, None]
        self.joint_position_limit_overrides_sim = torch.sort(physical_limit_endpoints, dim=-1).values
        self.length_limit = _make_pair_limits(
            cfg.length_limit,
            name="length_limit",
            length=1,
            device=self._device,
            default_min=0.0,
            default_max=float("inf"),
            allow_shared_range=True,
        )
        if self.length_limit[0, 0] < 0.0:
            raise ValueError("length_limit lower bound must be non-negative.")

        self.linear_velocity_limit = _make_vector(
            cfg.linear_velocity_limit, length=1, device=self._device, default=float("inf")
        )
        self.force_limit = _make_vector(cfg.force_limit, length=1, device=self._device, default=float("inf"))
        self.linear_stiffness = _make_vector(cfg.linear_stiffness, length=1, device=self._device, default=0.0)
        self.linear_damping = _make_vector(cfg.linear_damping, length=1, device=self._device, default=0.0)
        _validate_vector_non_negative("linear_velocity_limit", self.linear_velocity_limit)
        _validate_vector_non_negative("force_limit", self.force_limit)
        _validate_vector_non_negative("linear_stiffness", self.linear_stiffness)
        _validate_vector_non_negative("linear_damping", self.linear_damping)

        output_joint_stiffness = _make_named_vector(
            cfg.output_joint_stiffness,
            name="output_joint_stiffness",
            joint_names=self.joint_names,
            device=self._device,
        )
        output_joint_damping = _make_named_vector(
            cfg.output_joint_damping,
            name="output_joint_damping",
            joint_names=self.joint_names,
            device=self._device,
        )
        _validate_vector_non_negative("output_joint_stiffness", output_joint_stiffness)
        _validate_vector_non_negative("output_joint_damping", output_joint_damping)
        self.output_joint_stiffness = output_joint_stiffness.view(1, 1).expand(self._num_envs, 1)
        self.output_joint_damping = output_joint_damping.view(1, 1).expand(self._num_envs, 1)

        if output_torque_limit is not None:
            limit = _make_vector(output_torque_limit, length=1, device=self._device)
            _validate_vector_non_negative("output_torque_limit", limit)
            self.effort_limit = limit.view(1, 1).expand(self._num_envs, 1)

        inverse_damping = float(cfg.inverse_damping)
        if not math.isfinite(inverse_damping) or inverse_damping < 0.0:
            raise ValueError("inverse_damping must be finite and non-negative.")
        self._inverse_damping_squared = inverse_damping**2
        self._constraint_denominator_min = float(cfg.constraint_denominator_min)
        if not math.isfinite(self._constraint_denominator_min) or self._constraint_denominator_min <= 0.0:
            raise ValueError("constraint_denominator_min must be finite and positive.")

        self._initialize_linkage(cfg)
        self._initialize_drive_feedback("four_bar" if hasattr(self, "_input_pivot") else "three_bar")

    def _initialize_linkage(self, cfg) -> None:
        raise NotImplementedError

    def _compute_linkage_kinematics(self, q_model: torch.Tensor, *, record: bool) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def reset(self, env_ids: Sequence[int]):
        if self._drive_feedback is not None:
            self._drive_feedback.reset(env_ids)

    def _physical_angle(self, q_model: torch.Tensor) -> torch.Tensor:
        return ((q_model - self._joint_position_offset) * self._joint_sign)[:, 0]

    def _to_model_position(self, joint_position: torch.Tensor) -> torch.Tensor:
        return joint_position * self._joint_sign + self._joint_position_offset

    def _to_model_velocity(self, joint_velocity: torch.Tensor) -> torch.Tensor:
        return joint_velocity * self._joint_sign

    def _to_model_effort(self, joint_effort: torch.Tensor) -> torch.Tensor:
        return joint_effort * self._joint_sign

    def _from_model_effort(self, model_effort: torch.Tensor) -> torch.Tensor:
        return model_effort * self._joint_sign

    def _command_or_zeros(self, command: torch.Tensor | None, *, like: torch.Tensor) -> torch.Tensor:
        if command is None:
            return torch.zeros_like(like)
        return command.to(device=self._device, dtype=like.dtype)

    def _output_position_command(self, command: torch.Tensor | None, q_model: torch.Tensor) -> torch.Tensor:
        if command is None:
            return q_model
        command = command.to(device=self._device, dtype=q_model.dtype)
        return _clamp_by_limits(self._to_model_position(command), self.output_position_limit)

    def _output_velocity_command(self, command: torch.Tensor | None, q_model: torch.Tensor) -> torch.Tensor:
        if command is None:
            return torch.zeros_like(q_model)
        return self._to_model_velocity(command.to(device=self._device, dtype=q_model.dtype))

    def _inverse_output_effort(self, jacobian: torch.Tensor, output_effort: torch.Tensor) -> torch.Tensor:
        return jacobian * output_effort / (jacobian.square() + self._inverse_damping_squared).clamp_min(_EPS)

    def _linear_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None, *, record: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        q_model = self._to_model_position(joint_pos.to(device=self._device))
        length, jacobian = self._compute_linkage_kinematics(q_model, record=record)
        if joint_vel is None:
            velocity = None
            recorded_velocity = torch.zeros_like(length)
            qd_model = None
        else:
            qd_model = self._to_model_velocity(joint_vel.to(device=self._device, dtype=length.dtype))
            velocity = jacobian * qd_model
            recorded_velocity = velocity
        if record:
            self._record_actuator_state(length, recorded_velocity, jacobian, qd_model)
        return length, velocity, jacobian

    def compute_control_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return physical prismatic state for linear modes and exact joint state for output modes."""

        if self.cfg.command_mode in ("joint_position", "output_joint_position", "joint_effort"):
            return joint_pos, joint_vel
        position, velocity, _ = self._linear_state(joint_pos, joint_vel, record=self._retain_telemetry)
        return position, velocity

    def _compute_drive_effort(self, control_action, q_model, qd_model, length, length_rate, jacobian):
        mode = self.cfg.command_mode
        if mode == "linear_position":
            length_command = length if control_action.joint_positions is None else control_action.joint_positions
            length_command = _clamp_by_limits(
                length_command.to(device=self._device, dtype=length.dtype), self.length_limit
            )
            velocity_command = self._command_or_zeros(control_action.joint_velocities, like=length)
            velocity_command = torch.clamp(velocity_command, -self.linear_velocity_limit, self.linear_velocity_limit)
            feedforward_force = self._command_or_zeros(control_action.joint_efforts, like=length)
            requested_force = (
                self.linear_stiffness * (length_command - length)
                + self.linear_damping * (velocity_command - length_rate)
                + feedforward_force
            )
        elif mode == "linear_effort":
            requested_force = self._command_or_zeros(control_action.joint_efforts, like=length)
        elif mode == "joint_position":
            q_command_model = self._output_position_command(control_action.joint_positions, q_model)
            qd_command_model = self._output_velocity_command(control_action.joint_velocities, q_model)
            length_command, command_jacobian = self._compute_linkage_kinematics(q_command_model, record=False)
            velocity_command = command_jacobian * qd_command_model
            velocity_command = torch.clamp(velocity_command, -self.linear_velocity_limit, self.linear_velocity_limit)
            feedforward_force = self._command_or_zeros(control_action.joint_efforts, like=length)
            requested_force = (
                self.linear_stiffness * (_clamp_by_limits(length_command, self.length_limit) - length)
                + self.linear_damping * (velocity_command - length_rate)
                + feedforward_force
            )
        elif mode == "output_joint_position":
            q_command_model = self._output_position_command(control_action.joint_positions, q_model)
            qd_command_model = self._output_velocity_command(control_action.joint_velocities, q_model)
            feedforward_effort = self._to_model_effort(
                self._command_or_zeros(control_action.joint_efforts, like=q_model)
            )
            requested_output_effort = (
                self.output_joint_stiffness * (q_command_model - q_model)
                + self.output_joint_damping * (qd_command_model - qd_model)
                + feedforward_effort
            )
            requested_force = self._inverse_output_effort(jacobian, requested_output_effort)
        elif mode == "joint_effort":
            requested_output_effort = self._to_model_effort(
                self._command_or_zeros(control_action.joint_efforts, like=q_model)
            )
            requested_force = self._inverse_output_effort(jacobian, requested_output_effort)
        else:
            raise ValueError(f"Unsupported linear-linkage command mode: {mode}.")
        return requested_force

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
        length, jacobian = self._compute_linkage_kinematics(q_model, record=self._retain_telemetry)
        length_rate = jacobian * qd_model
        if self._retain_telemetry:
            self._record_actuator_state(length, length_rate, jacobian, qd_model)
        requested_force = self._compute_effort_with_feedback(
            control_action,
            q_model,
            qd_model,
            length,
            length_rate,
            jacobian,
            drive_position=drive_position,
            drive_velocity=drive_velocity,
        )

        # Only the controller uses the estimate. Losses and virtual work use the plant state.
        applied_force = torch.clamp(requested_force, -self.force_limit, self.force_limit)
        applied_force = self._apply_actuator_friction(applied_force, length_rate)
        output_effort_model = jacobian * applied_force
        self.computed_effort = self._from_model_effort(output_effort_model)
        self.applied_effort = self._clip_effort(self.computed_effort)
        if self._retain_telemetry:
            self._record_effort_state(requested_force, applied_force, output_effort_model)

        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort
        return control_action

    def _apply_actuator_friction(self, effort: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        """Extension point for opt-in drive friction; base models have no software loss."""
        return effort


class _FullLinearLinkageRevoluteActuator(_LinearLinkageRevoluteActuator):
    """Development model with linkage, effort-chain, and optional display telemetry."""

    _retain_telemetry: ClassVar[bool] = True

    def __init__(self, cfg: LinearLinkageRevoluteActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.transmission_root_link = cfg.transmission_root_link
        self.output_link_name = cfg.output_link_name
        self.output_joint_name = self.joint_names[0] if cfg.output_joint_name is None else cfg.output_joint_name
        self.output_joint_prim_path = cfg.output_joint_prim_path
        self.geometry_xform_paths = {
            "actuator_mount": cfg.actuator_mount_xform,
            "output_pivot": cfg.output_pivot_xform,
            "driven_pin_home": cfg.driven_pin_home_xform,
            "output_pin_home": cfg.output_pin_home_xform,
            "input_pivot": getattr(cfg, "input_pivot_xform", None),
        }
        self.jacobian_abs_min = float(cfg.jacobian_abs_min)
        if not math.isfinite(self.jacobian_abs_min) or self.jacobian_abs_min < 0.0:
            raise ValueError("jacobian_abs_min must be finite and non-negative.")

        self._last_actuator_position = torch.zeros(self._num_envs, 1, device=self._device)
        self._last_actuator_velocity = torch.zeros_like(self._last_actuator_position)
        self._last_transmission_jacobian = torch.zeros(self._num_envs, 1, 1, device=self._device)
        self._last_driven_pin_position = torch.zeros(self._num_envs, 3, device=self._device)
        self._last_output_pin_position = torch.zeros_like(self._last_driven_pin_position)
        self._last_driven_pin_derivative = torch.zeros_like(self._last_driven_pin_position)
        self._last_output_pin_derivative = torch.zeros_like(self._last_driven_pin_position)
        self._last_physical_angle = torch.zeros(self._num_envs, device=self._device)
        self._last_reachability_margin = torch.full((self._num_envs,), float("inf"), device=self._device)
        self._last_constraint_denominator = torch.full((self._num_envs,), float("inf"), device=self._device)
        self._last_closure_unreachable = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self._last_toggle_is_singular = torch.zeros_like(self._last_closure_unreachable)
        self._last_jacobian_is_singular = torch.zeros_like(self._last_closure_unreachable)
        self._last_requested_linear_force = torch.zeros(self._num_envs, 1, device=self._device)
        self._last_applied_linear_force = torch.zeros_like(self._last_requested_linear_force)
        self._last_output_effort_model = torch.zeros_like(self._last_requested_linear_force)

        self._display_joint_targets = self._make_display_joint_targets(cfg)
        self.display_joint_names = [target.joint_name for target in self._display_joint_targets]
        display_paths = [
            target.joint_prim_path for target in self._display_joint_targets if target.joint_prim_path is not None
        ]
        self.display_joint_prim_paths = display_paths if display_paths else None
        self._last_display_joint_position = torch.zeros(
            self._num_envs, len(self._display_joint_targets), device=self._device
        )
        self._last_display_joint_velocity = torch.zeros_like(self._last_display_joint_position)
        self._last_display_joint_ik_valid = torch.zeros_like(self._last_display_joint_position, dtype=torch.bool)
        self._display_ik_warnings = _DisplayJointWarnings(
            [
                (
                    f"Type 1 display joint '{target.joint_name}' has no valid in-limit rod pose; holding the last "
                    "bounded pose with zero velocity. Inspect display_joint_ik_valid and linkage geometry/limits."
                )
                if target.reference_direction is not None
                else None
                for target in self._display_joint_targets
            ],
            num_envs=self._num_envs,
            device=self._device,
            interval=cfg.display_ik_warning_interval,
        )
        self._initial_display_joint_position = torch.zeros(len(self._display_joint_targets), device=self._device)
        for index, target in enumerate(self._display_joint_targets):
            if target.raw_position_limits is not None:
                initial_raw = torch.clamp(
                    torch.zeros(1, device=self._device),
                    target.raw_position_limits[:, 0],
                    target.raw_position_limits[:, 1],
                )
                self._initial_display_joint_position[index] = (
                    initial_raw * target.position_scale + target.position_offset
                )[0]
        self._last_display_joint_position[:] = self._initial_display_joint_position

    def _make_display_joint_targets(self, cfg) -> list[_ScalarDisplayTarget]:
        if cfg.display_joint_targets is None:
            return []
        targets = []
        home_lines = {
            "linear_rod_pose": self._driven_pin_home - self._actuator_mount,
            "input_rocker_pose": self._driven_pin_home - getattr(self, "_input_pivot", self._output_pivot),
            "coupler_rod_pose": self._driven_pin_home - self._output_pin_home,
        }
        joint_names_seen = set()
        for target_cfg in cfg.display_joint_targets:
            joint_names = _cfg_value(target_cfg, "joint_names", None)
            if isinstance(joint_names, str) or joint_names is None or len(joint_names) != 1:
                raise ValueError("Type 1 display targets require exactly one joint name per target.")
            if joint_names[0] in joint_names_seen:
                raise ValueError("Type 1 display targets must have unique joint names.")
            joint_names_seen.add(joint_names[0])
            joint_type = _cfg_value(target_cfg, "joint_type", "prismatic")
            if joint_type not in ("prismatic", "revolute"):
                raise ValueError("Type 1 display targets support only scalar prismatic or revolute joints.")
            source = _cfg_value(target_cfg, "source", "actuator_position")
            if source not in ("actuator_position", "linear_length", *home_lines):
                raise ValueError("Type 1 display targets must use a linear-length or Type 1 rod-pose source.")
            if int(_cfg_value(target_cfg, "actuator_index", 0)) != 0:
                raise ValueError("Type 1 display target actuator_index must be zero.")
            scale = _make_vector(_cfg_value(target_cfg, "position_scale", 1.0), length=1, device=self._device)
            offset = _make_vector(_cfg_value(target_cfg, "position_offset", 0.0), length=1, device=self._device)
            reference_direction = None
            joint_axis = None
            raw_limits = None
            if source in home_lines:
                if joint_type != "revolute":
                    raise ValueError("Type 1 rod-pose display targets require a scalar revolute joint.")
                axes = _cfg_value(target_cfg, "joint_axes", None)
                if axes is None:
                    raise ValueError("Type 1 rod-pose display targets require joint_axes with shape (1, 3).")
                joint_axis = _normalize(
                    _make_matrix(axes, shape=(1, 3), device=self._device)[0], name="display joint_axes"
                )
                if not torch.all(torch.isfinite(joint_axis)):
                    raise ValueError("display joint_axes must contain finite values.")
                if torch.linalg.vector_norm(torch.cross(joint_axis, self._joint_axis, dim=-1)) > 1.0e-4:
                    raise ValueError("Type 1 display joint_axes must be parallel to the physical joint_axis.")
                start = _cfg_value(target_cfg, "reference_line_start", None)
                end = _cfg_value(target_cfg, "reference_line_end", None)
                if start is None or end is None:
                    raise ValueError("Type 1 rod-pose targets require reference_line_start and reference_line_end.")
                reference = _make_vector(end, length=3, device=self._device) - _make_vector(
                    start, length=3, device=self._device
                )
                for name, line in (("display reference_line", reference), ("display home rod", home_lines[source])):
                    if not torch.all(torch.isfinite(line)) or torch.linalg.vector_norm(line) <= _EPS:
                        raise ValueError(f"{name} must have finite values and non-zero length.")
                    _validate_planar_vector(name, line, self._joint_axis)
                reference_direction = _normalize(reference, name="display reference_line")
                if not torch.all(torch.isfinite(scale)) or torch.any(scale.abs() <= _EPS):
                    raise ValueError("Type 1 rod-pose position_scale must be finite and non-zero.")
                if not torch.all(torch.isfinite(offset)):
                    raise ValueError("Type 1 rod-pose position_offset must be finite.")
                configured_limits = _cfg_value(target_cfg, "joint_position_limits", None)
                raw_limits = _make_pair_limits(
                    configured_limits,
                    name="display joint_position_limits",
                    length=1,
                    device=self._device,
                    default_min=-math.pi,
                    default_max=math.pi,
                )
                if not torch.all(torch.isfinite(raw_limits)):
                    raise ValueError("Type 1 display joint_position_limits must be finite.")
                if configured_limits is not None:
                    raw_limits = torch.sort((raw_limits - offset[:, None]) / scale[:, None], dim=-1).values
            targets.append(
                _ScalarDisplayTarget(
                    joint_name=joint_names[0],
                    joint_prim_path=_cfg_value(target_cfg, "joint_prim_path", None),
                    source=source,
                    position_scale=scale,
                    position_offset=offset,
                    reference_direction=reference_direction,
                    joint_axis=joint_axis,
                    raw_position_limits=raw_limits,
                )
            )
        return targets

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        self._last_display_joint_position[env_ids] = self._initial_display_joint_position
        self._last_display_joint_velocity[env_ids] = 0.0
        self._last_display_joint_ik_valid[env_ids] = False

    def _record_linkage_geometry(
        self,
        driven_pin: torch.Tensor,
        output_pin: torch.Tensor,
        jacobian: torch.Tensor,
        *,
        physical_angle: torch.Tensor,
        driven_derivative: torch.Tensor,
        output_derivative: torch.Tensor,
        reachability_margin: torch.Tensor | None = None,
        constraint_denominator: torch.Tensor | None = None,
        closure_unreachable: torch.Tensor | None = None,
        toggle_is_singular: torch.Tensor | None = None,
    ) -> None:
        self._last_driven_pin_position = driven_pin.detach()
        self._last_output_pin_position = output_pin.detach()
        self._last_driven_pin_derivative = driven_derivative.detach()
        self._last_output_pin_derivative = output_derivative.detach()
        self._last_physical_angle = physical_angle.detach()
        self._last_jacobian_is_singular = (~torch.isfinite(jacobian[:, 0])) | (
            jacobian[:, 0].abs() <= self.jacobian_abs_min
        )
        if reachability_margin is not None:
            self._last_reachability_margin = reachability_margin.detach()
            if closure_unreachable is None:
                closure_unreachable = reachability_margin < 0.0
        if closure_unreachable is not None:
            self._last_closure_unreachable = closure_unreachable.detach()
        if constraint_denominator is not None:
            self._last_constraint_denominator = constraint_denominator.detach()
            if toggle_is_singular is None:
                toggle_is_singular = constraint_denominator.abs() < self._constraint_denominator_min
        if toggle_is_singular is not None:
            self._last_toggle_is_singular = toggle_is_singular.detach()

    def _record_actuator_state(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        jacobian: torch.Tensor,
        joint_velocity_model: torch.Tensor | None,
    ) -> None:
        self._last_actuator_position = position.detach()
        self._last_actuator_velocity = velocity.detach()
        self._last_transmission_jacobian = jacobian.unsqueeze(-1).detach()
        if self._display_joint_targets:
            positions = []
            velocities = []
            validities = []
            if joint_velocity_model is None:
                joint_velocity_model = torch.zeros_like(position)
            for index, target in enumerate(self._display_joint_targets):
                if target.reference_direction is None:
                    display_position = position * target.position_scale + target.position_offset
                    display_velocity = velocity * target.position_scale
                    valid = torch.isfinite(display_position) & torch.isfinite(display_velocity)
                else:
                    display_position, display_velocity, valid = self._compute_rod_display_target(
                        target, index, joint_velocity_model
                    )
                positions.append(display_position)
                velocities.append(display_velocity)
                validities.append(valid)
            self._last_display_joint_position = torch.cat(positions, dim=-1).detach()
            self._last_display_joint_velocity = torch.cat(velocities, dim=-1).detach()
            self._last_display_joint_ik_valid = torch.cat(validities, dim=-1)
            self._display_ik_warnings.update(self._last_display_joint_ik_valid)

    def _compute_rod_display_target(
        self, target: _ScalarDisplayTarget, index: int, joint_velocity_model: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if target.source == "linear_rod_pose":
            line = self._last_driven_pin_position - self._actuator_mount
            derivative = self._last_driven_pin_derivative
        elif target.source == "input_rocker_pose":
            line = self._last_driven_pin_position - getattr(self, "_input_pivot", self._output_pivot)
            derivative = self._last_driven_pin_derivative
        else:
            line = self._last_driven_pin_position - self._last_output_pin_position
            derivative = self._last_driven_pin_derivative - self._last_output_pin_derivative

        axis = target.joint_axis.to(line).expand_as(line)
        reference = target.reference_direction.to(line).expand_as(line)
        # Project small authored roundoff onto the planar revolute joint's motion plane.
        line = line - torch.sum(line * axis, dim=-1, keepdim=True) * axis
        angle = torch.atan2(
            torch.sum(axis * torch.cross(reference, line, dim=-1), dim=-1),
            torch.sum(reference * line, dim=-1),
        )
        length_squared = torch.sum(line.square(), dim=-1)
        angle_derivative = torch.sum(axis * torch.cross(line, derivative, dim=-1), dim=-1) / (
            length_squared.clamp_min(_EPS**2)
        )
        if target.source == "coupler_rod_pose":
            # C is carried by the output link: remove its physical rotation, not its model coordinate.
            axis_sign = torch.dot(target.joint_axis, self._joint_axis)
            angle = angle - axis_sign * self._last_physical_angle
            angle_derivative = angle_derivative - axis_sign * self._joint_sign[0]

        previous = (self._last_display_joint_position[:, index] - target.position_offset) / target.position_scale
        lower, upper = target.raw_position_limits[0]
        min_turn = torch.ceil((lower - angle - 1.0e-6) / (2.0 * math.pi))
        max_turn = torch.floor((upper - angle + 1.0e-6) / (2.0 * math.pi))
        nearest_turn = torch.round((previous - angle) / (2.0 * math.pi))
        turn = torch.clamp(nearest_turn, min_turn, max_turn)
        candidate = torch.clamp(angle + 2.0 * math.pi * turn, lower, upper)
        angular_velocity = angle_derivative * joint_velocity_model[:, 0]
        valid = (
            torch.isfinite(angle)
            & torch.isfinite(angular_velocity)
            & (length_squared > _EPS**2)
            & (min_turn <= max_turn)
            & ~self._last_closure_unreachable
            & ~self._last_toggle_is_singular
        )
        raw_position = torch.where(valid, candidate, previous)
        position = raw_position[:, None] * target.position_scale + target.position_offset
        outward_velocity = ((candidate <= lower + 1.0e-6) & (angular_velocity < 0.0)) | (
            (candidate >= upper - 1.0e-6) & (angular_velocity > 0.0)
        )
        velocity = torch.where(valid & ~outward_velocity, angular_velocity, 0.0)[:, None] * target.position_scale
        return position, velocity, valid[:, None]

    def _record_effort_state(
        self, requested_force: torch.Tensor, applied_force: torch.Tensor, output_effort_model: torch.Tensor
    ) -> None:
        self._last_requested_linear_force = requested_force.detach()
        self._last_applied_linear_force = applied_force.detach()
        self._last_output_effort_model = output_effort_model.detach()

    def compute_actuator_state(
        self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Return virtual prismatic length, optional length rate, and the scalar transmission Jacobian."""

        return self._linear_state(joint_pos, joint_vel, record=True)

    @property
    def actuator_positions(self) -> torch.Tensor:
        return self._last_actuator_position

    @property
    def actuator_velocities(self) -> torch.Tensor:
        return self._last_actuator_velocity

    @property
    def transmission_jacobian(self) -> torch.Tensor:
        return self._last_transmission_jacobian

    @property
    def driven_pin_positions(self) -> torch.Tensor:
        return self._last_driven_pin_position

    @property
    def output_pin_positions(self) -> torch.Tensor:
        return self._last_output_pin_position

    @property
    def reachability_margin(self) -> torch.Tensor:
        return self._last_reachability_margin

    @property
    def constraint_denominator(self) -> torch.Tensor:
        return self._last_constraint_denominator

    @property
    def closure_unreachable(self) -> torch.Tensor:
        return self._last_closure_unreachable

    @property
    def toggle_is_singular(self) -> torch.Tensor:
        return self._last_toggle_is_singular

    @property
    def jacobian_is_singular(self) -> torch.Tensor:
        return self._last_jacobian_is_singular

    @property
    def is_singular(self) -> torch.Tensor:
        return self._last_jacobian_is_singular | self._last_toggle_is_singular | self._last_closure_unreachable

    @property
    def requested_linear_force(self) -> torch.Tensor:
        return self._last_requested_linear_force

    @property
    def applied_linear_force(self) -> torch.Tensor:
        return self._last_applied_linear_force

    @property
    def output_effort_model(self) -> torch.Tensor:
        return self._last_output_effort_model

    @property
    def display_joint_positions(self) -> torch.Tensor:
        return self._last_display_joint_position

    @property
    def display_joint_velocities(self) -> torch.Tensor:
        return self._last_display_joint_velocity

    @property
    def display_joint_ik_valid(self) -> torch.Tensor:
        """Whether each display target has a valid finite in-limit solution for the current state."""

        return self._last_display_joint_ik_valid

    def get_display_joint_state(self) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        return list(self.display_joint_names), self._last_display_joint_position, self._last_display_joint_velocity

    def get_display_joint_action(
        self, joint_indices: torch.Tensor | Sequence[int] | slice | None = None
    ) -> ArticulationActions:
        return ArticulationActions(
            joint_positions=self._last_display_joint_position,
            joint_velocities=self._last_display_joint_velocity,
            joint_indices=joint_indices,
        )


class _ThreeBarKinematics:
    """Bell-crank geometry with independent driven-pin and output-pin arms."""

    def _initialize_linkage(self, cfg) -> None:
        driven_arm = self._driven_pin_home - self._output_pivot
        output_arm = self._output_pin_home - self._output_pivot
        if torch.linalg.vector_norm(driven_arm) <= _EPS:
            raise ValueError("driven_pin_home must differ from output_pivot.")
        if torch.linalg.vector_norm(output_arm) <= _EPS:
            raise ValueError("output_pin_home must differ from output_pivot.")
        _validate_planar_vector("driven bell-crank arm", driven_arm, self._joint_axis)
        _validate_planar_vector("output bell-crank arm", output_arm, self._joint_axis)
        numerator = torch.dot(self._joint_axis, torch.cross(driven_arm, output_arm, dim=-1))
        denominator = torch.dot(driven_arm, output_arm)
        self.driven_to_output_angle = math.atan2(float(numerator), float(denominator))

    def _compute_linkage_kinematics(self, q_model: torch.Tensor, *, record: bool) -> tuple[torch.Tensor, torch.Tensor]:
        angle = self._physical_angle(q_model)
        driven_arm = self._driven_pin_home - self._output_pivot
        driven_pin = self._output_pivot + _rotate_vector(driven_arm, self._joint_axis, angle)
        axis = self._joint_axis.to(device=q_model.device, dtype=q_model.dtype).view(1, 3)
        driven_derivative = self._joint_sign[0] * torch.cross(
            axis.expand_as(driven_pin), driven_pin - self._output_pivot, dim=-1
        )
        actuator_line = driven_pin - self._actuator_mount
        length = torch.linalg.vector_norm(actuator_line, dim=-1, keepdim=True).clamp_min(_EPS)
        jacobian = torch.sum((actuator_line / length) * driven_derivative, dim=-1, keepdim=True)
        if record:
            output_arm = self._output_pin_home - self._output_pivot
            output_pin = self._output_pivot + _rotate_vector(output_arm, self._joint_axis, angle)
            output_derivative = self._joint_sign[0] * torch.cross(
                axis.expand_as(output_pin), output_pin - self._output_pivot, dim=-1
            )
            self._record_linkage_geometry(
                driven_pin,
                output_pin,
                jacobian,
                physical_angle=angle,
                driven_derivative=driven_derivative,
                output_derivative=output_derivative,
            )
        return length, jacobian


class _FourBarKinematics:
    """Closed four-bar geometry solved on the home-selected assembly branch."""

    def _initialize_linkage(self, cfg) -> None:
        self._input_pivot = _make_vector(cfg.input_pivot, length=3, device=self._device)
        input_arm = self._driven_pin_home - self._input_pivot
        coupler = self._output_pin_home - self._driven_pin_home
        output_arm = self._output_pin_home - self._output_pivot
        fixed_link = self._output_pivot - self._input_pivot
        for name, vector in (
            ("input rocker", input_arm),
            ("coupler", coupler),
            ("output rocker", output_arm),
            ("fixed link", fixed_link),
        ):
            if torch.linalg.vector_norm(vector) <= _EPS:
                raise ValueError(f"four-bar {name} must have non-zero length.")
            _validate_planar_vector(f"four-bar {name}", vector, self._joint_axis)

        self._input_rocker_length = torch.linalg.vector_norm(input_arm)
        self._coupler_length = torch.linalg.vector_norm(coupler)
        center_line = self._output_pin_home - self._input_pivot
        distance = torch.linalg.vector_norm(center_line)
        if distance <= _EPS:
            raise ValueError("four-bar output_pin_home must differ from input_pivot.")
        direction = center_line / distance
        tangent = torch.cross(self._joint_axis, direction, dim=-1)
        projection = (self._input_rocker_length.square() - self._coupler_length.square() + distance.square()) / (
            2.0 * distance
        )
        branch_measure = torch.dot(self._driven_pin_home - (self._input_pivot + projection * direction), tangent)
        if torch.abs(branch_measure) <= 1.0e-6:
            raise ValueError("four-bar home geometry is at a branch-indeterminate toggle position.")
        self._fourbar_branch_sign = torch.sign(branch_measure)

    def _compute_linkage_kinematics(self, q_model: torch.Tensor, *, record: bool) -> tuple[torch.Tensor, torch.Tensor]:
        angle = self._physical_angle(q_model)
        output_arm = self._output_pin_home - self._output_pivot
        output_pin = self._output_pivot + _rotate_vector(output_arm, self._joint_axis, angle)
        center_line = output_pin - self._input_pivot
        center_distance = torch.linalg.vector_norm(center_line, dim=-1, keepdim=True).clamp_min(_EPS)
        direction = center_line / center_distance
        axis = self._joint_axis.to(device=q_model.device, dtype=q_model.dtype).view(1, 3)
        tangent = torch.cross(axis.expand_as(direction), direction, dim=-1)
        tangent = tangent / torch.linalg.vector_norm(tangent, dim=-1, keepdim=True).clamp_min(_EPS)

        input_length = self._input_rocker_length.to(device=q_model.device, dtype=q_model.dtype)
        coupler_length = self._coupler_length.to(device=q_model.device, dtype=q_model.dtype)
        projection = (input_length.square() - coupler_length.square() + center_distance.square()) / (
            2.0 * center_distance
        )
        height_squared = input_length.square() - projection.square()
        geometry_scale_squared = torch.maximum(
            torch.maximum(input_length.square(), coupler_length.square()), center_distance.square()
        )
        roundoff_tolerance = 16.0 * torch.finfo(q_model.dtype).eps * geometry_scale_squared
        closure_unreachable = height_squared < -roundoff_tolerance
        closure_toggle = height_squared.abs() <= roundoff_tolerance
        solved_height_squared = torch.where(closure_toggle, torch.zeros_like(height_squared), height_squared)
        height = torch.sqrt(torch.clamp(solved_height_squared, min=0.0))
        branch_sign = self._fourbar_branch_sign.to(device=q_model.device, dtype=q_model.dtype)
        driven_pin = self._input_pivot + projection * direction + branch_sign * height * tangent

        output_derivative = self._joint_sign[0] * torch.cross(
            axis.expand_as(output_pin), output_pin - self._output_pivot, dim=-1
        )
        input_tangent = torch.cross(axis.expand_as(driven_pin), driven_pin - self._input_pivot, dim=-1)
        coupler = driven_pin - output_pin
        denominator = torch.sum(coupler * input_tangent, dim=-1)
        minimum = torch.full_like(denominator, self._constraint_denominator_min)
        safe_denominator = torch.where(
            denominator.abs() < minimum,
            torch.where(denominator >= 0.0, minimum, -minimum),
            denominator,
        )
        input_angular_rate = torch.sum(coupler * output_derivative, dim=-1) / safe_denominator
        driven_derivative = input_angular_rate.unsqueeze(-1) * input_tangent

        actuator_line = driven_pin - self._actuator_mount
        length = torch.linalg.vector_norm(actuator_line, dim=-1, keepdim=True).clamp_min(_EPS)
        jacobian = torch.sum((actuator_line / length) * driven_derivative, dim=-1, keepdim=True)
        denominator_singular = denominator.abs() < self._constraint_denominator_min
        closure_singular = closure_unreachable[:, 0] | closure_toggle[:, 0] | denominator_singular
        jacobian = torch.where(closure_singular.unsqueeze(-1), torch.zeros_like(jacobian), jacobian)
        if record:
            minimum_reach = torch.abs(input_length - coupler_length)
            maximum_reach = input_length + coupler_length
            reachability_margin = torch.minimum(
                center_distance[:, 0] - minimum_reach,
                maximum_reach - center_distance[:, 0],
            )
            self._record_linkage_geometry(
                driven_pin,
                output_pin,
                jacobian,
                physical_angle=angle,
                driven_derivative=driven_derivative,
                output_derivative=output_derivative,
                reachability_margin=reachability_margin,
                constraint_denominator=denominator,
                closure_unreachable=closure_unreachable[:, 0],
                toggle_is_singular=closure_toggle[:, 0] | denominator_singular,
            )
        return length, jacobian


class LinearThreeBarRevoluteActuator(_ThreeBarKinematics, _FullLinearLinkageRevoluteActuator):
    """Full prismatic-to-revolute bell-crank actuator model."""

    cfg: LinearThreeBarRevoluteActuatorCfg


class LinearFourBarRevoluteActuator(_FourBarKinematics, _FullLinearLinkageRevoluteActuator):
    """Full prismatic-to-revolute closed four-bar actuator model."""

    cfg: LinearFourBarRevoluteActuatorCfg


class FastLinearThreeBarRevoluteActuator(_ThreeBarKinematics, _LinearLinkageRevoluteActuator):
    """Runtime-only prismatic-to-revolute bell-crank actuator model."""

    cfg: FastLinearThreeBarRevoluteActuatorCfg


class FastLinearFourBarRevoluteActuator(_FourBarKinematics, _LinearLinkageRevoluteActuator):
    """Runtime-only prismatic-to-revolute closed four-bar actuator model."""

    cfg: FastLinearFourBarRevoluteActuatorCfg


class DelayedLinearThreeBarRevoluteActuator(_DelayedTransmissionActuator, LinearThreeBarRevoluteActuator):
    """Type 1A transmission with delayed commands and current-state display targets."""


class DelayedLinearFourBarRevoluteActuator(_DelayedTransmissionActuator, LinearFourBarRevoluteActuator):
    """Type 1B transmission with delayed commands and current-state display targets."""


class DelayedFastLinearThreeBarRevoluteActuator(_DelayedTransmissionActuator, FastLinearThreeBarRevoluteActuator):
    """Dynamics-only Type 1A transmission with delayed commands."""


class DelayedFastLinearFourBarRevoluteActuator(_DelayedTransmissionActuator, FastLinearFourBarRevoluteActuator):
    """Dynamics-only Type 1B transmission with delayed commands."""
