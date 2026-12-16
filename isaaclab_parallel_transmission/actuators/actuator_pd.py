# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Project-specific delay and friction; ordinary PD implementations remain upstream."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.actuators import DelayedPDActuator, ImplicitActuator
from isaaclab.utils import DelayBuffer
from isaaclab.utils.types import ArticulationActions

if TYPE_CHECKING:
    from .actuator_pd_cfg import (
        DelayedFrictionImplicitActuatorCfg,
        DelayedFrictionPDActuatorCfg,
        DelayedImplicitActuatorCfg,
        TanhFrictionCfg,
    )

logger = logging.getLogger(__name__)


class TanhFrictionModel:
    """Smooth Coulomb and viscous loss: ``Fs * tanh(velocity / Va) + Fd * velocity``.

    This is the friction law used by Unitree's ``unitree_rl_lab`` actuator, without
    its hardware-specific torque-speed envelope. The returned loss has the same sign
    as velocity and must be *subtracted* from active effort. It is zero at rest; this
    is not a stiction or stateful friction model.
    """

    def __init__(self, cfg: TanhFrictionCfg, num_actuators: int, device: str):
        for name in ("coulomb_effort", "viscous_coefficient", "activation_velocity"):
            value = torch.as_tensor(getattr(cfg, name), device=device, dtype=torch.float32)
            if value.ndim == 0:
                value = value.repeat(num_actuators)
            if value.shape != (num_actuators,):
                raise ValueError(f"{name} must be a scalar or have {num_actuators} entries in actuator order.")
            invalid = value <= 0.0 if name == "activation_velocity" else value < 0.0
            if not torch.isfinite(value).all() or invalid.any():
                bound = "positive" if name == "activation_velocity" else "non-negative"
                raise ValueError(f"{name} must be finite and {bound}.")
            setattr(self, name, value)

    def compute(self, velocity: torch.Tensor) -> torch.Tensor:
        """Return opposing-loss magnitude/sign in N or N*m, in actuator coordinates."""
        return (
            self.coulomb_effort * torch.tanh(velocity / self.activation_velocity) + self.viscous_coefficient * velocity
        )


class _ActuatorFrictionMixin:
    """Shared opt-in friction and motor/loss/net diagnostics, in actuator order.

    For transmissions these tensors describe physical drives, not output joints.
    The original actuator models do not inherit this mixin.
    """

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._friction_model = (
            None if cfg.friction_model is None else TanhFrictionModel(cfg.friction_model, self.num_joints, self._device)
        )
        self.motor_effort = torch.zeros_like(self.computed_effort)
        self.friction_effort = torch.zeros_like(self.computed_effort)
        self.net_effort = torch.zeros_like(self.computed_effort)
        if self._friction_model is not None:
            nonzero_model = self._friction_model.coulomb_effort.any() or self._friction_model.viscous_coefficient.any()
            if nonzero_model and any(
                value.any() for value in (self.friction, self.dynamic_friction, self.viscous_friction)
            ):
                logger.warning(
                    "Actuator %s enables both software friction and PhysX joint friction."
                    " Their losses add; check that this is intentional.",
                    self.joint_names,
                )

    def reset(self, env_ids=None):
        indices = slice(None) if env_ids is None else env_ids
        super().reset(indices)
        self.motor_effort[indices] = 0.0
        self.friction_effort[indices] = 0.0
        self.net_effort[indices] = 0.0

    def _apply_actuator_friction(self, effort: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        loss = torch.zeros_like(effort) if self._friction_model is None else self._friction_model.compute(velocity)
        net_effort = effort - loss
        # Own the telemetry storage: resetting it must not modify a caller's command tensors.
        self.motor_effort.copy_(effort.detach())
        self.friction_effort.copy_(loss.detach())
        self.net_effort.copy_(net_effort.detach())
        return net_effort


class DelayedImplicitActuator(ImplicitActuator):
    """Implicit PhysX PD with command latency measured in physics steps.

    Like :class:`DelayedPDActuator`, this stores position, velocity and feed-forward
    effort commands in three delay buffers. A shared delay is sampled per environment
    at reset. Feedback and the PhysX PD gains are not delayed.
    """

    cfg: DelayedImplicitActuatorCfg

    def __init__(self, cfg: DelayedImplicitActuatorCfg, *args, **kwargs):
        if any(type(value) is not int for value in (cfg.min_delay, cfg.max_delay)):
            raise ValueError("min_delay and max_delay must be integers in physics steps.")
        if not 0 <= cfg.min_delay <= cfg.max_delay:
            raise ValueError("Command delays must satisfy 0 <= min_delay <= max_delay.")
        super().__init__(cfg, *args, **kwargs)
        # instantiate the delay buffers, as in DelayedPDActuator
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    @property
    def command_delay_steps(self) -> torch.Tensor:
        """Currently sampled delay per environment, in physics steps."""
        return self.positions_delay_buffer.time_lags

    def reset(self, env_ids: Sequence[int] | slice | None = None):
        super().reset(env_ids)
        indices = self._ALL_INDICES[slice(None) if env_ids is None else env_ids]
        if indices.numel() == 0:
            return
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(indices.numel(),),
            dtype=torch.int,
            device=self._device,
        )
        self.positions_delay_buffer.set_time_lag(time_lags, indices)
        self.velocities_delay_buffer.set_time_lag(time_lags, indices)
        self.efforts_delay_buffer.set_time_lag(time_lags, indices)
        self.positions_delay_buffer.reset(indices)
        self.velocities_delay_buffer.reset(indices)
        self.efforts_delay_buffer.reset(indices)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)


class DelayedFrictionImplicitActuator(_ActuatorFrictionMixin, DelayedImplicitActuator):
    """Delayed PhysX PD with optional friction applied as opposing feed-forward effort.

    PhysX still handles the PD drive and its effort limit. ``computed_effort`` and
    ``applied_effort`` remain estimates, not measured solver torques. Passive friction
    is evaluated from current velocity, independently of command latency.
    """

    cfg: DelayedFrictionImplicitActuatorCfg

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        action = super().compute(control_action, joint_pos, joint_vel)
        self.applied_effort = self._apply_actuator_friction(self.applied_effort, joint_vel)
        action.joint_efforts = action.joint_efforts - self.friction_effort
        return action


class DelayedFrictionPDActuator(_ActuatorFrictionMixin, DelayedPDActuator):
    """Delayed explicit PD with optional smooth Coulomb and viscous friction.

    Active motor effort is clipped first; friction is then subtracted using current
    joint velocity. Net braking effort can consequently exceed the active motor limit,
    as in Unitree's friction model. ``motor_effort`` records the bounded active effort.
    Set both delay bounds to zero to use friction without command latency.
    """

    cfg: DelayedFrictionPDActuatorCfg

    def __init__(self, cfg: DelayedFrictionPDActuatorCfg, *args, **kwargs):
        if any(type(value) is not int for value in (cfg.min_delay, cfg.max_delay)):
            raise ValueError("min_delay and max_delay must be integers in physics steps.")
        if not 0 <= cfg.min_delay <= cfg.max_delay:
            raise ValueError("Command delays must satisfy 0 <= min_delay <= max_delay.")
        super().__init__(cfg, *args, **kwargs)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        action = super().compute(control_action, joint_pos, joint_vel)
        self.applied_effort = self._apply_actuator_friction(self.applied_effort, joint_vel)
        action.joint_efforts = self.applied_effort
        return action
