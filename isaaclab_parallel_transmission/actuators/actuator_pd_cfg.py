# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configurations for project-specific delay and friction models."""

from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.utils import configclass

from . import actuator_pd


@configclass
class TanhFrictionCfg:
    """Optional software friction, separate from PhysX joint friction coefficients.

    The loss is ``Fs * tanh(v / Va) + Fd * v``. Scalars apply to all actuators;
    lists follow joint order for PD, or physical branch order for transmissions.
    Linear drives use N and m/s; rotary drives use N*m and rad/s. Do not reuse
    rotary coefficients for a linear transmission. Zero coefficients disable losses.
    """

    coulomb_effort: float | list[float] = 0.0
    """Non-negative smooth Coulomb effort ``Fs``, in N or N*m."""

    viscous_coefficient: float | list[float] = 0.0
    """Non-negative ``Fd``, in N*s/m or N*m*s/rad (Unitree calls this dynamic friction)."""

    activation_velocity: float | list[float] = 0.01
    """Positive smoothing velocity ``Va``, in m/s or rad/s; not a stiction threshold."""


@configclass
class DelayedImplicitActuatorCfg(ImplicitActuatorCfg):
    """Opt-in implicit PD with a per-environment command delay."""

    class_type: type = actuator_pd.DelayedImplicitActuator

    min_delay: int = 0
    """Minimum command delay in physics steps, sampled per environment at reset."""

    max_delay: int = 0
    """Maximum command delay in physics steps (inclusive). Defaults to 0."""


@configclass
class DelayedFrictionImplicitActuatorCfg(DelayedImplicitActuatorCfg):
    """Delayed implicit PD with optional current-velocity friction."""

    class_type: type = actuator_pd.DelayedFrictionImplicitActuator

    friction_model: TanhFrictionCfg | None = None
    """Software friction added to PhysX as an opposing feed-forward effort. Disabled by default."""


@configclass
class DelayedFrictionPDActuatorCfg(DelayedPDActuatorCfg):
    """Delayed explicit PD with optional current-velocity friction."""

    class_type: type = actuator_pd.DelayedFrictionPDActuator

    friction_model: TanhFrictionCfg | None = None
    """Software friction subtracted after active motor effort limiting. Disabled by default."""
