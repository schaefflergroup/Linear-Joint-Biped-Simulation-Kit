# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation helpers for the parallel-transmission showcase task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _get_transmission_actuator(env: ManagerBasedEnv, asset_name: str, actuator_name: str):
    asset = env.scene[asset_name]
    if actuator_name not in asset.actuators:
        raise ValueError(
            f"Actuator '{actuator_name}' was not found on asset '{asset_name}'."
            f" Available actuators: {list(asset.actuators.keys())}."
        )
    return asset, asset.actuators[actuator_name]


def _compute_actuator_state(env: ManagerBasedEnv, asset_name: str, actuator_name: str):
    asset, actuator = _get_transmission_actuator(env, asset_name, actuator_name)
    token = (
        int(getattr(env, "common_step_counter", -1)),
        int(getattr(env, "_sim_step_counter", -1)),
        getattr(asset.data, "_sim_timestamp", None),
    )
    cache_key = (asset_name, actuator_name)
    cache = getattr(env, "_parallel_transmission_observation_cache", None)
    if cache is None:
        cache = {}
        setattr(env, "_parallel_transmission_observation_cache", cache)
    cached = cache.get(cache_key)
    # Without a simulation clock, repeated reads cannot safely reuse an older state.
    if token != (-1, -1, None) and cached is not None and cached[0] == token:
        return cached[1]

    joint_pos = asset.data.joint_pos[:, actuator.joint_indices]
    joint_vel = asset.data.joint_vel[:, actuator.joint_indices]
    state = actuator.compute_actuator_state(joint_pos, joint_vel)
    cache[cache_key] = (token, state)
    return state


def actuator_position(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Actuator-space position: linear lengths for linear transmissions or motor angles for rotary transmissions."""

    position, _, _ = _compute_actuator_state(env, asset_name, actuator_name)
    return position


def actuator_velocity(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Return linear speeds for linear transmissions or motor angular speeds for rotary transmissions."""

    _, velocity, _ = _compute_actuator_state(env, asset_name, actuator_name)
    return velocity


def display_joint_position(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Latest display-joint position targets emitted by the actuator."""

    _compute_actuator_state(env, asset_name, actuator_name)
    _, actuator = _get_transmission_actuator(env, asset_name, actuator_name)
    return actuator.display_joint_positions


def display_joint_velocity(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Latest display-joint velocity targets emitted by the actuator."""

    _compute_actuator_state(env, asset_name, actuator_name)
    _, actuator = _get_transmission_actuator(env, asset_name, actuator_name)
    return actuator.display_joint_velocities


def transmission_jacobian_det(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Determinant of the latest actuator-to-output transmission Jacobian."""

    _compute_actuator_state(env, asset_name, actuator_name)
    _, actuator = _get_transmission_actuator(env, asset_name, actuator_name)
    return actuator.jacobian_det.unsqueeze(-1)


def transmission_jacobian_cond(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Condition number of the latest actuator-to-output transmission Jacobian."""

    _compute_actuator_state(env, asset_name, actuator_name)
    _, actuator = _get_transmission_actuator(env, asset_name, actuator_name)
    return actuator.jacobian_cond.unsqueeze(-1)


def transmission_singularity(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Boolean singularity flag as a float tensor for observation concatenation."""

    _compute_actuator_state(env, asset_name, actuator_name)
    _, actuator = _get_transmission_actuator(env, asset_name, actuator_name)
    return actuator.jacobian_is_singular.to(dtype=torch.float32).unsqueeze(-1)


def position_limit_margin(
    env: ManagerBasedEnv, asset_name: str = "robot", actuator_name: str = "parallel_transmission"
) -> torch.Tensor:
    """Signed pitch/roll limit margins in output model order."""

    _compute_actuator_state(env, asset_name, actuator_name)
    _, actuator = _get_transmission_actuator(env, asset_name, actuator_name)
    return actuator.position_limit_margin
