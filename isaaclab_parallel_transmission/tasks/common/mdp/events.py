# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event helpers for the parallel-transmission showcase task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from .observations import _compute_actuator_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _resolve_env_ids(env: ManagerBasedEnv, env_ids: Sequence[int] | torch.Tensor | slice | None):
    if env_ids is None:
        return slice(None)
    if isinstance(env_ids, slice):
        if env_ids == slice(None):
            return slice(None)
        return torch.arange(env.num_envs, dtype=torch.long, device=env.device)[env_ids]
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.as_tensor(env_ids, dtype=torch.long, device=env.device)


def sync_parallel_transmission_display_joints(
    env: ManagerBasedEnv,
    env_ids: Sequence[int] | torch.Tensor | slice | None,
    asset_name: str = "robot",
    actuator_name: str = "parallel_transmission",
    display_asset_name: str | None = None,
    display_joint_names: Sequence[str] | None = None,
) -> None:
    """Write actuator-space visual targets into optional display joints.

    The controlled articulation can omit display joints entirely. When display joints are configured on the actuator,
    this event copies the cached scalar or D6 visual targets into a separate visual articulation.
    """

    asset = env.scene[asset_name]
    if actuator_name not in asset.actuators:
        raise ValueError(
            f"Actuator '{actuator_name}' was not found on asset '{asset_name}'."
            f" Available actuators: {list(asset.actuators.keys())}."
        )
    actuator = asset.actuators[actuator_name]

    names = list(display_joint_names) if display_joint_names is not None else list(actuator.display_joint_names)
    if len(names) == 0:
        return

    _compute_actuator_state(env, asset_name, actuator_name)
    _, display_position, display_velocity = actuator.get_display_joint_state()
    if len(names) != display_position.shape[1]:
        raise ValueError(
            f"Parallel transmission display synchronization expected {display_position.shape[1]} display joints, "
            f"got {len(names)} names."
        )

    target_asset_name = asset_name if display_asset_name is None else display_asset_name
    display_asset = env.scene[target_asset_name]
    cache_key = (target_asset_name, tuple(names))
    cache = getattr(env, "_parallel_transmission_display_joint_cache", None)
    if cache is None:
        cache = {}
        setattr(env, "_parallel_transmission_display_joint_cache", cache)
    if cache_key not in cache:
        joint_ids, _ = display_asset.find_joints(names, preserve_order=True)
        if len(joint_ids) != len(names):
            raise ValueError(f"Expected {len(names)} display joints matching {names}, found {joint_ids}.")
        cache[cache_key] = joint_ids
    joint_ids = cache[cache_key]

    resolved_env_ids = _resolve_env_ids(env, env_ids)
    if isinstance(resolved_env_ids, slice):
        position_target = display_position
        velocity_target = display_velocity
    else:
        position_target = display_position[resolved_env_ids]
        velocity_target = display_velocity[resolved_env_ids]
    display_asset.set_joint_position_target(position_target, joint_ids=joint_ids, env_ids=resolved_env_ids)
    display_asset.set_joint_velocity_target(velocity_target, joint_ids=joint_ids, env_ids=resolved_env_ids)
