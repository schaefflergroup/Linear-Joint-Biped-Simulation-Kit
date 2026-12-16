# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Reset-time display synchronization for the configured leg transmissions."""

import torch

from isaaclab_parallel_transmission.tasks.common.mdp.events import (
    sync_parallel_transmission_display_joints,
)


def reset_bipedal_leg_displays(
    env,
    env_ids: torch.Tensor | None,
    asset_name: str = "robot",
    actuator_names: tuple[str, ...] = ("hip_pitch", "knee_pitch", "ankle"),
) -> None:
    """Recompute display state after resetting outputs, including resets within the same simulation tick."""

    asset = env.scene[asset_name]
    env_ids = slice(None) if env_ids is None else env_ids
    cache = getattr(env, "_parallel_transmission_observation_cache", {})
    for actuator_name in actuator_names:
        # Reset may change measured joints without advancing the observation cache's clock token.
        cache.pop((asset_name, actuator_name), None)
        sync_parallel_transmission_display_joints(env, env_ids, asset_name, actuator_name)
        actuator = asset.actuators[actuator_name]
        if actuator.display_joint_names:
            joint_ids, _ = asset.find_joints(actuator.display_joint_names, preserve_order=True)
            _, position, velocity = actuator.get_display_joint_state()
            asset.write_joint_state_to_sim(position[env_ids], velocity[env_ids], joint_ids=joint_ids, env_ids=env_ids)
