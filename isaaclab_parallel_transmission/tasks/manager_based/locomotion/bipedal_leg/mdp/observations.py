# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Motion features shared by ordinary observations and pre-reset AMP capture."""

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse


def _drive_feedback_joint_state(env, asset_cfg: SceneEntityCfg, transmission_names: tuple[str, ...]):
    """Refresh ideal encoder samples after physics/reset, once per observation frame.

    Only this simulation sensor adapter reads true transmission coordinates. It
    generates cylinder/crank measurements, then the estimator supplies the actor.
    ArticulationData and display states are never overwritten.
    """
    asset = env.scene[asset_cfg.name]
    transmissions = [asset.actuators[name] for name in transmission_names]
    if not transmissions or any(actuator.cfg.feedback_mode != "drive_state" for actuator in transmissions):
        raise ValueError("Drive-feedback observations require all named transmissions to enable drive_state feedback.")
    key = (asset.data._sim_timestamp, tuple(actuator._drive_feedback.reset_generation for actuator in transmissions))
    caches = getattr(env, "_drive_feedback_observation_cache", None)
    if caches is None:
        caches = env._drive_feedback_observation_cache = {}
    cache_name = (asset_cfg.name, tuple(transmission_names))
    cached = caches.get(cache_name)
    if cached is None or cached[0] != key:
        # Ordinary hip encoders retain their measured coordinates; overwrite every
        # transmission output with its estimate before exposing any actor values.
        position, velocity = asset.data.joint_pos.clone(), asset.data.joint_vel.clone()
        for actuator in transmissions:
            ids = actuator.joint_indices
            actuator.refresh_drive_feedback(asset.data.joint_pos[:, ids], asset.data.joint_vel[:, ids])
            position[:, ids], velocity[:, ids] = actuator.get_estimated_joint_state()
        caches[cache_name] = (key, position, velocity)
    return caches[cache_name][1:]


def drive_feedback_joint_pos_rel(env, asset_cfg: SceneEntityCfg, transmission_names: tuple[str, ...]) -> torch.Tensor:
    """Estimated effective-output angles plus direct encoders, in the existing policy order."""
    position, _ = _drive_feedback_joint_state(env, asset_cfg, transmission_names)
    return (position - env.scene[asset_cfg.name].data.default_joint_pos)[:, asset_cfg.joint_ids]


def drive_feedback_joint_vel_rel(env, asset_cfg: SceneEntityCfg, transmission_names: tuple[str, ...]) -> torch.Tensor:
    """Estimated effective-output speeds plus direct encoders; scale/noise/history remain term settings."""
    _, velocity = _drive_feedback_joint_state(env, asset_cfg, transmission_names)
    return (velocity - env.scene[asset_cfg.name].data.default_joint_vel)[:, asset_cfg.joint_ids]


def amp_frame(
    env,
    asset_cfg: SceneEntityCfg,
    joint_position_scale: float,
    base_linear_velocity_scale: float,
    joint_velocity_scale: float,
    base_angular_velocity_scale: float,
) -> torch.Tensor:
    """Output angles/speeds, root velocities/gravity and relative foot positions.

    The NPZ velocity belongs to the root link origin, not its center of mass.
    ``root_lin_vel_b`` is the COM velocity in Isaac Lab, so use the explicit
    link-origin property here. Display joints never enter these features.
    """
    asset = env.scene[asset_cfg.name]
    data = asset.data
    positions = data.body_link_pos_w[:, asset_cfg.body_ids] - data.root_link_pos_w.unsqueeze(1)
    orientations = data.root_link_quat_w.unsqueeze(1).expand(-1, positions.shape[1], -1)
    relative_positions = quat_apply_inverse(orientations.reshape(-1, 4), positions.reshape(-1, 3))
    return torch.cat(
        (
            data.joint_pos[:, asset_cfg.joint_ids] * joint_position_scale,
            data.joint_vel[:, asset_cfg.joint_ids] * joint_velocity_scale,
            data.root_link_lin_vel_b * base_linear_velocity_scale,
            data.root_link_ang_vel_b * base_angular_velocity_scale,
            data.projected_gravity_b,
            relative_positions.reshape(positions.shape[0], -1),
        ),
        dim=-1,
    )
