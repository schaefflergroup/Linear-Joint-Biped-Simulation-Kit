# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2025- Shenzhen Zhongqing Robot Technology Co., Ltd. ("EngineAI").
# Copyright (c) 2024 Beijing RobotEra TECHNOLOGY CO.,LTD.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Schaeffler rewards adapted from EngineAI and Humanoid-Gym.

See ``../LICENSE.engineai`` for the velocity-task library and
``../LICENSE.humanoid_gym`` for the foot/knee distance rewards. Generic Isaac Lab
penalties remain shared. All joint-based terms take explicit selections; the task
selects only effective output joints. Stateful terms own their resettable history.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_apply_inverse, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _stand_command(commands: torch.Tensor, threshold: float) -> torch.Tensor:
    return (torch.norm(commands[:, :2], dim=1) < threshold) & (torch.abs(commands[:, 2]) < threshold)


def _linear_tracking_score(
    distance: torch.Tensor,
    sigma: float,
    precision_sigma: float = 2.0,
    precision_fraction: float = 0.0,
) -> torch.Tensor:
    """Optional broad/precision mixture in [0, 1], shared with rollout diagnostics.

    A zero precision fraction preserves the original single exponential exactly.
    The outer reward weight remains the maximum score; it is not doubled by mixing.
    """
    if not 0.0 <= precision_fraction <= 1.0:
        raise ValueError("precision_fraction must be in [0, 1].")
    broad = torch.exp(-distance * sigma)
    if precision_fraction == 0.0:
        return broad
    if not math.isfinite(precision_sigma) or precision_sigma <= 0.0:
        raise ValueError("precision_sigma must be finite and positive.")
    return (1.0 - precision_fraction) * broad + precision_fraction * torch.exp(-distance * precision_sigma)


def track_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv,
    sigma: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    stand_threshold: float = 0.06,
    precision_sigma: float = 2.0,
    precision_fraction: float = 0.0,
) -> torch.Tensor:
    """Reward heading-frame XY tracking, using L1 error when standing and squared error when moving."""
    commands = env.command_manager.get_command(command_name)
    asset = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    error = commands[:, :2] - vel_yaw[:, :2]
    distance = torch.where(_stand_command(commands, stand_threshold), error.abs().sum(dim=1), error.square().sum(dim=1))
    return _linear_tracking_score(distance, sigma, precision_sigma, precision_fraction)


def _linear_tracking_sigma(
    env: ManagerBasedRLEnv,
    sigma: float,
    final_sigma: float,
    warmup_steps: int,
    ramp_steps: int,
    step_offset: int,
) -> float:
    """Shared tightening schedule for the independent pelvis-frame and COM tracking terms."""
    if not (math.isfinite(sigma) and math.isfinite(final_sigma) and 0.0 < sigma <= final_sigma):
        raise ValueError("Tracking curriculum requires finite 0 < sigma <= final_sigma.")
    if warmup_steps < 0 or ramp_steps <= 0 or step_offset < 0:
        raise ValueError("Tracking curriculum requires nonnegative warmup/offset and a positive ramp_steps.")
    progress = min(max((env.common_step_counter + step_offset - warmup_steps) / ramp_steps, 0.0), 1.0)
    return sigma + (final_sigma - sigma) * progress


def track_lin_vel_xy_yaw_frame_exp_with_curriculum(
    env: ManagerBasedRLEnv,
    sigma: float,
    final_sigma: float,
    warmup_steps: int,
    ramp_steps: int,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    stand_threshold: float = 0.06,
    step_offset: int = 0,
    precision_sigma: float = 2.0,
    precision_fraction: float = 0.0,
) -> torch.Tensor:
    """Tighten the tracking kernel after warmup, without changing its maximum reward.

    Steps are policy/control steps per environment, not physics substeps or the
    batch's total transitions. Episode resets do not restart the schedule. For a
    resumed run, ``step_offset`` supplies completed control steps because the
    standard runner does not restore the environment's common step counter.
    An optional fixed precision kernel can be mixed in. Set ``sigma=final_sigma``
    to keep the broad component fixed as well, independently of training age.
    """
    current_sigma = _linear_tracking_sigma(env, sigma, final_sigma, warmup_steps, ramp_steps, step_offset)
    # The logger retains per-step dictionaries by reference: do not overwrite
    # a previous step's coefficient while it is waiting to be averaged.
    env.extras["log"] = {**env.extras.get("log", {}), "Curriculum/linear_tracking_sigma": current_sigma}
    return track_lin_vel_xy_yaw_frame_exp(
        env, current_sigma, command_name, asset_cfg, stand_threshold, precision_sigma, precision_fraction
    )


def track_ang_vel_z_world_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigma: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    stand_threshold: float = 0.06,
) -> torch.Tensor:
    """Reward world yaw-rate tracking, using L1 error when standing and squared error when moving."""
    commands = env.command_manager.get_command(command_name)
    asset = env.scene[asset_cfg.name]
    error = commands[:, 2] - asset.data.root_ang_vel_w[:, 2]
    distance = torch.where(_stand_command(commands, stand_threshold), error.abs(), error.square())
    return torch.exp(-distance * sigma)


def _root_com_position_w(asset, env_ids=slice(None)) -> torch.Tensor:
    """Compose the current root COM without using the potentially stale world-COM cache.

    Root-pose reset writes update the link pose immediately, but the SDK's
    ``root_com_pos_w`` cache may still describe the episode that just ended.
    """
    data = asset.data
    return data.root_link_pos_w[env_ids] + quat_apply(data.root_link_quat_w[env_ids], data.body_com_pos_b[env_ids, 0])


class BaseMotionDirection(ManagerTermBase):
    """Shape straight-running COM direction, with body-heading feedback below ``min_speed``.

    The world-frame reference starts at the root's forward heading at reset and
    advances by the commanded yaw rate, never by measured pelvis rotation. The
    COM score requires uninterrupted positive-forward commands with zero lateral/
    yaw commands. A moving turn updates the reference without mixing turn motion
    into the next straight-running window. Below ``min_speed``, compare measured
    body heading with that same reference, including standing and in-place turns.

    Both branches use ``exp(-(heading_error / angle_std)**2)`` in [0, 1]. Moving
    environments return zero during COM warmup or unsupported commands; low-motion
    environments use body feedback from the first sample. There is no cross-track
    position error, actor observation, or path-following feedback.

    ``window_s`` is rounded up to whole control steps at construction. History is
    episode-local and causal. Gaps in evaluation require a fresh window and retain
    the last reference: commands during skipped evaluations cannot be integrated.
    Configure the weight before an episode, or reset after enabling a skipped term.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        for name, value in (
            ("window_s", cfg.params["window_s"]),
            ("angle_std", cfg.params["angle_std"]),
            ("min_speed", cfg.params.get("min_speed", 0.2)),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"BaseMotionDirection requires finite positive {name}.")
        self._asset = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self._window_steps = math.ceil(cfg.params["window_s"] / env.step_dt)
        self._position_history = torch.empty(
            (self._window_steps, env.num_envs, 2), device=env.device, dtype=self._asset.data.root_com_pos_w.dtype
        )
        self._reference_heading = torch.empty(env.num_envs, device=env.device)
        self._sample_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._history_count = torch.zeros_like(self._sample_count)
        self._reward = torch.zeros(env.num_envs, device=env.device)
        self._history_index = 0
        self._last_step = env.common_step_counter
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # Reset events have already finalized the root pose before reward-manager reset.
        self._reference_heading[ids] = self._asset.data.heading_w[ids]
        self._position_history[:, ids] = _root_com_position_w(self._asset, ids)[:, :2]
        self._sample_count[ids] = 0
        self._history_count[ids] = 0
        self._reward[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        window_s: float,
        angle_std: float,
        min_speed: float = 0.2,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        if self._last_step == env.common_step_counter:
            return self._reward.clone()
        position = self._asset.data.root_com_pos_w[:, :2]
        if env.common_step_counter != self._last_step + 1:
            self._position_history[:] = position
            self._sample_count.zero_()
            self._history_count.zero_()
            self._reward.zero_()
            self._last_step = env.common_step_counter
            return self._reward.clone()

        # Reward computation precedes command resampling: integrate the command just executed.
        commands = env.command_manager.get_command(command_name)
        self._reference_heading.copy_(wrap_to_pi(self._reference_heading + commands[:, 2] * env.step_dt))
        straight = (commands[:, 0] >= min_speed) & (commands[:, 1:].abs() <= 1.0e-6).all(dim=-1)

        displacement = position - self._position_history[self._history_index]
        self._position_history[self._history_index].copy_(position)
        self._history_index = (self._history_index + 1) % self._window_steps
        self._sample_count.add_(1).clamp_(max=self._window_steps)
        self._sample_count[~straight] = 0
        self._history_count.add_(1).clamp_(max=self._window_steps)
        error = wrap_to_pi(torch.atan2(displacement[:, 1], displacement[:, 0]) - self._reference_heading)
        # Use actual elapsed history, independent of the straight-command warmup.
        speed = displacement.norm(dim=-1) / (self._history_count * env.step_dt)
        valid = (self._sample_count == self._window_steps) & (speed >= min_speed) & straight
        body_error = wrap_to_pi(self._asset.data.heading_w - self._reference_heading)
        self._reward = torch.where(
            speed < min_speed,
            torch.exp(-(body_error / angle_std).square()),
            torch.exp(-(error / angle_std).square()) * valid,
        )
        self._last_step = env.common_step_counter
        return self._reward.clone()


class _ComMotionTracking(ManagerTermBase):
    """Episode-local measured/commanded displacement windows for independent COM tracking rewards."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv, num_windows: int = 1):
        super().__init__(cfg, env)
        window_s = cfg.params["window_s"]
        if not math.isfinite(window_s) or window_s <= 0.0:
            raise ValueError("COM tracking requires finite positive window_s.")
        self._asset = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self._window_steps = math.ceil(window_s / env.step_dt)
        self._window_duration = self._window_steps * env.step_dt
        self._history_steps = num_windows * self._window_steps
        position = self._asset.data.root_com_pos_w[:, :2]
        self._position_history = position.new_empty((self._history_steps, env.num_envs, 2))
        self._command_history = torch.zeros_like(self._position_history)
        self._command_position = torch.zeros_like(position)
        self._displacement = position.new_zeros((num_windows, env.num_envs, 2))
        self._command_displacement = torch.zeros_like(self._displacement)
        self._reference_heading = position.new_empty(env.num_envs)
        self._sample_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._reward = position.new_zeros(env.num_envs)
        self._history_index = 0
        self._last_step = env.common_step_counter
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._reference_heading[ids] = self._asset.data.heading_w[ids]
        self._position_history[:, ids] = _root_com_position_w(self._asset, ids)[:, :2]
        self._command_history[:, ids] = 0.0
        self._command_position[ids] = 0.0
        self._displacement[:, ids] = 0.0
        self._command_displacement[:, ids] = 0.0
        self._sample_count[ids] = 0
        self._reward[ids] = 0.0

    def _update(self, env: ManagerBasedRLEnv, commands: torch.Tensor) -> bool:
        if self._last_step == env.common_step_counter:
            return False
        position = self._asset.data.root_com_pos_w[:, :2]
        if env.common_step_counter != self._last_step + 1:
            # Missed commands cannot be reconstructed. Retain the reference but rewarm motion history.
            self._position_history[:] = position
            self._command_history.zero_()
            self._command_position.zero_()
            self._sample_count.zero_()
            self._reward.zero_()
            self._last_step = env.common_step_counter
            return False

        # Integrate commands in a stable heading frame, not the instantaneously rotating pelvis frame.
        yaw_step = commands[:, 2] * env.step_dt
        midpoint_heading = self._reference_heading + 0.5 * yaw_step
        cosine, sine = midpoint_heading.cos(), midpoint_heading.sin()
        command_velocity = torch.stack(
            (
                cosine * commands[:, 0] - sine * commands[:, 1],
                sine * commands[:, 0] + cosine * commands[:, 1],
            ),
            dim=-1,
        )
        self._command_position.add_(command_velocity * env.step_dt)
        self._reference_heading.copy_(wrap_to_pi(self._reference_heading + yaw_step))

        recent_index = (self._history_index + self._history_steps - self._window_steps) % self._history_steps
        self._displacement[0] = position - self._position_history[recent_index]
        self._command_displacement[0] = self._command_position - self._command_history[recent_index]
        if self._history_steps > self._window_steps:
            self._displacement[1] = self._position_history[recent_index] - self._position_history[self._history_index]
            self._command_displacement[1] = (
                self._command_history[recent_index] - self._command_history[self._history_index]
            )
        self._position_history[self._history_index].copy_(position)
        self._command_history[self._history_index].copy_(self._command_position)
        self._history_index = (self._history_index + 1) % self._history_steps
        self._sample_count.add_(1).clamp_(max=self._history_steps)
        self._last_step = env.common_step_counter
        return True


class TrackComLinearVelocity(_ComMotionTracking):
    """Track window-averaged horizontal base-COM velocity in the commanded heading frame.

    Compare measured and commanded displacements over the same interval, divided
    by its duration. Only their difference over that local window enters the score:
    an accumulated position offset is not penalized. The reference heading starts
    at reset and integrates commanded yaw; pelvis yaw/pitch/roll are otherwise unused.
    During warmup, use the available samples so forward commands still receive
    feedback from rest. No simulator velocity is added to actor observations.
    """

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        window_s: float,
        sigma: float,
        final_sigma: float,
        warmup_steps: int,
        ramp_steps: int,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        stand_threshold: float = 0.06,
        step_offset: int = 0,
        precision_sigma: float = 2.0,
        precision_fraction: float = 0.0,
    ) -> torch.Tensor:
        current_sigma = _linear_tracking_sigma(env, sigma, final_sigma, warmup_steps, ramp_steps, step_offset)
        commands = env.command_manager.get_command(command_name)
        if not self._update(env, commands):
            return self._reward.clone()
        env.extras["log"] = {**env.extras.get("log", {}), "Curriculum/com_linear_tracking_sigma": current_sigma}
        duration = self._sample_count.clamp(min=1, max=self._window_steps) * env.step_dt
        error = (self._displacement[0] - self._command_displacement[0]) / duration[:, None]
        cosine, sine = self._reference_heading.cos(), self._reference_heading.sin()
        error = torch.stack(
            (cosine * error[:, 0] + sine * error[:, 1], -sine * error[:, 0] + cosine * error[:, 1]), dim=-1
        )
        distance = torch.where(
            _stand_command(commands, stand_threshold), error.abs().sum(dim=1), error.square().sum(dim=1)
        )
        self._reward = _linear_tracking_score(distance, current_sigma, precision_sigma, precision_fraction)
        return self._reward.clone()


class TrackComYawRate(_ComMotionTracking):
    """Track COM travel turning, falling back to body angular velocity at low translation.

    Course angles come from two adjacent displacement windows, whose centers are
    ``window_s`` apart. Compare their signed change per second with that of the
    matching commanded displacement windows. At constant forward speed/yaw command,
    this is course yaw rate versus commanded yaw rate; command transitions are
    filtered over the same intervals as measured motion. Direction changes must
    stay below pi per window to avoid angle aliasing.

    The COM branch requires two full windows and sufficient actual/commanded
    displacement in both. When either translation is below ``min_speed`` (or the
    current XY command is), compare measured world-Z body angular velocity with
    the current yaw command instead. Both branches use the same squared-error
    exponential kernel. A moving environment with sufficient translation still
    waits for complete COM history; an empty startup window is not low motion.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env, num_windows=2)
        for name, value in (("sigma", cfg.params["sigma"]), ("min_speed", cfg.params.get("min_speed", 0.2))):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"COM yaw-rate tracking requires finite positive {name}.")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        window_s: float,
        sigma: float,
        min_speed: float = 0.2,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        commands = env.command_manager.get_command(command_name)
        if not self._update(env, commands):
            return self._reward.clone()
        course = torch.atan2(self._displacement[:, :, 1], self._displacement[:, :, 0])
        command_course = torch.atan2(self._command_displacement[:, :, 1], self._command_displacement[:, :, 0])
        yaw_rate = wrap_to_pi(course[0] - course[1]) / self._window_duration
        command_yaw_rate = wrap_to_pi(command_course[0] - command_course[1]) / self._window_duration
        # Do not mistake missing warmup samples for measured zero velocity.
        window_samples = torch.stack(
            (
                self._sample_count.clamp(max=self._window_steps),
                (self._sample_count - self._window_steps).clamp(min=0),
            )
        )
        min_displacement = min_speed * env.step_dt * window_samples
        moving = (self._displacement.norm(dim=-1) >= min_displacement).all(dim=0)
        commanded = (self._command_displacement.norm(dim=-1) >= min_displacement).all(dim=0)
        use_com = moving & commanded & (commands[:, :2].norm(dim=-1) >= min_speed)
        com_reward = torch.exp(-sigma * (yaw_rate - command_yaw_rate).square())
        body_error = self._asset.data.root_ang_vel_w[:, 2] - commands[:, 2]
        self._reward = torch.where(
            use_com,
            com_reward * (self._sample_count == self._history_steps),
            torch.exp(-sigma * body_error.square()),
        )
        return self._reward.clone()


def feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    max_air_time: float | None = None,
) -> torch.Tensor:
    """Reward air time above the threshold on touchdown, optionally capped, and gated by an XY command."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    if max_air_time is not None:
        if max_air_time < threshold:
            raise ValueError("max_air_time must be greater than or equal to threshold.")
        last_air_time = last_air_time.clamp(max=max_air_time)
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    spin_radius: float = 0.1,
) -> torch.Tensor:
    """Penalize world-XY sliding and world-Z spinning of feet with recent contact.

    ``spin_radius`` (metres) converts absolute yaw rate to an equivalent tangential
    speed, added to horizontal speed. It is a reward scale, not a contact/friction
    parameter. Each entity uses its own resolved body indices.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    spin_speed = spin_radius * asset.data.body_ang_vel_w[:, asset_cfg.body_ids, 2].abs()
    return torch.sum((body_vel.norm(dim=-1) + spin_speed) * contacts, dim=1)


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward single-support duration, capped at the threshold and gated by an XY command."""
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    duration = torch.where(in_contact, contact_time, air_time)
    single_stance = in_contact.sum(dim=1) == 1
    reward = torch.where(single_stance.unsqueeze(-1), duration, 0.0).min(dim=1).values.clamp(max=threshold)
    return reward * (torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1)


def feet_air_time_similarity(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, scale: float = 4.0, min_air_time: float = 0.0
) -> torch.Tensor:
    """Reward matching completed air times when either of two feet lands."""
    sensor = env.scene.sensors[sensor_cfg.name]
    air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    if air_time.shape[1] != 2:
        raise ValueError("feet_air_time_similarity requires exactly two selected feet.")
    contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids].any(dim=1)
    valid = (air_time > min_air_time).all(dim=1)
    return torch.exp(-(air_time[:, 0] - air_time[:, 1]).abs() * scale) * (contact & valid)


def feet_stumble(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, tangential_threshold: float = 2.0, normal_threshold: float = 1.0
) -> torch.Tensor:
    """Count feet with large horizontal contact force but little vertical support force."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids]
    return ((forces[..., :2].norm(dim=-1) > tangential_threshold) & (forces[..., 2].abs() < normal_threshold)).sum(
        dim=1
    )


def _contact_modes(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, force_threshold: float):
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.net_forces_w_history
    if history is None:
        history = sensor.data.net_forces_w.unsqueeze(1)
    single_support = ((history[:, :, sensor_cfg.body_ids, 2] > force_threshold).sum(dim=-1) == 1).any(dim=1)
    # ContactSensor stores newest history at index 0; use current forces explicitly.
    double_support = (sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > force_threshold).sum(dim=-1) == 2
    return single_support, double_support


def feet_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    stand_threshold: float = 0.06,
    force_threshold: float = 5.0,
) -> torch.Tensor:
    """Reference legacy variant: standing returns 1 regardless of contact; moving rewards single support.

    Use :func:`feet_contact_fixed` to require actual double support while standing.
    """
    standing = _stand_command(env.command_manager.get_command(command_name), stand_threshold)
    single_support, _ = _contact_modes(env, sensor_cfg, force_threshold)
    return (standing | single_support).float()


def feet_contact_fixed(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    stand_threshold: float = 0.06,
    force_threshold: float = 5.0,
) -> torch.Tensor:
    """Reward current double support when standing, or recent single support when moving."""
    standing = _stand_command(env.command_manager.get_command(command_name), stand_threshold)
    single_support, double_support = _contact_modes(env, sensor_cfg, force_threshold)
    return torch.where(standing, double_support, single_support).float()


def feet_position(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    target_positions: tuple[tuple[float, float, float], ...],
    stand_threshold: float = 0.06,
) -> torch.Tensor:
    """Reward the heading-frame stance when standing; return 1 while moving, as in the reference.

    Targets are relative to the base, in ``asset_cfg.body_ids`` order. Unlike the
    reference, no left/right order, ankle spacing, or sole height is hard-coded.
    """
    asset = env.scene[asset_cfg.name]
    relative = asset.data.body_pos_w[:, asset_cfg.body_ids] - asset.data.root_pos_w.unsqueeze(1)
    heading = yaw_quat(asset.data.root_quat_w).unsqueeze(1).expand(-1, relative.shape[1], -1)
    positions = quat_apply_inverse(heading.reshape(-1, 4), relative.reshape(-1, 3)).reshape_as(relative)
    targets = positions.new_tensor(target_positions)
    if targets.shape != positions.shape[1:]:
        raise ValueError("feet_position targets must match the selected foot count and have XYZ coordinates.")
    reward = torch.exp(-(positions - targets).abs().sum(dim=(1, 2)) * 3.0)
    standing = _stand_command(env.command_manager.get_command(command_name), stand_threshold)
    return torch.where(standing, reward, torch.ones_like(reward))


def _body_distance_xy(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_dist: float, max_dist: float
) -> torch.Tensor:
    """Humanoid-Gym's two-sided distance-band kernel, shared by feet and knees."""
    if not 0.0 <= min_dist <= max_dist:
        raise ValueError("Distance rewards require 0 <= min_dist <= max_dist (metres).")
    positions = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, :2]
    if positions.shape[1] != 2:
        raise ValueError("Distance rewards require exactly two selected bodies.")
    distance = (positions[:, 0] - positions[:, 1]).norm(dim=1)
    below = (distance - min_dist).clamp(min=-0.5, max=0.0)
    above = (distance - max_dist).clamp(min=0.0, max=0.5)
    return (torch.exp(-100.0 * below.abs()) + torch.exp(-100.0 * above.abs())) / 2


def feet_distance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_dist: float, max_dist: float) -> torch.Tensor:
    """Reward two foot origins inside a world-XY distance band (metres), as in Humanoid-Gym.

    Returns 1 inside the band and approaches 0.5 outside it, using the reference
    decay of 100 / m and error clipping at 0.5 m. This measures body-origin spacing,
    not collider clearance; it ignores height and has no command/contact gate.
    """
    return _body_distance_xy(env, asset_cfg, min_dist, max_dist)


def knee_distance(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_dist: float, max_dist: float) -> torch.Tensor:
    """Apply the same Humanoid-Gym spacing reward to two explicitly selected knee bodies.

    Bounds are knee distances in metres. To reproduce the reference configuration,
    use half the foot ``max_dist`` as this term's ``max_dist`` (0.25 m, not 0.5 m).
    Like :func:`feet_distance`, this is an ungated world-XY body-origin measurement.
    """
    return _body_distance_xy(env, asset_cfg, min_dist, max_dist)


def _ground_height(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg | None) -> torch.Tensor:
    """Flat environment origin, or highest finite ray hit when a terrain scanner is supplied."""
    ground = env.scene.env_origins[:, 2]
    if sensor_cfg is None:
        return ground
    hits = env.scene.sensors[sensor_cfg.name].data.ray_hits_w
    if hits is None:
        return ground
    heights = hits[..., 2]
    highest = torch.where(torch.isfinite(heights), heights, -torch.inf).max(dim=-1).values
    return torch.where(torch.isfinite(highest), highest, ground)


def feet_regulation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    ankle_height: float,
    base_height_target: float,
    sensor_cfg: SceneEntityCfg | None = None,
    clearance_clip: float = 1.0,
    scale: float = 40.0,
) -> torch.Tensor:
    """Penalize horizontal foot speed near the ground; a ray scanner is optional on flat terrain."""
    asset = env.scene[asset_cfg.name]
    clearance = (
        asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - ankle_height - _ground_height(env, sensor_cfg)[:, None]
    )
    clearance = clearance.clamp(min=0.0, max=clearance_clip)
    speed_squared = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2].square().sum(dim=-1)
    return (torch.exp(-clearance / base_height_target * scale) * speed_squared).sum(dim=1)


def feet_landing_velocity(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    velocity_threshold: float = 0.25,
    power: float = 2.0,
) -> torch.Tensor:
    """Penalize downward foot speed beyond the threshold on first contact."""
    first_contact = env.scene.sensors[sensor_cfg.name].compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    velocity = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
    return ((-velocity - velocity_threshold).clamp(min=0.0).pow(power) * first_contact).sum(dim=1)


def feet_z_velocity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, power: float = 2.0) -> torch.Tensor:
    """Penalize downward foot velocity, whether or not the feet are in contact."""
    velocity = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
    return (-velocity).clamp(min=0.0).pow(power).sum(dim=1)


def base_height_tracking(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
    tolerance: float = 0.0,
) -> torch.Tensor:
    """Reward base height above local ground, with full reward inside the target +/- tolerance band."""
    if tolerance < 0.0:
        raise ValueError("tolerance must be nonnegative.")
    height = env.scene[asset_cfg.name].data.root_pos_w[:, 2] - _ground_height(env, sensor_cfg)
    error = ((height - target_height).abs() - tolerance).clamp(min=0.0)
    return torch.exp(-error * 30.0)


def energy_cost(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum absolute output mechanical power (Nm * rad/s), not squared torque or electrical energy."""
    data = env.scene[asset_cfg.name].data
    return (data.applied_torque[:, asset_cfg.joint_ids] * data.joint_vel[:, asset_cfg.joint_ids]).abs().sum(dim=1)


def feet_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    stand_threshold: float = 0.06,
    roll_tolerance: float = 0.0,
    pitch_tolerance: float = 0.0,
    sensor_cfg: SceneEntityCfg | None = None,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward foot alignment, optionally within tilt bands and only for feet in contact.

    With no contact sensor and zero tolerances this is the original all-feet
    reference reward. With a sensor, swing feet add no error and flight returns
    one. Use :func:`feet_orientation_in_contact` for a zero-baseline penalty.
    """
    if min(roll_tolerance, pitch_tolerance, force_threshold) < 0.0:
        raise ValueError("Foot orientation tolerances and force_threshold must be nonnegative.")
    data = env.scene[asset_cfg.name].data
    quats = data.body_quat_w[:, asset_cfg.body_ids]
    roll, pitch, yaw = euler_xyz_from_quat(quats.reshape(-1, 4))
    tilt_error = (
        (wrap_to_pi(roll).abs() - roll_tolerance).clamp_min(0.0)
        + (wrap_to_pi(pitch).abs() - pitch_tolerance).clamp_min(0.0)
    ).reshape(quats.shape[:2])
    base_yaw = euler_xyz_from_quat(data.root_quat_w)[2]
    yaw_error = wrap_to_pi(yaw.reshape(quats.shape[:2]) - base_yaw[:, None]).abs()
    turning = env.command_manager.get_command(command_name)[:, 2].abs() > stand_threshold
    error = tilt_error + torch.where(turning[:, None], 0.0, yaw_error)
    if sensor_cfg is not None:
        forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids]
        contacts = forces.norm(dim=-1) > force_threshold
        if contacts.shape != error.shape:
            raise ValueError("Foot orientation requires matching sensor and articulation foot selections.")
        error = error * contacts
    return torch.exp(-error.sum(dim=1) * 2.0)


def feet_orientation_in_contact(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    stand_threshold: float = 0.06,
    roll_tolerance: float = 0.0,
    pitch_tolerance: float = 0.0,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Bounded misalignment cost for contacting feet; use a negative reward weight.

    Flat stance, tolerated toe-off, and flight all cost zero. There is no extra
    survival/contact-count bonus, and swing-foot orientation is unconstrained.
    """
    return 1.0 - feet_orientation(
        env, asset_cfg, command_name, stand_threshold, roll_tolerance, pitch_tolerance, sensor_cfg, force_threshold
    )


def base_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    roll_tolerance: float = 0.0,
    pitch_tolerance: float = 0.0,
) -> torch.Tensor:
    """Reward base roll/pitch within permitted lean bands; zero tolerances recover the reference kernel."""
    if min(roll_tolerance, pitch_tolerance) < 0.0:
        raise ValueError("Base orientation tolerances must be nonnegative.")
    roll, pitch, _ = euler_xyz_from_quat(env.scene[asset_cfg.name].data.root_quat_w)
    error = (wrap_to_pi(roll).abs() - roll_tolerance).clamp_min(0.0) + (
        wrap_to_pi(pitch).abs() - pitch_tolerance
    ).clamp_min(0.0)
    return torch.exp(-error * 10.0)


def reward_waist_pos(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, joint_names: list[str] | str | None = None, scale: float = 5.0
) -> torch.Tensor:
    """Reward selected joints near zero. Retained for waist-equipped robots; Schaeffler has no waist DOF."""
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids if joint_names is None else asset.find_joints(joint_names, preserve_order=True)[0]
    return torch.exp(-asset.data.joint_pos[:, ids].abs().sum(dim=1) * scale)


# The reference's misleadingly named helper is a sliding penalty, not a force-based stumble test.
penalize_foot_stumble = feet_slide


def joint_deviation_exp(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, tolerance: float = 0.1, scale: float = 3.0, max_err: float = 50.0
) -> torch.Tensor:
    """Reward selected output joints near their default pose, with a norm deadband."""
    data = env.scene[asset_cfg.name].data
    error = (data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]).norm(dim=1)
    return torch.exp(-(error - tolerance).clamp(min=0.0, max=max_err) * scale)


def joint_pos_range_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, lower: float, upper: float) -> torch.Tensor:
    """Sum squared measured-angle excursions outside an operating band; use a negative weight.

    The band is independent of physical joint limits and action targets. It applies
    in both stance and swing, without requiring feet to stay level or prescribing a gait phase.
    """
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("Joint operating range requires finite lower < upper.")
    position = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    excursion = (lower - position).clamp_min(0.0) + (position - upper).clamp_min(0.0)
    return excursion.square().sum(dim=1)


def _curriculum_scale(env: ManagerBasedRLEnv, start_scale: float, power: float, interval_steps: int) -> float:
    """Reference schedule measured in environment control steps, not optimizer epochs."""
    return start_scale ** (power ** (env.common_step_counter // max(interval_steps, 1)))


def action_rate_with_curriculum(
    env: ManagerBasedRLEnv, start_scale: float, power: float, interval_steps: int
) -> torch.Tensor:
    """Ramp the normalized policy-action first-difference penalty toward full weight."""
    return mdp.action_rate_l2(env) * _curriculum_scale(env, start_scale, power, interval_steps)


def energy_cost_with_curriculum(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, start_scale: float, power: float, interval_steps: int
) -> torch.Tensor:
    """Ramp the selected output-joint mechanical-power penalty toward full weight."""
    return energy_cost(env, asset_cfg) * _curriculum_scale(env, start_scale, power, interval_steps)


class ActionSmoothness(ManagerTermBase):
    """Squared second differences of normalized policy actions, with episode-local history."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_prev_action = torch.zeros_like(env.action_manager.action)
        self._reward = torch.zeros(env.num_envs, device=env.device)
        self._last_step = -1

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._prev_prev_action[ids] = 0.0
        self._reward[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        if self._last_step != env.common_step_counter:
            difference = env.action_manager.action + self._prev_prev_action - 2.0 * env.action_manager.prev_action
            self._reward = difference.square().sum(dim=1)
            self._prev_prev_action.copy_(env.action_manager.prev_action)
            self._last_step = env.common_step_counter
        return self._reward.clone()


class ActionSmoothnessWithCurriculum(ActionSmoothness):
    """Second-difference penalty with the same control-step schedule as action rate."""

    def __call__(self, env: ManagerBasedRLEnv, start_scale: float, power: float, interval_steps: int) -> torch.Tensor:
        return super().__call__(env) * _curriculum_scale(env, start_scale, power, interval_steps)


class FootSoundSuppression(ManagerTermBase):
    """Reference proxy for impact noise: bounded changes in foot vertical velocity, not acoustic simulation."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        selection = cfg.params["asset_cfg"]
        self._previous_velocity = torch.zeros_like(
            env.scene[selection.name].data.body_lin_vel_w[:, selection.body_ids, 2]
        )
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._reward = torch.zeros(env.num_envs, device=env.device)
        self._last_step = -1

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._valid[ids] = False
        self._reward[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, max_delta: float = 0.5) -> torch.Tensor:
        if self._last_step != env.common_step_counter:
            velocity = env.scene[asset_cfg.name].data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
            difference = (velocity - self._previous_velocity).clamp(min=-max_delta, max=max_delta)
            self._reward = difference.square().sum(dim=1) * self._valid
            self._previous_velocity.copy_(velocity)
            self._valid[:] = True
            self._last_step = env.common_step_counter
        return self._reward.clone()
