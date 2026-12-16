# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Pre-reset locomotion diagnostics, independent of rewards and actor observations.

Tracking errors are sampled once per control step, including terminal samples.
MAE for XY is the mean Euclidean error; RMSE is sqrt(mean(squared XY norm)).
Fixed scores use exp(-(error / tolerance)**2), with 0.5 m/s and 0.2 rad/s
tolerances. Low feedback means the configured, unweighted linear score < 0.01;
the additional high-speed statistic selects commanded XY speed >= 5 m/s.

Body velocity uses the current pelvis-yaw frame. COM velocity/course uses the
same reset-anchored commanded-heading integration and causal displacement
windows as the COM rewards, but owns independent histories. COM is the root
rigid body's COM, not the whole-robot centroid. At low translation COM yaw
uses body world-Z angular velocity; moving yaw warmup is excluded and coverage
is logged. Cross-track drift is a time-sample mean relative to the integrated
commanded displacement since reset, not a path-following reward.

Legacy Metrics/base_velocity and Episode_Reward tags remain unchanged. The
standalone trainer enables this collector; ordinary playback does not.
Episode_Reward_Per_Second divides each completed episode's weighted reward
sum by its measured elapsed seconds, then averages episodes equally. Randomized
initial episode ages and the maximum episode duration are not denominators.
Episodes counts refer only to completions in the current rollout. Non-timeout
terminations (contact/height/orientation failures in this task) count as falls;
a coincident timeout is not counted twice. Fractions use completed episodes,
not reset batches, and are omitted when no episodes completed.
"""

import math

import torch


class _MetricAccumulator:
    """Accumulate sufficient statistics without retaining per-step GPU tensors."""

    def __init__(self):
        self._sums = {}
        self._counts = {}
        self._reductions = {}

    def add(self, name, values, *, mask=None, reduction="mean"):
        values = values.detach().float()
        if reduction == "rmse":
            values = values.square()
        total = values.sum() if mask is None else torch.where(mask, values, 0.0).sum()
        count = values.numel() if mask is None else mask.sum()
        self._sums[name] = self._sums.get(name, 0.0) + total
        self._counts[name] = self._counts.get(name, 0) + count
        self._reductions[name] = reduction

    def pop(self):
        result = {}
        for name, total in self._sums.items():
            if self._reductions[name] == "sum":
                result[name] = total.item()
                continue
            count = self._counts[name]
            if isinstance(count, torch.Tensor):
                count = count.item()
            if count == 0:
                continue  # Missing coverage is not perfect tracking or a NaN scalar.
            value = total.item() / count
            result[name] = math.sqrt(value) if self._reductions[name] == "rmse" else value
        self._sums.clear()
        self._counts.clear()
        self._reductions.clear()
        return result


class BipedalLegTrainingMetrics:
    """Read-only physical measurements reduced over the learner's actual rollout."""

    def __init__(self, env):
        from .mdp.rewards import _ComMotionTracking, _root_com_position_w

        self._env = env
        self._asset = env.scene["robot"]
        self._metrics = _MetricAccumulator()
        self._com_linear = _ComMotionTracking(env.cfg.rewards.track_com_linear_velocity, env)
        self._com_yaw = _ComMotionTracking(env.cfg.rewards.track_com_yaw_rate, env, num_windows=2)
        self._origin = _root_com_position_w(self._asset)[:, :2].clone()
        self._last_step = env.common_step_counter
        self._episode_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    @torch.no_grad()
    def record_episode_end(self, env_ids):
        """Read completed-episode sums before the parent reset clears them."""
        steps = self._episode_steps[env_ids]
        finished = (steps > 0) & self._env.termination_manager.dones[env_ids]
        falls = finished & self._env.termination_manager.terminated[env_ids]
        timeouts = finished & self._env.termination_manager.time_outs[env_ids] & ~falls
        for name, outcome in (("completed", finished), ("falls", falls), ("timeouts", timeouts)):
            self._metrics.add(f"Episodes/{name}", outcome, reduction="sum")
        self._metrics.add("Episodes/fall_fraction", falls, mask=finished)
        self._metrics.add("Episodes/timeout_fraction", timeouts, mask=finished)
        duration = steps.clamp(min=1) * self._env.step_dt
        self._metrics.add("Episodes/actual_duration_s", duration, mask=finished)
        # RewardManager exposes no getter for episode sums. These are read-only,
        # already weighted and integrated with dt; never change the SDK's buffers.
        for name, total in self._env.reward_manager._episode_sums.items():
            self._metrics.add(f"Episode_Reward_Per_Second/{name}", total[env_ids] / duration, mask=finished)

    def reset(self, env_ids):
        from .mdp.rewards import _root_com_position_w

        self._com_linear.reset(env_ids)
        self._com_yaw.reset(env_ids)
        self._origin[env_ids] = _root_com_position_w(self._asset, env_ids)[:, :2]
        self._episode_steps[env_ids] = 0

    @torch.no_grad()
    def record_step(self):
        from .mdp.rewards import _linear_tracking_score, _linear_tracking_sigma, _stand_command

        env = self._env
        if self._last_step == env.common_step_counter:
            return
        self._last_step = env.common_step_counter
        self._episode_steps.add_(1)
        commands = env.command_manager.get_command("base_velocity")
        self._com_linear._update(env, commands)
        self._com_yaw._update(env, commands)
        data = self._asset.data
        heading = data.heading_w
        velocity = self._rotate_xy(data.root_lin_vel_w[:, :2], heading)
        command_speed = commands[:, :2].norm(dim=-1)
        high_speed = command_speed >= 5.0
        self._metrics.add("Tracking/command_speed_mps", command_speed)
        self._metrics.add("Tracking/body_forward_speed_mps", velocity[:, 0])
        self._metrics.add("Tracking/high_speed_sample_fraction", high_speed)
        com = self._com_linear
        duration = com._sample_count.clamp(min=1, max=com._window_steps) * env.step_dt
        com_velocity = self._rotate_xy(com._displacement[0] / duration[:, None], com._reference_heading)
        self._metrics.add("Tracking/com_forward_speed_mps", com_velocity[:, 0])
        com_error = self._rotate_xy(
            (com._displacement[0] - com._command_displacement[0]) / duration[:, None], com._reference_heading
        )
        for name, error, term in (
            ("body", velocity - commands[:, :2], env.cfg.rewards.track_linear_velocity),
            ("com", com_error, env.cfg.rewards.track_com_linear_velocity),
        ):
            params = term.params
            sigma = _linear_tracking_sigma(
                env,
                **{key: params[key] for key in ("sigma", "final_sigma", "warmup_steps", "ramp_steps")},
                step_offset=params.get("step_offset", 0),
            )
            distance = torch.where(
                _stand_command(commands, params.get("stand_threshold", 0.06)),
                error.abs().sum(dim=-1),
                error.square().sum(dim=-1),
            )
            norm = error.norm(dim=-1)
            score = _linear_tracking_score(
                distance, sigma, params.get("precision_sigma", 2.0), params.get("precision_fraction", 0.0)
            )
            prefix = f"Tracking/{name}_linear"
            self._metrics.add(f"{prefix}_mae_mps", norm)
            self._metrics.add(f"{prefix}_rmse_mps", norm, reduction="rmse")
            self._metrics.add(f"{prefix}_fixed_score", torch.exp(-(norm / 0.5).square()))
            self._metrics.add(f"{prefix}_within_tolerance_fraction", norm <= 0.5)
            self._metrics.add(f"{prefix}_raw_score", score)
            self._metrics.add(f"{prefix}_low_feedback_fraction", score < 0.01)
            self._metrics.add(f"{prefix}_high_speed_low_feedback_fraction", score < 0.01, mask=high_speed)

        body_yaw_error = data.root_ang_vel_w[:, 2] - commands[:, 2]
        yaw = self._com_yaw
        course = torch.atan2(yaw._displacement[..., 1], yaw._displacement[..., 0])
        command_course = torch.atan2(yaw._command_displacement[..., 1], yaw._command_displacement[..., 0])
        com_yaw_error = self._wrap(course[0] - course[1]) / yaw._window_duration
        com_yaw_error -= self._wrap(command_course[0] - command_course[1]) / yaw._window_duration
        samples = torch.stack(
            (
                yaw._sample_count.clamp(max=yaw._window_steps),
                (yaw._sample_count - yaw._window_steps).clamp(min=0),
            )
        )
        min_speed = env.cfg.rewards.track_com_yaw_rate.params.get("min_speed", 0.2)
        threshold = min_speed * env.step_dt * samples
        use_com = (yaw._displacement.norm(dim=-1) >= threshold).all(dim=0)
        use_com &= (yaw._command_displacement.norm(dim=-1) >= threshold).all(dim=0) & (command_speed >= min_speed)
        yaw_valid = ~use_com | (yaw._sample_count == yaw._history_steps)
        self._metrics.add("Tracking/com_yaw_valid_fraction", yaw_valid)
        self._metrics.add("Tracking/com_yaw_body_fallback_fraction", ~use_com)
        for name, error, mask in (
            ("body", body_yaw_error, None),
            ("com", torch.where(use_com, com_yaw_error, body_yaw_error), yaw_valid),
        ):
            self._metrics.add(f"Tracking/{name}_yaw_mae_rad_s", error.abs(), mask=mask)
            self._metrics.add(f"Tracking/{name}_yaw_rmse_rad_s", error, mask=mask, reduction="rmse")
            self._metrics.add(f"Tracking/{name}_yaw_fixed_score", torch.exp(-(error / 0.2).square()), mask=mask)

        valid_course = com._displacement[0].norm(dim=-1) >= min_speed * duration
        valid_course &= com._command_displacement[0].norm(dim=-1) >= min_speed * duration
        course_error = self._wrap(
            torch.atan2(com._displacement[0, :, 1], com._displacement[0, :, 0])
            - torch.atan2(com._command_displacement[0, :, 1], com._command_displacement[0, :, 0])
        )
        self._metrics.add("Drift/com_course_valid_fraction", valid_course)
        self._metrics.add("Drift/com_course_mae_rad", course_error.abs(), mask=valid_course)
        offset = data.root_com_pos_w[:, :2] - self._origin - com._command_position
        cross_track = self._rotate_xy(offset, com._reference_heading)[:, 1]
        self._metrics.add("Drift/com_cross_track_abs_m", cross_track.abs())
        self._metrics.add("Drift/com_cross_track_bias_m", cross_track)
        self._metrics.add("Drift/pelvis_heading_mae_rad", self._wrap(heading - com._reference_heading).abs())

    def pop_metrics(self):
        """Return rollout statistics and clear sums, keeping ongoing episode histories."""
        values = self._metrics.pop()
        if values:
            for name in ("completed", "falls", "timeouts"):
                values.setdefault(f"Episodes/{name}", 0.0)
        return values

    @staticmethod
    def _rotate_xy(vector, heading):
        cosine, sine = heading.cos(), heading.sin()
        return torch.stack(
            (cosine * vector[:, 0] + sine * vector[:, 1], -sine * vector[:, 0] + cosine * vector[:, 1]), dim=-1
        )

    @staticmethod
    def _wrap(angle):
        return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi
