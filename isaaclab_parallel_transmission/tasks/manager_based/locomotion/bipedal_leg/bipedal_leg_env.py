# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Task-local AMP transition capture and viewport lifecycle handling."""

import copy

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.ui.viewport_camera_controller import ViewportCameraController

from .mdp.observations import amp_frame


class BipedalLegViewportCameraController(ViewportCameraController):
    """Keep late render callbacks from accessing invalidated physics handles."""

    def __init__(self, env, cfg):
        self._is_closed = False
        super().__init__(env, cfg)

    def close(self):
        """Disconnect tracking before the environment releases its scene."""
        self._is_closed = True
        # The upstream controller exposes subscription cleanup through its destructor.
        super().__del__()

    def _update_tracking_callback(self, event):
        if self._is_closed or self._env._is_closed or self._env.sim.is_stopped():
            return
        if self.cfg.origin_type in ("asset_root", "asset_body"):
            if not self._env.scene[self.cfg.asset_name].is_initialized:
                return
        super()._update_tracking_callback(event)


class BipedalLegEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode=None, **kwargs):
        self._capture_amp_terminals = False
        self.training_metrics = None
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        if self.viewport_camera_controller is not None:
            camera = self.viewport_camera_controller
            camera.__del__()
            self.viewport_camera_controller = BipedalLegViewportCameraController(self, camera.cfg)
        self._amp_terminal_buffer = None
        self.amp_feature_spec = None
        amp = getattr(cfg.observations, "amp", None)
        if amp is not None:
            self._amp_frame_params = copy.deepcopy(amp.frame.params)
            asset_cfg = self._amp_frame_params["asset_cfg"]
            asset_cfg.resolve(self.scene)
            self._amp_history_length = amp.frame.history_length if amp.history_length is None else amp.history_length
            self._amp_frame_dim = 2 * len(asset_cfg.joint_names) + 9 + 3 * len(asset_cfg.body_names)
            self._amp_terminal_buffer = torch.zeros(
                self.num_envs, self._amp_history_length * self._amp_frame_dim, device=self.device
            )
            self.amp_feature_spec = {
                "joint_names": list(asset_cfg.joint_names),
                "key_body_names": list(asset_cfg.body_names),
                "history_length": self._amp_history_length,
                "joint_position_scale": self._amp_frame_params["joint_position_scale"],
                "joint_velocity_scale": self._amp_frame_params["joint_velocity_scale"],
                "base_linear_velocity_scale": self._amp_frame_params["base_linear_velocity_scale"],
                "base_angular_velocity_scale": self._amp_frame_params["base_angular_velocity_scale"],
                "frame_dt": self.step_dt,
            }

    def step(self, action):
        if self._amp_terminal_buffer is None:
            return super().step(action)
        self._amp_terminal_buffer.zero_()
        self.extras["amp_terminal_observations"] = self._amp_terminal_buffer
        # Keep the previous history even if a recorder computes interim observations.
        self._amp_previous_history = self.obs_buf["amp"]
        self._capture_amp_terminals = True
        try:
            return super().step(action)
        finally:
            self._capture_amp_terminals = False

    def close(self):
        camera = getattr(self, "viewport_camera_controller", None)
        if isinstance(camera, BipedalLegViewportCameraController):
            camera.close()
        super().close()

    def create_training_metrics(self):
        """Enable diagnostics only for training, at the pre-reset reward-computation boundary."""
        from .training_metrics import BipedalLegTrainingMetrics

        if self.training_metrics is None:
            self.training_metrics = BipedalLegTrainingMetrics(self)
            self._reward_compute_without_metrics = self.reward_manager.compute
            self.reward_manager.compute = self._compute_rewards_with_metrics
        return self.training_metrics

    def _compute_rewards_with_metrics(self, dt):
        rewards = self._reward_compute_without_metrics(dt)
        self.training_metrics.record_step()
        return rewards

    def _reset_idx(self, env_ids):
        # The base reset replaces extras["log"]. Keep coefficients from the reward
        # just computed, but do not carry old episode/reset statistics forward.
        tracking_log = {
            key: value
            for key, value in self.extras.get("log", {}).items()
            if key in ("Curriculum/linear_tracking_sigma", "Curriculum/com_linear_tracking_sigma")
        }
        if self._capture_amp_terminals:
            previous = self._amp_previous_history[env_ids].reshape(-1, self._amp_history_length, self._amp_frame_dim)
            current = amp_frame(self, **self._amp_frame_params)[env_ids]
            terminal = torch.cat((previous[:, 1:], current.unsqueeze(1)), dim=1)
            self._amp_terminal_buffer[env_ids] = terminal.flatten(1)
        # Base reset clears history only for these environments; the standard
        # step appends the reset frame once. Never advance global history here.
        if getattr(self, "training_metrics", None) is not None:
            self.training_metrics.record_episode_end(env_ids)
        super()._reset_idx(env_ids)
        if tracking_log:
            self.extras["log"].update(tracking_log)
        if getattr(self, "training_metrics", None) is not None:
            self.training_metrics.reset(env_ids)
