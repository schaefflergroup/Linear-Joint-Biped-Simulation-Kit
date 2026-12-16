# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Task-local velocity sampling with an explicit straight-running population."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class MixedVelocityCommand(UniformVelocityCommand):
    """Mix exact forward/straight commands with the usual uniform turning commands."""

    def __init__(self, cfg: MixedVelocityCommandCfg, env):
        # The base destructor may run even when configuration validation fails.
        self._debug_vis_handle = None
        if not 0.0 <= cfg.rel_straight_envs <= 1.0:
            raise ValueError("rel_straight_envs must be in [0, 1].")
        if cfg.heading_command:
            raise ValueError("MixedVelocityCommand requires yaw-rate commands, not heading_command.")
        super().__init__(cfg, env)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Preserve the original samples and RNG sequence when mixing has no effect.
        if self.cfg.rel_straight_envs == 0.0 or (
            not any(self.cfg.ranges.lin_vel_y) and not any(self.cfg.ranges.ang_vel_z)
        ):
            return
        if self.cfg.rel_straight_envs == 1.0:
            self.vel_command_b[env_ids, 1:] = 0.0
            return
        straight = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_straight_envs
        # Keep forward speed and the parent's standing selection unchanged.
        self.vel_command_b[env_ids, 1:] = torch.where(straight[:, None], 0.0, self.vel_command_b[env_ids, 1:])


@configclass
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = MixedVelocityCommand
    rel_straight_envs: float = 0.5
    """Probability of zero lateral/yaw command at each resample, before standing overrides."""
