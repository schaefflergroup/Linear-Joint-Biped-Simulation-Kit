# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the local AMP implementation."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl.rl_cfg import RslRlPpoAlgorithmCfg


@configclass
class RslRlAmpCfg:
    """Motion features and discriminator settings; all values are serializable.

    Frames contain joint positions/velocities, root-link linear/angular velocity,
    projected gravity and root-relative key-body positions. All vectors are in
    the root frame. Histories are oldest first, sampled at ``env.step_dt``.
    """

    motion_file: str = MISSING
    """JSON manifest, with motion paths relative to the manifest itself."""

    joint_names: list[str] = MISSING
    key_body_names: list[str] = []
    history_length: int = 10
    joint_position_scale: float = 9.0
    joint_velocity_scale: float = 0.05
    base_linear_velocity_scale: float = 7.0
    base_angular_velocity_scale: float = 1.0
    style_reward_weight: float = 2.0
    discriminator_hidden_dims: list[int] = [512, 256, 128]
    normalize_features: bool = True
    discriminator_learning_rate: float = 1.0e-4
    discriminator_epochs: int = 5
    discriminator_num_mini_batches: int = 2
    discriminator_update_interval: int = 4
    discriminator_grad_penalty: float = 10.0
    discriminator_weight_decay: float = 1.0e-4
    replay_buffer_size: int = 131072
    """Historical policy histories; zero disables replay. Allocated only during training."""


@configclass
class RslRlAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO with a learned motion-style reward."""

    class_name: str = "isaaclab_parallel_transmission.algorithms.rsl_rl.amp.amp_ppo:AMPPPO"
    amp_cfg: RslRlAmpCfg = RslRlAmpCfg()
