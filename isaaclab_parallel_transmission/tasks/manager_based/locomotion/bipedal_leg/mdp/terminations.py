# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Ground-relative termination checks for flat and generated Schaeffler terrain."""

import torch

from isaaclab.managers import SceneEntityCfg

from .rewards import _ground_height


def root_height_below_minimum(
    env,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Terminate below a clearance above local ground, not an absolute world Z."""
    height = env.scene[asset_cfg.name].data.root_pos_w[:, 2] - _ground_height(env, sensor_cfg)
    return height < minimum_height
