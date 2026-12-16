# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Schaeffler right-leg configurations for the SE(3)-keyboard joint-command workflow."""

from isaaclab.utils import configclass

from isaaclab_parallel_transmission.robots import (
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG,
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES,
)

from ...bipedal_leg_env_cfg import BipedalLegEnvCfg


@configclass
class SchaefflerBipedalLegRightEnvCfg(BipedalLegEnvCfg):
    output_joint_names = SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_position.joint_names = list(self.output_joint_names)
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class SchaefflerBipedalLegRightEnvCfg_PLAY(SchaefflerBipedalLegRightEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
