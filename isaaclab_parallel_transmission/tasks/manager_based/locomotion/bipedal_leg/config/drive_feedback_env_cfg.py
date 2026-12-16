# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in flat-ground validation using drive encoders for transmission feedback.

Commands, actor dimensions/history/noise and privileged critic/AMP/rewards retain
their rotary-profile conventions. Only these profiles narrow ankle operating
limits to a regular branch. Encoder samples are ideal until calibration/noise
is supplied to the actuator's explicit measured-feedback interface.
"""

from isaaclab.utils import configclass

from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG,
)

from ..constants import TRANSMISSION_NAMES
from ..mdp.observations import drive_feedback_joint_pos_rel, drive_feedback_joint_vel_rel
from .rotary_env_cfg import (
    SchaefflerBipedalLegAmpEnvCfg,
    SchaefflerBipedalLegFastAmpEnvCfg,
    SchaefflerBipedalLegFastFlatEnvCfg,
    SchaefflerBipedalLegFlatEnvCfg,
    configure_play,
)


def _configure_drive_feedback(cfg, robot_cfg):
    cfg.scene.robot = robot_cfg.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.observations.policy.joint_pos.func = drive_feedback_joint_pos_rel
    cfg.observations.policy.joint_vel.func = drive_feedback_joint_vel_rel
    cfg.observations.policy.joint_pos.params["transmission_names"] = TRANSMISSION_NAMES
    cfg.observations.policy.joint_vel.params["transmission_names"] = TRANSMISSION_NAMES


@configclass
class SchaefflerBipedalLegDriveFeedbackFlatEnvCfg(SchaefflerBipedalLegFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_drive_feedback(self, SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG)


@configclass
class SchaefflerBipedalLegFastDriveFeedbackFlatEnvCfg(SchaefflerBipedalLegFastFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_drive_feedback(self, SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG)


@configclass
class SchaefflerBipedalLegDriveFeedbackAmpEnvCfg(SchaefflerBipedalLegAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_drive_feedback(self, SCHAEFFLER_BIPEDAL_LEG_DRIVE_FEEDBACK_LOCOMOTION_CFG)


@configclass
class SchaefflerBipedalLegFastDriveFeedbackAmpEnvCfg(SchaefflerBipedalLegFastAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_drive_feedback(self, SCHAEFFLER_BIPEDAL_LEG_FAST_DRIVE_FEEDBACK_LOCOMOTION_CFG)


@configclass
class SchaefflerBipedalLegDriveFeedbackFlatEnvCfg_PLAY(SchaefflerBipedalLegDriveFeedbackFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastDriveFeedbackFlatEnvCfg_PLAY(SchaefflerBipedalLegFastDriveFeedbackFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegDriveFeedbackAmpEnvCfg_PLAY(SchaefflerBipedalLegDriveFeedbackAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastDriveFeedbackAmpEnvCfg_PLAY(SchaefflerBipedalLegFastDriveFeedbackAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)
