# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_parallel_transmission.algorithms.rsl_rl.amp.amp_cfg import RslRlAmpAlgorithmCfg, RslRlAmpCfg
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES

from ..constants import (
    AMP_BASE_ANGULAR_VELOCITY_SCALE,
    AMP_BASE_LINEAR_VELOCITY_SCALE,
    AMP_HISTORY_LENGTH,
    AMP_JOINT_POSITION_SCALE,
    AMP_JOINT_VELOCITY_SCALE,
    DEFAULT_MOTION_FILE,
    FOOT_BODY_NAMES,
)
from .rsl_rl_ppo_cfg import SchaefflerBipedalLegPPORunnerCfg


@configclass
class SchaefflerBipedalLegAMPRunnerCfg(SchaefflerBipedalLegPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_amp"
    algorithm = RslRlAmpAlgorithmCfg(
        **{
            key: value
            for key, value in SchaefflerBipedalLegPPORunnerCfg().algorithm.to_dict().items()
            if key != "class_name"
        },
        amp_cfg=RslRlAmpCfg(
            motion_file=DEFAULT_MOTION_FILE,
            joint_names=SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
            key_body_names=FOOT_BODY_NAMES,
            history_length=AMP_HISTORY_LENGTH,
            joint_position_scale=AMP_JOINT_POSITION_SCALE,
            joint_velocity_scale=AMP_JOINT_VELOCITY_SCALE,
            base_linear_velocity_scale=AMP_BASE_LINEAR_VELOCITY_SCALE,
            base_angular_velocity_scale=AMP_BASE_ANGULAR_VELOCITY_SCALE,
        ),
    )


@configclass
class SchaefflerBipedalLegFastAMPRunnerCfg(SchaefflerBipedalLegAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_amp"


@configclass
class SchaefflerBipedalLegLinearAMPRunnerCfg(SchaefflerBipedalLegAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_amp"


@configclass
class SchaefflerBipedalLegFastLinearAMPRunnerCfg(SchaefflerBipedalLegLinearAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_amp"


@configclass
class SchaefflerBipedalLegDelayedFrictionAMPRunnerCfg(SchaefflerBipedalLegAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_delayed_friction_amp"


@configclass
class SchaefflerBipedalLegFastDelayedFrictionAMPRunnerCfg(SchaefflerBipedalLegFastAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_delayed_friction_amp"


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionAMPRunnerCfg(SchaefflerBipedalLegLinearAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_delayed_friction_amp"


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionAMPRunnerCfg(SchaefflerBipedalLegFastLinearAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_delayed_friction_amp"


@configclass
class SchaefflerBipedalLegRoughAMPRunnerCfg(SchaefflerBipedalLegAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_rough_amp"


@configclass
class SchaefflerBipedalLegFastRoughAMPRunnerCfg(SchaefflerBipedalLegFastAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_rough_amp"


@configclass
class SchaefflerBipedalLegLinearRoughAMPRunnerCfg(SchaefflerBipedalLegLinearAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_rough_amp"


@configclass
class SchaefflerBipedalLegFastLinearRoughAMPRunnerCfg(SchaefflerBipedalLegFastLinearAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_rough_amp"


@configclass
class SchaefflerBipedalLegDelayedFrictionRoughAMPRunnerCfg(SchaefflerBipedalLegDelayedFrictionAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_delayed_friction_rough_amp"


@configclass
class SchaefflerBipedalLegFastDelayedFrictionRoughAMPRunnerCfg(SchaefflerBipedalLegFastDelayedFrictionAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_delayed_friction_rough_amp"


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionRoughAMPRunnerCfg(SchaefflerBipedalLegLinearDelayedFrictionAMPRunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_delayed_friction_rough_amp"


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionRoughAMPRunnerCfg(
    SchaefflerBipedalLegFastLinearDelayedFrictionAMPRunnerCfg
):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_delayed_friction_rough_amp"
