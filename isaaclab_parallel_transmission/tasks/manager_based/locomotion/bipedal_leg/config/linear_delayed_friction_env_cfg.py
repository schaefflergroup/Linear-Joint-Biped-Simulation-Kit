# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Linear-position control with physical-drive friction and 4-16 physics-step command delays."""

from isaaclab.utils import configclass

from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG,
)

from .linear_env_cfg import SchaefflerBipedalLegFastLinearFlatEnvCfg, SchaefflerBipedalLegLinearFlatEnvCfg
from .rotary_env_cfg import AmpObservationsCfg, configure_play


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg(SchaefflerBipedalLegLinearFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg(SchaefflerBipedalLegFastLinearFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_DELAYED_FRICTION_LOCOMOTION_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionAmpEnvCfg(SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionAmpEnvCfg(SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg_PLAY(SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg_PLAY(
    SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionAmpEnvCfg_PLAY(SchaefflerBipedalLegLinearDelayedFrictionAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionAmpEnvCfg_PLAY(
    SchaefflerBipedalLegFastLinearDelayedFrictionAmpEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)
