# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Output-angle control with physical-drive friction and 4-16 physics-step command delays."""

from isaaclab.utils import configclass

from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG,
)

from .rotary_env_cfg import (
    AmpObservationsCfg,
    SchaefflerBipedalLegFastFlatEnvCfg,
    SchaefflerBipedalLegFlatEnvCfg,
    configure_play,
)


@configclass
class SchaefflerBipedalLegDelayedFrictionFlatEnvCfg(SchaefflerBipedalLegFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_DELAYED_FRICTION_LOCOMOTION_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )


@configclass
class SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg(SchaefflerBipedalLegFastFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_FAST_DELAYED_FRICTION_LOCOMOTION_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )


@configclass
class SchaefflerBipedalLegDelayedFrictionAmpEnvCfg(SchaefflerBipedalLegDelayedFrictionFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegFastDelayedFrictionAmpEnvCfg(SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegDelayedFrictionFlatEnvCfg_PLAY(SchaefflerBipedalLegDelayedFrictionFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg_PLAY(SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegDelayedFrictionAmpEnvCfg_PLAY(SchaefflerBipedalLegDelayedFrictionAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastDelayedFrictionAmpEnvCfg_PLAY(SchaefflerBipedalLegFastDelayedFrictionAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)
