# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Direct linear-actuator commands with unchanged output-joint observations and AMP data."""

from isaaclab.utils import configclass

from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG,
    SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG,
)

from ..constants import TRANSMISSION_NAMES
from ..mdp.actions import SchaefflerLinearPositionActionCfg
from .rotary_env_cfg import AmpObservationsCfg, SchaefflerBipedalLegFlatEnvCfg, configure_play


@configclass
class LinearActionsCfg:
    actuator_pos = SchaefflerLinearPositionActionCfg(
        asset_name="robot",
        joint_names=SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
        preserve_order=True,
        # Ordinary hips: radians. All transmission slots: metres (10 mm/unit).
        scale={
            ".*_hip_(roll|yaw)_revol_jnt": 0.2,
            ".*_(hip_pitch|knee_pitch|ankle_pitch|ankle_roll)_revol_jnt": 0.01,
        },
        use_default_offset=True,
        linear_actuator_names=TRANSMISSION_NAMES,
        transmission_names=TRANSMISSION_NAMES,
    )


@configclass
class SchaefflerBipedalLegLinearFlatEnvCfg(SchaefflerBipedalLegFlatEnvCfg):
    actions: LinearActionsCfg = LinearActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_LINEAR_LOCOMOTION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        if self.events.joint_zero is not None:
            self.events.joint_zero.params["action_name"] = "actuator_pos"


@configclass
class SchaefflerBipedalLegFastLinearFlatEnvCfg(SchaefflerBipedalLegLinearFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actuator_pos.transmission_names = ()
        self.events.reset_displays = None


@configclass
class SchaefflerBipedalLegLinearAmpEnvCfg(SchaefflerBipedalLegLinearFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegFastLinearAmpEnvCfg(SchaefflerBipedalLegFastLinearFlatEnvCfg):
    observations: AmpObservationsCfg = AmpObservationsCfg()


@configclass
class SchaefflerBipedalLegLinearFlatEnvCfg_PLAY(SchaefflerBipedalLegLinearFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastLinearFlatEnvCfg_PLAY(SchaefflerBipedalLegFastLinearFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegLinearAmpEnvCfg_PLAY(SchaefflerBipedalLegLinearAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)


@configclass
class SchaefflerBipedalLegFastLinearAmpEnvCfg_PLAY(SchaefflerBipedalLegFastLinearAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_play(self)
