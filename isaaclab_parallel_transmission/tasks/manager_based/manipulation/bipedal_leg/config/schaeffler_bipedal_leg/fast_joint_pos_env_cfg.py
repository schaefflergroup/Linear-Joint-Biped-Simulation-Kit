# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Dynamics-only whole-body Schaeffler task: fast actuators, without display IK or transmission telemetry."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from isaaclab_parallel_transmission.robots import SCHAEFFLER_BIPEDAL_LEG_FAST_CFG

from ... import mdp
from ...bipedal_leg_env_cfg import ObservationsCfg as LegObservationsCfg
from .joint_pos_env_cfg import SchaefflerBipedalLegEnvCfg


@configclass
class FastObservationsCfg:
    policy = LegObservationsCfg.PolicyCfg()


@configclass
class FastEventsCfg:
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})


@configclass
class SchaefflerBipedalLegFastEnvCfg(SchaefflerBipedalLegEnvCfg):
    observations: FastObservationsCfg = FastObservationsCfg()
    events: FastEventsCfg = FastEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = SCHAEFFLER_BIPEDAL_LEG_FAST_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class SchaefflerBipedalLegFastEnvCfg_PLAY(SchaefflerBipedalLegFastEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
