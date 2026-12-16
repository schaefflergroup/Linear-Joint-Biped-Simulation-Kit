# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Generated-terrain counterparts of the four Schaeffler control profiles.

Terrain proportions/ranges follow SFL01 in engineai_amp (see ../LICENSE.engineai).
The scanner serves ground-relative rewards/termination; actor, critic, and AMP
feature layouts are unchanged. Start on level zero before advancing the curriculum.
"""

import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from .. import mdp
from . import linear_delayed_friction_env_cfg, linear_env_cfg, rotary_delayed_friction_env_cfg, rotary_env_cfg

SCHAEFFLER_ROUGH_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    color_scheme="height",
    sub_terrains={
        "flat": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.4, slope_range=(0.0, 0.0), platform_width=8.0),
        "slope_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, math.tan(math.radians(5.0))), platform_width=2.0
        ),
        "slope_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, math.tan(math.radians(5.0))), platform_width=2.0
        ),
        "obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.2,
            obstacle_width_range=(1.0, 2.0),
            obstacle_height_range=(0.01, 0.1),
            num_obstacles=15,
            platform_width=3.0,
        ),
        "rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2, noise_range=(-0.015, 0.015), noise_step=0.005, downsampled_scale=0.15
        ),
    },
)


@configclass
class TerrainCurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


def configure_rough_terrain(cfg: rotary_env_cfg.SchaefflerBipedalLegFlatEnvCfg, play: bool = False) -> None:
    """Add terrain to an already initialized control profile without replacing its robot."""
    cfg.scene.terrain = cfg.scene.terrain.replace(
        terrain_type="generator", terrain_generator=SCHAEFFLER_ROUGH_TERRAINS_CFG.copy(), max_init_terrain_level=0
    )
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        mesh_prim_paths=["/World/ground"],
        update_period=cfg.sim.dt * cfg.decimation,
        debug_vis=False,
    )
    cfg.curriculum = TerrainCurriculumCfg()
    cfg.rewards.base_height.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
    cfg.rewards.feet_regulation.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
    cfg.terminations.low_height.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
    cfg.terminations.terrain_bounds = DoneTerm(
        func=mdp.terrain_out_of_bounds, time_out=True, params={"distance_buffer": 3.0}
    )
    if play:
        cfg.scene.terrain.terrain_generator.num_rows = 4
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.max_init_terrain_level = None
        cfg.curriculum.terrain_levels = None


@configclass
class SchaefflerBipedalLegRoughEnvCfg(rotary_env_cfg.SchaefflerBipedalLegFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegRoughEnvCfg_PLAY(rotary_env_cfg.SchaefflerBipedalLegFlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegRoughAmpEnvCfg(rotary_env_cfg.SchaefflerBipedalLegAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegRoughAmpEnvCfg_PLAY(rotary_env_cfg.SchaefflerBipedalLegAmpEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastRoughEnvCfg(rotary_env_cfg.SchaefflerBipedalLegFastFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastRoughEnvCfg_PLAY(rotary_env_cfg.SchaefflerBipedalLegFastFlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastRoughAmpEnvCfg(rotary_env_cfg.SchaefflerBipedalLegFastAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastRoughAmpEnvCfg_PLAY(rotary_env_cfg.SchaefflerBipedalLegFastAmpEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegLinearRoughEnvCfg(linear_env_cfg.SchaefflerBipedalLegLinearFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegLinearRoughEnvCfg_PLAY(linear_env_cfg.SchaefflerBipedalLegLinearFlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegLinearRoughAmpEnvCfg(linear_env_cfg.SchaefflerBipedalLegLinearAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegLinearRoughAmpEnvCfg_PLAY(linear_env_cfg.SchaefflerBipedalLegLinearAmpEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastLinearRoughEnvCfg(linear_env_cfg.SchaefflerBipedalLegFastLinearFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastLinearRoughEnvCfg_PLAY(linear_env_cfg.SchaefflerBipedalLegFastLinearFlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastLinearRoughAmpEnvCfg(linear_env_cfg.SchaefflerBipedalLegFastLinearAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastLinearRoughAmpEnvCfg_PLAY(linear_env_cfg.SchaefflerBipedalLegFastLinearAmpEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegDelayedFrictionRoughEnvCfg(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegDelayedFrictionFlatEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegDelayedFrictionRoughEnvCfg_PLAY(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegDelayedFrictionFlatEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegDelayedFrictionRoughAmpEnvCfg(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegDelayedFrictionAmpEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegDelayedFrictionRoughAmpEnvCfg_PLAY(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegDelayedFrictionAmpEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastDelayedFrictionRoughEnvCfg(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastDelayedFrictionRoughEnvCfg_PLAY(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastDelayedFrictionRoughAmpEnvCfg(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegFastDelayedFrictionAmpEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastDelayedFrictionRoughAmpEnvCfg_PLAY(
    rotary_delayed_friction_env_cfg.SchaefflerBipedalLegFastDelayedFrictionAmpEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionRoughEnvCfg(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionRoughEnvCfg_PLAY(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionRoughAmpEnvCfg(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegLinearDelayedFrictionAmpEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionRoughAmpEnvCfg_PLAY(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegLinearDelayedFrictionAmpEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionRoughEnvCfg(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionRoughEnvCfg_PLAY(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionRoughAmpEnvCfg(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegFastLinearDelayedFrictionAmpEnvCfg
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self)


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionRoughAmpEnvCfg_PLAY(
    linear_delayed_friction_env_cfg.SchaefflerBipedalLegFastLinearDelayedFrictionAmpEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        configure_rough_terrain(self, play=True)
