# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Register the whole-body Schaeffler bipedal-leg showcase."""

import gymnasium as gym

gym.register(
    id="Isaac-Bipedal-Leg-Schaeffler-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:SchaefflerBipedalLegEnvCfg"},
)

gym.register(
    id="Isaac-Bipedal-Leg-Schaeffler-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:SchaefflerBipedalLegEnvCfg_PLAY"},
)

gym.register(
    id="Isaac-Bipedal-Leg-Schaeffler-Fast-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.fast_joint_pos_env_cfg:SchaefflerBipedalLegFastEnvCfg"},
)

gym.register(
    id="Isaac-Bipedal-Leg-Schaeffler-Fast-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.fast_joint_pos_env_cfg:SchaefflerBipedalLegFastEnvCfg_PLAY"},
)
