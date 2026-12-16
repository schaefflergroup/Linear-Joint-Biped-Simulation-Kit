# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Register the Schaeffler right-leg showcase; calibration completeness is checked before spawning."""

import gymnasium as gym

gym.register(
    id="Isaac-Bipedal-Leg-Schaeffler-Right-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:SchaefflerBipedalLegRightEnvCfg"},
)

gym.register(
    id="Isaac-Bipedal-Leg-Schaeffler-Right-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:SchaefflerBipedalLegRightEnvCfg_PLAY"},
)
