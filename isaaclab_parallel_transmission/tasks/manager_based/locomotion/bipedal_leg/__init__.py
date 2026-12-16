# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Four Schaeffler control/dynamics families, each with full/fast PPO, AMP, and playback configurations."""

import gymnasium as gym

# Drive-encoder feedback validation (rotary commands, branch-bounded ankles).

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegDriveFeedbackFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegDriveFeedbackFlatEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegFastDriveFeedbackFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegFastDriveFeedbackFlatEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegDriveFeedbackAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegDriveFeedbackAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegFastDriveFeedbackAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.drive_feedback_env_cfg:SchaefflerBipedalLegFastDriveFeedbackAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastAMPRunnerCfg",
    },
    disable_env_checker=True,
)


# Rotary control (output-joint angles).

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegFastFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegFastFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegFastAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rotary_env_cfg:SchaefflerBipedalLegFastAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastAMPRunnerCfg",
    },
    disable_env_checker=True,
)


# Linear-position control.

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegLinearFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegLinearFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegFastLinearFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegFastLinearFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegLinearAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegLinearAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegFastLinearAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.linear_env_cfg:SchaefflerBipedalLegFastLinearAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearAMPRunnerCfg",
    },
    disable_env_checker=True,
)


# Rotary control with command delay and physical-drive friction.

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegDelayedFrictionFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegDelayedFrictionPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegDelayedFrictionFlatEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegDelayedFrictionPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastDelayedFrictionPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegFastDelayedFrictionFlatEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastDelayedFrictionPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegDelayedFrictionAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegDelayedFrictionAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegDelayedFrictionAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegDelayedFrictionAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegFastDelayedFrictionAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastDelayedFrictionAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rotary_delayed_friction_env_cfg:SchaefflerBipedalLegFastDelayedFrictionAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastDelayedFrictionAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)


# Linear-position control with command delay and physical-drive friction.

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearDelayedFrictionPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionFlatEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearDelayedFrictionPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionFlatEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearDelayedFrictionAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearDelayedFrictionAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.linear_delayed_friction_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)


# Generated-terrain variants. Flat task IDs remain unchanged.

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegRoughAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegRoughAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastRoughAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastRoughAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearRoughEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearRoughPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearRoughAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearRoughAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearRoughAmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearRoughAmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearRoughAMPRunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegDelayedFrictionRoughEnvCfg"),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegDelayedFrictionRoughEnvCfg_PLAY"),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughEnvCfg"),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegDelayedFrictionRoughAmpEnvCfg"),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegDelayedFrictionRoughAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Delayed-Friction-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_ppo_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughPPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegLinearDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-Fast-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughAmpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-Linear-Delayed-Friction-AMP-Fast-Play-v0",
    entry_point=f"{__name__}.bipedal_leg_env:BipedalLegEnv",
    kwargs={
        "replay_entry_point": f"{__name__}.replay:replay_motion",
        "env_cfg_entry_point": (
            f"{__name__}.config.rough_env_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughAmpEnvCfg_PLAY"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.agents.rsl_rl_amp_cfg:SchaefflerBipedalLegFastLinearDelayedFrictionRoughAMPRunnerCfg"
        ),
    },
    disable_env_checker=True,
)
