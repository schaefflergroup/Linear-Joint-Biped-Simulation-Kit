# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class SchaefflerBipedalLegPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 5000
    save_interval = 100
    experiment_name = "schaeffler_bipedal_leg_ppo"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class SchaefflerBipedalLegFastPPORunnerCfg(SchaefflerBipedalLegPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_ppo"


@configclass
class SchaefflerBipedalLegLinearPPORunnerCfg(SchaefflerBipedalLegPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_ppo"


@configclass
class SchaefflerBipedalLegFastLinearPPORunnerCfg(SchaefflerBipedalLegLinearPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_ppo"


@configclass
class SchaefflerBipedalLegDelayedFrictionPPORunnerCfg(SchaefflerBipedalLegPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_delayed_friction_ppo"


@configclass
class SchaefflerBipedalLegFastDelayedFrictionPPORunnerCfg(SchaefflerBipedalLegFastPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_delayed_friction_ppo"


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionPPORunnerCfg(SchaefflerBipedalLegLinearPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_delayed_friction_ppo"


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionPPORunnerCfg(SchaefflerBipedalLegFastLinearPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_delayed_friction_ppo"


@configclass
class SchaefflerBipedalLegRoughPPORunnerCfg(SchaefflerBipedalLegPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_rough_ppo"


@configclass
class SchaefflerBipedalLegFastRoughPPORunnerCfg(SchaefflerBipedalLegFastPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_rough_ppo"


@configclass
class SchaefflerBipedalLegLinearRoughPPORunnerCfg(SchaefflerBipedalLegLinearPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_rough_ppo"


@configclass
class SchaefflerBipedalLegFastLinearRoughPPORunnerCfg(SchaefflerBipedalLegFastLinearPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_rough_ppo"


@configclass
class SchaefflerBipedalLegDelayedFrictionRoughPPORunnerCfg(SchaefflerBipedalLegDelayedFrictionPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_delayed_friction_rough_ppo"


@configclass
class SchaefflerBipedalLegFastDelayedFrictionRoughPPORunnerCfg(SchaefflerBipedalLegFastDelayedFrictionPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_fast_delayed_friction_rough_ppo"


@configclass
class SchaefflerBipedalLegLinearDelayedFrictionRoughPPORunnerCfg(SchaefflerBipedalLegLinearDelayedFrictionPPORunnerCfg):
    experiment_name = "schaeffler_bipedal_leg_linear_delayed_friction_rough_ppo"


@configclass
class SchaefflerBipedalLegFastLinearDelayedFrictionRoughPPORunnerCfg(
    SchaefflerBipedalLegFastLinearDelayedFrictionPPORunnerCfg
):
    experiment_name = "schaeffler_bipedal_leg_linear_fast_delayed_friction_rough_ppo"
