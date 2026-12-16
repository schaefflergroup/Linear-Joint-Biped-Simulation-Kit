"""Franka configs for the parallel-transmission showcase."""

import gymnasium as gym

from . import ik_rel_env_cfg, joint_pos_env_cfg

##
# Joint Position Control
##

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:ParallelTransmissionLinearShowcaseEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Franka-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:ParallelTransmissionLinearShowcaseEnvCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Rotary-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:ParallelTransmissionRotaryShowcaseEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Rotary-Franka-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:ParallelTransmissionRotaryShowcaseEnvCfg_PLAY",
    },
)


##
# Inverse Kinematics - Relative Pose Control
##

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Franka-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ik_rel_env_cfg:ParallelTransmissionLinearShowcaseEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Franka-IK-Rel-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ik_rel_env_cfg:ParallelTransmissionLinearShowcaseEnvCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Rotary-Franka-IK-Rel-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ik_rel_env_cfg:ParallelTransmissionRotaryShowcaseEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Rotary-Franka-IK-Rel-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.ik_rel_env_cfg:ParallelTransmissionRotaryShowcaseEnvCfg_PLAY",
    },
)
