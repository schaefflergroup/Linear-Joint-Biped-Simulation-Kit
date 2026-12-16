"""Agib X1 wrist configs for the parallel-transmission showcase."""

import gymnasium as gym

from . import joint_pos_env_cfg, out_joint_pos_env_cfg

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.out_joint_pos_env_cfg:ParallelTransmissionAgibX1WristOutJointPosEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.out_joint_pos_env_cfg:"
        "ParallelTransmissionAgibX1WristOutJointPosEnvCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.out_joint_pos_env_cfg:ParallelTransmissionAgibX1WristOutJointPosEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.out_joint_pos_env_cfg:"
        "ParallelTransmissionAgibX1WristOutJointPosEnvCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-Camera-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.out_joint_pos_camera_env_cfg:"
        "ParallelTransmissionAgibX1WristOutJointPosCameraEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-Camera-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.out_joint_pos_camera_env_cfg:"
        "ParallelTransmissionAgibX1WristOutJointPosCameraEnvCfg_PLAY",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Actuator-Pos-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:ParallelTransmissionAgibX1WristShowcaseEnvCfg",
    },
)

gym.register(
    id="Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Actuator-Pos-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:ParallelTransmissionAgibX1WristShowcaseEnvCfg_PLAY",
    },
)
