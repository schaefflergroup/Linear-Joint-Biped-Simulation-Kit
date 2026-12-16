# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch Isaac Sim Simulator first."""

import math
from types import SimpleNamespace

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import pytest
import torch

from isaaclab.envs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
)

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuatorCfg,
)
from isaaclab_parallel_transmission.tasks.common.mdp.events import (
    sync_parallel_transmission_display_joints,
)
from isaaclab_parallel_transmission.tasks.common.mdp.observations import (
    display_joint_position,
    display_joint_velocity,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission import (
    parallel_transmission_env_cfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.config.franka import (
    ik_rel_env_cfg,
    joint_pos_env_cfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.mdp.actions import (
    ParallelTransmissionActuatorPositionAction,
    ParallelTransmissionActuatorPositionActionCfg,
    ParallelTransmissionSe3WristOutputJointPositionAction,
    ParallelTransmissionSe3WristOutputJointPositionActionCfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.parallel_transmission.ui import (
    ParallelTransmissionShowcaseWindow,
)


def test_parallel_transmission_showcase_gym_ids_are_registered():
    expected_cfgs = {
        "Isaac-Parallel-Transmission-Linear-Franka-v0": (
            ".config.franka.joint_pos_env_cfg:",
            "ParallelTransmissionLinearShowcaseEnvCfg",
        ),
        "Isaac-Parallel-Transmission-Linear-Franka-Play-v0": (
            ".config.franka.joint_pos_env_cfg:",
            "ParallelTransmissionLinearShowcaseEnvCfg_PLAY",
        ),
        "Isaac-Parallel-Transmission-Rotary-Franka-v0": (
            ".config.franka.joint_pos_env_cfg:",
            "ParallelTransmissionRotaryShowcaseEnvCfg",
        ),
        "Isaac-Parallel-Transmission-Rotary-Franka-Play-v0": (
            ".config.franka.joint_pos_env_cfg:",
            "ParallelTransmissionRotaryShowcaseEnvCfg_PLAY",
        ),
        "Isaac-Parallel-Transmission-Linear-Franka-IK-Rel-v0": (
            ".config.franka.ik_rel_env_cfg:",
            "ParallelTransmissionLinearShowcaseEnvCfg",
        ),
        "Isaac-Parallel-Transmission-Linear-Franka-IK-Rel-Play-v0": (
            ".config.franka.ik_rel_env_cfg:",
            "ParallelTransmissionLinearShowcaseEnvCfg_PLAY",
        ),
        "Isaac-Parallel-Transmission-Rotary-Franka-IK-Rel-v0": (
            ".config.franka.ik_rel_env_cfg:",
            "ParallelTransmissionRotaryShowcaseEnvCfg",
        ),
        "Isaac-Parallel-Transmission-Rotary-Franka-IK-Rel-Play-v0": (
            ".config.franka.ik_rel_env_cfg:",
            "ParallelTransmissionRotaryShowcaseEnvCfg_PLAY",
        ),
    }

    for task_name, (cfg_module, cfg_name) in expected_cfgs.items():
        spec = gym.spec(task_name)
        assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
        assert cfg_module in spec.kwargs["env_cfg_entry_point"]
        assert cfg_name in spec.kwargs["env_cfg_entry_point"]


def test_franka_showcase_cfg_inherits_shared_task_base():
    franka_cfg = joint_pos_env_cfg.ParallelTransmissionFrankaShowcaseEnvCfg
    assert issubclass(franka_cfg, parallel_transmission_env_cfg.ParallelTransmissionShowcaseEnvCfg)
    assert issubclass(joint_pos_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg, franka_cfg)
    assert issubclass(joint_pos_env_cfg.ParallelTransmissionRotaryShowcaseEnvCfg, franka_cfg)


def test_franka_ik_rel_cfgs_use_joint_position_parallel_actuator():
    assert issubclass(
        ik_rel_env_cfg.ParallelTransmissionFrankaShowcaseEnvCfg,
        joint_pos_env_cfg.ParallelTransmissionFrankaShowcaseEnvCfg,
    )
    assert issubclass(
        ik_rel_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg, ik_rel_env_cfg.ParallelTransmissionFrankaShowcaseEnvCfg
    )
    assert issubclass(
        ik_rel_env_cfg.ParallelTransmissionRotaryShowcaseEnvCfg, ik_rel_env_cfg.ParallelTransmissionFrankaShowcaseEnvCfg
    )

    cfg = ik_rel_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg()
    actuator_cfg = cfg.scene.robot.actuators["parallel_transmission"]

    assert isinstance(cfg.actions.arm_action, DifferentialInverseKinematicsActionCfg)
    assert cfg.actions.arm_action.joint_names == ["panda_joint.*"]
    assert cfg.actions.arm_action.body_name == "panda_hand"
    assert cfg.actions.arm_action.controller.command_type == "pose"
    assert cfg.actions.arm_action.controller.use_relative_mode
    assert cfg.actions.arm_action.controller.ik_method == "dls"
    assert cfg.actions.actuator_position is None
    assert isinstance(cfg.actions.gripper_action, BinaryJointPositionActionCfg)
    assert _active_action_names(cfg.actions) == ["arm_action", "gripper_action"]
    assert actuator_cfg.command_mode == "joint_position"
    assert actuator_cfg.stiffness == 0.0
    assert actuator_cfg.damping == 0.0
    assert actuator_cfg.linear_stiffness == [800.0, 800.0]
    assert actuator_cfg.linear_damping == [30.0, 30.0]
    assert actuator_cfg.output_joint_stiffness is None
    assert actuator_cfg.output_joint_damping is None
    assert "keyboard" in cfg.teleop_devices.devices
    assert "handtracking" in cfg.teleop_devices.devices
    assert cfg.teleop_devices.devices["keyboard"].gripper_term
    assert len(cfg.teleop_devices.devices["handtracking"].retargeters) == 2
    assert cfg.scene.clone_in_fabric is False

    rotary_cfg = ik_rel_env_cfg.ParallelTransmissionRotaryShowcaseEnvCfg()
    rotary_actuator_cfg = rotary_cfg.scene.robot.actuators["parallel_transmission"]
    assert rotary_actuator_cfg.command_mode == "joint_position"
    assert rotary_actuator_cfg.stiffness == 0.0
    assert rotary_actuator_cfg.damping == 0.0
    assert rotary_actuator_cfg.motor_stiffness == [45.0, 45.0]
    assert rotary_actuator_cfg.motor_damping == [2.0, 2.0]
    assert rotary_actuator_cfg.output_joint_stiffness is None
    assert rotary_actuator_cfg.output_joint_damping is None
    assert rotary_cfg.actions.actuator_position is None


def test_franka_ik_rel_cfg_does_not_keep_joint_position_actuator_action():
    joint_pos_cfg = joint_pos_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg()
    ik_cfg = ik_rel_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg()

    assert _active_action_names(joint_pos_cfg.actions) == ["arm_action", "actuator_position", "gripper_action"]
    assert _active_action_names(ik_cfg.actions) == ["arm_action", "gripper_action"]
    assert ik_cfg.actions.actuator_position is None
    assert isinstance(ik_cfg.actions.arm_action, DifferentialInverseKinematicsActionCfg)
    assert isinstance(ik_cfg.actions.gripper_action, BinaryJointPositionActionCfg)


@pytest.mark.parametrize("command_mode", ["linear_position", "motor_position"])
def test_parallel_transmission_actuator_position_action_accepts_direct_position_modes(command_mode: str):
    cfg = ParallelTransmissionActuatorPositionActionCfg(asset_name="robot", actuator_name="parallel_transmission")
    action = ParallelTransmissionActuatorPositionAction(cfg, _FakeParallelTransmissionEnv(command_mode))

    assert action.actuator.cfg.command_mode == command_mode


@pytest.mark.parametrize("command_mode", ["joint_position", "stretch_diff", "joint_effort", None])
def test_parallel_transmission_actuator_position_action_rejects_non_direct_position_modes(command_mode: str | None):
    cfg = ParallelTransmissionActuatorPositionActionCfg(asset_name="robot", actuator_name="parallel_transmission")

    with pytest.raises(ValueError, match="direct actuator-space position command mode"):
        ParallelTransmissionActuatorPositionAction(cfg, _FakeParallelTransmissionEnv(command_mode))


def test_parallel_transmission_actuator_position_action_manual_release_restores_latest_action():
    cfg = ParallelTransmissionActuatorPositionActionCfg(
        asset_name="robot",
        actuator_name="parallel_transmission",
        scale=[2.0, 0.5],
        offset=[0.1, -0.2],
        command_clip=[[-1.0, 1.0], [-0.25, 0.25]],
        use_current_position_on_reset=False,
        input_action_dim=3,
        input_action_indices=(0, 2),
    )
    action = ParallelTransmissionActuatorPositionAction(
        cfg, _FakeParallelTransmissionEnv("linear_position", num_envs=3)
    )
    raw_actions = torch.tensor([[0.2, 9.0, 0.2], [0.4, 9.0, -1.0], [2.0, 9.0, 2.0]])

    action.process_actions(raw_actions)

    latest_action_command = torch.tensor([[0.5, -0.1], [0.9, -0.25], [1.0, 0.25]])
    torch.testing.assert_close(action.processed_actions, latest_action_command)

    action.set_manual_command([2.0, -2.0], env_ids=(0, 2))

    manual_command = latest_action_command.clone()
    manual_command[[0, 2]] = torch.tensor([1.0, -0.25])
    torch.testing.assert_close(action.processed_actions, manual_command)
    assert action.manual_command_enabled.tolist() == [True, False, True]

    action.clear_manual_command(env_ids=0)

    partial_release = manual_command.clone()
    partial_release[0] = latest_action_command[0]
    torch.testing.assert_close(action.processed_actions, partial_release)
    assert action.manual_command_enabled.tolist() == [False, False, True]

    action.clear_manual_command()

    torch.testing.assert_close(action.processed_actions, latest_action_command)
    assert action.manual_command_enabled.tolist() == [False, False, False]


def test_parallel_transmission_actuator_position_action_manual_command_validation():
    disabled_cfg = ParallelTransmissionActuatorPositionActionCfg(
        asset_name="robot",
        actuator_name="parallel_transmission",
        manual_control=False,
    )
    disabled_action = ParallelTransmissionActuatorPositionAction(
        disabled_cfg, _FakeParallelTransmissionEnv("linear_position")
    )
    with pytest.raises(RuntimeError, match="Manual actuator-space commands are disabled"):
        disabled_action.set_manual_command([0.0, 0.0])

    cfg = ParallelTransmissionActuatorPositionActionCfg(asset_name="robot", actuator_name="parallel_transmission")
    action = ParallelTransmissionActuatorPositionAction(cfg, _FakeParallelTransmissionEnv("linear_position"))
    with pytest.raises(ValueError, match="width 2"):
        action.set_manual_command([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="does not match target"):
        action.set_manual_command(torch.zeros(2, 2), env_ids=[0])


def test_parallel_transmission_actuator_position_action_reset_uses_current_actuator_position():
    joint_pos = torch.tensor([[0.2, 0.3], [0.4, 0.5]])
    env = _FakeParallelTransmissionEnv("linear_position", joint_pos=joint_pos)
    cfg = ParallelTransmissionActuatorPositionActionCfg(
        asset_name="robot",
        actuator_name="parallel_transmission",
        offset=None,
    )

    action = ParallelTransmissionActuatorPositionAction(cfg, env)

    torch.testing.assert_close(action.processed_actions, joint_pos)
    torch.testing.assert_close(action.manual_commands, joint_pos)
    assert action.manual_command_enabled.tolist() == [False, False]

    updated_joint_pos = torch.tensor([[1.0, 1.1], [1.2, 1.3]])
    env.scene["robot"].data.joint_pos[:] = updated_joint_pos
    action.reset(env_ids=(1,))

    torch.testing.assert_close(action.processed_actions[0], joint_pos[0])
    torch.testing.assert_close(action.processed_actions[1], updated_joint_pos[1])


@pytest.mark.parametrize("command_mode", ["linear_position", "joint_position", "stretch_diff", None])
def test_parallel_transmission_se3_wrist_action_rejects_non_output_joint_position_modes(command_mode: str | None):
    cfg = ParallelTransmissionSe3WristOutputJointPositionActionCfg(
        asset_name="robot",
        actuator_name="parallel_transmission",
    )

    with pytest.raises(ValueError, match="output_joint_position"):
        ParallelTransmissionSe3WristOutputJointPositionAction(cfg, _FakeParallelTransmissionEnv(command_mode))


def test_parallel_transmission_se3_wrist_action_maps_pitch_roll_channels_to_output_joints():
    joint_pos = torch.tensor([[0.1, -0.2], [0.0, 0.2]])
    env = _FakeParallelTransmissionEnv("output_joint_position", joint_pos=joint_pos)
    cfg = ParallelTransmissionSe3WristOutputJointPositionActionCfg(
        asset_name="robot",
        actuator_name="parallel_transmission",
        scale=[2.0, 0.5],
        command_clip=[[-1.0, 1.0], [-0.25, 0.25]],
        input_action_dim=7,
        input_action_indices=(4, 3),
    )
    action = ParallelTransmissionSe3WristOutputJointPositionAction(cfg, env)
    raw_actions = torch.tensor(
        [
            [9.0, 9.0, 9.0, 0.4, 0.3, 9.0, -1.0],
            [9.0, 9.0, 9.0, -1.0, 2.0, 9.0, 1.0],
        ]
    )

    action.process_actions(raw_actions)
    action.apply_actions()

    expected_targets = torch.tensor([[0.7, 0.0], [1.0, -0.25]])
    torch.testing.assert_close(action.raw_actions, raw_actions)
    torch.testing.assert_close(action.processed_actions, expected_targets)
    assert env.scene["robot"].position_target_calls[-1]["joint_ids"] == [0, 1]
    torch.testing.assert_close(env.scene["robot"].position_target_calls[-1]["target"], expected_targets)


def test_parallel_transmission_se3_wrist_action_resolves_model_order_from_actuator_cfg():
    joint_pos = torch.tensor([[0.2, -0.1], [-0.3, 0.15]])
    env = _FakeParallelTransmissionEnv(
        "output_joint_position",
        joint_pos=joint_pos,
        joint_names=["wrist_roll", "wrist_pitch"],
        output_joint_names=["wrist_pitch", "wrist_roll"],
    )
    cfg = ParallelTransmissionSe3WristOutputJointPositionActionCfg(
        asset_name="robot",
        actuator_name="parallel_transmission",
        scale=[1.0, 1.0],
        command_clip=[[-0.5, 0.25], [-1.0, 1.0]],
        input_action_dim=6,
        input_action_indices=(4, 3),
    )
    action = ParallelTransmissionSe3WristOutputJointPositionAction(cfg, env)

    torch.testing.assert_close(action.processed_actions, joint_pos[:, [1, 0]])

    raw_actions = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.05, 0.1, 0.0],
            [0.0, 0.0, 0.0, -0.1, 0.2, 0.0],
        ]
    )
    action.process_actions(raw_actions)
    action.apply_actions()

    expected_targets = torch.tensor([[0.0, 0.25], [0.25, -0.4]])
    torch.testing.assert_close(action.processed_actions, expected_targets)
    assert env.scene["robot"].position_target_calls[-1]["joint_ids"] == [1, 0]
    torch.testing.assert_close(env.scene["robot"].position_target_calls[-1]["target"], expected_targets)


def test_parallel_transmission_display_observations_compute_fresh_display_state():
    joint_pos = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    joint_vel = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    env = _FakeParallelTransmissionEnv(
        "linear_position",
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        display_joint_names=["display_5", "display_6"],
    )
    actuator = env.scene["robot"].actuators["parallel_transmission"]

    torch.testing.assert_close(display_joint_position(env), joint_pos + 1.0)
    assert actuator.compute_calls == 1

    env.scene["robot"].data.joint_pos += 0.5
    env.scene["robot"].data.joint_vel += 2.0

    torch.testing.assert_close(display_joint_velocity(env), (joint_vel + 2.0) * 2.0)
    assert actuator.compute_calls == 2


def test_parallel_transmission_display_sync_noops_without_display_joints():
    env = _FakeParallelTransmissionEnv("linear_position")
    asset = env.scene["robot"]

    sync_parallel_transmission_display_joints(env, env_ids=None)

    assert asset.actuators["parallel_transmission"].compute_calls == 0
    assert asset.position_target_calls == []
    assert asset.velocity_target_calls == []


def test_parallel_transmission_display_sync_writes_selected_envs_and_reuses_joint_cache():
    joint_pos = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    joint_vel = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    env = _FakeParallelTransmissionEnv(
        "linear_position",
        num_envs=3,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        display_joint_names=["display_5", "display_6"],
    )
    asset = env.scene["robot"]

    sync_parallel_transmission_display_joints(env, env_ids=[0, 2])

    position_call = asset.position_target_calls[-1]
    velocity_call = asset.velocity_target_calls[-1]
    torch.testing.assert_close(position_call["target"], joint_pos[[0, 2]] + 1.0)
    torch.testing.assert_close(velocity_call["target"], joint_vel[[0, 2]] * 2.0)
    assert position_call["joint_ids"] == [0, 1]
    assert position_call["env_ids"].tolist() == [0, 2]
    assert velocity_call["env_ids"].tolist() == [0, 2]
    assert asset.find_joint_calls == 1

    sync_parallel_transmission_display_joints(env, env_ids=torch.tensor([1]))

    assert asset.find_joint_calls == 1
    torch.testing.assert_close(asset.position_target_calls[-1]["target"], joint_pos[[1]] + 1.0)


def test_parallel_transmission_display_sync_supports_separate_display_asset_and_slice_env_ids():
    joint_pos = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    joint_vel = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    env = _FakeParallelTransmissionEnv(
        "linear_position",
        num_envs=3,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        display_joint_names=["display_5", "display_6"],
    )
    display_asset = _FakeParallelTransmissionAsset(
        "linear_position",
        num_envs=3,
        display_joint_names=["visual_5", "visual_6"],
    )
    env.scene["display_robot"] = display_asset

    sync_parallel_transmission_display_joints(
        env,
        env_ids=slice(1, None),
        display_asset_name="display_robot",
        display_joint_names=["visual_5", "visual_6"],
    )

    position_call = display_asset.position_target_calls[-1]
    velocity_call = display_asset.velocity_target_calls[-1]
    torch.testing.assert_close(position_call["target"], joint_pos[1:] + 1.0)
    torch.testing.assert_close(velocity_call["target"], joint_vel[1:] * 2.0)
    assert position_call["joint_ids"] == [0, 1]
    assert position_call["env_ids"].tolist() == [1, 2]
    assert velocity_call["env_ids"].tolist() == [1, 2]


def test_parallel_transmission_display_sync_validates_display_joint_count_and_names():
    env = _FakeParallelTransmissionEnv(
        "linear_position",
        display_joint_names=["display_5", "display_6"],
    )

    with pytest.raises(ValueError, match="expected 2 display joints, got 1"):
        sync_parallel_transmission_display_joints(env, env_ids=None, display_joint_names=["display_5"])

    env.scene["bad_display_robot"] = _FakeParallelTransmissionAsset(
        "linear_position",
        display_joint_names=["display_5"],
    )
    with pytest.raises(ValueError, match="Expected 2 display joints"):
        sync_parallel_transmission_display_joints(
            env,
            env_ids=None,
            display_asset_name="bad_display_robot",
        )


def test_linear_showcase_cfg_wires_dual_linear_actuator_and_ui_action():
    cfg = joint_pos_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg()
    actuator_cfg = cfg.scene.robot.actuators["parallel_transmission"]

    assert isinstance(actuator_cfg, DualLinearPitchRollActuatorCfg)
    assert actuator_cfg.command_mode == "linear_position"
    assert actuator_cfg.stiffness == 0.0
    assert actuator_cfg.damping == 0.0
    assert actuator_cfg.joint_names_expr == joint_pos_env_cfg.OUTPUT_JOINT_NAMES
    assert actuator_cfg.joint_names_expr == ["panda_joint5", "panda_joint6"]
    assert actuator_cfg.output_joint_names == joint_pos_env_cfg.MODEL_OUTPUT_JOINT_NAMES
    assert actuator_cfg.output_joint_names == ["panda_joint6", "panda_joint5"]
    assert actuator_cfg.kinematic_joint_order == joint_pos_env_cfg.KINEMATIC_JOINT_ORDER
    assert actuator_cfg.kinematic_joint_order == ["roll", "pitch"]
    assert actuator_cfg.pitch_limit == joint_pos_env_cfg.FRANKA_PARALLEL_PITCH_LIMIT
    assert actuator_cfg.roll_limit == joint_pos_env_cfg.FRANKA_PARALLEL_ROLL_LIMIT
    assert actuator_cfg.length_limit == joint_pos_env_cfg.FRANKA_LINEAR_COMMAND_LIMITS
    assert isinstance(cfg.actions.arm_action, JointPositionActionCfg)
    assert cfg.actions.arm_action.joint_names == joint_pos_env_cfg.REGULAR_JOINT_NAMES
    assert cfg.actions.arm_action.preserve_order
    assert cfg.actions.actuator_position.actuator_name == "parallel_transmission"
    assert cfg.actions.actuator_position.manual_control
    assert cfg.actions.actuator_position.input_action_dim == 2
    assert tuple(cfg.actions.actuator_position.input_action_indices) == (0, 1)
    assert cfg.actions.actuator_position.offset is None
    assert cfg.actions.actuator_position.command_clip == joint_pos_env_cfg.FRANKA_LINEAR_COMMAND_LIMITS
    assert isinstance(cfg.actions.gripper_action, BinaryJointPositionActionCfg)
    assert cfg.actions.gripper_action.joint_names == ["panda_finger.*"]
    assert cfg.teleop_devices.devices == {}
    assert cfg.ui_window_class_type is ParallelTransmissionShowcaseWindow
    assert cfg.scene.clone_in_fabric is False
    assert cfg.scene.replicate_physics is True
    assert cfg.scene.robot.spawn.semantic_tags is None
    assert cfg.events.sync_display_joints.func.__name__ == "sync_parallel_transmission_display_joints"
    assert _active_action_names(cfg.actions) == ["arm_action", "actuator_position", "gripper_action"]
    assert _joint_position_showcase_action_dim(cfg) == 8


def test_rotary_showcase_cfg_wires_dual_rotary_actuator_and_ui_action():
    cfg = joint_pos_env_cfg.ParallelTransmissionRotaryShowcaseEnvCfg()
    actuator_cfg = cfg.scene.robot.actuators["parallel_transmission"]

    assert isinstance(actuator_cfg, DualRotaryCrankPitchRollActuatorCfg)
    assert actuator_cfg.command_mode == "motor_position"
    assert actuator_cfg.stiffness == 0.0
    assert actuator_cfg.damping == 0.0
    assert actuator_cfg.joint_names_expr == joint_pos_env_cfg.OUTPUT_JOINT_NAMES
    assert actuator_cfg.joint_names_expr == ["panda_joint5", "panda_joint6"]
    assert actuator_cfg.output_joint_names == joint_pos_env_cfg.MODEL_OUTPUT_JOINT_NAMES
    assert actuator_cfg.output_joint_names == ["panda_joint6", "panda_joint5"]
    assert actuator_cfg.kinematic_joint_order == joint_pos_env_cfg.KINEMATIC_JOINT_ORDER
    assert actuator_cfg.kinematic_joint_order == ["roll", "pitch"]
    assert actuator_cfg.virtual_motor_names == ["motor_5", "motor_6"]
    assert actuator_cfg.pitch_limit == joint_pos_env_cfg.FRANKA_PARALLEL_PITCH_LIMIT
    assert actuator_cfg.roll_limit == joint_pos_env_cfg.FRANKA_PARALLEL_ROLL_LIMIT
    assert actuator_cfg.motor_position_limit == joint_pos_env_cfg.FRANKA_ROTARY_COMMAND_LIMITS
    assert isinstance(cfg.actions.arm_action, JointPositionActionCfg)
    assert cfg.actions.arm_action.joint_names == joint_pos_env_cfg.REGULAR_JOINT_NAMES
    assert cfg.actions.arm_action.preserve_order
    assert cfg.actions.actuator_position.actuator_name == "parallel_transmission"
    assert cfg.actions.actuator_position.manual_control
    assert cfg.actions.actuator_position.input_action_dim == 2
    assert tuple(cfg.actions.actuator_position.input_action_indices) == (0, 1)
    assert cfg.actions.actuator_position.offset is None
    assert cfg.actions.actuator_position.command_clip == joint_pos_env_cfg.FRANKA_ROTARY_COMMAND_LIMITS
    assert cfg.actions.actuator_position.command_clip[0][0] == pytest.approx(-math.pi)
    assert cfg.actions.actuator_position.command_clip[0][1] == pytest.approx(math.pi)
    assert isinstance(cfg.actions.gripper_action, BinaryJointPositionActionCfg)
    assert cfg.actions.gripper_action.joint_names == ["panda_finger.*"]
    assert cfg.teleop_devices.devices == {}
    assert cfg.ui_window_class_type is ParallelTransmissionShowcaseWindow
    assert cfg.scene.clone_in_fabric is False
    assert cfg.scene.replicate_physics is True
    assert cfg.scene.robot.spawn.semantic_tags is None
    assert _active_action_names(cfg.actions) == ["arm_action", "actuator_position", "gripper_action"]
    assert _joint_position_showcase_action_dim(cfg) == 8


def test_franka_showcase_cfg_uses_stack_default_pose_and_gripper_events():
    cfg = joint_pos_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg()

    assert isinstance(cfg.events, joint_pos_env_cfg.FrankaEventCfg)
    assert cfg.events.init_franka_arm_pose.func.__name__ == "set_default_joint_pose"
    assert cfg.events.init_franka_arm_pose.params["default_pose"] == joint_pos_env_cfg.FRANKA_STACK_DEFAULT_POSE
    assert cfg.events.randomize_franka_joint_state.func.__name__ == "randomize_joint_by_gaussian_offset"
    assert cfg.events.randomize_franka_joint_state.params["std"] == pytest.approx(0.02)

    for joint_name, default_pos in joint_pos_env_cfg.FRANKA_STACK_DEFAULT_JOINT_POS.items():
        assert cfg.scene.robot.init_state.joint_pos[joint_name] == pytest.approx(default_pos)
    assert cfg.gripper_joint_names == ["panda_finger_.*"]
    assert cfg.gripper_open_val == pytest.approx(0.04)
    assert cfg.gripper_threshold == pytest.approx(0.005)


def test_franka_output_joint_terms_preserve_articulation_order_with_independent_scene_entity_cfgs():
    cfg = joint_pos_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg()
    entity_cfgs = [
        cfg.observations.policy.output_joint_pos.params["asset_cfg"],
        cfg.observations.policy.output_joint_vel.params["asset_cfg"],
        cfg.events.reset_transmission_joints.params["asset_cfg"],
    ]

    for entity_cfg in entity_cfgs:
        assert entity_cfg.joint_names == joint_pos_env_cfg.OUTPUT_JOINT_NAMES
        assert entity_cfg.preserve_order
    assert len({id(entity_cfg) for entity_cfg in entity_cfgs}) == len(entity_cfgs)


def test_parallel_transmission_play_cfgs_use_smaller_non_fabric_scene():
    linear_cfg = joint_pos_env_cfg.ParallelTransmissionLinearShowcaseEnvCfg_PLAY()
    rotary_cfg = joint_pos_env_cfg.ParallelTransmissionRotaryShowcaseEnvCfg_PLAY()

    assert linear_cfg.scene.num_envs == 50
    assert rotary_cfg.scene.num_envs == 50
    assert linear_cfg.scene.clone_in_fabric is False
    assert rotary_cfg.scene.clone_in_fabric is False
    assert linear_cfg.scene.replicate_physics is True
    assert rotary_cfg.scene.replicate_physics is True


def _active_action_names(actions_cfg) -> list[str]:
    action_order = ["arm_action", "actuator_position", "gripper_action"]
    return [name for name in action_order if getattr(actions_cfg, name) is not None]


def _joint_position_showcase_action_dim(cfg) -> int:
    return len(joint_pos_env_cfg.REGULAR_JOINT_NAMES) + cfg.actions.actuator_position.input_action_dim + 1


class _FakeParallelTransmissionEnv:
    def __init__(
        self,
        command_mode: str | None,
        *,
        num_envs: int = 2,
        joint_pos: torch.Tensor | None = None,
        joint_vel: torch.Tensor | None = None,
        display_joint_names: list[str] | None = None,
        joint_names: list[str] | None = None,
        output_joint_names: list[str] | None = None,
    ):
        self.num_envs = num_envs
        self.device = "cpu"
        self.scene = {
            "robot": _FakeParallelTransmissionAsset(
                command_mode,
                num_envs=num_envs,
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                display_joint_names=display_joint_names,
                joint_names=joint_names,
                output_joint_names=output_joint_names,
            )
        }


class _FakeParallelTransmissionAsset:
    def __init__(
        self,
        command_mode: str | None,
        *,
        num_envs: int = 2,
        joint_pos: torch.Tensor | None = None,
        joint_vel: torch.Tensor | None = None,
        display_joint_names: list[str] | None = None,
        joint_names: list[str] | None = None,
        output_joint_names: list[str] | None = None,
    ):
        joint_pos = torch.zeros(num_envs, 2) if joint_pos is None else joint_pos.clone()
        joint_vel = torch.zeros_like(joint_pos) if joint_vel is None else joint_vel.clone()
        self._joint_names = list(joint_names or ["joint_0", "joint_1"])
        self.actuators = {
            "parallel_transmission": _FakeParallelTransmissionActuator(
                command_mode,
                num_envs=num_envs,
                display_joint_names=display_joint_names,
                joint_names=self._joint_names,
                output_joint_names=output_joint_names,
            )
        }
        self.data = SimpleNamespace(joint_pos=joint_pos, joint_vel=joint_vel)
        self._display_joint_names = list(display_joint_names or [])
        self.position_target_calls = []
        self.velocity_target_calls = []
        self.find_joint_calls = 0

    def find_joints(self, names: list[str], preserve_order: bool = False):
        self.find_joint_calls += 1
        if all(name in self._joint_names for name in names):
            joint_ids = [self._joint_names.index(name) for name in names]
            return joint_ids, [self._joint_names[index] for index in joint_ids]
        joint_ids = [self._display_joint_names.index(name) for name in names if name in self._display_joint_names]
        return joint_ids, [self._display_joint_names[index] for index in joint_ids]

    def set_joint_position_target(self, target: torch.Tensor, *, joint_ids=None, env_ids=None):
        self.position_target_calls.append(
            {
                "target": target.clone(),
                "joint_ids": self._copy_joint_ids(joint_ids),
                "env_ids": self._copy_env_ids(env_ids),
            }
        )

    def set_joint_velocity_target(self, target: torch.Tensor, *, joint_ids=None, env_ids=None):
        self.velocity_target_calls.append(
            {
                "target": target.clone(),
                "joint_ids": self._copy_joint_ids(joint_ids),
                "env_ids": self._copy_env_ids(env_ids),
            }
        )

    def _copy_joint_ids(self, joint_ids):
        if joint_ids is None:
            return None
        if isinstance(joint_ids, torch.Tensor):
            return joint_ids.detach().cpu().tolist()
        return list(joint_ids)

    def _copy_env_ids(self, env_ids):
        if isinstance(env_ids, torch.Tensor):
            return env_ids.clone()
        return env_ids


class _FakeParallelTransmissionActuator:
    def __init__(
        self,
        command_mode: str | None,
        *,
        num_envs: int = 2,
        display_joint_names: list[str] | None = None,
        joint_names: list[str] | None = None,
        output_joint_names: list[str] | None = None,
    ):
        self.joint_names = list(joint_names or ["joint_0", "joint_1"])
        self.cfg = SimpleNamespace(
            command_mode=command_mode,
            output_joint_names=(list(output_joint_names) if output_joint_names is not None else list(self.joint_names)),
        )
        self.model_joint_names = tuple(self.cfg.output_joint_names)
        self.num_joints = 2
        self.joint_indices = torch.tensor([0, 1], dtype=torch.long)
        self.display_joint_names = list(display_joint_names or [])
        display_width = len(self.display_joint_names)
        self.display_joint_positions = torch.zeros(num_envs, display_width)
        self.display_joint_velocities = torch.zeros(num_envs, display_width)
        self.compute_calls = 0

    def compute_actuator_state(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor | None = None):
        self.compute_calls += 1
        position = joint_pos.clone()
        velocity = torch.zeros_like(position) if joint_vel is None else joint_vel.clone()
        display_width = len(self.display_joint_names)
        if display_width > 0:
            self.display_joint_positions = position[:, :display_width] + 1.0
            self.display_joint_velocities = velocity[:, :display_width] * 2.0
        return position, velocity, None

    def get_display_joint_state(self):
        return None, self.display_joint_positions, self.display_joint_velocities
