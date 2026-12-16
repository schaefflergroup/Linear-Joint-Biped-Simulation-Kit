# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Config, action, and numerical model tests; no external USD is needed."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

from dataclasses import MISSING
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.utils.types import ArticulationActions

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
)
from isaaclab_parallel_transmission.robots import (
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG,
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG,
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES,
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG,
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG,
    SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES,
)
from isaaclab_parallel_transmission.tasks.common.mdp.events import (
    sync_parallel_transmission_display_joints,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.bipedal_leg.bipedal_leg_env_cfg import (
    BipedalLegEnvCfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.bipedal_leg.mdp.actions import (
    BipedalLegSe3JointPositionAction,
    BipedalLegSe3JointPositionActionCfg,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.bipedal_leg.mdp.events import (
    reset_bipedal_leg_displays,
)
from isaaclab_parallel_transmission.tasks.manager_based.manipulation.bipedal_leg.mdp.observations import four_bar_health

_OUTPUTS = SCHAEFFLER_BIPEDAL_LEG_RIGHT_OUTPUT_JOINT_NAMES
_DISPLAYS = [SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES[i] for i in (0, 4, 8, 12)]


def _right_leg_cfg() -> BipedalLegEnvCfg:
    return load_cfg_from_registry("Isaac-Bipedal-Leg-Schaeffler-Right-v0", "env_cfg_entry_point")


@pytest.mark.parametrize(
    "suffix, cfg_name", [("", "SchaefflerBipedalLegRightEnvCfg"), ("-Play", "SchaefflerBipedalLegRightEnvCfg_PLAY")]
)
def test_leg_tasks_registered(suffix, cfg_name):
    spec = gym.spec(f"Isaac-Bipedal-Leg-Schaeffler-Right{suffix}-v0")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"].endswith(f"joint_pos_env_cfg:{cfg_name}")


def test_task_keeps_six_channel_keyboard_and_four_ordered_outputs():
    cfg = _right_leg_cfg()
    keyboard = cfg.teleop_devices.devices["keyboard"]
    assert isinstance(keyboard, Se3KeyboardCfg)
    assert not keyboard.gripper_term
    assert cfg.actions.joint_position.joint_names == _OUTPUTS
    assert cfg.actions.joint_position.input_action_indices == (0, 1, 4, 3)
    assert cfg.scene.robot.prim_path == "{ENV_REGEX_NS}/Robot"
    assert cfg.scene.num_envs == 16
    play_cfg = load_cfg_from_registry("Isaac-Bipedal-Leg-Schaeffler-Right-Play-v0", "env_cfg_entry_point")
    assert play_cfg.scene.num_envs == 1
    assert not cfg.scene.clone_in_fabric
    assert cfg.scene.ground.init_state.pos[2] < -1.136
    assert cfg.sim.dt == 1.0 / 960.0
    assert cfg.sim.dt * cfg.decimation == pytest.approx(1.0 / 60.0)
    entities = [
        cfg.observations.policy.output_joint_pos.params["asset_cfg"],
        cfg.observations.policy.output_joint_vel.params["asset_cfg"],
    ]
    assert entities[0] is not entities[1]
    assert all(entity.joint_names == _OUTPUTS and entity.preserve_order for entity in entities)
    assert not cfg.observations.transmission.concatenate_terms
    assert cfg.observations.transmission.ankle_length.params["actuator_name"] == "ankle"
    assert cfg.observations.transmission.ankle_speed.params["actuator_name"] == "ankle"
    assert not hasattr(cfg.observations.transmission, "ankle_motor_position")
    events = [cfg.events.sync_hip_displays, cfg.events.sync_knee_displays, cfg.events.sync_ankle_displays]
    assert [event.params["actuator_name"] for event in events] == ["hip_pitch", "knee_pitch", "ankle"]
    assert all(event.interval_range_s == (cfg.sim.dt * cfg.decimation,) * 2 for event in events)
    assert cfg.events.reset_scene.params["reset_joint_targets"]
    assert cfg.events.reset_displays.func is reset_bipedal_leg_displays


def test_complete_leg_calibration_validates_before_spawning():
    cfg = _right_leg_cfg()
    cfg.validate()
    assert set(cfg.scene.robot.actuators) == {"hip_pitch", "knee_pitch", "ankle", "display_joints"}
    assert isinstance(cfg.scene.robot.actuators["hip_pitch"], LinearFourBarRevoluteActuatorCfg)
    assert isinstance(cfg.scene.robot.actuators["knee_pitch"], LinearFourBarRevoluteActuatorCfg)
    assert isinstance(cfg.scene.robot.actuators["ankle"], DualLinearPitchRollActuatorCfg)
    assert cfg.scene.robot.actuators["ankle"].joint_names_expr == _OUTPUTS[2:]
    for name in ("hip_pitch", "knee_pitch", "ankle"):
        assert cfg.scene.robot.actuators[name].command_mode == "output_joint_position"
    assert set(_OUTPUTS).isdisjoint(cfg.scene.robot.actuators["display_joints"].joint_names_expr)
    assert len(SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES) == len(
        set(SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES)
    )


def test_missing_ankle_calibration_still_fails_validation_before_spawning():
    cfg = _right_leg_cfg()
    cfg.scene.robot.actuators["ankle"] = MISSING
    with pytest.raises(TypeError, match="scene.robot.actuators.ankle"):
        cfg.validate()


def test_base_config_can_be_inspected_before_robot_specialization():
    cfg = BipedalLegEnvCfg()
    assert cfg.output_joint_names is None
    with pytest.raises(TypeError, match="scene.robot"):
        cfg.validate()


def test_config_instances_do_not_share_robot_or_action_state():
    first, second = _right_leg_cfg(), _right_leg_cfg()
    first.actions.joint_position.joint_names[0] = "changed"
    first.scene.robot.actuators["hip_pitch"].actuator_mount[0] = 99.0
    first.scene.robot.actuators["knee_pitch"].input_pivot[0] = 99.0
    first.scene.robot.actuators["ankle"].base_anchors[0][0] = 99.0
    assert second.actions.joint_position.joint_names == _OUTPUTS
    assert (
        second.scene.robot.actuators["hip_pitch"].actuator_mount
        == SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG.actuator_mount
    )
    assert SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG.actuators["hip_pitch"].actuator_mount[0] != 99.0
    assert (
        second.scene.robot.actuators["knee_pitch"].input_pivot
        == SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG.input_pivot
    )
    assert SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG.actuators["knee_pitch"].input_pivot[0] != 99.0
    assert (
        second.scene.robot.actuators["ankle"].base_anchors
        == SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG.base_anchors
    )
    assert SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG.actuators["ankle"].base_anchors[0][0] != 99.0


def test_corrected_hip_calibration_zero_display_and_local_jacobian():
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG.copy()
    cfg.validate()
    assert cfg.actuator_mount_xform.endswith("/right_hip_pitch_be1_link")
    assert cfg.input_pivot_xform.endswith("/reverse_right_hip_pitch_rod_cd_joint_frame")
    assert cfg.output_pin_home_xform.endswith("/right_hip_pitch_rod_ab_link")
    actuator = cfg.class_type(cfg, joint_names=_OUTPUTS[:1], joint_ids=torch.tensor([0]), num_envs=3, device="cpu")
    q = torch.zeros(3, 1)
    length, velocity, jacobian = actuator.compute_actuator_state(q, q)
    torch.testing.assert_close(length, torch.full_like(length, 0.31000007007632074))
    torch.testing.assert_close(velocity, torch.zeros_like(velocity))
    torch.testing.assert_close(actuator.display_joint_positions, torch.zeros(3, 4), atol=2.0e-6, rtol=0.0)
    assert torch.isfinite(jacobian).all()
    assert (jacobian.abs() > 1.0e-5).all()
    assert not actuator.is_singular.any()

    q = torch.tensor([[-0.15], [0.0], [0.15]])
    _, _, jacobian = actuator.compute_actuator_state(q, torch.zeros_like(q))
    epsilon = 1.0e-4
    plus, _, _ = actuator.compute_actuator_state(q + epsilon, torch.zeros_like(q))
    minus, _, _ = actuator.compute_actuator_state(q - epsilon, torch.zeros_like(q))
    torch.testing.assert_close(jacobian, (plus - minus) / (2 * epsilon), atol=3.0e-4, rtol=3.0e-3)


def test_corrected_knee_calibration_geometry_and_zero_display():
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG.copy()
    cfg.validate()
    assert cfg.joint_names_expr == _OUTPUTS[1:2]
    assert cfg.transmission_root_link == "right_hip_pitch_rod_cd_link"
    assert cfg.output_link_name == "right_knee_cd_link"
    assert cfg.actuator_mount_xform.endswith("/right_knee_eb1_link")
    assert cfg.input_pivot_xform.endswith("/right_knee_ba_link")
    assert cfg.output_pin_home_xform.endswith("/reverse_right_knee_cd_joint_frame")
    assert cfg.input_pivot == [0.005853465758264065, 1.4901161193847656e-08, -0.35754601657390594]
    assert cfg.output_pin_home == [0.06688052974641323, 2.0191073417663574e-06, -0.42290978133678436]
    targets = cfg.display_joint_targets
    assert [target.joint_names[0] for target in targets] == SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES[4:8]
    assert [target.source for target in targets] == [
        "linear_length",
        "linear_rod_pose",
        "input_rocker_pose",
        "coupler_rod_pose",
    ]
    assert targets[2].reference_line_start == cfg.input_pivot
    assert targets[3].reference_line_start == cfg.output_pin_home
    assert targets[3].joint_axes == [[0.0, -1.0, 0.0]]
    actuator = cfg.class_type(cfg, joint_names=_OUTPUTS[1:2], joint_ids=torch.tensor([1]), num_envs=3, device="cpu")
    q = torch.zeros(3, 1)
    length, velocity, jacobian = actuator.compute_actuator_state(q, q)
    torch.testing.assert_close(length, torch.full_like(length, 0.30848806594962996))
    torch.testing.assert_close(velocity, torch.zeros_like(velocity))
    torch.testing.assert_close(actuator.display_joint_positions, torch.zeros(3, 4), atol=2.0e-6, rtol=0.0)
    assert actuator.display_joint_ik_valid.all()
    assert torch.isfinite(jacobian).all()
    assert not actuator.is_singular.any()


def test_knee_calibration_range_closure_jacobian_and_display_velocity():
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG.copy()
    assert cfg.output_joint_limit == (-0.3490658171093523, 2.4434606864759525)
    num_samples = 101
    actuator = cfg.class_type(
        cfg, joint_names=_OUTPUTS[1:2], joint_ids=torch.tensor([1]), num_envs=num_samples, device="cpu"
    )
    q = torch.linspace(*cfg.output_joint_limit, num_samples, dtype=torch.float64).unsqueeze(-1)
    qd = torch.linspace(-0.3, 0.3, num_samples, dtype=q.dtype).unsqueeze(-1)
    length, velocity, jacobian = actuator.compute_actuator_state(q, qd)
    display_velocity = actuator.display_joint_velocities.clone()
    assert torch.isfinite(length).all()
    assert torch.isfinite(jacobian).all()
    assert not actuator.is_singular.any()
    assert actuator.display_joint_ik_valid.all()
    assert (actuator.reachability_margin > 0.0).all()
    assert (actuator.constraint_denominator.abs() >= cfg.constraint_denominator_min).all()
    torch.testing.assert_close(velocity, jacobian * qd)
    for start, home_start in (
        (torch.tensor(cfg.input_pivot, dtype=q.dtype), cfg.input_pivot),
        (actuator.output_pin_positions, cfg.output_pin_home),
    ):
        expected_length = torch.linalg.vector_norm(
            torch.tensor(cfg.driven_pin_home, dtype=q.dtype) - torch.tensor(home_start, dtype=q.dtype)
        )
        actual_length = torch.linalg.vector_norm(actuator.driven_pin_positions - start, dim=-1)
        torch.testing.assert_close(actual_length, expected_length.expand_as(actual_length), atol=2.0e-7, rtol=1.0e-5)

    epsilon = 1.0e-5
    plus, _, _ = actuator.compute_actuator_state(q + epsilon)
    display_plus = actuator.display_joint_positions.clone()
    minus, _, _ = actuator.compute_actuator_state(q - epsilon)
    display_minus = actuator.display_joint_positions.clone()
    torch.testing.assert_close(jacobian, (plus - minus) / (2 * epsilon), atol=1.0e-7, rtol=1.0e-5)
    torch.testing.assert_close(
        display_velocity, (display_plus - display_minus) / (2 * epsilon) * qd, atol=1.0e-7, rtol=1.0e-5
    )


def test_ankle_type2_calibration_home_and_display_layout():
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG.copy()
    cfg.validate()
    assert cfg.output_joint_names == _OUTPUTS[2:]
    assert cfg.transmission_root_link == "right_knee_cd_link"
    assert cfg.foot_link_name == "right_ankle_3_link"
    assert cfg.kinematic_joint_order == ["pitch", "roll"]
    assert cfg.pitch_limit == cfg.roll_limit == (-1.5699999084709084, 1.5699999084709084)
    assert [target.joint_type for target in cfg.display_joint_targets] == [
        "prismatic",
        "revolute_pair",
        "prismatic",
        "revolute_pair",
    ]
    expected_displays = [
        name for name in SCHAEFFLER_BIPEDAL_LEG_RIGHT_DISPLAY_JOINT_NAMES[8:] if not name.endswith("_yaw")
    ]
    assert [name for target in cfg.display_joint_targets for name in target.joint_names] == expected_displays
    assert all(name not in _OUTPUTS for name in expected_displays)
    actuator = cfg.class_type(cfg, joint_names=_OUTPUTS[2:], joint_ids=[2, 3], num_envs=3, device="cpu")
    q = torch.zeros(3, 2)
    lengths, speed, jacobian = actuator.compute_actuator_state(q, q)
    # The 0.3 m display zero length rounds the measured lengths by less than a micrometre.
    torch.testing.assert_close(lengths, torch.full_like(lengths, 0.3), atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(speed, torch.zeros_like(speed))
    torch.testing.assert_close(actuator.display_joint_positions, torch.zeros(3, 6), atol=2.0e-6, rtol=0.0)
    assert actuator.display_joint_ik_valid.all()
    assert torch.isfinite(jacobian).all()
    assert (torch.linalg.det(jacobian).abs() > cfg.jacobian_det_min).all()


def test_ankle_linear_jacobian_and_display_velocity():
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG.copy()
    actuator = cfg.class_type(cfg, joint_names=_OUTPUTS[2:], joint_ids=[2, 3], num_envs=3, device="cpu")
    q = torch.tensor([[0.0, 0.0], [-0.15, 0.2], [0.25, -0.1]], dtype=torch.float64)
    qd = torch.tensor([[0.2, -0.1], [-0.1, 0.3], [0.1, 0.2]], dtype=q.dtype)
    _, speed, jacobian = actuator.compute_actuator_state(q, qd)
    display_velocity = actuator.display_joint_velocities.clone()
    assert actuator.display_joint_ik_valid.all()
    torch.testing.assert_close(speed, torch.einsum("naj,nj->na", jacobian, qd))
    epsilon = 1.0e-5
    for column in range(2):
        delta = torch.zeros_like(q)
        delta[:, column] = epsilon
        plus, _, _ = actuator.compute_actuator_state(q + delta)
        minus, _, _ = actuator.compute_actuator_state(q - delta)
        torch.testing.assert_close(jacobian[..., column], (plus - minus) / (2 * epsilon), atol=1.0e-7, rtol=1.0e-5)
    actuator.compute_actuator_state(q + epsilon * qd)
    display_plus = actuator.display_joint_positions.clone()
    actuator.compute_actuator_state(q - epsilon * qd)
    display_minus = actuator.display_joint_positions.clone()
    torch.testing.assert_close(
        display_velocity, (display_plus - display_minus) / (2 * epsilon), atol=1.0e-5, rtol=1.0e-3
    )


@pytest.mark.parametrize("reversed_order", [False, True])
def test_ankle_output_pd_holds_zero_and_responds_in_physical_joint_order(reversed_order):
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG.copy()
    names = list(reversed(_OUTPUTS[2:])) if reversed_order else _OUTPUTS[2:]
    actuator = cfg.class_type(cfg, joint_names=names, joint_ids=[2, 3], num_envs=1, device="cpu")
    q = torch.zeros(1, 2)
    effort = actuator.compute(ArticulationActions(joint_positions=q.clone()), q, q).joint_efforts
    torch.testing.assert_close(effort, torch.zeros_like(effort))
    target = torch.tensor([[0.03, -0.02]])
    effort = actuator.compute(ArticulationActions(joint_positions=target.clone()), q, q).joint_efforts
    torch.testing.assert_close(effort, 20.0 * target, atol=1.0e-4, rtol=1.0e-4)
    damped = actuator.compute(ArticulationActions(joint_positions=q.clone()), q, target).joint_efforts
    torch.testing.assert_close(damped, -target, atol=1.0e-4, rtol=1.0e-4)
    clip_cfg = cfg.replace(output_torque_limit=[0.5, 0.5])
    limited = cfg.class_type(clip_cfg, joint_names=names, joint_ids=[2, 3], num_envs=1, device="cpu")
    clipped = limited.compute(ArticulationActions(joint_positions=torch.full_like(q, 10.0)), q, q).joint_efforts
    assert torch.isfinite(clipped).all()
    torch.testing.assert_close(clipped, torch.full_like(clipped, 0.5), atol=1.0e-4, rtol=1.0e-4)


def test_ankle_output_range_has_bounded_display_poses():
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG.copy()
    q = torch.cartesian_prod(torch.linspace(*cfg.pitch_limit, 31), torch.linspace(*cfg.roll_limit, 31))
    actuator = cfg.class_type(cfg, joint_names=_OUTPUTS[2:], joint_ids=[2, 3], num_envs=len(q), device="cpu")
    lengths, _, jacobian = actuator.compute_actuator_state(q, torch.zeros_like(q))
    assert torch.isfinite(lengths).all() and torch.isfinite(jacobian).all()
    assert actuator.display_joint_ik_valid.all()
    displays = actuator.display_joint_positions
    assert (displays[:, [0, 3]].abs() <= 0.100001).all()
    assert (displays[:, [1, 2, 4, 5]].abs() <= 0.785399).all()


@pytest.mark.parametrize("name", ["hip_pitch", "knee_pitch", "ankle"])
def test_prismatic_display_sign_zero_offset_and_velocity(name):
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG.actuators[name].copy()
    names = cfg.joint_names_expr
    actuator = cfg.class_type(cfg, joint_names=names, joint_ids=list(range(len(names))), num_envs=3, device="cpu")
    q = torch.tensor([[0.0], [0.1], [0.2]]).expand(3, len(names))
    qd = torch.full_like(q, 0.2)
    lengths, speed, _ = actuator.compute_actuator_state(q, qd)
    sign = 1.0 if name == "hip_pitch" else -1.0
    zero_length = {"hip_pitch": 0.31000007007632074, "knee_pitch": 0.30848806594962996, "ankle": 0.3}[name]
    columns = [0, 3] if name == "ankle" else [0]
    torch.testing.assert_close(actuator.display_joint_positions[:, columns], sign * (lengths - zero_length))
    torch.testing.assert_close(actuator.display_joint_velocities[:, columns], sign * speed)
    torch.testing.assert_close(
        actuator.display_joint_positions[0, columns], torch.zeros(len(columns)), atol=2e-6, rtol=0
    )


def test_display_drives_have_joint_type_specific_gains_and_effort_caps():
    cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG.actuators["display_joints"].copy()
    actuator = cfg.class_type(
        cfg,
        joint_names=cfg.joint_names_expr,
        joint_ids=list(range(len(cfg.joint_names_expr))),
        num_envs=1,
        device="cpu",
    )
    for index, name in enumerate(cfg.joint_names_expr):
        stiffness, damping, effort = (20000.0, 200.0, 2000.0) if name.endswith("_pres_jnt") else (5000.0, 50.0, 200.0)
        assert actuator.stiffness[0, index].item() == stiffness
        assert actuator.damping[0, index].item() == damping
        assert actuator.effort_limit[0, index].item() == effort


@pytest.mark.parametrize("channel, output", [(0, 0), (1, 1), (4, 2), (3, 3), (2, None), (5, None)])
def test_six_input_channel_mapping(channel, output):
    env, action = _make_action()
    initial = action.processed_actions.clone()
    inputs = torch.zeros(env.num_envs, 6)
    inputs[:, channel] = 0.02
    action.process_actions(inputs)
    expected = initial.clone()
    if output is not None:
        expected[:, output] += 0.02 * action.cfg.scale[output]
    assert action.action_dim == 6
    torch.testing.assert_close(action.processed_actions, expected)


def test_action_accumulates_holds_and_writes_physical_joint_order():
    env, action = _make_action()
    initial = action.processed_actions.clone()
    inputs = torch.tensor([[0.02, -0.03, 99.0, 0.01, -0.02, 99.0]]).repeat(env.num_envs, 1)
    action.process_actions(inputs)
    action.process_actions(inputs)
    expected = initial + 2 * inputs[:, [0, 1, 4, 3]] * torch.tensor(action.cfg.scale)
    # The fake knee/ankle configs have nontrivial signs/offsets; the action must not apply them again.
    torch.testing.assert_close(action.processed_actions, expected)
    action.process_actions(torch.zeros_like(inputs))
    torch.testing.assert_close(action.processed_actions, expected)
    action.apply_actions()
    robot = env.scene["robot"]
    assert robot.position_calls[-1][0] == [4, 2, 5, 1]
    torch.testing.assert_close(robot.position_targets[:, [4, 2, 5, 1]], expected)
    torch.testing.assert_close(robot.position_targets[:, [0, 3, 6, 7]], torch.zeros(env.num_envs, 4))


def test_action_clips_per_environment_without_target_windup():
    env, action = _make_action()
    limits = env.scene["robot"].data.joint_pos_limits[:, [4, 2, 5, 1]]
    for _ in range(3):
        action.process_actions(torch.full((env.num_envs, 6), 100.0))
    torch.testing.assert_close(action.processed_actions, limits[..., 1])
    action.process_actions(torch.full((env.num_envs, 6), -0.01))
    torch.testing.assert_close(action.processed_actions, limits[..., 1] - 0.01 * torch.tensor(action.cfg.scale))
    action.process_actions(torch.full((env.num_envs, 6), -100.0))
    torch.testing.assert_close(action.processed_actions, limits[..., 0])


@pytest.mark.parametrize("env_ids", [[1], torch.tensor([1])])
def test_action_partial_reset_uses_measured_positions(env_ids):
    env, action = _make_action()
    action.process_actions(torch.full((env.num_envs, 6), 0.02))
    preserved = action.processed_actions[0].clone()
    env.scene["robot"].data.joint_pos[1, [4, 2, 5, 1]] = torch.tensor([0.04, 0.03, 0.02, 0.01])
    action.reset(env_ids)
    torch.testing.assert_close(action.processed_actions[0], preserved)
    torch.testing.assert_close(action.processed_actions[1], torch.tensor([0.04, 0.03, 0.02, 0.01]))
    torch.testing.assert_close(action.raw_actions[1], torch.zeros(6))
    torch.testing.assert_close(action.raw_actions[0], torch.full((6,), 0.02))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"joint_names": _OUTPUTS[:3]}, "four distinct output"),
        ({"joint_names": [_OUTPUTS[0]] * 4}, "four distinct output"),
        ({"input_action_indices": (0, 0, 4, 3)}, "four distinct integer"),
        ({"input_action_indices": (0, 1, 6, 3)}, "four distinct integer"),
        ({"input_action_indices": (0.0, 1, 4, 3)}, "four distinct integer"),
        ({"scale": (1.0, 1.0, 1.0)}, "four finite"),
        ({"scale": (1.0, float("nan"), 1.0, 1.0)}, "four finite"),
    ],
)
def test_action_rejects_invalid_mapping(overrides, message):
    with pytest.raises(ValueError, match=message):
        _make_action(**overrides)


@pytest.mark.parametrize("problem", ["wrong_mode", "type3_ankle", "wrong_ownership", "duplicate_owner"])
def test_action_rejects_wrong_transmission_wiring(problem):
    env = _FakeEnv()
    robot = env.scene["robot"]
    if problem == "wrong_mode":
        robot.actuators["hip_pitch"].cfg.command_mode = "linear_position"
    elif problem == "type3_ankle":
        robot.actuators["ankle"].cfg = DualRotaryCrankPitchRollActuatorCfg(command_mode="output_joint_position")
    elif problem == "wrong_ownership":
        robot.actuators["knee_pitch"].joint_names = _OUTPUTS[:1]
    else:
        robot.actuators["display_joints"].joint_names.append(_OUTPUTS[0])
    with pytest.raises(ValueError):
        BipedalLegSe3JointPositionAction(_action_cfg(), env)


def test_display_sync_uses_each_transmissions_current_measured_state():
    env = _FakeEnv()
    robot = env.scene["robot"]
    for name in ("hip_pitch", "knee_pitch", "ankle"):
        sync_parallel_transmission_display_joints(env, None, actuator_name=name)
    env.common_step_counter += 1
    robot.data.joint_pos += 0.1
    robot.data.joint_vel += 0.2
    for name in ("hip_pitch", "knee_pitch", "ankle"):
        sync_parallel_transmission_display_joints(env, [1], actuator_name=name)
        actuator = robot.actuators[name]
        ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
        torch.testing.assert_close(robot.position_targets[1, ids], actuator.display_joint_positions[1])
        torch.testing.assert_close(robot.velocity_targets[1, ids], actuator.display_joint_velocities[1])
        assert actuator.compute_calls == 2


@pytest.mark.parametrize("env_ids", [None, torch.tensor([1])])
def test_display_reset_invalidates_same_tick_cache_and_resets_selected_state(env_ids):
    env = _FakeEnv()
    robot = env.scene["robot"]
    for name in ("hip_pitch", "knee_pitch", "ankle"):
        sync_parallel_transmission_display_joints(env, None, actuator_name=name)
    robot.data.joint_pos[1, [4, 2, 5, 1]] = 0.0
    before = robot.data.joint_pos[0].clone()
    # No clock advance: a reset must explicitly discard the old telemetry.
    reset_bipedal_leg_displays(env, env_ids)
    for name in ("hip_pitch", "knee_pitch", "ankle"):
        actuator = robot.actuators[name]
        assert actuator.compute_calls == 2
        ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
        torch.testing.assert_close(robot.data.joint_pos[1, ids], torch.full((len(ids),), 0.5))
        torch.testing.assert_close(robot.position_targets[1, ids], robot.data.joint_pos[1, ids])
    if env_ids is not None:
        torch.testing.assert_close(robot.data.joint_pos[0], before)


def test_four_bar_health_uses_scalar_jacobian_and_combined_singularity():
    env = _FakeEnv()
    env.scene["robot"].actuators["hip_pitch"].is_singular[1] = True
    health = four_bar_health(env, "hip_pitch")
    torch.testing.assert_close(health, torch.tensor([[2.0, 0.1, 0.25, 0.0], [2.0, 0.1, 0.25, 1.0]]))


def _action_cfg(**overrides):
    return BipedalLegSe3JointPositionActionCfg(asset_name="robot", joint_names=list(_OUTPUTS)).replace(**overrides)


def _make_action(**overrides):
    env = _FakeEnv()
    return env, BipedalLegSe3JointPositionAction(_action_cfg(**overrides), env)


class _FakeEnv:
    num_envs = 2
    device = "cpu"
    common_step_counter = 1
    _sim_step_counter = 2

    def __init__(self):
        self.scene = {"robot": _FakeRobot()}


class _FakeRobot:
    def __init__(self):
        self.joint_names = [
            _DISPLAYS[0],
            _OUTPUTS[3],
            _OUTPUTS[1],
            _DISPLAYS[1],
            _OUTPUTS[0],
            _OUTPUTS[2],
            *_DISPLAYS[2:],
        ]
        q = torch.zeros(2, 8)
        q[:, [4, 2, 5, 1]] = torch.tensor([[0.1, 0.2, -0.1, 0.05], [-0.2, 0.4, 0.2, -0.1]])
        limits = torch.tensor([-0.5, 0.5]).repeat(2, 8, 1)
        limits[:, 2] = torch.tensor([-0.2, 1.2])
        limits[1, 4] = torch.tensor([-0.25, 0.25])
        self.data = SimpleNamespace(
            joint_pos=q, joint_vel=torch.zeros_like(q), joint_pos_limits=limits, _sim_timestamp=1.0
        )
        hip_cfg = SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG.copy()
        knee_cfg = LinearFourBarRevoluteActuatorCfg(
            command_mode="output_joint_position", joint_sign=-1.0, joint_position_offset=0.4
        )
        ankle_cfg = DualLinearPitchRollActuatorCfg(
            command_mode="output_joint_position", joint_sign=[-1.0, 1.0], joint_position_offset=[0.2, 0.5]
        )
        self.actuators = {
            "hip_pitch": _FakeActuator(self, _OUTPUTS[:1], _DISPLAYS[:1], hip_cfg),
            "knee_pitch": _FakeActuator(self, _OUTPUTS[1:2], _DISPLAYS[1:2], knee_cfg),
            "ankle": _FakeActuator(self, list(reversed(_OUTPUTS[2:])), _DISPLAYS[2:], ankle_cfg),
            "display_joints": SimpleNamespace(joint_names=list(_DISPLAYS)),
        }
        self.position_targets = torch.zeros_like(q)
        self.velocity_targets = torch.zeros_like(q)
        self.position_calls = []

    def find_joints(self, names, preserve_order=False):
        assert preserve_order
        ids = [self.joint_names.index(name) for name in names if name in self.joint_names]
        return ids, [self.joint_names[i] for i in ids]

    @staticmethod
    def _write(buffer, value, joint_ids, env_ids):
        rows = torch.arange(buffer.shape[0])
        if env_ids is not None:
            rows = rows[env_ids]
        buffer[rows[:, None], torch.tensor(joint_ids)] = value

    def set_joint_position_target(self, value, joint_ids, env_ids=None):
        self.position_calls.append((list(joint_ids), value.clone()))
        self._write(self.position_targets, value, joint_ids, env_ids)

    def set_joint_velocity_target(self, value, joint_ids, env_ids=None):
        self._write(self.velocity_targets, value, joint_ids, env_ids)

    def write_joint_state_to_sim(self, position, velocity, joint_ids, env_ids):
        self._write(self.data.joint_pos, position, joint_ids, env_ids)
        self._write(self.data.joint_vel, velocity, joint_ids, env_ids)


class _FakeActuator:
    def __init__(self, robot, joint_names, display_names, cfg):
        self.cfg = cfg
        self.joint_names = list(joint_names)
        self.joint_indices, _ = robot.find_joints(joint_names, preserve_order=True)
        self.display_joint_names = list(display_names)
        self.is_singular = torch.zeros(2, dtype=torch.bool)
        self.reachability_margin = torch.full((2,), 0.1)
        self.constraint_denominator = torch.full((2,), 0.25)
        self.compute_calls = 0

    def compute_actuator_state(self, q, qd):
        self.compute_calls += 1
        self.display_joint_positions = 2 * q + 0.5
        self.display_joint_velocities = 2 * qd
        return self.display_joint_positions, self.display_joint_velocities, torch.full_like(q, 2.0)

    def get_display_joint_state(self):
        return self.display_joint_names, self.display_joint_positions, self.display_joint_velocities
