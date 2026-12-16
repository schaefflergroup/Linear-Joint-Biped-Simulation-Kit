# Copyright (c) 2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

"""Rest of imports follows."""

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuatorCfg,
    FastDualLinearPitchRollActuator,
    FastDualLinearPitchRollActuatorCfg,
    FastDualRotaryCrankPitchRollActuator,
    FastDualRotaryCrankPitchRollActuatorCfg,
)

_JOINT_NAMES = ["ankle_pitch", "ankle_roll"]


def _linear_cfg(*, fast: bool, **kwargs):
    cfg_type = FastDualLinearPitchRollActuatorCfg if fast else DualLinearPitchRollActuatorCfg
    cfg = cfg_type(
        joint_names_expr=_JOINT_NAMES,
        output_joint_names=_JOINT_NAMES,
        joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        joint_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        foot_frame_position=[0.0, 0.0, 0.0],
        base_anchors=[[0.4, 0.0, 0.0], [0.0, 0.4, 0.0]],
        foot_anchors=[[0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        length_limit=[[0.0, 2.0], [0.0, 2.0]],
        linear_velocity_limit=[10.0, 10.0],
        force_limit=[100.0, 100.0],
        linear_stiffness=[10.0, 20.0],
        linear_damping=[1.0, 2.0],
    )
    return cfg.replace(**kwargs)


def _rotary_cfg(*, fast: bool, **kwargs):
    cfg_type = FastDualRotaryCrankPitchRollActuatorCfg if fast else DualRotaryCrankPitchRollActuatorCfg
    cfg = cfg_type(
        joint_names_expr=_JOINT_NAMES,
        output_joint_names=_JOINT_NAMES,
        joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        joint_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        foot_frame_position=[0.0, 0.0, 0.0],
        foot_anchors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        motor_centers=[[1.0, 0.5, 0.0], [-0.5, 1.0, 0.0]],
        crank_y_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        crank_z_axes=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        crank_radius=[0.1, 0.1],
        rod_length=[0.50990194, 0.50990194],
        motor_position_limit=[[-4.0, 4.0], [-4.0, 4.0]],
        motor_velocity_limit=[10.0, 10.0],
        motor_torque_limit=[100.0, 100.0],
        motor_stiffness=[15.0, 25.0],
        motor_damping=[1.5, 2.5],
    )
    return cfg.replace(**kwargs)


def _make_actuator(cfg, *, joint_names=None, num_envs=2):
    return cfg.class_type(
        cfg,
        joint_names=_JOINT_NAMES if joint_names is None else joint_names,
        joint_ids=torch.tensor([0, 1]),
        num_envs=num_envs,
        device="cpu",
    )


def _clone_action(action: ArticulationActions) -> ArticulationActions:
    return ArticulationActions(
        joint_positions=None if action.joint_positions is None else action.joint_positions.clone(),
        joint_velocities=None if action.joint_velocities is None else action.joint_velocities.clone(),
        joint_efforts=None if action.joint_efforts is None else action.joint_efforts.clone(),
    )


def test_fast_parallel_transmission_exports_and_excludes_display_configuration():
    linear_cfg = _linear_cfg(fast=True)
    rotary_cfg = _rotary_cfg(fast=True)

    assert linear_cfg.class_type is FastDualLinearPitchRollActuator
    assert rotary_cfg.class_type is FastDualRotaryCrankPitchRollActuator
    for cfg in (linear_cfg, rotary_cfg):
        assert not hasattr(cfg, "display_joint_names")
        assert not hasattr(cfg, "display_joint_targets")
        assert not hasattr(cfg, "inverse_damping")
        assert cfg.jacobian_det_min == 0.0
        assert cfg.jacobian_cond_max == float("inf")


@pytest.mark.parametrize("mechanism", ["linear", "rotary"])
def test_fast_and_full_output_position_limit_overrides_match(mechanism):
    cfg_factory = _linear_cfg if mechanism == "linear" else _rotary_cfg
    overrides = dict(
        joint_sign=[-1.0, 1.0],
        joint_position_offset=[0.2, -0.1],
        pitch_limit=(-float("inf"), 0.8),
        roll_limit=(-0.5, float("inf")),
    )
    joint_names = ["ankle_roll", "ankle_pitch"]
    full = _make_actuator(cfg_factory(fast=False, **overrides), joint_names=joint_names)
    fast = _make_actuator(cfg_factory(fast=True, **overrides), joint_names=joint_names)

    expected = torch.tensor([[-0.4, float("inf")], [-0.6, float("inf")]])
    torch.testing.assert_close(full.joint_position_limit_overrides_sim, expected)
    torch.testing.assert_close(fast.joint_position_limit_overrides_sim, expected)
    assert full.model_joint_names == fast.model_joint_names == ("ankle_pitch", "ankle_roll")
    for joint_name, expected_limits in {
        "ankle_pitch": torch.tensor([-0.6, float("inf")]),
        "ankle_roll": torch.tensor([-0.4, float("inf")]),
    }.items():
        torch.testing.assert_close(full.joint_position_limit_overrides_sim_by_name[joint_name], expected_limits)
        torch.testing.assert_close(fast.joint_position_limit_overrides_sim_by_name[joint_name], expected_limits)


@pytest.mark.parametrize(
    ("order", "axes"),
    [
        (["pitch", "roll"], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        (["roll", "pitch"], [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
def test_fast_linear_kinematics_matches_full_model(order, axes):
    overrides = dict(
        kinematic_joint_order=order,
        joint_axes=axes,
        joint_positions=[[0.03, -0.02, 0.01], [0.08, 0.01, -0.02]],
        foot_frame_position=[0.1, -0.04, 0.03],
        foot_frame_orientation=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    )
    full = _make_actuator(_linear_cfg(fast=False, **overrides))
    fast = _make_actuator(_linear_cfg(fast=True, **overrides))
    q_model = torch.tensor([[0.21, -0.13], [-0.17, 0.24]])

    full_lengths, full_jacobian = full.compute_linear_kinematics(q_model)
    fast_lengths, fast_jacobian = fast._compute_linear_kinematics(q_model)

    torch.testing.assert_close(fast_lengths, full_lengths, atol=2.0e-6, rtol=2.0e-6)
    torch.testing.assert_close(fast_jacobian, full_jacobian, atol=2.0e-6, rtol=2.0e-6)


def test_fast_rotary_kinematics_matches_full_model():
    full = _make_actuator(_rotary_cfg(fast=False))
    fast = _make_actuator(_rotary_cfg(fast=True))
    q_model = torch.tensor([[0.11, -0.08], [-0.09, 0.13]])

    full_position, full_jacobian = full.compute_motor_kinematics(q_model)
    fast_position, fast_jacobian = fast._compute_motor_kinematics(q_model)

    torch.testing.assert_close(fast_position, full_position, atol=2.0e-6, rtol=2.0e-6)
    torch.testing.assert_close(fast_jacobian, full_jacobian, atol=2.0e-6, rtol=2.0e-6)


@pytest.mark.parametrize("kind", ["linear", "rotary"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize(
    ("order", "axes"),
    [
        (["pitch", "roll"], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        (["roll", "pitch"], [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
@pytest.mark.parametrize(
    ("sign", "offset"),
    [([-1.0, 1.0], [0.0, 0.0]), ([1.0, -1.0], [0.2, -0.1]), ([1.0, 1.0], [0.2, -0.1])],
)
def test_joint_mapping_preserves_physical_transmission_state(kind, fast, order, axes, sign, offset):
    cfg_factory = _linear_cfg if kind == "linear" else _rotary_cfg
    cosine, sine = math.cos(0.03), math.sin(0.03)
    geometry = dict(
        kinematic_joint_order=order,
        joint_axes=axes,
        joint_positions=[[0.03, -0.02, 0.01], [0.08, 0.01, -0.02]],
        foot_frame_position=[0.01, -0.02, 0.005],
        foot_frame_orientation=[[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]],
    )
    joint_names = ["ankle_roll", "ankle_pitch"]
    reference = _make_actuator(cfg_factory(fast=False, **geometry), joint_names=joint_names)
    actuator = _make_actuator(
        cfg_factory(fast=fast, **geometry, joint_sign=sign, joint_position_offset=offset),
        joint_names=joint_names,
    )
    joint_pos = torch.tensor([[0.0, 0.0], [0.01, -0.02]])
    joint_vel = torch.tensor([[0.03, -0.02], [-0.04, 0.01]])
    expected_position, expected_velocity, physical_jacobian = reference.compute_actuator_state(joint_pos, joint_vel)

    position, velocity = actuator.compute_control_state(joint_pos, joint_vel)
    torch.testing.assert_close(position, expected_position, atol=2.0e-6, rtol=2.0e-6)
    torch.testing.assert_close(velocity, expected_velocity, atol=2.0e-6, rtol=2.0e-6)

    if kind == "linear":
        kinematics = actuator._compute_linear_kinematics if fast else actuator.compute_linear_kinematics
    else:
        kinematics = actuator._compute_motor_kinematics if fast else actuator.compute_motor_kinematics
    _, model_jacobian = kinematics(actuator._to_model_position(joint_pos))
    torch.testing.assert_close(
        model_jacobian, physical_jacobian * torch.tensor(sign).view(1, 1, 2), atol=2.0e-6, rtol=2.0e-6
    )

    action = ArticulationActions(joint_efforts=torch.tensor([[0.3, -0.2], [-0.1, 0.4]]))
    zeros = torch.zeros_like(joint_vel)
    expected_effort = reference.compute(_clone_action(action), joint_pos, zeros).joint_efforts
    effort = actuator.compute(_clone_action(action), joint_pos, zeros).joint_efforts
    torch.testing.assert_close(effort, expected_effort, atol=2.0e-6, rtol=2.0e-6)


def test_fast_rotary_unreachable_geometry_matches_full_fail_closed_behavior():
    overrides = dict(
        motor_centers=[[10.0, 0.5, 0.0], [-0.5, 10.0, 0.0]],
        rod_length=[0.2, 0.2],
    )
    full = _make_actuator(_rotary_cfg(fast=False, **overrides))
    fast = _make_actuator(_rotary_cfg(fast=True, **overrides))
    q_model = torch.tensor([[0.0, 0.0], [0.1, -0.1]])

    full_position, full_jacobian = full.compute_motor_kinematics(q_model)
    fast_position, fast_jacobian = fast._compute_motor_kinematics(q_model)

    assert torch.all(torch.isfinite(full_position))
    assert torch.all(torch.isfinite(fast_position))
    assert torch.all(full.constraint_unreachable)
    assert torch.all(full.is_singular)
    torch.testing.assert_close(full_jacobian, torch.zeros_like(full_jacobian))
    torch.testing.assert_close(fast_jacobian, torch.zeros_like(fast_jacobian))


def test_fast_rotary_dead_point_matches_full_fail_closed_behavior():
    full = _make_actuator(_rotary_cfg(fast=False))
    fast = _make_actuator(_rotary_cfg(fast=True))
    full_compute_crank_pin = full._compute_crank_pin
    fast_compute_crank_pin = fast._compute_crank_pin

    def full_dead_point(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        crank_pin, _ = full_compute_crank_pin(phi)
        return crank_pin, torch.zeros_like(crank_pin)

    def fast_dead_point(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        crank_pin, _ = fast_compute_crank_pin(phi)
        return crank_pin, torch.zeros_like(crank_pin)

    full._compute_crank_pin = full_dead_point
    fast._compute_crank_pin = fast_dead_point
    # Keep this test on reachable poses so it isolates the injected crank dead point.
    q_model = torch.tensor([[0.0, 0.0], [0.04, -0.03]])

    _, full_jacobian = full.compute_motor_kinematics(q_model)
    _, fast_jacobian = fast._compute_motor_kinematics(q_model)

    assert not torch.any(full.constraint_unreachable)
    assert torch.all(full.dead_point_is_singular)
    assert torch.all(full.is_singular)
    torch.testing.assert_close(full_jacobian, torch.zeros_like(full_jacobian))
    torch.testing.assert_close(fast_jacobian, torch.zeros_like(fast_jacobian))


def test_fast_rotary_motor_position_control_uses_direct_position_error():
    actuator = _make_actuator(
        _rotary_cfg(
            fast=True,
            command_mode="motor_position",
            motor_stiffness=[1.0, 1.0],
            motor_damping=[0.0, 0.0],
        )
    )
    current_position = torch.tensor([[-0.3, 0.2], [-0.3, 0.2]])
    zeros = torch.zeros(2, 2)
    identity_jacobian = torch.eye(2).expand(2, 2, 2)
    action = ArticulationActions(joint_positions=torch.tensor([[0.4, -0.1], [0.4, -0.1]]))

    motor_torque = actuator._motor_position_control(action, zeros, zeros, current_position, zeros, identity_jacobian)

    expected_torque = torch.tensor([[0.7, -0.3], [0.7, -0.3]])
    torch.testing.assert_close(motor_torque, expected_torque, atol=1.0e-6, rtol=1.0e-5)


def test_fast_rotary_joint_position_control_uses_direct_motor_position_error():
    actuator = _make_actuator(
        _rotary_cfg(
            fast=True,
            command_mode="joint_position",
            motor_stiffness=[1.0, 1.0],
            motor_damping=[0.0, 0.0],
        )
    )
    current_position = torch.tensor([[-0.3, 0.2], [-0.3, 0.2]])
    command_position = torch.tensor([[0.4, -0.1], [0.4, -0.1]])
    zeros = torch.zeros(2, 2)
    identity_jacobian = torch.eye(2).expand(2, 2, 2)

    def fake_compute_motor_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return command_position, identity_jacobian

    actuator._compute_motor_kinematics = fake_compute_motor_kinematics
    motor_torque = actuator._joint_position_control(
        ArticulationActions(joint_positions=zeros),
        zeros,
        zeros,
        current_position,
        zeros,
        identity_jacobian,
    )

    expected_torque = torch.tensor([[0.7, -0.3], [0.7, -0.3]])
    torch.testing.assert_close(motor_torque, expected_torque, atol=1.0e-6, rtol=1.0e-5)


@pytest.mark.parametrize(
    ("kind", "command_mode"),
    [
        ("linear", "linear_position"),
        ("linear", "stretch_diff"),
        ("rotary", "motor_position"),
        ("rotary", "motor_effort"),
    ],
)
def test_control_state_parallel_modes_match_physical_actuator_state(kind, command_mode):
    cfg_fn = _linear_cfg if kind == "linear" else _rotary_cfg
    overrides = dict(
        command_mode=command_mode,
        joint_sign=[-1.0, 1.0],
        joint_position_offset=[0.1, -0.2],
    )
    joint_names = ["ankle_roll", "ankle_pitch"]
    full = _make_actuator(cfg_fn(fast=False, **overrides), joint_names=joint_names)
    fast = _make_actuator(cfg_fn(fast=True, **overrides), joint_names=joint_names)
    joint_pos = torch.tensor([[0.12, -0.07], [-0.09, 0.14]])
    joint_vel = torch.tensor([[0.03, -0.02], [-0.04, 0.01]])

    q_model = full._to_model_position(joint_pos)
    qd_model = full._to_model_velocity(joint_vel)
    if kind == "linear":
        expected_position, jacobian = full.compute_linear_kinematics(q_model)
    else:
        expected_position, jacobian = full.compute_motor_kinematics(q_model)
    expected_velocity = torch.einsum("naj,nj->na", jacobian, qd_model)

    for actuator in (full, fast):
        position, velocity = actuator.compute_control_state(joint_pos, joint_vel)
        torch.testing.assert_close(position, expected_position, atol=2.0e-6, rtol=2.0e-6)
        torch.testing.assert_close(velocity, expected_velocity, atol=2.0e-6, rtol=2.0e-6)

        position_without_velocity, velocity_without_velocity = actuator.compute_control_state(joint_pos)
        torch.testing.assert_close(position_without_velocity, expected_position, atol=2.0e-6, rtol=2.0e-6)
        assert velocity_without_velocity is None

    if command_mode == "stretch_diff":
        stretch_diff = torch.stack(
            (
                0.5 * (expected_position[:, 0] + expected_position[:, 1]),
                0.5 * (expected_position[:, 0] - expected_position[:, 1]),
            ),
            dim=-1,
        )
        assert not torch.allclose(expected_position, stretch_diff)


@pytest.mark.parametrize(
    ("kind", "command_mode"),
    [
        ("linear", "joint_position"),
        ("linear", "output_joint_position"),
        ("linear", "joint_effort"),
        ("rotary", "joint_position"),
        ("rotary", "output_joint_position"),
        ("rotary", "joint_effort"),
    ],
)
@pytest.mark.parametrize("fast", [False, True])
def test_control_state_output_modes_are_exact_articulation_state_passthrough(kind, command_mode, fast):
    cfg_fn = _linear_cfg if kind == "linear" else _rotary_cfg
    actuator = _make_actuator(
        cfg_fn(
            fast=fast,
            command_mode=command_mode,
            joint_sign=[-1.0, 1.0],
            joint_position_offset=[0.1, -0.2],
        ),
        joint_names=["ankle_roll", "ankle_pitch"],
    )
    joint_pos = torch.tensor([[0.12, -0.07], [-0.09, 0.14]])
    joint_vel = torch.tensor([[0.03, -0.02], [-0.04, 0.01]])

    position, velocity = actuator.compute_control_state(joint_pos, joint_vel)

    assert position is joint_pos
    assert velocity is joint_vel
    position_without_velocity, velocity_without_velocity = actuator.compute_control_state(joint_pos)
    assert position_without_velocity is joint_pos
    assert velocity_without_velocity is None


@pytest.mark.parametrize(
    ("kind", "command_mode"),
    [("linear", "linear_position"), ("rotary", "motor_position")],
)
def test_fast_control_state_does_not_mutate_inputs_effort_buffers_or_add_telemetry(kind, command_mode):
    cfg_fn = _linear_cfg if kind == "linear" else _rotary_cfg
    actuator = _make_actuator(cfg_fn(fast=True, command_mode=command_mode))
    joint_pos = torch.tensor([[0.12, -0.07], [-0.09, 0.14]])
    joint_vel = torch.tensor([[0.03, -0.02], [-0.04, 0.01]])
    joint_pos_before = joint_pos.clone()
    joint_vel_before = joint_vel.clone()
    computed_effort_before = actuator.computed_effort.clone()
    applied_effort_before = actuator.applied_effort.clone()

    actuator.compute_control_state(joint_pos, joint_vel)

    torch.testing.assert_close(joint_pos, joint_pos_before)
    torch.testing.assert_close(joint_vel, joint_vel_before)
    torch.testing.assert_close(actuator.computed_effort, computed_effort_before)
    torch.testing.assert_close(actuator.applied_effort, applied_effort_before)
    assert not hasattr(actuator, "actuator_positions")
    assert not hasattr(actuator, "actuator_velocities")
    assert not hasattr(actuator, "display_joint_positions")
    assert not hasattr(actuator, "jacobian_cond")


@pytest.mark.parametrize(
    "command_mode",
    ["linear_position", "stretch_diff", "joint_position", "output_joint_position", "joint_effort"],
)
@pytest.mark.parametrize("coupled", [False, True])
def test_fast_linear_control_modes_match_full_model(command_mode, coupled):
    common = dict(
        command_mode=command_mode,
        output_joint_stiffness=[12.0, 18.0],
        output_joint_damping=[1.2, 1.8],
    )
    if coupled:
        common.update(linear_stiffness=[[10.0, -3.0], [-3.0, 20.0]], linear_damping=[[1.0, 0.2], [0.2, 2.0]])
    full = _make_actuator(_linear_cfg(fast=False, **common))
    fast = _make_actuator(_linear_cfg(fast=True, **common))
    joint_pos = torch.tensor([[0.10, -0.06], [-0.08, 0.12]])
    joint_vel = torch.tensor([[0.03, -0.02], [-0.04, 0.01]])
    lengths, _ = full.compute_linear_kinematics(joint_pos)

    if command_mode == "linear_position":
        action = ArticulationActions(
            joint_positions=lengths + torch.tensor([[0.01, -0.02], [-0.01, 0.015]]),
            joint_velocities=torch.tensor([[0.02, -0.03], [-0.01, 0.04]]),
            joint_efforts=torch.tensor([[0.1, -0.2], [0.2, 0.1]]),
        )
    elif command_mode == "stretch_diff":
        action = ArticulationActions(
            joint_positions=torch.stack(
                ((lengths[:, 0] + lengths[:, 1]) * 0.5 + 0.01, (lengths[:, 0] - lengths[:, 1]) * 0.5),
                dim=-1,
            ),
            joint_velocities=torch.tensor([[0.02, -0.01], [-0.03, 0.01]]),
            joint_efforts=torch.tensor([[0.1, -0.2], [0.2, 0.1]]),
        )
    elif command_mode in ("joint_position", "output_joint_position"):
        action = ArticulationActions(
            joint_positions=joint_pos + torch.tensor([[0.02, -0.01], [-0.015, 0.025]]),
            joint_velocities=torch.tensor([[0.02, -0.01], [-0.03, 0.01]]),
            joint_efforts=torch.tensor([[0.1, -0.2], [0.2, 0.1]]),
        )
    else:
        action = ArticulationActions(joint_efforts=torch.tensor([[0.2, -0.1], [-0.15, 0.25]]))

    full_result = full.compute(_clone_action(action), joint_pos, joint_vel)
    fast_result = fast.compute(_clone_action(action), joint_pos, joint_vel)

    torch.testing.assert_close(fast_result.joint_efforts, full_result.joint_efforts, atol=2.0e-5, rtol=2.0e-5)


@pytest.mark.parametrize(
    "command_mode",
    ["motor_position", "joint_position", "output_joint_position", "motor_effort", "joint_effort"],
)
@pytest.mark.parametrize("coupled", [False, True])
def test_fast_rotary_control_modes_match_full_model(command_mode, coupled):
    common = dict(
        command_mode=command_mode,
        output_joint_stiffness=[12.0, 18.0],
        output_joint_damping=[1.2, 1.8],
    )
    if coupled:
        common.update(motor_stiffness=[[15.0, -3.0], [-3.0, 25.0]], motor_damping=[[1.5, 0.2], [0.2, 2.5]])
    full = _make_actuator(_rotary_cfg(fast=False, **common))
    fast = _make_actuator(_rotary_cfg(fast=True, **common))
    joint_pos = torch.tensor([[0.06, -0.04], [-0.05, 0.07]])
    joint_vel = torch.tensor([[0.02, -0.01], [-0.03, 0.015]])
    motor_position, _ = full.compute_motor_kinematics(joint_pos)

    if command_mode == "motor_position":
        action = ArticulationActions(
            joint_positions=motor_position + torch.tensor([[0.02, -0.01], [-0.015, 0.01]]),
            joint_velocities=torch.tensor([[0.02, -0.01], [-0.01, 0.02]]),
            joint_efforts=torch.tensor([[0.01, -0.02], [0.02, 0.01]]),
        )
    elif command_mode in ("joint_position", "output_joint_position"):
        action = ArticulationActions(
            joint_positions=joint_pos + torch.tensor([[0.015, -0.01], [-0.01, 0.02]]),
            joint_velocities=torch.tensor([[0.02, -0.01], [-0.01, 0.02]]),
            joint_efforts=torch.tensor([[0.01, -0.02], [0.02, 0.01]]),
        )
    else:
        action = ArticulationActions(joint_efforts=torch.tensor([[0.08, -0.05], [-0.06, 0.09]]))

    full_result = full.compute(_clone_action(action), joint_pos, joint_vel)
    fast_result = fast.compute(_clone_action(action), joint_pos, joint_vel)

    torch.testing.assert_close(fast_result.joint_efforts, full_result.joint_efforts, atol=2.0e-5, rtol=2.0e-5)


@pytest.mark.parametrize("kind", ["linear", "rotary"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("gain_form", ["scalar", "vector", "diagonal", "coupled", "matrix_p", "matrix_d"])
def test_pd_gain_shapes_map_branch_errors_to_limited_output_efforts(kind, fast, device, gain_form):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    stiffness, damping = {
        "scalar": (10.0, 1.0),
        "vector": ([10.0, 20.0], [1.0, 2.0]),
        "diagonal": ([[10.0, 0.0], [0.0, 20.0]], [[1.0, 0.0], [0.0, 2.0]]),
        "coupled": ([[10.0, -3.0], [-3.0, 20.0]], [[1.0, 0.2], [0.2, 2.0]]),
        "matrix_p": ([[10.0, -3.0], [-3.0, 20.0]], [1.0, 2.0]),
        "matrix_d": ([10.0, 20.0], [[1.0, 0.2], [0.2, 2.0]]),
    }[gain_form]
    prefix = "linear" if kind == "linear" else "motor"
    factory = _linear_cfg if kind == "linear" else _rotary_cfg
    cfg = factory(
        fast=fast,
        command_mode=f"{prefix}_position",
        joint_sign=[-1.0, 1.0],
        joint_position_offset=[0.02, -0.01],
        output_torque_limit=[0.07, 0.09],
        **{f"{prefix}_stiffness": stiffness, f"{prefix}_damping": damping},
    )
    actuator = cfg.class_type(cfg, joint_names=_JOINT_NAMES[::-1], joint_ids=[0, 1], num_envs=3, device=device)
    position = torch.tensor([[0.01, -0.02], [-0.03, 0.01], [0.02, 0.03]], device=device)
    velocity = torch.tensor([[0.02, -0.01], [0.04, 0.03], [-0.02, 0.01]], device=device)
    kinematics = getattr(actuator, ("_" if fast else "") + f"compute_{prefix}_kinematics")
    drive_position, jacobian = kinematics(actuator._to_model_position(position))
    drive_velocity = torch.einsum("nij,nj->ni", jacobian, actuator._to_model_velocity(velocity))
    target = drive_position + torch.tensor([[0.001, 0.0], [-0.01, 0.02], [0.4, -0.3]], device=device)
    target_velocity = drive_velocity + torch.tensor([[0.0, 0.005], [0.02, -0.01], [-0.2, 0.1]], device=device)
    feedforward = torch.tensor([[0.0, 0.0], [0.01, -0.02], [101.0, -102.0]], device=device)
    matrices = []
    for gain in (stiffness, damping):
        matrix = torch.as_tensor(gain, device=device)
        if matrix.ndim < 2:
            matrix = torch.diag(matrix.repeat(2) if matrix.ndim == 0 else matrix)
        matrices.append(matrix)
    requested = (target - drive_position) @ matrices[0].T + (target_velocity - drive_velocity) @ matrices[1].T
    requested += feedforward
    expected_model = torch.einsum("nij,ni->nj", jacobian, requested.clamp(-100.0, 100.0))
    expected = actuator._from_model_effort(expected_model)
    limits = torch.tensor([0.09, 0.07], device=device)  # Reversed physical joint order, not drive order.
    expected = torch.maximum(torch.minimum(expected, limits), -limits)
    action = ArticulationActions(joint_positions=target, joint_velocities=target_velocity, joint_efforts=feedforward)
    result = actuator.compute(action, position, velocity)
    torch.testing.assert_close(result.joint_efforts, expected, atol=2.0e-6, rtol=2.0e-5)
    torch.testing.assert_close(actuator.computed_effort, actuator._from_model_effort(expected_model))


@pytest.mark.parametrize("kind", ["linear", "rotary"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("field", ["stiffness", "damping"])
@pytest.mark.parametrize(
    "gain",
    [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.2], [0.0, 1.0]],
        [[1.0, 2.0], [2.0, 1.0]],
        [[-1.0, 0.0], [0.0, 1.0]],
        [[1.0, float("nan")], [float("nan"), 1.0]],
        [[float("inf"), 0.0], [0.0, 1.0]],
    ],
)
def test_invalid_pd_gain_matrix_is_rejected(kind, fast, field, gain):
    factory = _linear_cfg if kind == "linear" else _rotary_cfg
    name = f"{'linear' if kind == 'linear' else 'motor'}_{field}"
    with pytest.raises(ValueError, match=name):
        _make_actuator(factory(fast=fast, **{name: gain}))


@pytest.mark.parametrize("kind", ["linear", "rotary"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("gain", [[[0.0, 0.0], [0.0, 0.0]], [[1.0, -1.0], [-1.0, 1.0]]])
def test_positive_semidefinite_pd_gain_matrix_is_accepted(kind, fast, gain):
    factory = _linear_cfg if kind == "linear" else _rotary_cfg
    prefix = "linear" if kind == "linear" else "motor"
    actuator = _make_actuator(factory(fast=fast, **{f"{prefix}_stiffness": gain, f"{prefix}_damping": gain}))
    torch.testing.assert_close(getattr(actuator, f"{prefix}_stiffness"), torch.tensor(gain))
    torch.testing.assert_close(getattr(actuator, f"{prefix}_damping"), torch.tensor(gain))


@pytest.mark.parametrize("cfg_factory", [_linear_cfg, _rotary_cfg])
@pytest.mark.parametrize(
    "overrides, expected_fallback",
    [
        ({}, [False, True, True, False, False]),
        ({"jacobian_det_min": 1.0e-6}, [False, True, True, True, True]),
        ({"jacobian_cond_max": 1.0e4}, [False, True, True, True, False]),
    ],
)
def test_fast_inverse_matches_full_and_only_falls_back_for_affected_environments(
    cfg_factory, overrides, expected_fallback, monkeypatch
):
    full = _make_actuator(cfg_factory(fast=False, **overrides), num_envs=5)
    fast = _make_actuator(cfg_factory(fast=True, **overrides), num_envs=5)
    jacobian = torch.tensor(
        [
            [[2.0, 0.5], [0.25, 1.5]],
            [[1.0, 0.0], [2.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0e-9]],
            [[1.0e-4, 0.0], [0.0, 1.0e-4]],
        ]
    )
    effort = torch.tensor([[3.0, 1.0], [2.0, -4.0], [1.0, 2.0], [0.3, 0.1], [0.1, 0.2]])
    expected = full._solve_actuator_effort_from_output_effort(jacobian, effort)
    assert full._last_jacobian_is_singular.tolist() == expected_fallback
    original_pinv = torch.linalg.pinv

    def unexpected_pinv(*args, **kwargs):
        raise AssertionError("The fixed-shape 2x2 fallback must not launch an SVD.")

    monkeypatch.setattr(torch.linalg, "pinv", unexpected_pinv)
    solved = fast._solve_actuator_effort(jacobian, effort)
    assert torch.isfinite(solved).all()
    torch.testing.assert_close(solved, expected)
    reference = torch.linalg.solve_ex(jacobian.transpose(-1, -2), effort.unsqueeze(-1)).result.squeeze(-1)
    reference[expected_fallback] = (
        original_pinv(jacobian.transpose(-1, -2)[expected_fallback]) @ effort[expected_fallback].unsqueeze(-1)
    ).squeeze(-1)
    torch.testing.assert_close(solved, reference)
    assert not hasattr(fast, "_last_jacobian_is_singular")


@pytest.mark.parametrize("cfg_factory", [_linear_cfg, _rotary_cfg])
@pytest.mark.parametrize("failure", ["solver_info", "nonfinite_result"])
def test_fast_inverse_matches_full_on_solver_failure(cfg_factory, failure, monkeypatch):
    full = _make_actuator(cfg_factory(fast=False))
    fast = _make_actuator(cfg_factory(fast=True))
    jacobian = torch.tensor([[[2.0, 0.5], [0.25, 1.5]], [[1.0, 0.25], [0.5, 2.0]]])
    effort = torch.tensor([[3.0, 1.0], [2.0, -4.0]])
    original_solve = torch.linalg.solve_ex
    original_pinv = torch.linalg.pinv

    def failed_solve(*args, **kwargs):
        result = original_solve(*args, **kwargs)
        solution, info = result.result.clone(), result.info.clone()
        if failure == "solver_info":
            info[0] = 1
        else:
            solution[0] = float("nan")
        return SimpleNamespace(result=solution, info=info)

    def unexpected_pinv(*args, **kwargs):
        raise AssertionError("The fixed-shape 2x2 fallback must not launch an SVD.")

    monkeypatch.setattr(torch.linalg, "solve_ex", failed_solve)
    monkeypatch.setattr(torch.linalg, "pinv", unexpected_pinv)
    expected = full._solve_actuator_effort_from_output_effort(jacobian, effort)
    solved = fast._solve_actuator_effort(jacobian, effort)
    torch.testing.assert_close(solved, expected)
    assert torch.isfinite(solved).all()
    reference = original_solve(jacobian.transpose(-1, -2), effort.unsqueeze(-1)).result.squeeze(-1)
    reference[0] = original_pinv(jacobian[0].T) @ effort[0]
    torch.testing.assert_close(solved, reference)


@pytest.mark.parametrize("cfg_factory", [_linear_cfg, _rotary_cfg])
@pytest.mark.parametrize(
    "overrides",
    [
        {"jacobian_det_min": -1.0},
        {"jacobian_det_min": float("nan")},
        {"jacobian_det_min": float("inf")},
        {"jacobian_cond_max": 0.0},
        {"jacobian_cond_max": -1.0},
        {"jacobian_cond_max": float("nan")},
    ],
)
def test_fast_inverse_threshold_validation_matches_full(cfg_factory, overrides):
    for fast in (False, True):
        with pytest.raises(ValueError, match=next(iter(overrides))):
            _make_actuator(cfg_factory(fast=fast, **overrides))


@pytest.mark.parametrize(
    ("cfg_factory", "overrides", "message"),
    [
        (_linear_cfg, {"output_joint_names": ["ankle_pitch", "other"]}, "output_joint_names must contain the same"),
        (_linear_cfg, {"joint_axes": [[0.0, 1.0, 0.0]]}, r"Expected shape \(2, 3\)"),
        (_linear_cfg, {"joint_sign": [1.0, 0.0]}, "joint_sign must contain only"),
        (_linear_cfg, {"force_limit": [10.0, -1.0]}, "force_limit must contain non-negative"),
        (_rotary_cfg, {"crank_radius": [0.1, 0.0]}, "crank_radius must contain positive"),
        (_rotary_cfg, {"motor_sign": [1.0, 2.0]}, "motor_sign must contain only"),
        (_rotary_cfg, {"motor_torque_limit": [-1.0, 10.0]}, "motor_torque_limit must contain non-negative"),
    ],
)
def test_fast_configuration_validation_matches_full(cfg_factory, overrides, message):
    for fast in (False, True):
        with pytest.raises(ValueError, match=message):
            _make_actuator(cfg_factory(fast=fast, **overrides))


@pytest.mark.parametrize("cfg_factory", [_linear_cfg, _rotary_cfg])
def test_fast_config_rejects_removed_inverse_damping(cfg_factory):
    with pytest.raises(TypeError, match="inverse_damping"):
        cfg_factory(fast=True, inverse_damping=1.0e-4)


def test_fast_joint_mapping_and_runtime_surface():
    actuator = _make_actuator(
        _linear_cfg(
            fast=True,
            joint_sign=[-1.0, 1.0],
            joint_position_offset=[0.1, -0.2],
            output_torque_limit=[1.0, 2.0],
        ),
        joint_names=["ankle_roll", "ankle_pitch"],
    )

    torch.testing.assert_close(
        actuator._to_model_position(torch.tensor([[0.3, -0.4], [-0.2, 0.5]])),
        torch.tensor([[0.5, 0.1], [-0.4, -0.4]]),
    )
    torch.testing.assert_close(actuator.effort_limit, torch.tensor([[2.0, 1.0], [2.0, 1.0]]))
    assert hasattr(actuator, "compute_control_state")
    assert not hasattr(actuator, "compute_actuator_state")
    assert not hasattr(actuator, "get_display_joint_state")
    assert not hasattr(actuator, "jacobian_cond")
