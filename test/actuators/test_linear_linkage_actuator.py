# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

"""Rest of imports follows."""

import math

import pytest
import torch

import isaaclab.actuators as upstream_actuators
from isaaclab.utils.types import ArticulationActions

import isaaclab_parallel_transmission.actuators as actuators
from isaaclab_parallel_transmission.actuators import (
    FastLinearFourBarRevoluteActuator,
    FastLinearFourBarRevoluteActuatorCfg,
    FastLinearThreeBarRevoluteActuator,
    FastLinearThreeBarRevoluteActuatorCfg,
    LinearFourBarRevoluteActuator,
    LinearFourBarRevoluteActuatorCfg,
    LinearThreeBarRevoluteActuator,
    LinearThreeBarRevoluteActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
)

_JOINT_NAME = "output_joint"
_JOINT_NAMES = [_JOINT_NAME]
_THREE_BAR_GEOMETRY = {
    "joint_axis": [0.0, 0.0, 1.0],
    "output_pivot": [0.0, 0.0, 0.0],
    "actuator_mount": [0.35, -0.1, 0.0],
    "driven_pin_home": [0.2, 0.0, 0.0],
    "output_pin_home": [0.0, 0.15, 0.0],
}
_FOUR_BAR_GEOMETRY = {
    "joint_axis": [0.0, 0.0, 1.0],
    "input_pivot": [-0.25, 0.0, 0.0],
    "output_pivot": [0.25, 0.0, 0.0],
    "actuator_mount": [-0.35, -0.05, 0.0],
    "driven_pin_home": [-0.1, 0.2, 0.0],
    "output_pin_home": [0.1, 0.2, 0.0],
}


def _make_cfg(topology: str, *, fast: bool, command_mode: str = "linear_position", **overrides):
    geometry = _THREE_BAR_GEOMETRY if topology == "three_bar" else _FOUR_BAR_GEOMETRY
    cfg_types = {
        ("three_bar", False): LinearThreeBarRevoluteActuatorCfg,
        ("three_bar", True): FastLinearThreeBarRevoluteActuatorCfg,
        ("four_bar", False): LinearFourBarRevoluteActuatorCfg,
        ("four_bar", True): FastLinearFourBarRevoluteActuatorCfg,
    }
    kwargs = {
        "joint_names_expr": _JOINT_NAMES,
        "command_mode": command_mode,
        **geometry,
        "output_joint_limit": [-1.0, 1.0],
        "output_torque_limit": 500.0,
        "length_limit": [0.0, 2.0],
        "linear_velocity_limit": 10.0,
        "force_limit": 1000.0,
        "linear_stiffness": 120.0,
        "linear_damping": 8.0,
        "output_joint_stiffness": 40.0,
        "output_joint_damping": 3.0,
        "inverse_damping": 1.0e-5,
    }
    if not fast:
        kwargs.update(
            transmission_root_link="root",
            output_link_name="output",
            output_joint_name=_JOINT_NAME,
            display_ik_warning_interval=1,
        )
    return cfg_types[(topology, fast)](**kwargs).replace(**overrides)


def _make_actuator(cfg, *, num_envs: int = 3):
    return cfg.class_type(
        cfg,
        joint_names=_JOINT_NAMES,
        joint_ids=torch.tensor([0]),
        num_envs=num_envs,
        device="cpu",
    )


def _clone_action(action: ArticulationActions) -> ArticulationActions:
    return ArticulationActions(
        joint_positions=None if action.joint_positions is None else action.joint_positions.clone(),
        joint_velocities=None if action.joint_velocities is None else action.joint_velocities.clone(),
        joint_efforts=None if action.joint_efforts is None else action.joint_efforts.clone(),
    )


@pytest.mark.parametrize("name", [name for name in dir(actuators) if name.endswith("Cfg")])
def test_actuator_config_exports_use_project_namespace_and_upstream_base(name):
    cfg_type = getattr(actuators, name)
    assert cfg_type.__module__.startswith("isaaclab_parallel_transmission.actuators.")
    if cfg_type not in (
        ParallelTransmissionDisplayJointTargetCfg,
        actuators.TanhFrictionCfg,
        actuators.DriveFeedbackCfg,
    ):
        assert issubclass(cfg_type, upstream_actuators.ActuatorBaseCfg)


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("fast", [False, True])
def test_output_joint_limit_converts_to_physical_sim_limit(topology, fast):
    actuator = _make_actuator(
        _make_cfg(
            topology,
            fast=fast,
            output_joint_limit=[-0.3, 0.8],
            joint_sign=-1.0,
            joint_position_offset=0.2,
        )
    )

    expected = torch.tensor([[-0.6, 0.5]])
    torch.testing.assert_close(actuator.joint_position_limit_overrides_sim, expected)


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
def test_linkage_jacobian_matches_finite_difference(topology):
    actuator = _make_actuator(_make_cfg(topology, fast=False, command_mode="linear_effort"))
    joint_pos = torch.tensor([[-0.12], [0.0], [0.16]])
    joint_vel = torch.zeros_like(joint_pos)

    _, _, jacobian = actuator.compute_actuator_state(joint_pos, joint_vel)
    epsilon = 1.0e-4
    length_plus, _, _ = actuator.compute_actuator_state(joint_pos + epsilon, joint_vel)
    length_minus, _, _ = actuator.compute_actuator_state(joint_pos - epsilon, joint_vel)
    finite_difference = (length_plus - length_minus) / (2.0 * epsilon)

    torch.testing.assert_close(jacobian, finite_difference, atol=3.0e-4, rtol=3.0e-3)


def test_three_bar_keeps_driven_and_output_pins_on_one_bell_crank():
    actuator = _make_actuator(_make_cfg("three_bar", fast=False, command_mode="linear_effort"))
    joint_pos = torch.tensor([[-0.4], [0.0], [0.35]])
    actuator.compute_actuator_state(joint_pos, torch.zeros_like(joint_pos))

    pivot = torch.tensor(_THREE_BAR_GEOMETRY["output_pivot"])
    axis = torch.tensor(_THREE_BAR_GEOMETRY["joint_axis"])
    driven_arm = actuator.driven_pin_positions - pivot
    output_arm = actuator.output_pin_positions - pivot
    home_driven_arm = torch.tensor(_THREE_BAR_GEOMETRY["driven_pin_home"]) - pivot
    home_output_arm = torch.tensor(_THREE_BAR_GEOMETRY["output_pin_home"]) - pivot

    expected_dot = torch.dot(home_driven_arm, home_output_arm)
    expected_cross = torch.dot(torch.cross(home_driven_arm, home_output_arm, dim=-1), axis)
    torch.testing.assert_close(torch.linalg.vector_norm(driven_arm, dim=-1), torch.full((3,), 0.2))
    torch.testing.assert_close(torch.linalg.vector_norm(output_arm, dim=-1), torch.full((3,), 0.15))
    torch.testing.assert_close(torch.sum(driven_arm * output_arm, dim=-1), expected_dot.expand(3))
    torch.testing.assert_close(
        torch.sum(torch.cross(driven_arm, output_arm, dim=-1) * axis, dim=-1),
        expected_cross.expand(3),
    )
    assert actuator.driven_to_output_angle == pytest.approx(math.pi / 2.0)


def test_four_bar_preserves_both_circle_constraints_on_home_branch():
    actuator = _make_actuator(_make_cfg("four_bar", fast=False, command_mode="linear_effort"))
    joint_pos = torch.tensor([[-0.12], [0.0], [0.16]])
    actuator.compute_actuator_state(joint_pos, torch.zeros_like(joint_pos))

    input_pivot = torch.tensor(_FOUR_BAR_GEOMETRY["input_pivot"])
    output_pivot = torch.tensor(_FOUR_BAR_GEOMETRY["output_pivot"])
    driven_home = torch.tensor(_FOUR_BAR_GEOMETRY["driven_pin_home"])
    output_home = torch.tensor(_FOUR_BAR_GEOMETRY["output_pin_home"])
    expected_input = torch.linalg.vector_norm(driven_home - input_pivot).expand(3)
    expected_coupler = torch.linalg.vector_norm(output_home - driven_home).expand(3)
    expected_output = torch.linalg.vector_norm(output_home - output_pivot).expand(3)

    torch.testing.assert_close(
        torch.linalg.vector_norm(actuator.driven_pin_positions - input_pivot, dim=-1), expected_input
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(actuator.output_pin_positions - actuator.driven_pin_positions, dim=-1),
        expected_coupler,
    )
    torch.testing.assert_close(
        torch.linalg.vector_norm(actuator.output_pin_positions - output_pivot, dim=-1), expected_output
    )
    assert not torch.any(actuator.closure_unreachable)
    assert not torch.any(actuator.toggle_is_singular)


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("joint_sign", [-1.0, 1.0])
def test_linear_force_obeys_virtual_work_and_joint_coordinate_mapping(topology, joint_sign):
    actuator = _make_actuator(
        _make_cfg(
            topology,
            fast=False,
            command_mode="linear_effort",
            joint_sign=joint_sign,
            joint_position_offset=0.23,
        )
    )
    joint_pos = torch.tensor([[-0.08], [0.02], [0.11]])
    joint_vel = torch.zeros_like(joint_pos)
    force = torch.tensor([[11.0], [-7.0], [4.5]])
    _, _, jacobian = actuator.compute_actuator_state(joint_pos, joint_vel)

    result = actuator.compute(
        ArticulationActions(joint_efforts=force.clone()),
        joint_pos,
        joint_vel,
    )

    expected_physical_effort = joint_sign * jacobian * force
    torch.testing.assert_close(result.joint_efforts, expected_physical_effort)


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("inverse_damping", [1.0e-4, 1.0e-3])
def test_scalar_effort_inverse_regularizes_zero_and_small_leverage(topology, fast, dtype, inverse_damping):
    jacobian = torch.tensor([[0.2], [-0.2], [1.0e-5], [-1.0e-5], [0.0], [-0.0], [1.0e-9]], dtype=dtype)
    output_effort = torch.tensor([[3.0], [-2.0], [0.1], [0.2], [5.0], [-5.0], [-0.1]], dtype=dtype)
    actuator = _make_actuator(_make_cfg(topology, fast=fast, inverse_damping=inverse_damping), num_envs=len(jacobian))

    force = actuator._inverse_output_effort(jacobian, output_effort)
    expected = jacobian * output_effort / (jacobian.square() + inverse_damping**2)

    assert torch.isfinite(force).all()
    torch.testing.assert_close(force, expected)
    assert torch.equal(force[4:6], torch.zeros_like(force[4:6]))
    assert (force.abs() <= output_effort.abs() / (2.0 * inverse_damping)).all()
    assert ((jacobian * force).abs() <= output_effort.abs()).all()


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("command_mode", ["joint_effort", "output_joint_position"])
@pytest.mark.parametrize("joint_sign", [-1.0, 1.0])
@pytest.mark.parametrize("force_limit", [0.01, 1000.0])
def test_output_modes_regularize_then_limit_force_near_zero_leverage(fast, command_mode, joint_sign, force_limit):
    actuator = _make_actuator(
        _make_cfg(
            "three_bar",
            fast=fast,
            command_mode=command_mode,
            actuator_mount=[0.4, 0.0, 0.0],
            joint_sign=joint_sign,
            joint_position_offset=0.27,
            inverse_damping=1.0e-3,
            force_limit=force_limit,
        ),
        num_envs=4,
    )
    joint_pos = torch.tensor([[-1.0e-6], [0.0], [1.0e-6], [0.1]], dtype=torch.float64)
    joint_vel = torch.zeros_like(joint_pos)
    output_effort = torch.full_like(joint_pos, 1.0e-3)
    _, jacobian = actuator._compute_linkage_kinematics(actuator._to_model_position(joint_pos), record=False)

    result = actuator.compute(
        ArticulationActions(
            joint_positions=joint_pos.clone() if command_mode == "output_joint_position" else None,
            joint_efforts=output_effort.clone(),
        ),
        joint_pos,
        joint_vel,
    )

    # Regularization reduces requested torque near dead center; force limits still apply afterward.
    damped_effort = output_effort * jacobian.square() / (jacobian.square() + actuator.cfg.inverse_damping**2)
    expected = torch.minimum(damped_effort, jacobian.abs() * actuator.force_limit)
    assert torch.isfinite(result.joint_efforts).all()
    torch.testing.assert_close(result.joint_efforts, expected, atol=1.0e-10, rtol=1.0e-5)
    assert result.joint_efforts[1].item() == 0.0


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize(
    "command_mode",
    ["linear_position", "linear_effort", "joint_position", "output_joint_position", "joint_effort"],
)
def test_fast_and_full_models_match_effort_and_control_state(topology, command_mode):
    overrides = {"joint_sign": -1.0, "joint_position_offset": 0.2}
    full = _make_actuator(_make_cfg(topology, fast=False, command_mode=command_mode, **overrides))
    fast = _make_actuator(_make_cfg(topology, fast=True, command_mode=command_mode, **overrides))
    joint_pos = torch.tensor([[-0.1], [0.03], [0.14]])
    joint_vel = torch.tensor([[0.2], [-0.15], [0.05]])

    full_position, full_velocity = full.compute_control_state(joint_pos, joint_vel)
    fast_position, fast_velocity = fast.compute_control_state(joint_pos, joint_vel)
    torch.testing.assert_close(fast_position, full_position)
    torch.testing.assert_close(fast_velocity, full_velocity)

    if command_mode in ("linear_position", "linear_effort"):
        length_command = full_position + torch.tensor([[0.01], [-0.015], [0.02]])
        action = ArticulationActions(
            joint_positions=length_command if command_mode == "linear_position" else None,
            joint_velocities=torch.tensor([[0.1], [0.0], [-0.2]]) if command_mode == "linear_position" else None,
            joint_efforts=torch.tensor([[3.0], [-2.0], [1.0]]),
        )
    else:
        action = ArticulationActions(
            joint_positions=(joint_pos + 0.05) if command_mode != "joint_effort" else None,
            joint_velocities=torch.tensor([[0.1], [0.0], [-0.1]]) if command_mode != "joint_effort" else None,
            joint_efforts=torch.tensor([[3.0], [-2.0], [1.0]]),
        )

    full_result = full.compute(_clone_action(action), joint_pos, joint_vel)
    fast_result = fast.compute(_clone_action(action), joint_pos, joint_vel)
    torch.testing.assert_close(fast_result.joint_efforts, full_result.joint_efforts)
    torch.testing.assert_close(fast.computed_effort, full.computed_effort)
    torch.testing.assert_close(fast.applied_effort, full.applied_effort)

    if command_mode in ("joint_position", "output_joint_position", "joint_effort"):
        assert full_position is joint_pos
        assert full_velocity is joint_vel
        assert fast_position is joint_pos
        assert fast_velocity is joint_vel


@pytest.mark.parametrize(
    ("topology", "full_type", "fast_type"),
    [
        ("three_bar", LinearThreeBarRevoluteActuator, FastLinearThreeBarRevoluteActuator),
        ("four_bar", LinearFourBarRevoluteActuator, FastLinearFourBarRevoluteActuator),
    ],
)
def test_fast_configs_exclude_display_and_retained_telemetry(topology, full_type, fast_type):
    full_cfg = _make_cfg(topology, fast=False)
    fast_cfg = _make_cfg(topology, fast=True)
    fast = _make_actuator(fast_cfg)

    assert full_cfg.class_type is full_type
    assert fast_cfg.class_type is fast_type
    assert full_cfg.inverse_damping == fast_cfg.inverse_damping
    assert fast._inverse_damping_squared == fast_cfg.inverse_damping**2
    assert not hasattr(fast_cfg, "display_joint_targets")
    assert not hasattr(fast_cfg, "output_joint_prim_path")
    assert not hasattr(fast, "actuator_positions")
    assert not hasattr(fast, "transmission_jacobian")
    assert not hasattr(fast, "get_display_joint_state")


def test_full_model_display_target_preserves_arbitrary_scale_and_zero_offset():
    display_target = ParallelTransmissionDisplayJointTargetCfg(
        joint_names=["display_prismatic"],
        joint_type="prismatic",
        source="linear_length",
        actuator_index=0,
        position_scale=-1.7,
        position_offset=0.42,
    )
    actuator = _make_actuator(_make_cfg("three_bar", fast=False, display_joint_targets=[display_target]))
    joint_pos = torch.tensor([[-0.2], [0.0], [0.25]])
    joint_vel = torch.tensor([[0.1], [-0.05], [0.2]])

    length, length_rate, _ = actuator.compute_actuator_state(joint_pos, joint_vel)
    names, display_position, display_velocity = actuator.get_display_joint_state()

    assert names == ["display_prismatic"]
    torch.testing.assert_close(display_position, -1.7 * length + 0.42)
    torch.testing.assert_close(display_velocity, -1.7 * length_rate)


def _make_linkage_rod_targets(topology, *, reference_angle=0.0, axis_sign=1.0):
    geometry = _THREE_BAR_GEOMETRY if topology == "three_bar" else _FOUR_BAR_GEOMETRY
    starts = (
        geometry["actuator_mount"],
        geometry.get("input_pivot", geometry["output_pivot"]),
        geometry["output_pin_home"],
    )
    sources = ("linear_rod_pose", "input_rocker_pose", "coupler_rod_pose")
    targets = []
    for index, (start, source) in enumerate(zip(starts, sources)):
        dx, dy, dz = [end - origin for end, origin in zip(geometry["driven_pin_home"], start)]
        reference_end = [
            start[0] + math.cos(reference_angle) * dx - math.sin(reference_angle) * dy,
            start[1] + math.sin(reference_angle) * dx + math.cos(reference_angle) * dy,
            start[2] + dz,
        ]
        targets.append(
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=[f"display_{index}"],
                joint_type="revolute",
                source=source,
                joint_axes=[[0.0, 0.0, axis_sign]],
                reference_line_start=start,
                reference_line_end=reference_end,
                position_scale=-1.2,
                position_offset=0.35,
                joint_position_limits=[[-4.0, 4.0]],
            )
        )
    return targets


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("axis_sign", [-1.0, 1.0])
@pytest.mark.parametrize("joint_mapping", [(1.0, 0.0), (-1.0, 0.27)])
def test_rod_display_uses_reference_pose_and_parent_relative_angles(topology, axis_sign, joint_mapping):
    targets = _make_linkage_rod_targets(topology, reference_angle=0.19, axis_sign=axis_sign)
    actuator = _make_actuator(
        _make_cfg(
            topology,
            fast=False,
            joint_sign=joint_mapping[0],
            joint_position_offset=joint_mapping[1],
            display_joint_targets=targets,
        )
    )
    joint_pos = torch.tensor([[-0.12], [0.0], [0.16]])
    actuator.compute_actuator_state(joint_pos, torch.zeros_like(joint_pos))
    names, positions, velocities = actuator.get_display_joint_state()
    assert names == [f"display_{index}" for index in range(3)]
    assert actuator.display_joint_ik_valid.all()
    torch.testing.assert_close(velocities, torch.zeros_like(positions))

    for index, target in enumerate(targets):
        reference = torch.tensor(target.reference_line_end) - torch.tensor(target.reference_line_start)
        raw_angle = (positions[:, index] - target.position_offset) / target.position_scale
        # A/P have a fixed parent; the joint at C is carried by the output rocker.
        physical_angle = axis_sign * raw_angle + (joint_pos[:, 0] if index == 2 else 0.0)
        displayed_line = torch.stack(
            (
                torch.cos(physical_angle) * reference[0] - torch.sin(physical_angle) * reference[1],
                torch.sin(physical_angle) * reference[0] + torch.cos(physical_angle) * reference[1],
                torch.zeros_like(physical_angle),
            ),
            dim=-1,
        )
        start = actuator.output_pin_positions if index == 2 else torch.tensor(target.reference_line_start)
        actual_line = actuator.driven_pin_positions - start
        torch.testing.assert_close(
            torch.nn.functional.normalize(displayed_line, dim=-1),
            torch.nn.functional.normalize(actual_line, dim=-1),
            atol=2.0e-6,
            rtol=1.0e-5,
        )
    expected_home = 0.35 + 1.2 * axis_sign * 0.19
    torch.testing.assert_close(positions[1], torch.full((3,), expected_home))


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
def test_rod_display_velocities_match_finite_difference(topology):
    targets = _make_linkage_rod_targets(topology, reference_angle=-0.23, axis_sign=-1.0)
    actuator = _make_actuator(
        _make_cfg(topology, fast=False, joint_sign=-1.0, joint_position_offset=0.3, display_joint_targets=targets)
    )
    joint_pos = torch.tensor([[-0.12], [0.0], [0.16]], dtype=torch.float64)
    joint_vel = torch.tensor([[0.2], [-0.1], [0.3]], dtype=torch.float64)
    actuator.compute_actuator_state(joint_pos, joint_vel)
    velocity = actuator.display_joint_velocities.clone()
    epsilon = 1.0e-5
    actuator.compute_actuator_state(joint_pos + epsilon * joint_vel)
    plus = actuator.display_joint_positions.clone()
    actuator.compute_actuator_state(joint_pos - epsilon * joint_vel)
    minus = actuator.display_joint_positions.clone()
    torch.testing.assert_close(velocity, (plus - minus) / (2.0 * epsilon), atol=1.0e-7, rtol=1.0e-6)
    torch.testing.assert_close(actuator.display_joint_velocities, torch.zeros_like(velocity))
    if topology == "three_bar":
        # B and C are on the same bell-crank: no relative angular velocity at C.
        torch.testing.assert_close(velocity[:, 2], torch.zeros_like(velocity[:, 2]), atol=1.0e-7, rtol=0.0)


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
def test_rod_display_is_invariant_to_rigid_root_frame_change(topology):
    targets = _make_linkage_rod_targets(topology, reference_angle=0.13, axis_sign=-1.0)
    cfg = _make_cfg(topology, fast=False, display_joint_targets=targets)
    reference = _make_actuator(cfg)
    rotation = torch.tensor([[1.0, -2.0, 2.0], [2.0, 2.0, 1.0], [-2.0, 1.0, 2.0]]) / 3.0
    translation = torch.tensor([0.4, -0.3, 0.2])

    def transform_point(value):
        return (rotation @ torch.tensor(value) + translation).tolist()

    geometry = _THREE_BAR_GEOMETRY if topology == "three_bar" else _FOUR_BAR_GEOMETRY
    transformed = {name: transform_point(value) for name, value in geometry.items() if name != "joint_axis"}
    transformed["joint_axis"] = (rotation @ torch.tensor(geometry["joint_axis"])).tolist()
    transformed["display_joint_targets"] = [
        target.replace(
            joint_axes=[(rotation @ torch.tensor(target.joint_axes[0])).tolist()],
            reference_line_start=transform_point(target.reference_line_start),
            reference_line_end=transform_point(target.reference_line_end),
        )
        for target in targets
    ]
    actuator = _make_actuator(cfg.replace(**transformed))
    joint_pos = torch.tensor([[-0.12], [0.0], [0.16]])
    joint_vel = torch.tensor([[0.2], [-0.1], [0.3]])
    reference.compute_actuator_state(joint_pos, joint_vel)
    actuator.compute_actuator_state(joint_pos, joint_vel)
    assert actuator.display_joint_ik_valid.all()
    torch.testing.assert_close(
        actuator.display_joint_positions, reference.display_joint_positions, atol=5.0e-6, rtol=3.0e-5
    )
    torch.testing.assert_close(
        actuator.display_joint_velocities, reference.display_joint_velocities, atol=5.0e-6, rtol=3.0e-5
    )


def test_rod_display_remains_valid_at_zero_transmission_leverage():
    actuator = _make_actuator(
        _make_cfg(
            "three_bar",
            fast=False,
            actuator_mount=[0.4, 0.0, 0.0],
            display_joint_targets=_make_linkage_rod_targets("three_bar"),
        )
    )
    actuator.compute_actuator_state(torch.zeros(3, 1), torch.ones(3, 1))
    assert actuator.jacobian_is_singular.all()
    assert actuator.display_joint_ik_valid.all()
    assert torch.isfinite(actuator.display_joint_velocities).all()


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
def test_rod_display_records_actual_state_not_joint_position_command(topology):
    targets = _make_linkage_rod_targets(topology)
    targets.append(
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["extension"], source="linear_length", position_offset=-0.2
        )
    )
    actuator = _make_actuator(
        _make_cfg(topology, fast=False, command_mode="joint_position", display_joint_targets=targets)
    )
    joint_pos = torch.tensor([[-0.1], [0.0], [0.1]])
    joint_vel = torch.full_like(joint_pos, 0.2)
    length, _, _ = actuator.compute_actuator_state(joint_pos, joint_vel)
    expected = actuator.display_joint_positions.clone()
    expected_velocity = actuator.display_joint_velocities.clone()
    action = ArticulationActions(joint_positions=joint_pos + 0.2)
    reference = _make_actuator(actuator.cfg.replace(display_joint_targets=None))
    expected_effort = reference.compute(_clone_action(action), joint_pos, joint_vel).joint_efforts
    result = actuator.compute(action, joint_pos, joint_vel)
    torch.testing.assert_close(result.joint_efforts, expected_effort)
    torch.testing.assert_close(actuator.display_joint_positions, expected)
    torch.testing.assert_close(actuator.display_joint_velocities, expected_velocity)
    torch.testing.assert_close(expected[:, -1:], length - 0.2)


def test_rod_display_unwraps_inside_authored_limits_and_resets_selected_envs():
    target = _make_linkage_rod_targets("three_bar")[1].replace(
        position_scale=-1.5, position_offset=0.4, joint_position_limits=[[-5.3, -3.35]]
    )
    actuator = _make_actuator(_make_cfg("three_bar", fast=False, display_joint_targets=[target]))
    joint_pos = torch.full((3, 1), 3.1)
    actuator.compute_actuator_state(joint_pos, torch.ones_like(joint_pos))
    actuator.compute_actuator_state(joint_pos + 0.1, torch.ones_like(joint_pos))
    torch.testing.assert_close(actuator.display_joint_positions, torch.full((3, 1), -1.5 * 3.2 + 0.4))
    assert actuator.display_joint_ik_valid.all()
    previous = actuator.display_joint_positions.clone()
    actuator.reset([1])
    torch.testing.assert_close(actuator.display_joint_positions[[0, 2]], previous[[0, 2]])
    assert not actuator.display_joint_ik_valid[1].any()
    assert actuator.display_joint_ik_valid[[0, 2]].all()
    assert actuator.display_joint_velocities[1].item() == 0.0
    limits = torch.tensor(target.joint_position_limits)
    assert limits[0, 0] <= actuator.display_joint_positions[1, 0] <= limits[0, 1]


def test_rod_display_holds_last_valid_pose_for_unreachable_and_toggle_geometry():
    actuator = _make_actuator(
        _make_cfg("four_bar", fast=False, display_joint_targets=_make_linkage_rod_targets("four_bar"))
    )
    zeros = torch.zeros(3, 1)
    actuator.compute_actuator_state(zeros, zeros)
    previous = actuator.display_joint_positions.clone()
    toggle_angle = math.atan2(-0.8, -0.6) + math.acos(-0.44)
    invalid = torch.tensor([[math.pi], [toggle_angle], [0.1]])
    with pytest.warns(UserWarning, match="display"):
        actuator.compute_actuator_state(invalid, torch.ones_like(invalid))
    torch.testing.assert_close(actuator.display_joint_positions[:2], previous[:2])
    torch.testing.assert_close(actuator.display_joint_velocities[:2], torch.zeros(2, 3))
    assert not actuator.display_joint_ik_valid[:2].any()
    assert actuator.display_joint_ik_valid[2].all()


def test_rod_display_holds_pose_when_no_equivalent_angle_is_within_limits():
    target = _make_linkage_rod_targets("three_bar")[1].replace(
        position_scale=1.0, position_offset=0.0, joint_position_limits=[[-0.1, 0.1]]
    )
    actuator = _make_actuator(_make_cfg("three_bar", fast=False, display_joint_targets=[target]))
    actuator.compute_actuator_state(torch.zeros(3, 1))
    with pytest.warns(UserWarning, match="display"):
        actuator.compute_actuator_state(torch.full((3, 1), 0.4), torch.ones(3, 1))
    torch.testing.assert_close(actuator.display_joint_positions, torch.zeros(3, 1))
    torch.testing.assert_close(actuator.display_joint_velocities, torch.zeros(3, 1))
    assert not actuator.display_joint_ik_valid.any()


def test_rod_display_suppresses_outward_velocity_at_limits_with_negative_scale():
    target = _make_linkage_rod_targets("three_bar")[1].replace(
        position_scale=-1.5, position_offset=0.4, joint_position_limits=[[0.25, 0.55]]
    )
    actuator = _make_actuator(_make_cfg("three_bar", fast=False, display_joint_targets=[target]))
    actuator.compute_actuator_state(torch.tensor([[0.1], [-0.1], [0.1]]), torch.tensor([[0.2], [-0.3], [-0.2]]))
    assert actuator.display_joint_ik_valid.all()
    torch.testing.assert_close(actuator.display_joint_velocities, torch.tensor([[0.0], [0.0], [0.3]]))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"joint_type": "prismatic"}, "revolute"),
        ({"joint_axes": None}, "joint_axes"),
        ({"joint_axes": [[1.0, 0.0, 0.0]]}, "parallel"),
        ({"reference_line_end": None}, "reference_line"),
        ({"reference_line_end": _THREE_BAR_GEOMETRY["actuator_mount"]}, "non-zero"),
        ({"position_scale": 0.0}, "position_scale"),
        ({"position_offset": float("nan")}, "position_offset"),
        ({"joint_position_limits": [[0.0, float("inf")]]}, "finite"),
    ],
)
def test_rod_display_rejects_invalid_configuration(overrides, message):
    target = _make_linkage_rod_targets("three_bar")[0].replace(**overrides)
    with pytest.raises(ValueError, match=message):
        _make_actuator(_make_cfg("three_bar", fast=False, display_joint_targets=[target]))


@pytest.mark.parametrize("command_mode", ["linear_effort", "joint_effort", "output_joint_position"])
def test_four_bar_unreachable_and_toggle_states_fail_closed(command_mode):
    full = _make_actuator(_make_cfg("four_bar", fast=False, command_mode=command_mode), num_envs=2)
    fast = _make_actuator(_make_cfg("four_bar", fast=True, command_mode=command_mode), num_envs=2)
    toggle_angle = math.atan2(-0.8, -0.6) + math.acos(-0.44)
    joint_pos = torch.tensor([[math.pi], [toggle_angle]])
    joint_vel = torch.zeros_like(joint_pos)

    _, _, jacobian = full.compute_actuator_state(joint_pos, joint_vel)
    assert full.closure_unreachable[0]
    assert full.toggle_is_singular[1]
    assert not full.closure_unreachable[1]
    assert torch.all(jacobian == 0.0)

    force = torch.full_like(joint_pos, 500.0)
    full_result = full.compute(ArticulationActions(joint_efforts=force.clone()), joint_pos, joint_vel)
    fast_result = fast.compute(ArticulationActions(joint_efforts=force.clone()), joint_pos, joint_vel)
    torch.testing.assert_close(full_result.joint_efforts, torch.zeros_like(joint_pos))
    torch.testing.assert_close(fast_result.joint_efforts, torch.zeros_like(joint_pos))


def test_four_bar_rejects_zero_home_center_distance():
    cfg = _make_cfg(
        "four_bar",
        fast=True,
        output_pin_home=_FOUR_BAR_GEOMETRY["input_pivot"],
    )

    with pytest.raises(ValueError, match="output_pin_home must differ from input_pivot"):
        _make_actuator(cfg)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"inverse_damping": float("nan")}, "inverse_damping must be finite and non-negative"),
        ({"inverse_damping": float("inf")}, "inverse_damping must be finite and non-negative"),
        (
            {"constraint_denominator_min": float("nan")},
            "constraint_denominator_min must be finite and positive",
        ),
        (
            {"constraint_denominator_min": float("inf")},
            "constraint_denominator_min must be finite and positive",
        ),
    ],
)
def test_linkage_rejects_nonfinite_inverse_thresholds(fast, overrides, match):
    with pytest.raises(ValueError, match=match):
        _make_actuator(_make_cfg("three_bar", fast=fast, **overrides))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_full_linkage_rejects_nonfinite_jacobian_threshold(value):
    with pytest.raises(ValueError, match="jacobian_abs_min must be finite and non-negative"):
        _make_actuator(_make_cfg("three_bar", fast=False, jacobian_abs_min=value))
