# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402
from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import dataclasses
from unittest.mock import patch

import pytest
import torch

from isaaclab.utils.types import ArticulationActions

import isaaclab_parallel_transmission.actuators as actuators

_KINDS = ("three_bar", "four_bar", "linear", "rotary")
_NAMES = {
    "three_bar": "LinearThreeBarRevoluteActuatorCfg",
    "four_bar": "LinearFourBarRevoluteActuatorCfg",
    "linear": "DualLinearPitchRollActuatorCfg",
    "rotary": "DualRotaryCrankPitchRollActuatorCfg",
}
_GEOMETRY = {
    "three_bar": dict(
        joint_axis=[0.0, 0.0, 1.0],
        output_pivot=[0.0, 0.0, 0.0],
        actuator_mount=[0.35, -0.1, 0.0],
        driven_pin_home=[0.2, 0.0, 0.0],
        output_pin_home=[0.0, 0.15, 0.0],
    ),
    "four_bar": dict(
        joint_axis=[0.0, 0.0, 1.0],
        input_pivot=[-0.25, 0.0, 0.0],
        output_pivot=[0.25, 0.0, 0.0],
        actuator_mount=[-0.35, -0.05, 0.0],
        driven_pin_home=[-0.1, 0.2, 0.0],
        output_pin_home=[0.1, 0.2, 0.0],
    ),
    "linear": dict(
        base_anchors=[[0.4, 0.0, 0.0], [0.0, 0.4, 0.0]],
        foot_anchors=[[0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
    ),
    "rotary": dict(
        foot_anchors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        motor_centers=[[1.0, 0.5, 0.0], [-0.5, 1.0, 0.0]],
        crank_y_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        crank_z_axes=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        crank_radius=[0.1, 0.1],
        rod_length=[0.50990194, 0.50990194],
    ),
}


def _make_cfg(kind, fast=False, mode="output_joint_position", *, feedback=True, calibrated=False, delayed=False):
    count = 1 if kind in ("three_bar", "four_bar") else 2
    offset = [0.12, -0.08][:count] if calibrated else [0.0] * count
    radius = 0.025 if kind == "rotary" else 0.15
    kwargs = dict(
        joint_names_expr=["pitch", "roll"][:count],
        command_mode=mode,
        **_GEOMETRY[kind],
        joint_sign=[-1.0, 1.0][:count] if calibrated else [1.0] * count,
        joint_position_offset=offset,
        output_torque_limit=1000.0,
        output_joint_stiffness=40.0,
        output_joint_damping=3.0,
    )
    if count == 1:
        kwargs.update(output_joint_limit=[-1.0, 1.0], inverse_damping=1.0e-5)
    else:
        kwargs.update(
            output_joint_names=["pitch", "roll"],
            joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            joint_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            foot_frame_position=[0.0, 0.0, 0.0],
            pitch_limit=[-1.0, 1.0],
            roll_limit=[-1.0, 1.0],
        )
    if kind == "rotary":
        kwargs.update(motor_stiffness=120.0, motor_damping=8.0, motor_torque_limit=1000.0)
        if calibrated:
            kwargs.update(motor_sign=[-1.0, 1.0], motor_phase_offset=[0.2, -0.15])
    else:
        kwargs.update(linear_stiffness=120.0, linear_damping=8.0, force_limit=1000.0)
    if feedback:
        kwargs.update(
            feedback_mode="drive_state",
            drive_feedback=actuators.DriveFeedbackCfg(
                initial_joint_position=offset,
                joint_position_limits=[[x - radius, x + radius] for x in offset],
                position_scale=[-0.001, 0.002][:count] if calibrated else 1.0,
                position_offset=[0.3, -0.2][:count] if calibrated else 0.0,
                residual_tolerance=2.0e-7,
            ),
        )
    if delayed:
        kwargs.update(min_delay=1, max_delay=1)
    cfg_type = getattr(actuators, ("Delayed" if delayed else "") + ("Fast" if fast else "") + _NAMES[kind])
    return cfg_type(**kwargs)


def _make_actuator(cfg, *, num_envs=3, reverse=False):
    names = cfg.joint_names_expr[::-1] if reverse else cfg.joint_names_expr
    return cfg.class_type(cfg, joint_names=names, joint_ids=list(range(len(names))), num_envs=num_envs, device="cpu")


def _plant_state(actuator, q, qd):
    q_model = actuator._to_model_position(q)
    if actuator.num_joints == 1:
        position, jacobian = actuator._compute_linkage_kinematics(q_model, record=False)
        jacobian = jacobian.unsqueeze(-1)
    else:
        method = "compute_motor_kinematics" if "Rotary" in type(actuator).__name__ else "compute_linear_kinematics"
        method = method if hasattr(actuator, method) else "_" + method
        position, jacobian = getattr(actuator, method)(q_model)
    velocity = torch.einsum("naj,nj->na", jacobian, actuator._to_model_velocity(qd))
    return position, velocity, jacobian


def _sample(actuator, value=0.012):
    q = torch.linspace(-value, value, actuator._num_envs).unsqueeze(-1).expand(-1, actuator.num_joints).clone()
    if actuator.num_joints == 2:
        q[:, 1] *= -0.7
    return q, torch.full_like(q, 0.03)


def _command(actuator, kind, mode):
    q, qd = _sample(actuator, 0.008)
    if mode in ("linear_position", "motor_position", "stretch_diff"):
        q, qd, _ = _plant_state(actuator, q, qd)
        if mode == "stretch_diff":
            q = torch.stack(((q[:, 0] + q[:, 1]) / 2, (q[:, 0] - q[:, 1]) / 2), dim=-1)
            qd = torch.stack(((qd[:, 0] + qd[:, 1]) / 2, (qd[:, 0] - qd[:, 1]) / 2), dim=-1)
    return ArticulationActions(q, qd, torch.full_like(q, 0.2))


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("calibrated", [False, True])
def test_encoder_round_trip_and_velocity(kind, fast, calibrated):
    actuator = _make_actuator(_make_cfg(kind, fast, calibrated=calibrated), reverse=calibrated)
    q, qd = _sample(actuator)
    position, velocity, jacobian = _plant_state(actuator, q, qd)
    raw = actuator._drive_feedback.encode(position, velocity)
    state = actuator.estimate_from_drive_state(*raw)
    actual_q, actual_qd = actuator.get_estimated_joint_state()
    torch.testing.assert_close(actual_q, q, atol=5.0e-6, rtol=3.0e-4)
    torch.testing.assert_close(actual_qd, qd, atol=5.0e-6, rtol=3.0e-4)
    torch.testing.assert_close(state.jacobian, jacobian, atol=5.0e-5, rtol=3.0e-4)
    assert (state.residual <= actuator.cfg.drive_feedback.residual_tolerance).all()


_MODES = {
    "three_bar": ["linear_position", "linear_effort", "joint_position", "output_joint_position", "joint_effort"],
    "four_bar": ["linear_position", "linear_effort", "joint_position", "output_joint_position", "joint_effort"],
    "linear": ["linear_position", "stretch_diff", "joint_position", "output_joint_position", "joint_effort"],
    "rotary": ["motor_position", "motor_effort", "joint_position", "output_joint_position", "joint_effort"],
}


@pytest.mark.parametrize("kind,mode", [(k, m) for k in _KINDS for m in _MODES[k]])
@pytest.mark.parametrize("fast", [False, True])
def test_ideal_encoder_control_matches_original(kind, mode, fast):
    sensed = _make_actuator(_make_cfg(kind, fast, mode))
    original = _make_actuator(_make_cfg(kind, fast, mode, feedback=False))
    q, qd = _sample(sensed)
    expected = original.compute(_command(original, kind, mode), q, qd).joint_efforts.clone()
    actual = sensed.compute(_command(sensed, kind, mode), q, qd).joint_efforts
    torch.testing.assert_close(actual, expected, atol=5.0e-4, rtol=3.0e-4)


@pytest.mark.parametrize("kind,mode", [(k, m) for k in _KINDS for m in _MODES[k]])
@pytest.mark.parametrize("fast", [False, True])
def test_measured_only_controller_needs_no_prior_plant_sample(kind, mode, fast):
    producer = _make_actuator(_make_cfg(kind, fast, mode, feedback=False))
    controller = _make_actuator(_make_cfg(kind, fast, mode))
    q, qd = _sample(producer)
    position, velocity, jacobian = _plant_state(producer, q, qd)
    expected = producer.compute(_command(producer, kind, mode), q, qd).joint_efforts.clone()
    # The controller has never seen a plant sample. Stale physical telemetry must
    # not become feedback, including in output-torque conversion and command IK.
    for name, value in vars(controller).items():
        if name.startswith("_last_") and isinstance(value, torch.Tensor) and value.is_floating_point():
            value.fill_(float("nan"))
    raw = controller._drive_feedback.encode(position, velocity)
    force = controller.compute_from_drive_state(_command(producer, kind, mode), *raw)
    actual = controller._from_model_effort(torch.einsum("naj,na->nj", jacobian, force))
    torch.testing.assert_close(actual, expected, atol=5.0e-4, rtol=3.0e-4)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("fast", [False, True])
def test_independent_measurements_control_force_but_plant_maps_it(kind, fast):
    actuator = _make_actuator(_make_cfg(kind, fast))
    q, qd = _sample(actuator)
    measured_q, measured_qd = q + 0.007, qd + 0.01
    position, velocity, _ = _plant_state(actuator, measured_q, measured_qd)
    raw = actuator._drive_feedback.encode(position, velocity)
    drive_effort = actuator.compute_from_drive_state(_command(actuator, kind, "output_joint_position"), *raw)
    _, _, plant_jacobian = _plant_state(actuator, q, qd)
    expected = actuator._from_model_effort(torch.einsum("naj,na->nj", plant_jacobian, drive_effort))
    actual = actuator.compute(
        _command(actuator, kind, "output_joint_position"), q, qd, drive_position=raw[0], drive_velocity=raw[1]
    ).joint_efforts
    torch.testing.assert_close(actual, expected, atol=5.0e-4, rtol=3.0e-4)
    estimated_q, _ = actuator.get_estimated_joint_state()
    torch.testing.assert_close(estimated_q, measured_q, atol=5.0e-6, rtol=3.0e-4)
    assert not torch.allclose(estimated_q, q)
    if not fast:
        physical_position, _, _ = _plant_state(actuator, q, qd)
        torch.testing.assert_close(actuator._last_actuator_position, physical_position)


@pytest.mark.parametrize("kind", _KINDS)
def test_display_rods_follow_the_plant_not_biased_encoder_feedback(kind):
    cfg = _make_cfg(kind)
    scalar = kind in ("three_bar", "four_bar")
    if scalar:
        start, end = cfg.actuator_mount, cfg.driven_pin_home
    elif kind == "linear":
        start, end = cfg.base_anchors[0], cfg.foot_anchors[0]
    else:
        start, end = [1.0, 0.5, 0.1], cfg.foot_anchors[0]
    cfg.display_joint_targets = [
        actuators.ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["rod_yaw"] if scalar else ["rod_yaw", "rod_pitch"],
            joint_type="revolute" if scalar else "revolute_pair",
            source="rotary_rod_pose" if kind == "rotary" else "linear_rod_pose",
            actuator_index=0,
            joint_axes=[[0.0, 0.0, 1.0]] if scalar else [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            reference_line_start=start,
            reference_line_end=end,
        )
    ]
    sensed = _make_actuator(cfg)
    original = _make_actuator(cfg.replace(feedback_mode="joint_state", drive_feedback=None))
    q, qd = _sample(sensed)
    position, velocity, _ = _plant_state(sensed, q + 0.007, qd + 0.02)
    sensed.compute(ArticulationActions(q + 0.01), q, qd, drive_position=position, drive_velocity=velocity)
    original.compute(ArticulationActions(q + 0.01), q, qd)
    torch.testing.assert_close(sensed.display_joint_positions, original.display_joint_positions)
    torch.testing.assert_close(sensed.display_joint_velocities, original.display_joint_velocities)
    assert sensed.display_joint_ik_valid.all()
    assert not torch.allclose(sensed.get_estimated_joint_state()[0], q)


@pytest.mark.parametrize("kind", _KINDS)
def test_invalid_sample_faults_without_truth_fallback_and_reset_is_per_env(kind):
    actuator = _make_actuator(_make_cfg(kind, True))
    q, qd = _sample(actuator)
    actuator.refresh_drive_feedback(q, qd)
    warm_start = actuator._drive_feedback._position.clone()
    position, velocity, _ = _plant_state(actuator, q, qd)
    bad = position.clone()
    bad[1] = float("nan")
    with pytest.raises(RuntimeError, match="environments \\[1\\]"):
        actuator.compute(ArticulationActions(), q, qd, drive_position=bad, drive_velocity=velocity)
    torch.testing.assert_close(actuator._drive_feedback._position[1], warm_start[1])
    actuator.reset([1])
    torch.testing.assert_close(actuator._drive_feedback._position[1], actuator._drive_feedback.initial_position)
    torch.testing.assert_close(actuator._drive_feedback._position[[0, 2]], warm_start[[0, 2]])
    actuator.refresh_drive_feedback(q, qd)
    assert actuator._drive_feedback.state.valid.all()


@pytest.mark.parametrize("kind", _KINDS)
def test_reset_can_invalidate_an_inference_sample_outside_inference_mode(kind):
    actuator = _make_actuator(_make_cfg(kind, True))
    q, qd = _sample(actuator)
    with torch.inference_mode():
        actuator.refresh_drive_feedback(q, qd)
    actuator.reset([1])
    assert actuator._drive_feedback.state.valid.tolist() == [True, False, True]


@pytest.mark.parametrize("kind", _KINDS)
def test_default_feedback_allocates_no_estimator_or_inverse_work(kind):
    actuator = _make_actuator(_make_cfg(kind, True, feedback=False))
    assert actuator._drive_feedback is None
    q, qd = _sample(actuator)
    with patch.object(actuator, "estimate_from_drive_state", side_effect=AssertionError("estimator used")):
        actuator.compute(ArticulationActions(q), q, qd)


@pytest.mark.parametrize("kind", _KINDS)
def test_feedback_is_not_delayed_with_commands(kind):
    actuator = _make_actuator(_make_cfg(kind, True, delayed=True))
    plain = _make_actuator(_make_cfg(kind, True))
    q, qd = _sample(actuator)
    first = ArticulationActions(torch.zeros_like(q))
    actuator.compute(dataclasses.replace(first), q, qd)
    moved = q + 0.003
    actual = actuator.compute(ArticulationActions(torch.full_like(q, 0.01)), moved, qd).joint_efforts
    expected = plain.compute(dataclasses.replace(first), moved, qd).joint_efforts
    torch.testing.assert_close(actual, expected, atol=5.0e-4, rtol=3.0e-4)
    torch.testing.assert_close(actuator.get_estimated_joint_state()[0], moved, atol=5.0e-6, rtol=3.0e-4)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("fast", [False, True])
def test_measured_controller_interface_delays_only_the_command(kind, fast):
    delayed = _make_actuator(_make_cfg(kind, fast, delayed=True))
    plain = _make_actuator(_make_cfg(kind, fast))
    q, qd = _sample(delayed)
    first = ArticulationActions(torch.zeros_like(q))
    position, velocity, _ = _plant_state(delayed, q, qd)
    delayed.compute_from_drive_state(dataclasses.replace(first), position, velocity)
    moved = q + 0.003
    position, velocity, _ = _plant_state(delayed, moved, qd)
    actual = delayed.compute_from_drive_state(ArticulationActions(torch.full_like(q, 0.01)), position, velocity)
    expected = plain.compute_from_drive_state(dataclasses.replace(first), position, velocity)
    torch.testing.assert_close(actual, expected, atol=5.0e-4, rtol=3.0e-4)
    torch.testing.assert_close(delayed.get_estimated_joint_state()[0], moved, atol=5.0e-6, rtol=3.0e-4)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("fast", [False, True])
def test_friction_and_saturation_use_physical_drive_velocity(kind, fast):
    cfg = _make_cfg(kind, fast, delayed=True).replace(
        min_delay=0,
        max_delay=0,
        friction_model=actuators.TanhFrictionCfg(coulomb_effort=1.0, viscous_coefficient=0.1, activation_velocity=0.01),
    )
    if kind == "rotary":
        cfg.motor_torque_limit = 0.5
    else:
        cfg.force_limit = 0.5
    actuator = _make_actuator(cfg)
    q, qd = _sample(actuator)
    position, velocity, jacobian = _plant_state(actuator, q, qd)
    # Opposite encoder rate must affect controller damping, not physical friction.
    raw = actuator._drive_feedback.encode(position, -velocity)
    command = ArticulationActions(q + 0.02, joint_efforts=torch.full_like(q, 40.0))
    motor_effort = actuator.compute_from_drive_state(dataclasses.replace(command), *raw)
    actual = actuator.compute(
        dataclasses.replace(command), q, qd, drive_position=raw[0], drive_velocity=raw[1]
    ).joint_efforts
    loss = actuator._friction_model.compute(velocity)
    torch.testing.assert_close(actuator.friction_effort, loss)
    torch.testing.assert_close(actuator.motor_effort, motor_effort)
    assert (motor_effort.abs() <= 0.5).all()
    expected = actuator._from_model_effort(torch.einsum("naj,na->nj", jacobian, motor_effort - loss))
    torch.testing.assert_close(actual, expected, atol=5.0e-5, rtol=3.0e-4)
    assert (loss * velocity >= 0.0).all()  # The loss cannot inject mechanical energy.


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("mode", ["drive_position", "joint_position", "output_joint_position"])
def test_pd_reacts_to_backdriven_output_motion(kind, mode):
    if mode == "drive_position":
        mode = "motor_position" if kind == "rotary" else "linear_position"
    actuator = _make_actuator(_make_cfg(kind, True, mode))
    home = torch.zeros(actuator._num_envs, actuator.num_joints)
    drive_home, _, _ = _plant_state(actuator, home, home)
    command = drive_home if mode in ("motor_position", "linear_position") else home
    at_rest = actuator.compute(ArticulationActions(command), home, home).joint_efforts.clone()
    displacement = torch.full_like(home, 0.003)
    response = actuator.compute(ArticulationActions(command), displacement, displacement * 0.1).joint_efforts
    torch.testing.assert_close(at_rest, torch.zeros_like(at_rest), atol=1.0e-5, rtol=0)
    assert ((response * displacement).sum(dim=-1) < 0.0).all()


@pytest.mark.parametrize("kind", _KINDS)
def test_effort_mode_does_not_introduce_a_pd_backdrive_response(kind):
    actuator = _make_actuator(_make_cfg(kind, True, "joint_effort"))
    q, qd = _sample(actuator)
    torque = torch.full_like(q, 0.2)
    for position in (q, q + 0.003):
        actual = actuator.compute(ArticulationActions(joint_efforts=torque), position, qd).joint_efforts
        torch.testing.assert_close(actual, torque, atol=5.0e-5, rtol=5.0e-4)


@pytest.mark.parametrize("kind", ["three_bar", "four_bar", "rotary"])
def test_direct_effort_command_is_unchanged_by_backdrive(kind):
    mode = "motor_effort" if kind == "rotary" else "linear_effort"
    actuator = _make_actuator(_make_cfg(kind, True, mode))
    q, qd = _sample(actuator)
    command = torch.full_like(q, 0.2)
    for position in (q, q + 0.003):
        drive_position, velocity, _ = _plant_state(actuator, position, qd)
        raw = actuator._drive_feedback.encode(drive_position, velocity)
        effort = actuator.compute_from_drive_state(ArticulationActions(joint_efforts=command), *raw)
        torch.testing.assert_close(effort, command)


@pytest.mark.parametrize("kind", _KINDS)
def test_inverse_velocity_and_jacobian_match_finite_differences(kind):
    actuator = _make_actuator(_make_cfg(kind, True))
    q, qd = _sample(actuator)
    position, velocity, jacobian = _plant_state(actuator, q, qd)
    epsilon = 1.0e-4
    for joint in range(actuator.num_joints):
        delta = torch.zeros_like(q)
        delta[:, joint] = epsilon
        plus, _, _ = _plant_state(actuator, q + delta, qd)
        minus, _, _ = _plant_state(actuator, q - delta, qd)
        torch.testing.assert_close((plus - minus) / (2 * epsilon), jacobian[:, :, joint], atol=0.002, rtol=0.004)
    raw = actuator._drive_feedback.encode(position, velocity)
    state = actuator.estimate_from_drive_state(*raw)
    power_joint = (state.joint_velocity * torch.einsum("naj,na->nj", state.jacobian, position)).sum(dim=-1)
    power_drive = (velocity * position).sum(dim=-1)
    torch.testing.assert_close(power_joint, power_drive, atol=1.0e-6, rtol=1.0e-5)


@pytest.mark.parametrize("kind", _KINDS)
def test_unreachable_measurements_fault_and_never_replace_warm_start(kind):
    actuator = _make_actuator(_make_cfg(kind, True))
    q, qd = _sample(actuator)
    position, velocity, _ = _plant_state(actuator, q, qd)
    saved = actuator._drive_feedback._position.clone()
    bad = position + (20.0 if kind != "rotary" else 1.0)
    with pytest.raises(RuntimeError, match="reconstruction failed"):
        actuator.estimate_from_drive_state(bad, velocity)
    torch.testing.assert_close(actuator._drive_feedback._position, saved)


@pytest.mark.parametrize("kind,limits", [("three_bar", [-0.6, 0.3]), ("four_bar", [-0.25, 0.25])])
def test_scalar_branch_crossing_is_rejected_at_startup(kind, limits):
    cfg = _make_cfg(kind, True)
    cfg.drive_feedback.joint_position_limits = [limits]  # Crosses a length extremum.
    with pytest.raises(ValueError, match="non-singular assembly branch"):
        _make_actuator(cfg)


def test_coupled_singular_geometry_is_rejected_at_startup():
    cfg = _make_cfg("linear", True)
    cfg.base_anchors = [cfg.base_anchors[0]] * 2
    cfg.foot_anchors = [cfg.foot_anchors[0]] * 2
    with pytest.raises(ValueError, match="home pose is singular"):
        _make_actuator(cfg)


def test_iteration_exhaustion_is_a_fault_not_a_truth_fallback():
    cfg = _make_cfg("four_bar", True)
    cfg.drive_feedback.max_iterations = 1
    cfg.drive_feedback.residual_tolerance = 1.0e-8
    actuator = _make_actuator(cfg)
    q, qd = _sample(actuator, 0.14)
    with pytest.raises(RuntimeError, match="reconstruction failed"):
        actuator.compute(ArticulationActions(), q, qd)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_iterations", 0),
        ("max_iterations", 1.5),
        ("jacobian_min", 0),
        ("residual_tolerance", float("nan")),
        ("joint_step_limit", -1),
        ("position_scale", 0.0),
        ("position_offset", float("inf")),
        ("initial_joint_position", [2.0]),
        ("joint_position_limits", [[0.1, -0.1]]),
    ],
)
def test_invalid_feedback_configuration_is_rejected(field, value):
    cfg = _make_cfg("three_bar", True)
    setattr(cfg.drive_feedback, field, value)
    with pytest.raises(ValueError):
        _make_actuator(cfg)
