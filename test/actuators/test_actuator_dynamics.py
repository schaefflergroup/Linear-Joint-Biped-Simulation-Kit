# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Delay/friction contracts on synthetic linkages, without an external robot USD."""

import tensordict  # noqa: F401  # Load the environment's C++ runtime before Kit on Windows.

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

from dataclasses import fields

import pytest
import torch

import isaaclab.actuators as upstream_actuators
from isaaclab.utils.types import ArticulationActions

import isaaclab_parallel_transmission.actuators as actuators

_KINDS = {
    "three_bar": "LinearThreeBarRevoluteActuator",
    "four_bar": "LinearFourBarRevoluteActuator",
    "linear": "DualLinearPitchRollActuator",
    "rotary": "DualRotaryCrankPitchRollActuator",
}
_MODE_CASES = [
    (kind, mode)
    for kind in _KINDS
    for mode in (
        ["linear_position", "linear_effort", "joint_position", "output_joint_position", "joint_effort"]
        if kind in ("three_bar", "four_bar")
        else ["linear_position", "stretch_diff", "joint_position", "output_joint_position", "joint_effort"]
        if kind == "linear"
        else ["motor_position", "motor_effort", "joint_position", "output_joint_position", "joint_effort"]
    )
]


def _transmission_cfg(kind, fast=False, delayed=True, mode="output_joint_position", **overrides):
    name = ("Delayed" if delayed else "") + ("Fast" if fast else "") + _KINDS[kind] + "Cfg"
    common = dict(command_mode=mode, output_joint_stiffness=40.0, output_joint_damping=3.0)
    if kind in ("three_bar", "four_bar"):
        geometry = dict(
            joint_axis=[0.0, 0.0, 1.0],
            output_pivot=[0.0, 0.0, 0.0],
            actuator_mount=[0.35, -0.1, 0.0],
            driven_pin_home=[0.2, 0.0, 0.0],
            output_pin_home=[0.0, 0.15, 0.0],
        )
        if kind == "four_bar":
            geometry.update(
                input_pivot=[-0.25, 0.0, 0.0],
                output_pivot=[0.25, 0.0, 0.0],
                actuator_mount=[-0.35, -0.05, 0.0],
                driven_pin_home=[-0.1, 0.2, 0.0],
                output_pin_home=[0.1, 0.2, 0.0],
            )
        common.update(
            joint_names_expr=["output"],
            output_joint_limit=[-1.0, 1.0],
            length_limit=[0.0, 2.0],
            force_limit=100.0,
            linear_stiffness=120.0,
            linear_damping=8.0,
            **geometry,
        )
    else:
        common.update(
            joint_names_expr=["pitch", "roll"],
            output_joint_names=["pitch", "roll"],
            joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            joint_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            foot_frame_position=[0.0, 0.0, 0.0],
        )
        if kind == "linear":
            common.update(
                base_anchors=[[0.4, 0.0, 0.0], [0.0, 0.4, 0.0]],
                foot_anchors=[[0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
                length_limit=[[0.0, 2.0], [0.0, 2.0]],
                force_limit=[100.0, 100.0],
                linear_stiffness=[10.0, 20.0],
                linear_damping=[1.0, 2.0],
            )
        else:
            common.update(
                foot_anchors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                motor_centers=[[1.0, 0.5, 0.0], [-0.5, 1.0, 0.0]],
                crank_y_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                crank_z_axes=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                crank_radius=[0.1, 0.1],
                rod_length=[0.50990194, 0.50990194],
                motor_torque_limit=[100.0, 100.0],
                motor_stiffness=[15.0, 25.0],
                motor_damping=[1.5, 2.5],
            )
    return getattr(actuators, name)(**common).replace(**overrides)


def _make_actuator(cfg, num_envs=3, device="cpu", joint_names=None):
    names = cfg.joint_names_expr if joint_names is None else joint_names
    actuator = cfg.class_type(
        cfg, joint_names=names, joint_ids=list(range(len(names))), num_envs=num_envs, device=device
    )
    actuator.reset(torch.arange(num_envs, device=device))
    return actuator


def _pd_cfg(implicit=True, **kwargs):
    cls = actuators.DelayedImplicitActuatorCfg if implicit else upstream_actuators.DelayedPDActuatorCfg
    return cls(joint_names_expr=["joint"], stiffness=10.0, damping=2.0, effort_limit_sim=1000.0, **kwargs)


def _action(value, shape):
    return ArticulationActions(
        joint_positions=torch.full(shape, 0.2 + value * 0.01),
        joint_velocities=torch.full(shape, value * 0.1),
        joint_efforts=torch.full(shape, value * 0.3),
    )


@pytest.mark.parametrize("implicit", [True, False])
def test_pd_delay_uses_current_feedback_and_synchronized_channels(implicit):
    actuator = _make_actuator(_pd_cfg(implicit, min_delay=2, max_delay=2))
    actuator.reset(torch.arange(3))
    for step in range(7):
        position = torch.full((3, 1), step * 0.04)
        velocity = torch.full((3, 1), step * 0.2)
        expected = _action(max(step - 2, 0), position.shape)
        result = actuator.compute(_action(step, position.shape), position, velocity)
        effort = 10.0 * (expected.joint_positions - position) + 2.0 * (expected.joint_velocities - velocity)
        effort += expected.joint_efforts
        torch.testing.assert_close(actuator.computed_effort, effort)
        if implicit:
            torch.testing.assert_close(result.joint_positions, expected.joint_positions)
            torch.testing.assert_close(result.joint_velocities, expected.joint_velocities)
            torch.testing.assert_close(result.joint_efforts, expected.joint_efforts)
            assert actuator.is_implicit_model
        else:
            torch.testing.assert_close(result.joint_efforts, effort)


@pytest.mark.parametrize("kind,mode", _MODE_CASES)
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize("zero_friction", [False, True])
def test_transmission_delay_matches_original_at_current_state(kind, mode, fast, delay, zero_friction):
    cfg = _transmission_cfg(
        kind,
        fast,
        mode=mode,
        min_delay=delay,
        max_delay=delay,
        friction_model=actuators.TanhFrictionCfg() if zero_friction else None,
    )
    actuator = _make_actuator(cfg)
    original_cfg = _transmission_cfg(kind, fast, delayed=False, mode=mode)
    original = _make_actuator(original_cfg)
    assert issubclass(cfg.class_type, original_cfg.class_type)
    assert "min_delay" not in {field.name for field in fields(original_cfg)}
    shape = (3, actuator.num_joints)
    for step in range(5):
        position = torch.full(shape, 0.02 + step * 0.01)
        velocity = torch.full(shape, 0.01 + step * 0.03)
        expected = original.compute(_action(max(step - delay, 0), shape), position, velocity)
        actual = actuator.compute(_action(step, shape), position, velocity)
        torch.testing.assert_close(actual.joint_efforts, expected.joint_efforts, atol=1e-6, rtol=1e-6)
        assert actual.joint_positions is None and actual.joint_velocities is None
    if not fast:
        torch.testing.assert_close(actuator.actuator_positions, original.actuator_positions)
        torch.testing.assert_close(actuator.display_joint_positions, original.display_joint_positions)
    else:
        assert not hasattr(actuator, "display_joint_positions")


def test_random_delay_and_partial_reset_leave_other_histories_intact():
    torch.manual_seed(42)
    actuator = _make_actuator(_pd_cfg(min_delay=1, max_delay=3), num_envs=32)
    previous_lags = actuator.command_delay_steps.clone()
    assert set(previous_lags.tolist()) == {1, 2, 3}
    zero = torch.zeros(32, 1)
    for step in range(5):
        result = actuator.compute(_action(step, zero.shape), zero, zero)
        expected_steps = (step - previous_lags).clamp_min(0)
        torch.testing.assert_close(result.joint_positions[:, 0], 0.2 + expected_steps * 0.01)
    ids = torch.tensor([1, 5, 9])
    actuator.reset(ids)
    untouched = torch.ones(32, dtype=torch.bool)
    untouched[ids] = False
    torch.testing.assert_close(actuator.command_delay_steps[untouched], previous_lags[untouched])
    result = actuator.compute(_action(5, zero.shape), zero, zero)
    torch.testing.assert_close(result.joint_positions[ids], torch.full((3, 1), 0.25))
    expected = 0.2 + (5 - previous_lags[untouched]) * 0.01
    torch.testing.assert_close(result.joint_positions[untouched, 0], expected)


@pytest.mark.parametrize("indices", [None, slice(None), slice(1, 3), [], [0, 2], torch.tensor([1])])
def test_delay_reset_accepts_environment_selectors(indices):
    actuator = _make_actuator(_pd_cfg(min_delay=2, max_delay=2))
    zero = torch.zeros(3, 1)
    actuator.compute(_action(0, zero.shape), zero, zero)
    actuator.reset(indices)
    result = actuator.compute(_action(9, zero.shape), zero, zero)
    expected = torch.full_like(zero, 0.2)
    expected[slice(None) if indices is None else indices] = 0.29
    torch.testing.assert_close(result.joint_positions, expected)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("fast", [False, True])
def test_optional_commands_and_state_queries_do_not_replay_or_advance_delay(kind, fast):
    actuator = _make_actuator(_transmission_cfg(kind, fast, min_delay=2, max_delay=2))
    zero = torch.zeros(3, actuator.num_joints)
    actuator.compute(_action(0, zero.shape), zero, zero)
    counts = actuator.positions_delay_buffer._circular_buffer.current_length.clone()
    for _ in range(4):
        actuator.compute_control_state(zero, zero)
        if not fast:
            actuator.compute_actuator_state(zero, zero)
    torch.testing.assert_close(actuator.positions_delay_buffer._circular_buffer.current_length, counts)
    result = actuator.compute(ArticulationActions(), zero, zero)
    torch.testing.assert_close(result.joint_efforts, zero)
    # Re-enabling an omitted channel warms from the new command, never an old target.
    current = actuator.compute(_action(7, zero.shape), zero, zero)
    original = _make_actuator(_transmission_cfg(kind, fast, delayed=False))
    expected = original.compute(_action(7, zero.shape), zero, zero)
    torch.testing.assert_close(current.joint_efforts, expected.joint_efforts)


@pytest.mark.parametrize("minimum,maximum", [(-1, 2), (3, 2), (0, 1.5), (False, 2)])
def test_invalid_delay_configuration_rejected(minimum, maximum):
    with pytest.raises(ValueError, match="delay"):
        _make_actuator(_pd_cfg(min_delay=minimum, max_delay=maximum))


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("fast", [False, True])
def test_delayed_config_legacy_exports(kind, fast):
    cfg = _transmission_cfg(kind, fast)
    original_cfg = _transmission_cfg(kind, fast, delayed=False)
    assert cfg.class_type.__module__ == original_cfg.class_type.__module__
    assert getattr(actuators, type(cfg).__name__) is type(cfg)
    cfg.validate()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tanh_friction_matches_reference_is_odd_and_dissipative(device, dtype):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    cfg = actuators.TanhFrictionCfg(
        coulomb_effort=[2.0, 3.0], viscous_coefficient=[0.25, 0.5], activation_velocity=[0.01, 0.02]
    )
    model = actuators.TanhFrictionModel(cfg, 2, device)
    velocity = torch.tensor([[0.0, 0.0], [-0.001, 0.001], [-4.0, 2.0]], device=device, dtype=dtype)
    loss = model.compute(velocity)
    expected = (
        torch.tensor(cfg.coulomb_effort, device=device)
        * torch.tanh(velocity / torch.tensor(cfg.activation_velocity, device=device))
        + torch.tensor(cfg.viscous_coefficient, device=device) * velocity
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(model.compute(-velocity), -loss)
    assert torch.equal(loss[0], torch.zeros_like(loss[0]))
    assert torch.all(-loss * velocity <= 0.0)
    assert loss.dtype == dtype and loss.device == velocity.device


@pytest.mark.parametrize(
    "field,value",
    [
        ("coulomb_effort", -1.0),
        ("coulomb_effort", float("nan")),
        ("viscous_coefficient", -0.1),
        ("viscous_coefficient", float("inf")),
        ("activation_velocity", 0.0),
        ("activation_velocity", -0.01),
        ("activation_velocity", float("nan")),
        ("coulomb_effort", [1.0, 2.0, 3.0]),
        ("viscous_coefficient", [[1.0, 2.0]]),
    ],
)
def test_invalid_friction_parameters_rejected(field, value):
    cfg = actuators.TanhFrictionCfg().replace(**{field: value})
    with pytest.raises(ValueError, match=field):
        actuators.TanhFrictionModel(cfg, 2, "cpu")


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize(
    "friction",
    [
        None,
        actuators.TanhFrictionCfg(),
        actuators.TanhFrictionCfg(coulomb_effort=2.0, viscous_coefficient=0.5, activation_velocity=0.01),
    ],
)
def test_pd_friction_uses_current_velocity_after_motor_limit(implicit, delay, friction):
    cls = actuators.DelayedFrictionImplicitActuatorCfg if implicit else actuators.DelayedFrictionPDActuatorCfg
    cfg = cls(
        joint_names_expr=["joint"],
        stiffness=10.0,
        damping=2.0,
        effort_limit=1.0,
        effort_limit_sim=1.0,
        min_delay=delay,
        max_delay=delay,
        friction_model=friction,
    )
    actuator = _make_actuator(cfg)
    original_cfg = _pd_cfg(implicit, min_delay=delay, max_delay=delay).replace(effort_limit=1.0, effort_limit_sim=1.0)
    original = _make_actuator(original_cfg)
    zero = torch.zeros(3, 1)
    for step in range(6):
        velocity = torch.tensor([[step * 0.2], [-step * 0.3], [0.0]])
        reference = original.compute(_action(step, zero.shape), zero, velocity)
        result = actuator.compute(_action(step, zero.shape), zero, velocity)
        loss = (
            torch.zeros_like(velocity)
            if friction is None
            else friction.coulomb_effort * torch.tanh(velocity / friction.activation_velocity)
            + friction.viscous_coefficient * velocity
        )
        torch.testing.assert_close(actuator.computed_effort, original.computed_effort)
        torch.testing.assert_close(actuator.motor_effort, original.applied_effort)
        torch.testing.assert_close(actuator.friction_effort, loss)
        torch.testing.assert_close(actuator.applied_effort, original.applied_effort - loss)
        assert torch.all(actuator.motor_effort.abs() <= 1.0)
        if implicit:
            torch.testing.assert_close(result.joint_positions, reference.joint_positions)
            torch.testing.assert_close(result.joint_velocities, reference.joint_velocities)
            torch.testing.assert_close(result.joint_efforts, reference.joint_efforts - loss)
        else:
            torch.testing.assert_close(result.joint_efforts, original.applied_effort - loss)
            assert result.joint_positions is None and result.joint_velocities is None
    if friction is not None and friction.coulomb_effort > 0:
        assert actuator.applied_effort.abs().max() > 1.0  # Passive loss is not an active motor torque.


def _drive_jacobian(actuator, kind, fast, position):
    model_position = actuator._to_model_position(position)
    if kind in ("three_bar", "four_bar"):
        return actuator._compute_linkage_kinematics(model_position, record=False)[1].unsqueeze(-1)
    name = "compute_linear_kinematics" if kind == "linear" else "compute_motor_kinematics"
    return getattr(actuator, ("_" if fast else "") + name)(model_position)[1]


@pytest.mark.parametrize("kind,mode", _MODE_CASES)
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("delay", [0, 2])
def test_transmission_friction_maps_drive_losses_with_current_jacobian(kind, mode, fast, delay, monkeypatch):
    scalar = kind in ("three_bar", "four_bar")
    friction = actuators.TanhFrictionCfg(
        coulomb_effort=2.0 if scalar else [2.0, 3.0],
        viscous_coefficient=0.5 if scalar else [0.5, 0.75],
        activation_velocity=0.02,
    )
    mapping = dict(
        joint_sign=-1.0 if scalar else [-1.0, 1.0],
        joint_position_offset=0.1 if scalar else [0.1, -0.07],
        effort_limit=0.07,
    )
    if kind == "rotary":
        mapping["motor_sign"] = [-1.0, 1.0]
    cfg = _transmission_cfg(kind, fast, mode=mode, min_delay=delay, max_delay=delay, friction_model=friction, **mapping)
    names = None if scalar else ["roll", "pitch"]  # Friction coefficients must still follow drive order.
    actuator = _make_actuator(cfg, joint_names=names)
    original = _make_actuator(_transmission_cfg(kind, fast, delayed=False, mode=mode, **mapping), joint_names=names)
    captured = {}

    def capture_motor(effort, velocity):
        captured["effort"] = effort.clone()
        captured["velocity"] = velocity.clone()
        return effort

    monkeypatch.setattr(original, "_apply_actuator_friction", capture_motor)
    shape = (3, actuator.num_joints)
    for step in range(4):
        position = torch.full(shape, 0.02 + step * 0.01)
        velocity = torch.tensor([[0.4], [-0.7], [0.0]]).expand(shape) * (step + 1)
        original.compute(_action(max(step - delay, 0), shape), position, velocity)
        result = actuator.compute(_action(step, shape), position, velocity)
        jacobian = _drive_jacobian(original, kind, fast, position)
        drive_velocity = torch.einsum("naj,nj->na", jacobian, original._to_model_velocity(velocity))
        loss = torch.as_tensor(friction.coulomb_effort) * torch.tanh(drive_velocity / friction.activation_velocity)
        loss += torch.as_tensor(friction.viscous_coefficient) * drive_velocity
        torch.testing.assert_close(captured["velocity"], drive_velocity)
        torch.testing.assert_close(actuator.motor_effort, captured["effort"])
        torch.testing.assert_close(actuator.friction_effort, loss)
        torch.testing.assert_close(actuator.net_effort, captured["effort"] - loss)
        expected_model = torch.einsum("naj,na->nj", jacobian, captured["effort"] - loss)
        expected = original._clip_effort(original._from_model_effort(expected_model))
        torch.testing.assert_close(result.joint_efforts, expected, atol=2e-6, rtol=2e-6)
        assert torch.all(result.joint_efforts.abs() <= 0.07)
        assert torch.all(-loss * drive_velocity <= 0.0)
        output_loss = original._from_model_effort(torch.einsum("naj,na->nj", jacobian, -loss))
        torch.testing.assert_close((output_loss * velocity).sum(-1), (-loss * drive_velocity).sum(-1))
    if fast:
        assert not hasattr(actuator, "display_joint_positions")


@pytest.mark.parametrize("kind,mode", _MODE_CASES)
def test_delayed_friction_transmission_full_fast_parity(kind, mode):
    options = dict(
        mode=mode,
        min_delay=2,
        max_delay=2,
        friction_model=actuators.TanhFrictionCfg(coulomb_effort=2.0, viscous_coefficient=0.5),
    )
    full = _make_actuator(_transmission_cfg(kind, **options))
    fast = _make_actuator(_transmission_cfg(kind, fast=True, **options))
    shape = (3, full.num_joints)
    for step in range(4):
        position = torch.full(shape, 0.02 + step * 0.01)
        velocity = torch.full(shape, 0.4 + step * 0.02)
        expected = full.compute(_action(step, shape), position, velocity)
        actual = fast.compute(_action(step, shape), position, velocity)
        torch.testing.assert_close(actual.joint_efforts, expected.joint_efforts, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(fast.friction_effort, full.friction_effort, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", ["linear", "rotary"])
@pytest.mark.parametrize("fast", [False, True])
def test_coupled_pd_delays_commands_but_uses_current_feedback_and_friction(kind, fast):
    prefix = "linear" if kind == "linear" else "motor"
    options = {
        f"{prefix}_stiffness": [[10.0, -3.0], [-3.0, 20.0]],
        f"{prefix}_damping": [[1.0, 0.2], [0.2, 2.0]],
    }
    cfg = _transmission_cfg(kind, fast, mode=f"{prefix}_position", **options)
    original = _make_actuator(_transmission_cfg(kind, fast, delayed=False, mode=f"{prefix}_position", **options))
    actuator = _make_actuator(
        cfg.replace(
            min_delay=2,
            max_delay=2,
            friction_model=actuators.TanhFrictionCfg(coulomb_effort=2.0, viscous_coefficient=0.5),
        )
    )
    for step in range(5):
        position = torch.full((3, 2), 0.02 + step * 0.01)
        velocity = torch.tensor([[0.02, -0.01], [-0.04, 0.03], [0.0, 0.0]]) * (step + 1)
        original.compute(_action(max(step - 2, 0), position.shape), position, velocity)
        result = actuator.compute(_action(step, position.shape), position, velocity)
        jacobian = _drive_jacobian(original, kind, fast, position)
        drive_velocity = torch.einsum("nij,nj->ni", jacobian, original._to_model_velocity(velocity))
        loss = 2.0 * torch.tanh(drive_velocity / 0.01) + 0.5 * drive_velocity
        expected = original.computed_effort - original._from_model_effort(torch.einsum("nij,ni->nj", jacobian, loss))
        torch.testing.assert_close(actuator.friction_effort, loss)
        torch.testing.assert_close(result.joint_efforts, original._clip_effort(expected), atol=1.0e-5, rtol=1.0e-5)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("fast", [False, True])
def test_friction_partial_reset_preserves_other_environments_and_input_tensors(kind, fast):
    cfg = _transmission_cfg(
        kind,
        fast,
        min_delay=2,
        max_delay=2,
        friction_model=actuators.TanhFrictionCfg(coulomb_effort=1.0, viscous_coefficient=0.5),
    )
    actuator = _make_actuator(cfg)
    zero = torch.zeros(3, actuator.num_joints)
    command = _action(1, zero.shape)
    inputs = [command.joint_positions, command.joint_velocities, command.joint_efforts]
    snapshots = [tensor.clone() for tensor in inputs]
    actuator.compute(command, zero, torch.ones_like(zero))
    telemetry = {name: getattr(actuator, name).clone() for name in ("motor_effort", "friction_effort", "net_effort")}
    actuator.compute_control_state(zero, zero)
    if not fast:
        actuator.compute_actuator_state(zero, zero)
    for name, previous in telemetry.items():
        torch.testing.assert_close(getattr(actuator, name), previous)
    actuator.reset(torch.tensor([1]))
    for name, previous in telemetry.items():
        current = getattr(actuator, name)
        torch.testing.assert_close(current[[0, 2]], previous[[0, 2]])
        assert torch.count_nonzero(current[1]) == 0
    for value, previous in zip(inputs, snapshots):
        torch.testing.assert_close(value, previous)


def test_software_friction_does_not_silently_replace_physx_friction(caplog):
    cfg = actuators.DelayedFrictionImplicitActuatorCfg(
        joint_names_expr=["joint"],
        stiffness=10.0,
        damping=1.0,
        friction=0.2,
        friction_model=actuators.TanhFrictionCfg(coulomb_effort=1.0),
    )
    actuator = _make_actuator(cfg)
    torch.testing.assert_close(actuator.friction, torch.full((3, 1), 0.2))
    assert "both software friction and PhysX joint friction" in caplog.text
    assert actuators.DelayedImplicitActuator.__bases__ == (upstream_actuators.ImplicitActuator,)
