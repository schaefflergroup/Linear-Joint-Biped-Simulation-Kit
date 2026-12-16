# Copyright (c) 2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.app import AppLauncher

HEADLESS = True

simulation_app = AppLauncher(headless=HEADLESS).app

"""Rest of imports follows"""

import warnings

import pytest
import torch

from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuator,
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuator,
    DualRotaryCrankPitchRollActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
)
from isaaclab_parallel_transmission.actuators.actuator_parallel_transmission import (
    _DisplayJointWarnings,
    _matrix_2x2_diagnostics,
    _matrix_2x2_terms,
    _solve_2x2_effort,
)


def _make_linear_cfg(**kwargs) -> DualLinearPitchRollActuatorCfg:
    cfg = DualLinearPitchRollActuatorCfg(
        joint_names_expr=["ankle_pitch", "ankle_roll"],
        output_joint_names=["ankle_pitch", "ankle_roll"],
        joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        joint_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        foot_frame_position=[0.0, 0.0, 0.0],
        base_anchors=[[0.4, 0.0, 0.0], [0.0, 0.4, 0.0]],
        foot_anchors=[[0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        linear_stiffness=[10.0, 20.0],
        linear_damping=[1.0, 2.0],
        display_ik_warning_interval=1,
    )
    return cfg.replace(**kwargs)


def _make_linear_actuator(
    cfg: DualLinearPitchRollActuatorCfg | None = None,
    joint_names: list[str] | None = None,
) -> DualLinearPitchRollActuator:
    cfg = _make_linear_cfg() if cfg is None else cfg
    return cfg.class_type(
        cfg,
        joint_names=["ankle_pitch", "ankle_roll"] if joint_names is None else joint_names,
        joint_ids=torch.tensor([0, 1]),
        num_envs=2,
        device="cpu",
    )


def _make_rotary_cfg(**kwargs) -> DualRotaryCrankPitchRollActuatorCfg:
    cfg = DualRotaryCrankPitchRollActuatorCfg(
        joint_names_expr=["ankle_pitch", "ankle_roll"],
        output_joint_names=["ankle_pitch", "ankle_roll"],
        joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        joint_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        foot_frame_position=[0.0, 0.0, 0.0],
        foot_anchors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        motor_centers=[[1.0, 0.5, 0.0], [-0.5, 1.0, 0.0]],
        crank_y_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        crank_z_axes=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        crank_radius=[0.1, 0.1],
        rod_length=[0.50990194, 0.50990194],
        motor_stiffness=[15.0, 25.0],
        motor_damping=[1.5, 2.5],
        display_ik_warning_interval=1,
    )
    return cfg.replace(**kwargs)


def _make_rotary_actuator(cfg: DualRotaryCrankPitchRollActuatorCfg | None = None) -> DualRotaryCrankPitchRollActuator:
    cfg = _make_rotary_cfg() if cfg is None else cfg
    return cfg.class_type(
        cfg,
        joint_names=["ankle_pitch", "ankle_roll"],
        joint_ids=torch.tensor([0, 1]),
        num_envs=2,
        device="cpu",
    )


def _rotate_vector(axis: torch.Tensor, angle: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    axis = axis.to(device=vector.device, dtype=vector.dtype).reshape(1, 3)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    axis = axis.expand_as(vector)
    sin = torch.sin(angle).unsqueeze(-1)
    cos = torch.cos(angle).unsqueeze(-1)
    return (
        vector * cos
        + torch.cross(axis, vector, dim=-1) * sin
        + axis * torch.sum(axis * vector, dim=-1, keepdim=True) * (1.0 - cos)
    )


def _revolute_pair_direction(
    reference_line_start: list[float],
    reference_line_end: list[float],
    joint_axes: list[list[float]],
    joint_pos: torch.Tensor,
) -> torch.Tensor:
    reference_start = torch.tensor(reference_line_start, device=joint_pos.device, dtype=joint_pos.dtype)
    reference_end = torch.tensor(reference_line_end, device=joint_pos.device, dtype=joint_pos.dtype)
    reference_direction = reference_end - reference_start
    reference_direction = reference_direction / reference_direction.norm().clamp_min(1.0e-8)
    axes = torch.tensor(joint_axes, device=joint_pos.device, dtype=joint_pos.dtype)
    direction_after_second_joint = _rotate_vector(
        axes[1], joint_pos[:, 1], reference_direction.expand(joint_pos.shape[0], 3)
    )
    return _rotate_vector(axes[0], joint_pos[:, 0], direction_after_second_joint)


def _make_display_target(
    actuator: DualLinearPitchRollActuator,
    reference_direction: torch.Tensor,
    joint_axes: torch.Tensor,
    joint_position_limits: torch.Tensor | None = None,
):
    return actuator._make_display_joint_target(
        ParallelTransmissionDisplayJointTargetCfg(
            joint_names=["aim_0", "aim_1"],
            joint_type="revolute_pair",
            source="linear_rod_pose",
            reference_line_start=[0.0, 0.0, 0.0],
            reference_line_end=reference_direction.tolist(),
            joint_axes=joint_axes.tolist(),
            joint_position_limits=None if joint_position_limits is None else joint_position_limits.tolist(),
        )
    )


def test_parallel_transmission_exports():
    assert _make_linear_cfg().class_type is DualLinearPitchRollActuator
    assert _make_rotary_cfg().class_type is DualRotaryCrankPitchRollActuator


def test_joint_coordinate_mapping_respects_sign_offset_and_group_reordering():
    actuator = _make_linear_actuator(
        _make_linear_cfg(
            joint_sign=[-1.0, 1.0],
            joint_position_offset=[0.1, -0.2],
            output_joint_names=["ankle_pitch", "ankle_roll"],
        ),
        joint_names=["ankle_roll", "ankle_pitch"],
    )

    joint_pos = torch.tensor([[0.3, -0.4], [-0.2, 0.5]])
    joint_vel = torch.tensor([[1.0, 2.0], [-3.0, 4.0]])
    joint_effort = torch.tensor([[5.0, -6.0], [7.0, -8.0]])
    model_effort = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    torch.testing.assert_close(
        actuator._to_model_position(joint_pos),
        torch.tensor([[0.5, 0.1], [-0.4, -0.4]]),
    )
    torch.testing.assert_close(
        actuator._to_model_velocity(joint_vel),
        torch.tensor([[-2.0, 1.0], [-4.0, -3.0]]),
    )
    torch.testing.assert_close(
        actuator._to_model_effort(joint_effort),
        torch.tensor([[6.0, 5.0], [8.0, 7.0]]),
    )
    torch.testing.assert_close(
        actuator._from_model_effort(model_effort),
        torch.tensor([[2.0, -1.0], [4.0, -3.0]]),
    )


def test_output_position_limits_convert_to_physical_group_order():
    actuator = _make_linear_actuator(
        _make_linear_cfg(
            joint_sign=[-1.0, 1.0],
            joint_position_offset=[0.2, -0.1],
            pitch_limit=(-float("inf"), 0.8),
            roll_limit=(-0.5, float("inf")),
        ),
        joint_names=["ankle_roll", "ankle_pitch"],
    )

    expected = torch.tensor([[-0.4, float("inf")], [-0.6, float("inf")]])
    torch.testing.assert_close(actuator.joint_position_limit_overrides_sim, expected)
    assert actuator.model_joint_names == ("ankle_pitch", "ankle_roll")
    torch.testing.assert_close(
        actuator.joint_position_limit_overrides_sim_by_name["ankle_pitch"],
        torch.tensor([-0.6, float("inf")]),
    )
    torch.testing.assert_close(
        actuator.joint_position_limit_overrides_sim_by_name["ankle_roll"],
        torch.tensor([-0.4, float("inf")]),
    )


def test_output_torque_limit_reorders_with_group_joints():
    actuator = _make_linear_actuator(
        _make_linear_cfg(output_torque_limit=[1.0, 2.0]),
        joint_names=["ankle_roll", "ankle_pitch"],
    )

    expected = torch.tensor([[2.0, 1.0], [2.0, 1.0]])
    torch.testing.assert_close(actuator.effort_limit, expected)


def test_parallel_transmission_inherited_joint_gains_are_ignored():
    with pytest.warns(UserWarning, match="stiffness/damping are ignored"):
        actuator = _make_linear_actuator(
            _make_linear_cfg(
                stiffness=[1.0, 2.0],
                damping={"ankle_pitch": 3.0, "ankle_roll": 4.0},
            )
        )

    torch.testing.assert_close(actuator.stiffness, torch.zeros_like(actuator.stiffness))
    torch.testing.assert_close(actuator.damping, torch.zeros_like(actuator.damping))


def test_metadata_limits_and_jacobian_health_are_consumed():
    cfg = _make_linear_cfg(
        transmission_root_link="ankle_parent",
        foot_link_name="foot",
        output_joint_prim_paths=["/Robot/pitch_joint", "/Robot/roll_joint"],
        base_anchor_5_xform="/Robot/Markers/base_anchor_5",
        base_anchor_6_xform="/Robot/Markers/base_anchor_6",
        foot_anchor_5_xform="/Robot/Markers/foot_anchor_5",
        foot_anchor_6_xform="/Robot/Markers/foot_anchor_6",
        pitch_limit=(-0.1, 0.2),
        roll_limit=(-0.3, 0.4),
        jacobian_det_min=0.5,
        jacobian_cond_max=2.0,
    )
    actuator = _make_linear_actuator(cfg)

    assert actuator.transmission_root_link == "ankle_parent"
    assert actuator.foot_link_name == "foot"
    assert actuator.output_joint_prim_paths == ["/Robot/pitch_joint", "/Robot/roll_joint"]
    assert actuator.geometry_xform_paths["base_anchor_5"] == "/Robot/Markers/base_anchor_5"

    command_position = torch.tensor([[1.0, -1.0], [-0.2, 0.6]])
    clamped = actuator._joint_position_command_or_current(command_position, torch.zeros(2, 2))
    torch.testing.assert_close(clamped, torch.tensor([[0.2, -0.3], [-0.1, 0.4]]))

    q_model = torch.tensor([[0.0, 0.0], [0.3, 0.0]])
    actuator._record_position_limit_margin(q_model)
    torch.testing.assert_close(actuator._last_position_limit_margin, torch.tensor([[0.1, 0.3], [-0.1, 0.3]]))

    singular = actuator._record_jacobian_health(torch.tensor([[[1.0, 0.0], [0.0, 0.1]], [[1.0, 0.0], [0.0, 1.0]]]))
    torch.testing.assert_close(actuator._last_jacobian_det, torch.tensor([0.1, 1.0]))
    assert singular.tolist() == [True, False]


def test_singular_output_effort_solver_falls_back_to_pseudoinverse():
    actuator = _make_linear_actuator()
    singular_jacobian = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0]],
            [[0.0, 1.0], [0.0, 2.0]],
        ]
    )
    desired_output_effort = torch.tensor([[3.0, 1.0], [1.0, 4.0]])

    solved_effort = actuator._solve_actuator_effort_from_output_effort(singular_jacobian, desired_output_effort)
    expected_effort = torch.matmul(
        torch.linalg.pinv(singular_jacobian.transpose(-1, -2)), desired_output_effort.unsqueeze(-1)
    ).squeeze(-1)

    assert actuator._last_jacobian_is_singular.tolist() == [True, True]
    torch.testing.assert_close(solved_effort, expected_effort)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fixed_shape_inverse_matches_scaled_rank_zero_one_and_two_pseudoinverse(dtype, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    rtol = 2.0 * torch.finfo(dtype).eps
    matrices = torch.tensor(
        [
            [[2.0, 0.5], [0.25, 1.5]],
            [[1.0, 2.0], [3.0, 6.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, rtol * 0.1]],
            [[1.0, 0.0], [0.0, rtol * 10.0]],
            [[0.0, 1.0], [0.0, 0.0]],
        ],
        dtype=dtype,
        device=device,
    )
    scales = torch.tensor([1.0e-12, 1.0, 1.0e12], dtype=dtype, device=device)
    matrices = (matrices[:, None] * scales[None, :, None, None]).reshape(-1, 2, 2)
    effort = torch.tensor([0.3, -0.7], dtype=dtype, device=device).expand(matrices.shape[0], 2)
    terms = _matrix_2x2_terms(matrices)
    # Force the fallback for every row, including full-rank matrices flagged by configured thresholds.
    solved = _solve_2x2_effort(matrices, effort, torch.ones_like(effort[:, 0], dtype=torch.bool), terms)
    reference = (torch.linalg.pinv(matrices.double(), rtol=rtol) @ effort.double().unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(solved, reference.to(dtype), atol=1.0e-5, rtol=1.0e-5)
    determinant, condition = _matrix_2x2_diagnostics(terms, dtype)
    assert determinant.dtype == condition.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_analytic_jacobian_health_matches_linalg_for_rotated_scaled_matrices(dtype):
    generator = torch.Generator().manual_seed(17)
    left = torch.linalg.qr(torch.randn(100, 2, 2, dtype=dtype, generator=generator)).Q
    right = torch.linalg.qr(torch.randn(100, 2, 2, dtype=dtype, generator=generator)).Q
    singular_values = torch.stack((torch.ones(100, dtype=dtype), torch.logspace(-4, 0, 100, dtype=dtype)), -1)
    matrices = left @ torch.diag_embed(singular_values) @ right.transpose(-1, -2)
    matrices *= torch.logspace(-10, 10, 100, dtype=dtype)[:, None, None]
    determinant, condition = _matrix_2x2_diagnostics(_matrix_2x2_terms(matrices), dtype)
    torch.testing.assert_close(determinant, torch.linalg.det(matrices.double()).to(dtype), atol=0.0, rtol=1.0e-7)
    torch.testing.assert_close(condition, torch.linalg.cond(matrices.double()).to(dtype), atol=0.0, rtol=1.0e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_2x2_inverse_has_no_cuda_host_synchronization_even_with_singular_rows():
    matrices = torch.tensor([[[2.0, 0.5], [0.25, 1.5]], [[1.0, 2.0], [0.0, 0.0]]], device="cuda")
    effort = torch.ones(2, 2, device="cuda")

    def solve():
        terms = _matrix_2x2_terms(matrices)
        determinant, condition = _matrix_2x2_diagnostics(terms, matrices.dtype)
        return _solve_2x2_effort(matrices, effort, (determinant == 0) | ~torch.isfinite(condition), terms)

    solve()
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        result = solve()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("factory", [_make_linear_actuator, _make_rotary_actuator])
def test_output_position_compute_records_current_jacobian_health_once(factory, monkeypatch):
    actuator = factory()
    actuator.cfg.command_mode = "output_joint_position"
    calls = []
    original = actuator._record_jacobian_health

    def record(jacobian):
        calls.append(jacobian)
        return original(jacobian)

    monkeypatch.setattr(actuator, "_record_jacobian_health", record)
    zero = torch.zeros(2, 2)
    actuator.compute(ArticulationActions(joint_positions=zero.clone()), zero, zero)
    assert len(calls) == 1


def test_display_warnings_accumulate_transient_failures_and_report_each_target_once():
    reporter = _DisplayJointWarnings([None, "first display", "second display"], num_envs=2, device="cpu", interval=3)
    valid = torch.ones(2, 3, dtype=torch.bool)
    reporter.update(valid)
    invalid = valid.clone()
    invalid[0, 1] = False
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        reporter.update(invalid)
        reporter.update(valid)
        assert not captured
        reporter.update(valid)
        assert [str(item.message) for item in captured] == ["first display"]
        invalid[1, 2] = False
        for _ in range(3):
            reporter.update(invalid)
        assert [str(item.message) for item in captured] == ["first display", "second display"]
        for _ in range(3):
            reporter.update(invalid)
        assert len(captured) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_display_warning_accumulation_does_not_synchronize_between_reports():
    reporter = _DisplayJointWarnings(["display"], num_envs=2, device="cuda", interval=3)
    reporter.update(torch.ones(2, 1, dtype=torch.bool, device="cuda"))
    invalid = torch.zeros(2, 1, dtype=torch.bool, device="cuda")
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        reporter.update(invalid)
        reporter.update(invalid)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    with pytest.warns(UserWarning, match="display"):
        reporter.update(invalid)


@pytest.mark.parametrize("interval", [0, -1, 1.5, True])
def test_display_warning_interval_requires_a_positive_integer(interval):
    with pytest.raises(ValueError, match="display_ik_warning_interval"):
        _DisplayJointWarnings(["display"], num_envs=1, device="cpu", interval=interval)


def test_output_effort_solver_selects_pseudoinverse_only_for_singular_environments(monkeypatch):
    actuator = _make_linear_actuator()
    jacobian = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0]],
            [[2.0, 0.5], [0.25, 1.5]],
        ]
    )
    desired_output_effort = torch.tensor([[3.0, 1.0], [1.0, 4.0]])
    original_pinv = torch.linalg.pinv

    def unexpected_pinv(*args, **kwargs):
        raise AssertionError("The fixed-shape 2x2 fallback must not launch an SVD.")

    monkeypatch.setattr(torch.linalg, "pinv", unexpected_pinv)
    solved_effort = actuator._solve_actuator_effort_from_output_effort(jacobian, desired_output_effort)

    matrix = jacobian.transpose(-1, -2)
    expected_effort = torch.empty_like(desired_output_effort)
    expected_effort[0] = original_pinv(matrix[0]) @ desired_output_effort[0]
    expected_effort[1] = torch.linalg.solve(matrix[1], desired_output_effort[1])
    torch.testing.assert_close(solved_effort, expected_effort)


def test_linear_joint_effort_mode_uses_pseudoinverse_for_singular_jacobian():
    actuator = _make_linear_actuator(_make_linear_cfg(command_mode="joint_effort", jacobian_det_min=0.1))
    singular_jacobian = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0]],
            [[1.0, 1.0], [0.0, 1.0]],
        ]
    )

    def fake_compute_linear_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(2, 2), singular_jacobian

    actuator.compute_linear_kinematics = fake_compute_linear_kinematics

    desired_output_effort = torch.tensor([[3.0, 1.0], [4.0, 2.0]])
    matrix = singular_jacobian.transpose(-1, -2)
    expected_force = torch.empty_like(desired_output_effort)
    expected_force[0] = torch.linalg.pinv(matrix[0]) @ desired_output_effort[0]
    expected_force[1] = torch.linalg.solve(matrix[1], desired_output_effort[1])
    expected_tau = torch.einsum("naj,na->nj", singular_jacobian, expected_force)

    computed = actuator.compute(
        ArticulationActions(joint_efforts=desired_output_effort.clone()), torch.zeros(2, 2), torch.zeros(2, 2)
    )

    assert actuator._last_jacobian_is_singular.tolist() == [True, False]
    torch.testing.assert_close(computed.joint_efforts, expected_tau)


def test_pitch_roll_kinematics_matches_finite_difference():
    actuator = _make_linear_actuator()
    q = torch.tensor([[0.37, -0.22], [-0.41, 0.18]])
    points, jacobian, _, _ = actuator._pitch_roll_kinematics.compute(q, actuator.foot_anchors)

    eps = 1.0e-4
    finite_difference = torch.zeros_like(jacobian)
    for joint_index in range(2):
        q_plus = q.clone()
        q_minus = q.clone()
        q_plus[:, joint_index] += eps
        q_minus[:, joint_index] -= eps
        points_plus, _, _, _ = actuator._pitch_roll_kinematics.compute(q_plus, actuator.foot_anchors)
        points_minus, _, _, _ = actuator._pitch_roll_kinematics.compute(q_minus, actuator.foot_anchors)
        finite_difference[:, :, joint_index, :] = (points_plus - points_minus) / (2.0 * eps)

    torch.testing.assert_close(jacobian, finite_difference, rtol=1.0e-3, atol=1.0e-3)
    assert not torch.allclose(points[:, 0], actuator.foot_anchors[0].expand_as(points[:, 0]))


def test_pitch_roll_kinematics_supports_roll_pitch_motion_order():
    roll_pitch = _make_linear_actuator(
        _make_linear_cfg(
            kinematic_joint_order=["roll", "pitch"],
            joint_axes=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            output_joint_names=["ankle_pitch", "ankle_roll"],
        ),
        joint_names=["ankle_roll", "ankle_pitch"],
    )
    joint_pos_roll_pitch_group_order = torch.tensor([[0.2, 0.4], [-0.3, -0.1]])
    q_model = torch.tensor([[0.4, 0.2], [-0.1, -0.3]])

    torch.testing.assert_close(roll_pitch._to_model_position(joint_pos_roll_pitch_group_order), q_model)

    _, jacobian, _, _ = roll_pitch._pitch_roll_kinematics.compute(q_model, roll_pitch.foot_anchors)
    eps = 1.0e-4
    finite_difference = torch.zeros_like(jacobian)
    for joint_index in range(2):
        q_plus = q_model.clone()
        q_minus = q_model.clone()
        q_plus[:, joint_index] += eps
        q_minus[:, joint_index] -= eps
        points_plus, _, _, _ = roll_pitch._pitch_roll_kinematics.compute(q_plus, roll_pitch.foot_anchors)
        points_minus, _, _, _ = roll_pitch._pitch_roll_kinematics.compute(q_minus, roll_pitch.foot_anchors)
        finite_difference[:, :, joint_index, :] = (points_plus - points_minus) / (2.0 * eps)

    torch.testing.assert_close(jacobian, finite_difference, rtol=1.0e-3, atol=1.0e-3)


def test_pitch_roll_kinematics_uses_foot_frame_orientation():
    actuator = _make_linear_actuator(
        _make_linear_cfg(
            foot_frame_position=[0.5, -0.25, 0.1],
            foot_frame_orientation=[
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            foot_anchors=[[0.2, 0.0, 0.0], [0.0, 0.3, 0.0]],
        )
    )

    points, _, _, _ = actuator._pitch_roll_kinematics.compute(torch.zeros(2, 2), actuator.foot_anchors)
    expected = torch.tensor([[0.5, -0.05, 0.1], [0.2, -0.25, 0.1]])
    torch.testing.assert_close(points, expected.unsqueeze(0).expand(2, 2, 3))


def test_dual_linear_kinematics_velocity_and_power_consistency():
    actuator = _make_linear_actuator()
    q = torch.tensor([[0.32, -0.21], [-0.19, 0.27]])
    qd = torch.tensor([[0.8, -0.3], [-0.4, 0.6]])
    force = torch.tensor([[3.0, -2.0], [-1.5, 4.0]])

    lengths, length_jacobian = actuator.compute_linear_kinematics(q)
    length_rates = torch.einsum("naj,nj->na", length_jacobian, qd)
    tau = torch.einsum("naj,na->nj", length_jacobian, force)

    eps = 1.0e-4
    lengths_plus, _ = actuator.compute_linear_kinematics(q + eps * qd)
    lengths_minus, _ = actuator.compute_linear_kinematics(q - eps * qd)
    finite_difference_rates = (lengths_plus - lengths_minus) / (2.0 * eps)

    torch.testing.assert_close(length_rates, finite_difference_rates, rtol=1.0e-3, atol=1.0e-3)
    torch.testing.assert_close(torch.sum(force * length_rates, dim=-1), torch.sum(tau * qd, dim=-1))


def test_dual_linear_compute_modes_and_limits():
    cfg = _make_linear_cfg(
        command_mode="joint_effort",
        force_limit=[5.0, 5.0],
        output_torque_limit=[0.4, 10.0],
    )
    actuator = _make_linear_actuator(cfg)
    command = ArticulationActions(joint_efforts=torch.tensor([[4.0, -3.0], [2.0, 1.0]]))
    computed = actuator.compute(command, torch.tensor([[0.1, 0.2], [-0.2, 0.3]]), torch.zeros(2, 2))

    assert computed.joint_positions is None
    assert computed.joint_velocities is None
    torch.testing.assert_close(computed.joint_efforts[:, 0], torch.tensor([0.4, 0.4]))
    torch.testing.assert_close(computed.joint_efforts, actuator.applied_effort)
    assert torch.all(torch.abs(actuator.computed_effort) <= torch.tensor([10.0, 10.0]))

    cfg = _make_linear_cfg(command_mode="stretch_diff", linear_stiffness=[1.0, 1.0], linear_damping=[0.0, 0.0])
    actuator = _make_linear_actuator(cfg)
    lengths, jacobian = actuator.compute_linear_kinematics(torch.zeros(2, 2))
    stretch_diff_command = torch.stack((torch.mean(lengths, dim=-1) + 0.1, 0.05 * torch.ones(2)), dim=-1)
    command = ArticulationActions(joint_positions=stretch_diff_command)
    computed = actuator.compute(command, torch.zeros(2, 2), torch.zeros(2, 2))

    expected_length_command = torch.stack(
        (
            stretch_diff_command[:, 0] + stretch_diff_command[:, 1],
            stretch_diff_command[:, 0] - stretch_diff_command[:, 1],
        ),
        dim=-1,
    )
    expected_force = expected_length_command - lengths
    expected_tau = torch.einsum("naj,na->nj", jacobian, expected_force)
    torch.testing.assert_close(computed.joint_efforts, expected_tau)


def test_dual_linear_records_display_joint_state_for_visual_sync():
    cfg = _make_linear_cfg(
        command_mode="joint_effort",
        display_joint_names=["linear_5_display", "linear_6_display"],
        display_joint_prim_paths=["/Robot/Visual/linear_5_joint", "/Robot/Visual/linear_6_joint"],
        display_joint_position_scale=[1000.0, -1000.0],
        display_joint_position_offset=[0.1, 0.2],
    )
    actuator = _make_linear_actuator(cfg)
    joint_pos = torch.tensor([[0.12, -0.08], [-0.05, 0.16]])
    joint_vel = torch.tensor([[0.3, -0.4], [-0.2, 0.5]])

    q_model = actuator._to_model_position(joint_pos)
    qd_model = actuator._to_model_velocity(joint_vel)
    lengths, length_jacobian = actuator.compute_linear_kinematics(q_model)
    length_rates = torch.einsum("naj,nj->na", length_jacobian, qd_model)

    command = ArticulationActions(joint_efforts=torch.zeros(2, 2))
    actuator.compute(command, joint_pos, joint_vel)

    scale = torch.tensor([1000.0, -1000.0])
    offset = torch.tensor([0.1, 0.2])
    torch.testing.assert_close(actuator.display_joint_positions, lengths * scale + offset)
    torch.testing.assert_close(actuator.display_joint_velocities, length_rates * scale)

    names, positions, velocities = actuator.get_display_joint_state()
    assert names == ["linear_5_display", "linear_6_display"]
    assert actuator.display_joint_prim_paths == ["/Robot/Visual/linear_5_joint", "/Robot/Visual/linear_6_joint"]
    torch.testing.assert_close(positions, actuator.display_joint_positions)
    torch.testing.assert_close(velocities, actuator.display_joint_velocities)

    display_action = actuator.get_display_joint_action(joint_indices=torch.tensor([3, 4]))
    torch.testing.assert_close(display_action.joint_positions, actuator.display_joint_positions)
    torch.testing.assert_close(display_action.joint_velocities, actuator.display_joint_velocities)
    torch.testing.assert_close(display_action.joint_indices, torch.tensor([3, 4]))
    assert display_action.joint_efforts is None


def test_dual_linear_subclass_supports_linear_display_sources():
    class DerivedDualLinearPitchRollActuator(DualLinearPitchRollActuator):
        pass

    cfg = _make_linear_cfg(
        class_type=DerivedDualLinearPitchRollActuator,
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_display"],
                source="linear_length",
                actuator_index=0,
            )
        ],
    )

    actuator = _make_linear_actuator(cfg)
    actuator.compute_actuator_state(torch.zeros(2, 2), torch.zeros(2, 2))

    assert isinstance(actuator, DerivedDualLinearPitchRollActuator)
    assert actuator.get_display_joint_state()[0] == ["linear_5_display"]


def test_dual_linear_records_revolute_pair_rod_pose_display_target():
    display_names = ["linear_5_aim_yaw", "linear_5_aim_pitch"]
    joint_axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    reference_line_start = [0.4, 0.0, 0.0]
    reference_line_end = [0.0, 0.2, 0.0]
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=display_names,
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_prim_paths=["/Robot/Visual/linear_5_yaw_joint", "/Robot/Visual/linear_5_pitch_joint"],
                joint_axes=joint_axes,
                reference_line_start=reference_line_start,
                reference_line_end=reference_line_end,
                position_scale=[2.0, -3.0],
                position_offset=[0.1, -0.2],
            )
        ],
    )
    actuator = _make_linear_actuator(cfg)

    position, velocity, _ = actuator.compute_actuator_state(torch.zeros(2, 2))

    assert position.shape == (2, 2)
    assert velocity is None
    names, display_position, display_velocity = actuator.get_display_joint_state()
    assert names == display_names
    assert actuator.display_joint_prim_paths == [
        "/Robot/Visual/linear_5_yaw_joint",
        "/Robot/Visual/linear_5_pitch_joint",
    ]
    assert display_position.shape == (2, 2)
    assert display_velocity.shape == (2, 2)
    torch.testing.assert_close(display_position, torch.tensor([[0.1, -0.2], [0.1, -0.2]]))
    torch.testing.assert_close(display_velocity, torch.zeros_like(display_velocity))


def test_dual_linear_revolute_pair_rod_pose_reconstructs_current_line_direction():
    joint_axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    reference_line_start = [0.4, 0.0, 0.0]
    reference_line_end = [0.0, 0.2, 0.0]
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_axes=joint_axes,
                reference_line_start=reference_line_start,
                reference_line_end=reference_line_end,
            )
        ],
    )
    actuator = _make_linear_actuator(cfg)
    q = torch.tensor([[0.12, -0.08], [-0.05, 0.16]])
    qd = torch.tensor([[0.3, -0.2], [-0.1, 0.4]])

    actuator.compute_actuator_state(q, qd)
    _, display_position, display_velocity = actuator.get_display_joint_state()
    line = actuator._last_display_line_end_position[:, 0, :] - actuator._last_display_line_start_position[:, 0, :]
    line_direction = line / line.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    reconstructed_direction = _revolute_pair_direction(
        reference_line_start, reference_line_end, joint_axes, display_position
    )
    torch.testing.assert_close(reconstructed_direction, line_direction, atol=2.0e-4, rtol=2.0e-4)

    eps = 1.0e-4
    actuator.compute_actuator_state(q + eps * qd, torch.zeros_like(qd))
    _, display_position_plus, _ = actuator.get_display_joint_state()
    actuator.compute_actuator_state(q - eps * qd, torch.zeros_like(qd))
    _, display_position_minus, _ = actuator.get_display_joint_state()
    display_velocity_finite_difference = (display_position_plus - display_position_minus) / (2.0 * eps)
    torch.testing.assert_close(display_velocity, display_velocity_finite_difference, atol=5.0e-3, rtol=5.0e-3)


def test_revolute_pair_display_ik_selects_the_nearest_exact_branch():
    actuator = _make_linear_actuator()
    reference_direction = torch.tensor([0.0, 1.0, 0.0])
    joint_axes = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    target = _make_display_target(actuator, reference_direction, joint_axes)
    branch_positions = torch.tensor(
        [
            [0.4, 0.3],
            [0.4 - torch.pi, torch.pi - 0.3],
        ]
    )
    branch_directions, _ = actuator._revolute_pair_direction_jacobian(reference_direction, joint_axes, branch_positions)
    torch.testing.assert_close(branch_directions[0], branch_directions[1], atol=1.0e-6, rtol=1.0e-6)

    solved_position, solved_branch, valid = actuator._solve_display_revolute_pair_position(
        target,
        branch_directions[0].expand(2, 3),
        branch_positions,
        torch.full((2,), -1, dtype=torch.long),
    )

    torch.testing.assert_close(solved_position, branch_positions, atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(solved_branch, torch.tensor([1, 0]))
    assert valid.all()

    retained_position, retained_branch, _ = actuator._solve_display_revolute_pair_position(
        target,
        branch_directions[0].expand(2, 3),
        branch_positions.flip(0),
        solved_branch,
    )

    torch.testing.assert_close(retained_position, branch_positions, atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(retained_branch, solved_branch)


@pytest.mark.parametrize(
    ("reference", "axes"),
    [
        ([0.0, 1.0, 0.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        ([0.0, 1.0, 0.0], [[0.0, 0.0, 1.0], [1.0, 0.0, 0.4]]),
        ([0.0, 1.0, 0.0], [[0.0, 0.0, -1.0], [-1.0, 0.0, -0.4]]),
        (
            [0.11031881095970521, -0.00029, -0.003138053793402672],
            [[0.0, 1.0, 0.0], [-0.9936486804816117, 0.0, 0.11252688468606996]],
        ),
        (
            [0.11031881095970521, 0.00029, -0.003138053793402672],
            [[0.0, 1.0, 0.0], [-0.9936486811677262, 0.0, -0.11252687862745349]],
        ),
    ],
)
def test_revolute_pair_display_ik_reconstructs_a_bounded_workspace(reference, axes):
    actuator = _make_linear_actuator()
    reference_direction = torch.tensor(reference)
    joint_axes = torch.tensor(axes)
    limits = torch.tensor([[-0.7, 0.7], [-0.6, 0.6]])
    target = _make_display_target(actuator, reference_direction, joint_axes, limits)
    q_0, q_1 = torch.meshgrid(torch.linspace(-0.65, 0.65, 15), torch.linspace(-0.55, 0.55, 13), indexing="ij")
    requested_position = torch.stack((q_0.flatten(), q_1.flatten()), dim=-1)
    target_direction = _revolute_pair_direction([0.0, 0.0, 0.0], reference, axes, requested_position)
    position, _, valid = actuator._solve_display_revolute_pair_position(
        target,
        target_direction,
        requested_position,
        torch.full((requested_position.shape[0],), -1, dtype=torch.long),
    )
    reconstructed = _revolute_pair_direction([0.0, 0.0, 0.0], reference, axes, position)
    assert valid.all()
    assert (position >= limits[:, 0]).all() and (position <= limits[:, 1]).all()
    torch.testing.assert_close(reconstructed, target_direction, atol=2.0e-6, rtol=2.0e-6)
    torch.testing.assert_close(position, requested_position, atol=2.0e-5, rtol=2.0e-5)


def test_revolute_pair_display_ik_switches_to_an_in_limit_branch():
    actuator = _make_linear_actuator()
    reference_direction = torch.tensor([0.0, 1.0, 0.0])
    joint_axes = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    limits = torch.tensor([[-1.0, 1.0], [-0.5, 0.5]])
    target = _make_display_target(actuator, reference_direction, joint_axes, limits)
    requested_position = torch.tensor([[0.4, 0.3], [-0.4, -0.3]])
    target_direction, _ = actuator._revolute_pair_direction_jacobian(
        reference_direction, joint_axes, requested_position
    )
    position, branch, valid = actuator._solve_display_revolute_pair_position(
        target,
        target_direction,
        torch.zeros_like(requested_position),
        torch.zeros(2, dtype=torch.long),
    )
    assert valid.all()
    torch.testing.assert_close(position, requested_position, atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(branch, torch.ones(2, dtype=torch.long))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_revolute_pair_display_tracks_rod_lines_over_an_output_joint_workspace(device):
    reference_start = [0.4, 0.0, 0.0]
    reference_end = [0.0, 0.2, 0.0]
    axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["aim_0", "aim_1"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                joint_axes=axes,
                reference_line_start=reference_start,
                reference_line_end=reference_end,
                joint_position_limits=[[-0.8, 0.8], [-0.8, 0.8]],
            )
        ]
    )
    pitch, roll = torch.meshgrid(
        torch.linspace(-0.35, 0.35, 7, device=device),
        torch.linspace(-0.35, 0.35, 9, device=device),
        indexing="ij",
    )
    joint_position = torch.stack((pitch.flatten(), roll.flatten()), dim=-1)
    actuator = cfg.class_type(
        cfg,
        joint_names=["ankle_pitch", "ankle_roll"],
        joint_ids=torch.tensor([0, 1]),
        num_envs=joint_position.shape[0],
        device=device,
    )
    actuator.compute_actuator_state(joint_position, torch.zeros_like(joint_position))

    line = actuator._last_display_line_end_position[:, 0] - actuator._last_display_line_start_position[:, 0]
    direction = line / line.norm(dim=-1, keepdim=True)
    reconstructed = _revolute_pair_direction(reference_start, reference_end, axes, actuator.display_joint_positions)
    assert actuator.display_joint_ik_valid.all()
    torch.testing.assert_close(reconstructed, direction, atol=2.0e-6, rtol=2.0e-6)


def test_revolute_pair_display_failure_does_not_change_output_effort():
    cfg = _make_linear_cfg(command_mode="joint_effort")
    baseline = _make_linear_actuator(cfg)
    display = _make_linear_actuator(
        cfg.replace(
            display_joint_targets=[
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=["aim_0", "aim_1"],
                    joint_type="revolute_pair",
                    source="linear_rod_pose",
                    joint_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                    reference_line_start=[0.0, 0.0, 0.0],
                    reference_line_end=[1.0, 0.0, 0.0],
                )
            ]
        )
    )
    position = torch.tensor([[0.12, -0.08], [-0.05, 0.16]])
    velocity = torch.tensor([[0.3, -0.2], [-0.1, 0.4]])
    effort = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    expected = baseline.compute(ArticulationActions(joint_efforts=effort.clone()), position, velocity)
    with pytest.warns(UserWarning, match="Holding the previous bounded display pose"):
        actual = display.compute(ArticulationActions(joint_efforts=effort.clone()), position, velocity)
    assert not display.display_joint_ik_valid.any()
    torch.testing.assert_close(actual.joint_efforts, expected.joint_efforts)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_revolute_pair_display_ik_respects_pi_boundary_representations(sign):
    actuator = _make_linear_actuator()
    reference_direction = torch.tensor([0.0, 1.0, 0.0])
    joint_axes = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    limits = torch.tensor([[0.0, torch.pi], [0.0, torch.pi]]) * sign
    limits = limits.sort(dim=-1).values
    target = _make_display_target(actuator, reference_direction, joint_axes, limits)
    requested_position = sign * torch.tensor([[torch.pi, 0.3], [0.3, torch.pi]])
    direction, _ = actuator._revolute_pair_direction_jacobian(reference_direction, joint_axes, requested_position)
    position, _, valid = actuator._solve_display_revolute_pair_position(
        target, direction, requested_position, torch.full((2,), -1, dtype=torch.long)
    )
    assert valid.all()
    assert (position >= limits[:, 0]).all() and (position <= limits[:, 1]).all()
    torch.testing.assert_close(position, requested_position, atol=1.0e-6, rtol=1.0e-6)


def test_revolute_pair_display_limits_are_converted_from_final_display_coordinates():
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                reference_line_start=[0.0, 0.0, 0.0],
                reference_line_end=[0.0, 1.0, 0.0],
                position_scale=[-2.0, 0.5],
                position_offset=[0.05, -0.1],
                joint_position_limits=[[-0.1, 0.1], [-0.2, 0.2]],
            )
        ],
    )

    target = _make_linear_actuator(cfg)._display_joint_targets[0]

    torch.testing.assert_close(
        target.ik_position_limits,
        torch.tensor([[-0.025, 0.075], [-0.2, 0.6]]),
    )


def test_revolute_pair_display_ik_holds_previous_pose_when_both_branches_exceed_limits():
    actuator = _make_linear_actuator()
    reference_direction = torch.tensor([0.0, 1.0, 0.0])
    joint_axes = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    requested_position = torch.tensor([[0.7, 0.8], [-0.7, -0.8]])
    target_direction, _ = actuator._revolute_pair_direction_jacobian(
        reference_direction, joint_axes, requested_position
    )
    joint_position_limits = torch.tensor([[-0.1, 0.1], [-0.2, 0.2]])
    target = _make_display_target(actuator, reference_direction, joint_axes, joint_position_limits)
    previous_position = torch.tensor([[0.02, -0.05], [-0.02, 0.05]])
    previous_branch = torch.tensor([-1, 1])

    solved_position, branch, valid = actuator._solve_display_revolute_pair_position(
        target,
        target_direction,
        previous_position,
        previous_branch,
    )

    assert not valid.any()
    torch.testing.assert_close(solved_position, previous_position)
    torch.testing.assert_close(branch, previous_branch)
    assert torch.all(solved_position >= joint_position_limits[:, 0])
    assert torch.all(solved_position <= joint_position_limits[:, 1])


@pytest.mark.parametrize(
    "direction",
    [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0], [float("inf"), 0.0, 0.0]],
)
def test_revolute_pair_display_ik_holds_pose_for_singular_or_invalid_directions(direction):
    actuator = _make_linear_actuator()
    target = _make_display_target(
        actuator, torch.tensor([0.0, 1.0, 0.0]), torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    )
    previous_position = torch.tensor([[0.4, 0.3], [-0.4, -0.3]])
    previous_branch = torch.ones(2, dtype=torch.long)
    position, branch, valid = actuator._solve_display_revolute_pair_position(
        target, torch.tensor(direction).expand(2, 3), previous_position, previous_branch
    )
    assert not valid.any()
    torch.testing.assert_close(position, previous_position)
    torch.testing.assert_close(branch, previous_branch)


def test_revolute_pair_display_ik_handles_a_rod_aligned_second_axis():
    actuator = _make_linear_actuator()
    reference_direction = torch.tensor([1.0, 0.0, 0.0])
    joint_axes = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    target = _make_display_target(actuator, reference_direction, joint_axes)
    previous_position = torch.tensor([[0.2, 0.3], [-0.4, -0.5]])
    position, branch, valid = actuator._solve_display_revolute_pair_position(
        target, reference_direction.expand(2, 3), previous_position, torch.full((2,), -1, dtype=torch.long)
    )
    assert not valid.any()
    assert (branch == -1).all()
    torch.testing.assert_close(position, previous_position)


def test_revolute_pair_display_ik_bounds_the_initial_fallback_pose():
    actuator = _make_linear_actuator()
    target = _make_display_target(
        actuator,
        torch.tensor([0.0, 1.0, 0.0]),
        torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        torch.tensor([[0.2, 0.4], [-0.5, -0.3]]),
    )
    position, _, valid = actuator._solve_display_revolute_pair_position(
        target,
        torch.tensor([[0.0, 0.0, 1.0]]).expand(2, 3),
        torch.zeros(2, 2),
        torch.full((2,), -1, dtype=torch.long),
    )
    assert not valid.any()
    torch.testing.assert_close(position, torch.tensor([[0.2, -0.3], [0.2, -0.3]]))


def test_revolute_pair_display_ik_retains_branch_through_an_unreachable_target():
    actuator = _make_linear_actuator()
    reference_direction = torch.tensor([0.0, 1.0, 0.0])
    joint_axes = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.8]])
    joint_axes = joint_axes / joint_axes.norm(dim=-1, keepdim=True)
    target = _make_display_target(actuator, reference_direction, joint_axes)
    requested_position = torch.tensor([[0.35, 0.6], [-0.25, 0.7]])
    target_direction, _ = actuator._revolute_pair_direction_jacobian(
        reference_direction, joint_axes, requested_position
    )
    initial_position, initial_branch, valid = actuator._solve_display_revolute_pair_position(
        target,
        target_direction,
        requested_position,
        torch.full((2,), -1, dtype=torch.long),
    )
    assert valid.all()

    unreachable_axis_component = 0.95
    unreachable_direction = torch.tensor(
        [[(1.0 - unreachable_axis_component**2) ** 0.5, 0.0, unreachable_axis_component]]
    ).expand(2, 3)
    infeasible_position, infeasible_branch, valid = actuator._solve_display_revolute_pair_position(
        target,
        unreachable_direction,
        initial_position,
        initial_branch,
    )
    assert not valid.any()
    torch.testing.assert_close(infeasible_position, initial_position)
    recovered_position, recovered_branch, valid = actuator._solve_display_revolute_pair_position(
        target,
        target_direction,
        infeasible_position,
        infeasible_branch,
    )

    assert valid.all()
    torch.testing.assert_close(infeasible_branch, initial_branch)
    torch.testing.assert_close(recovered_branch, initial_branch)
    torch.testing.assert_close(recovered_position, initial_position, atol=1.0e-6, rtol=1.0e-6)


@pytest.mark.parametrize("invalid_state", ["singular", "zero_length", "nonfinite_direction", "nonfinite_velocity"])
def test_revolute_pair_display_holds_only_invalid_environments_and_warns_once(invalid_state):
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                reference_line_start=[0.0, 0.0, 0.0],
                reference_line_end=[0.0, 1.0, 0.0],
            )
        ],
    )
    actuator = _make_linear_actuator(cfg)
    actuator._last_display_line_start_position = torch.zeros(2, 2, 3)
    actuator._last_display_line_end_position = torch.zeros(2, 2, 3)
    actuator._last_display_line_start_velocity = torch.zeros(2, 2, 3)
    actuator._last_display_line_end_velocity = torch.zeros(2, 2, 3)
    reference_direction = torch.tensor([0.0, 1.0, 0.0])
    axes = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    previous_position = torch.tensor([[0.2, 0.3], [-0.2, -0.3]])
    direction, _ = actuator._revolute_pair_direction_jacobian(reference_direction, axes, previous_position)
    actuator._last_display_line_end_position[:, 0] = direction
    actuator._record_display_joint_state(torch.zeros(2, 2), torch.zeros(2, 2))
    previous_branch = actuator._display_target_branch_state[0].clone()
    assert actuator.display_joint_ik_valid.all()

    next_position = torch.tensor([[0.4, 0.5], [-0.4, -0.5]])
    next_direction, jacobian = actuator._revolute_pair_direction_jacobian(reference_direction, axes, next_position)
    actuator._last_display_line_end_position[:, 0] = next_direction
    requested_velocity = torch.tensor([[0.2, 0.3], [-0.2, -0.3]])
    direction_velocity = torch.matmul(jacobian, requested_velocity.unsqueeze(-1)).squeeze(-1)
    actuator._last_display_line_end_velocity[:, 0] = direction_velocity
    if invalid_state == "singular":
        actuator._last_display_line_end_position[0, 0] = torch.tensor([0.0, 0.0, 1.0])
    elif invalid_state == "zero_length":
        actuator._last_display_line_end_position[0, 0] = 0.0
    elif invalid_state == "nonfinite_direction":
        actuator._last_display_line_end_position[0, 0] = float("nan")
    else:
        actuator._last_display_line_end_velocity[0, 0] = float("nan")

    with pytest.warns(UserWarning, match="Holding the previous bounded display pose"):
        actuator._record_display_joint_state(torch.zeros(2, 2), torch.zeros(2, 2))
    torch.testing.assert_close(actuator.display_joint_positions[0], previous_position[0], atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(actuator.display_joint_positions[1], next_position[1], atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(actuator.display_joint_velocities[0], torch.zeros(2))
    torch.testing.assert_close(actuator._display_target_branch_state[0], previous_branch)
    assert not actuator.display_joint_ik_valid[0].any()
    assert actuator.display_joint_ik_valid[1].all()
    normal = jacobian[1].T @ jacobian[1] + 1.0e-4 * torch.eye(2)
    expected_velocity = torch.linalg.solve(normal, jacobian[1].T @ direction_velocity[1])
    torch.testing.assert_close(actuator.display_joint_velocities[1], expected_velocity, atol=1.0e-6, rtol=1.0e-6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actuator._record_display_joint_state(torch.zeros(2, 2), torch.zeros(2, 2))
    assert not caught
    actuator._last_display_line_end_position[:, 0] = direction
    actuator._last_display_line_end_velocity.zero_()
    actuator._record_display_joint_state(torch.zeros(2, 2), torch.zeros(2, 2))
    assert actuator.display_joint_ik_valid.all()
    torch.testing.assert_close(actuator.display_joint_positions, previous_position, atol=1.0e-6, rtol=1.0e-6)


def test_revolute_pair_display_velocity_cannot_move_outward_at_an_active_limit():
    joint_axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    joint_position_limits = [[-0.1, 0.1], [-0.2, 0.2]]
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_axes=joint_axes,
                reference_line_start=[0.0, 0.0, 0.0],
                reference_line_end=[0.0, 1.0, 0.0],
                joint_position_limits=joint_position_limits,
            )
        ],
    )
    actuator = _make_linear_actuator(cfg)
    target = actuator._display_joint_targets[0]
    upper_position = torch.tensor([[0.1, 0.2], [0.1, 0.2]])
    reference_direction = torch.tensor([0.0, 1.0, 0.0])
    axes = torch.tensor(joint_axes)
    line_direction, jacobian = actuator._revolute_pair_direction_jacobian(reference_direction, axes, upper_position)
    requested_velocity = torch.tensor([[0.4, 0.5], [-0.4, -0.5]])
    line_direction_velocity = torch.matmul(jacobian, requested_velocity.unsqueeze(-1)).squeeze(-1)
    actuator._last_display_line_start_position = torch.zeros(2, 2, 3)
    actuator._last_display_line_end_position = torch.zeros(2, 2, 3)
    actuator._last_display_line_start_velocity = torch.zeros(2, 2, 3)
    actuator._last_display_line_end_velocity = torch.zeros(2, 2, 3)
    actuator._last_display_line_end_position[:, 0, :] = line_direction
    actuator._last_display_line_end_velocity[:, 0, :] = line_direction_velocity

    position, velocity, _, valid = actuator._display_revolute_pair_state(
        target,
        upper_position,
        torch.zeros(2, dtype=torch.long),
    )

    assert valid.all()
    torch.testing.assert_close(position, upper_position, atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(velocity[0], torch.zeros(2))
    assert torch.all(velocity[1] < 0.0)


def test_revolute_pair_display_branch_state_resets_per_environment():
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                reference_line_start=[0.4, 0.0, 0.0],
                reference_line_end=[0.0, 0.2, 0.0],
            )
        ],
    )
    actuator = _make_linear_actuator(cfg)
    actuator.compute_actuator_state(
        torch.tensor([[0.12, -0.08], [-0.05, 0.16]]),
        torch.tensor([[0.3, -0.2], [-0.1, 0.4]]),
    )
    position_state_before_reset = actuator._display_target_position_state[0].clone()
    branch_state_before_reset = actuator._display_target_branch_state[0].clone()
    display_position_before_reset = actuator.display_joint_positions.clone()
    assert torch.any(position_state_before_reset != 0.0)
    assert torch.all(branch_state_before_reset >= 0)

    actuator.reset(torch.tensor([0]))

    torch.testing.assert_close(actuator._display_target_position_state[0][0], torch.zeros(2))
    torch.testing.assert_close(actuator._display_target_position_state[0][1], position_state_before_reset[1])
    assert actuator._display_target_branch_state[0][0] == -1
    torch.testing.assert_close(actuator._display_target_branch_state[0][1], branch_state_before_reset[1])
    torch.testing.assert_close(actuator.display_joint_positions[0], torch.zeros(2))
    torch.testing.assert_close(actuator.display_joint_positions[1], display_position_before_reset[1])
    assert not actuator.display_joint_ik_valid[0].any()
    assert actuator.display_joint_ik_valid[1].all()


def test_dual_linear_joint_position_mode_keeps_current_rod_display_state():
    joint_axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    reference_line_start = [0.4, 0.0, 0.0]
    reference_line_end = [0.0, 0.2, 0.0]
    cfg = _make_linear_cfg(
        command_mode="joint_position",
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_axes=joint_axes,
                reference_line_start=reference_line_start,
                reference_line_end=reference_line_end,
            )
        ],
    )
    actuator = _make_linear_actuator(cfg)
    current_q = torch.tensor([[0.12, -0.08], [-0.05, 0.16]])
    current_qd = torch.tensor([[0.3, -0.2], [-0.1, 0.4]])
    command_q = torch.tensor([[-0.2, 0.15], [0.18, -0.11]])

    actuator.compute_actuator_state(current_q, current_qd)
    expected_display_position = actuator.display_joint_positions.clone()
    expected_display_velocity = actuator.display_joint_velocities.clone()

    actuator.compute(ArticulationActions(joint_positions=command_q), current_q, current_qd)

    torch.testing.assert_close(actuator.display_joint_positions, expected_display_position)
    torch.testing.assert_close(actuator.display_joint_velocities, expected_display_velocity)


def test_revolute_pair_display_target_metadata_is_validated():
    base_kwargs = {
        "joint_type": "revolute_pair",
        "source": "linear_rod_pose",
        "actuator_index": 0,
        "joint_axes": [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        "reference_line_start": [0.4, 0.0, 0.0],
        "reference_line_end": [0.0, 0.2, 0.0],
    }

    with pytest.raises(ValueError, match="exactly two joint_names"):
        _make_linear_actuator(
            _make_linear_cfg(
                display_joint_targets=[
                    ParallelTransmissionDisplayJointTargetCfg(joint_names=["linear_5_aim"], **base_kwargs)
                ]
            )
        )

    with pytest.raises(ValueError, match="joint_axes"):
        _make_linear_actuator(
            _make_linear_cfg(
                display_joint_targets=[
                    ParallelTransmissionDisplayJointTargetCfg(
                        joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                        **{key: value for key, value in base_kwargs.items() if key != "joint_axes"},
                    )
                ]
            )
        )

    with pytest.raises(ValueError, match="joint_axes"):
        _make_linear_actuator(
            _make_linear_cfg(
                display_joint_targets=[
                    ParallelTransmissionDisplayJointTargetCfg(
                        joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                        **{**base_kwargs, "joint_axes": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]},
                    )
                ]
            )
        )

    with pytest.raises(ValueError, match="must not be parallel"):
        _make_linear_actuator(
            _make_linear_cfg(
                display_joint_targets=[
                    ParallelTransmissionDisplayJointTargetCfg(
                        joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                        **{**base_kwargs, "joint_axes": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]},
                    )
                ]
            )
        )

    with pytest.raises(ValueError, match="reference_line"):
        _make_linear_actuator(
            _make_linear_cfg(
                display_joint_targets=[
                    ParallelTransmissionDisplayJointTargetCfg(
                        joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                        **{key: value for key, value in base_kwargs.items() if key != "reference_line_end"},
                    )
                ]
            )
        )

    for weight_name in ("first_axis_position_weight", "second_axis_position_weight"):
        with pytest.raises(TypeError, match=weight_name):
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["aim_0", "aim_1"], **{**base_kwargs, weight_name: 0.0}
            )
        for removed_value in (0.0, None):
            with pytest.raises(ValueError, match=f"{weight_name} was removed"):
                _make_linear_actuator(
                    _make_linear_cfg(
                        display_joint_targets=[
                            {**base_kwargs, "joint_names": ["aim_0", "aim_1"], weight_name: removed_value}
                        ]
                    )
                )

    invalid_limit_values = (
        [-0.1, 0.1],
        [[0.1, -0.1], [-0.2, 0.2]],
        [[float("-inf"), 0.1], [-0.2, 0.2]],
    )
    for invalid_limits in invalid_limit_values:
        with pytest.raises(ValueError, match="joint_position_limits"):
            _make_linear_actuator(
                _make_linear_cfg(
                    display_joint_targets=[
                        ParallelTransmissionDisplayJointTargetCfg(
                            joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                            **{**base_kwargs, "joint_position_limits": invalid_limits},
                        )
                    ]
                )
            )

    for invalid_scale in ([0.0, 1.0], [float("inf"), 1.0]):
        with pytest.raises(ValueError, match="position_scale"):
            _make_linear_actuator(
                _make_linear_cfg(
                    display_joint_targets=[
                        ParallelTransmissionDisplayJointTargetCfg(
                            joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                            **{**base_kwargs, "position_scale": invalid_scale},
                        )
                    ]
                )
            )


def test_revolute_pair_display_target_rejects_mismatched_prim_path_count():
    cfg = _make_linear_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["linear_5_aim_yaw", "linear_5_aim_pitch"],
                joint_type="revolute_pair",
                source="linear_rod_pose",
                actuator_index=0,
                joint_prim_paths=["/Robot/Visual/linear_5_yaw_joint"],
                joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                reference_line_start=[0.4, 0.0, 0.0],
                reference_line_end=[0.0, 0.2, 0.0],
            )
        ],
    )
    with pytest.raises(ValueError, match="exactly two joint_prim_paths"):
        _make_linear_actuator(cfg)


def test_dual_linear_compute_actuator_state_updates_telemetry_and_display():
    cfg = _make_linear_cfg(
        display_joint_names=["linear_5_display", "linear_6_display"],
        display_joint_position_scale=[2.0, -3.0],
        display_joint_position_offset=[0.1, -0.2],
        pitch_limit=(-0.5, 0.5),
        roll_limit=(-0.4, 0.4),
    )
    actuator = _make_linear_actuator(cfg)
    joint_pos = torch.tensor([[0.12, -0.08], [-0.05, 0.16]])
    joint_vel = torch.tensor([[0.3, -0.4], [-0.2, 0.5]])

    q_model = actuator._to_model_position(joint_pos)
    qd_model = actuator._to_model_velocity(joint_vel)
    expected_position, expected_jacobian = actuator.compute_linear_kinematics(q_model)
    expected_velocity = torch.einsum("naj,nj->na", expected_jacobian, qd_model)

    position, velocity, jacobian = actuator.compute_actuator_state(joint_pos, joint_vel)

    torch.testing.assert_close(position, expected_position)
    torch.testing.assert_close(velocity, expected_velocity)
    torch.testing.assert_close(jacobian, expected_jacobian)
    torch.testing.assert_close(actuator.jacobian_det, torch.linalg.det(jacobian))
    torch.testing.assert_close(actuator.jacobian_cond, torch.linalg.cond(jacobian))
    assert actuator.jacobian_is_singular.dtype == torch.bool

    limits = actuator.output_position_limit
    expected_margin = torch.minimum(q_model - limits[:, 0], limits[:, 1] - q_model)
    torch.testing.assert_close(actuator.position_limit_margin, expected_margin)

    scale = torch.tensor([2.0, -3.0])
    offset = torch.tensor([0.1, -0.2])
    torch.testing.assert_close(actuator.display_joint_positions, position * scale + offset)
    torch.testing.assert_close(actuator.display_joint_velocities, velocity * scale)


def test_dual_linear_linear_position_mode_applies_pd_and_force_limits():
    cfg = _make_linear_cfg(
        command_mode="linear_position",
        length_limit=[[0.9, 1.1], [0.5, 0.8]],
        linear_velocity_limit=[0.05, 0.2],
        force_limit=[1.5, 2.0],
        linear_stiffness=[10.0, 20.0],
        linear_damping=[3.0, 4.0],
    )
    actuator = _make_linear_actuator(cfg)

    current_lengths = torch.tensor([[1.0, 0.6], [0.8, 0.9]])
    length_jacobian = torch.tensor(
        [
            [[2.0, 0.0], [0.0, 1.5]],
            [[1.0, 0.5], [-0.5, 2.0]],
        ]
    )

    def fake_compute_linear_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return current_lengths, length_jacobian

    actuator.compute_linear_kinematics = fake_compute_linear_kinematics

    joint_vel = torch.tensor([[0.1, -0.2], [-0.3, 0.4]])
    length_command = torch.tensor([[1.2, 0.4], [0.7, 0.95]])
    length_velocity_command = torch.tensor([[0.2, -0.5], [-0.1, 0.5]])
    feedforward_force = torch.tensor([[0.1, -0.2], [0.3, 0.4]])
    expected_length_command = torch.tensor([[1.1, 0.5], [0.9, 0.8]])
    expected_length_velocity = torch.tensor([[0.05, -0.2], [-0.05, 0.2]])
    length_rates = torch.einsum("naj,nj->na", length_jacobian, joint_vel)
    expected_force = (
        torch.tensor([10.0, 20.0]) * (expected_length_command - current_lengths)
        + torch.tensor([3.0, 4.0]) * (expected_length_velocity - length_rates)
        + feedforward_force
    )
    expected_force = torch.clamp(expected_force, min=torch.tensor([-1.5, -2.0]), max=torch.tensor([1.5, 2.0]))
    expected_tau = torch.einsum("naj,na->nj", length_jacobian, expected_force)

    command = ArticulationActions(
        joint_positions=length_command.clone(),
        joint_velocities=length_velocity_command.clone(),
        joint_efforts=feedforward_force.clone(),
    )
    computed = actuator.compute(command, torch.zeros(2, 2), joint_vel)

    assert computed.joint_positions is None
    assert computed.joint_velocities is None
    torch.testing.assert_close(computed.joint_efforts, expected_tau)


def test_dual_linear_joint_position_mode_uses_command_kinematics():
    cfg = _make_linear_cfg(
        command_mode="joint_position",
        force_limit=[100.0, 100.0],
        linear_stiffness=[10.0, 20.0],
        linear_damping=[1.0, 2.0],
        display_joint_names=["linear_5_display", "linear_6_display"],
    )
    actuator = _make_linear_actuator(cfg)

    current_q = torch.zeros(2, 2)
    command_q = torch.tensor([[0.2, -0.1], [-0.3, 0.4]])
    current_lengths = torch.tensor([[1.0, 1.2], [0.8, 0.9]])
    command_lengths = torch.tensor([[1.1, 1.05], [0.75, 1.0]])
    current_jacobian = torch.tensor(
        [
            [[1.0, 0.0], [0.2, 1.0]],
            [[0.5, -0.5], [1.5, 0.5]],
        ]
    )
    command_jacobian = torch.tensor(
        [
            [[1.2, 0.1], [0.0, 0.8]],
            [[0.7, -0.2], [1.0, 0.6]],
        ]
    )
    calls = []

    def fake_compute_linear_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(q_model.clone())
        if len(calls) == 1:
            torch.testing.assert_close(q_model, current_q)
            return current_lengths, current_jacobian
        torch.testing.assert_close(q_model, command_q)
        return command_lengths, command_jacobian

    actuator.compute_linear_kinematics = fake_compute_linear_kinematics

    joint_vel = torch.tensor([[0.4, -0.2], [-0.3, 0.1]])
    command_joint_vel = torch.tensor([[0.5, -0.5], [0.1, 0.2]])
    feedforward_force = torch.tensor([[0.2, -0.1], [0.0, 0.3]])
    current_length_rates = torch.einsum("naj,nj->na", current_jacobian, joint_vel)
    command_length_rates = torch.einsum("naj,nj->na", command_jacobian, command_joint_vel)
    expected_force = (
        torch.tensor([10.0, 20.0]) * (command_lengths - current_lengths)
        + torch.tensor([1.0, 2.0]) * (command_length_rates - current_length_rates)
        + feedforward_force
    )
    expected_tau = torch.einsum("naj,na->nj", current_jacobian, expected_force)

    command = ArticulationActions(
        joint_positions=command_q.clone(),
        joint_velocities=command_joint_vel.clone(),
        joint_efforts=feedforward_force.clone(),
    )
    computed = actuator.compute(command, current_q, joint_vel)

    assert len(calls) == 2
    torch.testing.assert_close(calls[0], current_q)
    torch.testing.assert_close(calls[1], command_q)
    torch.testing.assert_close(computed.joint_efforts, expected_tau)
    torch.testing.assert_close(actuator._last_length_jacobian, current_jacobian)
    torch.testing.assert_close(actuator.display_joint_positions, current_lengths)
    torch.testing.assert_close(actuator.display_joint_velocities, current_length_rates)

    effort_chain = actuator.joint_position_effort_chain
    assert effort_chain is not None
    assert effort_chain.command_mode == "joint_position"
    assert effort_chain.actuator_kind == "linear"
    torch.testing.assert_close(effort_chain.command_joint_position, command_q)
    torch.testing.assert_close(effort_chain.command_joint_position_model, command_q)
    torch.testing.assert_close(effort_chain.calculated_joint_effort_model, expected_tau)
    torch.testing.assert_close(effort_chain.calculated_joint_effort, expected_tau)
    torch.testing.assert_close(effort_chain.converted_actuator_effort, expected_force)
    torch.testing.assert_close(effort_chain.actuator_output_effort, expected_force)
    torch.testing.assert_close(effort_chain.out_joint_effort_model, expected_tau)
    torch.testing.assert_close(effort_chain.out_joint_effort, expected_tau)
    torch.testing.assert_close(effort_chain.applied_joint_effort, computed.joint_efforts)


def test_dual_linear_output_joint_position_mode_uses_output_joint_pd():
    cfg = _make_linear_cfg(
        command_mode="output_joint_position",
        output_joint_stiffness={"ankle_pitch": 6.0, "ankle_roll": 7.0},
        output_joint_damping={"ankle_pitch": 2.0, "ankle_roll": 3.0},
        force_limit=[100.0, 100.0],
        display_joint_names=["linear_5_display", "linear_6_display"],
    )
    actuator = _make_linear_actuator(cfg)

    current_q = torch.zeros(2, 2)
    command_q = torch.tensor([[0.2, -0.1], [-0.3, 0.4]])
    current_lengths = torch.tensor([[1.0, 1.2], [0.8, 0.9]])
    current_jacobian = torch.tensor(
        [
            [[1.0, 0.0], [0.2, 1.0]],
            [[0.5, -0.5], [1.5, 0.5]],
        ]
    )
    calls = []

    def fake_compute_linear_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(q_model.clone())
        torch.testing.assert_close(q_model, current_q)
        return current_lengths, current_jacobian

    actuator.compute_linear_kinematics = fake_compute_linear_kinematics

    joint_vel = torch.tensor([[0.4, -0.2], [-0.3, 0.1]])
    command_joint_vel = torch.tensor([[0.5, -0.5], [0.1, 0.2]])
    feedforward_tau = torch.tensor([[0.2, -0.1], [0.0, 0.3]])
    current_length_rates = torch.einsum("naj,nj->na", current_jacobian, joint_vel)
    tau_q_model_command = (
        torch.tensor([6.0, 7.0]) * (command_q - current_q)
        + torch.tensor([2.0, 3.0]) * (command_joint_vel - joint_vel)
        + feedforward_tau
    )
    expected_force = torch.linalg.solve(current_jacobian.transpose(-1, -2), tau_q_model_command.unsqueeze(-1)).squeeze(
        -1
    )
    expected_tau = torch.einsum("naj,na->nj", current_jacobian, expected_force)

    command = ArticulationActions(
        joint_positions=command_q.clone(),
        joint_velocities=command_joint_vel.clone(),
        joint_efforts=feedforward_tau.clone(),
    )
    computed = actuator.compute(command, current_q, joint_vel)

    assert len(calls) == 1
    torch.testing.assert_close(calls[0], current_q)
    torch.testing.assert_close(computed.joint_efforts, expected_tau)
    torch.testing.assert_close(actuator._last_length_jacobian, current_jacobian)
    torch.testing.assert_close(actuator.display_joint_positions, current_lengths)
    torch.testing.assert_close(actuator.display_joint_velocities, current_length_rates)

    effort_chain = actuator.joint_position_effort_chain
    assert effort_chain is not None
    assert effort_chain.command_mode == "output_joint_position"
    assert effort_chain.actuator_kind == "linear"
    torch.testing.assert_close(effort_chain.command_joint_position, command_q)
    torch.testing.assert_close(effort_chain.command_joint_position_model, command_q)
    torch.testing.assert_close(effort_chain.calculated_joint_effort_model, tau_q_model_command)
    torch.testing.assert_close(effort_chain.calculated_joint_effort, tau_q_model_command)
    torch.testing.assert_close(effort_chain.converted_actuator_effort, expected_force)
    torch.testing.assert_close(effort_chain.actuator_output_effort, expected_force)
    torch.testing.assert_close(effort_chain.out_joint_effort_model, expected_tau)
    torch.testing.assert_close(effort_chain.out_joint_effort, expected_tau)
    torch.testing.assert_close(effort_chain.applied_joint_effort, computed.joint_efforts)


def test_dual_linear_output_joint_position_effort_chain_records_actuator_and_output_limits():
    cfg = _make_linear_cfg(
        command_mode="output_joint_position",
        output_joint_stiffness={"ankle_pitch": 10.0, "ankle_roll": 10.0},
        output_joint_damping=0.0,
        force_limit=[1.0, 0.5],
        output_torque_limit=[0.25, 10.0],
    )
    actuator = _make_linear_actuator(cfg)
    identity_jacobian = torch.eye(2).expand(2, 2, 2).clone()

    def fake_compute_linear_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(2, 2), identity_jacobian

    actuator.compute_linear_kinematics = fake_compute_linear_kinematics

    command_q = torch.tensor([[0.2, -0.2], [-0.3, 0.1]])
    computed = actuator.compute(
        ArticulationActions(joint_positions=command_q.clone()), torch.zeros(2, 2), torch.zeros(2, 2)
    )

    expected_joint_effort = 10.0 * command_q
    expected_actuator_effort = torch.clamp(
        expected_joint_effort,
        min=torch.tensor([-1.0, -0.5]),
        max=torch.tensor([1.0, 0.5]),
    )
    expected_applied_effort = torch.clamp(
        expected_actuator_effort,
        min=torch.tensor([-0.25, -10.0]),
        max=torch.tensor([0.25, 10.0]),
    )
    effort_chain = actuator.joint_position_effort_chain

    assert effort_chain is not None
    assert effort_chain.command_mode == "output_joint_position"
    torch.testing.assert_close(effort_chain.calculated_joint_effort, expected_joint_effort)
    torch.testing.assert_close(effort_chain.converted_actuator_effort, expected_joint_effort)
    torch.testing.assert_close(effort_chain.actuator_output_effort, expected_actuator_effort)
    torch.testing.assert_close(effort_chain.out_joint_effort, expected_actuator_effort)
    torch.testing.assert_close(effort_chain.applied_joint_effort, expected_applied_effort)
    torch.testing.assert_close(computed.joint_efforts, expected_applied_effort)


def test_dual_rotary_kinematics_constraint_jacobian_and_power_consistency():
    actuator = _make_rotary_actuator()
    q = torch.tensor([[0.0, 0.0], [0.04, -0.03]])
    qd = torch.tensor([[0.7, -0.4], [-0.2, 0.5]])
    motor_torque = torch.tensor([[2.0, -3.0], [1.5, 4.0]])

    motor_position, motor_jacobian = actuator.compute_motor_kinematics(q)
    motor_velocity = torch.einsum("naj,nj->na", motor_jacobian, qd)
    tau = torch.einsum("naj,na->nj", motor_jacobian, motor_torque)

    torch.testing.assert_close(
        actuator._last_constraint_error, torch.zeros_like(actuator._last_constraint_error), atol=1.0e-5, rtol=1.0e-5
    )
    eps = 1.0e-4
    finite_difference = torch.zeros_like(motor_jacobian)
    for joint_index in range(2):
        q_plus = q.clone()
        q_minus = q.clone()
        q_plus[:, joint_index] += eps
        q_minus[:, joint_index] -= eps
        motor_plus, _ = actuator.compute_motor_kinematics(q_plus)
        motor_minus, _ = actuator.compute_motor_kinematics(q_minus)
        finite_difference[:, :, joint_index] = (motor_plus - motor_minus) / (2.0 * eps)

    torch.testing.assert_close(motor_jacobian, finite_difference, rtol=2.0e-3, atol=2.0e-3)
    torch.testing.assert_close(torch.sum(motor_torque * motor_velocity, dim=-1), torch.sum(tau * qd, dim=-1))


def test_dual_rotary_inverse_kinematics_ignores_command_motor_position_limits():
    actuator = _make_rotary_actuator(
        _make_rotary_cfg(
            motor_phase_offset=[1.0, -1.0],
            motor_position_limit=[[-0.01, 0.01], [-0.01, 0.01]],
        )
    )
    q = torch.zeros(2, 2)

    motor_position, motor_jacobian = actuator.compute_motor_kinematics(q)

    assert torch.all(torch.abs(motor_position) > 0.01)
    eps = 1.0e-4
    finite_difference = torch.zeros_like(motor_jacobian)
    for joint_index in range(2):
        q_plus = q.clone()
        q_minus = q.clone()
        q_plus[:, joint_index] += eps
        q_minus[:, joint_index] -= eps
        motor_plus, _ = actuator.compute_motor_kinematics(q_plus)
        motor_minus, _ = actuator.compute_motor_kinematics(q_minus)
        finite_difference[:, :, joint_index] = (motor_plus - motor_minus) / (2.0 * eps)

    torch.testing.assert_close(motor_jacobian, finite_difference, rtol=2.0e-3, atol=2.0e-3)


def test_dual_rotary_motor_position_control_uses_direct_position_error():
    actuator = _make_rotary_actuator(
        _make_rotary_cfg(
            command_mode="motor_position",
            motor_stiffness=[1.0, 1.0],
            motor_damping=[0.0, 0.0],
        )
    )
    current_position = torch.tensor([[-0.3, 0.2], [-0.3, 0.2]])
    identity_jacobian = torch.eye(2).expand(2, 2, 2).clone()

    def fake_compute_motor_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return current_position, identity_jacobian

    actuator.compute_motor_kinematics = fake_compute_motor_kinematics
    command_position = torch.tensor([[0.4, -0.1], [0.4, -0.1]])
    computed = actuator.compute(
        ArticulationActions(joint_positions=command_position), torch.zeros(2, 2), torch.zeros(2, 2)
    )

    expected_effort = torch.tensor([[0.7, -0.3], [0.7, -0.3]])
    torch.testing.assert_close(computed.joint_efforts, expected_effort, atol=1.0e-6, rtol=1.0e-5)


def test_dual_rotary_joint_position_control_uses_direct_motor_position_error():
    actuator = _make_rotary_actuator(
        _make_rotary_cfg(
            command_mode="joint_position",
            motor_stiffness=[1.0, 1.0],
            motor_damping=[0.0, 0.0],
        )
    )
    current_position = torch.tensor([[-0.3, 0.2], [-0.3, 0.2]])
    command_position = torch.tensor([[0.4, -0.1], [0.4, -0.1]])
    identity_jacobian = torch.eye(2).expand(2, 2, 2).clone()
    call_count = 0

    def fake_compute_motor_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return current_position, identity_jacobian
        return command_position, identity_jacobian

    actuator.compute_motor_kinematics = fake_compute_motor_kinematics
    computed = actuator.compute(
        ArticulationActions(joint_positions=torch.zeros(2, 2)), torch.zeros(2, 2), torch.zeros(2, 2)
    )

    expected_effort = torch.tensor([[0.7, -0.3], [0.7, -0.3]])
    assert call_count == 2
    torch.testing.assert_close(computed.joint_efforts, expected_effort, atol=1.0e-6, rtol=1.0e-5)


def test_dual_rotary_compute_modes_and_limits():
    cfg = _make_rotary_cfg(command_mode="motor_effort", motor_torque_limit=[1.0, 2.0], output_torque_limit=[0.5, 0.5])
    actuator = _make_rotary_actuator(cfg)
    command = ArticulationActions(joint_efforts=torch.tensor([[3.0, -3.0], [-1.5, 1.5]]))
    computed = actuator.compute(command, torch.zeros(2, 2), torch.zeros(2, 2))

    assert computed.joint_positions is None
    assert computed.joint_velocities is None
    assert torch.all(torch.abs(computed.joint_efforts) <= 0.5)
    torch.testing.assert_close(computed.joint_efforts, actuator.applied_effort)

    cfg = _make_rotary_cfg(
        command_mode="output_joint_position",
        output_joint_stiffness={"ankle_pitch": 1.0, "ankle_roll": 1.0},
        output_joint_damping=0.0,
    )
    actuator = _make_rotary_actuator(cfg)
    q = torch.zeros(2, 2)
    q_command = torch.tensor([[0.05, -0.02], [0.03, 0.04]])
    motor_position, motor_jacobian = actuator.compute_motor_kinematics(q)
    current_constraint_error = actuator._last_constraint_error.clone()
    current_reachability_margin = actuator._last_reachability_margin.clone()
    current_constraint_unreachable = actuator._last_constraint_unreachable.clone()
    current_dead_point_denominator = actuator._last_dead_point_denominator.clone()
    current_dead_point_mask = actuator._last_dead_point_mask.clone()
    command = ArticulationActions(joint_positions=q_command)
    computed = actuator.compute(command, q, torch.zeros(2, 2))

    expected_motor_torque = torch.linalg.solve(motor_jacobian.transpose(-1, -2), q_command.unsqueeze(-1)).squeeze(-1)
    expected_tau = torch.einsum("naj,na->nj", motor_jacobian, expected_motor_torque)
    torch.testing.assert_close(computed.joint_efforts, expected_tau)
    torch.testing.assert_close(actuator._last_motor_jacobian, motor_jacobian)
    torch.testing.assert_close(actuator._last_constraint_error, current_constraint_error)
    torch.testing.assert_close(actuator._last_reachability_margin, current_reachability_margin)
    assert torch.equal(actuator._last_constraint_unreachable, current_constraint_unreachable)
    torch.testing.assert_close(actuator._last_dead_point_denominator, current_dead_point_denominator)
    assert torch.equal(actuator._last_dead_point_mask, current_dead_point_mask)

    effort_chain = actuator.joint_position_effort_chain
    assert effort_chain is not None
    assert effort_chain.command_mode == "output_joint_position"
    assert effort_chain.actuator_kind == "rotary"
    torch.testing.assert_close(effort_chain.command_joint_position, q_command)
    torch.testing.assert_close(effort_chain.calculated_joint_effort, q_command)
    torch.testing.assert_close(effort_chain.converted_actuator_effort, expected_motor_torque)
    torch.testing.assert_close(effort_chain.actuator_output_effort, expected_motor_torque)
    torch.testing.assert_close(effort_chain.out_joint_effort, expected_tau)
    torch.testing.assert_close(effort_chain.applied_joint_effort, computed.joint_efforts)


def test_dual_rotary_records_display_joint_state_for_visual_sync():
    cfg = _make_rotary_cfg(
        command_mode="motor_effort",
        display_joint_names=["motor_5_display", "motor_6_display"],
        display_joint_prim_paths=["/Robot/Visual/motor_5_joint", "/Robot/Visual/motor_6_joint"],
        display_joint_position_scale=[-1.0, 2.0],
        display_joint_position_offset=[0.3, -0.2],
    )
    actuator = _make_rotary_actuator(cfg)
    joint_pos = torch.tensor([[0.0, 0.0], [0.04, -0.03]])
    joint_vel = torch.tensor([[0.2, -0.1], [-0.3, 0.4]])

    q_model = actuator._to_model_position(joint_pos)
    qd_model = actuator._to_model_velocity(joint_vel)
    motor_position, motor_jacobian = actuator.compute_motor_kinematics(q_model)
    motor_velocity = torch.einsum("naj,nj->na", motor_jacobian, qd_model)

    command = ArticulationActions(joint_efforts=torch.zeros(2, 2))
    actuator.compute(command, joint_pos, joint_vel)

    scale = torch.tensor([-1.0, 2.0])
    offset = torch.tensor([0.3, -0.2])
    torch.testing.assert_close(actuator.display_joint_positions, motor_position * scale + offset)
    torch.testing.assert_close(actuator.display_joint_velocities, motor_velocity * scale)

    names, positions, velocities = actuator.get_display_joint_state()
    assert names == ["motor_5_display", "motor_6_display"]
    assert actuator.display_joint_prim_paths == ["/Robot/Visual/motor_5_joint", "/Robot/Visual/motor_6_joint"]
    torch.testing.assert_close(positions, actuator.display_joint_positions)
    torch.testing.assert_close(velocities, actuator.display_joint_velocities)


def test_dual_rotary_records_revolute_pair_rod_pose_display_target():
    display_names = ["rotary_5_aim_yaw", "rotary_5_aim_pitch"]
    cfg = _make_rotary_cfg(
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=display_names,
                joint_type="revolute_pair",
                source="rotary_rod_pose",
                actuator_index=0,
                joint_prim_paths=["/Robot/Visual/rotary_5_yaw_joint", "/Robot/Visual/rotary_5_pitch_joint"],
                joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
                reference_line_start=[1.0, 0.5, 0.1],
                reference_line_end=[1.0, 0.0, 0.0],
            )
        ],
    )
    actuator = _make_rotary_actuator(cfg)

    position, velocity, _ = actuator.compute_actuator_state(torch.zeros(2, 2))

    assert position.shape == (2, 2)
    assert velocity is None
    names, display_position, display_velocity = actuator.get_display_joint_state()
    assert names == display_names
    assert actuator.display_joint_prim_paths == [
        "/Robot/Visual/rotary_5_yaw_joint",
        "/Robot/Visual/rotary_5_pitch_joint",
    ]
    assert display_position.shape == (2, 2)
    assert display_velocity.shape == (2, 2)
    torch.testing.assert_close(display_position, torch.zeros_like(display_position), atol=1.0e-6, rtol=1.0e-6)
    torch.testing.assert_close(display_velocity, torch.zeros_like(display_velocity))


def test_dual_rotary_joint_position_mode_keeps_current_rod_display_state():
    joint_axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    reference_line_start = [1.0, 0.5, 0.0]
    reference_line_end = [1.0, 0.0, 0.0]
    cfg = _make_rotary_cfg(
        command_mode="joint_position",
        display_joint_targets=[
            ParallelTransmissionDisplayJointTargetCfg(
                joint_names=["rotary_5_aim_yaw", "rotary_5_aim_pitch"],
                joint_type="revolute_pair",
                source="rotary_rod_pose",
                actuator_index=0,
                joint_axes=joint_axes,
                reference_line_start=reference_line_start,
                reference_line_end=reference_line_end,
            )
        ],
    )
    actuator = _make_rotary_actuator(cfg)
    current_q = torch.tensor([[0.03, -0.02], [-0.04, 0.025]])
    current_qd = torch.tensor([[0.2, -0.1], [-0.3, 0.4]])
    command_q = torch.tensor([[-0.02, 0.035], [0.02, -0.03]])

    actuator.compute_actuator_state(current_q, current_qd)
    expected_display_position = actuator.display_joint_positions.clone()
    expected_display_velocity = actuator.display_joint_velocities.clone()

    actuator.compute(ArticulationActions(joint_positions=command_q), current_q, current_qd)

    torch.testing.assert_close(actuator.display_joint_positions, expected_display_position)
    torch.testing.assert_close(actuator.display_joint_velocities, expected_display_velocity)


def test_dual_rotary_compute_actuator_state_updates_telemetry_and_display():
    cfg = _make_rotary_cfg(
        display_joint_names=["motor_5_display", "motor_6_display"],
        display_joint_position_scale=[-1.0, 2.0],
        display_joint_position_offset=[0.3, -0.2],
        pitch_limit=(-0.5, 0.5),
        roll_limit=(-0.4, 0.4),
    )
    actuator = _make_rotary_actuator(cfg)
    joint_pos = torch.tensor([[0.0, 0.0], [0.04, -0.03]])
    joint_vel = torch.tensor([[0.2, -0.1], [-0.3, 0.4]])

    q_model = actuator._to_model_position(joint_pos)
    qd_model = actuator._to_model_velocity(joint_vel)
    expected_position, expected_jacobian = actuator.compute_motor_kinematics(q_model)
    expected_velocity = torch.einsum("naj,nj->na", expected_jacobian, qd_model)

    position, velocity, jacobian = actuator.compute_actuator_state(joint_pos, joint_vel)

    torch.testing.assert_close(position, expected_position)
    torch.testing.assert_close(velocity, expected_velocity)
    torch.testing.assert_close(jacobian, expected_jacobian)
    torch.testing.assert_close(actuator.jacobian_det, torch.linalg.det(jacobian))
    torch.testing.assert_close(actuator.jacobian_cond, torch.linalg.cond(jacobian))
    assert actuator.jacobian_is_singular.dtype == torch.bool

    limits = actuator.output_position_limit
    expected_margin = torch.minimum(q_model - limits[:, 0], limits[:, 1] - q_model)
    torch.testing.assert_close(actuator.position_limit_margin, expected_margin)

    scale = torch.tensor([-1.0, 2.0])
    offset = torch.tensor([0.3, -0.2])
    torch.testing.assert_close(actuator.display_joint_positions, position * scale + offset)
    torch.testing.assert_close(actuator.display_joint_velocities, velocity * scale)


def test_dual_rotary_motor_position_mode_applies_pd_and_torque_limits():
    cfg = _make_rotary_cfg(
        command_mode="motor_position",
        motor_position_limit=[[-0.1, 0.2], [-0.25, 0.35]],
        motor_velocity_limit=[0.3, 0.15],
        motor_torque_limit=[1.0, 1.5],
        motor_stiffness=[5.0, 6.0],
        motor_damping=[2.0, 3.0],
    )
    actuator = _make_rotary_actuator(cfg)

    motor_position = torch.tensor([[0.1, -0.2], [0.3, 0.4]])
    motor_jacobian = torch.tensor(
        [
            [[2.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.5], [-0.5, 1.5]],
        ]
    )

    def fake_compute_motor_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return motor_position, motor_jacobian

    actuator.compute_motor_kinematics = fake_compute_motor_kinematics

    joint_vel = torch.tensor([[0.2, -0.1], [-0.4, 0.3]])
    command_motor_position = torch.tensor([[0.4, -0.5], [0.0, 0.2]])
    command_motor_velocity = torch.tensor([[0.5, -0.4], [-0.2, 0.4]])
    feedforward_torque = torch.tensor([[0.2, -0.3], [0.1, 0.2]])
    expected_motor_position = torch.tensor([[0.2, -0.25], [0.0, 0.2]])
    expected_motor_velocity = torch.tensor([[0.3, -0.15], [-0.2, 0.15]])
    current_motor_velocity = torch.einsum("naj,nj->na", motor_jacobian, joint_vel)
    expected_motor_torque = (
        torch.tensor([5.0, 6.0]) * (expected_motor_position - motor_position)
        + torch.tensor([2.0, 3.0]) * (expected_motor_velocity - current_motor_velocity)
        + feedforward_torque
    )
    expected_motor_torque = torch.clamp(
        expected_motor_torque, min=torch.tensor([-1.0, -1.5]), max=torch.tensor([1.0, 1.5])
    )
    expected_tau = torch.einsum("naj,na->nj", motor_jacobian, expected_motor_torque)

    command = ArticulationActions(
        joint_positions=command_motor_position.clone(),
        joint_velocities=command_motor_velocity.clone(),
        joint_efforts=feedforward_torque.clone(),
    )
    computed = actuator.compute(command, torch.zeros(2, 2), joint_vel)

    torch.testing.assert_close(computed.joint_efforts, expected_tau)


def test_dual_rotary_joint_position_mode_uses_command_motor_kinematics():
    cfg = _make_rotary_cfg(
        command_mode="joint_position",
        motor_torque_limit=[100.0, 100.0],
        motor_stiffness=[5.0, 6.0],
        motor_damping=[2.0, 3.0],
    )
    actuator = _make_rotary_actuator(cfg)

    current_q = torch.zeros(2, 2)
    command_q = torch.tensor([[0.05, -0.02], [0.03, 0.04]])
    motor_position = torch.tensor([[0.1, -0.2], [0.3, 0.4]])
    motor_position_command = torch.tensor([[0.15, -0.1], [0.2, 0.55]])
    motor_jacobian = torch.tensor(
        [
            [[2.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.5], [-0.5, 1.5]],
        ]
    )
    motor_jacobian_command = torch.tensor(
        [
            [[1.5, 0.2], [0.1, 1.2]],
            [[0.8, 0.3], [-0.4, 1.1]],
        ]
    )
    calls = []

    def fake_compute_motor_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(q_model.clone())
        if len(calls) == 1:
            torch.testing.assert_close(q_model, current_q)
            return motor_position, motor_jacobian
        torch.testing.assert_close(q_model, command_q)
        return motor_position_command, motor_jacobian_command

    actuator.compute_motor_kinematics = fake_compute_motor_kinematics

    joint_vel = torch.tensor([[0.2, -0.1], [-0.4, 0.3]])
    command_joint_vel = torch.tensor([[0.3, -0.2], [-0.1, 0.4]])
    feedforward_torque = torch.tensor([[0.2, -0.3], [0.1, 0.2]])
    motor_velocity = torch.einsum("naj,nj->na", motor_jacobian, joint_vel)
    command_motor_velocity = torch.einsum("naj,nj->na", motor_jacobian_command, command_joint_vel)
    expected_motor_torque = (
        torch.tensor([5.0, 6.0]) * (motor_position_command - motor_position)
        + torch.tensor([2.0, 3.0]) * (command_motor_velocity - motor_velocity)
        + feedforward_torque
    )
    expected_tau = torch.einsum("naj,na->nj", motor_jacobian, expected_motor_torque)

    command = ArticulationActions(
        joint_positions=command_q.clone(),
        joint_velocities=command_joint_vel.clone(),
        joint_efforts=feedforward_torque.clone(),
    )
    computed = actuator.compute(command, current_q, joint_vel)

    assert len(calls) == 2
    torch.testing.assert_close(calls[0], current_q)
    torch.testing.assert_close(calls[1], command_q)
    torch.testing.assert_close(computed.joint_efforts, expected_tau)
    torch.testing.assert_close(actuator._last_motor_jacobian, motor_jacobian)

    effort_chain = actuator.joint_position_effort_chain
    assert effort_chain is not None
    assert effort_chain.command_mode == "joint_position"
    assert effort_chain.actuator_kind == "rotary"
    torch.testing.assert_close(effort_chain.command_joint_position, command_q)
    torch.testing.assert_close(effort_chain.command_joint_position_model, command_q)
    torch.testing.assert_close(effort_chain.calculated_joint_effort_model, expected_tau)
    torch.testing.assert_close(effort_chain.calculated_joint_effort, expected_tau)
    torch.testing.assert_close(effort_chain.converted_actuator_effort, expected_motor_torque)
    torch.testing.assert_close(effort_chain.actuator_output_effort, expected_motor_torque)
    torch.testing.assert_close(effort_chain.out_joint_effort_model, expected_tau)
    torch.testing.assert_close(effort_chain.out_joint_effort, expected_tau)
    torch.testing.assert_close(effort_chain.applied_joint_effort, computed.joint_efforts)


def test_dual_rotary_joint_effort_mode_solves_motor_space_then_reclips():
    cfg = _make_rotary_cfg(command_mode="joint_effort", motor_torque_limit=[1.0, 1.5])
    actuator = _make_rotary_actuator(cfg)

    motor_position = torch.zeros(2, 2)
    motor_jacobian = torch.tensor(
        [
            [[2.0, 0.0], [0.0, 0.5]],
            [[1.0, 1.0], [0.0, 2.0]],
        ]
    )

    def fake_compute_motor_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return motor_position, motor_jacobian

    actuator.compute_motor_kinematics = fake_compute_motor_kinematics

    desired_joint_effort = torch.tensor([[4.0, 1.0], [2.0, 3.0]])
    expected_motor_torque = torch.linalg.solve(
        motor_jacobian.transpose(-1, -2), desired_joint_effort.unsqueeze(-1)
    ).squeeze(-1)
    expected_motor_torque = torch.clamp(
        expected_motor_torque, min=torch.tensor([-1.0, -1.5]), max=torch.tensor([1.0, 1.5])
    )
    expected_tau = torch.einsum("naj,na->nj", motor_jacobian, expected_motor_torque)

    command = ArticulationActions(joint_efforts=desired_joint_effort.clone())
    computed = actuator.compute(command, torch.zeros(2, 2), torch.zeros(2, 2))

    torch.testing.assert_close(computed.joint_efforts, expected_tau)


def test_dual_rotary_joint_effort_mode_uses_pseudoinverse_for_singular_jacobian():
    actuator = _make_rotary_actuator(_make_rotary_cfg(command_mode="joint_effort", jacobian_det_min=0.1))
    singular_jacobian = torch.tensor(
        [
            [[1.0, 0.0], [2.0, 0.0]],
            [[1.5, 0.5], [0.0, 1.0]],
        ]
    )

    def fake_compute_motor_kinematics(q_model: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(2, 2), singular_jacobian

    actuator.compute_motor_kinematics = fake_compute_motor_kinematics

    desired_output_effort = torch.tensor([[2.0, 1.0], [3.0, 0.5]])
    matrix = singular_jacobian.transpose(-1, -2)
    expected_motor_torque = torch.empty_like(desired_output_effort)
    expected_motor_torque[0] = torch.linalg.pinv(matrix[0]) @ desired_output_effort[0]
    expected_motor_torque[1] = torch.linalg.solve(matrix[1], desired_output_effort[1])
    expected_tau = torch.einsum("naj,na->nj", singular_jacobian, expected_motor_torque)

    computed = actuator.compute(
        ArticulationActions(joint_efforts=desired_output_effort.clone()), torch.zeros(2, 2), torch.zeros(2, 2)
    )

    assert actuator._last_jacobian_is_singular.tolist() == [True, False]
    torch.testing.assert_close(computed.joint_efforts, expected_tau)


def test_dual_rotary_compute_motor_kinematics_clamps_unreachable_geometry():
    cfg = _make_rotary_cfg(
        virtual_motor_names=["ankle_motor_5", "ankle_motor_6"],
        foot_anchor_5_xform="/Robot/Markers/foot_anchor_5",
        foot_anchor_6_xform="/Robot/Markers/foot_anchor_6",
        motor_center_5_xform="/Robot/Markers/motor_center_5",
        motor_center_6_xform="/Robot/Markers/motor_center_6",
        crank_frame_5_xform="/Robot/Markers/crank_frame_5",
        crank_frame_6_xform="/Robot/Markers/crank_frame_6",
        crank_pin_reference_5_xform="/Robot/Markers/crank_pin_reference_5",
        crank_pin_reference_6_xform="/Robot/Markers/crank_pin_reference_6",
    )
    actuator = _make_rotary_actuator(cfg)

    point_positions = torch.zeros(2, 2, 3)
    point_jacobians = torch.ones(2, 2, 2, 3)
    rotation = torch.eye(3).expand(2, 3, 3)
    translation = torch.zeros(2, 3)

    def fake_pitch_roll_compute(q_model: torch.Tensor, local_points: torch.Tensor):
        return point_positions, point_jacobians, rotation, translation

    actuator._pitch_roll_kinematics.compute = fake_pitch_roll_compute

    def fake_compute_crank_pin(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        crank_pin = point_positions.clone()
        crank_pin[..., 0] = 1.0
        crank_derivative = torch.zeros_like(point_positions)
        crank_derivative[..., 0] = 1.0
        return crank_pin, crank_derivative

    actuator._compute_crank_pin = fake_compute_crank_pin

    motor_position, motor_jacobian = actuator.compute_motor_kinematics(torch.zeros(2, 2))

    assert actuator.virtual_motor_names == ["ankle_motor_5", "ankle_motor_6"]
    assert actuator.geometry_xform_paths["motor_center_5"] == "/Robot/Markers/motor_center_5"
    assert torch.all(torch.isfinite(motor_position))
    torch.testing.assert_close(motor_jacobian, torch.zeros_like(motor_jacobian))
    assert torch.all(actuator._last_reachability_margin < 0.0)
    assert torch.all(actuator.constraint_unreachable)
    torch.testing.assert_close(actuator._last_dead_point_denominator, torch.ones(2, 2))
    assert not torch.any(actuator._last_dead_point_mask)
    assert torch.all(actuator.is_singular)


def test_dual_rotary_compute_motor_kinematics_fails_closed_at_dead_point():
    actuator = _make_rotary_actuator()
    original_compute_crank_pin = actuator._compute_crank_pin

    def fake_compute_crank_pin(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        crank_pin, _ = original_compute_crank_pin(phi)
        return crank_pin, torch.zeros_like(crank_pin)

    actuator._compute_crank_pin = fake_compute_crank_pin
    motor_position, motor_jacobian = actuator.compute_motor_kinematics(torch.zeros(2, 2))

    assert torch.all(torch.isfinite(motor_position))
    assert not torch.any(actuator.constraint_unreachable)
    assert torch.all(actuator.dead_point_is_singular)
    torch.testing.assert_close(actuator.dead_point_denominator, torch.zeros(2, 2))
    torch.testing.assert_close(motor_jacobian, torch.zeros_like(motor_jacobian))
    assert torch.all(actuator.is_singular)


def test_invalid_kinematic_joint_order_is_rejected():
    with pytest.raises(ValueError, match="kinematic_joint_order"):
        _make_linear_actuator(_make_linear_cfg(kinematic_joint_order=["pitch", "pitch"]))


def test_mismatched_output_joint_names_are_rejected():
    with pytest.raises(ValueError, match="output_joint_names"):
        _make_linear_actuator(_make_linear_cfg(output_joint_names=["ankle_pitch", "ankle_yaw"]))


def test_display_joint_metadata_lengths_are_rejected():
    with pytest.raises(ValueError, match="display_joint_names"):
        _make_linear_actuator(_make_linear_cfg(display_joint_names=["linear_5_display"]))

    with pytest.raises(ValueError, match="display_joint_prim_paths"):
        _make_linear_actuator(
            _make_linear_cfg(
                display_joint_names=["linear_5_display", "linear_6_display"],
                display_joint_prim_paths=["/Robot/Visual/linear_5_joint"],
            )
        )

    with pytest.raises(ValueError, match="display_joint_prim_paths require display_joint_names"):
        _make_linear_actuator(
            _make_linear_cfg(
                display_joint_prim_paths=["/Robot/Visual/linear_5_joint", "/Robot/Visual/linear_6_joint"],
            )
        )


def test_output_joint_and_virtual_motor_metadata_lengths_are_rejected():
    with pytest.raises(ValueError, match="output_joint_prim_paths"):
        _make_linear_actuator(_make_linear_cfg(output_joint_prim_paths=["/Robot/pitch_joint"]))

    with pytest.raises(ValueError, match="virtual_motor_names"):
        _make_rotary_actuator(_make_rotary_cfg(virtual_motor_names=["motor_5"]))


def test_invalid_orientation_and_jacobian_threshold_configs_are_rejected():
    with pytest.raises(ValueError, match=r"Expected shape \(3, 3\)"):
        _make_linear_actuator(
            _make_linear_cfg(
                foot_frame_orientation=[
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ]
            )
        )

    with pytest.raises(ValueError, match="foot_frame_orientation must be an orthonormal rotation matrix"):
        _make_linear_actuator(
            _make_linear_cfg(
                foot_frame_orientation=[
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 1.0, 1.0],
                ]
            )
        )

    with pytest.raises(ValueError, match="joint_axes"):
        _make_linear_actuator(_make_linear_cfg(joint_axes=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))

    with pytest.raises(ValueError, match="jacobian_det_min must be finite and non-negative"):
        _make_linear_actuator(_make_linear_cfg(jacobian_det_min=-1.0))

    with pytest.raises(ValueError, match="jacobian_det_min must be finite and non-negative"):
        _make_linear_actuator(_make_linear_cfg(jacobian_det_min=float("nan")))

    with pytest.raises(ValueError, match="jacobian_det_min must be finite and non-negative"):
        _make_linear_actuator(_make_linear_cfg(jacobian_det_min=float("inf")))

    with pytest.raises(ValueError, match="jacobian_cond_max must be positive"):
        _make_linear_actuator(_make_linear_cfg(jacobian_cond_max=0.0))

    with pytest.raises(ValueError, match="jacobian_cond_max must be positive"):
        _make_linear_actuator(_make_linear_cfg(jacobian_cond_max=float("nan")))

    actuator = _make_linear_actuator(_make_linear_cfg(jacobian_cond_max=float("inf")))
    assert actuator.jacobian_cond_max == float("inf")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"joint_sign": [0.0, 1.0]}, "joint_sign"),
        ({"pitch_limit": 0.2}, "pitch_limit"),
        ({"roll_limit": [0.2]}, "roll_limit"),
        ({"pitch_limit": (0.2, -0.2)}, "pitch_limit"),
        ({"stiffness": {"ankle_pitch": -1.0, "ankle_roll": 1.0}}, "stiffness"),
        ({"damping": {"ankle_pitch": -1.0, "ankle_roll": 1.0}}, "damping"),
        ({"output_joint_stiffness": [-1.0, 1.0]}, "output_joint_stiffness"),
        ({"output_joint_damping": [-1.0, 1.0]}, "output_joint_damping"),
        ({"output_torque_limit": [-1.0, 1.0]}, "output_torque_limit"),
        ({"length_limit": 0.2}, "length_limit"),
        ({"length_limit": [0.02, 0.18]}, "length_limit"),
        ({"linear_velocity_limit": [-1.0, 1.0]}, "linear_velocity_limit"),
        ({"force_limit": [-1.0, 1.0]}, "force_limit"),
        ({"linear_stiffness": [-1.0, 1.0]}, "linear_stiffness"),
        ({"linear_damping": [-1.0, 1.0]}, "linear_damping"),
    ],
)
def test_dual_linear_rejects_invalid_sign_and_limit_configs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _make_linear_actuator(_make_linear_cfg(**kwargs))


def test_dual_linear_default_length_limit_keeps_physical_lower_bound():
    actuator = _make_linear_actuator()

    torch.testing.assert_close(actuator.length_limit[:, 0], torch.zeros(2))
    assert torch.all(torch.isinf(actuator.length_limit[:, 1]))


def test_dual_rotary_rejects_non_orthogonal_crank_axes():
    with pytest.raises(ValueError, match="crank_y_axes"):
        _make_rotary_actuator(
            _make_rotary_cfg(
                crank_y_axes=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            )
        )

    with pytest.raises(ValueError, match="orthogonal"):
        _make_rotary_actuator(
            _make_rotary_cfg(
                crank_y_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                crank_z_axes=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            )
        )


def test_dual_rotary_accepts_scalar_motor_position_limit():
    actuator = _make_rotary_actuator(_make_rotary_cfg(motor_position_limit=1.25))

    expected = torch.tensor([[-1.25, 1.25], [-1.25, 1.25]])
    torch.testing.assert_close(actuator.motor_position_limit, expected)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"crank_radius": [0.0, 0.1]}, "crank_radius"),
        ({"rod_length": [0.5, -0.1]}, "rod_length"),
        ({"branch_sign": [0.0, 1.0]}, "branch_sign"),
        ({"motor_sign": [0.0, 1.0]}, "motor_sign"),
        ({"stiffness": {"ankle_pitch": -1.0, "ankle_roll": 1.0}}, "stiffness"),
        ({"damping": {"ankle_pitch": -1.0, "ankle_roll": 1.0}}, "damping"),
        ({"output_joint_stiffness": [-1.0, 1.0]}, "output_joint_stiffness"),
        ({"output_joint_damping": [-1.0, 1.0]}, "output_joint_damping"),
        ({"motor_position_limit": [0.0, 1.0]}, "motor_position_limit"),
        ({"motor_velocity_limit": [-1.0, 1.0]}, "motor_velocity_limit"),
        ({"motor_torque_limit": [-1.0, 1.0]}, "motor_torque_limit"),
        ({"motor_stiffness": [-1.0, 1.0]}, "motor_stiffness"),
        ({"motor_damping": [-1.0, 1.0]}, "motor_damping"),
        ({"constraint_phi_min": 0.0}, "constraint_phi_min"),
        ({"constraint_phi_min": float("nan")}, "constraint_phi_min"),
    ],
)
def test_dual_rotary_rejects_invalid_physical_and_limit_configs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _make_rotary_actuator(_make_rotary_cfg(**kwargs))
