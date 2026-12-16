# Copyright (c) 2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

r"""Benchmark full and runtime-only pitch/roll actuators and verify numerical parity.

Windows example:

.. code-block:: powershell

    .\isaaclab.bat -p scripts\benchmarks\benchmark_parallel_transmission_actuator.py `
        --headless --device cuda:0 --num-envs 16384 --kind both --command-mode joint_position
"""

import argparse
import math
import time
from dataclasses import dataclass

from isaaclab.app import AppLauncher

LINEAR_COMMAND_MODES = (
    "linear_position",
    "stretch_diff",
    "joint_position",
    "output_joint_position",
    "joint_effort",
)
ROTARY_COMMAND_MODES = (
    "motor_position",
    "joint_position",
    "output_joint_position",
    "motor_effort",
    "joint_effort",
)
SHARED_COMMAND_MODES = tuple(mode for mode in LINEAR_COMMAND_MODES if mode in ROTARY_COMMAND_MODES)
ALL_COMMAND_MODES = tuple(dict.fromkeys((*LINEAR_COMMAND_MODES, *ROTARY_COMMAND_MODES)))


parser = argparse.ArgumentParser(
    description="Benchmark actuator compute latency and verify full/fast numerical parity."
)
parser.add_argument("--num-envs", type=int, default=16384, help="Number of batched actuator instances.")
parser.add_argument("--steps", type=int, default=200, help="Number of measured compute calls.")
parser.add_argument("--warmup-steps", type=int, default=20, help="Number of warm-up compute calls.")
parser.add_argument("--seed", type=int, default=0, help="Random seed used to generate the benchmark state.")
parser.add_argument(
    "--feedback-mode",
    choices=("joint_state", "drive_state"),
    default="joint_state",
    help="Use native output state or reconstruct it from ideal drive encoders.",
)
parser.add_argument(
    "--joint-position-limit",
    type=float,
    default=0.05,
    help=(
        "Half-width of the uniformly sampled output-joint workspace. The default keeps the benchmark's synthetic "
        "rotary geometry reachable and away from transmission singularities."
    ),
)
parser.add_argument("--kind", choices=["linear", "rotary", "both"], default="both", help="Actuator type.")
parser.add_argument(
    "--command-mode",
    choices=ALL_COMMAND_MODES,
    default="joint_position",
    help=f"Control mode. With --kind both, valid modes are {', '.join(SHARED_COMMAND_MODES)}.",
)
parser.add_argument(
    "--full-rod-display",
    action="store_true",
    help="Enable one two-axis rod display target on the full model to measure development UI overhead.",
)
parser.add_argument(
    "--error-atol",
    type=float,
    default=1.0e-4,
    help="Absolute tolerance for full/fast effort and control-state parity checks.",
)
parser.add_argument(
    "--error-rtol",
    type=float,
    default=1.0e-3,
    help="Relative tolerance for full/fast effort and control-state parity checks.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

selected_kinds = ("linear", "rotary") if args_cli.kind == "both" else (args_cli.kind,)
valid_modes = {"linear": LINEAR_COMMAND_MODES, "rotary": ROTARY_COMMAND_MODES}
for selected_kind in selected_kinds:
    if args_cli.command_mode not in valid_modes[selected_kind]:
        parser.error(f"--command-mode {args_cli.command_mode!r} is not valid for --kind {args_cli.kind!r}.")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest of imports follows."""

import torch

from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.actuators import (
    DriveFeedbackCfg,
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
    FastDualRotaryCrankPitchRollActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
)

JOINT_NAMES = ["ankle_pitch", "ankle_roll"]


@dataclass(frozen=True)
class ErrorMetrics:
    """Error summary for one full/fast tensor comparison."""

    max_abs: float
    rmse: float
    relative_l2: float
    mismatch_count: int
    element_count: int

    @property
    def passed(self) -> bool:
        return self.mismatch_count == 0


def make_display_target(kind: str) -> ParallelTransmissionDisplayJointTargetCfg:
    if kind == "linear":
        start = [0.4, 0.0, 0.0]
        end = [0.0, 0.2, 0.0]
        source = "linear_rod_pose"
    else:
        start = [1.0, 0.5, 0.1]
        end = [1.0, 0.0, 0.0]
        source = "rotary_rod_pose"
    return ParallelTransmissionDisplayJointTargetCfg(
        joint_names=[f"{kind}_rod_yaw", f"{kind}_rod_pitch"],
        joint_type="revolute_pair",
        source=source,
        actuator_index=0,
        joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        reference_line_start=start,
        reference_line_end=end,
    )


def make_cfg(kind: str, *, fast: bool):
    common = dict(
        joint_names_expr=JOINT_NAMES,
        output_joint_names=JOINT_NAMES,
        command_mode=args_cli.command_mode,
        joint_axes=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        joint_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        foot_frame_position=[0.0, 0.0, 0.0],
        output_joint_stiffness=[20.0, 20.0],
        output_joint_damping=[1.0, 1.0],
    )
    if args_cli.feedback_mode == "drive_state":
        common.update(
            feedback_mode="drive_state",
            drive_feedback=DriveFeedbackCfg(
                initial_joint_position=[0.0, 0.0],
                joint_position_limits=[[-args_cli.joint_position_limit, args_cli.joint_position_limit]] * 2,
            ),
        )
    if not fast and args_cli.full_rod_display:
        common["display_joint_targets"] = [make_display_target(kind)]

    if kind == "linear":
        cfg_type = FastDualLinearPitchRollActuatorCfg if fast else DualLinearPitchRollActuatorCfg
        return cfg_type(
            **common,
            base_anchors=[[0.4, 0.0, 0.0], [0.0, 0.4, 0.0]],
            foot_anchors=[[0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
            length_limit=[[0.0, 2.0], [0.0, 2.0]],
            linear_velocity_limit=[10.0, 10.0],
            force_limit=[1000.0, 1000.0],
            linear_stiffness=[100.0, 100.0],
            linear_damping=[5.0, 5.0],
        )

    cfg_type = FastDualRotaryCrankPitchRollActuatorCfg if fast else DualRotaryCrankPitchRollActuatorCfg
    return cfg_type(
        **common,
        foot_anchors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        motor_centers=[[1.0, 0.5, 0.0], [-0.5, 1.0, 0.0]],
        crank_y_axes=[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        crank_z_axes=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        crank_radius=[0.1, 0.1],
        rod_length=[0.50990194, 0.50990194],
        motor_position_limit=[[-4.0, 4.0], [-4.0, 4.0]],
        motor_velocity_limit=[10.0, 10.0],
        motor_torque_limit=[1000.0, 1000.0],
        motor_stiffness=[100.0, 100.0],
        motor_damping=[5.0, 5.0],
    )


def make_actuator(kind: str, *, fast: bool):
    cfg = make_cfg(kind, fast=fast)
    return cfg.class_type(
        cfg,
        joint_names=JOINT_NAMES,
        joint_ids=torch.tensor([0, 1], device=args_cli.device),
        num_envs=args_cli.num_envs,
        device=args_cli.device,
    )


def synchronize():
    if args_cli.device.startswith("cuda"):
        torch.cuda.synchronize(args_cli.device)


def run_compute(actuator, action, joint_pos, joint_vel):
    position_command = action.joint_positions
    velocity_command = action.joint_velocities
    effort_command = action.joint_efforts
    for _ in range(args_cli.warmup_steps):
        action.joint_positions = position_command
        action.joint_velocities = velocity_command
        action.joint_efforts = effort_command
        actuator.compute(action, joint_pos, joint_vel)

    synchronize()
    start = time.perf_counter()
    for _ in range(args_cli.steps):
        action.joint_positions = position_command
        action.joint_velocities = velocity_command
        action.joint_efforts = effort_command
        actuator.compute(action, joint_pos, joint_vel)
    synchronize()
    return 1000.0 * (time.perf_counter() - start) / args_cli.steps


def clone_action(action: ArticulationActions) -> ArticulationActions:
    return ArticulationActions(
        joint_positions=None if action.joint_positions is None else action.joint_positions.clone(),
        joint_velocities=None if action.joint_velocities is None else action.joint_velocities.clone(),
        joint_efforts=None if action.joint_efforts is None else action.joint_efforts.clone(),
    )


def compute_error_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> ErrorMetrics:
    """Reduce one full/fast tensor comparison outside the timed benchmark loop."""
    error = candidate - reference
    absolute_error = error.abs()
    tolerance = args_cli.error_atol + args_cli.error_rtol * reference.abs()
    max_abs = absolute_error.max()
    rmse = error.square().mean().sqrt()
    relative_l2 = torch.linalg.vector_norm(error) / torch.linalg.vector_norm(reference).clamp_min(
        torch.finfo(reference.dtype).eps
    )
    finite = torch.isfinite(reference) & torch.isfinite(candidate)
    mismatch_count = torch.count_nonzero((~finite) | (absolute_error > tolerance))
    synchronize()
    return ErrorMetrics(
        max_abs=max_abs.item(),
        rmse=rmse.item(),
        relative_l2=relative_l2.item(),
        mismatch_count=mismatch_count.item(),
        element_count=absolute_error.numel(),
    )


def compare_output_effort(full_actuator, fast_actuator, action, joint_pos, joint_vel) -> ErrorMetrics:
    """Compare full and fast output efforts without including reductions in benchmark timing."""
    full_result = full_actuator.compute(clone_action(action), joint_pos, joint_vel)
    fast_result = fast_actuator.compute(clone_action(action), joint_pos, joint_vel)
    full_effort = full_result.joint_efforts
    fast_effort = fast_result.joint_efforts
    if full_effort is None or fast_effort is None:
        raise RuntimeError("Parallel-transmission compute did not return joint efforts.")
    return compute_error_metrics(full_effort, fast_effort)


def compare_control_state(full_actuator, fast_actuator, joint_pos, joint_vel) -> tuple[ErrorMetrics, ErrorMetrics]:
    """Compare mode-aware position and velocity feedback outside benchmark timing."""
    full_position, full_velocity = full_actuator.compute_control_state(joint_pos, joint_vel)
    fast_position, fast_velocity = fast_actuator.compute_control_state(joint_pos, joint_vel)
    if full_velocity is None or fast_velocity is None:
        raise RuntimeError("Control-state comparison requested velocity feedback but received None.")
    return (
        compute_error_metrics(full_position, fast_position),
        compute_error_metrics(full_velocity, fast_velocity),
    )


def make_action(full_actuator, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> ArticulationActions:
    """Build a valid command in the selected mode's coordinate space."""
    if args_cli.command_mode in ("joint_effort", "motor_effort"):
        return ArticulationActions(joint_efforts=torch.full_like(joint_pos, 0.1))

    if args_cli.command_mode in ("joint_position", "output_joint_position"):
        position_command = joint_pos + 0.01
    else:
        control_position, _ = full_actuator.compute_control_state(joint_pos, joint_vel)
        if args_cli.command_mode == "stretch_diff":
            position_command = torch.stack(
                (
                    0.5 * (control_position[:, 0] + control_position[:, 1]) + 0.01,
                    0.5 * (control_position[:, 0] - control_position[:, 1]),
                ),
                dim=-1,
            )
        else:
            position_command = control_position + 0.01

    return ArticulationActions(
        joint_positions=position_command,
        joint_velocities=torch.zeros_like(joint_vel),
        joint_efforts=torch.zeros_like(joint_pos),
    )


def print_error_metrics(label: str, metrics: ErrorMetrics):
    status = "PASS" if metrics.passed else "FAIL"
    print(
        f"       | {label}: max_abs {metrics.max_abs:.3e} | RMSE {metrics.rmse:.3e} "
        f"| rel_L2 {metrics.relative_l2:.3e} | {status} "
        f"({metrics.mismatch_count}/{metrics.element_count} outside tolerance)"
    )


def benchmark_kind(kind: str) -> bool:
    joint_pos = torch.empty(args_cli.num_envs, 2, device=args_cli.device).uniform_(
        -args_cli.joint_position_limit, args_cli.joint_position_limit
    )
    joint_vel = torch.empty_like(joint_pos).uniform_(-0.2, 0.2)
    full_actuator = make_actuator(kind, fast=False)
    fast_actuator = make_actuator(kind, fast=True)
    action = make_action(full_actuator, joint_pos, joint_vel)
    effort_error = compare_output_effort(full_actuator, fast_actuator, action, joint_pos, joint_vel)
    position_error, velocity_error = compare_control_state(full_actuator, fast_actuator, joint_pos, joint_vel)
    full_ms = run_compute(full_actuator, clone_action(action), joint_pos, joint_vel)
    fast_ms = run_compute(fast_actuator, clone_action(action), joint_pos, joint_vel)
    print(f"{kind:>6} | full {full_ms:9.4f} ms | fast {fast_ms:9.4f} ms | speedup {full_ms / fast_ms:7.2f}x")
    print_error_metrics("effort error", effort_error)
    print_error_metrics("state position error", position_error)
    print_error_metrics("state velocity error", velocity_error)
    passed = effort_error.passed and position_error.passed and velocity_error.passed
    if args_cli.feedback_mode == "drive_state":
        for label, actuator in (("full", full_actuator), ("fast", fast_actuator)):
            estimated_position, estimated_velocity = actuator.get_estimated_joint_state()
            for quantity, reference, estimate in (
                ("position", joint_pos, estimated_position),
                ("velocity", joint_vel, estimated_velocity),
            ):
                metrics = compute_error_metrics(reference, estimate)
                print_error_metrics(f"{label} estimated {quantity} error", metrics)
                passed = passed and metrics.passed
    return passed


def main() -> bool:
    if not math.isfinite(args_cli.joint_position_limit) or args_cli.joint_position_limit <= 0.0:
        raise ValueError("Joint position limit must be finite and positive.")
    if not math.isfinite(args_cli.error_atol) or not math.isfinite(args_cli.error_rtol):
        raise ValueError("Error tolerances must be finite.")
    if args_cli.error_atol < 0.0 or args_cli.error_rtol < 0.0:
        raise ValueError("Error tolerances must be non-negative.")
    torch.manual_seed(args_cli.seed)
    print(
        f"device={args_cli.device} envs={args_cli.num_envs} mode={args_cli.command_mode} "
        f"feedback={args_cli.feedback_mode} "
        f"full_rod_display={args_cli.full_rod_display} seed={args_cli.seed} "
        f"joint_position_range=[{-args_cli.joint_position_limit:g}, {args_cli.joint_position_limit:g}] "
        f"atol={args_cli.error_atol:g} rtol={args_cli.error_rtol:g}"
    )
    kinds = ["linear", "rotary"] if args_cli.kind == "both" else [args_cli.kind]
    check_results = [benchmark_kind(kind) for kind in kinds]
    return all(check_results)


if __name__ == "__main__":
    try:
        checks_passed = main()
    except Exception as exc:
        print(f"Benchmark failed: {exc}", flush=True)
        raise
    finally:
        simulation_app.close()
    if not checks_passed:
        raise SystemExit("Full/fast effort or control-state parity check failed.")
