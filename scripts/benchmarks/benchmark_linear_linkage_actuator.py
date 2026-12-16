# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

r"""Benchmark full and fast Type 1 linkage actuators and verify numerical parity.

Windows example:

.. code-block:: powershell

    .\isaaclab.bat -p scripts\benchmarks\benchmark_linear_linkage_actuator.py `
        --headless --device cuda:0 --num-envs 16384 --topology both --command-mode all
"""

# ruff: noqa: E402

import argparse
import math
import time
from dataclasses import dataclass

from isaaclab.app import AppLauncher

COMMAND_MODES = (
    "linear_position",
    "linear_effort",
    "joint_position",
    "output_joint_position",
    "joint_effort",
)

parser = argparse.ArgumentParser(description="Benchmark Type 1 full/fast latency and numerical parity.")
parser.add_argument("--num-envs", type=int, default=16384, help="Number of batched actuator instances.")
parser.add_argument("--steps", type=int, default=200, help="Number of measured compute calls.")
parser.add_argument("--warmup-steps", type=int, default=20, help="Number of warm-up compute calls.")
parser.add_argument("--seed", type=int, default=0, help="Random seed used to generate actuator state.")
parser.add_argument(
    "--feedback-mode",
    choices=("joint_state", "drive_state"),
    default="joint_state",
    help="Use native output state or reconstruct it from ideal drive encoders.",
)
parser.add_argument(
    "--topology",
    choices=("three_bar", "four_bar", "both"),
    default="both",
    help="Type 1 linkage topology.",
)
parser.add_argument(
    "--command-mode",
    choices=(*COMMAND_MODES, "all"),
    default="all",
    help="Control mode to benchmark.",
)
parser.add_argument(
    "--joint-position-limit",
    type=float,
    default=0.25,
    help=(
        "Half-width of the sampled physical output-joint position range in radians. "
        "Drive feedback needs a branch-local range: use 0.15 for both synthetic topologies."
    ),
)
parser.add_argument(
    "--inverse-damping",
    type=float,
    default=1.0e-4,
    help="Scalar damped-inverse coefficient for output-space modes.",
)
parser.add_argument("--error-atol", type=float, default=1.0e-6, help="Full/fast absolute tolerance.")
parser.add_argument("--error-rtol", type=float, default=1.0e-5, help="Full/fast relative tolerance.")
parser.add_argument(
    "--full-display",
    action="store_true",
    help="Enable one scalar display target on the full actuator.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest of imports follows."""

import torch

from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.actuators import (
    DriveFeedbackCfg,
    FastLinearFourBarRevoluteActuatorCfg,
    FastLinearThreeBarRevoluteActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
    LinearThreeBarRevoluteActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
)

JOINT_NAMES = ["output_joint"]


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


def make_cfg(topology: str, command_mode: str, *, fast: bool):
    common = dict(
        joint_names_expr=JOINT_NAMES,
        command_mode=command_mode,
        joint_axis=[0.0, 0.0, 1.0],
        output_pivot=[0.0, 0.0, 0.0] if topology == "three_bar" else [0.25, 0.0, 0.0],
        actuator_mount=[0.35, -0.1, 0.0] if topology == "three_bar" else [-0.35, -0.05, 0.0],
        driven_pin_home=[0.2, 0.0, 0.0] if topology == "three_bar" else [-0.1, 0.2, 0.0],
        output_pin_home=[0.0, 0.15, 0.0] if topology == "three_bar" else [0.1, 0.2, 0.0],
        joint_sign=-1.0,
        joint_position_offset=0.12,
        output_joint_limit=[-1.0, 1.0],
        output_torque_limit=500.0,
        length_limit=[0.0, 2.0],
        linear_velocity_limit=10.0,
        force_limit=1000.0,
        linear_stiffness=120.0,
        linear_damping=8.0,
        output_joint_stiffness=40.0,
        output_joint_damping=3.0,
        inverse_damping=args_cli.inverse_damping,
    )
    if args_cli.feedback_mode == "drive_state":
        common.update(
            feedback_mode="drive_state",
            drive_feedback=DriveFeedbackCfg(
                initial_joint_position=[0.12],
                joint_position_limits=[[0.12 - args_cli.joint_position_limit, 0.12 + args_cli.joint_position_limit]],
            ),
        )
    if topology == "four_bar":
        common["input_pivot"] = [-0.25, 0.0, 0.0]

    if fast:
        cfg_type = (
            FastLinearThreeBarRevoluteActuatorCfg if topology == "three_bar" else FastLinearFourBarRevoluteActuatorCfg
        )
    else:
        cfg_type = LinearThreeBarRevoluteActuatorCfg if topology == "three_bar" else LinearFourBarRevoluteActuatorCfg
        common.update(
            transmission_root_link="root",
            output_link_name="output",
            output_joint_name=JOINT_NAMES[0],
        )
        if args_cli.full_display:
            common["display_joint_targets"] = [
                ParallelTransmissionDisplayJointTargetCfg(
                    joint_names=["linear_display"],
                    joint_type="prismatic",
                    source="linear_length",
                    actuator_index=0,
                    position_scale=-1.0,
                    position_offset=0.4,
                )
            ]
    return cfg_type(**common)


def make_actuator(topology: str, command_mode: str, *, fast: bool):
    cfg = make_cfg(topology, command_mode, fast=fast)
    return cfg.class_type(
        cfg,
        joint_names=JOINT_NAMES,
        joint_ids=torch.tensor([0], device=args_cli.device),
        num_envs=args_cli.num_envs,
        device=args_cli.device,
    )


def synchronize() -> None:
    if args_cli.device.startswith("cuda"):
        torch.cuda.synchronize(args_cli.device)


def clone_action(action: ArticulationActions) -> ArticulationActions:
    return ArticulationActions(
        joint_positions=None if action.joint_positions is None else action.joint_positions.clone(),
        joint_velocities=None if action.joint_velocities is None else action.joint_velocities.clone(),
        joint_efforts=None if action.joint_efforts is None else action.joint_efforts.clone(),
    )


def run_compute(actuator, action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> float:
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


def compute_error_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> ErrorMetrics:
    error = candidate - reference
    absolute_error = error.abs()
    tolerance = args_cli.error_atol + args_cli.error_rtol * reference.abs()
    relative_l2 = torch.linalg.vector_norm(error) / torch.linalg.vector_norm(reference).clamp_min(
        torch.finfo(reference.dtype).eps
    )
    finite = torch.isfinite(reference) & torch.isfinite(candidate)
    mismatch_count = torch.count_nonzero((~finite) | (absolute_error > tolerance))
    max_abs = absolute_error.max()
    rmse = error.square().mean().sqrt()
    synchronize()
    return ErrorMetrics(
        max_abs=max_abs.item(),
        rmse=rmse.item(),
        relative_l2=relative_l2.item(),
        mismatch_count=mismatch_count.item(),
        element_count=absolute_error.numel(),
    )


def make_action(
    actuator,
    command_mode: str,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
) -> ArticulationActions:
    if command_mode == "linear_effort":
        return ArticulationActions(joint_efforts=torch.full_like(joint_pos, 5.0))
    if command_mode == "joint_effort":
        return ArticulationActions(joint_efforts=torch.full_like(joint_pos, 0.2))
    if command_mode == "linear_position":
        control_position, _ = actuator.compute_control_state(joint_pos, joint_vel)
        position_command = control_position + 0.005
    else:
        position_command = joint_pos + 0.02
    return ArticulationActions(
        joint_positions=position_command,
        joint_velocities=torch.zeros_like(joint_vel),
        joint_efforts=torch.zeros_like(joint_pos),
    )


def compare_results(
    full_actuator,
    fast_actuator,
    action: ArticulationActions,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
) -> tuple[ErrorMetrics, ErrorMetrics, ErrorMetrics]:
    full_result = full_actuator.compute(clone_action(action), joint_pos, joint_vel)
    fast_result = fast_actuator.compute(clone_action(action), joint_pos, joint_vel)
    if full_result.joint_efforts is None or fast_result.joint_efforts is None:
        raise RuntimeError("Type 1 actuator did not return output-joint effort.")
    full_position, full_velocity = full_actuator.compute_control_state(joint_pos, joint_vel)
    fast_position, fast_velocity = fast_actuator.compute_control_state(joint_pos, joint_vel)
    if full_velocity is None or fast_velocity is None:
        raise RuntimeError("Type 1 control-state comparison requires velocity feedback.")
    return (
        compute_error_metrics(full_result.joint_efforts, fast_result.joint_efforts),
        compute_error_metrics(full_position, fast_position),
        compute_error_metrics(full_velocity, fast_velocity),
    )


def print_error_metrics(label: str, metrics: ErrorMetrics) -> None:
    status = "PASS" if metrics.passed else "FAIL"
    print(
        f"             | {label}: max_abs {metrics.max_abs:.3e} | RMSE {metrics.rmse:.3e} "
        f"| rel_L2 {metrics.relative_l2:.3e} | {status} "
        f"({metrics.mismatch_count}/{metrics.element_count} outside tolerance)"
    )


def benchmark_case(topology: str, command_mode: str) -> bool:
    joint_pos = torch.empty(args_cli.num_envs, 1, device=args_cli.device).uniform_(
        -args_cli.joint_position_limit, args_cli.joint_position_limit
    )
    joint_vel = torch.empty_like(joint_pos).uniform_(-0.2, 0.2)
    full_actuator = make_actuator(topology, command_mode, fast=False)
    fast_actuator = make_actuator(topology, command_mode, fast=True)
    action = make_action(full_actuator, command_mode, joint_pos, joint_vel)
    effort_error, position_error, velocity_error = compare_results(
        full_actuator, fast_actuator, action, joint_pos, joint_vel
    )
    full_ms = run_compute(full_actuator, clone_action(action), joint_pos, joint_vel)
    fast_ms = run_compute(fast_actuator, clone_action(action), joint_pos, joint_vel)

    print(
        f"{topology:>9} | {command_mode:<21} | full {full_ms:9.4f} ms | fast {fast_ms:9.4f} ms "
        f"| speedup {full_ms / fast_ms:7.2f}x"
    )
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
    if not math.isfinite(args_cli.inverse_damping) or args_cli.inverse_damping < 0.0:
        raise ValueError("Inverse damping must be finite and non-negative.")
    if not math.isfinite(args_cli.error_atol) or not math.isfinite(args_cli.error_rtol):
        raise ValueError("Error tolerances must be finite.")
    if args_cli.error_atol < 0.0 or args_cli.error_rtol < 0.0:
        raise ValueError("Error tolerances must be non-negative.")

    torch.manual_seed(args_cli.seed)
    topologies = ("three_bar", "four_bar") if args_cli.topology == "both" else (args_cli.topology,)
    command_modes = COMMAND_MODES if args_cli.command_mode == "all" else (args_cli.command_mode,)
    print(
        f"device={args_cli.device} envs={args_cli.num_envs} full_display={args_cli.full_display} "
        f"feedback={args_cli.feedback_mode} "
        f"seed={args_cli.seed} inverse_damping={args_cli.inverse_damping:g} "
        f"atol={args_cli.error_atol:g} rtol={args_cli.error_rtol:g}"
    )
    results = [benchmark_case(topology, mode) for topology in topologies for mode in command_modes]
    return all(results)


if __name__ == "__main__":
    try:
        checks_passed = main()
    except Exception as exc:
        print(f"Benchmark failed: {exc}", flush=True)
        raise
    finally:
        simulation_app.close()
    if not checks_passed:
        raise SystemExit("Type 1 full/fast effort or control-state parity check failed.")
