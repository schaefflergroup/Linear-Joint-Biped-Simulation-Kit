# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in 5 Hz linear-drive gain sweep; edits only the spawned stage, never the USD.

Example: python check_schaeffler_bipedal_leg_linear_tracking.py --headless --device cpu
         --report logs/schaeffler_linear_tracking_full.json
Use --gains 2000:200 20000:500 to compare gains instead of testing config defaults.
Add --fast for the dynamics-only profile, or --floating-smoke for a short free-base check.
Optional --delay-steps MIN MAX and --linear-friction FS FD VA / --rotary-friction FS FD VA
affect only effective drives, never display joints or the stored robot configuration.
"""

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path

import tensordict  # noqa: F401

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fast", action="store_true")
parser.add_argument("--floating-smoke", action="store_true")
parser.add_argument(
    "--gains",
    nargs="+",
    help=(
        "P:D trials in N/m and N*s/m. Use one pair for all drives, or hip,knee,ankle pairs separated by commas."
        " Omit to check the robot config gains."
    ),
)
parser.add_argument("--report", type=Path)
parser.add_argument("--delay-steps", nargs=2, type=int, metavar=("MIN", "MAX"), help="Command delay in physics steps.")
parser.add_argument(
    "--linear-friction",
    nargs=3,
    type=float,
    metavar=("FS", "FD", "VA"),
    help="Transmission friction: Coulomb N, viscous N*s/m, activation m/s.",
)
parser.add_argument(
    "--rotary-friction",
    nargs=3,
    type=float,
    metavar=("FS", "FD", "VA"),
    help="Ordinary hip-roll/yaw friction: Coulomb N*m, viscous N*m*s/rad, activation rad/s.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.delay_steps is not None and not 0 <= args.delay_steps[0] <= args.delay_steps[1]:
    parser.error("Delay bounds must satisfy 0 <= MIN <= MAX.")
for option in (args.linear_friction, args.rotary_friction):
    if option is not None and (
        not all(math.isfinite(value) for value in option) or min(option[:2]) < 0 or option[2] <= 0
    ):
        parser.error("Friction requires finite FS >= 0, FD >= 0, and VA > 0.")
simulation_app = AppLauncher(args).app

import gymnasium as gym
import torch

from isaaclab_tasks.utils import load_cfg_from_registry

import isaaclab_parallel_transmission.actuators as actuators
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import (
    SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.constants import TRANSMISSION_NAMES


def main():
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-AMP{'-Fast' if args.fast else ''}-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 1
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.sim.use_fabric = args.device.startswith("cuda")
    dynamics_overrides = {}
    for name in ("hip_roll_yaw", *TRANSMISSION_NAMES):
        linear = name in TRANSMISSION_NAMES
        coefficients = args.linear_friction if linear else args.rotary_friction
        if args.delay_steps is None and coefficients is None:
            continue
        original = cfg.scene.robot.actuators[name]
        if linear:
            cfg_type = getattr(actuators, "Delayed" + type(original).__name__)
        else:
            cfg_type = (
                actuators.DelayedImplicitActuatorCfg
                if coefficients is None
                else actuators.DelayedFrictionImplicitActuatorCfg
            )
        options = {"min_delay": (args.delay_steps or [0, 0])[0], "max_delay": (args.delay_steps or [0, 0])[1]}
        if coefficients is not None:
            options["friction_model"] = actuators.TanhFrictionCfg(
                coulomb_effort=coefficients[0], viscous_coefficient=coefficients[1], activation_velocity=coefficients[2]
            )
        cfg.scene.robot.actuators[name] = cfg_type(
            **{field.name: getattr(original, field.name) for field in fields(original) if field.name != "class_type"},
            **options,
        )
        dynamics_overrides[name] = {
            **{key: value.to_dict() if key == "friction_model" else value for key, value in options.items()},
            "effort_unit": "N" if linear else "N*m",
        }
    if not args.floating_smoke:
        # Suspended under gravity: ground contact and balance do not mask drive tracking.
        cfg.scene.robot.spawn.articulation_props.fix_root_link = True
        cfg.scene.robot.init_state.pos = (0.0, 0.0, 1.6)
        cfg.terminations.time_out = None
        cfg.terminations.body_contact = None
        cfg.terminations.low_height = None
        cfg.terminations.orientation = None
    env = gym.make(task, cfg=cfg)
    results = []
    try:
        with torch.inference_mode():
            core = env.unwrapped
            robot = core.scene["robot"]
            assert robot.is_fixed_base == (not args.floating_smoke)
            action = core.action_manager.get_term("actuator_pos")
            output_ids, _ = robot.find_joints(SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES, preserve_order=True)
            nominal = robot.data.default_joint_pos.clone()
            amplitude = torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.5, 0.2] * 2], device=core.device)
            limits = robot.data.soft_joint_pos_limits[:, output_ids]
            amplitude = torch.minimum(amplitude, (nominal[:, output_ids] - limits[..., 0]) * 0.9)
            amplitude = torch.minimum(amplitude, (limits[..., 1] - nominal[:, output_ids]) * 0.9)
            phase = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2] * 2], device=core.device)
            tracked = [2, 3, 4, 5, 8, 9, 10, 11]
            # Separate fast kinematic references keep target evaluation out of display telemetry.
            references = {}
            nominal_jacobians = {}
            for name in TRANSMISSION_NAMES:
                actual = robot.actuators[name]
                reference_cfg = SCHAEFFLER_BIPEDAL_LEG_FAST_LINEAR_LOCOMOTION_CFG.actuators[name]
                reference = reference_cfg.class_type(
                    reference_cfg,
                    joint_names=actual.joint_names,
                    joint_ids=actual.joint_indices,
                    num_envs=1,
                    device=core.device,
                )
                names = getattr(reference.cfg, "output_joint_names", None) or actual.joint_names
                columns = [SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES.index(joint) for joint in names]
                references[name] = (reference, actual.joint_indices, columns)
                basis = torch.eye(len(actual.joint_names), device=core.device)
                nominal_jacobians[name] = torch.stack(
                    [
                        reference.compute_control_state(nominal[:, actual.joint_indices], row[None])[1][0]
                        for row in basis
                    ],
                    dim=-1,
                ).tolist()
            setup = {
                "nominal_jacobian_m_per_rad": nominal_jacobians,
                "output_velocity_limits_rad_s": robot.data.joint_vel_limits[0, output_ids].tolist(),
                "physics_dt_s": core.physics_dt,
                "command_dt_s": core.step_dt,
                "dynamics_overrides": dynamics_overrides,
                "actuator_classes": {name: type(model).__name__ for name, model in robot.actuators.items()},
            }
            print(json.dumps(setup), flush=True)

            def packet(q_target):
                command = q_target[:, output_ids].clone()
                for reference, ids, columns in references.values():
                    command[:, columns], _ = reference.compute_control_state(q_target[:, ids])
                return (command - action._offset) / action._scale

            mechanisms = ("hip_pitch", "knee_pitch", "ankle")
            for trial in args.gains or [None]:
                if trial is None:
                    gains = [
                        (
                            robot.actuators[f"right_{name}"].cfg.linear_stiffness,
                            robot.actuators[f"right_{name}"].cfg.linear_damping,
                        )
                        for name in mechanisms
                    ]
                else:
                    gains = [tuple(float(value) for value in pair.split(":")) for pair in trial.split(",")]
                    if len(gains) == 1:
                        gains *= 3
                    if len(gains) != 3 or any(len(pair) != 2 for pair in gains):
                        raise ValueError("Use one P:D pair or three comma-separated hip,knee,ankle pairs.")
                    if any(not math.isfinite(value) or value < 0 for pair in gains for value in pair):
                        raise ValueError("Gains must be finite and non-negative.")
                    for name, (stiffness, damping) in zip(TRANSMISSION_NAMES, gains * 2):
                        model = robot.actuators[name]
                        for field, value in (("linear_stiffness", stiffness), ("linear_damping", damping)):
                            gain = getattr(model, field)
                            if gain.ndim == 2:
                                # Scalar CLI overrides mean independent gains, not every matrix entry.
                                gain.copy_(value * torch.eye(2, device=core.device, dtype=gain.dtype))
                            else:
                                gain.fill_(value)
                gain_report = {name: {"p": pair[0], "d": pair[1]} for name, pair in zip(mechanisms, gains)}
                observation, _ = env.reset()
                assert observation["policy"].shape == (1, 633) and observation["amp"].shape == (1, 390)
                torch.testing.assert_close(action.processed_actions, action._offset)
                for _ in range(12 if args.floating_smoke else 40):
                    observation, _, _, _, _ = env.step(torch.zeros(1, 12, device=core.device))
                    assert torch.isfinite(robot.data.joint_pos).all()
                    assert torch.isfinite(robot.data.applied_torque).all()
                    assert torch.isfinite(observation["policy"]).all()
                sampled_delays = {
                    name: model.positions_delay_buffer.time_lags.tolist()
                    for name, model in robot.actuators.items()
                    if hasattr(model, "positions_delay_buffer")
                }
                if args.floating_smoke:
                    results.append(
                        {
                            "gains": gain_report,
                            "floating_steps": 12,
                            "finite": True,
                            "sampled_command_delay_steps": sampled_delays,
                        }
                    )
                    print(json.dumps(results[-1]), flush=True)
                    continue
                desired, measured, torques = [], [], []
                peak_contact = 0.0
                peak_drive_efforts = {
                    name: {
                        field: torch.zeros_like(model.motor_effort[0])
                        for field in ("motor_effort", "friction_effort", "net_effort")
                    }
                    for name, model in robot.actuators.items()
                    if hasattr(model, "motor_effort")
                }
                # Ramp for two cycles, then measure five complete cycles at 5 Hz.
                for step in range(140):
                    time_s = (step + 1) * core.step_dt
                    target = nominal.clone()
                    target[:, output_ids] += (
                        min(time_s / 0.4, 1.0) * amplitude * torch.sin(10.0 * math.pi * time_s + phase)
                    )
                    observation, _, terminated, truncated, _ = env.step(packet(target))
                    assert not terminated.any() and not truncated.any()
                    assert torch.isfinite(robot.data.joint_pos).all() and torch.isfinite(robot.data.joint_vel).all()
                    assert torch.isfinite(robot.data.applied_torque).all()
                    assert torch.isfinite(observation["policy"]).all()
                    peak_contact = max(peak_contact, float(core.scene["contact_forces"].data.net_forces_w.abs().max()))
                    if step >= 40:
                        desired.append(target[0, output_ids][tracked].clone())
                        measured.append(robot.data.joint_pos[0, output_ids][tracked].clone())
                        torques.append(robot.data.applied_torque[0, output_ids][tracked].clone())
                        for name, peaks in peak_drive_efforts.items():
                            for field, peak_value in peaks.items():
                                value = getattr(robot.actuators[name], field)[0]
                                torch.maximum(peak_value, value.abs(), out=peak_value)
                desired, measured = torch.stack(desired), torch.stack(measured)
                error = measured - desired
                times = torch.arange(41, 141, device=core.device) * core.step_dt
                sine = torch.sin(10.0 * math.pi * times)[:, None]
                cosine = torch.cos(10.0 * math.pi * times)[:, None]
                measured_sine = 2.0 * (measured * sine).mean(dim=0)
                measured_cosine = 2.0 * (measured * cosine).mean(dim=0)
                peak = error.abs().amax(dim=0)
                phase_lag = phase[0, tracked] - torch.atan2(measured_cosine, measured_sine) + math.pi
                phase_lag = phase_lag % (2 * math.pi) - math.pi
                results.append(
                    {
                        "gains": gain_report,
                        "frequency_hz": 5.0,
                        "joint_names": [SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES[index] for index in tracked],
                        "command_amplitude_rad": amplitude[0, tracked].tolist(),
                        "peak_error_rad": peak.tolist(),
                        "rms_error_rad": error.square().mean(dim=0).sqrt().tolist(),
                        "mean_error_rad": error.mean(dim=0).tolist(),
                        "peak_output_torque_nm": torch.stack(torques).abs().amax(dim=0).tolist(),
                        "base_height_m": float(robot.data.root_pos_w[0, 2]),
                        "peak_contact_force_n": peak_contact,
                        "measured_amplitude_rad": (measured_sine.square() + measured_cosine.square()).sqrt().tolist(),
                        "phase_lag_deg": phase_lag.rad2deg().tolist(),
                        "below_one_rad": bool((peak < 1.0).all()),
                        "sampled_command_delay_steps": sampled_delays,
                        "peak_actuator_efforts": {
                            name: {
                                "unit": "N" if name in TRANSMISSION_NAMES else "N*m",
                                **{field: value.tolist() for field, value in peaks.items()},
                            }
                            for name, peaks in peak_drive_efforts.items()
                        },
                    }
                )
                print(json.dumps(results[-1]), flush=True)
            env.reset()
            torch.testing.assert_close(action.processed_actions, action._offset)
    finally:
        env.close()
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({"task": task, "device": args.device, **setup, "results": results}, indent=2) + "\n"
        )


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
