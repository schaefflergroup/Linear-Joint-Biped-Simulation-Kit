# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in fast dynamics test: set ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET=1 and run this file separately.

References the external USD without saving it. This is not a visual-closure or throughput benchmark.
"""

import math
import os

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import pytest
import torch

from pxr import Usd

from isaaclab.utils.types import ArticulationActions

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission import tasks
from isaaclab_parallel_transmission.actuators import (
    FastDualLinearPitchRollActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg,
)
from isaaclab_parallel_transmission.robots import (
    SCHAEFFLER_BIPEDAL_LEG_CFG,
    SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES,
)

gym.register_envs(tasks)

_TRANSMISSIONS = tuple(f"{side}_{name}" for side in ("right", "left") for name in ("hip_pitch", "knee_pitch", "ankle"))


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the whole-body Schaeffler USD."
)
def test_fast_biped_hold_reset_five_hz_motion_and_full_effort_agreement(monkeypatch):
    task_id = "Isaac-Bipedal-Leg-Schaeffler-Fast-Play-v0"
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    cfg.sim.device = "cpu"
    cfg.sim.use_fabric = False
    cfg.seed = 42
    cfg.validate()
    source = Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
    assert source is not None
    layer_state = {layer.identifier: layer.dirty for layer in source.GetUsedLayers()}
    env = gym.make(task_id, cfg=cfg)
    try:
        with torch.inference_mode():
            observation, _ = env.reset()
            core = env.unwrapped
            robot = core.scene["robot"]
            assert robot.is_fixed_base and len(robot.joint_names) == 44
            assert core.action_manager.total_action_dim == 12
            assert core.event_manager.active_terms == {"reset": ["reset_scene"]}
            assert set(observation) == {"policy"}
            assert observation["policy"].shape == (1, 36)
            terms = [core.action_manager.get_term(f"{side}_leg") for side in ("right", "left")]
            output_ids, _ = robot.find_joints(cfg.output_joint_names, preserve_order=True)
            display_ids, _ = robot.find_joints(SCHAEFFLER_BIPEDAL_LEG_DISPLAY_JOINT_NAMES, preserve_order=True)
            for name in _TRANSMISSIONS:
                actuator = robot.actuators[name]
                expected_type = (
                    FastDualLinearPitchRollActuatorCfg
                    if name.endswith("ankle")
                    else FastLinearFourBarRevoluteActuatorCfg
                )
                assert type(actuator.cfg) is expected_type
                assert type(actuator) is expected_type.class_type
                assert not hasattr(actuator, "display_joint_positions")
                torch.testing.assert_close(
                    robot.data.joint_pos_limits[:, actuator.joint_indices],
                    actuator.joint_position_limit_overrides_sim.unsqueeze(0),
                )

            # Full models exist only in this test as numerical references, never in the task's actuator groups.
            references = {}
            for name in _TRANSMISSIONS:
                reference_cfg = SCHAEFFLER_BIPEDAL_LEG_CFG.actuators[name].copy()
                references[name] = reference_cfg.class_type(
                    reference_cfg,
                    joint_names=robot.actuators[name].joint_names,
                    joint_ids=robot.actuators[name].joint_indices,
                    num_envs=1,
                    device="cpu",
                )
            max_effort_error = dict.fromkeys(_TRANSMISSIONS, 0.0)
            original_write = core.scene.write_data_to_sim

            def checked_write():
                original_write()
                if core._sim_step_counter % cfg.decimation != 0:
                    return
                for name, reference in references.items():
                    ids = robot.actuators[name].joint_indices
                    command = ArticulationActions(
                        joint_positions=robot.data.joint_pos_target[:, ids],
                        joint_velocities=robot.data.joint_vel_target[:, ids],
                        joint_efforts=robot.data.joint_effort_target[:, ids],
                    )
                    reference.compute(command, robot.data.joint_pos[:, ids], robot.data.joint_vel[:, ids])
                    actual = robot.actuators[name].applied_effort
                    torch.testing.assert_close(actual, reference.applied_effort, atol=3.0e-4, rtol=2.0e-5)
                    max_effort_error[name] = max(
                        max_effort_error[name], (actual - reference.applied_effort).abs().max().item()
                    )

            monkeypatch.setattr(core.scene, "write_data_to_sim", checked_write)
            zero = torch.zeros(1, 12)
            # Exercise both keyboard packets, retaining the inactive target and settling at the new pose.
            for side in (1, 0):
                command = zero.clone()
                command[:, side * 6 : (side + 1) * 6] = torch.tensor([0.05, 0.025, 0.025, 0.01, 0.02, 0.01])
                inactive_target = terms[1 - side].processed_actions.clone()
                for step in range(76):
                    env.step(command if step < 16 else zero)
                    torch.testing.assert_close(terms[1 - side].processed_actions, inactive_target)
                targets = torch.cat([term.processed_actions for term in terms], dim=1)
                torch.testing.assert_close(robot.data.joint_pos[:, output_ids], targets, atol=0.005, rtol=0.0)

            # Same bounded pitch amplitudes as the full-profile check, with unchanged PD bandwidth.
            center = torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.0, 0.0] * 2])
            amplitude = torch.tensor([[0.0, 0.0, 0.22, 0.34, 0.5, 0.0] * 2])
            limits = robot.data.joint_pos_limits[:, output_ids]
            assert ((center - amplitude >= limits[..., 0]) & (center + amplitude <= limits[..., 1])).all()
            start = torch.cat([term.processed_actions for term in terms], dim=1).clone()
            for step in range(90):
                target = start + min((step + 1) / 60.0, 1.0) * (center - start)
                env.step(_target_action(terms, target))
            measured = []
            for step in range(180):
                time_s = (step + 1) * core.step_dt
                target = center + min(time_s, 1.0) * amplitude * math.sin(10.0 * math.pi * time_s)
                observation, _, terminated, truncated, _ = env.step(_target_action(terms, target))
                assert not terminated.any() and not truncated.any()
                assert torch.isfinite(robot.data.joint_pos).all() and torch.isfinite(robot.data.joint_vel).all()
                assert torch.isfinite(robot.data.applied_torque).all() and torch.isfinite(observation["policy"]).all()
                position = robot.data.joint_pos[:, output_ids]
                assert ((position >= limits[..., 0] - 0.005) & (position <= limits[..., 1] + 0.005)).all()
                torch.testing.assert_close(robot.data.joint_pos_target[:, display_ids], torch.zeros(1, 32))
                if step >= 60:
                    measured.append(position[0, [2, 3, 4, 8, 9, 10]].clone())
            samples = torch.stack(measured)
            phase = torch.arange(1, len(samples) + 1)[:, None] * core.step_dt * 10.0 * math.pi
            sine = 2.0 * (samples * phase.sin()).mean(dim=0)
            cosine = 2.0 * (samples * phase.cos()).mean(dim=0)
            actual_amplitude = torch.sqrt(sine.square() + cosine.square())
            assert (actual_amplitude > 0.005).all(), actual_amplitude
            print(f"Fast/full peak effort differences (Nm): {max_effort_error}")
            print(f"5 Hz measured hip/knee/ankle amplitudes, right then left (rad): {actual_amplitude.tolist()}")

            observation, _ = env.reset()
            torch.testing.assert_close(robot.data.joint_pos[:, output_ids], zero)
            torch.testing.assert_close(robot.data.joint_pos_target, robot.data.default_joint_pos)
            for term in terms:
                torch.testing.assert_close(term.raw_actions, torch.zeros(1, 6))
                torch.testing.assert_close(term.processed_actions, torch.zeros(1, 6))
            assert set(observation) == {"policy"}
            assert layer_state == {layer.identifier: layer.dirty for layer in source.GetUsedLayers()}
    finally:
        env.close()


def _target_action(terms, target):
    """Convert desired output positions into the task's two incremental keyboard packets."""
    action = torch.zeros_like(target)
    for side, term in enumerate(terms):
        delta = target[:, side * 6 : (side + 1) * 6] - term.processed_actions
        channels = [side * 6 + index for index in term.cfg.input_action_indices]
        action[:, channels] = delta / torch.tensor(term.cfg.scale)
    return action
