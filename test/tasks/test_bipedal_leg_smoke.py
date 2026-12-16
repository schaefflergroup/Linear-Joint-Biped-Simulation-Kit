# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in bounded simulation check using the externally supplied Schaeffler leg USD.

Set ISAACLAB_TEST_SCHAEFFLER_LEG_ASSET=1 and run this file separately from other
AppLauncher-based tests. The source USD is referenced, never modified.
"""

import os

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import pytest
import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission import tasks

gym.register_envs(tasks)


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_LEG_ASSET") != "1", reason="Requires the external Schaeffler leg USD."
)
def test_complete_right_leg_reset_step_and_keyboard_targets():
    task_id = "Isaac-Bipedal-Leg-Schaeffler-Right-Play-v0"
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    cfg.sim.device = "cpu"
    cfg.sim.use_fabric = False
    cfg.seed = 42
    cfg.validate()
    env = gym.make(task_id, cfg=cfg)
    try:
        with torch.inference_mode():
            observation, _ = env.reset()
            assert env.unwrapped.action_manager.total_action_dim == 6
            robot = env.unwrapped.scene["robot"]
            ids, names = robot.find_joints(cfg.output_joint_names, preserve_order=True)
            assert names == cfg.output_joint_names
            assert robot.is_fixed_base
            zero = torch.zeros(1, 6, device=env.unwrapped.device)
            for _ in range(10):
                observation, _, _, _, _ = env.step(zero)
            assert torch.isfinite(observation["policy"]).all()
            term = env.unwrapped.action_manager.get_term("joint_position")
            initial = term.processed_actions.clone()
            torch.testing.assert_close(robot.data.joint_pos[:, ids], initial, atol=0.005, rtol=0.0)
            action = torch.tensor([[0.02, -0.02, 0.0, -0.02, 0.02, 0.0]], device=env.unwrapped.device)
            peak_display_error = {"prismatic": 0.0, "revolute": 0.0}
            for step in range(70):
                observation, _, _, _, _ = env.step(action if step < 10 else zero)
                for name in ("hip_pitch", "knee_pitch", "ankle"):
                    actuator = robot.actuators[name]
                    display_ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
                    errors = (robot.data.joint_pos[:, display_ids] - actuator.display_joint_positions).abs()
                    for column, joint_name in enumerate(actuator.display_joint_names):
                        kind = "prismatic" if joint_name.endswith("_pres_jnt") else "revolute"
                        peak_display_error[kind] = max(peak_display_error[kind], errors[:, column].max().item())
            expected = initial + torch.tensor([[0.02, -0.02, 0.05, -0.05]], device=env.unwrapped.device)
            torch.testing.assert_close(term.processed_actions, expected, atol=1.0e-3, rtol=0.0)
            assert torch.isfinite(robot.data.joint_pos).all()
            assert torch.isfinite(robot.data.joint_vel).all()
            torch.testing.assert_close(robot.data.joint_pos[:, ids], expected, atol=0.005, rtol=0.0)
            torch.testing.assert_close(robot.data.joint_vel[:, ids], torch.zeros(1, 4), atol=0.1, rtol=0.0)
            assert peak_display_error["prismatic"] < 5.0e-4, peak_display_error
            assert peak_display_error["revolute"] < 5.0e-3, peak_display_error
            assert torch.isfinite(observation["policy"]).all()
            for name in ("hip_pitch", "knee_pitch", "ankle"):
                assert robot.actuators[name].display_joint_ik_valid.all()
            assert observation["transmission"]["ankle_length"].shape == (1, 2)
            assert observation["transmission"]["ankle_speed"].shape == (1, 2)
            observation, _ = env.reset()
            assert torch.isfinite(observation["policy"]).all()
            _assert_display_calibration(robot, cfg.output_joint_names)
    finally:
        env.close()


def _assert_display_calibration(robot, output_joint_names):
    """Prescribe exact joint states, separating wrong geometry/signs from drive tracking lag."""
    output_ids, _ = robot.find_joints(output_joint_names, preserve_order=True)
    # Locate the real rod-end pin in each slider's authored zero frame after reset.
    slider_tips = {}
    for name, slider, pin in (
        ("hip_pitch", "right_hip_pitch_be2_link", "right_hip_pitch_rod_bc_link"),
        ("knee_pitch", "right_knee_eb2_link", "right_knee_bc_link"),
    ):
        slider_id = robot.body_names.index(slider)
        local_tip = quat_apply_inverse(
            robot.data.body_link_quat_w[:, slider_id],
            _body_point(robot, pin) - robot.data.body_link_pos_w[:, slider_id],
        )
        slider_tips[name] = (slider, pin, local_tip)
    max_errors = {}
    poses = [
        [0.0, 0.0, 0.0, 0.0],
        [0.2, 0.6, 0.2, 0.0],
        [-0.2, 0.3, -0.2, 0.0],
        [0.1, 0.6, 0.0, 0.2],
        [-0.1, 0.4, 0.0, -0.2],
        [0.1, 0.8, 0.2, -0.15],
    ]
    for pose in poses:
        q = torch.zeros_like(robot.data.joint_pos)
        q[:, output_ids] = torch.tensor([pose], device=robot.device)
        for name in ("hip_pitch", "knee_pitch", "ankle"):
            actuator = robot.actuators[name]
            actuator.compute_actuator_state(q[:, actuator.joint_indices])
            assert actuator.display_joint_ik_valid.all()
            display_ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
            q[:, display_ids] = actuator.display_joint_positions
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        # Reading link poses performs PhysX forward kinematics without taking a dynamics step.
        for label, error in _geometry_errors(robot, slider_tips).items():
            max_errors[label] = max(max_errors.get(label, 0.0), error.max().item())
    assert all(error < 1.0e-4 for error in max_errors.values()), f"Geometry errors (m): {max_errors}"


def _body_point(robot, body_name, local_point=(0.0, 0.0, 0.0)):
    body_id = robot.body_names.index(body_name)
    position = robot.data.body_link_pos_w[:, body_id]
    local = torch.as_tensor(local_point, dtype=position.dtype, device=robot.device).reshape(-1, 3)
    return position + quat_apply(robot.data.body_link_quat_w[:, body_id], local.expand_as(position))


def _geometry_errors(robot, slider_tips):
    errors = {}
    for name, (slider, pin, local_tip) in slider_tips.items():
        actuator = robot.actuators[name]
        expected = _body_point(robot, actuator.cfg.transmission_root_link, actuator.driven_pin_positions)
        pin_world = _body_point(robot, pin)
        errors[f"{name}_model_pin"] = torch.linalg.vector_norm(expected - pin_world, dim=-1)
        errors[f"{name}_slider_closure"] = torch.linalg.vector_norm(
            _body_point(robot, slider, local_tip) - pin_world, dim=-1
        )
    ankle = robot.actuators["ankle"]
    for branch, slider in enumerate(("right_ankle_5_link", "right_ankle_2_link")):
        base = _body_point(robot, ankle.cfg.transmission_root_link, ankle.cfg.base_anchors[branch])
        foot_pin = _body_point(robot, ankle.cfg.foot_link_name, ankle.cfg.foot_anchors[branch])
        length = torch.linalg.vector_norm(foot_pin - base, dim=-1)
        errors[f"ankle_{branch}_model_length"] = (length - ankle.actuator_positions[:, branch]).abs()
        errors[f"ankle_{branch}_slider_closure"] = torch.linalg.vector_norm(
            _body_point(robot, slider) - foot_pin, dim=-1
        )
    return errors
