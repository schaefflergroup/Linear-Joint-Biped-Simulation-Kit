# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in whole-body simulation: set ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET=1 and run this file separately.

The external whole-body USD is referenced, never modified.
"""

import os

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import pytest
import torch

from pxr import Usd, UsdPhysics

from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission import tasks

gym.register_envs(tasks)

_TRANSMISSIONS = tuple(f"{side}_{name}" for side in ("right", "left") for name in ("hip_pitch", "knee_pitch", "ankle"))


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the whole-body Schaeffler USD."
)
def test_whole_body_leg_selection_hold_reset_tracking_and_geometry():
    task_id = "Isaac-Bipedal-Leg-Schaeffler-Play-v0"
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    cfg.sim.device = "cpu"
    cfg.sim.use_fabric = False
    cfg.seed = 42
    cfg.validate()
    source = Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
    assert source is not None
    sliders = [UsdPhysics.PrismaticJoint(prim) for prim in source.Traverse() if prim.IsA(UsdPhysics.PrismaticJoint)]
    assert len(sliders) == 8
    assert all(joint.GetAxisAttr().Get() in ("X", "Y", "Z") for joint in sliders)
    env = gym.make(task_id, cfg=cfg)
    try:
        with torch.inference_mode():
            observation, _ = env.reset()
            robot = env.unwrapped.scene["robot"]
            assert robot.is_fixed_base and len(robot.joint_names) == 44
            manager = env.unwrapped.action_manager
            assert manager.total_action_dim == 12
            terms = [manager.get_term(f"{side}_leg") for side in ("right", "left")]
            ids, names = robot.find_joints(cfg.output_joint_names, preserve_order=True)
            assert names == cfg.output_joint_names
            zero = torch.zeros(1, 12)
            for _ in range(12):
                observation, _, _, _, _ = env.step(zero)
            peak_display_error = {"prismatic": 0.0, "revolute": 0.0}
            # Start with the left packet, switch to right, and hold each inactive target.
            for side in (1, 0):
                command = torch.zeros_like(zero)
                command[:, side * 6 : (side + 1) * 6] = torch.tensor([0.05, 0.025, 0.025, 0.01, 0.02, 0.01])
                active_start = terms[side].processed_actions.clone()
                inactive_start = terms[1 - side].processed_actions.clone()
                for step in range(76):
                    observation, _, _, _, _ = env.step(command if step < 16 else zero)
                    torch.testing.assert_close(terms[1 - side].processed_actions, inactive_start)
                    for name in _TRANSMISSIONS:
                        actuator = robot.actuators[name]
                        assert actuator.display_joint_ik_valid.all()
                        display_ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
                        errors = (robot.data.joint_pos[:, display_ids] - actuator.display_joint_positions).abs()
                        for column, joint_name in enumerate(actuator.display_joint_names):
                            kind = "prismatic" if joint_name.endswith("_pres_jnt") else "revolute"
                            peak_display_error[kind] = max(peak_display_error[kind], errors[:, column].max().item())
                expected = active_start + 16 * command[:, side * 6 : (side + 1) * 6][
                    :, (2, 5, 0, 1, 4, 3)
                ] * torch.tensor(terms[side].cfg.scale)
                torch.testing.assert_close(terms[side].processed_actions, expected)
                targets = torch.cat([term.processed_actions for term in terms], dim=1)
                torch.testing.assert_close(robot.data.joint_pos[:, ids], targets, atol=0.005, rtol=0.0)
            assert torch.isfinite(robot.data.joint_pos).all() and torch.isfinite(robot.data.joint_vel).all()
            assert peak_display_error["prismatic"] < 5.0e-4, peak_display_error
            assert peak_display_error["revolute"] < 5.0e-3, peak_display_error
            assert torch.isfinite(observation["policy"]).all()
            for side in ("right", "left"):
                telemetry = observation[f"{side}_transmission"]
                assert telemetry["ankle_length"].shape == (1, 2)
                assert all(torch.isfinite(value).all() for value in telemetry.values())
            yaw_ids, _ = robot.find_joints(
                [f"{side}_ankle_{branch}_revol_jnt_yaw" for side in ("right", "left") for branch in ("l", "r")],
                preserve_order=True,
            )
            torch.testing.assert_close(robot.data.joint_pos[:, yaw_ids], torch.zeros(1, 4), atol=0.005, rtol=0.0)
            observation, _ = env.reset()
            torch.testing.assert_close(robot.data.joint_pos[:, ids], torch.zeros(1, 12))
            for term in terms:
                torch.testing.assert_close(term.raw_actions, torch.zeros(1, 6))
                torch.testing.assert_close(term.processed_actions, torch.zeros(1, 6))
            _assert_both_leg_geometry(robot, cfg.output_joint_names)
            assert all(not layer.dirty for layer in source.GetUsedLayers())
    finally:
        env.close()


def _assert_both_leg_geometry(robot, output_names):
    """Prescribe exact states to check actual link closure independently of drive tracking lag."""
    output_ids, _ = robot.find_joints(output_names, preserve_order=True)
    slider_tips = {}
    for side in ("right", "left"):
        knee_slider = "eb2" if side == "right" else "be2"
        for name, slider, pin in (
            (f"{side}_hip_pitch", f"{side}_hip_pitch_be2_link", f"{side}_hip_pitch_rod_bc_link"),
            (f"{side}_knee_pitch", f"{side}_knee_{knee_slider}_link", f"{side}_knee_bc_link"),
        ):
            slider_id = robot.body_names.index(slider)
            tip = quat_apply_inverse(
                robot.data.body_link_quat_w[:, slider_id],
                _body_point(robot, pin) - robot.data.body_link_pos_w[:, slider_id],
            )
            slider_tips[name] = (slider, pin, tip)
    max_errors = {}
    leg_poses = (
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1, -0.1, 0.2, 0.6, 0.2, 0.0],
        [-0.1, 0.1, -0.2, 0.3, -0.2, 0.0],
        [0.05, 0.1, 0.1, 0.6, 0.0, 0.2],
        [-0.05, -0.1, -0.1, 0.4, 0.0, -0.2],
        [0.1, -0.1, 0.1, 0.8, 0.2, -0.15],
    )
    for pose in leg_poses:
        q = torch.zeros_like(robot.data.joint_pos)
        q[:, output_ids] = torch.tensor([pose + pose], device=robot.device)
        for name in _TRANSMISSIONS:
            actuator = robot.actuators[name]
            actuator.compute_actuator_state(q[:, actuator.joint_indices])
            assert actuator.display_joint_ik_valid.all()
            display_ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
            q[:, display_ids] = actuator.display_joint_positions
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        errors = {}
        for name, (slider, pin, tip) in slider_tips.items():
            actuator = robot.actuators[name]
            expected = _body_point(robot, actuator.cfg.transmission_root_link, actuator.driven_pin_positions)
            pin_world = _body_point(robot, pin)
            errors[f"{name}_model_pin"] = torch.linalg.vector_norm(expected - pin_world, dim=-1)
            errors[f"{name}_closure"] = torch.linalg.vector_norm(_body_point(robot, slider, tip) - pin_world, dim=-1)
        for side in ("right", "left"):
            ankle = robot.actuators[f"{side}_ankle"]
            for branch, slider in enumerate((f"{side}_ankle_5_link", f"{side}_ankle_2_link")):
                base = _body_point(robot, ankle.cfg.transmission_root_link, ankle.cfg.base_anchors[branch])
                pin = _body_point(robot, ankle.cfg.foot_link_name, ankle.cfg.foot_anchors[branch])
                length = torch.linalg.vector_norm(pin - base, dim=-1)
                errors[f"{side}_ankle_{branch}_length"] = (length - ankle.actuator_positions[:, branch]).abs()
                errors[f"{side}_ankle_{branch}_closure"] = torch.linalg.vector_norm(
                    _body_point(robot, slider) - pin, dim=-1
                )
        for label, error in errors.items():
            max_errors[label] = max(max_errors.get(label, 0.0), error.max().item())
    assert all(error < 1.0e-4 for error in max_errors.values()), f"Geometry errors (m): {max_errors}"


def _body_point(robot, body_name, local_point=(0.0, 0.0, 0.0)):
    body_id = robot.body_names.index(body_name)
    position = robot.data.body_link_pos_w[:, body_id]
    local = torch.as_tensor(local_point, dtype=position.dtype, device=robot.device).reshape(-1, 3)
    return position + quat_apply(robot.data.body_link_quat_w[:, body_id], local.expand_as(position))
