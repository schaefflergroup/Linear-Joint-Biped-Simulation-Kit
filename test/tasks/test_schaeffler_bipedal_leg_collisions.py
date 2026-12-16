# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in real-USD self-contact regression; run separately with ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET=1."""

import os

import tensordict  # noqa: F401

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import pytest
import torch

from pxr import UsdPhysics

from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import create_new_stage, get_current_stage
from isaaclab.utils.math import quat_apply

from isaaclab_tasks.utils import load_cfg_from_registry

import isaaclab_parallel_transmission.tasks  # noqa: F401
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_locomotion import _DISPLAY_COLLISION_BODY_NAMES


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the locomotion Schaeffler USD."
)
@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
def test_nominal_pose_has_no_internal_contact_or_ankle_separation(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    create_new_stage()
    task = "Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 2
    cfg.sim.device = device
    cfg.seed = 42
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
    # Isolate unwanted internal contact from gravity, the terrain, and policy actions.
    cfg.scene.robot.spawn.rigid_props.disable_gravity = True
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 3.0)
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            env.reset()
            task_env = env.unwrapped
            robot = task_env.scene["robot"]
            contacts = task_env.scene["contact_forces"]
            output_ids, _ = robot.find_joints(SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES, preserve_order=True)
            initial_outputs = robot.data.joint_pos[:, output_ids].clone()
            ankles = [robot.actuators[f"{side}_ankle"].cfg for side in ("right", "left")]
            foot_ids, _ = robot.find_bodies([ankle.foot_link_name for ankle in ankles], preserve_order=True)
            rod_ids, _ = robot.find_bodies(
                [
                    path.rsplit("/", 1)[-1]
                    for ankle in ankles
                    for path in (ankle.foot_anchor_5_xform, ankle.foot_anchor_6_xform)
                ],
                preserve_order=True,
            )
            local_anchors = torch.tensor([ankle.foot_anchors for ankle in ankles], device=device)
            peak_closure = torch.zeros(cfg.scene.num_envs, device=device)
            peak_force = torch.zeros_like(peak_closure)
            peak_drift = torch.zeros_like(peak_closure)
            contact_terminations = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device=device)
            task_env.action_manager.process_action(torch.zeros(cfg.scene.num_envs, 12, device=device))
            # Manual steps keep a contact-triggered reset from hiding the initial failure.
            for step in range(500):
                task_env.action_manager.apply_action()
                task_env.scene.write_data_to_sim()
                task_env.sim.step(render=False)
                task_env.scene.update(task_env.physics_dt)
                feet = robot.data.body_link_pose_w[:, foot_ids]
                expected_tips = feet[:, :, None, :3] + quat_apply(
                    feet[:, :, None, 3:].expand(-1, -1, 2, -1),
                    local_anchors[None].expand(cfg.scene.num_envs, -1, -1, -1),
                )
                actual_tips = robot.data.body_link_pos_w[:, rod_ids].reshape(cfg.scene.num_envs, 2, 2, 3)
                peak_closure = torch.maximum(peak_closure, (actual_tips - expected_tips).norm(dim=-1).amax(dim=(1, 2)))
                peak_force = torch.maximum(peak_force, contacts.data.net_forces_w.norm(dim=-1).amax(dim=1))
                peak_drift = torch.maximum(
                    peak_drift, (robot.data.joint_pos[:, output_ids] - initial_outputs).abs().amax(dim=1)
                )
                if (step + 1) % cfg.decimation == 0:
                    task_env.termination_manager.compute()
                    contact_terminations |= task_env.termination_manager.get_term("body_contact")
            print(
                f"{device}: peak ankle closure={(peak_closure * 1000).tolist()} mm,"
                f" contact={peak_force.tolist()} N, output drift={peak_drift.tolist()} rad,"
                f" contact terminations={contact_terminations.tolist()}"
            )
            assert torch.all(peak_force < 1.0e-6), "Nominal internal assemblies must not generate self-contact."
            assert not contact_terminations.any(), "Internal overlap must not trigger repeated body-contact resets."
            assert torch.all(peak_closure < 1.0e-3), "Ankle rod endpoints must stay within 1 mm of their foot anchors."
            assert torch.all(peak_drift < 1.0e-3), "Self-contact must not displace the nominal output pose."
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the locomotion Schaeffler USD."
)
@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
def test_display_rods_are_filtered_but_feet_can_collide(fast, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    create_new_stage()
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg{'-Fast' if fast else ''}-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 2  # Check both the source articulation and the physics replica.
    cfg.sim.device = device
    cfg.seed = 42
    cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True
    # Float the robot above the ground and angle both legs inward to force foot contact.
    # This isolates self-contact from gravity/terrain and avoids any policy/reset dependencies.
    cfg.scene.robot.spawn.rigid_props.disable_gravity = True
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 2.0)
    cfg.scene.robot.init_state.joint_pos["right_hip_roll_revol_jnt"] = 0.08
    cfg.scene.robot.init_state.joint_pos["left_hip_roll_revol_jnt"] = -0.08
    # One sensor body per environment is required for per-environment filtered contact reporting.
    cfg.scene.foot_self_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_3_link",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/right_ankle_3_link"],
    )
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            env.reset()
            task_env = env.unwrapped
            robot = task_env.scene["robot"]
            root_joint = UsdPhysics.Joint(get_current_stage().GetPrimAtPath("/World/envs/env_0/Robot/root_joint"))
            assert not robot.is_fixed_base and not root_joint.GetJointEnabledAttr().Get()
            contacts = task_env.scene["contact_forces"]
            foot_contacts = task_env.scene["foot_self_contact"]
            rod_ids, names = contacts.find_bodies(list(_DISPLAY_COLLISION_BODY_NAMES), preserve_order=True)
            assert tuple(names) == _DISPLAY_COLLISION_BODY_NAMES
            feet_ids, _ = robot.find_bodies(["left_ankle_3_link", "right_ankle_3_link"], preserve_order=True)
            initial_feet = robot.data.body_pos_w[:, feet_ids].clone()
            task_env.action_manager.process_action(torch.zeros(cfg.scene.num_envs, 12, device=device))
            peak_foot_force = torch.zeros(cfg.scene.num_envs, device=device)
            peak_rod_force = torch.zeros_like(peak_foot_force)
            # Deliberate initial foot overlap probes filtering, not post-impact controller stability.
            for _ in range(10):
                task_env.action_manager.apply_action()
                task_env.scene.write_data_to_sim()
                task_env.sim.step(render=False)
                task_env.scene.update(task_env.physics_dt)
                # The matrix reports only left-foot/right-foot contact, not other self-contacts.
                peak_foot_force = torch.maximum(
                    peak_foot_force, foot_contacts.data.force_matrix_w.norm(dim=-1).amax(dim=(1, 2))
                )
                peak_rod_force = torch.maximum(
                    peak_rod_force, contacts.data.net_forces_w[:, rod_ids].norm(dim=-1).amax(dim=1)
                )
                assert torch.isfinite(robot.data.joint_pos).all()
                assert torch.isfinite(robot.data.joint_vel).all()
                assert robot.data.body_pos_w[..., 2].min() > 0.5  # Keep every body well above the ground.
            print(
                f"{device}, fast={fast}: foot contact={peak_foot_force.tolist()} N,"
                f" display contact={peak_rod_force.tolist()} N"
            )
            assert torch.all(peak_foot_force > 0.01), f"No foot contact; initial foot origins: {initial_feet.tolist()}"
            assert torch.all(peak_rod_force < 1.0e-6), "Display rods must not generate robot self-contact forces."
    finally:
        env.close()
