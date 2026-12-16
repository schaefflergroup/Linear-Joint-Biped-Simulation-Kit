# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in real-USD terrain/event integration; run separately with ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET=1."""

import os

import tensordict  # noqa: F401

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import numpy as np
import pytest
import torch

from isaaclab.sensors import RayCaster
from isaaclab.sim import create_new_stage
from isaaclab.utils.math import quat_apply

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission.algorithms.rsl_rl.amp.motion_loader import AmpMotionLoader
from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.constants import (
    DEFAULT_MOTION_FILE,
    FOOT_BODY_NAMES,
    TRANSMISSION_NAMES,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp.events import (
    reset_bipedal_leg_displays,
)
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp.observations import amp_frame
from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.motion import SchaefflerMotion


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the locomotion Schaeffler USD."
)
@pytest.mark.parametrize("amp", (False, True))
def test_com_tracking_full_physics_resets_and_observation_contract(amp):
    create_new_stage()
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg{'-AMP' if amp else ''}-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.seed = 42
    cfg.scene.num_envs = 2
    cfg.sim.device = "cpu"
    cfg.rewards.base_motion_direction.weight = 0.5
    cfg.rewards.track_linear_velocity.weight = 0.0
    cfg.rewards.track_angular_velocity.weight = 0.0
    cfg.rewards.track_com_linear_velocity.weight = 2.0
    cfg.rewards.track_com_yaw_rate.weight = 0.5
    cfg.events.reset_reference.params["reference_probability"] = float(amp)
    if not amp:
        cfg.events.reset_reference.params["motion_file"] = None
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            env.reset()
            task_env = env.unwrapped
            robot = task_env.scene["robot"]
            terms = {
                name: task_env.reward_manager.get_term_cfg(name).func
                for name in ("base_motion_direction", "track_com_linear_velocity", "track_com_yaw_rate")
            }
            for term in terms.values():
                torch.testing.assert_close(term._reference_heading, robot.data.heading_w)
            commands = task_env.command_manager.get_command("base_velocity")
            turn_commands = torch.tensor([[0.0, 0.0, -0.4], [0.0, 0.0, 0.4]])
            for step in range(2 * terms["track_com_yaw_rate"]._window_steps + 18):
                # Exercise the body fallback before collecting a full moving COM history.
                commands[:] = turn_commands if step < 12 else torch.tensor([3.0, 0.0, 0.0])
                observations, rewards, terminated, time_out, _ = env.step(torch.zeros(2, 12))
                assert torch.isfinite(rewards).all()
                for term in terms.values():
                    assert torch.isfinite(term._reward).all()
                    assert ((term._reward >= 0.0) & (term._reward <= 1.0)).all()
                if step < 12:
                    active = ~(terminated | time_out)
                    error = robot.data.root_ang_vel_w[:, 2] - turn_commands[:, 2]
                    expected = torch.exp(-cfg.rewards.track_com_yaw_rate.params["sigma"] * error.square())
                    torch.testing.assert_close(terms["track_com_yaw_rate"]._reward[active], expected[active])
                assert all(torch.isfinite(value).all() for value in observations.values())
            assert observations["policy"].shape == (2, 633)
            assert observations["critic"].shape == (2, 636)
            if amp:
                assert observations["amp"].shape == (2, 390)
            else:
                assert "amp" not in observations
            other_histories = {name: term._position_history[:, 1].clone() for name, term in terms.items()}
            task_env._reset_idx(torch.tensor([0]))
            reset_com = robot.data.root_link_pos_w + quat_apply(
                robot.data.root_link_quat_w, robot.data.body_com_pos_b[:, 0]
            )
            for name, term in terms.items():
                torch.testing.assert_close(term._position_history[:, 1], other_histories[name])
                torch.testing.assert_close(term._reference_heading[0], robot.data.heading_w[0])
                torch.testing.assert_close(
                    term._position_history[:, 0],
                    reset_com[0, :2].expand_as(term._position_history[:, 0]),
                )
                assert term._sample_count[0] == 0
            task_env.episode_length_buf[1] = task_env.max_episode_length - 1
            _, _, _, time_out, info = env.step(torch.zeros(2, 12))
            assert time_out[1]
            for name, term in terms.items():
                assert term._sample_count[1] == 0
                torch.testing.assert_close(term._reference_heading[1], robot.data.heading_w[1])
                assert torch.isfinite(info["log"][f"Episode_Reward/{name}"])
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the locomotion Schaeffler USD."
)
@pytest.mark.parametrize("fast", (False, True))
def test_calibrated_reference_frames_preserve_fk_and_pass_reset_guard(fast):
    create_new_stage()
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP{'-Fast' if fast else ''}-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 1
    cfg.sim.device = "cpu"
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            env.reset()
            task_env = env.unwrapped
            robot = task_env.scene["robot"]
            ids = torch.tensor([0])
            output_ids, names = robot.find_joints(SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES, preserve_order=True)
            foot_ids, _ = robot.find_bodies(FOOT_BODY_NAMES, preserve_order=True)
            motion = SchaefflerMotion(DEFAULT_MOTION_FILE, names)
            expert = AmpMotionLoader(DEFAULT_MOTION_FILE, names, task_env.step_dt, key_body_names=FOOT_BODY_NAMES)
            q, qd = torch.from_numpy(motion.joint_pos), torch.from_numpy(motion.joint_vel)
            limits = robot.data.soft_joint_pos_limits[0, output_ids]
            assert ((q >= limits[:, 0]) & (q <= limits[:, 1])).all()
            assert (qd.abs() <= robot.data.joint_vel_limits[0, output_ids]).all()
            guard_cfg = task_env.event_manager.get_term_cfg("reset_foot_clearance")
            guard = guard_cfg.func
            with np.load(motion.path, allow_pickle=False) as source:
                for frame in range(motion.num_frames):
                    root = torch.from_numpy(motion.root_state[frame : frame + 1]).clone()
                    root[:, :2] = task_env.scene.env_origins[:, :2]
                    root[:, 2] += task_env.scene.env_origins[:, 2]
                    robot.write_root_link_state_to_sim(root)
                    robot.write_joint_state_to_sim(q[frame : frame + 1], qd[frame : frame + 1], joint_ids=output_ids)
                    if not fast:
                        reset_bipedal_leg_displays(task_env, ids)
                    # Source bodies 11/12 are the right/left foot link origins.
                    expected = torch.from_numpy(source["body_pos_w"][frame + motion.start_frame, 11:13]).clone()
                    recorded_root = torch.from_numpy(source["body_pos_w"][frame + motion.start_frame, 0])
                    expected += root[0, :3] - recorded_root
                    torch.testing.assert_close(robot.data.body_link_pos_w[0, foot_ids], expected, atol=5.0e-6, rtol=0)
                    torch.testing.assert_close(
                        amp_frame(task_env, **task_env._amp_frame_params)[0],
                        torch.from_numpy(expert.source_frames[0][frame]),
                        atol=1.0e-5,
                        rtol=1.0e-6,
                    )
                    assert guard._clearance(ids).min() >= guard_cfg.params["min_clearance"]
                    guard(task_env, ids, **guard_cfg.params)
                    assert guard._metrics["Reset/nominal_pose_fallback_fraction"] == 0.0
                    assert guard._metrics["Reset/root_lift_fraction"] == 0.0
                    torch.testing.assert_close(robot.data.joint_pos[:, output_ids], q[frame : frame + 1])
                    torch.testing.assert_close(robot.data.joint_vel[:, output_ids], qd[frame : frame + 1])
                    assert guard._display_valid(ids).all()
    finally:
        env.close()


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the locomotion Schaeffler USD."
)
@pytest.mark.parametrize("profile", ("", "-Linear", "-Delayed-Friction", "-Linear-Delayed-Friction"))
@pytest.mark.parametrize("fast", (False, True))
def test_terrain_randomization_reset_and_curriculum_with_real_schaeffler(profile, fast, monkeypatch):
    create_new_stage()
    task = f"Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg{profile}-AMP{'-Fast' if fast else ''}-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 2
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.border_width = 3.0
    cfg.sim.device = "cpu"
    cfg.seed = 42
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            task_env = env.unwrapped
            robot = task_env.scene["robot"]
            output_ids, names = robot.find_joints(SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES, preserve_order=True)
            assert names == SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES and len(robot.joint_names) == 44
            nominal = torch.tensor([cfg.scene.robot.init_state.joint_pos[name] for name in names])
            defaults = robot.data.default_joint_pos[:, output_ids].clone()
            assert (defaults - nominal).abs().max() <= 0.010001
            assert not torch.equal(defaults[0], defaults[1])
            display_ids = [index for index in range(robot.num_joints) if index not in output_ids]
            torch.testing.assert_close(robot.data.default_joint_pos[:, display_ids], torch.zeros(2, 32))
            materials = robot.root_physx_view.get_material_properties()
            assert torch.all(materials[..., 0] >= 0.3) and torch.all(materials[..., 0] <= 1.6)
            assert torch.all(materials[..., 1] <= materials[..., 0])
            base_ids, _ = robot.find_bodies("base_link")
            coms = robot.root_physx_view.get_coms()[..., :3]
            assert not torch.equal(coms[0, base_ids], coms[1, base_ids])
            assert torch.all((coms[0, base_ids] - coms[1, base_ids]).abs() <= torch.tensor([0.05, 0.1, 0.1]))
            other_bodies = [index for index in range(robot.num_bodies) if index not in base_ids]
            torch.testing.assert_close(coms[0, other_bodies], coms[1, other_bodies])
            action = task_env.action_manager.get_term("actuator_pos" if "-Linear" in profile else "joint_pos")
            zero = torch.zeros(2, 12)
            action.process_actions(zero)
            expected = defaults.clone()
            if "-Linear" in profile:
                for name in TRANSMISSION_NAMES:
                    actuator = robot.actuators[name]
                    joint_names = getattr(actuator.cfg, "output_joint_names", None) or actuator.joint_names
                    columns = [names.index(joint_name) for joint_name in joint_names]
                    expected[:, columns] = actuator.compute_control_state(
                        robot.data.default_joint_pos[:, actuator.joint_indices]
                    )[0]
            torch.testing.assert_close(action.processed_actions, expected)
            # Exercise the physics-substep action/write sequence without advancing the scene.
            # Full displays must reuse compute() telemetry, including delayed command profiles.
            solve_counts = dict.fromkeys(TRANSMISSION_NAMES, 0)
            with monkeypatch.context() as patcher:
                for name in TRANSMISSION_NAMES:
                    actuator = robot.actuators[name]
                    if hasattr(actuator, "_compute_linkage_kinematics"):
                        method = "_compute_linkage_kinematics"
                    else:
                        method = "_compute_linear_kinematics" if fast else "compute_linear_kinematics"
                    original = getattr(actuator, method)

                    def counted(*args, _name=name, _original=original, **kwargs):
                        solve_counts[_name] += 1
                        return _original(*args, **kwargs)

                    patcher.setattr(actuator, method, counted)
                action.apply_actions()
                robot.write_data_to_sim()
                assert all(count == 1 for count in solve_counts.values())
                if not fast:
                    for name in TRANSMISSION_NAMES:
                        actuator = robot.actuators[name]
                        ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
                        torch.testing.assert_close(
                            robot.data.joint_pos_target[:, ids], actuator.display_joint_positions
                        )
                        torch.testing.assert_close(
                            robot.data.joint_vel_target[:, ids], actuator.display_joint_velocities
                        )
                        torch.testing.assert_close(
                            robot._joint_pos_target_sim[:, ids], actuator.display_joint_positions
                        )
                        torch.testing.assert_close(
                            robot._joint_vel_target_sim[:, ids], actuator.display_joint_velocities
                        )
            observations, _ = env.reset()
            for _ in range(12):
                observations, rewards, _, _, _ = env.step(zero)
                assert torch.isfinite(rewards).all()
                assert all(torch.isfinite(value).all() for value in observations.values())
            assert observations["policy"].shape == (2, 633)
            assert observations["critic"].shape == (2, 636)
            assert observations["amp"].shape == (2, 390)
            assert torch.isfinite(task_env.scene["height_scanner"].data.ray_hits_w).all()
            assert torch.isfinite(robot.data.joint_pos).all() and torch.isfinite(robot.data.joint_vel).all()
            velocity = robot.data.root_vel_w.clone()
            task_env.event_manager.apply(mode="interval", dt=3.0)
            assert torch.all((robot.data.root_vel_w - velocity).abs().sum(dim=-1) > 0.0)
            task_env._reset_idx(torch.tensor([0]))
            torch.testing.assert_close(robot.data.default_joint_pos[:, output_ids], defaults)
            if not fast:
                for name in TRANSMISSION_NAMES:
                    actuator = robot.actuators[name]
                    assert actuator.display_joint_ik_valid.all()
                    ids, _ = robot.find_joints(actuator.display_joint_names, preserve_order=True)
                    torch.testing.assert_close(robot.data.joint_pos[0, ids], actuator.display_joint_positions[0])
            terrain = task_env.scene.terrain
            terrain.terrain_levels[:] = 0
            root = robot.data.root_link_state_w.clone()
            root[:, :2] = task_env.scene.env_origins[:, :2]
            root[0, 0] += 5.0
            robot.write_root_link_state_to_sim(root)
            cfg.curriculum.terrain_levels.func(task_env, torch.arange(2))
            torch.testing.assert_close(terrain.terrain_levels, torch.tensor([1, 0]))
    finally:
        env.close()
        # Each test replaces the stage. Release cached Warp meshes before the
        # next config validation walks the ray caster class's shared cache.
        RayCaster.meshes.clear()
