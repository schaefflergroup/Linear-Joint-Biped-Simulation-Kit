# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402
"""Opt-in real-USD feedback/reset/backdrive checks; run this file separately.

Set ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET=1. Only the spawned stage is changed, never
source USD layers. Two CPU environments keep this small enough for laptop GPUs.
"""

import os

import tensordict  # noqa: F401

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import pytest
import torch

from isaaclab.sensors import RayCaster, RayCasterCfg, patterns
from isaaclab.sim import create_new_stage
from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg
from isaaclab.utils.types import ArticulationActions

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.constants import TRANSMISSION_NAMES

pytestmark = pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_BIPED_ASSET") != "1", reason="Requires the locomotion Schaeffler USD."
)


def _use_procedural_flat_ground(cfg):
    # Same flat contact surface/material; no dependency on NVIDIA's visual grid USD.
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 8.0),
        num_rows=1,
        num_cols=2,
        border_width=0.0,
        sub_terrains={"plane": MeshPlaneTerrainCfg(proportion=1.0)},
    )
    # The clearance reset uses this mesh for its ground-height query.
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(0.1, 0.1)),
        mesh_prim_paths=["/World/ground"],
        update_period=cfg.sim.dt * cfg.decimation,
        debug_vis=False,
    )


def _check_estimates(core):
    robot = core.scene["robot"]
    errors = []
    for name in TRANSMISSION_NAMES:
        actuator = robot.actuators[name]
        q, qd = actuator.get_estimated_joint_state()
        ids = actuator.joint_indices
        torch.testing.assert_close(q, robot.data.joint_pos[:, ids], atol=1.0e-4, rtol=1.0e-3)
        torch.testing.assert_close(qd, robot.data.joint_vel[:, ids], atol=0.003, rtol=1.0e-3)
        errors.append((q - robot.data.joint_pos[:, ids]).abs().max().item())
    return max(errors)


def _install_effort_check(core, monkeypatch):
    robot = core.scene["robot"]
    references = {}
    for name in TRANSMISSION_NAMES:
        actual = robot.actuators[name]
        cfg = actual.cfg.replace(feedback_mode="joint_state", drive_feedback=None)
        references[name] = cfg.class_type(
            cfg,
            joint_names=actual.joint_names,
            joint_ids=actual.joint_indices,
            num_envs=core.num_envs,
            device=core.device,
        )
    original_write = core.scene.write_data_to_sim
    errors = []

    def checked_write():
        original_write()
        for name, reference in references.items():
            actual = robot.actuators[name]
            ids = actual.joint_indices
            reference.compute(
                ArticulationActions(
                    robot.data.joint_pos_target[:, ids],
                    robot.data.joint_vel_target[:, ids],
                    robot.data.joint_effort_target[:, ids],
                ),
                robot.data.joint_pos[:, ids],
                robot.data.joint_vel[:, ids],
            )
            torch.testing.assert_close(actual.applied_effort, reference.applied_effort, atol=0.03, rtol=0.003)
            errors.append((actual.applied_effort - reference.applied_effort).abs().max().item())

    monkeypatch.setattr(core.scene, "write_data_to_sim", checked_write)
    return errors


@pytest.mark.parametrize("suffix", ("", "-Fast", "-AMP", "-AMP-Fast"))
def test_floating_feedback_observations_resets_and_effort_parity(suffix, monkeypatch):
    create_new_stage()
    task = "Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback" + suffix + "-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.seed = 42
    cfg.scene.num_envs = 2
    _use_procedural_flat_ground(cfg)
    cfg.sim.device = "cpu"
    cfg.sim.render_interval = 100
    cfg.events.push_robot = None
    cfg.observations.policy.enable_corruption = False
    cfg.episode_length_s = 0.12  # Exercise automatic reset as well as explicit partial reset.
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            observations, _ = env.reset()
            core = env.unwrapped
            assert not core.scene["robot"].is_fixed_base
            errors = _install_effort_check(core, monkeypatch)
            peak_q_error = _check_estimates(core)
            timeout_count = 0
            for step in range(28):
                action = torch.full((2, 12), 0.02 * (-1.0 if step % 8 < 4 else 1.0))
                observations, reward, terminated, truncated, info = env.step(action)
                assert torch.isfinite(reward).all()
                assert all(torch.isfinite(value).all() for value in observations.values())
                assert observations["policy"].shape == (2, 633)
                assert observations["critic"].shape == (2, 636)
                if "AMP" in suffix:
                    assert observations["amp"].shape == (2, 390)
                    assert torch.isfinite(info["amp_terminal_observations"]).all()
                peak_q_error = max(peak_q_error, _check_estimates(core))
                timeout_count += int(truncated.sum())
                if step == 5:
                    core._reset_idx(torch.tensor([0]))
                    core.observation_manager.compute(update_history=False)
                    _check_estimates(core)
            assert timeout_count > 0
            print(f"{task}: peak estimate error={peak_q_error:.3g} rad; effort difference={max(errors):.3g} Nm")
    finally:
        env.close()
        RayCaster.meshes.clear()


@pytest.mark.parametrize("fast", (False, True))
def test_foot_load_backdrives_outputs_and_encoder_pd_responds(fast, monkeypatch):
    create_new_stage()
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback{'-Fast' if fast else ''}-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.seed = 42
    cfg.scene.num_envs = 2
    _use_procedural_flat_ground(cfg)
    cfg.sim.device = "cpu"
    cfg.sim.render_interval = 100
    cfg.scene.robot.spawn.articulation_props.fix_root_link = True
    cfg.scene.robot.spawn.rigid_props.disable_gravity = True
    cfg.scene.robot.init_state.pos = (0.0, 0.0, 1.6)
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            env.reset()
            core = env.unwrapped
            robot = core.scene["robot"]
            assert robot.is_fixed_base
            _install_effort_check(core, monkeypatch)
            zero = torch.zeros(2, 12)
            for _ in range(10):
                env.step(zero)
            # Warm-up can settle the clones slightly differently. Start the load
            # experiment from the same complete joint state, including display rods.
            position = robot.data.joint_pos[1:2].expand(2, -1).clone()
            velocity = robot.data.joint_vel[1:2].expand(2, -1).clone()
            robot.reset()
            robot.write_joint_state_to_sim(position, velocity)
            core.observation_manager.compute(update_history=False)
            core.scene.write_data_to_sim()
            torch.testing.assert_close(robot.data.joint_pos[0], robot.data.joint_pos[1], atol=0.0, rtol=0.0)
            torch.testing.assert_close(robot.data.joint_vel[0], robot.data.joint_vel[1], atol=0.0, rtol=0.0)
            actuator = robot.actuators["right_ankle"]
            torch.testing.assert_close(actuator.applied_effort[0], actuator.applied_effort[1], atol=1.0e-5, rtol=1.0e-5)
            ids = actuator.joint_indices
            foot_ids, _ = robot.find_bodies("right_ankle_3_link")
            load = torch.zeros(2, 1, 3)
            load[0, 0, 1] = 2.0  # A real foot-link torque, not a force on a display rod.
            robot.set_external_force_and_torque(torch.zeros_like(load), load, body_ids=foot_ids, is_global=True)
            motion, response, work = [], [], []
            checked_write = core.scene.write_data_to_sim

            def record_response():
                checked_write()
                # Pair effort with the same pre-physics state that generated it.
                # Sampling only after env.step aliases the 1 kHz PD response.
                dq = robot.data.joint_pos[0, ids] - robot.data.joint_pos[1, ids]
                torque = actuator.applied_effort[0] - actuator.applied_effort[1]
                motion.append(dq.abs().max().item())
                response.append(torque.abs().max().item())
                work.append((dq * torque).sum().item())

            monkeypatch.setattr(core.scene, "write_data_to_sim", record_response)
            for _ in range(5):
                _, _, terminated, truncated, _ = env.step(zero)
                assert not (terminated | truncated).any()
                _check_estimates(core)
            assert max(motion) > 1.0e-5, "The physical foot load did not backdrive the outputs."
            assert max(response) > 1.0e-3, "The encoder-feedback PD did not react to the external load."
            assert min(work) < -1.0e-7, "Expected a restoring PD effort against the backdriven displacement."
            print(f"Backdrive fast={fast}: motion={max(motion):.3g} rad, PD response={max(response):.3g} Nm")
    finally:
        env.close()
        RayCaster.meshes.clear()
