# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared Schaeffler command sampling contracts; no external USD or physics scene needed."""

# ruff: noqa: E402

import tensordict  # noqa: F401

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.mdp.commands import (
    MixedVelocityCommand,
    MixedVelocityCommandCfg,
)


def make_command_cfg():
    cfg = load_cfg_from_registry("Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0", "env_cfg_entry_point")
    return cfg.commands.base_velocity.copy()


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_exact_straight_population_and_partial_resampling(probability):
    cfg = make_command_cfg()
    cfg.rel_straight_envs = probability
    cfg.ranges.lin_vel_y = (-0.2, 0.2)
    cfg.ranges.ang_vel_z = (-0.3, 0.3)
    env = SimpleNamespace(scene={"robot": SimpleNamespace()}, num_envs=20000, device="cpu")
    command = MixedVelocityCommand(cfg, env)
    torch.manual_seed(42)
    command._resample_command(torch.arange(env.num_envs))
    command._update_command()
    sampled = command.command.clone()
    straight = (sampled[:, 1:] == 0.0).all(dim=-1)
    assert straight.float().mean().item() == pytest.approx(probability, abs=0.01)
    assert (sampled[:, 0] >= 3.0).all() and (sampled[:, 0] <= 6.0).all()
    assert sampled[:, 2].abs().max() <= 0.3
    if probability < 1.0:
        assert 0.48 < (sampled[~straight, 2] > 0).float().mean() < 0.52
    command._resample_command(torch.tensor([0, 2, 4]))
    unchanged = torch.ones(env.num_envs, dtype=torch.bool)
    unchanged[[0, 2, 4]] = False
    torch.testing.assert_close(command.command[unchanged], sampled[unchanged])
    command.is_standing_env[[0, 2]] = True
    command._update_command()
    assert (command.command[[0, 2]] == 0.0).all()


@pytest.mark.parametrize(
    "probability,yaw_range", [(0.0, (-0.3, 0.3)), (0.5, (0.0, 0.0)), (1.0, (0.0, 0.0)), (0.5, [0.0, 0.0])]
)
def test_disabled_or_ineffective_mixing_preserves_uniform_samples_and_rng(probability, yaw_range):
    cfg = make_command_cfg()
    cfg.rel_straight_envs = probability
    cfg.ranges.ang_vel_z = yaw_range
    env = SimpleNamespace(scene={"robot": SimpleNamespace()}, num_envs=32, device="cpu")
    uniform = UniformVelocityCommand(cfg, env)
    mixed = MixedVelocityCommand(cfg, env)
    for command in (uniform, mixed):
        torch.manual_seed(42)
        command._resample_command(torch.arange(env.num_envs))
        command._update_command()
        if command is uniform:
            expected_rng = torch.get_rng_state()
    torch.testing.assert_close(mixed.command, uniform.command, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    torch.testing.assert_close(mixed.is_standing_env, uniform.is_standing_env)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan")])
def test_invalid_straight_probability_is_rejected(probability):
    cfg = make_command_cfg()
    cfg.rel_straight_envs = probability
    with pytest.raises(ValueError, match="rel_straight_envs"):
        MixedVelocityCommand(cfg, SimpleNamespace())


def test_heading_position_commands_are_rejected():
    cfg = make_command_cfg()
    cfg.heading_command = True
    with pytest.raises(ValueError, match="heading_command"):
        MixedVelocityCommand(cfg, SimpleNamespace())


def test_shared_sampling_is_available_without_heading_observations_across_baseline_profiles():
    tasks = [
        name
        for name in gym.registry
        if name.startswith(
            ("Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg", "Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg")
        )
        and "-Tracking-" not in name
    ]
    assert len(tasks) == 72
    for task in tasks:
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        assert isinstance(cfg.commands.base_velocity, MixedVelocityCommandCfg)
        assert cfg.commands.base_velocity.rel_straight_envs == 0.5
        assert cfg.commands.base_velocity.ranges.ang_vel_z == (0.0, 0.0)
        assert cfg.commands.base_velocity.ranges.lin_vel_x == (3.0, 6.0)
        assert not hasattr(cfg.observations.policy, "imu_heading_error")
        cfg.commands.base_velocity.rel_straight_envs = 0.25
        restored = type(cfg)()
        restored.from_dict(cfg.to_dict())
        assert restored.commands.base_velocity.rel_straight_envs == 0.25
        assert restored.commands.base_velocity.class_type is MixedVelocityCommand
