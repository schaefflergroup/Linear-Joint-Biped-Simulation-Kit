# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in full-physics logging checks; run separately with ISAACLAB_TEST_SCHAEFFLER_LOGGING=1."""

import os
import sys

import pytest

if os.environ.get("ISAACLAB_TEST_SCHAEFFLER_LOGGING") != "1":
    pytest.skip("Requires the local locomotion USD and Isaac Sim.", allow_module_level=True)

if sys.platform == "win32":
    import tensordict  # noqa: F401

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, device="cpu").app

import gymnasium as gym
import torch

import omni.usd

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import MeshPlaneTerrainCfg, TerrainGeneratorCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.config.rotary_env_cfg import (
    SchaefflerBipedalLegAmpEnvCfg,
    SchaefflerBipedalLegFlatEnvCfg,
)


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("com_rewards", [False, True])
def test_tracking_captures_terminal_states_before_reset_and_command_resampling(amp, com_rewards):
    omni.usd.get_context().new_stage()
    cfg = SchaefflerBipedalLegAmpEnvCfg() if amp else SchaefflerBipedalLegFlatEnvCfg()
    cfg.scene.num_envs = 2
    # Keep this reset/logging test independent of the shared grid-floor USD.
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.use_terrain_origins = False
    cfg.scene.terrain.visual_material = None
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 8.0),
        num_rows=1,
        num_cols=1,
        border_width=0.0,
        sub_terrains={"flat": MeshPlaneTerrainCfg()},
        use_cache=False,
    )
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.5, size=(1.0, 1.0)),
        mesh_prim_paths=["/World/ground"],
        ray_alignment="yaw",
    )
    cfg.sim.device = "cpu"
    cfg.sim.use_fabric = False
    cfg.seed = 7
    cfg.episode_length_s = 0.04
    cfg.events.reset_reference = None
    cfg.commands.base_velocity.resampling_time_range = (0.01, 0.01)
    cfg.rewards.track_linear_velocity.weight = 0.0 if com_rewards else 2.0
    cfg.rewards.track_com_linear_velocity.weight = 2.0 if com_rewards else 0.0
    cfg.rewards.base_motion_direction.weight = 0.5 if com_rewards else 0.0
    cfg.rewards.track_angular_velocity.weight = 0.0 if com_rewards else 0.5
    cfg.rewards.track_com_yaw_rate.weight = 0.5 if com_rewards else 0.0
    for term in (cfg.rewards.track_linear_velocity, cfg.rewards.track_com_linear_velocity):
        term.params.update(sigma=0.1, final_sigma=0.1)
    task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg{'-AMP' if amp else ''}-v0"
    env = gym.make(task, cfg=cfg)
    try:
        # Match IsaacLab's multi-environment tests: closing one scene must not stop Kit.
        env.unwrapped.sim._app_control_on_stop_handle = None
        env.reset()
        core = env.unwrapped
        metrics = core.create_training_metrics()
        wrapped_compute = core.reward_manager.compute
        assert core.create_training_metrics() is metrics
        assert core.reward_manager.compute == wrapped_compute  # No stacked hooks.
        original_compute = core._reward_compute_without_metrics
        expected = {}
        elapsed_steps = torch.zeros(2)
        # The first actual episode lasts one step, regardless of this synthetic age.
        core.episode_length_buf[:] = core.max_episode_length - 1

        def capture(dt):
            reward = original_compute(dt)
            robot = core.scene["robot"]
            command = core.command_manager.get_command("base_velocity").clone()
            velocity = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), robot.data.root_lin_vel_w)
            expected["error"] = (velocity[:, :2] - command[:, :2]).norm(dim=-1)
            expected["command"] = command
            expected["reward"] = reward.clone()
            expected["episode_sums"] = {
                name: value.clone() for name, value in core.reward_manager._episode_sums.items()
            }
            return reward

        core._reward_compute_without_metrics = capture
        reset_count = 0
        logs = []
        with torch.inference_mode():
            for _ in range(9):
                elapsed_steps += 1
                obs, reward, terminated, truncated, extras = env.step(torch.zeros(2, 12))
                values = metrics.pop_metrics()
                assert values["Tracking/body_linear_mae_mps"] == pytest.approx(expected["error"].mean().item())
                assert values["Tracking/body_linear_rmse_mps"] == pytest.approx(
                    expected["error"].square().mean().sqrt().item()
                )
                assert values["Tracking/body_linear_fixed_score"] == pytest.approx(
                    torch.exp(-(expected["error"] / 0.5).square()).mean().item(), abs=1e-8
                )
                assert values["Tracking/command_speed_mps"] == pytest.approx(
                    expected["command"][:, :2].norm(dim=-1).mean().item()
                )
                torch.testing.assert_close(reward, expected["reward"])
                assert torch.isfinite(obs["policy"]).all()
                key = "Curriculum/com_linear_tracking_sigma" if com_rewards else "Curriculum/linear_tracking_sigma"
                assert extras["log"][key] == 0.1
                done = terminated | truncated
                reset_count += int(done.sum())
                assert values["Episodes/completed"] == int(done.sum())
                assert values["Episodes/falls"] == int(terminated.sum())
                assert values["Episodes/timeouts"] == int((truncated & ~terminated).sum())
                if done.any():
                    assert values["Episodes/fall_fraction"] == pytest.approx(terminated[done].float().mean().item())
                    assert values["Episodes/timeout_fraction"] == pytest.approx(
                        (truncated & ~terminated)[done].float().mean().item()
                    )
                    duration = elapsed_steps[done] * core.step_dt
                    assert values["Episodes/actual_duration_s"] == pytest.approx(duration.mean().item())
                    for name, total in expected["episode_sums"].items():
                        assert values[f"Episode_Reward_Per_Second/{name}"] == pytest.approx(
                            (total[done] / duration).mean().item()
                        )
                    elapsed_steps[done] = 0
                    robot = core.scene["robot"]
                    reset_com = robot.data.root_link_pos_w + quat_apply(
                        robot.data.root_link_quat_w, robot.data.body_com_pos_b[:, 0]
                    )
                    torch.testing.assert_close(metrics._origin[done], reset_com[done, :2])
                    histories = [metrics._com_linear, metrics._com_yaw]
                    if com_rewards:
                        histories += [
                            core.reward_manager.get_term_cfg(name).func
                            for name in ("base_motion_direction", "track_com_linear_velocity", "track_com_yaw_rate")
                        ]
                    for term in histories:
                        torch.testing.assert_close(
                            term._position_history[:, done],
                            reset_com[done, :2].expand_as(term._position_history[:, done]),
                        )
                else:
                    assert "Episodes/actual_duration_s" not in values
                    assert "Episodes/fall_fraction" not in values
                    assert "Episodes/timeout_fraction" not in values
                logs.append((extras["log"], dict(extras["log"])))
                assert metrics.pop_metrics() == {}
        assert reset_count >= 4
        for snapshot, original in logs:
            assert snapshot.keys() == original.keys()
            for key in original:
                if isinstance(original[key], torch.Tensor):
                    torch.testing.assert_close(snapshot[key], original[key])
                else:
                    assert snapshot[key] == original[key]
    finally:
        env.close()
