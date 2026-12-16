# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

# ruff: noqa: E402

"""Opt-in scene checks, with one Isaac Sim subprocess per case.

Set ISAACLAB_TEST_TRANSMISSION_SHOWCASE=1 for physics tests and
ISAACLAB_TEST_TRANSMISSION_CAMERAS=1 for the three-camera GPU rendering test.
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ENABLE_CAMERAS = os.environ.get("ISAACLAB_TEST_TRANSMISSION_CAMERAS") == "1"


def _run_isolated_case(case):
    # Repeated scene teardown can fault inside PhysX during shutdown on Windows.
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=300,
    )
    assert result.returncode == 0 and "TRANSMISSION_SMOKE_OK" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_TRANSMISSION_SHOWCASE") != "1", reason="Requires the showcase USD assets."
)
@pytest.mark.parametrize(
    "task",
    (
        "Isaac-Parallel-Transmission-Linear-Franka-Play-v0",
        "Isaac-Parallel-Transmission-Rotary-Franka-Play-v0",
        "Isaac-Parallel-Transmission-Linear-Franka-IK-Rel-Play-v0",
        "Isaac-Parallel-Transmission-Rotary-Franka-IK-Rel-Play-v0",
        "Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-Play-v0",
        "Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Actuator-Pos-Play-v0",
        "Isaac-Bipedal-Leg-Schaeffler-Right-Play-v0",
    ),
)
def test_showcase_reset_and_step(task):
    _run_isolated_case(task)


def _check_showcase(task):
    import gymnasium as gym
    import torch

    from isaaclab.sim import create_new_stage

    from isaaclab_tasks.utils import load_cfg_from_registry

    import isaaclab_parallel_transmission.tasks  # noqa: F401
    from isaaclab_parallel_transmission.articulations import ParallelTransmissionArticulation

    create_new_stage()
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 1
    cfg.sim.device = "cpu"
    cfg.seed = 42
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            env.reset()
            core = env.unwrapped
            robot = core.scene["robot"]
            assert isinstance(robot, ParallelTransmissionArticulation)
            action = torch.zeros(1, core.action_manager.total_action_dim)
            for _ in range(12):
                observations, rewards, terminated, truncated, _ = env.step(action)
                column = 0
                for name, shape in zip(
                    core.observation_manager.active_terms["policy"],
                    core.observation_manager.group_obs_term_dim["policy"],
                ):
                    width = math.prod(shape)
                    value = observations["policy"][:, column : column + width]
                    if name == "jacobian_cond":
                        # The showcase exposes singularity diagnostics, not a sanitized RL observation.
                        actuator = robot.actuators["parallel_transmission"]
                        jacobian = actuator._last_jacobian_health_source
                        expected = torch.linalg.cond(jacobian.double()).to(value.dtype)
                        torch.testing.assert_close(value[:, 0], expected, equal_nan=True)
                        assert actuator.jacobian_is_singular[~torch.isfinite(value).all(dim=1)].all()
                    else:
                        assert torch.isfinite(value).all(), name
                    column += width
                assert torch.isfinite(rewards).all()
                assert torch.isfinite(robot.data.joint_pos).all()
                assert torch.isfinite(robot.data.joint_vel).all()
                assert torch.isfinite(robot.data.applied_torque).all()
                assert not terminated.any() and not truncated.any()
            env.reset()
            assert torch.isfinite(robot.data.joint_pos).all()
    finally:
        env.close()


@pytest.mark.skipif(not _ENABLE_CAMERAS, reason="Enable the opt-in GPU camera check.")
def test_wrist_cameras_produce_nonempty_rgb():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the camera rendering check.")
    _run_isolated_case("cameras")


def _check_wrist_cameras():
    import gymnasium as gym
    import torch

    from isaaclab.sim import create_new_stage

    from isaaclab_tasks.utils import load_cfg_from_registry

    import isaaclab_parallel_transmission.tasks  # noqa: F401

    create_new_stage()
    task = "Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-Camera-Play-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.seed = 42
    for name in ("front_rgb", "left_rgb", "corner_rgb"):
        getattr(cfg.observations.wrist_cameras, name).params["save_image_to_file"] = False
    env = gym.make(task, cfg=cfg)
    try:
        with torch.inference_mode():
            env.reset()
            core = env.unwrapped
            action = torch.zeros(1, core.action_manager.total_action_dim, device=core.device)
            for _ in range(24):
                env.step(action)
            # Headless RTX can transiently return cleared buffers. Verify that every
            # camera and observation produces an image, not that every frame is usable.
            cameras = {
                "front_wrist_cam": "front_rgb",
                "left_wrist_cam": "left_rgb",
                "corner_wrist_cam": "corner_rgb",
            }
            seen = set()
            for _ in range(60):
                observations, _, _, _, _ = env.step(action)
                for name, term in cameras.items():
                    sensor = core.scene[name]
                    rgb = sensor.data.output["rgb"]
                    assert rgb.shape == (1, sensor.cfg.height, sensor.cfg.width, 3)
                    assert torch.isfinite(rgb).all()
                    image = observations["wrist_cameras"][term]
                    assert torch.isfinite(image).all()
                    if rgb.max() > rgb.min() and image.max() > image.min():
                        seen.add(name)
                if len(seen) == len(cameras):
                    break
            assert seen == set(cameras), f"Cameras without a usable RGB frame: {set(cameras) - seen}"
    finally:
        env.close()


if __name__ == "__main__":
    if sys.platform == "win32":
        import tensordict  # noqa: F401

    from isaaclab.app import AppLauncher

    case = sys.argv[1]
    app = AppLauncher(
        headless=True, device="cuda:0" if case == "cameras" else "cpu", enable_cameras=case == "cameras"
    ).app
    if case == "cameras":
        _check_wrist_cameras()
    else:
        _check_showcase(case)
    # Fast shutdown exits the process; emit success only after every assertion.
    print("TRANSMISSION_SMOKE_OK", flush=True)
    app.close()
