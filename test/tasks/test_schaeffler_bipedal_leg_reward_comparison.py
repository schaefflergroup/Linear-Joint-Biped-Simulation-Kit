# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU-only reward comparison launcher checks; no Isaac Sim or training is started."""

import argparse
import ast
import importlib.util
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/tools/compare_rewards.py"
)
spec = importlib.util.spec_from_file_location("schaeffler_reward_comparison", SCRIPT)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


@pytest.mark.parametrize("num_envs,max_iterations,seed", [(8092, 10000, 42), (16, 2, 7)])
@pytest.mark.parametrize("yaw_rate", [0.0, 0.3])
def test_plan_changes_only_rewards_and_names_in_each_mixed_pair(tmp_path, num_envs, max_iterations, seed, yaw_rate):
    args = argparse.Namespace(num_envs=num_envs, max_iterations=max_iterations, seed=seed, yaw_rate=yaw_rate)
    batch = tmp_path / "comparison"
    originals = comparison.launcher.build_plan(args, batch)
    jobs = comparison.build_plan(args, batch)
    assert Path(__file__).resolve().parents[2] == comparison.ROOT
    assert len(jobs) == len({job["name"] for job in jobs}) == 4
    assert len({job["console_log"] for job in jobs}) == 4
    assert not batch.exists()
    for gpu, algorithm in ((0, "ppo"), (1, "amp")):
        queue = [job for job in jobs if job["gpu"] == gpu]
        assert [job["reward_setting"] for job in queue] == ["body", "com"]
        original = next(job for job in originals if job["name"] == f"flat_{algorithm}_mixed_seed{seed}")
        for job in queue:
            assert job["task"] == original["task"]
            assert "-Delayed-Friction" not in job["task"] and "-Fast" not in job["task"]
            assert job["status"] == "pending"
            assert job["console_log"] == str(batch / f"{job['name']}.log")
            command = job["command"]
            assert command[command.index("--run_name") + 1] == f"{job['name']}_{batch.name}"
            non_rewards = [arg for arg in command if not arg.startswith("env.rewards.")]
            non_rewards[non_rewards.index("--run_name") + 1] = original["command"][
                original["command"].index("--run_name") + 1
            ]
            assert non_rewards == [arg for arg in original["command"] if not arg.startswith("env.rewards.")] + [
                "env.commands.base_velocity.heading_command=false",
                f"env.commands.base_velocity.ranges.ang_vel_z=[{-yaw_rate},{yaw_rate}]",
            ]


def test_reward_settings_explicitly_replace_instead_of_double_counting(tmp_path):
    args = argparse.Namespace(num_envs=16, max_iterations=2, seed=42, yaw_rate=0.3)
    expected = {
        "body": {
            "track_linear_velocity": 2.0,
            "track_angular_velocity": 0.5,
            "base_motion_direction": 0.0,
            "track_com_linear_velocity": 0.0,
            "track_com_yaw_rate": 0.0,
        },
        "com": {
            "track_linear_velocity": 0.0,
            "track_angular_velocity": 0.0,
            "base_motion_direction": 0.5,
            "track_com_linear_velocity": 2.0,
            "track_com_yaw_rate": 0.5,
        },
    }
    config = ast.parse((SCRIPT.parent.parent / "config/rotary_env_cfg.py").read_text(encoding="utf-8"))
    rewards = next(node for node in config.body if isinstance(node, ast.ClassDef) and node.name == "RewardsCfg")
    terms = {target.id for node in rewards.body if isinstance(node, ast.Assign) for target in node.targets}
    for job in comparison.build_plan(args, tmp_path / "batch"):
        overrides = [arg for arg in job["command"] if arg.startswith("env.rewards.") and ".weight=" in arg]
        assert len(overrides) == 5
        weights = {arg.split(".")[2]: float(arg.split("=", 1)[1]) for arg in overrides}
        assert weights == expected[job["reward_setting"]]
        assert weights.keys() <= terms
        for term in ("track_linear_velocity", "track_com_linear_velocity"):
            assert f"env.rewards.{term}.params.precision_fraction=0.0" in job["command"]


def test_dry_run_has_no_launch_or_output_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(comparison.sys, "argv", [str(SCRIPT), "--dry-run"])
    monkeypatch.setattr(comparison.launcher, "run_plan", lambda *args: pytest.fail("Dry run launched jobs."))
    assert comparison.main() == 0
    output = capsys.readouterr().out
    assert output.count("--num_envs 8092") == output.count("--max_iterations 10000") == 4
    assert output.count("[GPU 0]") == output.count("[GPU 1]") == 2
    assert output.count("env.commands.base_velocity.ranges.ang_vel_z=[-0.3,0.3]") == 4
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("yaw_rate", ["0", "0.3"])
def test_dry_run_from_another_working_directory(tmp_path, yaw_rate):
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT),
            "--dry-run",
            "--num_envs",
            "16",
            "--max_iterations",
            "2",
            "--seed",
            "7",
            "--yaw-rate",
            yaw_rate,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("--num_envs 16") == result.stdout.count("--max_iterations 2") == 4
    assert result.stdout.count("--seed 7") == 4
    yaw_override = f"env.commands.base_velocity.ranges.ang_vel_z=[{-float(yaw_rate)},{float(yaw_rate)}]"
    assert result.stdout.count(yaw_override) == 4
    assert "AppLauncher" not in result.stdout and "AppLauncher" not in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("option,value", [("--num_envs", "0"), ("--max_iterations", "-1")])
def test_nonpositive_sizes_are_rejected(option, value, monkeypatch):
    monkeypatch.setattr(comparison.sys, "argv", [str(SCRIPT), option, value, "--dry-run"])
    with pytest.raises(SystemExit) as error:
        comparison.main()
    assert error.value.code == 2


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_invalid_yaw_ranges_are_rejected(value, monkeypatch):
    monkeypatch.setattr(comparison.sys, "argv", [str(SCRIPT), "--yaw-rate", value, "--dry-run"])
    with pytest.raises(SystemExit) as error:
        comparison.main()
    assert error.value.code == 2


@pytest.mark.parametrize("key,value", [("CUDA_VISIBLE_DEVICES", "1,0"), ("WORLD_SIZE", "2")])
def test_hidden_gpus_and_distributed_launches_are_rejected(tmp_path, monkeypatch, key, value):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(comparison.sys, "argv", [str(SCRIPT)])
    monkeypatch.setattr(
        comparison.launcher, "run_plan", lambda *args: pytest.fail("Invalid environment launched jobs.")
    )
    with pytest.raises(SystemExit) as error:
        comparison.main()
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_main_reuses_queue_cleanup_and_propagates_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(comparison.sys, "argv", [str(SCRIPT)])
    run = Mock(return_value=1)
    register_signal = Mock()
    monkeypatch.setattr(comparison.launcher, "run_plan", run)
    monkeypatch.setattr(comparison.signal, "signal", register_signal)
    assert comparison.main() == 1
    jobs, batch = run.call_args.args
    assert len(jobs) == 4
    assert batch.parent == tmp_path / "logs/schaeffler_experiments" and batch.name.startswith("rewards_")
    register_signal.assert_called_once_with(signal.SIGTERM, comparison.launcher.interrupt)
    assert not list(tmp_path.iterdir())
