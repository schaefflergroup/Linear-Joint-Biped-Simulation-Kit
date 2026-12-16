# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU-only fixed tracking-curve launcher checks; no Isaac Sim or training is started."""

import argparse
import ast
import copy
import importlib.util
import math
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/tools/compare_rewards_fixed_sigma.py"
)
spec = importlib.util.spec_from_file_location("schaeffler_fixed_sigma", SCRIPT)
fixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)

EXPECTED_OVERRIDES = [
    "env.rewards.track_linear_velocity.params.sigma=0.1",
    "env.rewards.track_linear_velocity.params.final_sigma=0.1",
    "env.rewards.track_com_linear_velocity.params.sigma=0.1",
    "env.rewards.track_com_linear_velocity.params.final_sigma=0.1",
]


@pytest.mark.parametrize("num_envs,max_iterations,seed", [(8092, 10000, 42), (16, 2, 7)])
@pytest.mark.parametrize("yaw_rate", [0.0, 0.3])
def test_only_linear_sigma_and_names_change(tmp_path, monkeypatch, num_envs, max_iterations, seed, yaw_rate):
    args = argparse.Namespace(num_envs=num_envs, max_iterations=max_iterations, seed=seed, yaw_rate=yaw_rate)
    batch = tmp_path / "fixed_sigma"
    originals = fixed.comparison.build_plan(args, batch)
    snapshot = copy.deepcopy(originals)
    monkeypatch.setattr(fixed.comparison, "build_plan", lambda *args: originals)
    jobs = fixed.build_plan(args, batch)
    assert Path(__file__).resolve().parents[2] == fixed.ROOT
    assert len(jobs) == len({job["name"] for job in jobs}) == len({job["console_log"] for job in jobs}) == 4
    assert [(job["gpu"], job["reward_setting"]) for job in jobs] == [
        (0, "body"),
        (0, "com"),
        (1, "body"),
        (1, "com"),
    ]
    for job, original in zip(jobs, originals):
        assert job["task"] == original["task"]
        assert job["name"] == f"{original['name']}_fixed_sigma0p1"
        assert job["status"] == "pending" and job["linear_tracking_sigma"] == 0.1
        assert job["console_log"] == str(batch / f"{job['name']}.log")
        command = job["command"]
        assert command[-4:] == EXPECTED_OVERRIDES
        assert command[command.index("--run_name") + 1] == f"{job['name']}_{batch.name}"
        remaining = command[:-4]
        remaining[remaining.index("--run_name") + 1] = original["command"][original["command"].index("--run_name") + 1]
        assert remaining == original["command"]  # Weights, yaw/direction kernels and all dynamics are untouched.
        for term in ("track_linear_velocity", "track_com_linear_velocity"):
            assert f"env.rewards.{term}.params.precision_fraction=0.0" in command
    assert originals == snapshot
    assert not batch.exists()


def test_fixed_endpoints_keep_real_schedule_constant_without_changing_defaults():
    config = ast.parse((SCRIPT.parent.parent / "config/rotary_env_cfg.py").read_text(encoding="utf-8"))
    rewards = next(node for node in config.body if isinstance(node, ast.ClassDef) and node.name == "RewardsCfg")
    params = {}
    for node in rewards.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in (
            "track_linear_velocity",
            "track_com_linear_velocity",
        ):
            params[node.targets[0].id] = ast.literal_eval(
                next(kw.value for kw in node.value.keywords if kw.arg == "params")
            )
    source = SCRIPT.parent.parent / "mdp/rewards.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    schedule = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_linear_tracking_sigma"
    )
    module = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], schedule], type_ignores=[])
    namespace = {"math": math}
    exec(compile(module, str(source), "exec"), namespace)
    assert len(params) == 2
    for term, original in params.items():
        assert original["sigma"] == 0.1 and original["final_sigma"] == 2.0
        assert original["precision_fraction"] == 0.0 and original["precision_sigma"] == 2.0
        settings = {key: original[key] for key in ("sigma", "final_sigma", "warmup_steps", "ramp_steps", "step_offset")}
        for override in EXPECTED_OVERRIDES:
            key, value = override.split("=", 1)
            if key.split(".")[2] == term:
                settings[key.split(".")[-1]] = float(value)
        for step in (0, 24000, 72000, 120000, 240000):
            for offset in (0, 240000):
                settings["step_offset"] = offset
                assert namespace["_linear_tracking_sigma"](SimpleNamespace(common_step_counter=step), **settings) == 0.1


def test_dry_run_has_no_launch_or_file_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fixed, "ROOT", tmp_path)
    monkeypatch.setattr(fixed.sys, "argv", [str(SCRIPT), "--dry-run"])
    monkeypatch.setattr(fixed.launcher, "run_plan", lambda *args: pytest.fail("Dry run launched jobs."))
    assert fixed.main() == 0
    output = capsys.readouterr().out
    assert output.count("--num_envs 8092") == output.count("--max_iterations 10000") == 4
    assert output.count("[GPU 0]") == output.count("[GPU 1]") == 2
    assert output.count("env.commands.base_velocity.ranges.ang_vel_z=[-0.3,0.3]") == 4
    for override in EXPECTED_OVERRIDES:
        assert output.count(override) == 4
    assert not list(tmp_path.iterdir())


def test_dry_run_from_another_working_directory(tmp_path):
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
            "0",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("--num_envs 16") == result.stdout.count("--max_iterations 2") == 4
    assert result.stdout.count("--seed 7") == 4
    assert result.stdout.count("env.commands.base_velocity.ranges.ang_vel_z=[-0.0,0.0]") == 4
    for override in EXPECTED_OVERRIDES:
        assert result.stdout.count(override) == 4
    assert "AppLauncher" not in result.stdout and "AppLauncher" not in result.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "option,value",
    [
        ("--num_envs", "0"),
        ("--max_iterations", "-1"),
        ("--yaw-rate", "-0.1"),
        ("--yaw-rate", "nan"),
        ("--yaw-rate", "inf"),
    ],
)
def test_invalid_sizes_and_yaw_ranges_are_rejected(option, value, monkeypatch):
    monkeypatch.setattr(fixed.sys, "argv", [str(SCRIPT), option, value, "--dry-run"])
    with pytest.raises(SystemExit) as error:
        fixed.main()
    assert error.value.code == 2


@pytest.mark.parametrize("key,value", [("CUDA_VISIBLE_DEVICES", "1,0"), ("WORLD_SIZE", "2")])
def test_hidden_gpus_and_distributed_launches_are_rejected(tmp_path, monkeypatch, key, value):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(fixed, "ROOT", tmp_path)
    monkeypatch.setattr(fixed.sys, "argv", [str(SCRIPT)])
    monkeypatch.setattr(fixed.launcher, "run_plan", lambda *args: pytest.fail("Invalid environment launched jobs."))
    with pytest.raises(SystemExit) as error:
        fixed.main()
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_main_reuses_queue_cleanup_and_propagates_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(fixed, "ROOT", tmp_path)
    monkeypatch.setattr(fixed.sys, "argv", [str(SCRIPT)])
    run = Mock(return_value=1)
    register_signal = Mock()
    monkeypatch.setattr(fixed.launcher, "run_plan", run)
    monkeypatch.setattr(fixed.signal, "signal", register_signal)
    assert fixed.main() == 1
    jobs, batch = run.call_args.args
    assert len(jobs) == 4
    assert batch.parent == tmp_path / "logs/schaeffler_experiments" and batch.name.startswith("rewards_fixed_sigma0p1_")
    register_signal.assert_called_once_with(signal.SIGTERM, fixed.launcher.interrupt)
    assert not list(tmp_path.iterdir())
