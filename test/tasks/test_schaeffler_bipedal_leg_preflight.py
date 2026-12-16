# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression checks for the local preflight helpers; never starts Isaac Sim or training."""

import argparse
import importlib.util
import json
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

TOOLS = (
    Path(__file__).resolve().parents[2]
    / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/tools"
)


def load_script(name):
    path = TOOLS / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preflight = load_script("preflight.py")
analyzer = load_script("analyze_preflight.py")


def test_plan_preserves_six_conditions_and_uses_only_gpu_zero(tmp_path):
    assert Path(__file__).resolve().parents[2] == preflight.ROOT
    assert preflight.LAUNCHER == TOOLS / "run_experiments.py"
    assert preflight.AUDITOR.is_file()
    batch = tmp_path / "fresh"
    original = preflight.launcher.build_plan(argparse.Namespace(num_envs=32, max_iterations=20, seed=42), batch)
    jobs = preflight.build_preflight_plan(batch)
    assert len(jobs) == 6 and not batch.exists()
    for old, job in zip(original, jobs):
        command = job["command"]
        assert job["name"] == old["name"] and job["task"] == old["task"]
        assert job["gpu"] == 0 and job["target_gpu"] == old["gpu"]
        assert command[2] == str(preflight.AUDITOR)
        assert command[command.index("--audit-report") + 1] == job["audit_report"]
        assert command[command.index("--device") + 1] == "cuda:0"
        assert "agent.device=cuda:0" in command and "agent.device=cuda:1" not in command
        assert command[command.index("--num_envs") + 1] == "32"
        assert command[command.index("--max_iterations") + 1] == "20"
        assert "agent.num_steps_per_env=24" in command and "--resume" not in command
        assert command[-1] == old["command"][-1]
        assert [arg for arg in command if arg.startswith("env.rewards.")] == [
            "env.rewards.track_linear_velocity.params.precision_fraction=0.0",
            "env.rewards.track_com_linear_velocity.params.precision_fraction=0.0",
        ]


@pytest.mark.parametrize(
    "experiment_set,script",
    [
        ("rewards", "compare_rewards.py"),
        ("fixed-sigma", "compare_rewards_fixed_sigma.py"),
    ],
)
@pytest.mark.parametrize("yaw_rate", [0.0, 0.3])
def test_comparison_preflight_preserves_reward_and_command_overrides(tmp_path, experiment_set, script, yaw_rate):
    batch = tmp_path / "comparison"
    args = argparse.Namespace(num_envs=32, max_iterations=20, seed=42, yaw_rate=yaw_rate)
    originals = load_script(script).build_plan(args, batch)
    jobs = preflight.build_preflight_plan(batch, experiment_set=experiment_set, yaw_rate=yaw_rate)
    assert len(jobs) == len({job["name"] for job in jobs}) == 4
    assert not batch.exists()
    for original, job in zip(originals, jobs):
        assert job["experiment_set"] == experiment_set
        assert job["reward_setting"] == original["reward_setting"]
        assert job["task"] == original["task"]
        assert job["gpu"] == 0 and job["target_gpu"] == original["gpu"]
        command = job["command"]
        assert command[2] == str(preflight.AUDITOR)
        assert command[command.index("--device") + 1] == "cuda:0"
        assert command[command.index("--num_envs") + 1] == "32"
        assert command[command.index("--max_iterations") + 1] == "20"
        expected = [
            arg.replace("agent.device=cuda:1", "agent.device=cuda:0")
            for arg in original["command"]
            if arg.startswith(("env.", "agent."))
        ]
        assert [arg for arg in command if arg.startswith(("env.", "agent."))] == expected


@pytest.mark.parametrize("experiment_set", ["rewards", "fixed-sigma"])
def test_comparison_dry_run_from_another_working_directory(tmp_path, experiment_set):
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(TOOLS / "preflight.py"),
            "--dry-run",
            "--experiment-set",
            experiment_set,
            "--yaw-rate",
            "0",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("--num_envs 32") == result.stdout.count("--max_iterations 20") == 4
    assert result.stdout.count("env.commands.base_velocity.ranges.ang_vel_z=[-0.0,0.0]") == 4
    assert "cuda:1" not in result.stdout and "AppLauncher" not in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_preflight_rejects_invalid_comparison_yaw(value, monkeypatch):
    monkeypatch.setattr(
        preflight.sys,
        "argv",
        [
            "preflight",
            "--experiment-set",
            "rewards",
            "--yaw-rate",
            value,
            "--dry-run",
        ],
    )
    with pytest.raises(SystemExit) as error:
        preflight.main()
    assert error.value.code == 2


@pytest.mark.parametrize("script", ["preflight.py", "run_experiments.py"])
def test_tools_dry_run_from_another_working_directory(tmp_path, script):
    result = subprocess.run(
        [sys.executable, "-B", str(TOOLS / script), "--dry-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("--num_envs ") == 6
    assert result.stdout.count("--max_iterations ") == 6
    assert not list(tmp_path.iterdir())


def test_dry_run_has_no_launch_or_output_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(preflight, "ROOT", tmp_path)
    monkeypatch.setattr(preflight.sys, "argv", ["preflight", "--dry-run"])
    monkeypatch.setattr(preflight.launcher, "run_plan", lambda *args: pytest.fail("Unexpected launch"))
    assert preflight.main() == 0
    assert capsys.readouterr().out.count("--max_iterations 20") == 6
    assert not list(tmp_path.iterdir())


def test_default_batches_are_fresh_and_sigterm_uses_queue_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "ROOT", tmp_path)
    monkeypatch.setattr(preflight.sys, "argv", ["preflight"])
    monkeypatch.setattr(
        preflight,
        "datetime",
        SimpleNamespace(
            now=Mock(
                side_effect=[
                    datetime(2026, 11, 3, 12, 0, 0, 1),
                    datetime(2026, 11, 3, 12, 0, 0, 2),
                ]
            )
        ),
    )
    run = Mock(return_value=0)
    register_signal = Mock()
    monkeypatch.setattr(preflight.launcher, "run_plan", run)
    monkeypatch.setattr(preflight.signal, "signal", register_signal)
    assert preflight.main() == preflight.main() == 0
    batches = [call.args[1] for call in run.call_args_list]
    assert batches[0] != batches[1] and all(not batch.exists() for batch in batches)
    register_signal.assert_called_with(signal.SIGTERM, preflight.launcher.interrupt)
    with pytest.raises(KeyboardInterrupt):
        register_signal.call_args.args[1](signal.SIGTERM, None)


def test_existing_batch_is_rejected_without_changing_it(tmp_path, monkeypatch):
    marker = tmp_path / "keep.txt"
    marker.write_text("existing result")
    monkeypatch.setattr(preflight.sys, "argv", ["preflight", "--batch-dir", str(tmp_path)])
    monkeypatch.setattr(preflight.launcher, "run_plan", lambda *args: pytest.fail("Unexpected launch"))
    with pytest.raises(SystemExit) as error:
        preflight.main()
    assert error.value.code == 2
    assert marker.read_text() == "existing result" and list(tmp_path.iterdir()) == [marker]


@pytest.fixture
def completed_run(tmp_path, monkeypatch):
    params = tmp_path / "params"
    params.mkdir()
    env = {
        "events": {"reset_reference": {"params": {"reference_probability": 0.5}}},
        "scene": {
            "robot": {
                "actuators": {
                    "hip_roll_yaw": {"class_type": "ImplicitActuator"},
                    **{
                        f"{side}_ankle": {
                            "class_type": "DualLinearPitchRollActuator",
                            "output_joint_stiffness": [20.0, 20.0],
                            "output_joint_damping": [1.0, 1.0],
                        }
                        for side in ("right", "left")
                    },
                },
                "spawn": {"articulation_props": {}},
            }
        },
        "rewards": {"feet_slide": {"params": {"spin_radius": 0.1}}},
        "observations": {"policy": {}},
        "sim": {"physx": {"solver_type": 1, "enable_external_forces_every_iteration": False}},
    }
    agent = {"num_steps_per_env": 24, "algorithm": {"entropy_coef": 0.008}}
    (params / "env.yaml").write_text(yaml.safe_dump(env))
    (params / "agent.yaml").write_text(yaml.safe_dump(agent))
    stat = {"min": [0.0], "max": [0.0], "mean": [0.0]}
    audit = {
        "status": "passed",
        "log_dir": str(tmp_path),
        "steps": 480,
        "losses": [{}] * 20,
        "joint_selection_valid": True,
        "action_dimension": 12,
        "output_velocity_limit_rad_s": [20.0] * 12,
        "direct_hip_properties": {"stiffness_nm_per_rad": [200.0] * 4, "damping_nm_s_per_rad": [20.0] * 4},
        "statistics": {
            name: stat
            for name in (
                "output_velocity_rad_s",
                "hard_limit_excess_rad",
                "root_velocity_body",
                "reward_rate",
            )
        },
        "display_units": {},
        "display_invalid_samples": {},
        "completed_episode_seconds": [],
        "terminations": {},
        "torch_peak_reserved_mib": 10.0,
        "reward_names": ["feet_slide"],
    }
    events = SimpleNamespace(
        Tags=lambda: {"scalars": ["Loss/value"]},
        Scalars=lambda tag: [SimpleNamespace(value=0.1, step=i) for i in range(20)],
    )
    monkeypatch.setattr(analyzer, "EventAccumulator", lambda *args, **kwargs: SimpleNamespace(Reload=lambda: events))
    job = {"name": "flat_ppo_mixed_seed42", "status": "completed", "audit_report": str(tmp_path / "audit.json")}
    return job, audit


@pytest.mark.parametrize("episodes, expected", [([], None), ([2.0, 4.0], 3.0)])
def test_episode_mean_allows_no_completed_episodes(completed_run, episodes, expected):
    job, audit = completed_run
    audit["completed_episode_seconds"] = episodes
    Path(job["audit_report"]).write_text(json.dumps(audit))
    result = analyzer.analyze_job(job)
    assert result["mean_completed_episode_seconds"] == expected
    assert result["checks"]["audit_passed"] and result["checks"]["full_rollouts"]
    json.dumps(result, allow_nan=False)


def test_failed_audit_does_not_require_complete_statistics(tmp_path):
    path = tmp_path / "failed.json"
    path.write_text(json.dumps({"status": "failed", "error": "test failure", "statistics": {}}))
    result = analyzer.analyze_job({"name": "failed", "status": "failed", "audit_report": str(path)})
    assert not result["checks"]["audit_passed"] and result["error"] == "test failure"


@pytest.mark.parametrize("mismatch", [None, "weight", "sigma", "yaw", "ankle"])
def test_analyzer_checks_saved_comparison_settings(completed_run, mismatch):
    job, audit = completed_run
    env_path = Path(audit["log_dir"]) / "params/env.yaml"
    env = yaml.safe_load(env_path.read_text())
    env["rewards"]["track_com_linear_velocity"] = {"weight": 2.0, "params": {"final_sigma": 0.1}}
    env["commands"] = {"base_velocity": {"heading_command": False, "ranges": {"ang_vel_z": [-0.3, 0.3]}}}
    job["command"] = [
        "env.rewards.track_com_linear_velocity.weight=2.0",
        "env.rewards.track_com_linear_velocity.params.final_sigma=0.1",
        "env.commands.base_velocity.heading_command=false",
        "env.commands.base_velocity.ranges.ang_vel_z=[-0.3,0.3]",
    ]
    if mismatch == "weight":
        env["rewards"]["track_com_linear_velocity"]["weight"] = 0.0
    elif mismatch == "sigma":
        env["rewards"]["track_com_linear_velocity"]["params"]["final_sigma"] = 2.0
    elif mismatch == "yaw":
        env["commands"]["base_velocity"]["ranges"]["ang_vel_z"] = [0.0, 0.0]
    elif mismatch == "ankle":
        env["scene"]["robot"]["actuators"]["left_ankle"]["output_joint_damping"] = [10.0, 10.0]
    env_path.write_text(yaml.safe_dump(env))
    Path(job["audit_report"]).write_text(json.dumps(audit))
    checks = analyzer.analyze_job(job)["checks"]
    assert checks["saved_overrides_match"] == (mismatch not in ("weight", "sigma", "yaw"))
    assert checks["ankle_gains"] == (mismatch != "ankle")


@pytest.mark.parametrize("experiment_set,count", [("six", 6), ("rewards", 4), ("fixed-sigma", 4)])
@pytest.mark.parametrize("invalid", [None, "missing", "duplicate", "mixed"])
def test_analyzer_requires_a_complete_single_experiment_set(tmp_path, monkeypatch, experiment_set, count, invalid):
    jobs = [{"name": f"job_{index}", "experiment_set": experiment_set} for index in range(count)]
    if invalid == "missing":
        jobs.pop()
    elif invalid == "duplicate":
        jobs[-1]["name"] = jobs[0]["name"]
    elif invalid == "mixed":
        jobs[-1]["experiment_set"] = "rewards" if experiment_set == "six" else "six"
    (tmp_path / "summary.json").write_text(json.dumps(jobs))
    monkeypatch.setattr(analyzer, "analyze_job", lambda job: {"name": job["name"], "checks": {"completed": True}})
    assert analyzer.analyze_batch(tmp_path)["passed"] == (invalid is None)


def test_analyzer_writes_only_the_selected_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze",
            "--batch-dir",
            str(tmp_path),
        ],
    )
    analyze = Mock(return_value={"passed": True, "runs": []})
    monkeypatch.setattr(analyzer, "analyze_batch", analyze)
    assert analyzer.main() == 0
    analyze.assert_called_once_with(tmp_path.resolve())
    assert json.loads((tmp_path / "validation.json").read_text())["passed"]
