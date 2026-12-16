# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU-only launcher tests; no Isaac Sim, assets, or training subprocesses are started."""

import argparse
import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/tools/run_experiments.py"
)
spec = importlib.util.spec_from_file_location("schaeffler_experiments", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def make_jobs(tmp_path):
    args = argparse.Namespace(num_envs=8092, max_iterations=10000, seed=42)
    batch_dir = tmp_path / "batch"
    return launcher.build_plan(args, batch_dir), batch_dir


def test_plan_has_six_registered_matched_rotary_experiments(tmp_path):
    jobs, batch_dir = make_jobs(tmp_path)
    assert Path(__file__).resolve().parents[2] == launcher.REPO_ROOT
    train_script = launcher.REPO_ROOT / "scripts/reinforcement_learning/rsl_rl/train.py"
    assert train_script.is_file()
    registration = ast.parse((SCRIPT.parent.parent / "__init__.py").read_text(encoding="utf-8"))
    registered = {
        kw.value.value
        for node in ast.walk(registration)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "id" and isinstance(kw.value, ast.Constant)
    }
    assert len(jobs) == 6 and len({job["name"] for job in jobs}) == 6
    assert not batch_dir.exists()
    for gpu in (0, 1):
        queue = [job for job in jobs if job["gpu"] == gpu]
        assert len(queue) == 3
        for index, job in enumerate(queue):
            command = job["command"]
            assert command[:3] == [sys.executable, "-u", str(train_script)]
            assert job["task"] in registered
            assert ("-AMP-" in job["task"]) == (gpu == 1)
            assert ("-Delayed-Friction-" in job["task"]) == (index == 2)
            assert "-Linear" not in job["task"] and "-Fast" not in job["task"]
            assert command[command.index("--num_envs") + 1] == "8092"
            assert command[command.index("--max_iterations") + 1] == "10000"
            assert command[command.index("--seed") + 1] == "42"
            assert command[command.index("--device") + 1] == f"cuda:{gpu}"
            assert f"agent.device=cuda:{gpu}" in command
            assert "--distributed" not in command and "--resume" not in command
            assert "agent.num_steps_per_env=24" in command
            assert "env.commands.base_velocity.rel_straight_envs=0.0" in command
            for term in ("track_linear_velocity", "track_com_linear_velocity"):
                assert f"env.rewards.{term}.params.precision_fraction=0.0" in command
            assert "agent.algorithm.entropy_coef=0.008" in command
            assert "agent.actor.distribution_cfg.init_std=1.0" in command
            assert command[-1] == (
                "env.events.reset_reference=null"
                if index == 1
                else "env.events.reset_reference.params.reference_probability=0.5"
            )
        assert str(Path.home()) in queue[0]["command"][queue[0]["command"].index("--kit_args") + 1]
    kit_args = [job["command"][job["command"].index("--kit_args") + 1] for job in jobs]
    assert kit_args[0] == kit_args[1] == kit_args[2]
    assert kit_args[3] == kit_args[4] == kit_args[5] != kit_args[0]


@pytest.mark.parametrize("failure", (None, "nonzero_exit", "missing_finish_marker"))
def test_queues_are_independent_and_continue_after_failure(tmp_path, monkeypatch, failure):
    jobs, batch_dir = make_jobs(tmp_path)
    clock = SimpleNamespace(tick=0)
    active = {}
    events = []

    class FakeProcess:
        def __init__(self, command, *, cwd, stdout, stderr, start_new_session):
            self.gpu = int(command[command.index("--device") + 1][-1])
            self.pid = len(events) + 100
            self.returncode = None
            self.name = command[command.index("--run_name") + 1]
            self.finish_at = clock.tick + (1 if self.gpu == 0 else 4)
            assert self.gpu not in active  # Never overlap two jobs on the same GPU.
            assert cwd == launcher.REPO_ROOT
            active[self.gpu] = self
            events.append(("start", self.gpu, self.name, clock.tick))
            self.failed = failure is not None and "ppo_mixed_" in self.name
            if not (self.failed and failure == "missing_finish_marker"):
                stdout.write("Training time: 1.0 seconds\n")

        def poll(self):
            if self.returncode is None and clock.tick >= self.finish_at:
                self.returncode = 2 if self.failed and failure == "nonzero_exit" else 0
                del active[self.gpu]
                events.append(("end", self.gpu, self.name, clock.tick))
            return self.returncode

    def tick(seconds):
        clock.tick += seconds

    monkeypatch.setattr(launcher.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(launcher.time, "sleep", tick)
    monkeypatch.setattr(launcher.time, "monotonic", lambda: clock.tick)
    assert launcher.run_plan(jobs, batch_dir) == int(failure is not None)
    result = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(result) == 6 and not active
    assert sum(job["status"] == "completed" for job in result) == (6 if failure is None else 5)
    starts = [event for event in events if event[0] == "start"]
    assert starts[0][1:] == (0, jobs[0]["command"][jobs[0]["command"].index("--run_name") + 1], 0)
    assert starts[1][1] == 1 and starts[1][3] == 0
    # PPO's second job starts before AMP's first ends: no cross-GPU barrier.
    assert starts[2][1] == 0 and starts[2][3] < 4


def test_interrupt_stops_both_children_and_keeps_remaining_jobs_pending(tmp_path, monkeypatch):
    jobs, batch_dir = make_jobs(tmp_path)
    processes = []
    stopped = []

    def start(*args, **kwargs):
        process = SimpleNamespace(pid=len(processes) + 100, returncode=None, poll=lambda: None)
        processes.append(process)
        return process

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(launcher.subprocess, "Popen", start)
    monkeypatch.setattr(launcher.time, "sleep", interrupt)
    monkeypatch.setattr(launcher, "stop_process", lambda process: stopped.append(process.pid))
    assert launcher.run_plan(jobs, batch_dir) == 130
    assert len(processes) == 2 and stopped == [100, 101]
    assert sum(job["status"] == "interrupted" for job in jobs) == 2
    assert sum(job["status"] == "pending" for job in jobs) == 4


def test_dry_run_has_no_process_or_file_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(launcher.sys, "argv", [str(SCRIPT), "--dry-run"])
    monkeypatch.setattr(launcher, "run_plan", lambda *args: pytest.fail("Dry run launched jobs."))
    assert launcher.main() == 0
    text = capsys.readouterr().out
    assert text.count("--num_envs 8092") == text.count("--max_iterations 10000") == 6
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("already_exited", (False, True))
def test_linux_cleanup_only_signals_owned_group_and_handles_exit_race(monkeypatch, already_exited):
    process = Mock(pid=123)
    process.poll.return_value = None
    process.wait.side_effect = [0] if already_exited else [subprocess.TimeoutExpired("trainer", 15), -9]
    killpg = Mock(side_effect=ProcessLookupError if already_exited else None)
    monkeypatch.setattr(launcher, "os", SimpleNamespace(name="posix", killpg=killpg))
    monkeypatch.setattr(launcher, "signal", SimpleNamespace(SIGTERM=15, SIGKILL=9))
    launcher.stop_process(process)
    assert killpg.call_args_list[0].args == (123, launcher.signal.SIGTERM)
    if not already_exited:
        assert killpg.call_args_list[1].args == (123, launcher.signal.SIGKILL)
    process.wait.assert_called()
    process.terminate.assert_not_called()


def test_real_cpu_subprocesses_write_both_streams_and_finish(tmp_path):
    jobs, batch_dir = make_jobs(tmp_path)
    for job in jobs:
        job["command"] = [
            sys.executable,
            "-u",
            "-c",
            "import sys; print('child stdout'); print('child stderr', file=sys.stderr); "
            "print('Training time: 0.1 seconds')",
        ]
    assert launcher.run_plan(jobs, batch_dir) == 0
    for job in jobs:
        output = Path(job["console_log"]).read_text(encoding="utf-8")
        assert "child stdout" in output and "child stderr" in output
        assert job["status"] == "completed" and job["returncode"] == 0
