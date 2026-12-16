# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Queue six flat, full-physics rotary experiments on two GPUs, without importing Isaac Sim."""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from isaaclab_parallel_transmission import EXTENSION_ROOT

REPO_ROOT = EXTENSION_ROOT
EXPERIMENTS = (
    ("mixed", "", "env.events.reset_reference.params.reference_probability=0.5"),
    ("ordinary", "", "env.events.reset_reference=null"),
    ("delayed_friction_mixed", "-Delayed-Friction", "env.events.reset_reference.params.reference_probability=0.5"),
)


def build_plan(args: argparse.Namespace, batch_dir: Path) -> list[dict]:
    """Use matched conditions/seeds for PPO on GPU 0 and AMP on GPU 1."""
    jobs = []
    for gpu, algorithm in ((0, "ppo"), (1, "amp")):
        kit_root = Path.home() / ".cache" / "isaaclab" / "schaeffler_experiments" / batch_dir.name / f"gpu{gpu}"
        for condition, profile, reset_override in EXPERIMENTS:
            name = f"flat_{algorithm}_{condition}_seed{args.seed}"
            task = f"Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg{profile}{'-AMP' if algorithm == 'amp' else ''}-v0"
            command = [
                sys.executable,
                "-u",
                str(REPO_ROOT / "scripts/reinforcement_learning/rsl_rl/train.py"),
                "--task",
                task,
                "--headless",
                "--device",
                f"cuda:{gpu}",
                "--num_envs",
                str(args.num_envs),
                "--max_iterations",
                str(args.max_iterations),
                "--seed",
                str(args.seed),
                "--run_name",
                f"{name}_{batch_dir.name}",
                "--logger",
                "tensorboard",
                "--kit_args",
                f"--portable --portable-root={kit_root} --/renderer/multiGpu/enabled=false",
                f"agent.device=cuda:{gpu}",
                "agent.num_steps_per_env=24",
                "agent.save_interval=500",
                # Keep the six baselines and both derived comparisons on uniform sampling.
                "env.commands.base_velocity.rel_straight_envs=0.0",
                # Keep their original single-kernel rewards when shared defaults evolve.
                "env.rewards.track_linear_velocity.params.precision_fraction=0.0",
                "env.rewards.track_com_linear_velocity.params.precision_fraction=0.0",
                "agent.algorithm.entropy_coef=0.008",
                "agent.actor.distribution_cfg.init_std=1.0",
                reset_override,
            ]
            jobs.append(
                {
                    "name": name,
                    "gpu": gpu,
                    "task": task,
                    "command": command,
                    "console_log": str(batch_dir / f"{name}.log"),
                    "status": "pending",
                }
            )
    return jobs


def write_summary(jobs: list[dict], batch_dir: Path) -> None:
    (batch_dir / "summary.json").write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")


def stop_process(process: subprocess.Popen) -> None:
    """Stop only this launcher's child/process group, with a bounded grace period."""
    if process.poll() is not None:
        return
    # The child may finish between poll() and the signal.
    with suppress(ProcessLookupError):
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        process.wait()


def run_plan(jobs: list[dict], batch_dir: Path) -> int:
    """Run at most one training process per GPU; failures do not block subsequent jobs."""
    batch_dir.mkdir(parents=True, exist_ok=False)
    queues = {gpu: deque(job for job in jobs if job["gpu"] == gpu) for gpu in (0, 1)}
    running = {}
    write_summary(jobs, batch_dir)
    try:
        while any(queues.values()) or running:
            for gpu, queue in queues.items():
                if gpu in running:
                    process, job, started = running[gpu]
                    returncode = process.poll()
                    if returncode is None:
                        continue
                    # Kit can exit with code 0 before training finishes. train.py prints this
                    # marker only after runner.learn() returns; exit code alone is insufficient.
                    with Path(job["console_log"]).open(encoding="utf-8", errors="replace") as stream:
                        completed = any(line.startswith("Training time:") for line in stream)
                    job.update(
                        status="completed" if returncode == 0 and completed else "failed",
                        returncode=returncode,
                        training_finished=completed,
                        elapsed_seconds=round(time.monotonic() - started, 1),
                    )
                    print(f"[GPU {gpu}] {job['status']}: {job['name']} (exit {returncode})", flush=True)
                    del running[gpu]
                    write_summary(jobs, batch_dir)
                if queue:
                    job = queue.popleft()
                    print(f"[GPU {gpu}] Starting {job['name']}\n  Log: {job['console_log']}", flush=True)
                    with Path(job["console_log"]).open("w", encoding="utf-8") as stream:
                        process = subprocess.Popen(
                            job["command"],
                            cwd=REPO_ROOT,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            start_new_session=(os.name == "posix"),
                        )
                    running[gpu] = (process, job, time.monotonic())
                    job.update(status="running", pid=process.pid)
                    write_summary(jobs, batch_dir)
            if running:
                time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping this launcher's active training jobs; remaining jobs will not start.", flush=True)
        return 130
    finally:
        for process, job, started in running.values():
            stop_process(process)
            job.update(
                status="interrupted",
                returncode=process.returncode,
                elapsed_seconds=round(time.monotonic() - started, 1),
            )
        write_summary(jobs, batch_dir)
        print(f"Summary: {batch_dir / 'summary.json'}", flush=True)
    return int(any(job["status"] != "completed" for job in jobs))


def interrupt(signum, frame) -> None:
    """Use the same child cleanup for SIGTERM and Ctrl+C."""
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=8092)
    parser.add_argument("--max_iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without launching jobs or writing files."
    )
    args = parser.parse_args()
    if args.num_envs <= 0 or args.max_iterations <= 0:
        parser.error("--num_envs and --max_iterations must be positive.")
    batch_dir = REPO_ROOT / "logs/schaeffler_experiments" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    jobs = build_plan(args, batch_dir)
    if args.dry_run:
        for job in jobs:
            print(f"[GPU {job['gpu']}] {job['name']}\n{shlex.join(job['command'])}\n")
        return 0
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1"):
        parser.error("Unset CUDA_VISIBLE_DEVICES (or use 0,1) so GPU indices are not hidden or remapped.")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("Run this launcher directly, not through torchrun/distributed training.")
    signal.signal(signal.SIGTERM, interrupt)
    return run_plan(jobs, batch_dir)


if __name__ == "__main__":
    sys.exit(main())
