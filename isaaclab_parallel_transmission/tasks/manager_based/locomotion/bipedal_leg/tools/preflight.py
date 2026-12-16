# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Local, single-GPU diagnostic of the six baselines or either reward comparison."""

import argparse
import importlib.util
import math
import shlex
import signal
import sys
from datetime import datetime
from pathlib import Path

LAUNCHER = Path(__file__).resolve().with_name("run_experiments.py")

spec = importlib.util.spec_from_file_location("schaeffler_preflight_launcher", LAUNCHER)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

ROOT = launcher.REPO_ROOT
AUDITOR = ROOT / "test/tasks/check_schaeffler_bipedal_leg_training.py"


def build_preflight_plan(batch_dir, experiment_set="six", yaw_rate=0.3):
    builder = launcher
    if experiment_set != "six":
        script = {"rewards": "compare_rewards.py", "fixed-sigma": "compare_rewards_fixed_sigma.py"}[experiment_set]
        spec = importlib.util.spec_from_file_location("schaeffler_preflight_comparison", LAUNCHER.with_name(script))
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
    jobs = builder.build_plan(argparse.Namespace(num_envs=32, max_iterations=20, seed=42, yaw_rate=yaw_rate), batch_dir)
    for job in jobs:
        job["experiment_set"] = experiment_set
        job["target_gpu"] = job["gpu"]
        job["gpu"] = 0
        job["audit_report"] = str(batch_dir / (job["name"] + "_audit.json"))
        command = job["command"]
        command[2] = str(AUDITOR)
        command[3:3] = ["--audit-report", job["audit_report"]]
        command[command.index("--device") + 1] = "cuda:0"
        command[command.index("--kit_args") + 1] = (
            f"--portable --portable-root={batch_dir / 'kit_gpu0'} --/renderer/multiGpu/enabled=false"
        )
        job["command"] = ["agent.device=cuda:0" if arg == "agent.device=cuda:1" else arg for arg in command]
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-set", choices=("six", "rewards", "fixed-sigma"), default="six")
    parser.add_argument(
        "--yaw-rate", type=float, default=0.3, help="Comparison yaw-command magnitude; 0 for straight-only."
    )
    parser.add_argument("--batch-dir", type=Path, help="New output directory; defaults to a timestamped batch.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without launching or writing files.")
    args = parser.parse_args()
    if not math.isfinite(args.yaw_rate) or args.yaw_rate < 0:
        parser.error("--yaw-rate must be finite and nonnegative.")
    batch_dir = (
        args.batch_dir
        or ROOT
        / "logs/schaeffler_experiments"
        / datetime.now().strftime(f"preflight_{args.experiment_set}_%Y%m%d_%H%M%S_%f")
    ).resolve()
    jobs = build_preflight_plan(batch_dir, experiment_set=args.experiment_set, yaw_rate=args.yaw_rate)
    if args.dry_run:
        for job in jobs:
            print(f"{job['name']}\n{shlex.join(job['command'])}\n")
        return 0
    if batch_dir.exists():
        parser.error(f"Batch directory already exists: {batch_dir}. Choose a new --batch-dir to preserve its results.")
    signal.signal(signal.SIGTERM, launcher.interrupt)
    print(
        f"Local preflight ({args.experiment_set}): 32 environments, 20 iterations, 24 rollout steps,"
        f" {len(jobs)} sequential CUDA:0 runs.",
        flush=True,
    )
    print(
        "Only scale/device/runtime paths differ; the audit observes normal train.py without altering dynamics.",
        flush=True,
    )
    print(f"Batch: {batch_dir}", flush=True)
    return launcher.run_plan(jobs, batch_dir)


if __name__ == "__main__":
    sys.exit(main())
