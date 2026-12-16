# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Compare body and COM tracking rewards for mixed-reset PPO and AMP on two GPUs."""

import argparse
import importlib.util
import math
import os
import shlex
import signal
import sys
from datetime import datetime
from pathlib import Path

# Load the sibling launcher without importing task registration or Isaac Sim.
LAUNCHER = Path(__file__).resolve().with_name("run_experiments.py")
spec = importlib.util.spec_from_file_location("schaeffler_reward_comparison_launcher", LAUNCHER)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

ROOT = launcher.REPO_ROOT
REWARD_SETTINGS = {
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


def build_plan(args: argparse.Namespace, batch_dir: Path) -> list[dict]:
    """Use matched yaw commands and original rotary mixed resets in each reward pair."""
    jobs = []
    mixed_names = {f"flat_{algorithm}_mixed_seed{args.seed}" for algorithm in ("ppo", "amp")}
    for base_job in launcher.build_plan(args, batch_dir):
        if base_job["name"] not in mixed_names:
            continue
        for setting, weights in REWARD_SETTINGS.items():
            name = f"{base_job['name']}_rewards_{setting}"
            command = base_job["command"].copy()
            command[command.index("--run_name") + 1] = f"{name}_{batch_dir.name}"
            command.extend(
                (
                    "env.commands.base_velocity.heading_command=false",
                    f"env.commands.base_velocity.ranges.ang_vel_z=[{-args.yaw_rate},{args.yaw_rate}]",
                )
            )
            command.extend(f"env.rewards.{term}.weight={weight}" for term, weight in weights.items())
            jobs.append(
                {
                    **base_job,
                    "name": name,
                    "reward_setting": setting,
                    "command": command,
                    "console_log": str(batch_dir / f"{name}.log"),
                }
            )
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=8092)
    parser.add_argument("--max_iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--yaw-rate",
        type=float,
        default=0.3,
        help="Sample yaw commands uniformly in +/- this rad/s range in all runs; 0 selects straight-only commands.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print four commands without launching or writing files."
    )
    args = parser.parse_args()
    if args.num_envs <= 0 or args.max_iterations <= 0:
        parser.error("--num_envs and --max_iterations must be positive.")
    if not math.isfinite(args.yaw_rate) or args.yaw_rate < 0.0:
        parser.error("--yaw-rate must be finite and nonnegative.")
    batch_dir = ROOT / "logs/schaeffler_experiments" / datetime.now().strftime("rewards_%Y-%m-%d_%H-%M-%S_%f")
    jobs = build_plan(args, batch_dir)
    if args.dry_run:
        for job in jobs:
            print(f"[GPU {job['gpu']}] {job['name']}\n{shlex.join(job['command'])}\n")
        return 0
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1"):
        parser.error("Unset CUDA_VISIBLE_DEVICES (or use 0,1) so GPU indices are not hidden or remapped.")
    if os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("Run this launcher directly, not through torchrun/distributed training.")
    signal.signal(signal.SIGTERM, launcher.interrupt)
    print("Reward comparison: GPU 0 PPO, GPU 1 AMP; body then COM rewards on each GPU.", flush=True)
    print(
        f"Matched yaw commands: +/-{args.yaw_rate} rad/s. Other non-reward settings use the current task config.",
        flush=True,
    )
    if args.yaw_rate > 0.0:
        print(
            "Moving turns use COM linear/yaw tracking; the straight-only direction term is normally inactive.",
            flush=True,
        )
    print(f"Batch: {batch_dir}", flush=True)
    return launcher.run_plan(jobs, batch_dir)


if __name__ == "__main__":
    sys.exit(main())
