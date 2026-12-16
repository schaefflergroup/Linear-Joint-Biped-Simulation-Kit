# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Run the body/COM PPO/AMP comparison with fixed broad linear tracking kernels."""

import argparse
import importlib.util
import math
import os
import shlex
import signal
import sys
from datetime import datetime
from pathlib import Path

# Reuse the matched comparison and queue without importing task registration or Isaac Sim.
COMPARISON = Path(__file__).resolve().with_name("compare_rewards.py")
spec = importlib.util.spec_from_file_location("schaeffler_fixed_sigma_comparison", COMPARISON)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)

ROOT = comparison.ROOT
launcher = comparison.launcher
FIXED_SIGMA = 0.1


def build_plan(args: argparse.Namespace, batch_dir: Path) -> list[dict]:
    """Keep the original comparison unchanged except for linear kernels and run names."""
    jobs = []
    for base_job in comparison.build_plan(args, batch_dir):
        name = f"{base_job['name']}_fixed_sigma0p1"
        command = base_job["command"].copy()
        command[command.index("--run_name") + 1] = f"{name}_{batch_dir.name}"
        # Equal endpoints keep the existing schedule constant, including after warmup/resume.
        for term in ("track_linear_velocity", "track_com_linear_velocity"):
            command.extend(
                (
                    f"env.rewards.{term}.params.sigma={FIXED_SIGMA}",
                    f"env.rewards.{term}.params.final_sigma={FIXED_SIGMA}",
                )
            )
        jobs.append(
            {
                **base_job,
                "name": name,
                "linear_tracking_sigma": FIXED_SIGMA,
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
    batch_dir = (
        ROOT / "logs/schaeffler_experiments" / datetime.now().strftime("rewards_fixed_sigma0p1_%Y-%m-%d_%H-%M-%S_%f")
    )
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
    print("Fixed-sigma comparison: GPU 0 PPO, GPU 1 AMP; body then COM rewards on each GPU.", flush=True)
    print(
        f"Linear tracking sigma=final_sigma={FIXED_SIGMA}; no iteration-based tightening. "
        f"Matched yaw commands: +/-{args.yaw_rate} rad/s. Other settings match compare_rewards.py.",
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
