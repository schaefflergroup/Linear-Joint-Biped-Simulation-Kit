# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Replay reference motion using the selected task's registered replay implementation."""

import argparse
import math
import sys
from pathlib import Path


def main():
    if sys.platform == "win32":
        # Select the environment's C++ runtime before Isaac Sim loads its older DLLs.
        import tensordict  # noqa: F401

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Task with a replay_entry_point in its Gym registration.")
    parser.add_argument(
        "--motion-file", type=Path, help="Motion override; its format and default are defined by the task."
    )
    parser.add_argument("--clip-index", type=int, default=0, help="Zero-based clip in the motion source.")
    parser.add_argument("--full-clip", action="store_true", help="Ignore the task's selected frame window.")
    parser.add_argument("--loops", type=int, default=0, help="Replay count; 0 repeats until the viewer is closed.")
    parser.add_argument("--speed", type=float, default=1.0, help="Viewer speed multiplier; headless runs are unpaced.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.loops < 0 or not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--loops must be nonnegative and --speed must be positive and finite.")
    app = AppLauncher(args).app

    import gymnasium as gym

    from isaaclab.utils.string import string_to_callable

    import isaaclab_tasks  # noqa: F401

    import isaaclab_parallel_transmission.tasks  # noqa: F401

    # PLACEHOLDER: Extension template (do not remove this comment)

    entry_point = gym.spec(args.task.split(":")[-1]).kwargs.get("replay_entry_point")
    if entry_point is None:
        raise ValueError(f"Task '{args.task}' does not register a replay_entry_point.")
    replay = string_to_callable(entry_point) if isinstance(entry_point, str) else entry_point
    replay(app, args)
    app.close()


if __name__ == "__main__":
    main()
