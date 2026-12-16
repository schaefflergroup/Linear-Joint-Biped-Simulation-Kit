# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Check Schaeffler reset clearance against the real USD, with a reusable JSON report.

Run in the Isaac Lab environment, for example::

    python test/tasks/check_schaeffler_bipedal_leg_reset.py --headless --device cpu

Use --task to select a full/fast, flat/rough, rotary/linear, PPO/AMP profile.
This checks reset safety, not learned-policy performance. No USD is modified.
"""

import argparse
import json
from pathlib import Path

import tensordict  # noqa: F401 -- initialize the Torch runtime before Kit on Windows
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--resets", type=int, default=64)
parser.add_argument(
    "--reference_probability", type=float, default=None, help="Override the training reference-reset mix."
)
parser.add_argument("--report", type=Path, default=Path("logs/schaeffler_reset_clearance/report.json"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 2 or args.resets < 1:
    parser.error("Use at least two environments and one reset.")
if args.reference_probability is not None and not 0.0 <= args.reference_probability <= 1.0:
    parser.error("reference_probability must be in [0, 1].")
app = AppLauncher(args).app

from isaaclab_tasks.utils import load_cfg_from_registry

from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.bipedal_leg_env import BipedalLegEnv


def main():
    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = 42
    if args.reference_probability is not None:
        if cfg.events.reset_reference is None:
            raise ValueError("This configuration disables reference resets; use a training task for this override.")
        cfg.events.reset_reference.params["reference_probability"] = args.reference_probability
    if cfg.scene.terrain.terrain_type == "generator":
        cfg.scene.terrain.terrain_generator.num_rows = 2
        cfg.scene.terrain.terrain_generator.num_cols = 5
    env = BipedalLegEnv(cfg)
    robot = env.scene["robot"]
    term_cfg = env.event_manager.get_term_cfg("reset_foot_clearance")
    guard = term_cfg.func
    report = {"task": args.task, "device": args.device, "num_envs": args.num_envs, "status": "running", "resets": []}
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            ids = torch.arange(env.num_envs, device=env.device)
            report["initial_clearance_m"] = guard._clearance(ids).tolist()
            report["initial_reset"] = {
                key: value for key, value in env.extras["log"].items() if key.startswith("Reset/")
            }
            # Reproduce the old height in one instance; the reset guard must correct it.
            reference = (
                env.event_manager.get_term_cfg("reset_reference") if cfg.events.reset_reference is not None else None
            )
            if reference is not None:
                probability = reference.params["reference_probability"]
                reference.params["reference_probability"] = 0.0
            original_height = robot.data.default_root_state[0, 2].clone()
            robot.data.default_root_state[0, 2] = 1.10
            env._reset_idx(ids[:1])
            report["old_height_reset"] = dict(env.extras["log"])
            report["old_height_reset"] = {
                key: value for key, value in report["old_height_reset"].items() if key.startswith("Reset/")
            }
            robot.data.default_root_state[0, 2] = original_height
            if reference is not None:
                reference.params["reference_probability"] = probability

            for index in range(args.resets):
                selected, others = ids[index % 2 :: 2], ids[1 - index % 2 :: 2]
                other_roots = robot.data.root_link_pose_w[others].clone()
                other_joints = robot.data.joint_pos[others].clone()
                tick = env._sim_step_counter
                env._reset_idx(selected)
                reset_metrics = {key: value for key, value in env.extras["log"].items() if key.startswith("Reset/")}
                # Force a small negative clearance to exercise correction even at the safer nominal height.
                root_pose = robot.data.root_link_pose_w[selected].clone()
                root_pose[:, 2] -= guard._clearance(selected) + 0.008
                robot.write_root_pose_to_sim(root_pose, env_ids=selected)
                positions, velocities = robot.data.joint_pos.clone(), robot.data.joint_vel.clone()
                root_velocities = robot.root_physx_view.get_root_velocities().clone()
                guard(env, selected, **term_cfg.params)
                torch.testing.assert_close(robot.data.joint_pos, positions)
                torch.testing.assert_close(robot.data.joint_vel, velocities)
                torch.testing.assert_close(robot.root_physx_view.get_root_velocities(), root_velocities)
                torch.testing.assert_close(robot.data.root_link_pose_w[others], other_roots)
                torch.testing.assert_close(robot.data.joint_pos[others], other_joints)
                assert env._sim_step_counter == tick, "Reset must not advance physics."
                assert guard._display_valid(selected).all()
                assert guard._metrics["Reset/nominal_pose_fallback_fraction"] == 0.0
                report["resets"].append({**reset_metrics, "forced_clearance_correction": dict(guard._metrics)})

            # A grossly misplaced root must use the bounded nominal-pose retry.
            pose = robot.data.root_link_pose_w[ids[:1]].clone()
            pose[:, 2] -= 0.3
            robot.write_root_pose_to_sim(pose, env_ids=ids[:1])
            guard(env, ids[:1], **term_cfg.params)
            assert guard._metrics["Reset/nominal_pose_fallback_fraction"] == 1.0
            report["fallback"] = dict(guard._metrics)

            env.reset(seed=43)
            # Exercise the automatic-reset path, which does not call SimulationContext.forward().
            env.episode_length_buf[0] = env.max_episode_length
            zeros = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
            obs, reward, terminated, truncated, _ = env.step(zeros)
            assert terminated[0] or truncated[0]
            assert guard._clearance(ids[:1]).min() >= term_cfg.params["min_clearance"] - 1.0e-5
            assert all(torch.isfinite(value).all() for value in obs.values()) and torch.isfinite(reward).all()
            report["automatic_reset_clearance_m"] = guard._clearance(ids[:1]).item()

            env.reset(seed=44)
            peak_upward_speed = 0.0
            for _ in range(30):  # 0.3 seconds: diagnostic settling, not a policy-performance assertion.
                obs, reward, _, _, _ = env.step(zeros)
                assert all(torch.isfinite(value).all() for value in obs.values()) and torch.isfinite(reward).all()
                upward_speed = robot.root_physx_view.get_root_velocities()[:, 2].max().item()
                peak_upward_speed = max(peak_upward_speed, upward_speed)
            report["settling_peak_upward_speed_m_s"] = peak_upward_speed
            report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"SCHAEFFLER_RESET_REPORT {args.report.resolve()} status={report['status']}", flush=True)
        env.close()


try:
    main()
finally:
    app.close()
