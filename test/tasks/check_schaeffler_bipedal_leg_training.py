# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

r"""Observe an ordinary train.py run without changing its configuration or transitions.

Pass normal train.py arguments plus --audit-report PATH. Measurements are made
after reward computation and before automatic resets, at the control rate.
This is a short-run diagnostic, not a locomotion-performance acceptance test.

Example (run in the Isaac Lab Python environment)::

    python test/tasks/check_schaeffler_bipedal_leg_training.py \
        --audit-report logs/schaeffler_training_audit/flat_ppo.json \
        --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0 --headless \
        --device cpu --num_envs 8 --max_iterations 10 --logger tensorboard agent.device=cpu

``passed`` means the run completed with finite values and valid reward/action
selection. Falls, output speed, and display tracking error remain diagnostic
measurements, not acceptance thresholds. Fast tasks do not check display IK.
"""

import argparse
import json
import math
import runpy
import sys
import time
from pathlib import Path

import gymnasium as gym
import tensordict  # noqa: F401
import torch


class TrainingAudit:
    def __init__(self, env, path):
        from isaaclab.managers import SceneEntityCfg

        from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import (
            SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
        )
        from isaaclab_parallel_transmission.tasks.manager_based.locomotion.bipedal_leg.constants import (
            TRANSMISSION_NAMES,
        )

        self.env, self.path = env, path
        self.robot = env.scene["robot"]
        self.ids, names = self.robot.find_joints(SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES, preserve_order=True)
        self.report = {
            "status": "running",
            "log_dir": env.cfg.log_dir,
            "device": str(env.device),
            "num_envs": env.num_envs,
            "physics_dt": env.physics_dt,
            "control_dt": env.step_dt,
            "output_names": names,
            "output_velocity_limit_rad_s": self.robot.data.joint_vel_limits[0, self.ids].cpu().tolist(),
            "reward_configuration": {},
            "steps": 0,
            "losses": [],
            "completed_episode_seconds": [],
            "terminations": {},
            "display_invalid_samples": {},
            "max_reward_sum_error": 0.0,
            "joint_selection_valid": True,
        }
        self.stats = {}
        self.ages = torch.zeros(env.num_envs, device=env.device)
        self.reward_names = list(env.reward_manager.active_terms)
        hip = self.robot.actuators["hip_roll_yaw"]
        self.report["direct_hip_properties"] = {
            "joint_names": hip.joint_names,
            "stiffness_nm_per_rad": hip.stiffness[0].cpu().tolist(),
            "damping_nm_s_per_rad": hip.damping[0].cpu().tolist(),
            "velocity_limit_rad_s": hip.velocity_limit[0].cpu().tolist(),
            "effort_limit_nm": hip.effort_limit[0].cpu().tolist(),
        }
        self.displays = {}
        for name in TRANSMISSION_NAMES:
            actuator = self.robot.actuators[name]
            if getattr(actuator, "display_joint_names", None) and env.cfg.events.reset_displays is not None:
                joint_ids, _ = self.robot.find_joints(actuator.display_joint_names, preserve_order=True)
                units = []
                for target in actuator.cfg.display_joint_targets:
                    get = target.get if isinstance(target, dict) else lambda key, obj=target: getattr(obj, key)
                    units.extend(["m" if get("joint_type") == "prismatic" else "rad"] * len(get("joint_names")))
                self.displays[name] = (actuator, joint_ids)
                self.report.setdefault("display_names", {})[name] = actuator.display_joint_names
                self.report.setdefault("display_units", {})[name] = units
                self.report.setdefault("display_velocity_limits", {})[name] = (
                    self.robot.data.joint_vel_limits[0, joint_ids].cpu().tolist()
                )
                self.report["display_invalid_samples"][name] = 0
        for name in self.reward_names:
            term = env.reward_manager.get_term_cfg(name)
            selections = {}
            for key, value in term.params.items():
                if isinstance(value, SceneEntityCfg):
                    if value.name == "robot" and value.joint_names is not None:
                        selected = [self.robot.joint_names[i] for i in value.joint_ids]
                        selections[key] = selected
                        if not set(selected).issubset(names):
                            self.report["joint_selection_valid"] = False
                    if value.body_names is not None:
                        selections[key + "_bodies"] = value.body_names
            self.report["reward_configuration"][name] = {"weight": term.weight, "selections": selections}
        self.report["nonzero_reward_count"] = sum(
            item["weight"] != 0 for item in self.report["reward_configuration"].values()
        )
        self.report["action_dimension"] = env.action_manager.total_action_dim
        if self.report["action_dimension"] != 12 or not self.report["joint_selection_valid"]:
            raise AssertionError("Actions/rewards do not select only the twelve effective outputs.")
        self.started = time.perf_counter()
        self.install()

    def record(self, name, values):
        values = values.detach().float().cpu()
        if values.ndim == 1:
            values = values[:, None]
        values = values.reshape(-1, values.shape[-1])
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite {name} before reset at step {self.report['steps']}.")
        if name not in self.stats:
            self.stats[name] = {
                "min": values.amin(0),
                "max": values.amax(0),
                "sum": values.sum(0),
                "abs_sum": values.abs().sum(0),
                "count": len(values),
            }
        else:
            stat = self.stats[name]
            stat["min"] = torch.minimum(stat["min"], values.amin(0))
            stat["max"] = torch.maximum(stat["max"], values.amax(0))
            stat["sum"] += values.sum(0)
            stat["abs_sum"] += values.abs().sum(0)
            stat["count"] += len(values)

    def sample_before_reset(self, rewards):
        env, robot = self.env, self.robot
        self.report["steps"] += 1
        self.ages += env.step_dt
        rates = env.reward_manager._step_reward
        self.record("reward_rate", rates)
        self.record("task_reward", rewards)
        difference = (rates.sum(-1) * env.step_dt - rewards).abs().max().item()
        self.report["max_reward_sum_error"] = max(self.report["max_reward_sum_error"], difference)
        if difference > 1.0e-5:
            raise AssertionError("Reward total differs from weighted term sum times control dt.")
        self.record("output_position_rad", robot.data.joint_pos[:, self.ids])
        self.record("output_velocity_rad_s", robot.data.joint_vel[:, self.ids])
        self.record("output_torque_nm", robot.data.applied_torque[:, self.ids])
        self.record("all_joint_position", robot.data.joint_pos)
        self.record("all_joint_velocity", robot.data.joint_vel)
        self.record("root_state", robot.data.root_link_state_w)
        self.record("body_velocity", robot.data.body_vel_w)
        self.record("actions", env.action_manager.action)
        self.record("command", env.command_manager.get_command("base_velocity"))
        self.record("root_velocity_body", robot.data.root_link_lin_vel_b)
        q = robot.data.joint_pos[:, self.ids]
        hard = robot.data.joint_pos_limits[:, self.ids]
        self.record("hard_limit_excess_rad", (hard[..., 0] - q).clamp(min=0) + (q - hard[..., 1]).clamp(min=0))
        sensor = env.scene.sensors.get("height_scanner")
        if sensor is not None:
            hits = sensor.data.ray_hits_w[..., 2]
            self.record("terrain_finite_fraction", torch.isfinite(hits).float().mean(-1))
        for name, (actuator, ids) in self.displays.items():
            _, position, velocity = actuator.get_display_joint_state()
            self.record("display_error/" + name, robot.data.joint_pos[:, ids] - position)
            self.record("display_velocity_target/" + name, velocity)
            self.report["display_invalid_samples"][name] += int((~actuator.display_joint_ik_valid).sum().item())
        done = env.termination_manager.dones
        self.report["completed_episode_seconds"].extend(self.ages[done].cpu().tolist())
        self.ages[done] = 0
        for name in env.termination_manager.active_terms:
            count = int(env.termination_manager.get_term(name).sum().item())
            self.report["terminations"][name] = self.report["terminations"].get(name, 0) + count

    def install(self):
        original_compute = self.env.reward_manager.compute
        original_step = self.env.step

        def compute(dt):
            rewards = original_compute(dt)
            self.sample_before_reset(rewards)
            return rewards

        def step(actions):
            result = original_step(actions)
            for name, observation in result[0].items():
                self.record("observation/" + name, observation)
            if "amp_terminal_observations" in result[4]:
                done = result[2] | result[3]
                terminal = result[4]["amp_terminal_observations"][done]
                if terminal.numel():
                    self.record("amp_terminal", terminal)
            return result

        self.env.reward_manager.compute = compute
        self.env.step = step

    def finish(self, error=None):
        self.report["status"] = "failed" if error else "passed"
        self.report["error"] = None if error is None else repr(error)
        self.report["elapsed_seconds"] = time.perf_counter() - self.started
        self.report["reward_names"] = self.reward_names
        self.report["statistics"] = {
            name: {
                "min": stat["min"].tolist(),
                "max": stat["max"].tolist(),
                "mean": (stat["sum"] / stat["count"]).tolist(),
                "mean_abs": (stat["abs_sum"] / stat["count"]).tolist(),
                "samples": stat["count"],
            }
            for name, stat in self.stats.items()
        }
        if str(self.env.device).startswith("cuda"):
            self.report["torch_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            self.report["torch_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[AUDIT] {self.report['status']}: {self.path}", flush=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--audit-report", type=Path, required=True)
    options, train_args = parser.parse_known_args()
    original_make = gym.make

    def make(*args, **kwargs):
        from rsl_rl.runners import OnPolicyRunner

        env = original_make(*args, **kwargs)
        audit = TrainingAudit(env.unwrapped, options.audit_report)
        audit.report["task"] = str(args[0])
        audit.report["train_arguments"] = train_args
        original_learn = OnPolicyRunner.learn

        def learn(runner, *learn_args, **learn_kwargs):
            original_update = runner.alg.update

            def update():
                losses = original_update()
                if not all(math.isfinite(float(value)) for value in losses.values()):
                    raise FloatingPointError("Nonfinite policy/discriminator loss.")
                audit.report["losses"].append({key: float(value) for key, value in losses.items()})
                return losses

            runner.alg.update = update
            try:
                result = original_learn(runner, *learn_args, **learn_kwargs)
                for name in ("actor", "critic", "discriminator"):
                    model = getattr(runner.alg, name, None)
                    if model is not None and any(not torch.isfinite(p).all() for p in model.parameters()):
                        raise FloatingPointError(f"Nonfinite trained {name} parameters.")
            except BaseException as error:
                audit.finish(error)
                raise
            else:
                audit.finish()
                return result

        OnPolicyRunner.learn = learn
        return env

    gym.make = make
    script = Path(__file__).resolve().parents[2] / "scripts/reinforcement_learning/rsl_rl/train.py"
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *train_args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
