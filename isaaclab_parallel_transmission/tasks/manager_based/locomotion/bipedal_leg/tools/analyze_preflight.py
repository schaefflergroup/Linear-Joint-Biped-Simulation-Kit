# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Validate local preflight outputs without starting Isaac Sim."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def tensors_finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(tensors_finite(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(tensors_finite(item) for item in value)
    return True


def largest_absolute(stat):
    return max(abs(value) for key in ("min", "max") for value in stat[key])


def saved_overrides_match(env, command):
    """Check the explicit reward/command overrides against the saved BaseLoader YAML."""
    for argument in command:
        if not argument.startswith(("env.rewards.", "env.commands.")):
            continue
        key, value = argument.split("=", 1)
        actual = env
        for part in key.split(".")[1:]:
            if not isinstance(actual, dict) or part not in actual:
                return False
            actual = actual[part]
        expected = yaml.safe_load(value)
        if isinstance(expected, bool):
            matches = actual == str(expected).lower()
        elif isinstance(expected, (int, float)):
            matches = float(actual) == expected
        elif isinstance(expected, list):
            matches = [float(item) for item in actual] == expected
        else:
            matches = actual == expected
        if not matches:
            return False
    return True


def analyze_job(job):
    audit_path = Path(job["audit_report"])
    result = {
        "name": job["name"],
        "checks": {"completed": job["status"] == "completed", "audit_exists": audit_path.is_file()},
    }
    if not audit_path.is_file():
        return result
    audit = json.loads(audit_path.read_text())
    if audit["status"] != "passed":
        result["checks"]["audit_passed"] = False
        result["error"] = audit.get("error")
        return result
    log_dir = Path(audit["log_dir"])
    env = yaml.load((log_dir / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    agent = yaml.safe_load((log_dir / "params/agent.yaml").read_text())
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0}).Reload()
    scalars = {tag: events.Scalars(tag) for tag in events.Tags()["scalars"]}
    checkpoints = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    hip = audit["direct_hip_properties"]
    reset = env["events"]["reset_reference"]
    ordinary = "_ordinary_" in job["name"]
    amp = "_amp_" in job["name"]
    delayed = "_delayed_friction_" in job["name"]
    drives = {name: cfg for name, cfg in env["scene"]["robot"]["actuators"].items() if name != "display_joints"}
    profile_matches = all(
        ("Delayed" in cfg["class_type"]) == delayed and "Fast" not in cfg["class_type"] for cfg in drives.values()
    )
    if delayed:
        profile_matches = profile_matches and all(
            int(cfg["min_delay"]) == 4
            and int(cfg["max_delay"]) == 16
            and float(cfg["friction_model"]["coulomb_effort"]) == (6.0 if name == "hip_roll_yaw" else 10.0)
            and float(cfg["friction_model"]["viscous_coefficient"]) == 0.1
            for name, cfg in drives.items()
        )
    result["checks"].update(
        audit_passed=audit["status"] == "passed",
        full_rollouts=audit["steps"] == 480 and len(audit["losses"]) == 20,
        effective_joint_selection=audit["joint_selection_valid"] and audit["action_dimension"] == 12,
        actuator_profile=profile_matches,
        output_velocity_caps=audit["output_velocity_limit_rad_s"] == [20.0] * 12,
        hip_gains=hip["stiffness_nm_per_rad"] == [200.0] * 4 and hip["damping_nm_s_per_rad"] == [20.0] * 4,
        ankle_gains=all(
            [float(value) for value in drives[f"{side}_ankle"]["output_joint_stiffness"]] == [20.0, 20.0]
            and [float(value) for value in drives[f"{side}_ankle"]["output_joint_damping"]] == [1.0, 1.0]
            for side in ("right", "left")
        ),
        saved_overrides_match=saved_overrides_match(env, job.get("command", [])),
        spin_penalty=float(env["rewards"]["feet_slide"]["params"]["spin_radius"]) == 0.1,
        reset_condition=(reset == "null") if ordinary else float(reset["params"]["reference_probability"]) == 0.5,
        rollout_settings=agent["num_steps_per_env"] == 24 and agent["algorithm"]["entropy_coef"] == 0.008,
        actor_has_no_base_velocity="base_lin_vel" not in env["observations"]["policy"],
        tensorboard_finite=bool(scalars)
        and all(math.isfinite(item.value) for series in scalars.values() for item in series),
        tensorboard_completed=len(scalars.get("Loss/value", [])) == 20 and scalars["Loss/value"][-1].step == 19,
        amp_logging=(not amp)
        or all(
            any(tag.endswith(key) for tag in scalars)
            for key in ("AMP/style_reward", "AMP/task_reward", "AMP/total_reward")
        ),
        checkpoints_exist=bool(checkpoints),
    )
    if checkpoints:
        checkpoint = torch.load(checkpoints[-1], map_location="cpu", weights_only=False)
        result["checks"]["checkpoint_finite"] = tensors_finite(checkpoint)
        result["checkpoint"] = str(checkpoints[-1])
        del checkpoint
    if amp and result["checks"]["amp_logging"]:
        amp_values = {
            key: next(values for tag, values in scalars.items() if tag.endswith("AMP/" + key))
            for key in ("style_reward", "task_reward", "total_reward")
        }
        logged_task_mean = statistics.mean(item.value for item in amp_values["task_reward"])
        result["amp_task_mean_error"] = abs(logged_task_mean - audit["statistics"]["task_reward"]["mean"][0])
        result["amp_reward_sum_error"] = max(
            abs(style.value + task.value - total.value)
            for style, task, total in zip(
                amp_values["style_reward"], amp_values["task_reward"], amp_values["total_reward"]
            )
        )
        result["checks"]["amp_averages"] = (
            result["amp_task_mean_error"] < 1.0e-6 and result["amp_reward_sum_error"] < 1.0e-6
        )
    stats = audit["statistics"]
    display_error = {"m": 0.0, "rad": 0.0}
    for name, units in audit["display_units"].items():
        errors = stats["display_error/" + name]
        for unit, low, high in zip(units, errors["min"], errors["max"]):
            display_error[unit] = max(display_error[unit], abs(low), abs(high))
    result.update(
        log_dir=str(log_dir),
        scalar_count=len(scalars),
        solver={
            "tgs": env["sim"]["physx"]["solver_type"],
            "external_forces_every_iteration": env["sim"]["physx"]["enable_external_forces_every_iteration"],
            "articulation": env["scene"]["robot"]["spawn"]["articulation_props"],
        },
        display_invalid_samples=sum(audit["display_invalid_samples"].values()),
        max_display_error=display_error,
        max_output_speed_rad_s=largest_absolute(stats["output_velocity_rad_s"]),
        max_hard_limit_excess_rad=max(stats["hard_limit_excess_rad"]["max"]),
        mean_completed_episode_seconds=(
            statistics.mean(audit["completed_episode_seconds"]) if audit["completed_episode_seconds"] else None
        ),
        mean_forward_speed_m_s=stats["root_velocity_body"]["mean"][0],
        terminations=audit["terminations"],
        torch_peak_reserved_mib=audit["torch_peak_reserved_mib"],
        mean_feet_slide_rate=stats["reward_rate"]["mean"][audit["reward_names"].index("feet_slide")],
    )
    return result


def analyze_batch(batch_dir):
    jobs = json.loads((batch_dir / "summary.json").read_text())
    results = [analyze_job(job) for job in jobs]
    experiment_sets = {job.get("experiment_set", "six") for job in jobs}
    experiment_set = next(iter(experiment_sets)) if len(experiment_sets) == 1 else None
    expected_count = {"six": 6, "rewards": 4, "fixed-sigma": 4}.get(experiment_set)
    complete = len(jobs) == expected_count and len({job["name"] for job in jobs}) == len(jobs)
    passed = complete and all(all(item["checks"].values()) for item in results)
    return {
        "passed": passed,
        "experiment_set": experiment_set,
        "complete_experiment_set": complete,
        "scale": "32 environments, 20 iterations, 24-step rollouts; sequential GPU 0",
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True, help="Preflight batch containing summary.json.")
    args = parser.parse_args()
    batch_dir = args.batch_dir.resolve()
    report = analyze_batch(batch_dir)
    (batch_dir / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
