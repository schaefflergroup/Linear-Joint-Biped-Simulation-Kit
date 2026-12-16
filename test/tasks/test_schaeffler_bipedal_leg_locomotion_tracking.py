# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in, report-only sine tracking for the full/fast Schaeffler locomotion tasks.

Set ISAACLAB_TEST_SCHAEFFLER_LOCOMOTION_TRACKING=1 and run this file separately.
Tracking errors are informational; only execution/report-generation failures fail.
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_LOCOMOTION_TRACKING") != "1",
    reason="Opt-in diagnostic requiring Isaac Sim and the floating-base Schaeffler USD.",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def tracking_report_dir():
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%fZ")
    directory = _REPO_ROOT / "logs" / "schaeffler_locomotion_tracking" / stamp
    directory.mkdir(parents=True, exist_ok=False)
    yield directory
    summary = []
    for path in sorted(directory.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        trial = report["results"][0]
        profile, dynamics = path.stem.split("_", 1)
        summary.append(
            {
                "profile": profile,
                "dynamics": dynamics,
                "max_peak_error_rad": max(trial["peak_error_rad"]),
                "max_rms_error_rad": max(trial["rms_error_rad"]),
                "max_abs_phase_lag_deg": max(abs(value) for value in trial["phase_lag_deg"]),
                "below_one_rad": trial["below_one_rad"],
                "report": path.name,
            }
        )
    baseline = {row["profile"]: row["max_peak_error_rad"] for row in summary if row["dynamics"] == "baseline"}
    for row in summary:
        if row["profile"] in baseline:
            row["peak_error_change_from_baseline_rad"] = row["max_peak_error_rad"] - baseline[row["profile"]]
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Locomotion tracking comparison: {directory / 'summary.json'}")


@pytest.mark.parametrize("profile", ("full", "fast"))
@pytest.mark.parametrize("dynamics", ("baseline", "delay", "friction", "combined"))
def test_locomotion_sine_tracking_report(profile, dynamics, tracking_report_dir):
    report = tracking_report_dir / f"{profile}_{dynamics}.json"
    log = tracking_report_dir / f"{profile}_{dynamics}.log"
    command = [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).with_name("check_schaeffler_bipedal_leg_linear_tracking.py")),
        "--headless",
        "--device",
        "cpu",
        "--report",
        str(report),
    ]
    if profile == "fast":
        command.append("--fast")
    if dynamics in ("delay", "combined"):
        command.extend(("--delay-steps", "4", "4"))  # 4 ms at the task's 1 ms physics step.
    if dynamics in ("friction", "combined"):
        # Illustrative coefficients, not identified hardware friction.
        command.extend(("--linear-friction", "20", "20", "0.01"))
        command.extend(("--rotary-friction", "0.1", "0.01", "0.01"))
    # Isolate each Kit lifetime, and keep this one-robot diagnostic CPU-friendly.
    process_env = os.environ.copy()
    process_env.setdefault("OMP_NUM_THREADS", "1")
    process_env.setdefault("MKL_NUM_THREADS", "1")
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=_REPO_ROOT, env=process_env, stdout=stream, stderr=subprocess.STDOUT)
    assert result.returncode == 0, f"Simulator failed; see {log}"
    # Kit can exit with code zero after a Python error. A fresh report confirms completion.
    assert report.is_file(), f"No completed tracking report; see {log}"
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["actuator_classes"]["display_joints"] == "ImplicitActuator"
    if dynamics != "baseline":
        expected_lag = 4 if dynamics in ("delay", "combined") else 0
        assert all(delays == [expected_lag] for delays in data["results"][0]["sampled_command_delay_steps"].values())
        assert len(data["dynamics_overrides"]) == 7  # Six transmissions and the direct hip group.
    # In particular, do not assert the report's below_one_rad diagnostic.
    print(f"{profile}/{dynamics} locomotion tracking report: {report}")
