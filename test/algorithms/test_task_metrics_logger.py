# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Real RSL-RL logger checks for separately aggregated task diagnostics."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from rsl_rl.utils.logger import Logger

from isaaclab_parallel_transmission.algorithms.rsl_rl.task_metrics import TaskMetricsLogger


def make_logger():
    logger = Logger(None, {"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 2}, {}, 2, False, 1, 0, "cpu")
    logger.writer = Mock()
    logger.logger_type = "tensorboard"
    return logger


def test_metrics_are_written_even_if_absent_from_the_first_step_log():
    logger = make_logger()
    collector = SimpleNamespace(pop_metrics=Mock(return_value={"Tracking/error": 3.0}))
    wrapped = TaskMetricsLogger(logger, collector)
    wrapped.process_env_step(torch.ones(2), torch.zeros(2), {"log": {"AMP/style_reward": 1.0}})
    wrapped.process_env_step(torch.ones(2), torch.ones(2), {"log": {"AMP/style_reward": 3.0}})
    with patch("builtins.print"):
        wrapped.log(
            it=4,
            start_it=0,
            total_it=5,
            collect_time=0.1,
            learn_time=0.1,
            loss_dict={},
            learning_rate=0.001,
            action_std=torch.ones(1),
            rnd_weight=None,
        )
    values = {call.args[0]: call.args[1] for call in logger.writer.add_scalar.call_args_list}
    assert values["AMP/style_reward"] == 2.0
    assert values["Tracking/error"] == 3.0
    collector.pop_metrics.assert_called_once_with()
    assert wrapped.git_status_repos is logger.git_status_repos
    assert wrapped.save_model == logger.save_model
    assert logger.ep_extras == []


@pytest.mark.parametrize("disabled", ["no_writer", "other_rank"])
def test_disabled_logging_still_drains_metrics_without_writing(disabled):
    logger = Mock(writer=None if disabled == "no_writer" else Mock(), disable_logs=disabled == "other_rank")
    metrics = SimpleNamespace(pop_metrics=Mock(return_value={"Tracking/value": 1.0}))
    wrapped = TaskMetricsLogger(logger, metrics)
    wrapped.log(1)
    metrics.pop_metrics.assert_called_once_with()
    logger.log.assert_called_once_with(1)
    if logger.writer is not None:
        logger.writer.add_scalar.assert_not_called()


@pytest.mark.parametrize(
    "it, start_it, total_it, elapsed, expected_eta",
    [
        (0, 0, 3, 3600.0, "2:00:00"),
        (100, 100, 103, 26 * 3600 + 61.0, "2 days, 4:02:02"),
        (104, 100, 115, 37 * 3600 + 7.0, "3 days, 2:00:14"),
        (9999, 9000, 10000, 49 * 3600 + 2.0, "0:00:00"),
    ],
)
def test_elapsed_and_eta_keep_days_and_resumed_iteration_counts(capsys, it, start_it, total_it, elapsed, expected_eta):
    logger = make_logger()
    logger.tot_time = elapsed - 0.5
    metrics = SimpleNamespace(pop_metrics=Mock(return_value={}))
    wrapped = TaskMetricsLogger(logger, metrics)
    wrapped.log(
        it,
        start_it,
        total_it,
        collect_time=0.4,
        learn_time=0.1,
        loss_dict={},
        learning_rate=0.001,
        action_std=torch.ones(1),
        rnd_weight=None,
    )
    output = capsys.readouterr().out
    assert f"Time elapsed: {timedelta(seconds=int(elapsed))}" in output
    assert f"ETA: {expected_eta}" in output
    assert output.count("Time elapsed:") == output.count("ETA:") == 1
    values = {call.args[0]: call.args[1] for call in logger.writer.add_scalar.call_args_list}
    assert values["Perf/elapsed_time_s"] == elapsed
    assert values["Perf/eta_s"] == pytest.approx(elapsed / (it + 1 - start_it) * (total_it - it - 1))
