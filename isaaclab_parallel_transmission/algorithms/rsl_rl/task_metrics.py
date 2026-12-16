# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Forward task-owned rollout statistics without changing the RSL-RL learning loop."""

import io
import re
from contextlib import redirect_stdout
from datetime import timedelta


class TaskMetricsLogger:
    """Keep the standard logger and publish separately reduced physical metrics.

    The task collector provides ``pop_metrics() -> dict[str, float]``. Reduction
    happens once per rollout, so RMSE is not a mean of per-step RMSE values and
    episodic statistics need not appear in the first step's extras dictionary.
    Like the standard RSL-RL extras, these are rank-local statistics in DDP.
    """

    def __init__(self, logger, metrics):
        self._logger = logger
        self._metrics = metrics

    def __getattr__(self, name):
        return getattr(self._logger, name)

    def log(self, it, *args, **kwargs):
        values = self._metrics.pop_metrics()
        if self._logger.writer is None or self._logger.disable_logs:
            return self._logger.log(it, *args, **kwargs)

        # RSL-RL 5.0 formats durations with strftime, which wraps after 24 hours.
        # Rewrite only its two footer fields; keep its metrics and logger state.
        output = io.StringIO()
        with redirect_stdout(output):
            result = self._logger.log(it, *args, **kwargs)
        start_it = kwargs["start_it"] if "start_it" in kwargs else args[0]
        total_it = kwargs["total_it"] if "total_it" in kwargs else args[1]
        elapsed = self._logger.tot_time
        eta = elapsed / (it + 1 - start_it) * (total_it - it - 1)
        durations = {"Time elapsed": elapsed, "ETA": eta}
        text = re.sub(
            r"(?m)^([ \t]*)(Time elapsed|ETA):[^\r\n]*",
            lambda match: f"{match[1]}{match[2]}: {timedelta(seconds=int(durations[match[2]]))}",
            output.getvalue(),
        )
        print(text, end="")
        values.update({"Perf/elapsed_time_s": elapsed, "Perf/eta_s": eta})
        for name, value in values.items():
            self._logger.writer.add_scalar(name, value, it)
        return result
