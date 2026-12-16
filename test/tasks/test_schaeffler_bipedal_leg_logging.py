# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU lifecycle tests of the task's real methods with a minimal simulator base."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

TASK = Path(__file__).resolve().parents[2] / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg"


@pytest.fixture
def env_class():
    """Exercise the task methods without loading Kit; integration tests use the real base."""

    class Parent:
        def _reset_idx(self, env_ids):
            self.extras["log"] = {"Episode_Reward/example": 2.0}

        def step(self, action):
            self.extras["log"] = {**self.extras.get("log", {}), **self.current_tracking_log}
            if self.reset_ids.numel():
                self._reset_idx(self.reset_ids)
            return {}, torch.ones(2), torch.zeros(2), torch.zeros(2), self.extras

    source = TASK / "bipedal_leg_env.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BipedalLegEnv")
    namespace = {"ManagerBasedRLEnv": Parent, "torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["BipedalLegEnv"]


@pytest.mark.parametrize("term", ["linear_tracking_sigma", "com_linear_tracking_sigma"])
@pytest.mark.parametrize("reset_ids", [[], [1], [0, 1]])
def test_tracking_coefficients_survive_resets_and_keep_snapshots(env_class, term, reset_ids):
    env = object.__new__(env_class)
    key = f"Curriculum/{term}"
    previous = {key: 0.1, "Episode_Reward/old": 7.0}
    env.extras = {"log": previous}
    env._amp_terminal_buffer = None
    env._capture_amp_terminals = False
    env.reset_ids = torch.tensor(reset_ids, dtype=torch.long)
    snapshots = []
    for sigma in (0.5, 1.0, 2.0):
        env.current_tracking_log = {key: sigma}
        snapshots.append(env.step(torch.zeros(2, 1))[-1]["log"])
    assert [snapshot[key] for snapshot in snapshots] == [0.5, 1.0, 2.0]
    assert len({id(snapshot) for snapshot in snapshots}) == 3
    assert previous == {key: 0.1, "Episode_Reward/old": 7.0}
    if reset_ids:
        assert all(snapshot["Episode_Reward/example"] == 2.0 for snapshot in snapshots)
        assert all("Episode_Reward/old" not in snapshot for snapshot in snapshots)


def test_real_rsl_logger_receives_coefficients_on_every_reset_step(env_class):
    from rsl_rl.utils.logger import Logger

    env = object.__new__(env_class)
    env.extras = {}
    env._amp_terminal_buffer = None
    env._capture_amp_terminals = False
    env.reset_ids = torch.tensor([0])
    logger = Logger(None, {"algorithm": {"rnd_cfg": None}, "num_steps_per_env": 3}, {}, 2, False, 1, 0, "cpu")
    logger.writer = Mock()
    logger.logger_type = "tensorboard"
    for sigma in (0.1, 1.0, 2.0):
        env.current_tracking_log = {
            "Curriculum/linear_tracking_sigma": sigma,
            "Curriculum/com_linear_tracking_sigma": sigma,
        }
        *_, extras = env.step(torch.zeros(2, 1))
        logger.process_env_step(torch.ones(2), torch.tensor([1, 0]), extras)
    with patch("builtins.print"):
        logger.log(0, 0, 1, 0.1, 0.1, {}, 1.0e-3, torch.ones(1), None)
    values = {call.args[0]: call.args[1] for call in logger.writer.add_scalar.call_args_list}
    for key in env.current_tracking_log:
        assert values[key] == pytest.approx(3.1 / 3)


def test_measurements_follow_reward_compute_and_reset_histories_after_parent_reset(env_class):
    env = object.__new__(env_class)
    env.extras = {}
    env._capture_amp_terminals = False
    events = []
    rewards = torch.tensor([1.0, -2.0])

    def compute(dt):
        events.append(("rewards", dt))
        return rewards

    def reset(ids):
        assert env.extras["log"] == {"Episode_Reward/example": 2.0}
        events.append(("history_reset", ids.tolist()))

    def record_episode_end(ids):
        assert env.extras == {}  # The parent has not reset the reward manager yet.
        events.append(("episode_end", ids.tolist()))

    env._reward_compute_without_metrics = compute
    env.training_metrics = SimpleNamespace(
        record_step=lambda: events.append("metrics"), record_episode_end=record_episode_end, reset=reset
    )
    assert env._compute_rewards_with_metrics(0.01) is rewards
    env._reset_idx(torch.tensor([1]))
    assert events == [("rewards", 0.01), "metrics", ("episode_end", [1]), ("history_reset", [1])]
    torch.testing.assert_close(rewards, torch.tensor([1.0, -2.0]))
