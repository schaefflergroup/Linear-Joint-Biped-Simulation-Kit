# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU numerical tests using the real tracking histories with a minimal manager base."""

import ast
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

TASK = Path(__file__).resolve().parents[2] / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg"
SPEC = importlib.util.spec_from_file_location("schaeffler_metrics_test.training_metrics", TASK / "training_metrics.py")
metrics_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics_module)


@pytest.fixture
def tracking_case(monkeypatch):
    """Compile the real history/kernel code, replacing only Isaac's manager/selection base."""

    class ManagerTermBase:
        def __init__(self, cfg, env):
            self.cfg, self._env = cfg, env

    source = TASK / "mdp/rewards.py"
    names = {
        "_ComMotionTracking",
        "_linear_tracking_sigma",
        "_stand_command",
        "TrackComLinearVelocity",
        "TrackComYawRate",
        "_root_com_position_w",
        "_linear_tracking_score",
    }
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    module = ModuleType("schaeffler_metrics_test.mdp.rewards")
    module.__dict__.update(
        math=math,
        torch=torch,
        ManagerTermBase=ManagerTermBase,
        SceneEntityCfg=lambda name: SimpleNamespace(name=name),
        wrap_to_pi=metrics_module.BipedalLegTrainingMetrics._wrap,
        quat_apply=lambda quaternion, vector: vector,  # Root-link quaternions in this CPU fixture are identity.
    )
    exec(
        compile(
            ast.Module(body=[ast.parse("from __future__ import annotations").body[0], *nodes], type_ignores=[]),
            str(source),
            "exec",
        ),
        module.__dict__,
    )
    monkeypatch.setitem(sys.modules, "schaeffler_metrics_test", ModuleType("schaeffler_metrics_test"))
    monkeypatch.setitem(sys.modules, "schaeffler_metrics_test.mdp", ModuleType("schaeffler_metrics_test.mdp"))
    monkeypatch.setitem(sys.modules, "schaeffler_metrics_test.mdp.rewards", module)
    params = dict(command_name="base_velocity", sigma=0.1, final_sigma=2.0, warmup_steps=2, ramp_steps=4, step_offset=0)
    cfg = SimpleNamespace(
        rewards=SimpleNamespace(
            track_linear_velocity=SimpleNamespace(params=params.copy()),
            track_com_linear_velocity=SimpleNamespace(params={**params, "window_s": 0.02}),
            track_com_yaw_rate=SimpleNamespace(
                params=dict(command_name="base_velocity", window_s=0.02, sigma=5.0, min_speed=0.2)
            ),
        )
    )
    data = SimpleNamespace(
        root_com_pos_w=torch.zeros(2, 3),
        root_lin_vel_w=torch.zeros(2, 3),
        root_ang_vel_w=torch.zeros(2, 3),
        heading_w=torch.zeros(2),
    )
    data.root_link_pos_w = data.root_com_pos_w
    data.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    data.body_com_pos_b = torch.zeros(2, 1, 3)
    env = SimpleNamespace(
        cfg=cfg,
        scene={"robot": SimpleNamespace(data=data)},
        num_envs=2,
        device="cpu",
        step_dt=0.01,
        common_step_counter=0,
        extras={},
    )
    commands = torch.tensor([[3.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    env.command_manager = SimpleNamespace(get_command=lambda name: commands)
    env.termination_manager = SimpleNamespace(
        dones=torch.zeros(2, dtype=torch.bool),
        terminated=torch.zeros(2, dtype=torch.bool),
        time_outs=torch.zeros(2, dtype=torch.bool),
    )
    env.reward_manager = SimpleNamespace(_episode_sums={"tracking": torch.zeros(2), "penalty": torch.zeros(2)})
    env.episode_length_buf = torch.tensor([1800, 1900])  # Randomized ages are not measured elapsed time.
    collector = metrics_module.BipedalLegTrainingMetrics(env)
    return env, data, commands, collector, module


def advance(case, velocity):
    env, data, _, collector, _ = case
    data.root_lin_vel_w[:, :2] = torch.as_tensor(velocity)
    data.root_com_pos_w[:, :2] += data.root_lin_vel_w[:, :2] * env.step_dt
    env.common_step_counter += 1
    collector.record_step()


def test_rollout_rmse_uses_all_samples_and_masks_without_nan():
    metrics = metrics_module._MetricAccumulator()
    values = torch.tensor([0.0, 3.0])
    with torch.inference_mode():
        metrics.add("mae", values)
        metrics.add("rmse", values, reduction="rmse")
        metrics.add("mae", torch.tensor([4.0]))
        metrics.add("rmse", torch.tensor([4.0]), reduction="rmse")
        metrics.add("selected", values, mask=torch.tensor([False, True]))
        metrics.add("missing", values, mask=torch.zeros(2, dtype=torch.bool))
        values.fill_(1000.0)
    result = metrics.pop()
    assert result == pytest.approx({"mae": 7 / 3, "rmse": math.sqrt(25 / 3), "selected": 3.0})
    assert metrics.pop() == {}


def test_raw_errors_and_fixed_scores_are_independent_of_curriculum(tracking_case):
    env, _, _, collector, _ = tracking_case
    early, late = [], []
    for step in range(8):
        advance(tracking_case, [[2.0, 0.0], [0.0, 0.0]])
        result = collector.pop_metrics()
        (early if step < 2 else late).append(result)
    expected_rmse = math.sqrt((1 + 36) / 2)
    for result in early + late:
        assert result["Tracking/body_linear_mae_mps"] == pytest.approx(3.5)
        assert result["Tracking/body_linear_rmse_mps"] == pytest.approx(expected_rmse)
        assert result["Tracking/com_linear_rmse_mps"] == pytest.approx(expected_rmse)
        assert result["Tracking/body_linear_fixed_score"] == pytest.approx(math.exp(-4) / 2)
        assert result["Tracking/high_speed_sample_fraction"] == 0.5
        assert result["Tracking/body_linear_within_tolerance_fraction"] == 0
    assert early[0]["Tracking/body_linear_low_feedback_fraction"] == 0
    assert late[-1]["Tracking/body_linear_low_feedback_fraction"] == 0.5
    assert late[-1]["Tracking/body_linear_high_speed_low_feedback_fraction"] == 1
    assert env.extras == {}  # Reading kernels/histories did not call or change reward logging.


def test_perfect_translation_keeps_scores_one_and_detects_pelvis_rotation(tracking_case):
    _, data, _, collector, _ = tracking_case
    for _ in range(6):
        advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    result = collector.pop_metrics()
    assert result["Tracking/body_linear_fixed_score"] == pytest.approx(1.0)
    assert result["Tracking/com_linear_fixed_score"] == pytest.approx(1.0)
    assert result["Drift/com_cross_track_abs_m"] == pytest.approx(0.0)
    data.heading_w[:] = 0.3
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    result = collector.pop_metrics()
    assert result["Tracking/com_linear_rmse_mps"] == pytest.approx(0.0, abs=1e-5)
    assert result["Tracking/body_linear_rmse_mps"] > 0.9
    assert result["Drift/pelvis_heading_mae_rad"] == pytest.approx(0.3)


def test_yaw_warmup_is_missing_not_perfect_and_low_motion_uses_body_feedback(tracking_case):
    env, data, commands, collector, _ = tracking_case
    for _ in range(3):
        advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    result = collector.pop_metrics()
    assert result["Tracking/com_yaw_valid_fraction"] == 0
    assert "Tracking/com_yaw_rmse_rad_s" not in result
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    result = collector.pop_metrics()
    assert result["Tracking/com_yaw_valid_fraction"] == 1
    assert result["Tracking/com_yaw_rmse_rad_s"] == pytest.approx(0.0)
    commands[:] = torch.tensor([0.0, 0.0, 0.2])
    data.root_ang_vel_w[:, 2] = 0.5
    advance(tracking_case, [[0.0, 0.0], [0.0, 0.0]])
    result = collector.pop_metrics()
    assert result["Tracking/com_yaw_body_fallback_fraction"] == 1
    assert result["Tracking/com_yaw_rmse_rad_s"] == pytest.approx(0.3)
    assert result["Tracking/com_yaw_fixed_score"] == pytest.approx(math.exp(-2.25))


def test_measurements_match_existing_com_rewards_through_turns_and_command_changes(tracking_case):
    env, data, commands, collector, rewards = tracking_case
    linear_cfg = env.cfg.rewards.track_com_linear_velocity
    yaw_cfg = env.cfg.rewards.track_com_yaw_rate
    linear = rewards.TrackComLinearVelocity(linear_cfg, env)
    yaw = rewards.TrackComYawRate(yaw_cfg, env)
    for step in range(12):
        if step == 4:
            commands[:, 2] = torch.tensor([0.3, -0.2])
        data.root_ang_vel_w[:, 2] = commands[:, 2] + 0.1
        advance(tracking_case, [[2.7, 0.2], [5.8, -0.3]])
        linear_score = linear(env, **linear_cfg.params)
        yaw_score = yaw(env, **yaw_cfg.params)
        result = collector.pop_metrics()
        assert result["Tracking/com_linear_raw_score"] == pytest.approx(linear_score.mean().item(), abs=1e-6)
        if step >= 3:
            # Existing yaw score is exp(-5 * error**2), so compare its recovered mean square error.
            expected_rmse = (-yaw_score.log().mean() / 5).sqrt().item()
            assert result["Tracking/com_yaw_rmse_rad_s"] == pytest.approx(expected_rmse, abs=2e-6)


def test_mixed_kernel_diagnostics_match_rewards_and_keep_fixed_score_independent(tracking_case):
    env, _, _, collector, rewards = tracking_case
    for term in (env.cfg.rewards.track_linear_velocity, env.cfg.rewards.track_com_linear_velocity):
        term.params.update(sigma=0.1, final_sigma=0.1, precision_sigma=2.0, precision_fraction=0.3)
    linear_cfg = env.cfg.rewards.track_com_linear_velocity
    linear = rewards.TrackComLinearVelocity(linear_cfg, env)
    for _ in range(8):
        advance(tracking_case, [[2.0, 0.0], [0.0, 0.0]])
        score = linear(env, **linear_cfg.params)
        result = collector.pop_metrics()
        assert result["Tracking/com_linear_raw_score"] == pytest.approx(score.mean().item(), abs=1e-6)
        assert result["Tracking/body_linear_raw_score"] == pytest.approx(score.mean().item(), abs=1e-6)
        assert result["Tracking/body_linear_fixed_score"] == pytest.approx(math.exp(-4) / 2)
        assert result["Tracking/body_linear_low_feedback_fraction"] == 0.0
        assert result["Tracking/com_linear_high_speed_low_feedback_fraction"] == 0.0


@pytest.mark.parametrize("precision_fraction", [-0.1, 1.1, float("nan")])
def test_kernel_rejects_invalid_mixture(tracking_case, precision_fraction):
    *_, rewards = tracking_case
    with pytest.raises(ValueError, match="precision_fraction"):
        rewards._linear_tracking_score(torch.ones(2), 0.1, precision_fraction=precision_fraction)


@pytest.mark.parametrize("precision_sigma", [0.0, -0.1, float("nan")])
def test_kernel_rejects_invalid_enabled_precision_sigma(tracking_case, precision_sigma):
    *_, rewards = tracking_case
    with pytest.raises(ValueError, match="precision_sigma"):
        rewards._linear_tracking_score(torch.ones(2), 0.1, precision_sigma, precision_fraction=0.3)


def test_broad_precision_kernel_keeps_maximum_far_feedback_and_stronger_near_gradient(tracking_case):
    *_, rewards = tracking_case
    error = torch.tensor([0.0, 0.25, 0.5, 1.0, 3.0, 6.0], requires_grad=True)
    distance = error.square()
    old = rewards._linear_tracking_score(distance, 0.1)
    torch.testing.assert_close(old, torch.exp(-0.1 * distance), rtol=0, atol=0)
    score = rewards._linear_tracking_score(distance, 0.1, precision_sigma=2.0, precision_fraction=0.3)
    assert score[0] == 1.0
    assert ((score >= 0) & (score <= 1)).all()
    assert (score[1:] < score[:-1]).all()
    assert score[-1] > 0.01  # Six m/s error still gets a broad-component signal.
    mixed_gradient = torch.autograd.grad(score.sum(), error, retain_graph=True)[0]
    broad_gradient = torch.autograd.grad(old.sum(), error)[0]
    assert mixed_gradient[1:3].abs().min() > broad_gradient[1:3].abs().max()


def test_partial_reset_does_not_mix_world_teleports_or_clear_rollout_totals(tracking_case):
    env, data, _, collector, _ = tracking_case
    advance(tracking_case, [[3.0, 1.0], [6.0, 1.0]])
    data.root_com_pos_w[0] = torch.tensor([100.0, -200.0, 0.0])
    collector.reset(torch.tensor([0]))
    advance(tracking_case, [[3.0, 1.0], [6.0, 1.0]])
    collector.record_step()  # Duplicate calls must not count another sample.
    result = collector.pop_metrics()
    assert result["Tracking/com_linear_mae_mps"] == pytest.approx(1.0, abs=5e-4)
    assert result["Drift/com_cross_track_abs_m"] == pytest.approx(0.0125, abs=1e-5)
    assert collector._com_linear._sample_count.tolist() == [1, 2]
    assert env.common_step_counter == 2


def test_com_reset_ignores_stale_cached_position_without_losing_other_histories(tracking_case):
    env, data, commands, collector, module = tracking_case
    params = env.cfg.rewards.track_com_linear_velocity.params
    reward = module.TrackComLinearVelocity(env.cfg.rewards.track_com_linear_velocity, env)
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    reward(env, **params)
    collector.pop_metrics()
    histories = (reward, collector._com_linear, collector._com_yaw)
    untouched = [term._position_history[:, 1].clone() for term in histories]
    cached_position = data.root_com_pos_w.clone()
    # The SDK writes the root-link pose immediately but can retain the old COM
    # cache until the next physics step. A reset must not seed this teleport.
    data.root_link_pos_w = cached_position.clone()
    data.root_link_pos_w[0] += torch.tensor([0.4, -0.3, 0.0])
    ids = torch.tensor([0])
    reward.reset(ids)
    collector.reset(ids)
    expected = data.root_link_pos_w[0, :2]
    torch.testing.assert_close(collector._origin[0], expected)
    for term, other_history in zip(histories, untouched):
        torch.testing.assert_close(term._position_history[:, 0], expected.expand_as(term._position_history[:, 0]))
        torch.testing.assert_close(term._position_history[:, 1], other_history)
    torch.testing.assert_close(data.root_com_pos_w, cached_position)
    # Once physics refreshes the cache, the first measured velocity and reward
    # must describe the new episode's commanded motion, with no reset jump.
    data.root_com_pos_w.copy_(data.root_link_pos_w)
    advance(tracking_case, commands[:, :2])
    torch.testing.assert_close(reward(env, **params), torch.ones(2))
    result = collector.pop_metrics()
    assert result["Tracking/com_linear_rmse_mps"] == pytest.approx(0.0, abs=1e-5)
    assert result["Drift/com_cross_track_abs_m"] == pytest.approx(0.0, abs=1e-6)


def test_standing_has_no_course_but_still_has_linear_and_body_yaw_feedback(tracking_case):
    _, _, commands, collector, _ = tracking_case
    commands.zero_()
    advance(tracking_case, [[0.0, 0.0], [0.0, 0.0]])
    result = collector.pop_metrics()
    assert result["Tracking/com_linear_fixed_score"] == 1.0
    assert result["Tracking/com_yaw_fixed_score"] == 1.0
    assert result["Drift/com_course_valid_fraction"] == 0
    assert "Drift/com_course_mae_rad" not in result
    assert "Tracking/com_linear_high_speed_low_feedback_fraction" not in result


def finish_episodes(case, ids):
    env, _, _, collector, _ = case
    env.termination_manager.dones[:] = False
    env.termination_manager.dones[ids] = True
    env.termination_manager.terminated[:] = False
    env.termination_manager.time_outs.copy_(env.termination_manager.dones)
    collector.record_episode_end(ids)
    for value in env.reward_manager._episode_sums.values():
        value[ids] = 0.0  # The real reward manager clears these during the parent reset.
    collector.reset(ids)


def test_reward_rates_use_actual_duration_and_weight_episodes_not_reset_batches(tracking_case):
    env, _, _, collector, _ = tracking_case
    totals = env.reward_manager._episode_sums
    for _ in range(2):
        totals["tracking"] += torch.tensor([2.0, 10.0]) * env.step_dt
        totals["penalty"] += torch.tensor([-3.0, -1.0]) * env.step_dt
        advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    finish_episodes(tracking_case, torch.tensor([0]))
    totals["tracking"] += torch.tensor([4.0, 10.0]) * env.step_dt
    totals["penalty"] += torch.tensor([-5.0, -1.0]) * env.step_dt
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    finish_episodes(tracking_case, torch.tensor([0, 1]))
    result = collector.pop_metrics()
    assert result["Episode_Reward_Per_Second/tracking"] == pytest.approx((2 + 4 + 10) / 3)
    assert result["Episode_Reward_Per_Second/penalty"] == pytest.approx((-3 - 5 - 1) / 3)
    assert result["Episodes/actual_duration_s"] == pytest.approx((0.02 + 0.01 + 0.03) / 3)
    assert env.episode_length_buf.tolist() == [1800, 1900]


def test_ongoing_episode_reward_and_duration_survive_rollout_boundary(tracking_case):
    env, _, _, collector, _ = tracking_case
    for _ in range(2):
        env.reward_manager._episode_sums["tracking"] += torch.tensor([2.0, 10.0]) * env.step_dt
        advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    finish_episodes(tracking_case, torch.tensor([0]))
    assert collector.pop_metrics()["Episode_Reward_Per_Second/tracking"] == pytest.approx(2.0)
    env.reward_manager._episode_sums["tracking"] += torch.tensor([4.0, 10.0]) * env.step_dt
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    finish_episodes(tracking_case, torch.tensor([1]))
    result = collector.pop_metrics()
    assert result["Episode_Reward_Per_Second/tracking"] == pytest.approx(10.0)
    assert result["Episodes/actual_duration_s"] == pytest.approx(0.03)


def test_manual_or_empty_reset_does_not_report_a_completed_episode(tracking_case):
    env, _, _, collector, _ = tracking_case
    collector.record_episode_end(torch.arange(2))  # Initial reset, before any step.
    collector.reset(torch.arange(2))
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    env.reward_manager._episode_sums["tracking"][:] = 10.0
    collector.record_episode_end(torch.tensor([0]))  # Manual reset, not a termination.
    collector.reset(torch.tensor([0]))
    result = collector.pop_metrics()
    assert not any(name.startswith("Episode_Reward_Per_Second/") for name in result)
    assert "Episodes/actual_duration_s" not in result
    assert "Episodes/fall_fraction" not in result
    assert result["Episodes/completed"] == result["Episodes/falls"] == result["Episodes/timeouts"] == 0


def test_episode_outcomes_are_unique_and_weighted_by_completions(tracking_case):
    env, _, _, collector, _ = tracking_case
    manager = env.termination_manager
    # This stale all-environment cache must never become a new-episode count.
    manager._last_episode_dones = torch.ones(2, 4, dtype=torch.bool)
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    manager.dones[0] = manager.terminated[0] = manager.time_outs[0] = True
    collector.record_episode_end(torch.tensor([0]))  # Fall AND timeout: count one fall.
    collector.reset(torch.tensor([0]))
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    finish_episodes(tracking_case, torch.tensor([0, 1]))  # Two timeout-only episodes.
    result = collector.pop_metrics()
    assert result["Episodes/completed"] == 3
    assert result["Episodes/falls"] == 1
    assert result["Episodes/timeouts"] == 2
    assert result["Episodes/fall_fraction"] == pytest.approx(1 / 3)
    assert result["Episodes/timeout_fraction"] == pytest.approx(2 / 3)
    assert result["Episodes/completed"] == result["Episodes/falls"] + result["Episodes/timeouts"]


def test_rollout_without_completed_episodes_has_zero_counts_but_no_fraction(tracking_case):
    env, _, _, collector, _ = tracking_case
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    env.termination_manager.dones[0] = env.termination_manager.terminated[0] = True
    collector.record_episode_end(torch.tensor([0]))  # Failure without timeout.
    collector.reset(torch.tensor([0]))
    result = collector.pop_metrics()
    assert result["Episodes/completed"] == result["Episodes/falls"] == 1
    assert result["Episodes/timeouts"] == 0
    assert result["Episodes/fall_fraction"] == 1
    advance(tracking_case, [[3.0, 0.0], [6.0, 0.0]])
    result = collector.pop_metrics()
    assert result["Episodes/completed"] == result["Episodes/falls"] == result["Episodes/timeouts"] == 0
    assert "Episodes/fall_fraction" not in result
    assert "Episodes/timeout_fraction" not in result
    assert collector.pop_metrics() == {}
