# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU algorithm tests using real RSL-RL 5, but no Isaac Sim application.

The public project namespace is lightweight and does not initialize Isaac Sim.
These tests use real PPO and Torch and explicitly skip until RSL-RL 5 and Torch
are available.
"""

import copy
import importlib
import importlib.metadata
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class TestAMPPPO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            version = importlib.metadata.version("rsl-rl-lib")
        except importlib.metadata.PackageNotFoundError:
            raise unittest.SkipTest("RSL-RL 5 is not installed.") from None
        if int(version.split(".")[0]) != 5:
            raise unittest.SkipTest("These integration tests target RSL-RL 5.")
        cls.torch = importlib.import_module("torch")
        if not hasattr(cls.torch, "zeros"):
            raise unittest.SkipTest("Torch installation is incomplete.")
        cls.TensorDict = importlib.import_module("tensordict").TensorDict
        cls.AMPPPO = importlib.import_module("isaaclab_parallel_transmission.algorithms.rsl_rl.amp.amp_ppo").AMPPPO

    def setUp(self):
        self.torch.manual_seed(42)
        self.cfg = {
            "num_steps_per_env": 4,
            "multi_gpu": None,
            "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": [8],
                "activation": "elu",
                "obs_normalization": True,
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
            },
            "critic": {"class_name": "MLPModel", "hidden_dims": [8], "activation": "elu", "obs_normalization": True},
            "algorithm": {
                "class_name": "isaaclab_parallel_transmission.algorithms.rsl_rl.amp.amp_ppo:AMPPPO",
                "num_learning_epochs": 1,
                "num_mini_batches": 2,
                "schedule": "fixed",
                "rnd_cfg": None,
                "amp_cfg": {
                    "motion_file": "intentionally-unavailable.json",
                    "joint_names": ["right", "left"],
                    "history_length": 3,
                    "joint_position_scale": 9.0,
                    "base_linear_velocity_scale": 7.0,
                    "key_body_names": [],
                    "joint_velocity_scale": 0.05,
                    "base_angular_velocity_scale": 1.0,
                    "style_reward_weight": 2.0,
                    "discriminator_hidden_dims": [8],
                    "normalize_features": True,
                    "discriminator_learning_rate": 1.0e-3,
                    "discriminator_epochs": 1,
                    "discriminator_num_mini_batches": 2,
                    "discriminator_update_interval": 2,
                    "discriminator_grad_penalty": 10.0,
                    "discriminator_weight_decay": 1.0e-4,
                    "replay_buffer_size": 16,
                },
            },
        }
        self.env = types.SimpleNamespace(num_envs=4, num_actions=2, step_dt=0.01)
        self.env.unwrapped = self.env
        self.env.amp_feature_spec = {
            "joint_names": ["right", "left"],
            "key_body_names": [],
            "history_length": 3,
            "joint_position_scale": 9.0,
            "joint_velocity_scale": 0.05,
            "base_linear_velocity_scale": 7.0,
            "base_angular_velocity_scale": 1.0,
            "frame_dt": 0.01,
        }

    def observations(self):
        return self.TensorDict(
            {"policy": self.torch.randn(4, 3), "critic": self.torch.randn(4, 4), "amp": self.torch.randn(4, 39)},
            batch_size=[4],
        )

    def algorithm(self):
        return self.AMPPPO.construct_algorithm(self.observations(), self.env, self.cfg, "cpu")

    def rollout(self, alg):
        obs = self.observations()
        with self.torch.inference_mode():
            for _ in range(4):
                alg.act(obs)
                obs = self.observations()
                alg.process_env_step(obs, self.torch.ones(4), self.torch.zeros(4, dtype=self.torch.long), {})
            alg.compute_returns(obs)

    def expert_motion(self, alg):
        alg._expert_frames = self.torch.arange(11, dtype=self.torch.float32).unsqueeze(1).expand(-1, 13)
        alg._expert_lengths = self.torch.tensor([11])
        alg._expert_starts = self.torch.tensor([0])
        alg._expert_fps = self.torch.tensor([50.0])
        alg._expert_weights = self.torch.tensor([1.0])

    def test_factory_keeps_configuration_and_loads_no_motion_for_playback(self):
        original = copy.deepcopy(self.cfg)
        alg = self.algorithm()
        alg.eval_mode()
        self.assertEqual(self.cfg, original)
        self.assertIsNone(alg._expert_frames)
        self.assertIsNone(alg._amp_replay)
        self.assertEqual(alg.get_policy()(self.observations()).shape, (4, 2))

    def test_backend_version_guard_is_owned_by_algorithm(self):
        path = Path(__file__).resolve().parents[2] / "isaaclab_parallel_transmission/algorithms/rsl_rl/amp/amp_ppo.py"
        for installed in ("3.0.1", "4.0.0", "6.0.0"):
            with self.subTest(installed=installed), patch("importlib.metadata.version", return_value=installed):
                spec = importlib.util.spec_from_file_location(
                    "isaaclab_parallel_transmission.algorithms.rsl_rl.amp.unsupported_backend", path
                )
                module = importlib.util.module_from_spec(spec)
                with self.assertRaisesRegex(RuntimeError, "AMP requires rsl-rl-lib 5.x"):
                    spec.loader.exec_module(module)

    def test_training_requires_the_configured_expert_data(self):
        with self.assertRaises(FileNotFoundError):
            self.algorithm().train_mode()

    def test_factory_rejects_task_feature_order_or_scale_mismatch(self):
        for key, value in (
            ("joint_names", ["left", "right"]),
            ("joint_position_scale", 1.0),
            ("frame_dt", 0.02),
            ("joint_velocity_scale", 1.0),
            ("base_angular_velocity_scale", 2.0),
            ("key_body_names", ["foot"]),
        ):
            with self.subTest(key=key):
                original = self.env.amp_feature_spec[key]
                self.env.amp_feature_spec[key] = value
                with self.assertRaisesRegex(ValueError, "amp_feature_spec"):
                    self.algorithm()
                self.env.amp_feature_spec[key] = original

    def test_style_reward_uses_timestep_and_terminal_pose(self):
        alg = self.algorithm()
        with self.torch.no_grad():
            for parameter in alg.discriminator.parameters():
                parameter.zero_()
        before, after = self.observations(), self.observations()
        done = self.torch.tensor([1, 0, 0, 0])
        terminal = self.torch.full((4, 39), 77.0)
        with self.torch.inference_mode():
            alg.act(before)
            alg.process_env_step(after, self.torch.ones(4), done, {"amp_terminal_observations": terminal})
        self.torch.testing.assert_close(alg.storage.rewards[0, :, 0], self.torch.full((4,), 1.015))
        self.torch.testing.assert_close(alg._amp_rollout[0, 0], terminal[0])
        self.torch.testing.assert_close(alg._amp_rollout[0, 1:], after["amp"][1:])
        self.torch.testing.assert_close(alg.storage.observations["amp"][0], before["amp"])

    def test_log_averages_preserve_each_step_with_reused_extras(self):
        logger_type = importlib.import_module("rsl_rl.utils.logger").Logger
        for existing_log in (False, True):
            with self.subTest(existing_log=existing_log):
                alg = self.algorithm()
                logger = logger_type(None, self.cfg, {}, 4, False, 1, 0, "cpu")
                logger.writer = unittest.mock.Mock()
                logger.logger_type = "tensorboard"
                original_log = {"Other/metric": 7.0}
                extras = {"log": original_log} if existing_log else {}
                extras["amp_terminal_observations"] = self.torch.zeros(4, 39)
                task_rewards = self.torch.tensor([1.0, -3.0, 5.0])
                style_rewards = self.torch.tensor([0.02, 0.04, 0.08])
                with (
                    self.torch.inference_mode(),
                    patch.object(
                        alg.discriminator,
                        "get_amp_reward",
                        side_effect=[self.torch.full((4,), value) for value in (1.0, 2.0, 4.0)],
                    ),
                ):
                    for step, reward in enumerate(task_rewards):
                        obs = self.observations()
                        rewards = reward.expand(4).clone()
                        dones = self.torch.tensor([int(step == 1), 0, 0, 0])
                        alg.act(obs)
                        alg.process_env_step(obs, rewards, dones, extras)
                        logger.process_env_step(rewards, dones, extras)
                        self.torch.testing.assert_close(rewards, reward.expand(4))
                retained_logs = list(logger.ep_extras)
                with patch("builtins.print"):
                    logger.log(0, 0, 1, 0.1, 0.1, {}, 1.0e-3, self.torch.ones(2), None)
                logged = {call.args[0]: call.args[1] for call in logger.writer.add_scalar.call_args_list}
                for name, expected in (
                    ("AMP/task_reward", task_rewards.mean()),
                    ("AMP/style_reward", style_rewards.mean()),
                    ("AMP/total_reward", (task_rewards + style_rewards).mean()),
                ):
                    self.torch.testing.assert_close(logged[name], expected)
                self.assertEqual(len({id(info) for info in retained_logs}), 3)
                self.assertEqual(original_log, {"Other/metric": 7.0})
                if existing_log:
                    self.assertEqual(logged["Other/metric"].item(), 7.0)
                self.torch.testing.assert_close(
                    alg.storage.rewards[:3, :, 0], (task_rewards + style_rewards)[:, None].expand(3, 4)
                )

    def test_done_requires_terminal_features(self):
        with self.assertRaisesRegex(ValueError, "pre-reset"):
            self.algorithm().process_env_step(self.observations(), self.torch.ones(4), self.torch.ones(4), {})

    def test_normalization_changes_only_on_explicit_update(self):
        discriminator = self.algorithm().discriminator
        histories = self.torch.randn(4, 39)
        before = copy.deepcopy(discriminator.state_dict())
        discriminator(histories)
        discriminator.get_amp_reward(histories)
        for name, value in before.items():
            self.torch.testing.assert_close(discriminator.state_dict()[name], value)
        discriminator.update_normalization(histories)
        self.assertEqual(discriminator.normalizer.count.item(), 12)

    def test_real_ppo_and_discriminator_update_and_checkpoint_roundtrip(self):
        alg = self.algorithm()
        self.expert_motion(alg)
        initial_actor = [p.clone() for p in alg.actor.parameters()]
        initial_discriminator = [p.clone() for p in alg.discriminator.parameters()]
        self.rollout(alg)
        losses = alg.update()
        self.assertTrue(all(self.torch.isfinite(self.torch.tensor(value)) for value in losses.values()))
        self.assertIn("amp_discriminator", losses)
        self.assertTrue(any(not self.torch.equal(a, b) for a, b in zip(initial_actor, alg.actor.parameters())))
        self.assertTrue(
            any(not self.torch.equal(a, b) for a, b in zip(initial_discriminator, alg.discriminator.parameters()))
        )
        saved = copy.deepcopy(alg.save())
        restored = self.algorithm()
        self.assertTrue(restored.load(saved))
        self.assertEqual(restored.amp_update_counter, 1)
        self.assertIsNone(restored._expert_frames)
        self.assertIsNone(restored._amp_replay)
        for name, value in alg.discriminator.state_dict().items():
            self.torch.testing.assert_close(restored.discriminator.state_dict()[name], value)
        for key, state in alg.discriminator_optimizer.state_dict()["state"].items():
            for name, value in state.items():
                self.torch.testing.assert_close(
                    restored.discriminator_optimizer.state_dict()["state"][key][name], value
                )
        observation = self.observations()
        alg.eval_mode()
        restored.eval_mode()
        self.torch.testing.assert_close(alg.get_policy()(observation), restored.get_policy()(observation))

    def test_discriminator_update_interval_and_loss_average(self):
        alg = self.algorithm()
        self.expert_motion(alg)
        alg.amp_cfg["discriminator_grad_penalty"] = 0.0
        for group in alg.discriminator_optimizer.param_groups:
            group["lr"] = 0.0
        with self.torch.no_grad():
            for parameter in alg.discriminator.parameters():
                parameter.zero_()
        self.rollout(alg)
        self.assertAlmostEqual(alg.update()["amp_discriminator"], 1.0)
        self.rollout(alg)
        self.assertNotIn("amp_discriminator", alg.update())
        self.rollout(alg)
        self.assertIn("amp_discriminator", alg.update())

    def test_expert_sampling_uses_continuous_phase_and_true_time_spacing(self):
        alg = self.algorithm()
        self.expert_motion(alg)
        histories = alg._sample_expert(128).reshape(128, 3, 13)
        end = histories[:, -1, 0]
        expected = (end[:, None] - self.torch.tensor([1.0, 0.5, 0.0])).clamp_min(0.0)
        self.torch.testing.assert_close(histories[:, :, 0], expected)
        self.assertTrue(self.torch.all((end >= 0.0) & (end <= 10.0)))
        self.assertTrue(self.torch.any((end * 2 - (end * 2).round()).abs() > 0.01))

    def test_continuous_histories_do_not_cross_different_fps_clips(self):
        alg = self.algorithm()
        self.expert_motion(alg)
        alg._expert_frames = self.torch.cat((alg._expert_frames, alg._expert_frames + 100.0))
        alg._expert_lengths = self.torch.tensor([11, 11])
        alg._expert_starts = self.torch.tensor([0, 11])
        alg._expert_fps = self.torch.tensor([50.0, 100.0])
        alg._expert_weights = self.torch.tensor([0.5, 0.5])
        histories = alg._sample_expert(128).reshape(128, 3, 13)[:, :, 0]
        second = histories[:, -1] >= 100.0
        self.assertTrue(second.any() and (~second).any())
        for mask, start, spacing in ((~second, 0.0, 0.5), (second, 100.0, 1.0)):
            end = histories[mask, -1] - start
            expected = (end[:, None] - self.torch.tensor([2 * spacing, spacing, 0.0])).clamp_min(0.0) + start
            self.torch.testing.assert_close(histories[mask], expected)

    def test_replay_is_bounded_wraps_and_mixes_current_and_old_policies(self):
        alg = self.algorithm()
        current = self.torch.full((8, 39), 9.0)
        self.assertIs(alg._sample_policy(current), current)
        for value in range(6):
            alg._store_policy(self.torch.full((20, 39), float(value)))
            self.assertEqual(alg._amp_replay_count, min(16, (value + 1) * 4))
        self.assertEqual(alg._amp_replay.shape, (16, 39))
        self.assertEqual(alg._amp_replay_cursor, 8)
        self.assertEqual(set(alg._amp_replay[:, 0].tolist()), {2.0, 3.0, 4.0, 5.0})
        batch = alg._sample_policy(current)
        self.assertTrue(self.torch.all((batch[:4] >= 2.0) & (batch[:4] <= 5.0)))
        self.torch.testing.assert_close(batch[4:], current[4:])
        self.torch.testing.assert_close(current, self.torch.full((8, 39), 9.0))

    def test_replay_disabled_and_regularization_configuration(self):
        self.cfg["algorithm"]["amp_cfg"]["replay_buffer_size"] = 0
        alg = self.algorithm()
        alg._store_policy(self.torch.zeros(16, 39))
        self.assertIsNone(alg._amp_replay)
        self.assertEqual(alg.discriminator_optimizer.param_groups[0]["weight_decay"], 1.0e-4)

    def test_replay_collects_post_action_histories_on_non_discriminator_updates(self):
        alg = self.algorithm()
        alg.amp_update_counter = 1
        self.rollout(alg)
        alg._amp_rollout.fill_(77.0)
        alg.update()
        self.assertEqual(alg._amp_replay_count, 4)
        self.torch.testing.assert_close(alg._amp_replay[:4], self.torch.full((4, 39), 77.0))
        self.assertIsNone(alg._expert_frames)

    def test_checkpoint_rejects_changed_feature_order(self):
        saved = self.algorithm().save()
        self.cfg["algorithm"]["amp_cfg"]["joint_names"].reverse()
        self.env.amp_feature_spec["joint_names"].reverse()
        with self.assertRaisesRegex(ValueError, "feature specification"):
            self.algorithm().load(saved)

    def test_actor_only_load_does_not_require_amp_state(self):
        source, target = self.algorithm(), self.algorithm()
        self.assertFalse(target.load({"actor_state_dict": source.actor.state_dict()}, {"actor": True}))

    def test_distributed_training_is_explicitly_rejected(self):
        self.cfg["multi_gpu"] = {"global_rank": 0, "world_size": 2}
        with self.assertRaisesRegex(ValueError, "single-GPU"):
            self.algorithm()

    def test_feature_shape_and_actor_input_are_checked(self):
        self.cfg["algorithm"]["amp_cfg"]["history_length"] = 4
        with self.assertRaisesRegex(ValueError, "observation group"):
            self.algorithm()
        self.cfg["algorithm"]["amp_cfg"]["history_length"] = 3
        self.cfg["obs_groups"]["actor"].append("amp")
        with self.assertRaisesRegex(ValueError, "actor/critic"):
            self.algorithm()


if __name__ == "__main__":
    unittest.main()
