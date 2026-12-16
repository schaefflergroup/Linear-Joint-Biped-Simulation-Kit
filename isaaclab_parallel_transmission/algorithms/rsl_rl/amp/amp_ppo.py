# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, Shenzhen Zhongqing Robot Technology Co., Ltd. (EngineAI).
# Adapted from engineai_amp. See LICENSE.engineai.

"""AMP extension using the public RSL-RL 5 PPO construction and persistence hooks."""

from __future__ import annotations

import copy
import math
from importlib.metadata import version

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from .discriminator import AmpDiscriminator
from .motion_loader import AmpMotionLoader

_FEATURE_KEYS = (
    "joint_names",
    "key_body_names",
    "history_length",
    "joint_position_scale",
    "joint_velocity_scale",
    "base_linear_velocity_scale",
    "base_angular_velocity_scale",
)

_RSL_RL_VERSION = version("rsl-rl-lib")
if _RSL_RL_VERSION.split(".", 1)[0] != "5":
    raise RuntimeError(f"AMP requires rsl-rl-lib 5.x; found {_RSL_RL_VERSION}.")


class AMPPPO(PPO):
    """Single-GPU PPO with a separately optimized motion discriminator.

    ``obs['amp']`` is a history ending at the returned state. Auto-resetting
    environments must provide a full-batch ``extras['amp_terminal_observations']``
    tensor on steps containing done environments. Its done rows contain the
    histories ending at the actual pre-reset state. Other rows are ignored.

    The environment exposes ``amp_feature_spec`` to verify feature order, scales,
    history length and sample period. The actor/critic must not consume the AMP
    group. Expert motion is loaded only when training starts, so checkpoint
    playback and export need no dataset.
    """

    def __init__(self, actor, critic, storage, *, amp_cfg: dict, step_dt: float, **ppo_kwargs):
        if ppo_kwargs.get("multi_gpu_cfg") is not None:
            raise ValueError(
                "AMP currently supports single-GPU training only; discriminator synchronization is required."
            )
        if not math.isfinite(step_dt) or step_dt <= 0:
            raise ValueError("AMP requires a positive finite environment step_dt.")
        self.amp_cfg = copy.deepcopy(amp_cfg)
        self.step_dt = step_dt
        for name in (
            "history_length",
            "discriminator_epochs",
            "discriminator_num_mini_batches",
            "discriminator_update_interval",
        ):
            if not isinstance(amp_cfg[name], int) or amp_cfg[name] < 1:
                raise ValueError(f"AMP {name} must be a positive integer.")
        names = amp_cfg["joint_names"]
        if not names or len(names) != len(set(names)):
            raise ValueError("AMP joint_names must be nonempty and unique.")
        if len(amp_cfg["key_body_names"]) != len(set(amp_cfg["key_body_names"])):
            raise ValueError("AMP key_body_names must be unique.")
        for name in (
            "joint_position_scale",
            "joint_velocity_scale",
            "base_linear_velocity_scale",
            "base_angular_velocity_scale",
            "discriminator_learning_rate",
        ):
            if not math.isfinite(amp_cfg[name]) or amp_cfg[name] <= 0:
                raise ValueError(f"AMP {name} must be finite and positive.")
        for name in ("style_reward_weight", "discriminator_grad_penalty", "discriminator_weight_decay"):
            if not math.isfinite(amp_cfg[name]) or amp_cfg[name] < 0:
                raise ValueError(f"AMP {name} must be finite and nonnegative.")
        if not isinstance(amp_cfg["replay_buffer_size"], int) or amp_cfg["replay_buffer_size"] < 0:
            raise ValueError("AMP replay_buffer_size must be a nonnegative integer.")

        super().__init__(actor, critic, storage, **ppo_kwargs)
        self.discriminator = AmpDiscriminator(
            2 * len(names) + 9 + 3 * len(amp_cfg["key_body_names"]),
            amp_cfg["history_length"],
            amp_cfg["discriminator_hidden_dims"],
            amp_cfg["normalize_features"],
        ).to(self.device)
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=amp_cfg["discriminator_learning_rate"],
            weight_decay=amp_cfg["discriminator_weight_decay"],
        )
        self.amp_update_counter = 0
        self._expert_frames: torch.Tensor | None = None
        self._amp_replay: torch.Tensor | None = None
        self._amp_replay_count = 0
        self._amp_replay_cursor = 0
        # Store post-action histories separately from PPO's pre-action observations.
        self._amp_rollout = torch.zeros_like(storage.observations["amp"])

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> AMPPPO:
        """Keep runner/logging configuration serializable and reuse PPO's factory."""
        runtime_cfg = copy.deepcopy(cfg)
        amp_cfg = runtime_cfg["algorithm"]["amp_cfg"]
        expected = (2 * len(amp_cfg["joint_names"]) + 9 + 3 * len(amp_cfg["key_body_names"])) * amp_cfg[
            "history_length"
        ]
        if "amp" not in obs or obs["amp"].shape != (env.num_envs, expected):
            raise ValueError(f"AMP expects an observation group of shape ({env.num_envs}, {expected}).")
        if any("amp" in runtime_cfg["obs_groups"][name] for name in ("actor", "critic")):
            raise ValueError("The discriminator's AMP group must not be an actor/critic input.")
        step_dt = float(env.unwrapped.step_dt)
        feature_spec = {
            **{name: amp_cfg[name] for name in _FEATURE_KEYS},
            "frame_dt": step_dt,
        }
        if getattr(env.unwrapped, "amp_feature_spec", None) != feature_spec:
            raise ValueError("Environment amp_feature_spec does not match the AMP algorithm configuration.")
        runtime_cfg["algorithm"]["step_dt"] = step_dt
        return PPO.construct_algorithm(obs, env, runtime_cfg, device)

    def _load_expert_motion(self) -> None:
        if self._expert_frames is None:
            cfg = self.amp_cfg
            loader = AmpMotionLoader(
                cfg["motion_file"],
                cfg["joint_names"],
                self.step_dt,
                cfg["history_length"],
                cfg["joint_position_scale"],
                cfg["base_linear_velocity_scale"],
                cfg["joint_velocity_scale"],
                cfg["base_angular_velocity_scale"],
                cfg["key_body_names"],
            )
            self._expert_frames = torch.cat([torch.from_numpy(frames) for frames in loader.source_frames]).to(
                self.device
            )
            self._expert_lengths = torch.tensor([len(frames) for frames in loader.source_frames], device=self.device)
            self._expert_starts = self._expert_lengths.cumsum(0) - self._expert_lengths
            self._expert_fps = torch.tensor(loader.source_fps, device=self.device)
            durations = (self._expert_lengths - 1) / self._expert_fps
            self._expert_weights = durations / durations.sum()

    def _sample_expert(self, count: int) -> torch.Tensor:
        """Interpolate a random continuous phase and its true time-spaced history on the GPU."""
        clips = torch.multinomial(self._expert_weights, count, replacement=True)
        last = self._expert_lengths[clips] - 1
        end = torch.rand(count, 1, device=self.device) * last.unsqueeze(1)
        offsets = torch.arange(self.amp_cfg["history_length"] - 1, -1, -1, device=self.device) * self.step_dt
        indices = (end - offsets * self._expert_fps[clips, None]).clamp_min(0.0)
        lower = indices.long()
        upper = torch.minimum(lower + 1, last.unsqueeze(1))
        weight = (indices - lower).unsqueeze(-1)
        starts = self._expert_starts[clips, None]
        frames = torch.lerp(self._expert_frames[starts + lower], self._expert_frames[starts + upper], weight)
        return frames.flatten(1)

    def _sample_policy(self, current: torch.Tensor) -> torch.Tensor:
        """Keep half the negatives current and draw the other half from older rollouts."""
        if self._amp_replay_count == 0:
            return current
        batch = current.clone()
        count = len(batch) // 2
        indices = torch.randint(self._amp_replay_count, (count,), device=self.device)
        batch[:count] = self._amp_replay[indices]
        return batch

    @torch.no_grad()
    def _store_policy(self, histories: torch.Tensor) -> None:
        capacity = self.amp_cfg["replay_buffer_size"]
        if capacity == 0:
            return
        if self._amp_replay is None:
            self._amp_replay = histories.new_empty((capacity, histories.shape[-1]))
        # At most a quarter-buffer per rollout, so large environment batches do
        # not erase all historical policies in one insertion.
        count = min(len(histories), max(1, capacity // 4))
        sampled = histories[torch.randperm(len(histories), device=self.device)[:count]]
        indices = (torch.arange(count, device=self.device) + self._amp_replay_cursor) % capacity
        self._amp_replay[indices] = sampled
        self._amp_replay_cursor = (self._amp_replay_cursor + count) % capacity
        self._amp_replay_count = min(capacity, self._amp_replay_count + count)

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict) -> None:
        terminal = extras.get("amp_terminal_observations")
        if terminal is None:
            if dones.any():
                raise ValueError("Done AMP environments must supply pre-reset amp_terminal_observations.")
            amp_obs = obs["amp"]
        else:
            terminal = terminal.to(self.device)
            if terminal.shape != obs["amp"].shape:
                raise ValueError("amp_terminal_observations must have the same full-batch shape as obs['amp'].")
            amp_obs = torch.where(dones.bool().unsqueeze(-1), terminal, obs["amp"])
        if not torch.isfinite(amp_obs).all():
            raise ValueError("AMP transition features contain nonfinite values.")
        self._amp_rollout[self.storage.step].copy_(amp_obs)
        style_reward = self.step_dt * self.amp_cfg["style_reward_weight"] * self.discriminator.get_amp_reward(amp_obs)
        total_reward = rewards + style_reward
        super().process_env_step(obs, total_reward, dones, extras)
        # The standard runner reports the environment's task return separately.
        # RSL-RL retains each log dict by reference until the rollout is averaged.
        # Publish a new dict so later steps cannot overwrite earlier AMP samples.
        extras["log"] = {
            **extras.get("log", {}),
            "AMP/style_reward": style_reward.mean(),
            "AMP/task_reward": rewards.mean(),
            "AMP/total_reward": total_reward.mean(),
        }

    def update(self) -> dict[str, float]:
        if self.storage.step != self.storage.num_transitions_per_env:
            raise ValueError("AMP update requires a complete rollout.")
        amp_losses = {}
        policy_data = self._amp_rollout.flatten(0, 1)
        if self.amp_update_counter % self.amp_cfg["discriminator_update_interval"] == 0:
            self._load_expert_motion()
            num_batches = self.amp_cfg["discriminator_num_mini_batches"]
            if len(policy_data) < num_batches:
                raise ValueError("AMP discriminator minibatches exceed the number of rollout samples.")
            totals = dict(discriminator=0.0, gradient_penalty=0.0, expert_score=0.0, policy_score=0.0)
            updates = 0
            for _ in range(self.amp_cfg["discriminator_epochs"]):
                indices = torch.randperm(len(policy_data), device=self.device)
                for batch_indices in torch.tensor_split(indices, num_batches):
                    policy_batch = self._sample_policy(policy_data[batch_indices])
                    expert_batch = self._sample_expert(len(batch_indices))
                    expert_score = self.discriminator(expert_batch)
                    policy_score = self.discriminator(policy_batch)
                    classification_loss = 0.5 * (
                        (expert_score - 1.0).square().mean() + (policy_score + 1.0).square().mean()
                    )
                    penalty = self.discriminator.gradient_penalty(expert_batch)
                    loss = classification_loss + self.amp_cfg["discriminator_grad_penalty"] * penalty
                    self.discriminator_optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
                    self.discriminator_optimizer.step()
                    self.discriminator.update_normalization(torch.cat((expert_batch, policy_batch)))
                    totals["discriminator"] += loss.item()
                    totals["gradient_penalty"] += penalty.item()
                    totals["expert_score"] += expert_score.mean().item()
                    totals["policy_score"] += policy_score.mean().item()
                    updates += 1
            amp_losses = {f"amp_{name}": value / updates for name, value in totals.items()}
        self._store_policy(policy_data)
        losses = super().update()
        self.amp_update_counter += 1
        return {**losses, **amp_losses}

    def train_mode(self) -> None:
        super().train_mode()
        self.discriminator.train()
        self._load_expert_motion()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.discriminator.eval()

    def _feature_spec(self) -> dict:
        return {
            **{name: self.amp_cfg[name] for name in _FEATURE_KEYS},
            "frame_dt": self.step_dt,
        }

    def save(self) -> dict:
        saved = super().save()
        saved.update(
            amp_discriminator_state_dict=self.discriminator.state_dict(),
            amp_optimizer_state_dict=self.discriminator_optimizer.state_dict(),
            amp_update_counter=self.amp_update_counter,
            amp_feature_spec=self._feature_spec(),
        )
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        load_amp = load_cfg is None or load_cfg.get("amp", False)
        if load_amp and loaded_dict.get("amp_feature_spec") != self._feature_spec():
            raise ValueError("Checkpoint AMP feature specification differs from the task (or AMP state is missing).")
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_amp:
            self.discriminator.load_state_dict(loaded_dict["amp_discriminator_state_dict"], strict=strict)
            if load_cfg is None or load_cfg.get("optimizer", False):
                self.discriminator_optimizer.load_state_dict(loaded_dict["amp_optimizer_state_dict"])
            if load_iteration:
                self.amp_update_counter = loaded_dict["amp_update_counter"]
            # Replay is deliberately not serialized into every checkpoint; a
            # resumed run repopulates it from new policy rollouts.
            self._amp_replay = None
            self._amp_replay_count = self._amp_replay_cursor = 0
        return load_iteration
