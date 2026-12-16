# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, Shenzhen Zhongqing Robot Technology Co., Ltd. (EngineAI).
# Adapted from engineai_amp. See LICENSE.engineai.

"""Least-squares AMP discriminator with shared per-frame normalization."""

from __future__ import annotations

import torch
from rsl_rl.modules import EmpiricalNormalization
from torch import nn


class AmpDiscriminator(nn.Module):
    """Score a motion history without changing normalizer statistics in forward()."""

    def __init__(self, frame_dim: int, history_length: int, hidden_dims: list[int], normalize_features: bool = True):
        super().__init__()
        if frame_dim < 1 or history_length < 1 or not hidden_dims or any(width < 1 for width in hidden_dims):
            raise ValueError("Discriminator dimensions must be positive.")
        self.frame_dim = frame_dim
        self.history_length = history_length
        self.normalizer = EmpiricalNormalization(frame_dim) if normalize_features else nn.Identity()
        layers = []
        input_dim = frame_dim * history_length
        for width in hidden_dims:
            layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
            input_dim = width
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, histories: torch.Tensor) -> torch.Tensor:
        if histories.ndim != 2 or histories.shape[1] != self.frame_dim * self.history_length:
            raise ValueError("AMP history shape does not match the discriminator feature specification.")
        frames = self.normalizer(histories.reshape(-1, self.frame_dim))
        return self.network(frames.reshape(histories.shape)).squeeze(-1)

    @torch.no_grad()
    def update_normalization(self, histories: torch.Tensor) -> None:
        if isinstance(self.normalizer, EmpiricalNormalization):
            self.normalizer.update(histories.reshape(-1, self.frame_dim))

    @torch.no_grad()
    def get_amp_reward(self, histories: torch.Tensor) -> torch.Tensor:
        """Bounded style reward; the caller applies the weight and control timestep."""
        return (1.0 - 0.25 * (self(histories) - 1.0).square()).clamp(min=0.0)

    def gradient_penalty(self, expert_histories: torch.Tensor) -> torch.Tensor:
        """Zero-centered gradient penalty, differentiated through feature normalization."""
        expert_histories = expert_histories.detach().requires_grad_(True)
        score = self(expert_histories)
        gradient = torch.autograd.grad(score.sum(), expert_histories, create_graph=True)[0]
        return gradient.square().sum(dim=-1).mean()
