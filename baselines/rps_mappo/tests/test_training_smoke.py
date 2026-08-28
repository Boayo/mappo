from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from baselines.rps_mappo.networks import RPSMAPPOPolicy
from baselines.rps_mappo.recurrent_buffer import RecurrentRolloutBuffer
from baselines.rps_mappo.trainer import (
    _truncate_csv_to_global_step,
    ppo_update,
    reset_formal_intersection_env,
    signed_forward_to_throttle_brake,
)


class CountingBackbone(nn.Module):
    feature_dim = 512

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return torch.zeros(frames.shape[0], 512, device=frames.device)


def test_signed_forward_mapping() -> None:
    assert signed_forward_to_throttle_brake(0.7) == (0.7, 0.0)
    assert signed_forward_to_throttle_brake(-0.4) == (0.0, 0.4)
    assert signed_forward_to_throttle_brake(0.0) == (0.0, 0.0)
    assert signed_forward_to_throttle_brake(2.0) == (1.0, 0.0)


def test_formal_reset_overrides_only_the_baseline_episode_horizon() -> None:
    class RawEnv:
        def __init__(self) -> None:
            self._scenario_map = {"max_steps": 100}

    class Config:
        max_episode_steps = 100

    class Adapter:
        def __init__(self) -> None:
            self.env = RawEnv()
            self.config = Config()
            self._max_env_steps = 100

        def reset(self):
            self.env._scenario_map["max_steps"] = 100
            self.config.max_episode_steps = 100
            self._max_env_steps = 100
            return {"car2": np.zeros(1)}, {"critic_obs": {}}

    env = Adapter()
    observation, metadata = reset_formal_intersection_env(env, 512)
    assert "car2" in observation and "critic_obs" in metadata
    assert env.env._scenario_map["max_steps"] == 512
    assert env.config.max_episode_steps == 512
    assert env._max_env_steps == 512


def test_resume_discards_only_metrics_newer_than_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["global_step", "value"])
        writer.writeheader()
        writer.writerows(
            [
                {"global_step": 128, "value": "kept"},
                {"global_step": 256, "value": "kept"},
                {"global_step": 384, "value": "rolled_back"},
            ]
        )
    _truncate_csv_to_global_step(path, 256)
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["global_step"] for row in rows] == ["128", "256"]


def test_ppo_update_uses_cached_features_without_backbone_calls(test_config) -> None:
    backbone = CountingBackbone()
    model = RPSMAPPOPolicy(
        actor_obs_dim=6,
        critic_obs_dim=8,
        num_agents=2,
        frame_stack=3,
        agent_feature_dim=4,
        vector_hidden_dim=8,
        visual_projection_dim=5,
        recurrent_hidden_dim=8,
        popart_enabled=False,
        shared_image_backbone=backbone,
    )
    buffer = RecurrentRolloutBuffer(
        rollout_length=4,
        num_envs=1,
        num_agents=2,
        actor_obs_dim=6,
        critic_obs_dim=8,
        action_dim=2,
        frame_stack=3,
        visual_feature_dim=512,
        recurrent_hidden_dim=8,
        device=torch.device("cpu"),
    )
    for index in range(4):
        buffer.add(
            actor_obs=torch.randn(1, 2, 6),
            critic_obs=torch.randn(1, 2, 8),
            visual_features=torch.randn(1, 2, 3, 512),
            actions=torch.zeros(1, 2, 2),
            logprobs=torch.zeros(1, 2),
            rewards=torch.ones(1, 2),
            values=torch.zeros(1, 2),
            next_values=torch.zeros(1, 2),
            terminated=torch.zeros(1, 2),
            truncated=torch.zeros(1, 2),
            alive_mask=torch.ones(1, 2),
            next_alive_mask=torch.ones(1, 2),
            actor_reset_mask=torch.zeros(1, 2) if index == 0 else torch.ones(1, 2),
            critic_reset_mask=torch.zeros(1) if index == 0 else torch.ones(1),
            actor_hidden=torch.zeros(1, 2, 8),
            critic_hidden=torch.zeros(1, 8),
        )
    buffer.compute_returns_and_advantages(0.99, 0.95)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4
    )
    metrics = ppo_update(
        model=model,
        optimizer=optimizer,
        buffer=buffer,
        config=test_config,
        device=torch.device("cpu"),
        entropy_coef=0.01,
        rng=np.random.RandomState(1),
    )
    assert backbone.calls == 0
    assert all(np.isfinite(value) for value in metrics.values())
    assert all(parameter.grad is None for parameter in backbone.parameters())
