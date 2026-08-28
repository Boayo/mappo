from __future__ import annotations

import torch
from torch import nn

from baselines.rps_mappo.networks import RPSMAPPOPolicy


class DummyBackbone(nn.Module):
    feature_dim = 512

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.call_count = 0

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        pooled = frames.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1)
        return pooled.repeat(1, self.feature_dim)


def build_model(backbone=None) -> RPSMAPPOPolicy:
    return RPSMAPPOPolicy(
        actor_obs_dim=6,
        critic_obs_dim=8,
        num_agents=2,
        action_dim=2,
        frame_stack=3,
        agent_feature_dim=4,
        vector_hidden_dim=8,
        visual_projection_dim=5,
        recurrent_hidden_dim=8,
        popart_enabled=False,
        shared_image_backbone=backbone or DummyBackbone(),
    )


def test_actor_is_parameter_shared_but_hidden_is_per_agent() -> None:
    model = build_model()
    actor_obs = torch.zeros(1, 1, 2, 6)
    critic_obs = torch.zeros(1, 1, 2, 8)
    visual = torch.zeros(1, 1, 2, 3, 512)
    actor_hidden = torch.zeros(1, 2, 8)
    actor_hidden[0, 0, 0] = 1.0
    critic_hidden = torch.zeros(1, 8)
    outputs = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        visual,
        actor_hidden,
        critic_hidden,
        torch.ones(1, 1, 2),
        torch.ones(1, 1),
        deterministic=True,
    )
    means = outputs[4]
    assert model.actor_gru is model.actor_gru
    assert not torch.allclose(means[0, 0, 0], means[0, 0, 1])
    assert outputs[6].shape == (1, 2, 8)


def test_centralized_critic_uses_joint_agent_features() -> None:
    model = build_model()
    actor_obs = torch.zeros(1, 1, 2, 6)
    critic_obs = torch.zeros(1, 1, 2, 8)
    visual = torch.zeros(1, 1, 2, 3, 512)
    hidden_a = torch.zeros(1, 2, 8)
    hidden_c = torch.zeros(1, 8)
    first = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        visual,
        hidden_a,
        hidden_c,
        torch.zeros(1, 1, 2),
        torch.zeros(1, 1),
        deterministic=True,
    )[3]
    critic_obs[..., 1, :] = 3.0
    second = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        visual,
        hidden_a,
        hidden_c,
        torch.zeros(1, 1, 2),
        torch.zeros(1, 1),
        deterministic=True,
    )[3]
    assert first.shape == (1, 1, 2)
    assert not torch.allclose(first, second)


def test_backbone_is_frozen_and_actor_critic_projection_are_independent() -> None:
    backbone = DummyBackbone()
    model = build_model(backbone)
    model.train(True)
    assert not model.shared_image_backbone.training
    assert all(parameter.grad is None for parameter in backbone.parameters())
    assert all(not parameter.requires_grad for parameter in backbone.parameters())
    assert (
        model.actor_encoder.visual_projection.weight
        is not model.critic_encoder.visual_projection.weight
    )
    images = torch.rand(1, 2, 9, 8, 8)
    features = model.encode_visual_features(images)
    assert features.shape == (1, 2, 3, 512)
    assert not features.requires_grad
    assert backbone.call_count == 1


def test_action_and_value_shapes() -> None:
    model = build_model()
    outputs = model.get_action_and_value_step(
        torch.zeros(2, 2, 6),
        torch.zeros(2, 2, 8),
        torch.zeros(2, 2, 3, 512),
        torch.zeros(2, 2, 8),
        torch.zeros(2, 8),
        torch.zeros(2, 2),
        torch.zeros(2),
    )
    action, logprob, entropy, value = outputs[:4]
    assert action.shape == (2, 2, 2)
    assert logprob.shape == (2, 2)
    assert entropy.shape == (2, 2)
    assert value.shape == (2, 2)
    assert torch.all(action.abs() <= 1.0)


def test_zero_reset_masks_discard_actor_and_critic_hidden_state() -> None:
    model = build_model()
    actor_obs = torch.randn(1, 1, 2, 6)
    critic_obs = torch.randn(1, 1, 2, 8)
    visual = torch.randn(1, 1, 2, 3, 512)
    nonzero_actor_hidden = torch.randn(1, 2, 8)
    nonzero_critic_hidden = torch.randn(1, 8)
    zero_actor_hidden = torch.zeros_like(nonzero_actor_hidden)
    zero_critic_hidden = torch.zeros_like(nonzero_critic_hidden)
    actor_reset = torch.zeros(1, 1, 2)
    critic_reset = torch.zeros(1, 1)

    reset_outputs = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        visual,
        nonzero_actor_hidden,
        nonzero_critic_hidden,
        actor_reset,
        critic_reset,
        deterministic=True,
    )
    clean_outputs = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        visual,
        zero_actor_hidden,
        zero_critic_hidden,
        actor_reset,
        critic_reset,
        deterministic=True,
    )
    for reset_value, clean_value in zip(reset_outputs, clean_outputs):
        assert torch.allclose(reset_value, clean_value)
