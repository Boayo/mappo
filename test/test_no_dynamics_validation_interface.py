from __future__ import annotations

import torch

from research.offline_critic_pretrain.behavior_route_only_validation import (
    effective_shared_ppo_critic_features,
)


def test_no_dynamics_validation_zeroes_only_the_final_six_features():
    features = torch.randn((1, 1, 5, 90), dtype=torch.float32)
    original = features.clone()
    effective = effective_shared_ppo_critic_features(
        features,
        dynamics_conditioned=False,
    )
    assert effective is not features
    assert torch.equal(effective[..., :84], features[..., :84])
    assert torch.count_nonzero(effective[..., -6:]).item() == 0
    assert torch.equal(features, original)


def test_conditioned_validation_keeps_the_original_feature_tensor():
    features = torch.randn((1, 1, 5, 90), dtype=torch.float32)
    effective = effective_shared_ppo_critic_features(
        features,
        dynamics_conditioned=True,
    )
    assert effective is features
