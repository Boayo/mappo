from __future__ import annotations

import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
for path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@pytest.fixture
def test_config():
    from baselines.rps_mappo.config import RPSMAPPOConfig

    return RPSMAPPOConfig(
        rollout_length=4,
        total_timesteps=8,
        schedule_total_timesteps=8,
        minibatch_size=2,
        update_epochs=1,
        popart_enabled=False,
        clip_vloss=True,
        route_control_mode="full_policy",
        route_candidate_in_loop=False,
        route_feasibility_filter_enabled=False,
        offline_critic_mode="disabled",
        beta_router_logprob=0.0,
        lambda_router_follow=0.0,
        image_encoder_variant="resnet18_frozen",
        resnet_online_mode="frozen",
        share_frozen_resnet_backbone=True,
        frozen_resnet_feature_cache=True,
        frame_stack=3,
        frame_stack_override=3,
        recurrent_hidden_dim=8,
        recurrent_sequence_length=2,
    )
