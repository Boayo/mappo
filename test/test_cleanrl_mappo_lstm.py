from __future__ import annotations

import numpy as np
import torch

from cleanrl_mappo.core.buffer import MAPPOBuffer
from cleanrl_mappo.core.networks import MAPPOPolicyValueNet


def _model() -> MAPPOPolicyValueNet:
    return MAPPOPolicyValueNet(
        actor_obs_dim=6,
        critic_obs_dim=8,
        num_agents=2,
        action_dim=2,
        agent_feature_dim=4,
        actor_hidden_dim=8,
        critic_hidden_dim=8,
        image_channels=0,
        use_lstm=True,
        lstm_cell_size=8,
    )


def test_encoded_observations_flow_through_lstm_and_keep_per_agent_state() -> None:
    torch.manual_seed(3)
    model = _model()
    actor_obs = torch.randn(3, 1, 2, 6)
    critic_obs = torch.randn(3, 1, 2, 8)
    outputs = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        model.initial_actor_state(1, torch.device("cpu")),
        model.initial_critic_state(1, torch.device("cpu")),
        torch.tensor([[[0.0, 0.0]], [[1.0, 1.0]], [[1.0, 1.0]]]),
        torch.tensor([[0.0], [1.0], [1.0]]),
    )
    assert isinstance(model.actor_lstm, torch.nn.LSTM)
    assert isinstance(model.critic_lstm, torch.nn.LSTM)
    assert outputs[4].shape == (3, 1, 2, 2)
    assert outputs[6][0].shape == (1, 2, 8)
    assert outputs[6][1].shape == (1, 2, 8)
    assert outputs[7][0].shape == (1, 8)
    assert not torch.allclose(outputs[6][0], torch.zeros_like(outputs[6][0]))


def test_zero_reset_mask_discards_both_hidden_and_cell_state() -> None:
    torch.manual_seed(5)
    model = _model()
    actor_obs = torch.randn(1, 1, 2, 6)
    critic_obs = torch.randn(1, 1, 2, 8)
    actor_state = (torch.randn(1, 2, 8), torch.randn(1, 2, 8))
    critic_state = (torch.randn(1, 8), torch.randn(1, 8))
    actor_reset = torch.zeros(1, 1, 2)
    critic_reset = torch.zeros(1, 1)
    torch.manual_seed(11)
    reset = model.get_action_and_value_sequence(
        actor_obs, critic_obs, actor_state, critic_state, actor_reset, critic_reset
    )
    torch.manual_seed(11)
    clean = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        model.initial_actor_state(1, torch.device("cpu")),
        model.initial_critic_state(1, torch.device("cpu")),
        actor_reset,
        critic_reset,
    )
    for reset_value, clean_value in zip(reset[:6], clean[:6]):
        assert torch.allclose(reset_value, clean_value)
    for reset_state, clean_state in zip(reset[6:], clean[6:]):
        assert all(torch.allclose(a, b) for a, b in zip(reset_state, clean_state))


def test_recurrent_buffer_minibatch_starts_from_saved_lstm_state() -> None:
    buffer = MAPPOBuffer(
        rollout_length=4,
        num_envs=1,
        num_agents=2,
        action_dim=2,
        actor_obs_dim=6,
        critic_obs_dim=8,
        device=torch.device("cpu"),
        recurrent_hidden_dim=8,
    )
    for index in range(4):
        scalar = float(index)
        common = torch.full((1, 2), scalar)
        buffer.add(
            actor_obs=torch.zeros(1, 2, 6),
            critic_obs=torch.zeros(1, 2, 8),
            actor_images=None,
            critic_images=None,
            actions=torch.zeros(1, 2, 2),
            logprobs=common,
            rewards=torch.ones(1, 2),
            values=common,
            next_values=common,
            terminated=torch.zeros(1, 2),
            truncated=torch.zeros(1, 2),
            alive_mask=torch.ones(1, 2),
            next_alive_mask=torch.ones(1, 2),
            selected_route_score=common,
            all_blocked=torch.zeros(1, 2),
            safe_candidate_count=torch.ones(1, 2),
            actor_hidden=torch.full((1, 2, 8), scalar),
            actor_cell=torch.full((1, 2, 8), scalar + 0.25),
            critic_hidden=torch.full((1, 8), scalar),
            critic_cell=torch.full((1, 8), scalar + 0.5),
            actor_reset_mask=torch.ones(1, 2),
            critic_reset_mask=torch.ones(1),
        )
    buffer.compute_returns_and_advantages(0.99, 0.95)
    np.random.seed(1)
    batches = list(
        buffer.iter_recurrent_minibatches(
            sequence_length=2, minibatch_size=2, shuffle=False
        )
    )
    assert len(batches) == 2
    assert torch.all(batches[0].actor_hidden == 0.0)
    assert torch.all(batches[1].actor_hidden == 2.0)
    assert torch.all(batches[1].actor_cell == 2.25)
    assert torch.all(batches[1].critic_cell == 2.5)
