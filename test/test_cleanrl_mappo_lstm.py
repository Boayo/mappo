from __future__ import annotations

import numpy as np
import pytest
import torch

from cleanrl_mappo.core.buffer import MAPPOBuffer
from cleanrl_mappo.core.config import MAPPOConfig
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


def test_recurrent_step_forward_matches_sequence_forward() -> None:
    torch.manual_seed(23)
    model = _model()
    time_steps = 5
    actor_obs = torch.randn(time_steps, 1, 2, 6)
    critic_obs = torch.randn(time_steps, 1, 2, 8)
    actions = torch.tanh(torch.randn(time_steps, 1, 2, 2))
    actor_reset = torch.tensor(
        [[[0.0, 0.0]], [[1.0, 1.0]], [[1.0, 1.0]], [[1.0, 1.0]], [[1.0, 1.0]]]
    )
    critic_reset = torch.tensor([[0.0], [1.0], [1.0], [1.0], [1.0]])
    initial_actor_state = model.initial_actor_state(1, torch.device("cpu"))
    initial_critic_state = model.initial_critic_state(1, torch.device("cpu"))

    sequence = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        initial_actor_state,
        initial_critic_state,
        actor_reset,
        critic_reset,
        action=actions,
    )

    actor_state = tuple(state.clone() for state in initial_actor_state)
    critic_state = tuple(state.clone() for state in initial_critic_state)
    step_means = []
    step_logprobs = []
    step_values = []
    for time_index in range(time_steps):
        step = model.get_action_and_value_recurrent(
            actor_obs[time_index],
            critic_obs[time_index],
            actor_state,
            critic_state,
            actor_reset[time_index],
            critic_reset[time_index],
            action=actions[time_index],
        )
        step_logprobs.append(step[1])
        step_values.append(step[3])
        step_means.append(step[4])
        actor_state, critic_state = step[6], step[7]

    torch.testing.assert_close(torch.stack(step_means), sequence[4])
    torch.testing.assert_close(torch.stack(step_logprobs), sequence[1])
    torch.testing.assert_close(torch.stack(step_values), sequence[3])
    torch.testing.assert_close(actor_state[0], sequence[6][0])
    torch.testing.assert_close(actor_state[1], sequence[6][1])
    torch.testing.assert_close(critic_state[0], sequence[7][0])
    torch.testing.assert_close(critic_state[1], sequence[7][1])


def test_mid_sequence_reset_matches_fresh_lstm_state() -> None:
    torch.manual_seed(29)
    model = _model()
    time_steps = 5
    actor_obs = torch.randn(time_steps, 1, 2, 6)
    critic_obs = torch.randn(time_steps, 1, 2, 8)
    actions = torch.tanh(torch.randn(time_steps, 1, 2, 2))
    actor_reset = torch.ones(time_steps, 1, 2)
    critic_reset = torch.ones(time_steps, 1)
    actor_reset[3] = 0.0
    critic_reset[3] = 0.0
    initial_actor_state = (torch.randn(1, 2, 8), torch.randn(1, 2, 8))
    initial_critic_state = (torch.randn(1, 8), torch.randn(1, 8))

    sequence = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        initial_actor_state,
        initial_critic_state,
        actor_reset,
        critic_reset,
        action=actions,
    )
    prefix = model.get_action_and_value_sequence(
        actor_obs[:4],
        critic_obs[:4],
        initial_actor_state,
        initial_critic_state,
        actor_reset[:4],
        critic_reset[:4],
        action=actions[:4],
    )
    fresh = model.get_action_and_value_recurrent(
        actor_obs[3],
        critic_obs[3],
        model.initial_actor_state(1, torch.device("cpu")),
        model.initial_critic_state(1, torch.device("cpu")),
        torch.zeros(1, 2),
        torch.zeros(1),
        action=actions[3],
    )

    torch.testing.assert_close(sequence[4][3], fresh[4])
    torch.testing.assert_close(sequence[1][3], fresh[1])
    torch.testing.assert_close(sequence[3][3], fresh[3])
    torch.testing.assert_close(prefix[6][0], fresh[6][0])
    torch.testing.assert_close(prefix[6][1], fresh[6][1])
    torch.testing.assert_close(prefix[7][0], fresh[7][0])
    torch.testing.assert_close(prefix[7][1], fresh[7][1])


def test_recurrent_config_rejects_invalid_minibatch_sequence_pair() -> None:
    with pytest.raises(ValueError, match=r"minibatch_size.*recurrent_sequence_length"):
        MAPPOConfig(
            minibatch_size=100,
            recurrent_sequence_length=32,
            use_lstm=True,
        )

    config = MAPPOConfig(
        minibatch_size=128,
        recurrent_sequence_length=32,
        use_lstm=True,
    )
    assert config.minibatch_size == 128
    assert config.recurrent_sequence_length == 32


def test_recurrent_backward_produces_lstm_gradients() -> None:
    torch.manual_seed(31)
    model = _model()
    time_steps = 5
    actor_obs = torch.randn(time_steps, 1, 2, 6)
    critic_obs = torch.randn(time_steps, 1, 2, 8)
    actions = torch.tanh(torch.randn(time_steps, 1, 2, 2))
    outputs = model.get_action_and_value_sequence(
        actor_obs,
        critic_obs,
        model.initial_actor_state(1, torch.device("cpu")),
        model.initial_critic_state(1, torch.device("cpu")),
        torch.ones(time_steps, 1, 2),
        torch.ones(time_steps, 1),
        action=actions,
    )
    loss = outputs[4].square().mean() + outputs[3].square().mean()
    loss.backward()

    actor_grads = [parameter.grad for parameter in model.actor_lstm.parameters()]
    critic_grads = [parameter.grad for parameter in model.critic_lstm.parameters()]
    assert any(gradient is not None for gradient in actor_grads)
    assert any(gradient is not None for gradient in critic_grads)
    for gradient in actor_grads + critic_grads:
        if gradient is not None:
            assert torch.isfinite(gradient).all()
    assert any(gradient is not None and torch.any(gradient != 0.0) for gradient in actor_grads)
    assert any(gradient is not None and torch.any(gradient != 0.0) for gradient in critic_grads)
